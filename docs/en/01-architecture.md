# Chapter 01 — Architecture, Binary Formats & Static 15 GiB VRAM Engineering

**English** | [**简体中文**](../zh-CN/01-architecture.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & Architectural Trade-offs

Modern LLM stacks usually wrap GPU execution behind layers of Python interpreters, dynamic tensor allocators, and opaque framework dispatchers. **FlintLM** makes the opposite architectural commitment: the entire 7-stage lifecycle — data cleaning, byte-level BPE training, hand-tuned CUDA kernels, BF16 mixed-precision pretraining, ChatML SFT/DPO alignment, INT8/W4A16 quantization, and an `epoll` SSE inference server — runs as a **single zero-Python native C++20/CUDA binary (`flint`)**.

<p align="center">
  <img src="../assets/lifecycle_overview.svg" alt="FlintLM 7-Stage Full-Lifecycle Overview" width="100%"/>
</p>

Four foundational engineering trade-offs shape every header inside `include/flint/`:

| Decision | Chosen Design in FlintLM | Rejected Alternative | Rationale |
| :--- | :--- | :--- | :--- |
| **Depth vs. Width** | **Deep-Narrow** (`32L × 896d` for 320M, ratio `28`) | Shallow-Wide (`12L × 1280d`) | Recent small-LM scaling studies (MobileLLM, SmolLM2) show deeper networks deliver stronger multi-step reasoning and lower perplexity per parameter while reducing per-layer activation width. |
| **Attention Stability** | **Pre-RMSNorm + Per-Head QK-Norm + NeoX RoPE** | Post-LayerNorm / Unnormalized QK | Applying RMSNorm independently to each `64`-dim Query and Key head before RoPE caps attention logit growth in BF16 and prevents loss spikes under high learning rates (`4e-4`–`6e-4`). |
| **KV Cache Compression** | **GQA (`n_kv_heads = 2`, 6:1 on 125M / 7:1 on 320M)** | Standard MHA (`12` or `14` KV heads) | Shrinks KV cache by **6×–7×** (`32 MiB` total at `T = 2048` on 320M), cutting HBM bandwidth pressure during single-token decode and enabling high-concurrency Paged KV batching. |
| **Memory Determinism** | **Pre-allocated `MemoryArena` + Hard ≤ 15 GiB NVML Guard** | Dynamic caching allocator (`cudaMalloc` on demand) | Eliminates memory fragmentation and makes OOM mathematically impossible before launching a single training step — essential both on shared production GPUs and 8–16 GB consumer cards. |

---

## 2. Mathematical Formulation & Exact Parameter Accounting

<p align="center">
  <img src="../assets/model_architecture.svg" alt="FlintLM Deep-Narrow Transformer Architecture" width="100%"/>
</p>

### 2.1 Forward Pass Equations

Given input token IDs $t = (t_1, \dots, t_T) \in \{0, \dots, V-1\}^T$ with $V = 32{,}768$:

1. **Tied Token Embedding** ($W_{\text{emb}} \in \mathbb{R}^{V \times D}$, stored in BF16):
   $$x^{(0)}_i = W_{\text{emb}}[t_i] \in \mathbb{R}^D$$

2. **RMSNorm** (accumulated in FP32 with $\varepsilon = 10^{-5}$):
   $$\operatorname{RMSNorm}(x; \gamma) = \frac{x}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} x_j^2 + \varepsilon}} \odot \gamma$$

3. **Grouped-Query Self-Attention with Per-Head QK-Norm & NeoX RoPE**:
   For layer $\ell \in \{0, \dots, L-1\}$, let $h = \operatorname{RMSNorm}(x^{(\ell)}; \gamma_{\text{attn}}^{(\ell)})$:
   $$Q = h W_Q^\top \in \mathbb{R}^{T \times H_q \times d_h}, \qquad K = h W_K^\top \in \mathbb{R}^{T \times H_{kv} \times d_h}, \qquad V = h W_V^\top \in \mathbb{R}^{T \times H_{kv} \times d_h}$$
   where $d_h = 64$, $H_{kv} = 2$, and $H_q \in \{12, 14\}$. Next, **Per-Head QK-Norm** normalizes every head vector along its $d_h = 64$ axis using shared per-layer weights $q_{\text{norm}}, k_{\text{norm}} \in \mathbb{R}^{d_h}$:
   $$\hat{Q}_{t,m} = \operatorname{RMSNorm}(Q_{t,m}; q_{\text{norm}}), \qquad \hat{K}_{t,g} = \operatorname{RMSNorm}(K_{t,g}; k_{\text{norm}})$$
   **NeoX Half-Split RoPE** (`rotate_half`, $\theta = 10{,}000.0$) rotates the first and second halves $(u_1, u_2) \in \mathbb{R}^{d_h/2} \times \mathbb{R}^{d_h/2}$ of each head at position $p$:
   $$\operatorname{RoPE}(u, p) = \begin{bmatrix} u_1 \odot \cos(p \omega) - u_2 \odot \sin(p \omega) \\ u_2 \odot \cos(p \omega) + u_1 \odot \sin(p \omega) \end{bmatrix}, \qquad \omega_k = \theta^{-2k / d_h}$$
   Causal **FlashAttention-2** maps each query head $m$ to KV head $g = \lfloor m / (H_q / H_{kv}) \rfloor$ using online softmax tiling in SRAM with $O(N)$ HBM footprint:
   $$a^{(\ell)} = \operatorname{FlashAttn2}_{\text{causal}}(\operatorname{RoPE}(\hat{Q}), \operatorname{RoPE}(\hat{K}), V) W_O^\top, \qquad u^{(\ell)} = x^{(\ell)} + a^{(\ell)}$$

4. **SwiGLU Feed-Forward Sublayer** ($d_{\text{ff}} \in \{2048, 2688\}$):
   $$z = \operatorname{RMSNorm}(u^{(\ell)}; \gamma_{\text{ffn}}^{(\ell)})$$
   $$x^{(\ell+1)} = u^{(\ell)} + \Big(\operatorname{SiLU}(z W_{\text{gate}}^\top) \odot (z W_{\text{up}}^\top)\Big) W_{\text{down}}^\top, \qquad \operatorname{SiLU}(s) = \frac{s}{1 + e^{-s}}$$

5. **Final Norm, Tied LM Head & Fused Chunked Cross-Entropy**:
   $$\hat{y} = \operatorname{RMSNorm}(x^{(L)}; \gamma_{\text{final}}), \qquad \text{logits} = \hat{y} W_{\text{emb}}^\top \in \mathbb{R}^{T \times V}$$
   During training, `fused_cross_entropy_fwd_bwd` computes online log-sum-exp directly in-place without materializing an FP32 `[B, T, V]` gradient copy, and masks tokens where `target == -100` (`special_tokens::IGNORE_INDEX`) for SFT assistant-only supervision.

### 2.2 Exact Parameter Verification

Every parameter count is computed deterministically by `ModelConfig::estimate_params()` in [`include/flint/config.hpp`](../../include/flint/config.hpp):

```cpp
u64 estimate_params() const noexcept {
    const u64 embed = static_cast<u64>(vocab_size) * d_model;
    const u64 q_w   = static_cast<u64>(q_dim()) * d_model;
    const u64 k_w   = static_cast<u64>(kv_dim()) * d_model;
    const u64 v_w   = static_cast<u64>(kv_dim()) * d_model;
    const u64 o_w   = static_cast<u64>(d_model) * q_dim();
    const u64 ffn_w = 3ULL * static_cast<u64>(d_ff) * d_model;
    const u64 norms = 2ULL * d_model + (use_qk_norm ? 2ULL * head_dim : 0ULL);
    const u64 per_layer = q_w + k_w + v_w + o_w + ffn_w + norms;
    const u64 lm_head = tie_embeddings ? 0ULL : embed;
    return embed + static_cast<u64>(n_layers) * per_layer + d_model + lm_head;
}
```

| Component | Formula | Flint-125M Exact Count | Flint-320M Exact Count |
| :--- | :--- | ---: | ---: |
| Tied Token Embedding (`embed.weight`) | $V \times D$ | `25,165,824` | `29,360,128` |
| Attention Projections per Layer ($W_Q, W_K, W_V, W_O$) | $2D^2 + 2D(H_{kv}d_h)$ | `1,376,256` | `1,835,008` |
| SwiGLU FFN per Layer ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$) | $3 \times D \times d_{\text{ff}}$ | `4,718,592` | `7,225,344` |
| Norms per Layer (`attn_norm`, `ffn_norm`, `q_norm`, `k_norm`) | $2D + 2d_h$ | `1,664` | `1,920` |
| Total per Transformer Block | $\text{Attn} + \text{FFN} + \text{Norms}$ | `6,096,512` | `9,062,272` |
| All $L$ Transformer Blocks | $L \times \text{Block}$ | `97,544,192` | `289,992,704` |
| Final RMSNorm (`final_norm.weight`) | $D$ | `768` | `896` |
| **Grand Total (Tied LM Head = 0 extra)** | — | **`122,710,784` (`122.71M`)** | **`319,353,728` (`319.35M`)** |

### 2.3 End-to-End Tensor & Precision Flow

```mermaid
flowchart LR
    A["Input IDs (uint16 [B, T])"] --> B["Embedding Lookup (BF16 [B, T, D])"]
    B --> C["Block x N: Pre-RMSNorm + GQA + QK-Norm + RoPE + FA-2"]
    C --> D["Block x N: Fused Residual + Pre-RMSNorm + SwiGLU"]
    D --> E["Final RMSNorm + Tied LM Head (BF16)"]
    E --> F["Fused Chunked Cross-Entropy (FP32 LSE, ignore_index=-100)"]
    F --> G["Backward Pass: BF16 dAct / FP32 dWeight Accum"]
    G --> H["Fused AdamW (FP32 Master + m, v -> BF16 Weights)"]
```

---

## 3. Zero-Copy Binary Format Contracts (`include/flint/format.hpp`)

Because FlintLM runs without Python pickle, Safetensors, or SentencePiece protobufs, all cross-stage artifacts use tightly packed little-endian binary headers with compile-time `static_assert` size checks.

### 3.1 Immutable Special Token Contract (`include/flint/types.hpp`)

The first 8 token IDs are frozen across data cleaning, BPE training, SFT ChatML masking, DPO, and HTTP SSE serving:

| ID | Canonical String | Constant Name | Purpose |
| :-: | :--- | :--- | :--- |
| `0` | `<\|endoftext\|>` | `special_tokens::EOT` | Document separator in pretraining `.fbin` shards & EOS stop token |
| `1` | `<\|pad\|>` | `special_tokens::PAD` | Sequence padding token |
| `2` | `<\|im_start\|>` | `special_tokens::IM_START` | ChatML turn open delimiter |
| `3` | `<\|im_end\|>` | `special_tokens::IM_END` | ChatML turn close delimiter (included in SFT assistant loss) |
| `4` | `<\|system\|>` | `special_tokens::SYSTEM` | ChatML system role header |
| `5` | `<\|user\|>` | `special_tokens::USER` | ChatML user role header |
| `6` | `<\|assistant\|>` | `special_tokens::ASSISTANT` | ChatML assistant role header (loss unmask trigger) |
| `7` | `<\|reserved_7\|>` | `special_tokens::RESERVED_7` | Reserved slot for future tool/reasoning extensions |

> **ChatML SFT Sequence Template**: `<|im_start|><|role|>content<|im_end|>\n` — every non-assistant token carries label `-100` (`special_tokens::IGNORE_INDEX`).

### 3.2 `.fbin` Token Shard Format (64-Byte Header)

Designed for direct `mmap()` streaming by the asynchronous Pinned Memory DataLoader:

| Byte Offset | Size | Field | Type | Contract |
| :---: | :---: | :--- | :---: | :--- |
| `0..7` | `8 B` | `magic` | `char[8]` | `"FLNTBIN1"` |
| `8..11` | `4 B` | `version` | `u32` | `1` |
| `12..15` | `4 B` | `vocab_size` | `u32` | `32768` |
| `16..23` | `8 B` | `num_tokens` | `u64` | Count of trailing `uint16_t` token IDs |
| `24..27` | `4 B` | `dtype` | `u32` | `1` (`FBIN_DTYPE_UINT16`) |
| `28..31` | `4 B` | `flags` | `u32` | Bitmask (`DOC_BOUNDARIES = 1<<0`, `SFT_PACKED = 1<<1`) |
| `32..63` | `32 B` | `reserved` | `u8[32]` | Zero-filled (`sizeof(FbinHeader) == 64`) |
| `64..end` | `2 * num_tokens` | `tokens[]` | `u16[]` | Contiguous raw token stream |

### 3.3 `.ftok` Byte-Level BPE Tokenizer Format

Four sequential packed regions (`FtokHeader` = `64 B`, `FtokMergeRule` = `16 B`, `FtokVocabEntry` = `8 B`):

1. **`FtokHeader` (64 B)**: `magic="FLNTTOK1"`, `version=1`, `vocab_size=32768`, `num_merges`, `num_special=8`, `flags` (`FTOK_FLAG_BYTE_LEVEL=1`), `vocab_table_bytes`, `reserved[32]`.
2. **`FtokMergeRule[num_merges]` (`16 B` each)**: `{left_id, right_id, merged_id, rank}` ordered by ascending merge priority (`0 .. num_merges-1`).
3. **`FtokVocabEntry[vocab_size]` (`8 B` each)**: `{offset, length, flags}` (`NORMAL`, `SPECIAL`, `RAW_BYTE`).
4. **Raw Token Byte Pool (`vocab_table_bytes`)**: Exact UTF-8 / raw byte sequences indexed by `offset` and `length`.

### 3.4 `.flint` Unified Zero-Copy Weight Format (256-Byte Aligned)

Supports **BF16**, **INT8 Per-Channel**, and **W4A16 Group-Wise** models in one `mmap()`-friendly layout:

- **`FlintHeader` (128 B)**: `magic="FLINTW01"`, `version=1`, `weight_dtype` (`BF16=1`, `INT8=3`, `W4A16=4`), `quant_group_size` (`0` or `128`), `num_tensors`, full architecture metadata (`vocab_size..rms_norm_eps`, `arch_flags`), `data_offset` (256B aligned), `total_file_bytes`.
- **`FlintTensorEntry[num_tensors]` (128 B each)**: `name[64]`, `dtype`, `ndim`, `shape[4]` (Row-Major `[out, in]`), `byte_offset` (relative to `data_offset`, 256B aligned), `byte_size`, `quant_group_size`.
- **Canonical Tensor Naming & Quantization Packing**:
  - Unquantized / Norms / Embeddings (always BF16): `embed.weight`, `layers.{i}.attn_norm.weight`, `layers.{i}.attn.q_norm.weight`, `layers.{i}.attn.k_norm.weight`, `layers.{i}.ffn_norm.weight`, `final_norm.weight`.
  - Linear Layers (`attn.{wq,wk,wv,wo}`, `ffn.{w_gate,w_up,w_down}`):
    - **BF16**: `<prefix>.weight` (`bf16[N, K]`).
    - **INT8 Per-Channel**: `<prefix>.weight` (`int8[N, K]`) + `<prefix>.scale` (`fp32[N]`).
    - **W4A16 Group-128**: `<prefix>.weight` (`uint32[N, K/8]`, packing 8× `uint4` per `uint32`) + `<prefix>.scale` (`bf16[N, K/128]`) + optional `<prefix>.zero` (`bf16[N, K/128]`; omitted implies symmetric `zero = 8`).

### 3.5 `.fckpt` Training Resume Checkpoint (256-Byte Header)

Stores deterministic resume state (`step`, `tokens_seen`, `data_cursor`, `rng_seed`, `best_val_loss`, `last_train_loss`) followed by 256B-aligned contiguous **FP32 Master Weights**, **AdamW First Moment (`m`)**, and **AdamW Second Moment (`v`)** — enabling bit-exact training resumption after interruption.

---

## 4. Static 15 GiB VRAM Engineering & Multi-GPU Profiles

<p align="center">
  <img src="../assets/vram_layout_15gb.svg" alt="Static 15 GiB VRAM Budget and MemoryArena Layout" width="100%"/>
</p>

### 4.1 Analytical Pretraining Memory Budget (`configs/vram_16g.conf`, `B = 4`, `T = 2048`)

FlintLM tracks every allocated byte via `VramAllocationBreakdown` (`include/flint/tensor.hpp`). With **BF16 active weights** and **FP32 master weights, gradients, and AdamW moments**, static training states consume exactly **$2 + 4 + 4 + 8 = 18\text{ bytes/param}$**:

| Memory Region | Formula | Flint-125M (`122.71M`) | Flint-320M (`319.35M`) |
| :--- | :--- | :---: | :---: |
| BF16 Model Weights | $2N$ | `0.23 GiB` (`234 MiB`) | `0.59 GiB` (`609 MiB`) |
| FP32 Master Weights | $4N$ | `0.46 GiB` (`468 MiB`) | `1.19 GiB` (`1,218 MiB`) |
| FP32 AdamW Moments (`m`, `v`) | $8N$ | `0.91 GiB` (`936 MiB`) | `2.38 GiB` (`2,436 MiB`) |
| FP32 Accumulated Gradients | $4N$ | `0.46 GiB` (`468 MiB`) | `1.19 GiB` (`1,218 MiB`) |
| **Subtotal: Static Training States** | **$18N$** | **`2.06 GiB`** | **`5.35 GiB`** |
| Checkpointed Layer Inputs ($L$ boundaries) | $L \cdot B \cdot T \cdot D \cdot 2\text{ B}$ | `0.19 GiB` (`192 MiB`) | `0.44 GiB` (`448 MiB`) |
| Single-Layer Recompute + FA-2 + Chunked CE | Transient peak | `~1.46 GiB` | `~2.01 GiB` |
| cuBLASLt Workspace + CUDA Runtime Context | Fixed overhead | `~0.95 GiB` | `~1.10 GiB` |
| **Analytical Total (Safe Target `14.0 GiB`)** | — | **`~4.66 GiB`** | **`~8.90 GiB`** |

> **Why Fused Chunked Cross-Entropy Matters:** Materializing FP32 logits + FP32 `dlogits` for `[B=4, T=2048, V=32768]` would consume $2 \times 8192 \times 32768 \times 4\text{ B} = \mathbf{2.0\text{ GiB}}$ on its own (`4.0 GiB` at `B=8`). Writing BF16 gradients in-place (`dlogits == logits`) inside a chunked online-softmax kernel eliminates that entire spike.

> **Why Activation Checkpointing Matters:** Without checkpointing, storing full intermediate Attention + SwiGLU activations across 32 layers at `B=4, T=2048` would exceed `14 GiB` alone. Saving only layer input boundaries (`448 MiB`) and recomputing one layer at a time during backward trades ~25% extra FLOPs for a **> 6× reduction in activation VRAM**.

### 4.2 Inference Paged KV Cache Calculation

In [`include/flint/model.hpp`](../../include/flint/model.hpp), `PagedKVCacheSpec` lays out K and V blocks as `[num_blocks, n_kv_heads, block_size=16, head_dim=64]` in BF16:

$$\text{Bytes/Token} = L \times 2_{\text{K,V}} \times H_{kv} \times d_h \times 2\text{ B}$$

- **Flint-125M**: $16 \times 2 \times 2 \times 64 \times 2 = \mathbf{8\text{ KiB/tok}}$ (`16.00 MiB` for 2K tokens; `128.00 MiB` for default `1024 blocks = 16,384` slots).
- **Flint-320M**: $32 \times 2 \times 2 \times 64 \times 2 = \mathbf{16\text{ KiB/tok}}$ (`32.00 MiB` for 2K tokens; `256.00 MiB` for default `1024 blocks = 16,384` slots).

---

## 5. Production Co-Tenancy Safety: `NvmlGuard` Code Deep Dive

Training on a shared GPU (like a 96 GB Blackwell workstation also serving online inference workloads) demands hard runtime guardrails rather than good intentions. [`src/common/nvml_guard.cpp`](../../src/common/nvml_guard.cpp) implements three layers of protection:

### 5.1 Zero-Dependency Dynamic NVML Loading
Instead of hard-linking `-lnvidia-ml` (which breaks compilation on macOS or CPU-only Linux containers), `NvmlGuard::init()` dynamically loads `libnvidia-ml.so.1` via `dlopen()` + `dlsym()`. When no NVIDIA driver is present, it degrades gracefully to CPU-only mode without aborting config/data/tokenizer workflows.

### 5.2 Compile-Time & Init-Time 15 GiB Hard Clamping
In [`include/flint/types.hpp`](../../include/flint/types.hpp), `HARD_VRAM_LIMIT_MB = 15360` (`15 GiB`) and `DEFAULT_VRAM_BUDGET_MB = 14336` (`14 GiB`). On init, unless `FLINT_ALLOW_HIGH_VRAM=1` is explicitly exported on a dedicated single-tenant GPU, `NvmlGuard::init()` both **forces `cfg_.enforce_hard_cap = true`** (preventing any config file from bypassing the ceiling with `enforce_hard_cap = false`) and **clamps `max_vram_mb` to `15,360 MiB`**:

```cpp
if (!allow_high_vram_override()) {
    if (!cfg_.enforce_hard_cap) {
        cfg_.enforce_hard_cap = true; // Cannot disable hard cap on shared hosts
    }
    if (target_mb > HARD_VRAM_LIMIT_MB) {
        target_mb = HARD_VRAM_LIMIT_MB; // Clamp to 15,360 MiB (15 GiB)
    }
}
```

### 5.3 Pre-Allocation Gate & Step-Level Polite Yielding

Before every static arena allocation, `check_allocation_allowed(requested_bytes, current_allocated_bytes)` enforces **three simultaneous invariants**:
1. Projected arena size ≤ `effective_max_vram_bytes_` (default ≤ 14–15 GiB).
2. NVML `self_vram_bytes + requested_bytes` ≤ `effective_max_vram_bytes_`.
3. NVML `free_vram_bytes` ≥ `requested_bytes + min_system_free_bytes_` (default `4,096 MiB` preserved for co-located services).

Between optimizer steps, `yield_if_needed()` dynamically queries per-PID GPU compute utilization via `nvmlDeviceGetProcessUtilization` (commit `bd6b4e0`), cleanly separating `self_sm_util_pct` from `other_sm_util_pct` (falling back to device-wide `gpu_util_pct` only when the driver does not expose per-process samples). This fixes a subtle real-world pitfall discovered during initial `kzhy` profiling: reading whole-card `gpu_util_pct` right after a training step mistakes FlintLM's own 100% SM burst for co-located production traffic and wastes 600 ms sleeping on an otherwise idle card. With per-PID separation, FlintLM runs at full speed when co-located services are idle while immediately yielding whenever `other_sm_util_pct >= yield_other_util_pct` or `free_vram < min_system_free_mb`:

```mermaid
flowchart TD
    S["End of Optimizer Step: yield_if_needed()"] --> Q["Query NVML (other_sm_util_pct via ProcessUtil, free_vram)"]
    Q --> C1{"free_vram < min_system_free_mb?"}
    C1 -- "Yes (Low Headroom)" --> Y1["Sleep min(max_yield, max(4x base, 1000ms))"]
    C1 -- "No" --> C2{"other_procs > 0 AND other_sm_util >= 85%?"}
    C2 -- "Yes (Heavy Contention)" --> Y2["Sleep min(max_yield, 3x base)"]
    C2 -- "No" --> C3{"other_procs > 0 AND other_sm_util >= 70%?"}
    C3 -- "Yes (Moderate)" --> Y3["Sleep min(max_yield, 2x base)"]
    C3 -- "No" --> C4{"other_procs > 0 AND other_sm_util >= yield_other_util_pct?"}
    C4 -- "Yes (Light)" --> Y4["Sleep base yield_sleep_ms (200ms)"]
    C4 -- "No (Other Procs Idle)" --> N["Return 0ms — Continue Immediately"]
```

---

## 6. Multi-Arch Build System & Unified CUDA Kernel Contract

### 6.1 Multi-Architecture `Makefile`

[`Makefile`](../../Makefile) automatically adapts to the host environment with strict warning hygiene (`-std=c++20 -O3 -Wall -Wextra -Wpedantic`):
- **Auto-Detection**: Queries `nvidia-smi --query-gpu=compute_cap` to set `ARCH=sm_XX` (falling back to `sm_80` if headless without GPU access).
- **Blackwell Accelerated Override**: `make ARCH=sm_120a` generates `-gencode arch=compute_120a,code=sm_120a` for architecture-specific Blackwell instructions.
- **Portable Multi-Arch Fatbin**: `make ARCH_ALL=1` bundles `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120` cubins plus `compute_120` PTX for forward compatibility.
- **CPU-Only Build**: `make CPU_ONLY=1` disables `nvcc` and builds pure C++20 tools cleanly on Linux or macOS.

### 6.2 Global Kernel Contract (`include/flint/kernels.hpp`)

All kernels in `namespace flint::kernels` adhere to five strict invariants so `src/kernels/*` and `src/model/*` compose with zero impedance mismatch:
1. **BSHD Layout**: Attention, QK-Norm, and RoPE operate directly on `[B, T, n_heads, head_dim]` — zero transposes between linear GEMMs and FlashAttention-2.
2. **Row-Major Weights**: Every Linear weight is stored `[out_features, in_features]` (`Y = X @ W^T`).
3. **Zero Hidden Allocations / Syncs**: No kernel wrapper may call `cudaMalloc` or `cudaDeviceSynchronize`; all scratchpads come from caller-managed static arenas and accept `cudaStream_t`.
4. **CUDA Graph Compatibility**: Single-token decode kernels (`rope_forward`, `paged_kv_cache_append`, `flash_decoding_paged`) read dynamic positions/lengths/block tables from **device pointers** (`const int32_t*`), allowing one captured CUDA Graph to replay across arbitrary sequence lengths without recapture.
5. **FP32 Parameter Gradient Accumulation**: `embedding_backward`, `rmsnorm_backward`, and `gemm_bf16_fp32_out` accumulate directly into FP32 `dweight` buffers, preserving precision across 16–32 gradient accumulation micro-steps and tied embedding/LM-head gradients.

---

## 7. Reproduction Commands, Expected Output & Troubleshooting

### 7.1 Exact Reproduction Steps (Milestone 0)

```bash
# 1. Inspect detected compiler & GPU compute capability
make info

# 2. Build the unified `flint` binary
make -j$(nproc)
# (On Blackwell RTX PRO 6000 / B200, optionally use: make ARCH=sm_120a -j$(nproc))

# 3. Execute full Milestone 0 verification suite
make test-m0
```

### 7.2 Expected Output Reference

Running `make test-m0` executes `version`, validates all four model + VRAM configuration overlays, and verifies that `NvmlGuard` actively rejects an over-cap (`> 15 GiB`) allocation while allowing a safe `12,288 MiB` simulated request:

```text
FlintLM 0.1.0-m0 | arch=sm_120 | CUDA_TYPES=1
Binary Contracts: FbinHeader=64B, FtokHeader=64B, FlintHeader=128B, FlintTensorEntry=128B, FckptHeader=256B
Special Tokens (8): 0=<|endoftext|> 1=<|pad|> 2=<|im_start|> 3=<|im_end|> 4=<|system|> 5=<|user|> 6=<|assistant|> 7=<|reserved_7|>
Safety Ceiling: default_budget=14336 MiB, hard_cap=15360 MiB (15 GiB)

[OK] Config validated (2 file(s))
Model: flint-320m (319.354M params, L=32, D=896, H=14, KV=2, Hd=64, FF=2688, V=32768, Seq=2048, QK-Norm=on, Tied=on)
Train: micro_bs=4, grad_accum=32, seq_len=2048, tokens/step=262144, ckpt=on, bf16=on
Guard: device=0, max_vram_mb=14336 (hard_cap<=15360 MiB default), min_free_mb=4096, yield=on (util>=50%)
Paged KV Cache (1024 blocks x 16 tok): 256.00 MiB (16.00 KiB/tok)

[PASS] Over-cap allocation rejected: VRAM budget exceeded: requested=15360 MiB ... > cap=14336 MiB
[ALLOW] Simulated allocation (12288 MiB): within budget & headroom
[PASS] Self VRAM within budget.
```

*(On CPU-only hosts compiled with `make CPU_ONLY=1`, `check-gpu` prints `GPU[NVML unavailable: CPU-only or driver not loaded]` while still exercising and passing the static `15 GiB` budget rejection gate.)*

> **Verified Milestone 0 Hardware Check (`kzhy`, commit `dfa0da1`)**: Built with `g++ 13.3` + `nvcc 13.2.51` with **0 errors / 0 warnings** across auto-detected `sm_120`, `ARCH=sm_120a`, and `ARCH_ALL=1`. `./build/flint check-gpu` detected `NVIDIA RTX PRO 6000 Blackwell` (`188 SMs`, `128 MiB L2`, `95.59 GiB` VRAM with `67.94 GiB` used across 9 co-located host processes and `26.89 GiB` free), rejected the over-15 GiB allocation probe, and exited with zero residual VRAM.

### 7.3 Troubleshooting

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| `nvcc: not found` when running `make` | CUDA installed outside `/usr/local/cuda` or CPU-only host | Pass `make CUDA_HOME=/path/to/cuda` or build CPU tools via `make CPU_ONLY=1`. |
| `nvcc fatal : Unsupported gpu architecture 'sm_120a'` | Older CUDA toolkit (< 12.8) does not know Blackwell `sm_120a` | Upgrade to CUDA 12.8+/13.x or override `make ARCH=sm_89` / `make ARCH=sm_90` matching your GPU. |
| `NvmlGuard Clamping requested max_vram_mb=22528 MiB to 15360 MiB` | Shared-host 15 GiB safety guardrail is active by default | Intended safety behavior! Only on a dedicated single-tenant 24 GB+ GPU, run `FLINT_ALLOW_HIGH_VRAM=1 ./build/flint ...`. |
| `Insufficient GPU headroom for co-located services` | Host free VRAM is below `requested + min_system_free_mb` (`4096 MiB`) | Wait for co-located jobs to release memory, switch to `configs/vram_8g.conf`, or adjust `min_system_free_mb` on dedicated machines. |
| `ModelConfig validation failed: d_model must be a non-zero multiple of 64` | Custom `.conf` violates Tensor Core / RoPE alignment invariants | Ensure `d_model` and `d_ff` are multiples of `64`, `n_heads % n_kv_heads == 0`, `n_heads * head_dim == d_model`, and `max_seq_len % 16 == 0`. |
| `subcommand 'train' is not linked in this build yet` | Binary compiled at Milestone 0 before engine/data modules were added | Pull the corresponding milestone commit or check `make info` to verify `CPP_SRCS` / `CU_SRCS` discovery. |

---

**Next Chapter:** [Chapter 02 — 24-Core Pure C++20 Data Cleaning, Deduplication & Mixing →](02-data-pipeline.md)
