# Chapter 04 — Hand-Tuned Blackwell & Multi-Arch CUDA Kernels

**English** | [**简体中文**](../zh-CN/04-cuda-kernels.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & Kernel Inventory

High-level frameworks hide dozens of small elementwise launches, intermediate memory round-trips, and temporary buffers behind automatic differentiation graphs. In **FlintLM**, every forward, backward, quantization, optimizer, and sampling operation in the Transformer lifecycle is written directly in native CUDA C++ across **12 self-contained files** under `src/kernels/` — compiling cleanly with zero warnings across `sm_80` (Ampere), `sm_86`, `sm_89` (Ada), `sm_90` (Hopper), and `sm_120 / sm_120a` (Blackwell).

All kernels obey five rigid engineering constraints defined in [`include/flint/kernels.hpp`](../../include/flint/kernels.hpp):
1. **Zero Hidden Allocations or Host Syncs**: No launcher may call `cudaMalloc` or `cudaDeviceSynchronize`; every scratchpad is sliced from static `MemoryArena`.
2. **BSHD Zero-Transpose Layout**: Attention, QK-Norm, and RoPE share `[B, T, n_heads, head_dim]` directly with GEMM projections.
3. **128-Bit Vectorized Memory Access**: Elementwise, norm, cross-entropy, AdamW, and decode GEMV kernels saturate L2 and DRAM bandwidth via `uint4` (`8× BF16`), `int4` (`16× INT8`), and `float4` (`4× FP32`) transactions.
4. **FP32 Lossless Accumulation**: Reductions, online softmax LSE, master weights, and parameter gradient buffers (`dweight`) accumulate in FP32 to prevent BF16 drift across 16–32 gradient accumulation steps.
5. **CUDA Graph Compatibility**: Every decode kernel reads dynamic positions, sequence lengths, and KV page tables through **device pointers**, enabling single-shot CUDA Graph capture and zero-rebuild replay.

| Source File | Kernels Implemented | Precision Strategy | Key Optimization |
| :--- | :--- | :--- | :--- |
| `src/kernels/cuda_utils.cuh` | `Bf16Vec8`, warp/block reductions, `OnlineSoftmaxState` | BF16 I/O + FP32 math | 128-bit `uint4` pack/unpack, `__shfl_xor_sync` |
| `src/kernels/embedding.cu` | `embedding_forward`, `embedding_backward` | BF16 act / FP32 `dweight` | Supports tied `embed` + `lm_head` grad accumulation |
| `src/kernels/rmsnorm.cu` | `rmsnorm_*`, `fused_residual_rmsnorm_*` | BF16 I/O / FP32 variance | Warp-per-row (`dim=64` QK-Norm) + Vec8 single-pass (`dim=768/896`) |
| `src/kernels/rope.cu` | `rope_forward`, `rope_backward` | In-place BF16 + FP32 trig | NeoX `rotate_half`, device `pos_ids` for Graph decode |
| `src/kernels/swiglu.cu` | `swiglu_*`, `swiglu_fused_gate_up_*` | BF16 I/O + FP32 SiLU | 128-bit Vec8 fused `SiLU(g) * u` forward & backward |
| `src/kernels/flash_attn.cu` | `flash_attn_{fwd,bwd}`, `paged_kv_cache_append`, `flash_decoding_paged` | BF16 Tensor Core + FP32 LSE | 4-Warp register-resident WMMA (`0 B spill`), GQA, 16-split FlashDecoding |
| `src/kernels/cross_entropy.cu` | `fused_cross_entropy_fwd_bwd` | BF16 logits + FP32 online LSE | `O(1)` extra VRAM, in-place `dlogits==logits`, `ignore_index=-100`, DPO scales |
| `src/kernels/gemm.cu` | `gemm_bf16`, `gemm_bf16_fp32_out` | BF16 TC → BF16 or FP32 out | cuBLASLt heuristic cache + swappable `cp.async` double-buffered WMMA |
| `src/kernels/gemv_decode.cu` | `gemv_bf16`, `gemv_int8_per_channel`, `gemv_w4a16_groupwise` | BF16 / INT8 / W4A16 → BF16 | Warp-per-row 128-bit loads + register `M_BATCH` reuse |
| `src/kernels/quant.cu` | `quantize_bf16_to_int8`, `quantize_bf16_to_w4a16` | Offline symmetric/group quant | Row-wise absmax INT8 + group-128 `8×u4` packing into `uint32` |
| `src/kernels/adamw.cu` | `grad_norm_sq_accumulate`, `adamw_step_fused` | FP32 master/m/v → BF16 shadow | Device-side grad clip (zero host sync) + `float4` Vec4 |
| `src/kernels/sampling.cu` | `apply_repetition_penalty`, `sample_top_k_top_p_min_p` | BF16 logits + FP32 softmax | Fused temperature, Top-K, Top-P, Min-P & Philox/SplitMix RNG |

---

## 2. Verified Blackwell Benchmark Summary (`sm_120 / sm_120a`)

All numbers below were measured on `kzhy` (**NVIDIA RTX PRO 6000 Blackwell**, 188 SMs, 128 MiB L2 cache, CUDA `13.2.51`, `g++ 13.3`) using `./build/bench_kernels` on exact **Flint-320M** tensor shapes (`B=4, T=2048, D=896, H=14, H_kv=2, d_h=64, d_ff=2688, V=32768`).

<p align="center">
  <img src="../assets/kernel_ncu_profile.svg" alt="Figure 5: Blackwell CUDA Kernel Speedups, Memory Bandwidth, Compute Throughput, and Quantized Decode Latency" width="100%"/>
</p>

### 2.1 Complete Kernel Performance Table (Idle Exclusive GPU unless noted)

| Kernel & Shape (Flint-320M) | Baseline Implementation | FlintLM Optimized Kernel | Speedup | Measured Throughput / Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Fused Res + RMSNorm Fwd** (`8192×896`) | Naive 2-kernel: `0.4741 ms` (`123.9 GB/s`) | Fused Vec8: **`0.0106 ms`** | **44.90×** | **`5,563.9 GB/s`** (L2-Hot); Bwd `0.0424 ms` (`1,386.3 GB/s`) |
| **Fused NeoX RoPE Fwd** (`B=4,T=2048,14:2,D=64`) | — | In-place Fused: **`0.0112 ms`** | — | **`2,987.1 GB/s`** (L2-Hot, zero extra buffer) |
| **Fused SwiGLU Fwd** (`8192×2688`) | Naive scalar: `0.0494 ms` (`2,676.0 GB/s`) | Fused Vec8: **`0.0216 ms`** | **2.29×** | **`6,129.4 GB/s`** (L2-Hot); Bwd `0.1168 ms` (`1,885.5 GB/s`) |
| **Fused Online Cross-Entropy** (`N=2048,V=32768`) | Naive FP32 (`+256 MiB` tmp): `0.8126 ms` | Fused Online (`0 MiB` tmp): **`0.1721 ms`** | **4.72×** | **`1,559.6 GB/s`**, in-place `dlogits == logits` |
| **BF16 GEMM (Hand WMMA)** (`4096×2688×896`) | Naive SIMT: `11.3157 ms` (`1.74 TFLOPS`) | `cp.async` Double-Buf WMMA: **`0.1006 ms`** | **112.43×** | **`196.04 TFLOPS`** (**67.3%** of cuBLASLt!) |
| **BF16 GEMM (cuBLASLt)** (`4096×2688×896`) | Naive SIMT: `11.3157 ms` (`1.74 TFLOPS`) | cuBLASLt Cached: **`0.0678 ms`** | **167.00×** | **`291.17 TFLOPS`** (default production path) |
| **Decode LMHead (`M=1`, L2-Hot)** (`32768×896`) | cuBLASLt BF16: `0.0123 ms` | BF16 `0.0107` / INT8 **`0.0095`** / W4A16 `0.0099 ms` | **1.15–1.29×** | Hand BF16 hits **`5,506 GB/s`** |
| **Decode 64L Cold-DRAM** (`294 MiB > 128 MiB L2`) | BF16 Vec8: `0.2755 ms` (`1,120.7 GB/s`) | INT8 `0.2080 ms` / W4A16 **`0.1589 ms`** | **1.32× / 1.73×** | True GDDR7 DRAM bandwidth savings from quantization |
| **FlashDecoding Paged** (`T=2048, GQA 14:2`) | 1 split: `0.2714 ms` | 16 splits: **`0.0225 ms`** | **12.08×** | Device-pointer `block_table` / `seq_lens` (CUDA Graph safe) |
| **Fused AdamW Step** (`16M params`) | — | Fused Vec4: **`0.3161 ms`** | — | **`1,592.3 GB/s`** (~**89%** of Blackwell GDDR7 peak) |
| **FlashAttn-2 v1 (Idle)** (`B=4, T=1024 / 2048`) | Naive $O(N^2)$ `T=1024`: `3.8606 ms` | v1 Fwd `T=1024`: `0.2700 ms` (**14.30×**) | **14.30×** | `T=2048`: Fwd `0.8603 ms` (`34.95 TF`) / Bwd `3.8625 ms` (`19.46 TF`) |
| **FlashAttn-2 v2 (`sm_120a`, 100% GPU Load)\*** | Naive $O(N^2)$ `T=1024`: `8.6736 ms` | v2 Fwd `T=1024`: `0.4012 ms` (**21.62×**) | **21.62×** | `T=2048` Bwd: **`2.6348 ms` (`28.53 TF`, 1.47× vs idle v1!)** |

<sub>\* FlashAttention-2 v2 was profiled while Flint-125M pretraining concurrently saturated the GPU at 100% utilization; even under full contention, v2 backward beat idle v1 by 1.47× (and on Flint-125M `B=8, T=2048` cut backward from `7.62 ms` idle down to `4.43 ms` contended).</sub>

---

## 3. Core Kernel Deep Dives

### 3.1 Fused Residual + RMSNorm & Per-Head QK-Norm (`src/kernels/rmsnorm.cu`)

A naive implementation writes `residual_out = residual_in + delta` to global memory and reads it right back in a second RMSNorm pass. `rmsnorm.cu` eliminates that extra HBM round-trip and dispatches two specialized paths based on `dim`:

- **Warp-per-Row Path (`dim <= 128`, e.g., Per-Head QK-Norm `head_dim = 64`)**: One 32-thread warp owns an entire head vector (only 2 elements per lane). Inputs stay in registers, variance reduces via `__shfl_xor_sync`, and outputs write out directly — **zero shared memory and zero `__syncthreads()`**.
- **Single-Pass Vec8 Block-per-Row Path (`dim = 768 / 896`)**: Each thread loads 8 contiguous BF16 values (`Bf16Vec8`, 128-bit `uint4`) once into a register array `reg_x[]`, computes FP32 sum-of-squares, broadcasts `inv_rms = rsqrtf(mean_sq + eps)`, and multiplies by `weight` without rereading `x` from memory. On Blackwell's 128 MiB L2 cache, this achieves **`5,563.9 GB/s`** (**44.90×** over the naive 2-kernel baseline).

### 3.2 FlashAttention-2 v1 → v2: Solving the GQA Backward Bottleneck (`src/kernels/flash_attn.cu`)

#### Why Online Softmax + SRAM Tiling Matters
Materializing the $[T, T]$ attention score matrix $S = QK^\top / \sqrt{d_h}$ requires $O(N^2)$ HBM reads/writes. FlashAttention-2 partitions $Q$ into blocks of $B_r$ rows and $(K, V)$ into tiles of $B_c$ columns, maintaining running per-row statistics $(m_i, \ell_i)$ in registers:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}}), \qquad \alpha = e^{m_{\text{old}} - m_{\text{new}}}, \qquad P = e^{S_{\text{tile}} - m_{\text{new}}}$$
$$\ell_{\text{new}} = \alpha \ell_{\text{old}} + \sum_j P_j, \qquad O_{\text{new}} = \alpha O_{\text{old}} + P V_{\text{tile}}$$

```mermaid
flowchart LR
    Q["Q Tile [Br=64, D=64] (Pinned in Warp WMMA Frags)"] --> S["WMMA S = Q @ K^T (smem_SP)"]
    K["K Tile [Bc=64, D=64] (128-bit uint4 -> smem_KV)"] --> S
    S --> SM["Register Online Softmax -> BF16 P (Reuse smem_SP)"]
    V["V Tile [Bc=64, D=64] (Reuse smem_KV)"] --> PV["WMMA O = alpha*O + P @ V (smem_O)"]
    SM --> PV
    PV --> OUT["Final Normalize O / l -> Global Out & FP32 LSE"]
```

#### Real Profiling Case Study: `nsys` Bottleneck → v2 4-Warp Register-Resident Redesign
During the first live Flint-125M pretraining profile on `kzhy` (`B=8, T=2048`), `nsys` revealed that **71.3% of total step time** sat inside FlashAttention-2 v1:
- `flash_attn_bwd_dkdv_wmma_kernel`: **35.7%** (`5.50 ms/call`)
- `flash_attn_fwd_wmma_kernel`: **21.9%** (`1.69 ms/call × 2` with checkpointing)
- `flash_attn_bwd_dq_wmma_kernel`: **13.7%** (`2.12 ms/call`)

The root cause was architectural: with GQA `n_kv_heads = 2`, batch size `B = 4` or `8` spawns only `8` or `16` KV heads, starving a 188-SM Blackwell GPU of thread blocks when parallelizing only over `(kv_head, batch)` — while v1's `dKdV` loop also suffered shared-memory transpose traffic and `Bc = 32` rescaling overhead.

**FlashAttention-2 v2 (`head_dim = 64` fast path)** completely redesigned all three kernels into a **4-Warp (128-thread) register-resident WMMA architecture with 0 bytes of local memory spill**:

| Kernel (`sm_120a`, `nvcc --ptxas-options=-v`) | Tile & Warps | Registers | Static Smem | Spill | Key Redesign Wins |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `flash_attn_fwd_wmma64_bc64_kernel` | `Br=64, Bc=64`, 4W | `128` | `44,032 B` | `0 B` | 2× larger `Bc=64` halves `smem_O` rescaling; `smem_KV`/`smem_SP` reuse fits **2 blocks/SM** |
| `flash_attn_bwd_dq_wmma64_reg_kernel` | `Br=64, Bc=32`, 4W | `127` | `33,280 B` | `0 B` | `Q`, `dO`, `dQ` pinned permanently in warp registers → **3 blocks/SM** |
| `flash_attn_bwd_dkdv_wmma64_reg_kernel` | `Bc=32, Br=64`, 4W | `166` | `47,616 B` | `0 B` | `K, V, dK, dV` pinned in registers; computes $S^\top = KQ^\top$ & $dP^\top = V dO^\top$ with **zero transpose**; 2×2 partitioning eliminates GQA wave tail & uses **0 `atomicAdd`** |

Result: On Flint-320M (`B=4, T=2048`), backward latency dropped from `3.8625 ms` (v1 idle) to **`2.6348 ms`** (v2 even under 100% concurrent load — **28.53 TFLOPS, 1.47× faster**). On Flint-125M (`B=8, T=2048`), combined backward fell from `7.62 ms` to **`4.43 ms`** (**29.06 TFLOPS**).

#### Paged FlashDecoding (`flash_decoding_paged`)
At single-token decode (`T_q = 1`), standard attention launches only `B × n_heads` thread blocks (e.g. `14` blocks for `B=1` on Flint-320M — leaving 92% of 188 SMs idle). `flash_decoding_paged` splits the KV context across `num_splits = 16` parallel blocks walking the device-side `block_table` (`block_size = 16`), then reduces partial `(O_s, m_s, l_s)` via log-sum-exp — slashing `T=2048` decode attention from `0.2714 ms` to **`0.0225 ms` (12.08×)**.

### 3.3 Fused Online Chunked Cross-Entropy (`src/kernels/cross_entropy.cu`)

Computing Cross-Entropy over `V = 32,768` in naive FP32 allocates giant `[N, V]` temporary softmax and gradient tensors (`256 MiB` at `N=2048`, up to `2.0 GiB` at `B=4, T=2048` with both FP32 logits and `dlogits`).

`fused_cross_entropy_kernel` assigns one thread block per token row and runs two clean vectorized passes over `logits[row, :]`:
1. **Pass 1 (Single-Pass Online Softmax)**: Streams `Bf16Vec8` (128-bit) chunks, updating `(max_val, sum_exp)` in FP32 and reducing across the block to yield $\text{LSE} = m + \log(\sum e^{z_j - m})$.
2. **In-Place Safe Target Read & Backward Writeback**: Thread 0 reads `row_logits[target]` **before** any thread overwrites `row_dlogits`, records `nll = LSE - z_target`, and broadcasts the effective scale $s_i$ (combining `grad_scale`, `1 / valid_count`, and optional DPO `token_grad_scales[row]`). Every thread then writes its own disjoint columns in-place:
   $$\frac{\partial \mathcal{L}}{\partial z_j} = s_i \cdot \left(e^{z_j - \text{LSE}} - \mathbb{1}[j = y_i]\right)$$
   When `target == -100` (`ignore_index`), Pass 1 is skipped entirely and `dlogits[row, :]` is zeroed with 128-bit stores — enabling exact SFT assistant-only loss masking at **`1,559.6 GB/s` (4.72× faster, 0 MiB extra VRAM)**.

### 3.4 Swappable Tensor Core GEMM: Handcrafted `cp.async` WMMA vs. cuBLASLt (`src/kernels/gemm.cu`)

FlintLM exposes a runtime `GemmBackend` switch so readers can benchmark and study a transparent handcrafted Tensor Core GEMM side-by-side against NVIDIA's closed-source `cuBLASLt`:

- **`GemmBackend::CublasLt` (Default, `291.17 TFLOPS`)**: Wraps `cublasLtMatmul` with a mutex-protected `GemmCacheKey → cublasLtMatmulAlgo_t` heuristic cache so descriptor lookup runs only once per matrix shape.
- **`GemmBackend::HandcraftedWmma` (Educational / Benchmark, `196.04 TFLOPS` = 67.3% of cuBLASLt, 112.43× over SIMT)**:
  - Tiles `WMMA_BM = 128`, `WMMA_BN = 128`, `WMMA_BK = 32` across 8 warps with bank-conflict-free padding (`SMEM_A_STRIDE = 40`, `SMEM_B_STRIDE = 136`).
  - Uses inline PTX `cp.async.cg.shared.global` (16-byte asynchronous DMA on `sm_80+`) with true **software-pipelined double buffering**: while warps execute `wmma::mma_sync` on stage `k`, hardware DMA asynchronously prefetches tile `k + 1` directly from global memory into shared memory without passing through registers.
  - Loads transposed linear weights (`Y = X @ W^T`) directly as `wmma::col_major` fragments — zero shared-memory transpose cost.

### 3.5 Bandwidth-Bound Quantized Decode GEMV (`src/kernels/gemv_decode.cu`)

Single-token autoregressive decoding (`M = 1..8`) has arithmetic intensity $\approx M \ll 100$ FLOPs/byte and is strictly **memory-bandwidth bound**. `gemv_decode.cu` assigns one warp per output row (`N`) with 128-bit coalesced loads along `K`:
- **`gemv_bf16_vec8_kernel`**: Loads `8× BF16` (`uint4`) per lane; beats cuBLASLt on L2-hot LMHead (`0.0107 ms` vs `0.0123 ms`, **`5,506 GB/s`**).
- **`gemv_int8_vec16_kernel`**: Loads `16× INT8` in a single 128-bit `int4` instruction per lane, dequantizing once per output channel via `scales[row]` → **`1.32×` faster** on 294 MiB Cold-DRAM (exceeding Blackwell's 128 MiB L2).
- **`gemv_w4a16_groupwise`**: Unpacks `8× uint4` weights per `uint32` with group-128 BF16 scales → slashes DRAM traffic ~3.5× and reaches **`0.1589 ms` (`1.73×` faster than BF16)** on Cold-DRAM 64-layer sweeps.

### 3.6 Zero-Sync Fused AdamW (`src/kernels/adamw.cu`)

`grad_norm_sq_accumulate` sums $\|\nabla \theta\|_2^2$ directly into a device scalar `d_norm_sq` via `float4` loads. `adamw_step_fused` then computes the global clip factor $\min(1, g_{\max} / \sqrt{\text{norm\_sq}})$ **inside the GPU kernel** — zero `cudaMemcpy` to host — updates FP32 `master`, `m`, `v` with decoupled weight decay, and writes rounded BF16 active weights in one fused pass at **`1,592.3 GB/s` (~89% of GDDR7 peak)**.

---

## 4. Verification Discipline: FP64 GradCheck & Triple Sanitizer

Every kernel in `src/kernels/` is locked down by two automated gates before entering training:

1. **Numerical Accuracy & Central Finite-Difference Gradient Check (`tests/test_kernels.cu`)**:
   - Compares every forward and backward kernel against an independent CPU **FP64** reference implementation.
   - Verifies analytic backward gradients against numerical central finite differences $\frac{L(x+\epsilon) - L(x-\epsilon)}{2\epsilon}$ across RMSNorm, Fused Residual+RMSNorm, QK-Norm, RoPE, SwiGLU, FlashAttention-2 (Causal + GQA), Chunked Cross-Entropy (`ignore_index` + `token_grad_scales`), Embedding, GEMM, INT8/W4A16 Quant/GEMV, AdamW, and CUDA Graph Paged FlashDecoding.
   - **Verified Result**: **`97 PASSED, 0 FAILED`** (FP32 outputs `rel_l2 ~ 1e-8..1e-7`, BF16 outputs `cos >= 0.999996`).
2. **Triple NVIDIA Compute-Sanitizer Audit**:
   - `compute-sanitizer --tool memcheck ./build/test_kernels` → **`0 errors`** (zero out-of-bounds or misaligned global/shared accesses)
   - `compute-sanitizer --tool racecheck ./build/test_kernels` → **`0 hazards (0 errors, 0 warnings)`** (zero shared-memory data races)
   - `compute-sanitizer --tool initcheck ./build/test_kernels` → **`0 errors`** (zero uninitialized device reads)

---

## 5. Exact Reproduction Commands & Troubleshooting

### 5.1 Build, Verify & Benchmark All CUDA Kernels

```bash
# 1. Build kernel test & benchmark binaries (auto-detects GPU SM, or override ARCH=sm_120a)
make -j$(nproc) ARCH=sm_120a build/test_kernels build/bench_kernels

# 2. Optional: inspect exact register & shared memory usage + confirm 0-byte local spills
/usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120a --ptxas-options=-v \
    -Iinclude -DFLINT_HAS_CUDA=1 -c src/kernels/flash_attn.cu -o /tmp/flash_attn_ptxas.o

# 3. Run full 97-case FP64 accuracy, finite-diff gradcheck & CUDA Graph suite
./build/test_kernels

# 4. Run triple compute-sanitizer audit (memcheck, racecheck, initcheck)
/usr/local/cuda/bin/compute-sanitizer --tool memcheck ./build/test_kernels
/usr/local/cuda/bin/compute-sanitizer --tool racecheck ./build/test_kernels
/usr/local/cuda/bin/compute-sanitizer --tool initcheck ./build/test_kernels

# 5. Run Flint-320M / 125M naive-vs-optimized kernel benchmarks
./build/bench_kernels
```

### 5.2 Troubleshooting

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| `ncu` fails with `ERR_NVGPUCTRPERM` | Non-root user lacks `NVreg_RestrictProfilingToAdminUsers=0` kernel permission on shared hosts | Do **not** alter shared host driver permissions. Use `nvcc --ptxas-options=-v` for exact register/smem/spill audits paired with `./build/bench_kernels` CUDA Event timings (or run `ncu` on a personal/root machine). |
| `bench_kernels` bandwidth exceeds GDDR7 peak (`> 5,000 GB/s`) | Single-tensor working set (`< 128 MiB`) fits inside Blackwell's 128 MiB L2 cache | Expected! To measure true off-chip DRAM bandwidth, check the **64-layer Cold-DRAM GEMV** (`294 MiB`) and **16M-param AdamW** benchmarks in `bench_kernels`. |
| `cp.async` PTX error when targeting older GPUs | `cp.async.cg.shared.global` requires Ampere (`sm_80`) or newer | FlintLM targets `sm_80+` (`Makefile` enforces `sm_80/86/89/90/120`); non-`sm_80` fallback uses `uint4` loads under `#if __CUDA_ARCH__ >= 800`. |
| `compute-sanitizer --tool racecheck` runs slowly | `racecheck` instruments every shared-memory instruction | Run `racecheck` specifically on `./build/test_kernels` (small canonical shapes, completes cleanly in seconds) rather than full training loops. |
| Benchmark timings fluctuate on a shared GPU | Another process is concurrently driving SM utilization to 100% | Check `./build/flint status` before benchmarking; re-run during an idle window for pure exclusive latency baselines. |

---

**Navigation:** [← Chapter 03: Byte-Level 32K BPE Tokenizer](03-bpe-tokenizer.md) · *Chapters 05–07 (Pretraining, SFT/DPO Alignment & Quantized Inference Benchmarks) will link here as verified runs complete.*
