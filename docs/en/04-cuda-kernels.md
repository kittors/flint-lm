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
| `src/kernels/rmsnorm.cu` | `rmsnorm_*`, `fused_residual_rmsnorm_*` | BF16 I/O / FP32 variance | `dim=64` Vec2 BF162 QK-Norm + Vec8 single-pass (`dim=768/896`) |
| `src/kernels/rope.cu` | `rope_forward`, `rope_backward` | In-place BF16 + FP32 trig | NeoX `rotate_half`, hardware SFU `__sincosf`, device `pos_ids` |
| `src/kernels/swiglu.cu` | `swiglu_*`, `swiglu_fused_gate_up_*` | BF16 I/O + FP32 SiLU | 128-bit Vec8 fused `SiLU(g) * u` with hardware `__expf` |
| `src/kernels/flash_attn.cu` | `flash_attn_{fwd,bwd}`, `paged_kv_cache_append`, `flash_decoding_paged` | BF16 TC (`mma`) + FP32 LSE | **v3 PTX `mma.m16n8k16` + `ldmatrix` + XOR-Swizzle (`0 B spill`, `192 TF`)**, 16-split FlashDecoding |
| `src/kernels/cross_entropy.cu` | `fused_cross_entropy_fwd_bwd` | BF16 logits + FP32 online LSE | `O(1)` extra VRAM, in-place `dlogits==logits`, `ignore_index=-100`, DPO scales |
| `src/kernels/gemm.cu` | `gemm_bf16`, `gemm_bf16_fp32_out` | BF16 TC → BF16 or FP32 out | Full cuBLASLt descriptor + algo cache (`0` per-call alloc) + `cp.async` WMMA |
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

### 2.1 Complete Kernel Performance Table (Exclusive Idle `sm_120a` GPU, `util = 0%`)

| Kernel & Shape (Flint-320M) | Baseline Implementation | FlintLM Optimized Kernel | Speedup | Measured Throughput / Notes |
| :--- | :--- | :--- | :---: | :--- |
| **Fused Res + RMSNorm Fwd** (`8192×896`) | Naive 2-kernel: `0.4749 ms` (`123.7 GB/s`) | Fused Vec8: **`0.0105 ms`** | **45.41×** | **`5,619.8 GB/s`** (L2-Hot); Bwd `0.0426 ms` (`1,378.4 GB/s`) |
| **Fused NeoX RoPE Fwd** (`B=4,T=2048,14:2,D=64`) | — | In-place `__sincosf`: **`0.0112 ms`** | — | **`2,985.0 GB/s`** (L2-Hot, zero extra buffer) |
| **Fused SwiGLU Fwd** (`8192×2688`) | Naive scalar: `0.0491 ms` (`2,690.2 GB/s`) | Fused Vec8 `__expf`: **`0.0214 ms`** | **2.29×** | **`6,166.4 GB/s`** (L2-Hot); Bwd `0.1153 ms` (`1,909.5 GB/s`) |
| **Fused Online Cross-Entropy** (`N=2048,V=32768`) | Naive FP32 (`+256 MiB` tmp): `0.8121 ms` | Fused Online (`0 MiB` tmp): **`0.1715 ms`** | **4.74×** | **`1,565.6 GB/s`**, in-place `dlogits == logits` |
| **BF16 GEMM (Hand WMMA)** (`4096×2688×896`) | Naive SIMT: `11.3317 ms` (`1.74 TFLOPS`) | `cp.async` Double-Buf WMMA: **`0.1006 ms`** | **112.63×** | **`196.11 TFLOPS`** (**67.1%** of cuBLASLt!) |
| **BF16 GEMM (cuBLASLt)** (`4096×2688×896`) | Naive SIMT: `11.3317 ms` (`1.74 TFLOPS`) | Full Desc+Algo Cache: **`0.0675 ms`** | **168.03×** | **`292.45 TFLOPS`** (zero per-call descriptor alloc) |
| **Decode LMHead (`M=1`, L2-Hot)** (`32768×896`) | cuBLASLt BF16: `0.0123 ms` | BF16 `0.0106` / INT8 **`0.0095`** / W4A16 `0.0098 ms` | **1.16–1.30×** | Hand BF16 hits **`5,523.5 GB/s`** |
| **Decode 64L Cold-DRAM** (`294 MiB > 128 MiB L2`) | BF16 Vec8: `0.2753 ms` (`1,121.6 GB/s`) | INT8 `0.2089 ms` / W4A16 **`0.1590 ms`** | **1.32× / 1.73×** | True GDDR7 DRAM bandwidth savings from quantization |
| **FlashDecoding Paged** (`T=2048, GQA 14:2`) | 1 split: `0.2717 ms` | 16 splits: **`0.0225 ms`** | **12.09×** | Device-pointer `block_table` / `seq_lens` (CUDA Graph safe) |
| **Fused AdamW Step** (`16M params`) | — | Fused Vec4: **`0.3155 ms`** | — | **`1,596.8 GB/s`** (~**89%** of Blackwell GDDR7 peak) |
| **FlashAttn-2 v3 (`sm_120a`, 320M `T=1024`)** | Naive `3.8563` / v1 `0.2700` / v2 `0.2093 ms` | v3 Fwd **`0.0533 ms`** / Bwd **`0.2279 ms`** | **72.47×** (`5.29×` Bwd) | Fwd **`141.1–142.6 TF`** (`3.93×` v2) · Bwd **`82.4–82.9 TF`** |
| **FlashAttn-2 v3 (`sm_120a`, 320M `T=2048`)** | v1 `0.8603 / 3.8625` · v2 `0.6630 / 1.3259 ms` | v3 Fwd **`0.1712 ms`** / Bwd **`0.5788 ms`** | **5.03× / 6.67×** | Fwd **`175.6–176.0 TF`** · Bwd **`129.5–129.9 TF`** (125M **`192.6 / 145.7 TF`**) |

<sub>Note: Measured in an exclusive idle window (`nvidia-smi util=0%`) and independently cross-checked (`< 0.5%` variance; independent re-run hit `142.58 TF`, `176.02 TF`, `192.59 TF`).</sub>

---

## 3. Core Kernel Deep Dives

### 3.1 Fused Residual + RMSNorm & Per-Head QK-Norm (`src/kernels/rmsnorm.cu`)

A naive implementation writes `residual_out = residual_in + delta` to global memory and reads it right back in a second RMSNorm pass. `rmsnorm.cu` eliminates that extra HBM round-trip and dispatches two specialized paths based on `dim`:

- **Warp-per-Row Vec2 Path (`dim = 64`, Per-Head QK-Norm)**: `rmsnorm_forward_dim64_vec2_kernel` assigns one 32-thread warp per head vector with a single coalesced 128-byte `BF162` load/store per warp, reducing variance via `__shfl_xor_sync` — **zero shared memory and zero `__syncthreads()`**.
- **Single-Pass Vec8 Block-per-Row Path (`dim = 768 / 896`)**: Each thread loads 8 contiguous BF16 values (`Bf16Vec8`, 128-bit `uint4`) once into a register array `reg_x[]`, computes FP32 sum-of-squares, broadcasts `inv_rms = rsqrtf(mean_sq + eps)`, and multiplies by `weight` without rereading `x` from memory. On Blackwell's 128 MiB L2 cache, this achieves **`5,619.8 GB/s`** (**45.41×** over the naive 2-kernel baseline).

### 3.2 FlashAttention-2 v1 → v2 → v3: PTX `mma.m16n8k16` Full Register-Resident Engine (`src/kernels/flash_attn.cu`)

#### Why Online Softmax + SRAM Tiling Matters
Materializing the $[T, T]$ attention score matrix $S = QK^\top / \sqrt{d_h}$ requires $O(N^2)$ HBM reads/writes. FlashAttention-2 partitions $Q$ into blocks of $B_r$ rows and $(K, V)$ into tiles of $B_c$ columns, maintaining running per-row statistics $(m_i, \ell_i)$ in registers:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}}), \qquad \alpha = e^{m_{\text{old}} - m_{\text{new}}}, \qquad P = e^{S_{\text{tile}} - m_{\text{new}}}$$
$$\ell_{\text{new}} = \alpha \ell_{\text{old}} + \sum_j P_j, \qquad O_{\text{new}} = \alpha O_{\text{old}} + P V_{\text{tile}}$$

```mermaid
flowchart LR
    Q["Q Tile [64, 64] (Pinned in Registers via ldmatrix.x4)"] --> S["PTX mma.m16n8k16: S = Q @ K^T (0 smem write)"]
    K["Double-Buf K/V (cp.async -> 32 KiB XOR-Swizzle Smem)"] --> S
    S --> SM["In-Register Online Softmax -> BF16 P Frags (0 smem_SP)"]
    K --> PV["ldmatrix.x4.trans V -> PTX mma O += P @ V (Pinned O Regs)"]
    SM --> PV
    PV --> OUT["Final Normalize O / l -> Global Out & FP32 LSE (3 blk/SM)"]
```

#### Three-Generation Evolution Driven by Real `nsys` Profiles (v1 → v2 → v3)
1. **v1 → v2 (`19.5 → 56.7 TFLOPS` Bwd)**: Our first `nsys` profile on `kzhy` revealed **71.3% of step time** inside FlashAttention-2 v1 due to GQA `n_kv_heads = 2` wave tailing and shared-memory transposes. v2 redesigned all three kernels into a 4-Warp register-resident WMMA pipeline (`0 B spill`, `0 atomicAdd`), accelerating `T=2048` backward by **`2.91–3.84×`**.
2. **v2 → v3 (`45.4 → 176.0 TFLOPS` Fwd, `56.7 → 129.9 TFLOPS` Bwd)**: A second `nsys` pass on Flint-320M showed v2's `flash_attn_fwd_wmma64_bc64` still took **22.8% of total GPU time** (`44 TFLOPS`) because WMMA forced `S`, `P`, and `O` fragments to round-trip through shared memory (`44–48 KiB`, capping occupancy at 2 blocks/SM).
   - **FlashAttention-2 v3** (`sm_80..sm_120a` universal inline PTX under `#if __CUDA_ARCH__ >= 800`, with automatic 16B-alignment fallback to v2 WMMA) eliminates **all** `smem_O/S/P` traffic by holding `Q, S, P, O` (Fwd), `Q, dO, dQ` (Bwd dQ), and `K, V, dK, dV` (Bwd dKdV) **100% inside warp registers**, feeding `mma.sync.aligned.m16n8k16` directly via `ldmatrix.sync.aligned.m8n8.x4(.trans)` from **double-buffered `cp.async` XOR-Swizzled bank-conflict-free shared memory (`32–33 KiB`)** with branchless interior causal tiles:

| FlashAttn-2 v3 PTX Kernel (`nvcc --ptxas-options=-v`, `sm_120a`) | Tile & Warps | Registers | Static Smem | Spill | Occupancy & Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `flash_attn_fwd_mma64_v3_kernel` | `Br=64, Bc=64`, 4W | `125` | `32,768 B` | `0 B` | **3 blk/SM** · `Q/S/P/O` 100% in registers · **`176–192.6 TF`** |
| `flash_attn_bwd_dq_mma64_v3_kernel` | `Br=64, Bc=64`, 4W | `128` | `32,768 B` | `0 B` | **3 blk/SM** · `Q/dO/dQ/lse/D` pinned · 16-col in-reg `S/dP→dS→dQ` |
| `flash_attn_bwd_dkdv_mma64_v3_kernel` | `Bc=32, Br=64`, 4W | `166` | `33,792 B` | `0 B` | **2 blk/SM** · 2×2 warps · zero transpose · **0 `atomicAdd`** |

Exclusive idle `sm_120a` gains (v1 → v2 → **v3**): On Flint-320M (`B=4, T=2048`), forward dropped `0.8603 → 0.6630 →` **`0.1712 ms` (`175.6–176.0 TFLOPS, 5.03× vs v1`)** and backward dropped `3.8625 → 1.3259 →` **`0.5788 ms` (`129.5–129.9 TFLOPS, 6.67× vs v1`)**; on Flint-125M (`B=8, T=2048`), v3 reaches **`192.3–192.6 TFLOPS` Fwd (`6.30×`)** and **`145.0–145.7 TFLOPS` Bwd (`8.61×`)**!

#### Paged FlashDecoding (`flash_decoding_paged`)
At single-token decode (`T_q = 1`), standard attention launches only `B × n_heads` thread blocks (e.g. `14` blocks for `B=1` on Flint-320M — leaving 92% of 188 SMs idle). `flash_decoding_paged` splits the KV context across `num_splits = 16` parallel blocks walking the device-side `block_table` (`block_size = 16`), then reduces partial `(O_s, m_s, l_s)` via log-sum-exp — slashing `T=2048` decode attention from `0.2717 ms` to **`0.0225 ms` (12.09×)**.

### 3.3 Fused Online Chunked Cross-Entropy (`src/kernels/cross_entropy.cu`)

Computing Cross-Entropy over `V = 32,768` in naive FP32 allocates giant `[N, V]` temporary softmax and gradient tensors (`256 MiB` at `N=2048`, up to `2.0 GiB` at `B=4, T=2048` with both FP32 logits and `dlogits`).

`fused_cross_entropy_kernel` assigns one thread block per token row and runs two clean vectorized passes over `logits[row, :]`:
1. **Pass 1 (Single-Pass Online Softmax)**: Streams `Bf16Vec8` (128-bit) chunks, updating `(max_val, sum_exp)` in FP32 and reducing across the block to yield $\text{LSE} = m + \log(\sum e^{z_j - m})$.
2. **In-Place Safe Target Read & Backward Writeback**: Thread 0 reads `row_logits[target]` **before** any thread overwrites `row_dlogits`, records `nll = LSE - z_target`, and broadcasts the effective scale $s_i$ (combining `grad_scale`, `1 / valid_count`, and optional DPO `token_grad_scales[row]`). Every thread then writes its own disjoint columns in-place:
   $$\frac{\partial \mathcal{L}}{\partial z_j} = s_i \cdot \left(e^{z_j - \text{LSE}} - \mathbb{1}[j = y_i]\right)$$
   When `target == -100` (`ignore_index`), Pass 1 is skipped entirely and `dlogits[row, :]` is zeroed with 128-bit stores — enabling exact SFT assistant-only loss masking at **`1,565.6 GB/s` (4.74× faster, 0 MiB extra VRAM)**.

### 3.4 Swappable Tensor Core GEMM: Handcrafted `cp.async` WMMA vs. cuBLASLt (`src/kernels/gemm.cu`)

FlintLM exposes a runtime `GemmBackend` switch so readers can benchmark and study a transparent handcrafted Tensor Core GEMM side-by-side against NVIDIA's closed-source `cuBLASLt`:

- **`GemmBackend::CublasLt` (Default, `292.45 TFLOPS`)**: Wraps `cublasLtMatmul` with a mutex-protected `GemmContext` caching both `cublasLtMatmulAlgo_t` and `matmul_desc` / `a,b,c_desc` handles (released cleanly on destroy), eliminating thousands of per-step host heap allocations.
- **`GemmBackend::HandcraftedWmma` (Educational / Benchmark, `196.11 TFLOPS` = 67.1% of cuBLASLt, 112.63× over SIMT)**:
  - Tiles `WMMA_BM = 128`, `WMMA_BN = 128`, `WMMA_BK = 32` across 8 warps with bank-conflict-free padding (`SMEM_A_STRIDE = 40`, `SMEM_B_STRIDE = 136`).
  - Uses inline PTX `cp.async.cg.shared.global` (16-byte asynchronous DMA on `sm_80+`) with true **software-pipelined double buffering**: while warps execute `wmma::mma_sync` on stage `k`, hardware DMA asynchronously prefetches tile `k + 1` directly from global memory into shared memory without passing through registers.
  - Loads transposed linear weights (`Y = X @ W^T`) directly as `wmma::col_major` fragments — zero shared-memory transpose cost.

### 3.5 Bandwidth-Bound Quantized Decode GEMV (`src/kernels/gemv_decode.cu`)

Single-token autoregressive decoding (`M = 1..8`) has arithmetic intensity $\approx M \ll 100$ FLOPs/byte and is strictly **memory-bandwidth bound**. `gemv_decode.cu` assigns one warp per output row (`N`) with 128-bit coalesced loads along `K`:
- **`gemv_bf16_vec8_kernel`**: Loads `8× BF16` (`uint4`) per lane; beats cuBLASLt on L2-hot LMHead (`0.0106 ms` vs `0.0123 ms`, **`5,523.5 GB/s`**).
- **`gemv_int8_vec16_kernel`**: Loads `16× INT8` in a single 128-bit `int4` instruction per lane, dequantizing once per output channel via `scales[row]` → **`1.32×` faster** on 294 MiB Cold-DRAM (exceeding Blackwell's 128 MiB L2).
- **`gemv_w4a16_groupwise`**: Unpacks `8× uint4` weights per `uint32` with group-128 BF16 scales → slashes DRAM traffic ~3.5× and reaches **`0.1590 ms` (`1.73×` faster than BF16)** on Cold-DRAM 64-layer sweeps.

### 3.6 Zero-Sync Fused AdamW (`src/kernels/adamw.cu`)

`grad_norm_sq_accumulate` sums $\|\nabla \theta\|_2^2$ directly into a device scalar `d_norm_sq` via `float4` loads. `adamw_step_fused` then computes the global clip factor $\min(1, g_{\max} / \sqrt{\text{norm\_sq}})$ **inside the GPU kernel** — zero `cudaMemcpy` to host — updates FP32 `master`, `m`, `v` with decoupled weight decay, and writes rounded BF16 active weights in one fused pass at **`1,596.8 GB/s` (~89% of GDDR7 peak)**.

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

**Navigation:** [← Chapter 03: Byte-Level 32K BPE Tokenizer](03-bpe-tokenizer.md) · [Chapter 05: Pretraining Engine & Real Convergence →](05-pretraining.md)
