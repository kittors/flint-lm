# 第 04 章 — 面向 Blackwell 与多代架构的高性能手写 CUDA 算子

[**English**](../en/04-cuda-kernels.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计理念与算子全景清单

高层深度学习框架通常在自动微分图背后隐藏了大量细碎的逐元素算子启动、多余的显存往返与巨型中间缓冲。**FlintLM** 将 Transformer 全生命周期的前向、反向、量化、优化器与采样算子全部用原生 CUDA C++ 从零手写，集中在 `src/kernels/` 下的 **12 个独立文件**中，且在 `sm_80`（Ampere）、`sm_86`、`sm_89`（Ada）、`sm_90`（Hopper）与 `sm_120 / sm_120a`（Blackwell）多代架构上均实现零警告编译。

全部算子严格遵循 [`include/flint/kernels.hpp`](../../include/flint/kernels.hpp) 中的五条硬契约：
1. **零隐式显存分配与主机同步**：算子入口严禁内部调用 `cudaMalloc` 或 `cudaDeviceSynchronize`，全部临时工作区由外部静态 `MemoryArena` 分配并传入。
2. **BSHD 零转置布局**：Attention、QK-Norm、RoPE 均直接操作 `[B, T, n_heads, head_dim]`，与前后线性层 GEMM 无缝衔接。
3. **128-bit 向量化访存**：逐元素、归一化、交叉熵、AdamW 与解码 GEMV 全面使用 `uint4`（`8× BF16`）、`int4`（`16× INT8`）与 `float4`（`4× FP32`）压榨 L2 与 GDDR7/HBM 带宽。
4. **FP32 无损累加**：方差规约、在线 Softmax LogSumExp、主权重与参数梯度（`dweight`）统一以 FP32 累加，彻底消除 16–32 步梯度累积中的 BF16 舍入漂移。
5. **原生 CUDA Graph 兼容**：全部 Decode 算子通过**设备端指针**读取位置索引、序列长度与 KV 页表，支持一次捕获、跨任意生成长度零重构重放。

| 源码文件 | 实现算子 | 精度策略 | 核心优化手段 |
| :--- | :--- | :--- | :--- |
| `src/kernels/cuda_utils.cuh` | `Bf16Vec8`、Warp/Block 规约、`OnlineSoftmaxState` | BF16 访存 + FP32 运算 | 128-bit `uint4` 打包解包、`__shfl_xor_sync` 规约 |
| `src/kernels/embedding.cu` | `embedding_forward`、`embedding_backward` | BF16 激活 / FP32 `dweight` | 原生支持共享词嵌入与 LM Head 梯度累加 |
| `src/kernels/rmsnorm.cu` | `rmsnorm_*`、`fused_residual_rmsnorm_*` | BF16 访存 / FP32 方差 | Warp-per-row（`dim=64` QK-Norm）+ Vec8 单遍寄存器缓存（`dim=768/896`） |
| `src/kernels/rope.cu` | `rope_forward`、`rope_backward` | 原地 BF16 + FP32 三角函数 | NeoX `rotate_half`，支持设备端 `pos_ids` 兼容 CUDA Graph |
| `src/kernels/swiglu.cu` | `swiglu_*`、`swiglu_fused_gate_up_*` | BF16 访存 + FP32 SiLU | 128-bit Vec8 融合 `SiLU(g) * u` 前反向内核 |
| `src/kernels/flash_attn.cu` | `flash_attn_{fwd,bwd}`、`paged_kv_cache_append`、`flash_decoding_paged` | BF16 Tensor Core + FP32 LSE | 4-Warp 寄存器常驻 WMMA（`0 B spill`）、GQA、16-Split FlashDecoding |
| `src/kernels/cross_entropy.cu` | `fused_cross_entropy_fwd_bwd` | BF16 Logits + FP32 在线 LSE | `O(1)` 额外显存、原地 `dlogits==logits`、`ignore_index=-100`、DPO 权重缩放 |
| `src/kernels/gemm.cu` | `gemm_bf16`、`gemm_bf16_fp32_out` | BF16 TC → BF16 / FP32 输出 | cuBLASLt 启发式缓存 + 可切换手写 `cp.async` 双缓冲 WMMA |
| `src/kernels/gemv_decode.cu` | `gemv_bf16`、`gemv_int8_per_channel`、`gemv_w4a16_groupwise` | BF16 / INT8 / W4A16 → BF16 | Warp-per-row 128-bit 访存 + 寄存器 `M_BATCH` 复用 |
| `src/kernels/quant.cu` | `quantize_bf16_to_int8`、`quantize_bf16_to_w4a16` | 离线逐通道 / 分组量化 | 逐行 AbsMax INT8 + Group-128 `8×u4` 紧凑打包至 `uint32` |
| `src/kernels/adamw.cu` | `grad_norm_sq_accumulate`、`adamw_step_fused` | FP32 主权重/m/v → 回写 BF16 | 设备端梯度裁剪（零主机同步）+ `float4` Vec4 |
| `src/kernels/sampling.cu` | `apply_repetition_penalty`、`sample_top_k_top_p_min_p` | BF16 Logits + FP32 Softmax | 融合温度缩放、Top-K、Top-P、Min-P 与设备端 RNG |

---

## 2. Blackwell 真机实测总览（`sm_120 / sm_120a`）

以下全部数据均在 `kzhy`（**NVIDIA RTX PRO 6000 Blackwell**，188 SMs，128 MiB L2 缓存，CUDA `13.2.51`，`g++ 13.3`）上使用 `./build/bench_kernels` 针对 **Flint-320M 真实张量形状**（`B=4, T=2048, D=896, H=14, H_kv=2, d_h=64, d_ff=2688, V=32768`）实测采集。

<p align="center">
  <img src="../assets/kernel_ncu_profile.svg" alt="图 5：Blackwell CUDA 算子加速比、有效带宽、Tensor Core 算力与量化解码延迟" width="100%"/>
</p>

### 2.1 全量算子实测对照表（`sm_120a` 纯净独占空闲 GPU，`util = 0%`）

| 算子与张量形状（Flint-320M） | 朴素基线实现 | FlintLM 优化内核 | 加速比 | 实测吞吐与硬件备注 |
| :--- | :--- | :--- | :---: | :--- |
| **融合残差 + RMSNorm 前向** (`8192×896`) | 朴素 2-kernel：`0.4749 ms` (`123.7 GB/s`) | Fused Vec8：**`0.0105 ms`** | **45.36×** | **`5,611.5 GB/s`**（命中 L2）；反向 `0.0426 ms` (`1,378.4 GB/s`) |
| **融合 NeoX RoPE 前向** (`B=4,T=2048,14:2,D=64`) | — | 原地融合：**`0.0112 ms`** | — | **`2,985.0 GB/s`**（命中 L2，零额外缓冲） |
| **融合 SwiGLU 前向** (`8192×2688`) | 朴素标量：`0.0491 ms` (`2,690.2 GB/s`) | Fused Vec8：**`0.0214 ms`** | **2.29×** | **`6,166.4 GB/s`**（命中 L2）；反向 `0.1153 ms` (`1,909.5 GB/s`) |
| **融合在线 Cross-Entropy** (`N=2048,V=32768`) | 朴素 FP32 (`+256 MiB` 临时)：`0.8121 ms` | 在线融合 (`0 MiB` 临时)：**`0.1715 ms`** | **4.74×** | **`1,565.6 GB/s`**，原地 `dlogits == logits` 写回 |
| **BF16 GEMM（手写 WMMA）** (`4096×2688×896`) | 朴素 SIMT：`11.3317 ms` (`1.74 TFLOPS`) | `cp.async` 双缓冲 WMMA：**`0.1006 ms`** | **112.63×** | **`196.11 TFLOPS`**（达 cuBLASLt 的 **67.2%**！） |
| **BF16 GEMM（cuBLASLt）** (`4096×2688×896`) | 朴素 SIMT：`11.3317 ms` (`1.74 TFLOPS`) | cuBLASLt 启发式缓存：**`0.0676 ms`** | **167.61×** | **`291.84 TFLOPS`**（默认生产主力路径） |
| **Decode LMHead (`M=1`, L2-Hot)** (`32768×896`) | cuBLASLt BF16：`0.0123 ms` | BF16 `0.0106` / INT8 **`0.0095`** / W4A16 `0.0098 ms` | **1.16–1.30×** | 手写 BF16 达 **`5,523.5 GB/s`** |
| **Decode 64 层 Cold-DRAM** (`294 MiB > 128 MiB L2`) | BF16 Vec8：`0.2753 ms` (`1,121.6 GB/s`) | INT8 `0.2089 ms` / W4A16 **`0.1590 ms`** | **1.32× / 1.73×** | 突破 L2 容量后量化带来真实 GDDR7 带宽红利 |
| **FlashDecoding 分页注意力** (`T=2048, GQA 14:2`) | 1 split：`0.2717 ms` | 16 splits：**`0.0225 ms`** | **12.09×** | 设备端 `block_table` / `seq_lens`（CUDA Graph 兼容） |
| **融合 AdamW 更新** (`16M 参数`) | — | Fused Vec4：**`0.3155 ms`** | — | **`1,595.2 GB/s`**（达 Blackwell GDDR7 理论峰值 ~**89%**） |
| **FlashAttn-2 v2 (`sm_120a`, 320M `T=1024`)** | 朴素 `3.8563 ms` / v1 `0.2700 ms` | v2 Fwd **`0.2093 ms`** / Bwd **`0.5331 ms`** | **18.43×** (`2.26×` 反向) | 前向 **`35.91–36.01 TF`** (`1.29×` v1) · 反向 **`35.25–35.36 TF`** |
| **FlashAttn-2 v2 (`sm_120a`, 320M `T=2048`)** | v1 Fwd `0.8603` / Bwd `3.8625 ms` | v2 Fwd **`0.6630 ms`** / Bwd **`1.3259 ms`** | **1.30× / 2.91×** | 前向 **`45.35 TF`** · 反向 **`56.69 TFLOPS`**（125M 反向 **`65.0 TF, 3.84×`**） |

<sub>注：全部条目于 `kzhy` 独占空闲窗口（`nvidia-smi util=0%`）连续 2 次复测（偏差 `< 0.5%`），并经独立复跑核验（偏差 `< 0.4%`）。</sub>

---

## 3. 核心算子逐行剖析

### 3.1 融合残差 + RMSNorm 与 Per-Head QK-Norm（`src/kernels/rmsnorm.cu`）

朴素实现需要先将 `residual_out = residual_in + delta` 写回全局显存，再在第二个 RMSNorm 内核中重新读出。`rmsnorm.cu` 直接融合两步并按维度分派两条专用高速路径：

- **Warp-per-Row 路径（`dim <= 128`，覆盖 Per-Head QK-Norm `head_dim = 64`）**：单个 32 线程 Warp 负责一整条注意力头（每 Lane 仅持有 2 个标量），输入驻留寄存器、通过 `__shfl_xor_sync` 完成方差规约后直接写回——**0 字节共享内存、0 次 `__syncthreads()`**。
- **单遍 Vec8 Block-per-Row 路径（`dim = 768 / 896`）**：每个线程以 128-bit `uint4`（`Bf16Vec8`）一次性将 8 个 BF16 载入寄存器数组 `reg_x[]`，FP32 累加平方和并广播 `inv_rms = rsqrtf(mean_sq + eps)` 后直接乘权重写回，绝不二次回读输入。借助 Blackwell 128 MiB L2 缓存，有效带宽飙升至 **`5,611.5 GB/s`**（相对朴素双内核加速 **45.36×**）。

### 3.2 FlashAttention-2 v1 → v2：攻克 GQA 反向并行瓶颈（`src/kernels/flash_attn.cu`）

#### 在线 Softmax 与 SRAM 分块原理
直接实例化 $[T, T]$ 注意力分数矩阵 $S = QK^\top / \sqrt{d_h}$ 会带来 $O(N^2)$ 显存访问。FlashAttention-2 将 $Q$ 切为 $B_r$ 行分块、将 $(K, V)$ 切为 $B_c$ 列分块，在寄存器中增量维护每行的最大值与归一化分母 $(m_i, \ell_i)$：

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}}), \qquad \alpha = e^{m_{\text{old}} - m_{\text{new}}}, \qquad P = e^{S_{\text{tile}} - m_{\text{new}}}$$
$$\ell_{\text{new}} = \alpha \ell_{\text{old}} + \sum_j P_j, \qquad O_{\text{new}} = \alpha O_{\text{old}} + P V_{\text{tile}}$$

```mermaid
flowchart LR
    Q["Q 分块 [Br=64, D=64] (常驻 Warp WMMA 寄存器片段)"] --> S["WMMA S = Q @ K^T (写入 smem_SP)"]
    K["K 分块 [Bc=64, D=64] (128-bit uint4 -> smem_KV)"] --> S
    S --> SM["寄存器在线 Softmax -> BF16 P (复用 smem_SP)"]
    V["V 分块 [Bc=64, D=64] (复用 smem_KV)"] --> PV["WMMA O = alpha*O + P @ V (smem_O)"]
    SM --> PV
    PV --> OUT["最终归一化 O / l -> 写回全局 Out 与 FP32 LSE"]
```

#### 真实调优实战：从 `nsys` 热点解剖到 v2 4-Warp 寄存器常驻架构
首轮在 `kzhy` 上对 Flint-125M（`B=8, T=2048`）执行真实 `nsys` 剖析时，发现 **71.3% 的单步训练耗时** 集中在 FlashAttention-2 v1：
- `flash_attn_bwd_dkdv_wmma_kernel`：**35.7%**（`5.50 ms/call`）
- `flash_attn_fwd_wmma_kernel`：**21.9%**（`1.69 ms/call × 2`，含激活重计算）
- `flash_attn_bwd_dq_wmma_kernel`：**13.7%**（`2.12 ms/call`）

根因直指 GQA 硬件映射：当 `n_kv_heads = 2` 时，仅按 `(kv_head, batch)` 切分在 `B=4` 或 `8` 下只产出 `8` 或 `16` 个独立头，导致 188 个 SM 出现严重波次尾差（Wave Quantization）；同时旧版 `dKdV` 循环存在共享内存转置流量与 `Bc=32` 频繁重缩放。

**FlashAttention-2 v2（`head_dim = 64` 专属快路径）**将前反向三个内核全部重构为 **4-Warp（128 线程）满载寄存器常驻架构，实现 0 字节 Local Spill**：

| 内核名称（`sm_120a`, `nvcc --ptxas-options=-v`） | 分块与 Warp | 寄存器数 | 静态 Smem | Spill | 核心架构升级 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `flash_attn_fwd_wmma64_bc64_kernel` | `Br=64, Bc=64`, 4W | `128` | `44,032 B` | `0 B` | `Bc` 翻倍使 `smem_O` 读写与缩放频次减半；复用 `smem_KV`/`smem_SP` 达 **2 blocks/SM** |
| `flash_attn_bwd_dq_wmma64_reg_kernel` | `Br=64, Bc=32`, 4W | `127` | `33,280 B` | `0 B` | `Q`、`dO`、`dQ` 永久驻留 Warp 寄存器 → 提升至 **3 blocks/SM** |
| `flash_attn_bwd_dkdv_wmma64_reg_kernel` | `Bc=32, Br=64`, 4W | `166` | `47,616 B` | `0 B` | `K, V, dK, dV` 永久驻留寄存器；直接算 $S^\top = KQ^\top$ 与 $dP^\top = V dO^\top$ **零转置**；2×2 分区消除 GQA 波次尾差且 **0 次 `atomicAdd`** |

纯净独占 `sm_120a` 实测立竿见影：Flint-320M（`B=4, T=2048`）反向延迟从 v1 的 `3.8625 ms` 暴降至 **`1.3259 ms`（56.69 TFLOPS，提速 2.91×）**，前向由 `0.8603 ms` 降至 **`0.6630 ms`（45.35 TFLOPS，提速 1.30×）**；Flint-125M（`B=8, T=2048`）反向由 `7.62 ms` 暴降至 **`1.9835 ms`（64.96–65.03 TFLOPS，提速 3.84×）**。

#### 分页 FlashDecoding（`flash_decoding_paged`）
单 Token 自回归 Decode（`T_q = 1`）若仅按 `B × n_heads` 启动 Block（320M `B=1` 仅 14 个 Block），会让 92% 的 SM 闲置。`flash_decoding_paged` 沿序列长度维切分为 `num_splits = 16` 个并发块遍历设备端 `block_table`（`block_size = 16`），再通过 LogSumExp 归并各段结果，将 `T=2048` 解码注意力从 `0.2717 ms` 压至 **`0.0225 ms`（12.09×）**。

### 3.3 融合在线分块交叉熵（`src/kernels/cross_entropy.cu`）

在 `V = 32,768` 词表上用朴素 FP32 算交叉熵需要额外分配巨型 `[N, V]` 临时缓冲（`N=2048` 占 `256 MiB`，`B=4, T=2048` 双份 FP32 更是高达 `2.0 GiB`）。

`fused_cross_entropy_kernel` 采用 Block-per-Token 设计，仅需两次 128-bit 向量化遍历即可原地完成前反向：
1. **第一遍（单遍在线 Softmax）**：流式读取 `Bf16Vec8`，在 FP32 中增量更新 `(max_val, sum_exp)`，Block 规约得到精确 $\text{LSE} = m + \log(\sum e^{z_j - m})$。
2. **无竞态原地回写**：线程 0 在任何覆写发生**之前**读取 `row_logits[target]`，记录 `nll = LSE - z_target` 并广播有效梯度缩放因子 $s_i$（统一融合 `grad_scale`、`1 / valid_count` 与可选 DPO 逐 Token 权重 `token_grad_scales[row]`）。随后各线程仅覆写各自独占列，天然无数据竞争：
   $$\frac{\partial \mathcal{L}}{\partial z_j} = s_i \cdot \left(e^{z_j - \text{LSE}} - \mathbb{1}[j = y_i]\right)$$
   当遇到 `target == -100`（`ignore_index`）时直接跳过第一遍并以 128-bit 零写回，以 **`1,565.6 GB/s`（提速 4.74×、0 MiB 临时显存）**原生支撑 SFT Assistant-only Mask 与批量 DPO。

### 3.4 可切换双后端 GEMM：手写 `cp.async` 双缓冲 WMMA vs cuBLASLt（`src/kernels/gemm.cu`）

FlintLM 在接口层保留了运行时 `GemmBackend` 切换开关，使读者既能享受工业级算力，又能对照剖析手写 Tensor Core 流水线：

- **`GemmBackend::CublasLt`（默认主力，`291.84 TFLOPS`）**：封装 `cublasLtMatmul` 并用哈希表缓存 `GemmCacheKey → cublasLtMatmulAlgo_t`，每个矩阵形状仅首次查询启发式算法。
- **`GemmBackend::HandcraftedWmma`（教学对照，`196.11 TFLOPS` = cuBLASLt 的 67.2%，超朴素 SIMT 112.63×）**：
  - 分块规格 `WMMA_BM = 128`、`WMMA_BN = 128`、`WMMA_BK = 32`（8 Warps），共享内存步长加 `+8` 填充消除 Bank Conflict（`SMEM_A_STRIDE = 40`、`SMEM_B_STRIDE = 136`）。
  - 在 `sm_80+` 上内联 PTX `cp.async.cg.shared.global`（16 字节硬件异步拷贝）构建真**双缓冲软件流水线**：Warp 执行第 `k` 块 `wmma::mma_sync` 的同时，硬件 DMA 将第 `k+1` 块绕过寄存器直接异步预取进共享内存。
  - 针对行优先线性层权重（`Y = X @ W^T`）直接以 `wmma::col_major` 载入 Fragment，消除共享内存转置开销。

### 3.5 带宽压榨型量化 Decode GEMV（`src/kernels/gemv_decode.cu`）

单 Token 自回归生成（`M = 1..8`）计算密度极低，完全受限于**显存带宽**。`gemv_decode.cu` 为每个输出行分配一个 Warp，沿 `K` 维执行 128-bit 合并访存：
- **`gemv_bf16_vec8_kernel`**：每 Lane 读取 `8× BF16`（`uint4`）；在 L2-Hot 的 LMHead 上达到 `0.0106 ms`（**`5,523.5 GB/s`**），反超 cuBLASLt（`0.0123 ms`）。
- **`gemv_int8_vec16_kernel`**：单条 `int4` 指令吞吐 `16× INT8` 权重，末尾按通道乘 `scales[row]` 反量化，在 `294 MiB` Cold-DRAM（远超 128 MiB L2）实测提速 **`1.32×`**。
- **`gemv_w4a16_groupwise`**：每个 `uint32` 解包 `8× uint4` 并配合 Group-128 BF16 Scale 实时反量化，将 DRAM 读取量压缩约 3.5×，Cold-DRAM 64 层实测仅 **`0.1590 ms`（提速 `1.73×`）**。

### 3.6 零主机同步融合 AdamW（`src/kernels/adamw.cu`）

`grad_norm_sq_accumulate` 用 `float4` 向量化累加全局 $\|\nabla \theta\|_2^2$ 至设备端标量 `d_norm_sq`；`adamw_step_fused` 在**GPU 内核内部**直接计算全局裁剪系数 $\min(1, g_{\max} / \sqrt{\text{norm\_sq}})$（全程零 `cudaMemcpy` 回主机），单遍更新 FP32 主权重、`m`、`v` 并舍入写回 BF16 计算权重，实测达到 **`1,595.2 GB/s`（约占 Blackwell GDDR7 理论峰值的 89%）**。

---

## 4. 严苛验证体系：97/97 FP64 梯度校验 + 三连 Sanitizer 清零

所有算子进入训练引擎前均须通过两道刚性自动化闸门：

1. **FP64 精度对拍与中心有限差分梯度校验（`tests/test_kernels.cu`）**：
   - 将每个前反向算子与独立编写的 CPU **FP64** 参考实现逐元素比对；
   - 对 RMSNorm、融合残差+RMSNorm、QK-Norm、RoPE、SwiGLU、FlashAttention-2（Causal + GQA）、分块 Cross-Entropy（含 `ignore_index` 与 `token_grad_scales`）、Embedding、GEMM、INT8/W4A16 量化与 GEMV、AdamW 及 CUDA Graph Paged FlashDecoding 全部做中心有限差分 $\frac{L(x+\epsilon)-L(x-\epsilon)}{2\epsilon}$ 梯度验证。
   - **实测结果**：**`97 PASSED, 0 FAILED`**（FP32 输出 `rel_l2 ~ 1e-8..1e-7`，BF16 输出 `cos >= 0.999996`）。
2. **NVIDIA Compute-Sanitizer 三连全清零**：
   - `compute-sanitizer --tool memcheck ./build/test_kernels` → **`0 errors`**（零越界、零未对齐访存）
   - `compute-sanitizer --tool racecheck ./build/test_kernels` → **`0 hazards (0 errors, 0 warnings)`**（零共享内存数据竞争）
   - `compute-sanitizer --tool initcheck ./build/test_kernels` → **`0 errors`**（零未初始化显存读取）

---

## 5. 一键复现命令与踩坑排查

### 5.1 编译、三连检查与算子压测

```bash
# 1. 编译算子单测与性能基准（自动探测架构，或显式覆盖 ARCH=sm_120a）
make -j$(nproc) ARCH=sm_120a build/test_kernels build/bench_kernels

# 2. 可选：查看精确寄存器、静态共享内存与 0-spill 硬件资源报告
/usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120a --ptxas-options=-v \
    -Iinclude -DFLINT_HAS_CUDA=1 -c src/kernels/flash_attn.cu -o /tmp/flash_attn_ptxas.o

# 3. 运行全套 97 项 FP64 误差、有限差分梯度与 CUDA Graph 测试
./build/test_kernels

# 4. 运行三连 compute-sanitizer 内存/竞态/初始化安全检查
/usr/local/cuda/bin/compute-sanitizer --tool memcheck ./build/test_kernels
/usr/local/cuda/bin/compute-sanitizer --tool racecheck ./build/test_kernels
/usr/local/cuda/bin/compute-sanitizer --tool initcheck ./build/test_kernels

# 5. 运行 Flint-320M / 125M 优化前后性能基准测试
./build/bench_kernels
```

### 5.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 非 root 用户运行 `ncu` 报错 `ERR_NVGPUCTRPERM` | 共享宿主机驱动默认限制硬件性能计数器仅对 root 开放 | **严禁改动共享生产机内核/驱动权限！** 改用 `nvcc --ptxas-options=-v` 查寄存器/共享内存/Spill，配合 `./build/bench_kernels` 的 CUDA Event 精准端到端计时（个人独占机可用 root 跑 `ncu`）。 |
| `bench_kernels` 实测带宽超过 GDDR7 理论峰值（`> 5,000 GB/s`） | 单算子工作集（`< 128 MiB`）完全驻留在 Blackwell 128 MiB L2 缓存中 | 正常物理现象！验证真实片外 DRAM 带宽请重点观察 `bench_kernels` 中的 **64 层 Cold-DRAM GEMV（`294 MiB`）** 与 **16M 参数 AdamW** 基准。 |
| 旧显卡编译报 `cp.async` 指令不支持 | `cp.async.cg.shared.global` 需要 Ampere（`sm_80`）及以上架构 | FlintLM 默认面向 `sm_80+`（`Makefile` 覆盖 `sm_80/86/89/90/120`）；更低架构在 `#if __CUDA_ARCH__ >= 800` 外自动回退 `uint4` 拷贝。 |
| `compute-sanitizer --tool racecheck` 耗时较长 | `racecheck` 会对每条共享内存指令插桩追踪 | 仅在轻量标准形状的 `./build/test_kernels` 上执行 `racecheck`（数秒内完成），切勿套在全量预训练进程上运行。 |
| 共享机上基准延迟波动偏大 | 同卡其他进程并发将 SM 利用率打至 100% | 压测前先跑 `./build/flint status` 确认空闲状态，或在空闲窗口重测纯净基线。 |

---

**章节导航**：[← 第 03 章：Byte-Level 32K BPE 分词器](03-bpe-tokenizer.md) · [第 05 章：预训练引擎、混合精度与收敛实录 →](05-pretraining.md)
