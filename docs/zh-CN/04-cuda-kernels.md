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
| `src/kernels/rmsnorm.cu` | `rmsnorm_*`、`fused_residual_rmsnorm_*` | BF16 访存 / FP32 方差 | `dim=64` Vec2 BF162 QK-Norm + Vec8 单遍寄存器缓存（`dim=768/896`） |
| `src/kernels/rope.cu` | `rope_forward`、`rope_backward` | 原地 BF16 + FP32 三角函数 | NeoX `rotate_half`、硬件 SFU `__sincosf`、设备端 `pos_ids` |
| `src/kernels/swiglu.cu` | `swiglu_*`、`swiglu_fused_gate_up_*` | BF16 访存 + FP32 SiLU | 128-bit Vec8 融合 `SiLU(g) * u` 搭配硬件 `__expf` |
| `src/kernels/flash_attn.cu` | `flash_attn_{fwd,bwd}`、`paged_kv_cache_append`、`flash_decoding_paged` | BF16 TC (`mma`) + FP32 LSE | **v3 PTX `mma.m16n8k16` + `ldmatrix` + XOR-Swizzle（`0 B spill`、`192 TF`）**、16-Split |
| `src/kernels/cross_entropy.cu` | `fused_cross_entropy_fwd_bwd` | BF16 Logits + FP32 在线 LSE | `O(1)` 额外显存、原地 `dlogits==logits`、`ignore_index=-100`、DPO 权重缩放 |
| `src/kernels/gemm.cu` | `gemm_bf16`、`gemm_bf16_fp32_out` | BF16 TC → BF16 / FP32 输出 | cuBLASLt 全量 Descriptor+Algo 缓存（每步 0 堆分配）+ `cp.async` WMMA |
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
| **融合残差 + RMSNorm 前向** (`8192×896`) | 朴素 2-kernel：`0.4749 ms` (`123.7 GB/s`) | Fused Vec8：**`0.0105 ms`** | **45.41×** | **`5,619.8 GB/s`**（命中 L2）；反向 `0.0426 ms` (`1,378.4 GB/s`) |
| **融合 NeoX RoPE 前向** (`B=4,T=2048,14:2,D=64`) | — | 原地 `__sincosf`：**`0.0112 ms`** | — | **`2,985.0 GB/s`**（命中 L2，零额外缓冲） |
| **融合 SwiGLU 前向** (`8192×2688`) | 朴素标量：`0.0491 ms` (`2,690.2 GB/s`) | Fused Vec8 `__expf`：**`0.0214 ms`** | **2.29×** | **`6,166.4 GB/s`**（命中 L2）；反向 `0.1153 ms` (`1,909.5 GB/s`) |
| **融合在线 Cross-Entropy** (`N=2048,V=32768`) | 朴素 FP32 (`+256 MiB` 临时)：`0.8121 ms` | 在线融合 (`0 MiB` 临时)：**`0.1715 ms`** | **4.74×** | **`1,565.6 GB/s`**，原地 `dlogits == logits` 写回 |
| **BF16 GEMM（手写 WMMA）** (`4096×2688×896`) | 朴素 SIMT：`11.3317 ms` (`1.74 TFLOPS`) | `cp.async` 双缓冲 WMMA：**`0.1006 ms`** | **112.63×** | **`196.11 TFLOPS`**（达 cuBLASLt 的 **67.1%**！） |
| **BF16 GEMM（cuBLASLt）** (`4096×2688×896`) | 朴素 SIMT：`11.3317 ms` (`1.74 TFLOPS`) | 全量 Desc+Algo 缓存：**`0.0675 ms`** | **168.03×** | **`292.45 TFLOPS`**（零逐次描述符堆分配） |
| **Decode LMHead (`M=1`, L2-Hot)** (`32768×896`) | cuBLASLt BF16：`0.0123 ms` | BF16 `0.0106` / INT8 **`0.0095`** / W4A16 `0.0098 ms` | **1.16–1.30×** | 手写 BF16 达 **`5,523.5 GB/s`** |
| **Decode 64 层 Cold-DRAM** (`294 MiB > 128 MiB L2`) | BF16 Vec8：`0.2753 ms` (`1,121.6 GB/s`) | INT8 `0.2089 ms` / W4A16 **`0.1590 ms`** | **1.32× / 1.73×** | 突破 L2 容量后量化带来真实 GDDR7 带宽红利 |
| **FlashDecoding 分页注意力** (`T=2048, GQA 14:2`) | 1 split：`0.2717 ms` | 16 splits：**`0.0225 ms`** | **12.09×** | 设备端 `block_table` / `seq_lens`（CUDA Graph 兼容） |
| **融合 AdamW 更新** (`16M 参数`) | — | Fused Vec4：**`0.3155 ms`** | — | **`1,596.8 GB/s`**（达 Blackwell GDDR7 理论峰值 ~**89%**） |
| **FlashAttn-2 v3 (`sm_120a`, 320M `T=1024`)** | Naive `3.8563` / v1 `0.2700` / v2 `0.2093 ms` | v3 前向 **`0.0533 ms`** / 反向 **`0.2279 ms`** | **72.47×** (`5.29×` 反向) | 前向 **`141.1–142.6 TF`** (`3.93×` v2) · 反向 **`82.4–82.9 TF`** |
| **FlashAttn-2 v3 (`sm_120a`, 320M `T=2048`)** | v1 `0.8603 / 3.8625` · v2 `0.6630 / 1.3259 ms` | v3 前向 **`0.1712 ms`** / 反向 **`0.5788 ms`** | **5.03× / 6.67×** | 前向 **`175.6–176.0 TF`** · 反向 **`129.5–129.9 TF`**（125M **`192.6 / 145.7 TF`**） |

<sub>注：全部条目于独占空闲窗口（`nvidia-smi util=0%`）采集并经独立复跑核验（偏差 `< 0.5%`；独立复跑达 `142.58 TF`、`176.02 TF`、`192.59 TF`）。</sub>

---

## 3. 核心算子逐行剖析

### 3.1 融合残差 + RMSNorm 与 Per-Head QK-Norm（`src/kernels/rmsnorm.cu`）

朴素实现需要先将 `residual_out = residual_in + delta` 写回全局显存，再在第二个 RMSNorm 内核中重新读出。`rmsnorm.cu` 直接融合两步并按维度分派两条专用高速路径：

- **Warp-per-Row Vec2 路径（`dim = 64`，Per-Head QK-Norm）**：`rmsnorm_forward_dim64_vec2_kernel` 由单个 32 线程 Warp 以单条 128B 合并 `BF162` 读写整条注意力头，经 `__shfl_xor_sync` 规约方差后直接写回——**0 字节共享内存、0 次 `__syncthreads()`**。
- **单遍 Vec8 Block-per-Row 路径（`dim = 768 / 896`）**：每个线程以 128-bit `uint4`（`Bf16Vec8`）一次性将 8 个 BF16 载入寄存器数组 `reg_x[]`，FP32 累加平方和并广播 `inv_rms = rsqrtf(mean_sq + eps)` 后直接乘权重写回，绝不二次回读输入。借助 Blackwell 128 MiB L2 缓存，有效带宽飙升至 **`5,619.8 GB/s`**（相对朴素双内核加速 **45.41×**）。

### 3.2 FlashAttention-2 v1 → v2 → v3：PTX `mma.m16n8k16` 全寄存器引擎（`src/kernels/flash_attn.cu`）

#### 在线 Softmax 与 SRAM 分块原理
直接实例化 $[T, T]$ 注意力分数矩阵 $S = QK^\top / \sqrt{d_h}$ 会带来 $O(N^2)$ 显存访问。FlashAttention-2 将 $Q$ 切为 $B_r$ 行分块、将 $(K, V)$ 切为 $B_c$ 列分块，在寄存器中增量维护每行的最大值与归一化分母 $(m_i, \ell_i)$：

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}}), \qquad \alpha = e^{m_{\text{old}} - m_{\text{new}}}, \qquad P = e^{S_{\text{tile}} - m_{\text{new}}}$$
$$\ell_{\text{new}} = \alpha \ell_{\text{old}} + \sum_j P_j, \qquad O_{\text{new}} = \alpha O_{\text{old}} + P V_{\text{tile}}$$

```mermaid
flowchart LR
    Q["Q 分块 [64, 64] (ldmatrix.x4 常驻寄存器)"] --> S["PTX mma.m16n8k16: S = Q @ K^T (零 smem 写)"]
    K["双缓冲 K/V (cp.async -> 32 KiB XOR-Swizzle Smem)"] --> S
    S --> SM["纯寄存器在线 Softmax -> BF16 P (彻底消灭 smem_SP)"]
    K --> PV["ldmatrix.x4.trans 载入 V -> PTX mma O += P @ V (常驻 O 寄存器)"]
    SM --> PV
    PV --> OUT["最终归一化 O / l -> 写回全局 Out 与 FP32 LSE (3 blk/SM)"]
```

#### 基于真实 `nsys` 剖析的三代内核演进实录（v1 → v2 → v3）
1. **v1 → v2（反向 `19.5 → 56.7 TFLOPS`）**：首轮 `nsys` 发现 **71.3% 的训练步耗时**卡在 FlashAttention-2 v1（GQA `n_kv_heads = 2` 波次尾差与共享内存转置）。v2 将前反向三内核重构为 4-Warp 寄存器常驻 WMMA（`0 B spill`、`0 atomicAdd`），将 `T=2048` 反向加速 **`2.91–3.84×`**。
2. **v2 → v3（前向 `45.4 → 176.0 TFLOPS`，反向 `56.7 → 129.9 TFLOPS`）**：二轮对 Flint-320M 的 `nsys` 剖析显示 v2 的 `flash_attn_fwd_wmma64_bc64` 仍占 **22.8% GPU 耗时**（`44 TFLOPS`），瓶颈在于 WMMA 迫使 `S/P/O` 片段往返共享内存（`44–48 KiB`，限制并发为 2 blocks/SM）。
   - **FlashAttention-2 v3**（`sm_80..sm_120a` 通用内联 PTX，受 `#if __CUDA_ARCH__ >= 800` 保护并自带 16B 对齐回退 v2）彻底消除全部 `smem_O/S/P` 往返读写：将 `Q/S/P/O`（前向）、`Q/dO/dQ`（反向 dQ）与 `K/V/dK/dV`（反向 dKdV）**100% 锁定在 Warp 寄存器内**，直接由 `ldmatrix.sync.aligned.m8n8.x4(.trans)` 从 **双缓冲 `cp.async` XOR-Swizzle 零 Bank Conflict 共享内存（`32–33 KiB`）** 喂入 `mma.sync.aligned.m16n8k16`，辅以无分支内部因果块：

| FlashAttn-2 v3 PTX 内核（`nvcc --ptxas-options=-v`, `sm_120a`） | 分块与 Warp | 寄存器数 | 静态 Smem | Spill | 并发度与核心突破 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `flash_attn_fwd_mma64_v3_kernel` | `Br=64, Bc=64`, 4W | `125` | `32,768 B` | `0 B` | **3 blk/SM** · `Q/S/P/O` 全寄存器常驻 · **`176–192.6 TF`** |
| `flash_attn_bwd_dq_mma64_v3_kernel` | `Br=64, Bc=64`, 4W | `128` | `32,768 B` | `0 B` | **3 blk/SM** · `Q/dO/dQ/lse/D` 常驻 · 16 列寄存器内边算边消解 |
| `flash_attn_bwd_dkdv_mma64_v3_kernel` | `Bc=32, Br=64`, 4W | `166` | `33,792 B` | `0 B` | **2 blk/SM** · 2×2 Warp 分区 · 零转置 · **0 次 `atomicAdd`** |

纯净独占 `sm_120a` 三代跨度实测（v1 → v2 → **v3**）：Flint-320M（`B=4, T=2048`）前向由 `0.8603 → 0.6630 →` **`0.1712 ms`（`175.6–176.0 TFLOPS`，较 v1 提速 `5.03×`）**，反向由 `3.8625 → 1.3259 →` **`0.5788 ms`（`129.5–129.9 TFLOPS`，较 v1 提速 `6.67×`）**；Flint-125M（`B=8, T=2048`）v3 前向飙至 **`192.3–192.6 TFLOPS`（`6.30×`）**、反向飙至 **`145.0–145.7 TFLOPS`（`8.61×`）**！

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

- **`GemmBackend::CublasLt`（默认主力，`292.45 TFLOPS`）**：在互斥保护的 `GemmContext` 中完整缓存 `cublasLtMatmulAlgo_t` 与 `matmul_desc` / `a,b,c_desc` 句柄（析构时统一释放），彻底消除每步数千次主机堆分配开销。
- **`GemmBackend::HandcraftedWmma`（教学对照，`196.11 TFLOPS` = cuBLASLt 的 67.1%，超朴素 SIMT 112.63×）**：
  - 分块规格 `WMMA_BM = 128`、`WMMA_BN = 128`、`WMMA_BK = 32`（8 Warps），共享内存步长加 `+8` 填充消除 Bank Conflict（`SMEM_A_STRIDE = 40`、`SMEM_B_STRIDE = 136`）。
  - 在 `sm_80+` 上内联 PTX `cp.async.cg.shared.global`（16 字节硬件异步拷贝）构建真**双缓冲软件流水线**：Warp 执行第 `k` 块 `wmma::mma_sync` 的同时，硬件 DMA 将第 `k+1` 块绕过寄存器直接异步预取进共享内存。
  - 针对行优先线性层权重（`Y = X @ W^T`）直接以 `wmma::col_major` 载入 Fragment，消除共享内存转置开销。

### 3.5 带宽压榨型量化 Decode GEMV（`src/kernels/gemv_decode.cu`）

单 Token 自回归生成（`M = 1..8`）计算密度极低，完全受限于**显存带宽**。`gemv_decode.cu` 为每个输出行分配一个 Warp，沿 `K` 维执行 128-bit 合并访存：
- **`gemv_bf16_vec8_kernel`**：每 Lane 读取 `8× BF16`（`uint4`）；在 L2-Hot 的 LMHead 上达到 `0.0106 ms`（**`5,523.5 GB/s`**），反超 cuBLASLt（`0.0123 ms`）。
- **`gemv_int8_vec16_kernel`**：单条 `int4` 指令吞吐 `16× INT8` 权重，末尾按通道乘 `scales[row]` 反量化，在 `294 MiB` Cold-DRAM（远超 128 MiB L2）实测提速 **`1.32×`**。
- **`gemv_w4a16_groupwise`**：每个 `uint32` 解包 `8× uint4` 并配合 Group-128 BF16 Scale 实时反量化，将 DRAM 读取量压缩约 3.5×，Cold-DRAM 64 层实测仅 **`0.1590 ms`（提速 `1.73×`）**。

### 3.6 零主机同步融合 AdamW（`src/kernels/adamw.cu`）

`grad_norm_sq_accumulate` 用 `float4` 向量化累加全局 $\|\nabla \theta\|_2^2$ 至设备端标量 `d_norm_sq`；`adamw_step_fused` 在**GPU 内核内部**直接计算全局裁剪系数 $\min(1, g_{\max} / \sqrt{\text{norm\_sq}})$（全程零 `cudaMemcpy` 回主机），单遍更新 FP32 主权重、`m`、`v` 并舍入写回 BF16 计算权重，实测达到 **`1,596.8 GB/s`（约占 Blackwell GDDR7 理论峰值的 89%）**。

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
