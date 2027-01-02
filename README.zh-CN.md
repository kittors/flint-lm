<div align="center">

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flintlm-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/flintlm-logo-light.svg">
  <img alt="FlintLM — 100% 纯 C++20 与原生 CUDA 全生命周期大模型" src="docs/assets/flintlm-logo-light.svg" width="320">
</picture>

<br/><br/>

**100% 纯 C++20 与原生 CUDA C++ 实现的大语言模型全生命周期系统**
<br/>
<sub>零 Python · 零 PyTorch · 零框架黑盒 · 确定性 ≤ 15 GiB 静态显存安全红线</sub>

<br/>

[![在线文档](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E6%96%87%E6%A1%A3-%E5%8F%8C%E8%AF%AD%E5%9B%BE%E6%96%87%E7%AB%99-B83B17?style=flat-square&labelColor=1F2937)](https://kittors.github.io/flint-lm/zh/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-1F4E79?style=flat-square&labelColor=1F2937)](Makefile)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%E2%86%92%20sm__120a-2E6B4E?style=flat-square&labelColor=1F2937)](Makefile)
[![Python Runtime](https://img.shields.io/badge/Python%20%E8%BF%90%E8%A1%8C%E6%97%B6-0%25-A63A24?style=flat-square&labelColor=1F2937)](docs/zh-CN/01-architecture.md)
[![VRAM Cap](https://img.shields.io/badge/%E9%9D%99%E6%80%81%E6%98%BE%E5%AD%98-%E2%89%A4%2015%20GiB-374151?style=flat-square&labelColor=1F2937)](configs/vram_16g.conf)
[![License](https://img.shields.io/badge/License-Apache--2.0-1F4E79?style=flat-square&labelColor=1F2937)](LICENSE)

<br/>

[**English**](README.md) · **简体中文** · [**在线文档站**](https://kittors.github.io/flint-lm/zh/)
&nbsp;&nbsp;|&nbsp;&nbsp;
[系统架构](#系统全生命周期架构) · [模型与显存](#模型家族与-15-gib-静态显存工程) · [实测基准](#实测实验结果与同体量-benchmark) · [快速复刻](#快速上手与复刻) · [双语手册](#中英双语工程手册) · [引用](#引用)

</div>

---

**FlintLM**（`kittors/flint-lm`）是一套完全开放、可逐行审计、单二进制交付的系统级大模型工程蓝本：它**不依赖任何一行 Python 或 PyTorch 运行时**，仅凭原生 **C++20 与 CUDA C++**，从零打通现代中英双语大模型的**全部 7 大工程阶段**——涵盖 24 核原生 Parquet/JSONL 数据清洗去重、Byte-Level 32K BPE 训练、手写 Blackwell 及多架构 CUDA 算子、BF16 混合精度预训练、ChatML 多轮 SFT 与防漂移 DPO 偏好对齐、BF16/INT8/W4A16 权重量化、Paged KV Cache + CUDA Graph 流式推理服务，以及同体量开源模型透明评测。

### 核心实测速览

| 运行时纯净度 | Blackwell 算子独占峰值 (`sm_120a`) | 纯 C++20 语料与 32K BPE | 正确性与生产安全门禁 |
| :--- | :--- | :--- | :--- |
| **0% Python / PyTorch**<br/>单一原生 `flint` 二进制（`g++` + `nvcc` + `cublasLt`） | **292.45 TFLOPS** BF16 GEMM (`cuBLASLt`)<br/>**192.6 / 145.7 TF** FA-2 v3 PTX (**6.3–8.6×**) | **4.46B** 预训练与退火打包 Token<br/>**411.26 MB/s** 英文编码 · `18.97s` 词表训练 | **97 / 97** FP64 与有限差分梯度校验通过<br/>三连 Sanitizer **0 错误** · 320M **89.7K tok/s** |

> **全生命周期验收汇总（Phase 1 M0–M5 收官 · Phase 2.1 系统/内核升级已入库）：**
> - **M0–M1（已验收）：** 多架构 C++20/CUDA 构建、二进制契约、按 PID 精确 NVML 守卫、24 核清洗/13-gram 防污染与 32K BPE（`77/77` 单测）。
> - **M2 + Phase 2.1 内核（已验收）：** 全套 CUDA 算子升级至 **FlashAttention-2 v3 PTX `mma.m16n8k16` + `ldmatrix` + XOR-Swizzle**（前向 **`192.6 TF`** / 反向 **`145.7 TF`**、`0 B spill`、`2–3 blk/SM`）、全量 cuBLASLt 描述符缓存（`292.45 TF`）与 `97/97` 梯度校验 + 三连 Sanitizer `0 errors`。
> - **Phase 2.1 引擎与蒸馏（已验收）：** 选择性激活重计算（`--ckpt-every-k` / `--auto-ckpt`，`3.73e-9` FP32 梯度等价）+ 零气泡异步 Loss 将 **Flint-320M 推至 `89,660 tok/s`（`171.8 TF`, `3.20×` vs v1）@ `12.28 GiB` 显存**；新增纯 POSIX Socket **`flint distill`**（零 Python/libcurl）与默认 `rep_penalty=1.12`。
> - **M3–M4（已验收 — Flint-125M 闭环）：** 预训练（`145.8K tok/s`, 显存 `4,008 MiB`）→ `T=2048` 退火（`EN 87.41 / ZH 42.57 PPL`）→ SFT → DPO → W4A16 **`2,057.6 tok/s`** (`B=1`) / BF16 **`9,460.6 tok/s`** (`B=8`) / 纯 C++ SSE **`1,783.6 tok/s`** (`TTFT 4.02 ms`)。
> - **M5（已验收 — Flint-320M Phase 1 闭环；Phase 2 6.4B+ 满血预训练与 Qwen4 蒸馏推进中）：** Phase 1 32 层预训练（显存 `8,076 MiB`）→ 退火（`WT2 45.02`, `HellaSwag 34.2%`）→ SFT-HQ 与防漂移 DPO（`r_w=+0.416`, **`100%` JSON 合法与 Schema**）→ W4A16 **`203.12 MiB`（3.00×，`<1%` 损耗）** 纯 C++ SSE **`787.3 tok/s`** / **`3.51 ms` TTFT**（`1,178 MiB`）。

---

## 系统全生命周期架构

<p align="center">
  <img src="docs/assets/lifecycle_overview.svg" alt="Figure 1: FlintLM 7 阶段纯 C++20/CUDA 全生命周期系统架构图" width="100%"/>
  <br/>
  <sub><em>Figure 1：FlintLM 纯 C++20/CUDA 七阶段全生命周期系统流转。各阶段间均通过 <code>include/flint/format.hpp</code> 定义的零拷贝二进制契约衔接。</em></sub>
</p>

| 设计维度 | 工程实现方案 | 核心工程收益 |
| :--- | :--- | :--- |
| **零框架原生运行时** | 纯 C++20 + 原生 CUDA C++，不引入 Python、PyTorch 或第三方推理框架。 | 彻底消除高层框架黑盒与调度开销，每一字节显存和每一次 Kernel Launch 均清晰可控。 |
| **全生命周期统一 CLI** | 单一原生二进制（`./build/flint`）统一驱动 `data`、`tokenizer`、`train`、`sft`、`dpo`、`quantize`、`serve`、`eval`。 | 从公开原始语料到 OpenAI 兼容流式 HTTP 服务，一条链路完整可复刻。 |
| **现代深窄解码器架构** | Pre-RMSNorm + Per-Head QK-Norm + NeoX RoPE + GQA + SwiGLU + 词表权重共享（`125M` / `320M`）。 | 遵循 MobileLLM / SmolLM2 深窄最优比例提升表达深度，并借 7:1 GQA 将 2K 上下文 KV 压至 **32 MiB**。 |
| **确定性 ≤ 15 GiB 显存** | 预分配静态连续 `MemoryArena` + 激活重计算 + 分块在线交叉熵 + 按 PID 监控的 NVML 守卫。 | 实测全程锁定 `3.91 GiB`（125M）与 `7.89 GiB`（320M），在共享生产卡上零干扰稳跑。 |
| **多代 CUDA 原生兼容** | 自动探测 `sm_80 / sm_86 / sm_89 / sm_90 / sm_120`，支持 `ARCH=sm_120a` 与 `ARCH_ALL=1`。 | 面向 RTX PRO 6000 Blackwell（`CUDA 13.2.51`）深度压榨算力，同时无痛兼容 Ampere / Ada / Hopper。 |
| **零造假真实数据铁律** | 所有表格、曲线与生成样例均直取真机运行日志与 `compute-sanitizer` 独立审计实据。 | 彻底透明：明示训练 Token 规模、评测窗口口径，并坦诚记录诊断案例与能力边界。 |

---

## 模型家族与 15 GiB 静态显存工程

项目交付两套均已完成全生命周期真机实训与独立验收的精干规格：**Flint-125M**（适合快速闭环验证及 8 GB 显卡复刻）与 **Flint-320M**（32 层深窄旗舰版，验证了显著缩放收益与 `100%` 严格 JSON Schema 遵从能力）。

<p align="center">
  <img src="docs/assets/model_architecture.svg" alt="Figure 2: FlintLM 深窄 Transformer 架构与精确参数规格图" width="100%"/>
  <br/>
  <sub><em>Figure 2：FlintLM 深窄解码器计算图、头文件契约参数三线表与参数占比分布。完整字节级二进制协议见 <a href="docs/zh-CN/01-architecture.md">第 01 章</a>。</em></sub>
</p>

| 模型规格 | 配置文件 | 精确总参数 | 层数 × 隐藏维 | GQA (`Q:KV`) | `d_ff` | 静态训练状态 (`18 B/p`) | BF16 KV (`T=2048`) | 实测 `.flint` (`BF16 / INT8 / W4A16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M** | [`flint_125m.conf`](configs/flint_125m.conf) | `122.71M` | `16L × 768` | `12 : 2` (`6:1`) | `2,048` | `2.06 GiB` | `16.0 MiB` | `234.1 / 141.5 / 97.5 MiB` |
| **Flint-320M** | [`flint_320m.conf`](configs/flint_320m.conf) | `319.35M` | `32L × 896` | `14 : 2` (`7:1`) | `2,688` | `5.35 GiB` | `32.0 MiB` | `609.2 / 333.7 / 203.1 MiB` |

### 静态 15 GiB MemoryArena 与多显卡复刻档位

在发起任何 CUDA 显存分配前，`NvmlGuard`（`src/common/nvml_guard.cpp`）同时校验进程硬上限与宿主机安全余量，宁可提前拒分配也绝不触发 OOM 惊扰线上服务。命令行直接叠加任意档位（如 `flint <cmd> configs/flint_320m.conf configs/vram_16g.conf`）：

<p align="center">
  <img src="docs/assets/vram_layout_15gb.svg" alt="Figure 3: 15 GiB 静态显存池布局与多显卡社区复刻配置图" width="100%"/>
  <br/>
  <sub><em>Figure 3：96 GiB 共享生产卡隔离边界、15.0 GiB 硬上限内 MemoryArena 理论显存分解，以及 8 GB 至 96 GB 多显卡社区复刻配置表。</em></sub>
</p>

| 显存配置档 | 目标硬件类别 | Micro-Batch × 累积 × 序列长 | `max_vram_mb` | NVML 礼让 | 推荐运行场景 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`vram_8g.conf`](configs/vram_8g.conf) | 8 GB 消费级显卡（RTX 3070 / 4060） | `2 × 32 × 1024` | `7,168 MiB` (`7.0G`) | 关闭 | 125M 预训练/SFT · 320M W4A16 推理 (`1.15G`) |
| [`vram_16g.conf`](configs/vram_16g.conf) | 16 GB 与共享生产主机 *（默认安全档）* | `4 × 32 × 2048` | `14,336 MiB` (`14.0G`) | **开启** (`≥ 50%`) | 125M & 320M 完整预训练 + SFT + DPO |
| [`vram_24g.conf`](configs/vram_24g.conf) | 独占 24 GB+ 工作站卡（RTX 3090 / 4090） | `8 × 16 × 2048` | `22,528 MiB` (`22.0G`)¹ | 关闭 | 320M 高吞吐预训练 |

<sub>¹ 为保护共享生产主机，默认对任何超过 `15,360 MiB`（15 GiB）的显存申请执行强制钳位；仅在独占单租户 24 GB+ 显卡上显式导出 `FLINT_ALLOW_HIGH_VRAM=1` 方可解锁 `vram_24g.conf`。</sub>

---

## 实测实验结果与同体量 Benchmark

> **零造假数据铁律：** 下述全部数字均逐字取自 **RTX PRO 6000 Blackwell (`sm_120a`)** 的真机执行日志、`compute-sanitizer` 报告与独占空闲 `bench_kernels` 实测。

### 1. 纯 C++20 语料清洗与 32K Byte-Level BPE（Intel Ultra 9 285K · 24 核实测）

<p align="center">
  <img src="docs/assets/data_and_bpe_stats.svg" alt="Figure 4: 纯 C++20 语料清洗漏斗与 32K BPE 压缩率/吞吐实测图" width="100%"/>
  <br/>
  <sub><em>Figure 4：24 核纯 C++20 清洗/去重/13-gram 防污染真实漏斗统计，以及 32K Byte-Level BPE 跨语种压缩率与多线程编码吞吐实测。</em></sub>
</p>

| 流水线阶段 / 指标 | 实测结果 | 详细说明 |
| :--- | :---: | :--- |
| **Flint-320M 清洗去重防污染漏斗** | `3,138,503 → 3,005,243 篇` (`95.75%`) | `16.14 GiB → 15,063.44 MiB` · 脱敏 `50,996` 处 PII · 拦截 `943` 篇评测集 13-gram 污染 |
| **零拷贝 `.fbin` 打包语料分片** | **`3.943B` + `512.34M` tokens** | 另含 125M (`634.72M`)、`91,453` 条 SFT-HQ（30% JSON）、`19,452` 对 1:1 中英均衡 DPO |
| **32K BPE 训练（`600.12 MiB` 均衡集）** | **总耗时 `18.97s`**（`77/77` 单测全过） | 预分词 `8.08s` (`77.9 MB/s`) + `32,504` 次增量堆合并 `10.24s` |
| **跨语种压缩率与 24 核编码吞吐** | **英 `4.149` / 中 `4.188` / 代码 `2.960` B/tok** | 峰值 **`411.26 MB/s`**（英）、`389.39 MB/s`（代码）、`134.09 MB/s`（中），100% 字节无损 |

### 2. 手写 Blackwell 多架构 CUDA 算子（`RTX PRO 6000 sm_120a`, 纯净独占实测）

> **强制审计门禁：** `97 / 97` FP64 精度与有限差分梯度校验 **PASS** · `compute-sanitizer` **`memcheck` 0 / `racecheck` 0 / `initcheck` 0** · `ARCH_ALL=1` 零警告。

<p align="center">
  <img src="docs/assets/kernel_ncu_profile.svg" alt="Figure 5: Blackwell CUDA 算子带宽、TFLOPS 与加速比实测对比图" width="100%"/>
  <br/>
  <sub><em>Figure 5：RTX PRO 6000 Blackwell 独占空闲状态下各核心算子相较朴素基线的加速比、有效 HBM/L2 带宽及 BF16 Tensor Core 算力实测对比。</em></sub>
</p>

| 算子（`Flint-320M` 典型形状，纯净独占） | 朴素 / v1 基线 | FlintLM 优化内核 | 加速比 | 实测带宽 / 算力 |
| :--- | :---: | :---: | :---: | :--- |
| **BF16 GEMM (`4096×2688×896`)** | `11.3317 ms` (`1.74 TF`) | 手写 `cp.async` WMMA `0.1006 ms` / cuBLASLt **`0.0675 ms`** | **112.6× / 168.0×** | **`196.11 TF`**（cuBLASLt 67.1%）/ **`292.45 TF`** |
| **融合残差 + RMSNorm (`8192×896`)** | `0.4749 ms` (`123.7 GB/s`) | Fused Vec8 **`0.0105 ms`** | **45.41×** | **`5,619.8 GB/s`**（命中 L2） |
| **融合在线 Cross-Entropy (`N=2048,V=32K`)** | `0.8121 ms` (`+256 MiB`) | 原地在线 **`0.1715 ms`**（`0 MiB` 临时显存） | **4.74×** | **`1,565.6 GB/s`**，原生支持 `ignore_index=-100` |
| **FlashAttn-2 v3 前/反向 (`320M T=2048`)** | v1：`0.860 / 3.863 ms` | v3 PTX `mma` **`0.171 / 0.579 ms`**（`0 B` spill） | **5.03× / 6.67×** | **`176.0 / 129.9 TF`**（125M **`192.6 / 145.7 TF`**） |
| **Cold-DRAM 64 层 Decode GEMV (`294 MiB`)** | BF16 `0.2753 ms` | INT8 `0.2089 ms` / W4A16 **`0.1590 ms`** | **1.32× / 1.73×** | BF16 `1,121.6 GB/s` · FlashDecoding 16-split **12.09×** |
| **融合 AdamW (`16M 参数`)** | — | Fused Vec4 **`0.3155 ms`** | — | **`1,596.8 GB/s`**（~89% GDDR7 峰值带宽） |

### 3. 双模型预训练、对齐、推理吞吐与同体量对手收官榜单

<p align="center">
  <img src="docs/assets/pretrain_curves.svg" alt="Figure 6: Flint-125M 与 Flint-320M 真实预训练与 T=2048 退火收敛曲线" width="100%"/>
  <br/>
  <sub><em>Figure 6：Flint-125M（341M tok）与 Flint-320M（275M tok）真实 TSV 预训练与 T=2048 退火收敛轨迹，实证深窄架构缩放优势与全程 ≤ 7.89 GiB 显存锁定。</em></sub>
</p>

<p align="center">
  <img src="docs/assets/inference_and_benchmarks.svg" alt="Figure 8: FlintLM 量化推理吞吐扩展、同卡 HTTP SSE 对比、同窗口量化保真度与同体量公开榜单" width="100%"/>
  <br/>
  <sub><em>Figure 8：BF16/INT8/W4A16 CUDA Graph 解码吞吐扩展、同卡纯 C++ epoll vs. vLLM HTTP SSE 延迟、严格同 32K 窗口量化保真度审计及同体量公开模型参考表。</em></sub>
</p>

| 模型 / 阶段 | 参数量 | 训练 Token 量 | `WT2` PPL | HellaSwag | PIQA | ARC-E | JSON 合法 / Schema | 解码吞吐 (`B=1 / B=8`) | 实测峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M** *（纯 C++/CUDA）* | `123M` | **`0.34B`** | `66.59` | `33.8%` | **`60.0%`** | `37.8%` | `20% / 10%` *（SFT）* | W4A16 **`2,058`** / BF16 **`9,461`** | 训练 `4,008M` · 推理 **`932M`** |
| **Flint-320M** *（纯 C++/CUDA）* | `319M` | **`0.275B`** | **`45.02`** | **`34.2%`** | `59.6%` | `35.8%` | **`100% / 100%`** *(EM 53.8–61.5%)* | W4A16 **`755`** / BF16 **`4,343`** | 训练 `8,076M` · 推理 **`1,178M`** |
| *GPT-2 Small (Radford '19)* | *124M* | *~10B* | *29.41* | *31.1%* | *~62.9%* | *~43.8%* | — | — | — |
| *GPT-2 Medium (Radford '19)* | *355M* | *~10B* | *22.76* | *~33–43%* | *~65–68%* | *~45–49%* | — | — | — |
| *SmolLM2-135M / 360M (arXiv:2502)* | *135M / 360M* | *2.0T / 4.0T* | — | *42.1% / 54.5%* | *68.4% / 71.7%* | *43.9% / 53.0%\** | — | — | — |
| *Gemma-3-270M (官方模型卡)* | *270M* | *6.0T* | — | *37.7% (IT)* | *67.7% (PT)* | *57.7% (PT)* | — | — | — |
| *Qwen3-0.6B (官方技术报告)* | *600M* | *36.0T* | — | *~52.9%* | *69.7%* | *66.2%* | — | — | — |

> **纯 C++20 `epoll` OpenAI HTTP/SSE 实测（`flint serve`, 暖态 128 tok）：** **Flint-125M W4A16** 达 **`1,783.6 tok/s`** / **`4.02 ms` TTFT**（`932 MiB` 显存）；**Flint-320M W4A16** 达 **`787.3 tok/s`** / **`3.51 ms` TTFT**（`1,178 MiB` 显存）；同卡 `vLLM Qwen3.5-0.8B`（`800M`）为 `575.5 tok/s` / `22.32 ms` TTFT。Flint 行取各阶段实测最佳分项；完整分阶段明细、SFT/DPO 曲线（Fig. 7）、严格同 32K 窗口量化对拍（W4A16 `<1%` PPL 损耗）及逐字对话样例详见 [第 05–07 章](docs/zh-CN/07-inference-and-benchmarks.md)。

---

## 快速上手与复刻

**环境依赖：** `g++ ≥ 11`（C++20）、NVIDIA CUDA Toolkit `12.x / 13.x`（`nvcc`、`cublasLt`、`cudart`）、`make`、`curl`、`zstd` —— **全程零 Python 依赖**。

```bash
# 1. 克隆仓库并一键编译（自动通过 nvidia-smi 探测本机 GPU SM 架构）
git clone https://github.com/kittors/flint-lm.git && cd flint-lm
make -j$(nproc)

# 2. 运行二进制契约、15 GiB 守卫并编译执行全套单测与算子基准
make test-m0
make tests && make benchmarks
./build/test_data_tok && ./build/test_kernels && ./build/bench_kernels

# 3. 查看版本与 GPU 显存红线遥测
./build/flint version
./build/flint check-gpu --config configs/vram_16g.conf --simulate-alloc-mb 12288
```

<details>
<summary><strong>进阶多架构编译参数与完整 CLI 子命令总览</strong></summary>

```bash
make info                      # 查看自动探测到的编译器、CUDA 版本与目标 SM
make ARCH=sm_120a -j$(nproc)   # 启用 Blackwell 加速特性 (RTX PRO 6000 / B200)
make ARCH=sm_89   -j$(nproc)   # 显式编译 Ada Lovelace (RTX 4090 / L4)
make ARCH=sm_80   -j$(nproc)   # 显式编译 Ampere (A100；RTX 3090 用 sm_86)
make ARCH_ALL=1   -j$(nproc)   # 多架构胖二进制 (sm_80/86/89/90/120 + PTX)
make CPU_ONLY=1   -j$(nproc)   # 纯 C++20 CPU 构建（数据清洗 / 分词 / 配置工具）
```

| 子命令 | 所属里程碑与能力 | 当前状态 |
| :--- | :--- | :---: |
| `flint version` / `status` / `check-config` / `check-gpu` | M0：二进制契约、配置叠加校验与按 PID 精确 NVML 守卫 | ✅ 已验收 |
| `flint data` | M1：24 核纯 C++20 Parquet/JSONL 清洗、去重、SFT-HQ 与 DPO 均衡器 | ✅ 已验收 |
| `flint tokenizer` | M1：Byte-Level 32K BPE 训练（`.ftok`）与 `.fbin` 分片打包 | ✅ 已验收 |
| `make tests && make benchmarks` *（构建）* | M2：编译 `test_data_tok` (77/77)、`test_kernels` (97/97)、`test_engine` 与 `bench_kernels` | ✅ 已验收 |
| `flint train` / `flint sft` / `flint dpo` / `flint distill` | M3/M5/P2：选择性重算预训练（`89.7K tok/s`）、SFT、DPO 与 POSIX 蒸馏 | ✅ 已验收（125M & 320M） |
| `flint quantize` / `flint serve` / `flint chat` | M4/M5：BF16/INT8/W4A16 导出、纯 C++20 CUDA Graph SSE 服务与终端对话 | ✅ 已验收（125M & 320M） |
| `flint eval` / `flint bench` | M4/M5：PPL、HellaSwag、PIQA、ARC-E、C-Eval、JSON 与同 32K 量化对拍 | ✅ 已验收（125M & 320M） |

</details>

<details>
<summary><strong>完整仓库目录结构</strong></summary>

```text
flint-lm/
├── Makefile                    # 多架构 C++20/CUDA 构建系统（自动探测 sm_80..120 / ARCH_ALL / CPU_ONLY）
├── LICENSE                     # Apache-2.0 开源协议
├── README.md / README.zh-CN.md # 严格镜像的中英双语主入口
├── configs/                    # flint_125m.conf, flint_320m.conf, vram_{8g,16g,24g}.conf
├── include/flint/              # types, config, format, tensor, model, nvml_guard, kernels
├── src/
│   ├── main.cpp                # 统一 `flint` 命令行入口
│   ├── common/                 # config.cpp, nvml_guard.cpp, cuda_probe.cu
│   ├── data/                   # 24 核纯 C++20 Parquet/JSONL 清洗、去重与混合器
│   ├── tokenizer/              # Byte-Level 32K BPE 训练、编解码与 .fbin 打包器
│   ├── kernels/                # 手写 CUDA 前反向与量化推理内核
│   ├── model/                  # 深窄 Transformer 计算图、激活重计算与静态 MemoryArena
│   ├── train/ & align/         # 异步 Pinned DataLoader、BF16 训练引擎、ChatML SFT 与 DPO
│   └── infer/ & eval/          # 离线量化、Paged KV、CUDA Graph SSE 服务与评测套件
├── scripts/                    # 阶段 01..07 一键复刻 Shell 脚本
├── tests/                      # C++20 单元测试、FP64 算子梯度校验与微基准
├── data/                       # 公开开源数据集清单（含 URL、许可证与 SHA-256）
└── docs/                       # 严格镜像的中英 7 章实战手册、FIGURE_STYLE.md 与矢量图表
```

</details>

---

## 中英双语工程手册

每个里程碑均同步交付严格镜像的中文与英文技术手册，详尽记录设计权衡、数学推导、字节级数据结构图解、关键 C++/CUDA 源码剖析、一键复现命令与排障指南。

| 章节 | 主题 | 简体中文 | English | 配套图表 | 状态 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **01** | **架构设计、二进制契约与 15 GiB 静态显存工程** | [01-architecture.md](docs/zh-CN/01-architecture.md) | [01-architecture.md](docs/en/01-architecture.md) | Fig. 1–3 | ✅ 终版验收 |
| **02** | **24 核纯 C++20 数据清洗、去重与语料配比** | [02-data-pipeline.md](docs/zh-CN/02-data-pipeline.md) | [02-data-pipeline.md](docs/en/02-data-pipeline.md) | Fig. 4 | ✅ 终版验收 |
| **03** | **从零纯 C++20 实现 Byte-Level 32K BPE 分词器** | [03-bpe-tokenizer.md](docs/zh-CN/03-bpe-tokenizer.md) | [03-bpe-tokenizer.md](docs/en/03-bpe-tokenizer.md) | Fig. 4 | ✅ 终版验收 |
| **04** | **面向 Blackwell 与多代架构的高性能手写 CUDA 算子** | [04-cuda-kernels.md](docs/zh-CN/04-cuda-kernels.md) | [04-cuda-kernels.md](docs/en/04-cuda-kernels.md) | Fig. 5 | ✅ 终版验收 |
| **05** | **预训练引擎：混合精度、激活重计算与真实收敛实录** | [05-pretraining.md](docs/zh-CN/05-pretraining.md) | [05-pretraining.md](docs/en/05-pretraining.md) | Fig. 6 | ✅ 终版验收 |
| **06** | **后训练对齐：ChatML 多轮 SFT 与防漂移 DPO** | [06-sft-and-dpo.md](docs/zh-CN/06-sft-and-dpo.md) | [06-sft-and-dpo.md](docs/en/06-sft-and-dpo.md) | Fig. 7 | ✅ 终版验收 |
| **07** | **离线量化、CUDA Graph 极速推理服务与同体量评测** | [07-inference-and-benchmarks.md](docs/zh-CN/07-inference-and-benchmarks.md) | [07-inference-and-benchmarks.md](docs/en/07-inference-and-benchmarks.md) | Fig. 8 | ✅ 终版验收 |
| **08** | **工程攻坚、排雷实录与全链路演进路径** | [08-engineering-postmortems.md](docs/zh-CN/08-engineering-postmortems.md) | [08-engineering-postmortems.md](docs/en/08-engineering-postmortems.md) | Fig. 9 | ✅ 终版验收 |

---

## 引用

如果你在研究、博客或工程中参考了 FlintLM 的纯 C++/CUDA 算子实现、静态显存池设计或可复现实验基准，欢迎引用：

```bibtex
@software{flintlm2027,
  title   = {FlintLM: End-to-End Bilingual Large Language Model in Pure C++20 and Native CUDA},
  author  = {kittors and FlintLM Contributors},
  year    = {2027},
  url     = {https://github.com/kittors/flint-lm},
  license = {Apache-2.0}
}
```

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源。全部 C++20/CUDA 源代码、二进制格式契约、配置文件及中英双语技术手册均可自由学习、修改与学术/商业复刻。
