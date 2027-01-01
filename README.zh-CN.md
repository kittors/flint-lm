<div align="center">

# 🔥 FlintLM

**100% 纯 C++20 与原生 CUDA C++ 打造的文本大语言模型全生命周期工程 —— 从原始文本到量化极速推理服务**

*零 Python · 零 PyTorch · 零第三方框架黑盒 · 硬限 ≤ 15 GiB 静态显存安全红线*

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)](Makefile)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%E2%86%92%20sm__120a-76B900?style=flat-square&logo=nvidia&logoColor=white)](Makefile)
[![Zero Python](https://img.shields.io/badge/Python%20%E8%BF%90%E8%A1%8C%E6%97%B6-0%25-D9480F?style=flat-square)](docs/zh-CN/01-architecture.md)
[![VRAM Cap](https://img.shields.io/badge/%E9%9D%99%E6%80%81%E6%98%BE%E5%AD%98%E7%BA%A2%E7%BA%BF-%E2%89%A4%2015%20GiB-047857?style=flat-square)](configs/vram_16g.conf)
[![License](https://img.shields.io/badge/License-Apache--2.0-1D4ED8?style=flat-square)](LICENSE)

[**English**](README.md) | **简体中文**

</div>

---

**FlintLM**（`kittors/flint-lm`）是一套完全开放、可逐行审计、可完整复刻的大语言模型全栈工程：它**不依赖任何一行 Python 或 PyTorch 运行时**，仅凭原生 **C++20 与 CUDA C++**，从零走通现代中英双语大模型的全部 **7 大工程阶段**。

从 24 核多线程数据清洗去重、手写 Byte-Level BPE 分词器、面向 Blackwell 及多代架构的高性能 CUDA 算子、BF16 混合精度预训练与激活重计算、ChatML 多轮 SFT 与 DPO 偏好对齐，到 BF16/INT8/W4A16 权重量化、Paged KV Cache + CUDA Graph 流式推理服务，再到同体量开源模型公平对比评测——每个阶段都配有翔实的中英双语图文手册与一键复刻脚本，让任何拥有 8 GB 到 96 GB NVIDIA 显卡的开发者都能完整跑通并复现全部实验结果。

<p align="center">
  <img src="docs/assets/lifecycle_overview.svg" alt="FlintLM 7 阶段纯 C++20/CUDA 全生命周期架构全景图" width="100%"/>
</p>

---

## 核心工程特性

| 维度 | 架构与工程决策 | 实际收益 |
| :--- | :--- | :--- |
| **100% 纯 C++20 / CUDA** | 核心管线零 Python、零 PyTorch、零深度学习框架依赖，仅需 `g++`、`nvcc`、`cudart` 与 `cublasLt`。 | 彻底消除高层框架黑盒与 Python 调度开销，每一字节显存和每一次 Kernel Launch 均清晰可控。 |
| **完整 7 阶段全生命周期** | 数据清洗 → BPE 分词 → 手写算子 → 预训练 → SFT/DPO → 量化推理服务 → 同体量评测，统一由 `flint` CLI 驱动。 | 不是只做前向推理的玩具演示，而是从零训练、对齐、量化并部署真正可用的中英模型。 |
| **现代深窄架构范式** | Pre-RMSNorm + Per-Head QK-Norm + NeoX RoPE + GQA + SwiGLU + 词表权重共享（`Flint-125M` 与 `Flint-320M`）。 | 在有限参数下通过加深网络提升推理表征能力，同时借 7:1 GQA 将 2K 上下文 KV Cache 压缩至仅 **32 MiB**。 |
| **确定性 ≤ 15 GiB 显存工程** | 预分配连续静态 `MemoryArena` + 激活重计算 + 分块在线交叉熵 + 动态 NVML 生产安全守卫。 | 既可在共享生产卡上稳守 15 GiB 绝对红线（检测邻近服务繁忙自动步间休眠礼让），又让 16 GB 消费卡直接复刻。 |
| **多架构原生 CUDA 兼容** | 自动探测 `sm_80 / sm_86 / sm_89 / sm_90 / sm_120`，支持 `ARCH=sm_120a` Blackwell 特性与 `ARCH_ALL=1` 多架构胖二进制。 | 在 RTX PRO 6000 Blackwell（`sm_120a`, CUDA 13.2）上压榨算力，同时完美兼容 RTX 30/40/A100/H100。 |
| **严格真实数据驱动** | 文档中的每一条 Loss 曲线、`ncu` 带宽柱状图、吞吐数据与评测得分均直接源于真实运行日志。 | 绝不编造实验数字；每章附精确复现命令、预期输出与踩坑排查指南。 |

---

## 模型家族：Flint-125M 与 Flint-320M

项目提供两套共享同一二进制与算子契约的模型规格：**Flint-125M**（适合快速全链路闭环验证及 8 GB 消费级显卡复刻）与 **Flint-320M**（32 层深窄旗舰版，借鉴 MobileLLM / SmolLM2 的深窄小模型最优比例）。

<p align="center">
  <img src="docs/assets/model_architecture.svg" alt="FlintLM 深窄现代 Transformer 架构解剖图" width="100%"/>
</p>

| 架构参数 | Flint-125M (`configs/flint_125m.conf`) | Flint-320M (`configs/flint_320m.conf`) |
| :--- | :---: | :---: |
| **核心组件** | Pre-RMSNorm · QK-Norm · NeoX RoPE · GQA · SwiGLU | Pre-RMSNorm · QK-Norm · NeoX RoPE · GQA · SwiGLU |
| **词表大小 (`vocab_size`)** | `32,768`（Byte-Level BPE，前 8 个固定 ChatML ID） | `32,768`（Byte-Level BPE，前 8 个固定 ChatML ID） |
| **隐藏维度 (`d_model`)** | `768` | `896` |
| **层数 (`n_layers`)** | `16` | `32` *（深窄结构，宽高比 28）* |
| **注意力头 (`n_heads` : `n_kv_heads`)** | `12 : 2` *（GQA 6:1）* | `14 : 2` *（GQA 7:1）* |
| **单头维度 (`head_dim`)** | `64` | `64` |
| **SwiGLU 中间维 (`d_ff`)** | `2,048` | `2,688` |
| **最大上下文 (`max_seq_len`)** | `2,048` | `2,048` |
| **词嵌入参数（共享输出头）** | `25,165,824` (`25.17M`) | `29,360,128` (`29.36M`) |
| **非词嵌入骨干参数** | `97,544,960` (`97.54M`) | `289,993,600` (`289.99M`) |
| **精确总参数量** | **`122,710,784` (`122.71M`)** | **`319,353,728` (`319.35M`)** |
| **静态训练状态（18 字节/参数）** | `2.06 GiB` *（BF16 权重 + FP32 主权重/梯度/AdamW）* | `5.35 GiB` *（BF16 权重 + FP32 主权重/梯度/AdamW）* |
| **BF16 KV Cache (`T = 2048`)** | `16.00 MiB`（`8.00 KiB / token`） | `32.00 MiB`（`16.00 KiB / token`） |
| **推理权重体积（BF16 / INT8 / W4A16）** | `234 MiB` / `~142 MiB` / `~96 MiB` | `609 MiB` / `~334 MiB` / `~199 MiB` |

> 完整的数学推导、四大零拷贝二进制协议字节级解剖（`.fbin` / `.ftok` / `.flint` / `.fckpt`）与 `NvmlGuard` 源码剖析，请阅读 [**第 01 章：架构设计、二进制契约与 15 GiB 静态显存工程**](docs/zh-CN/01-architecture.md)。

---

## 15 GiB 静态显存安全工程与多显卡复刻档位

FlintLM 拒绝依赖不可控的动态显存分配器增长。在执行任何 CUDA 显存池申请前，`NvmlGuard`（`src/common/nvml_guard.cpp`）会同时校验当前进程显存上限与宿主机剩余显存安全余量。在共享生产卡（如本项目的 RTX PRO 6000 Blackwell 96 GB）上，程序默认死锁 **15 GiB 绝对红线（14 GiB 安全水位）**，并在监测到邻近线上服务 GPU 利用率升高时于优化器步间自动礼让休眠。

<p align="center">
  <img src="docs/assets/vram_layout_15gb.svg" alt="15 GiB 静态显存池布局与多显卡社区复刻配置图" width="100%"/>
</p>

只需在模型配置后叠加对应的显存档位配置文件（如 `flint <cmd> configs/flint_320m.conf configs/vram_16g.conf`），即可无缝适配不同显存容量的显卡：

| 显存配置文件 | 目标硬件 | Micro-Batch / 累积 / 序列长 | `max_vram_mb` | NVML 礼让 | 推荐运行任务 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`configs/vram_8g.conf`](configs/vram_8g.conf) | 8 GB 消费级显卡（RTX 3070 / 4060 / 移动版） | `2 × 32 × 1024` | `7,168 MiB` (`7.0 GiB`) | 关闭 | Flint-125M 预训练与 SFT · Flint-320M W4A16 推理 |
| [`configs/vram_16g.conf`](configs/vram_16g.conf) | 16 GB 显卡与共享主机 *（默认安全档）* | `4 × 32 × 2048` | `14,336 MiB` (`14.0 GiB`) | **开启** (`≥ 50%`) | Flint-320M 完整预训练 + SFT + DPO |
| [`configs/vram_24g.conf`](configs/vram_24g.conf) | 独占 24 GB+ 工作站显卡（RTX 3090 / 4090 / A10G） | `8 × 16 × 2048` | `22,528 MiB` (`22.0 GiB`)¹ | 关闭 | Flint-320M 高吞吐预训练 |

<sub>¹ 为保障共享宿主机安全，FlintLM 默认在初始化阶段将任意大于 `15,360 MiB`（15 GiB）的显存请求强制钳位至 15 GiB。仅当在独占单租户 24 GB+ 显卡上运行时，显式导出 `FLINT_ALLOW_HIGH_VRAM=1` 方可解锁 `vram_24g.conf`。</sub>

---

## 快速上手与多架构编译复刻

### 环境要求
- **C++ 编译器**：`g++` ≥ 11（需支持 C++20；已在 `g++ 13.3` 验证通过）
- **CUDA 工具链** *（GPU 构建）*：CUDA 12.x / 13.x（`nvcc`、`cublasLt`、`cudart`；已在 CUDA `13.2.51` + `sm_120a` 验证通过）
- **基础系统工具**：`make`、`ar`、`bash`、`curl`、`zstd` / `gzip` *（全程零 Python 依赖）*

### 1. 一键编译

```bash
git clone https://github.com/kittors/flint-lm.git
cd flint-lm

# 查看自动检测到的编译器与 GPU SM 架构
make info

# 默认编译（自动通过 nvidia-smi 探测本机算力架构）
make -j$(nproc)

# 可选架构覆盖参数：
make ARCH=sm_120a -j$(nproc)   # 启用 Blackwell 架构加速特性 (RTX PRO 6000 / B200)
make ARCH=sm_89   -j$(nproc)   # 显式指定 Ada Lovelace (RTX 4090 / L4)
make ARCH=sm_80   -j$(nproc)   # 显式指定 Ampere (A100 / 30系用 sm_86)
make ARCH_ALL=1   -j$(nproc)   # 编译多架构胖二进制 (sm_80/86/89/90/120 + PTX)
make CPU_ONLY=1   -j$(nproc)   # 纯 C++20 CPU 构建（可独立运行配置校验/清洗/分词工具）
```

### 2. 验证二进制契约与 NVML 显存红线守卫（Milestone 0）

```bash
# 运行 Milestone 0 全套自检（版本契约、4 套配置叠加校验与 >15 GiB 越界拦截实测）
make test-m0

# 或分步体验各诊断命令：
./build/flint version
./build/flint check-config configs/flint_320m.conf configs/vram_16g.conf
./build/flint check-gpu --config configs/vram_16g.conf --simulate-alloc-mb 12288
```

### 3. 全生命周期统一 CLI 命令总览

全部 7 个阶段均通过同一个原生二进制文件 `./build/flint` 调度：

| 子命令 | 所属阶段 | 当前状态 |
| :--- | :--- | :---: |
| `flint version` / `status` / `check-config` / `check-gpu` | M0：二进制契约、配置叠加校验与 NVML 显存守卫 | ✅ 已就绪 |
| `flint data` | M1：24 核纯 C++20 数据清洗、去重与配比混合 | 🚧 开发中 |
| `flint tokenizer` | M1：Byte-Level 32K BPE 训练（`.ftok`）与 `.fbin` 分片打包 | 🚧 开发中 |
| `make tests && make benchmarks` | M2：CUDA 算子 FP64 误差与梯度校验、`compute-sanitizer`、`ncu` | 🚧 开发中 |
| `flint train` | M3/M5：BF16 混合精度预训练与高质量退火（125M / 320M） | ⏳ 排期中 |
| `flint sft` / `flint dpo` | M3/M5：ChatML Assistant-only SFT 与 Reference-Logprob DPO | ⏳ 排期中 |
| `flint quantize` / `flint serve` / `flint chat` | M4：BF16/INT8/W4A16 量化导出、CUDA Graph SSE 服务与终端对话 | ⏳ 排期中 |
| `flint eval` / `flint bench` | M4/M5：PPL、HellaSwag、PIQA、ARC-E、JSON 与吞吐压测 | ⏳ 排期中 |

---

## 中英双语教科书级开源手册（全 7 章）

每个里程碑同步更新中英文双语章节，涵盖**设计动机与权衡、数学推导与字节级数据结构图解、关键 C++/CUDA 源码剖析、精确一键复现命令、预期输出与踩坑排查**。

| 章节 | 主题 | 中文文档 | English Docs | 配套视觉图表 | 状态 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **01** | **架构设计、二进制契约与 15 GiB 静态显存工程** | [01-architecture.md](docs/zh-CN/01-architecture.md) | [01-architecture.md](docs/en/01-architecture.md) | `lifecycle_overview.svg`、`model_architecture.svg`、`vram_layout_15gb.svg` | ✅ 已完成 |
| **02** | **24 核纯 C++20 数据清洗、去重与语料配比** | `docs/zh-CN/02-data-pipeline.md` | `docs/en/02-data-pipeline.md` | 数据清洗漏斗与配比占比图 | 🚧 待 M1 实测回填 |
| **03** | **从零纯 C++20 实现 Byte-Level 32K BPE 分词器** | `docs/zh-CN/03-bpe-tokenizer.md` | `docs/en/03-bpe-tokenizer.md` | 中英压缩率与编码吞吐对比图 | 🚧 待 M1 实测回填 |
| **04** | **面向 Blackwell 与多代架构的高性能手写 CUDA 算子** | `docs/zh-CN/04-cuda-kernels.md` | `docs/en/04-cuda-kernels.md` | `ncu` 优化前后带宽与算力对比图 | 🚧 待 M2 采集回填 |
| **05** | **预训练引擎：混合精度、激活重计算与收敛实录** | `docs/zh-CN/05-pretraining.md` | `docs/en/05-pretraining.md` | 125M / 320M Loss、PPL 与 MFU 曲线 | ⏳ 待 M3/M5 实跑回填 |
| **06** | **后训练对齐：ChatML 多轮 SFT 与 DPO 偏好优化** | `docs/zh-CN/06-sft-and-dpo.md` | `docs/en/06-sft-and-dpo.md` | 对齐曲线与真实中英多轮对话样例 | ⏳ 待 M3/M5 实跑回填 |
| **07** | **量化、CUDA Graph 极速推理服务与同体量评测** | `docs/zh-CN/07-inference-and-benchmarks.md` | `docs/en/07-inference-and-benchmarks.md` | TTFT / Decode tok/s 与同体量榜单 | ⏳ 待 M4/M5 实跑回填 |

---

## 实测实验结果与同体量 Benchmark 看板

> **真实数据铁律**：下表所有指标将严格取自各阶段在真机实跑产出的 TSV 训练日志、`compute-sanitizer` 报告与 `ncu` 性能剖析结果，**绝不编造或预填任何未经验证的实验数据**。

### Milestone 1–2：数据清洗、BPE 分词与手写 CUDA 算子
*待 M1 与 M2 实跑完成后回填（含清洗漏斗过滤比、中英文 Token 压缩率、算子 FP64 误差与梯度检验结果、`compute-sanitizer` 0 报错验证以及 `ncu` GB/s 与 TFLOPS 优化对比图）。*

### Milestone 3–5：预训练、对齐、推理吞吐与同体量开源模型对比

| 模型 | 参数量 | 推理精度 | 验证集 PPL (EN / ZH) | HellaSwag | PIQA | ARC-E | JSON 格式遵从 | Decode tok/s | 实测峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M** | `122.71M` | BF16 / INT8 / W4A16 | *待 M3 回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待 M4 回填* | *硬限 ≤ 14 GiB* |
| **Flint-320M** | `319.35M` | BF16 / INT8 / W4A16 | *待 M5 回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待 M5 回填* | *硬限 ≤ 14 GiB* |
| *同体量基线（GPT-2M / SmolLM2-360M / Gemma-3-270M）* | *270M–360M* | *同机同口径实测* | *待 M5 回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待 M5 回填* | — |

---

## 仓库目录结构

```text
flint-lm/
├── Makefile                    # 多架构 C++20/CUDA 构建系统（自动探测 sm_80..120 / ARCH_ALL / CPU_ONLY）
├── LICENSE                     # Apache-2.0 开源协议
├── README.md                   # 英文主文档入口
├── README.zh-CN.md             # 中文主文档入口
├── configs/
│   ├── flint_125m.conf         # Flint-125M 模型、预训练、SFT/DPO 与推理默认配置
│   ├── flint_320m.conf         # Flint-320M 深窄旗舰版配置
│   ├── vram_8g.conf            # 8 GB 消费卡显存叠加档（上限 7.0 GiB）
│   ├── vram_16g.conf           # 16 GB 与共享生产主机安全档（上限 14.0 GiB + NVML 礼让）
│   └── vram_24g.conf           # 24 GB 独占显卡高吞吐档（需显式 FLINT_ALLOW_HIGH_VRAM=1）
├── include/flint/
│   ├── types.hpp               # 标量/BF16 类型、15 GiB 安全常量、8 个特殊 Token ID、Status
│   ├── config.hpp              # ModelConfig、Train/Align/Infer/VramGuardConfig 与叠加加载器
│   ├── format.hpp              # 紧凑二进制头契约：.fbin / .ftok / .flint / .fckpt
│   ├── tensor.hpp              # 无所有权 TensorView 与静态显存分项统计结构
│   ├── model.hpp               # LayerWeightViews、LayerGradViews、PagedKVCacheSpec 与 CLI 入口
│   ├── nvml_guard.hpp          # 运行时 NVML 监控、分配闸门与步间礼让接口
│   └── kernels.hpp             # 统一 CUDA 算子契约（BSHD、FP32 梯度累加、CUDA Graph 兼容）
├── src/
│   ├── main.cpp                # 统一 `flint` 命令行路由
│   ├── common/                 # config.cpp、nvml_guard.cpp、cuda_probe.cu
│   ├── data/                   # 24 核纯 C++20 数据清洗、去重与混合器（M1）
│   ├── tokenizer/              # 从零 Byte-Level BPE 训练、编解码与 .fbin 打包器（M1）
│   ├── kernels/                # 手写 CUDA C++ 前反向与量化推理内核（M2）
│   ├── model/                  # Transformer 计算图、激活重计算与 MemoryArena（M3）
│   ├── train/                  # 异步 Pinned Memory DataLoader、BF16 训练循环与 TSV 日志（M3）
│   ├── align/                  # ChatML SFT 与 Reference-Logprob DPO 对齐（M3）
│   ├── infer/                  # 权重离线量化、Paged KV、CUDA Graph 引擎与 epoll SSE 服务（M4）
│   └── eval/                   # PPL、HellaSwag、PIQA、ARC-E、JSON 与吞吐压测器（M4）
├── scripts/                    # 阶段 01..07 一键复刻 Shell 脚本
├── tests/                      # C++20 单元测试、FP64 算子精度对拍与基准测试
├── data/                       # 开源数据集清单（含 URL、许可证与 SHA-256）
└── docs/
    ├── en/                     # 英文 7 章全生命周期深度技术手册
    ├── zh-CN/                  # 中文 7 章全生命周期深度技术手册
    └── assets/                 # 亮/暗主题通用高清矢量 SVG 工程图
```

---

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 协议开源。所有 C++20/CUDA 源代码、二进制格式规范、配置文件与双语技术手册均可自由学习、修改、研究与复刻。
