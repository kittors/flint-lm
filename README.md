<div align="center">

# 🔥 FlintLM

**A 100% Pure C++20 & Native CUDA C++ Full-Lifecycle Large Language Model — From Raw Text to Quantized Inference Server**

*Zero Python · Zero PyTorch · Zero Runtime Frameworks · Hard ≤ 15 GiB VRAM Safety Budget*

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)](Makefile)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%E2%86%92%20sm__120a-76B900?style=flat-square&logo=nvidia&logoColor=white)](Makefile)
[![Zero Python](https://img.shields.io/badge/Python%20Runtime-0%25-D9480F?style=flat-square)](docs/en/01-architecture.md)
[![VRAM Cap](https://img.shields.io/badge/Static%20VRAM-%E2%89%A4%2015%20GiB-047857?style=flat-square)](configs/vram_16g.conf)
[![License](https://img.shields.io/badge/License-Apache--2.0-1D4ED8?style=flat-square)](LICENSE)

**English** | [**简体中文**](README.zh-CN.md)

</div>

---

**FlintLM** (`kittors/flint-lm`) is an open, fully reproducible engineering blueprint that builds a modern bilingual (English / Chinese) large language model from raw text to a streaming OpenAI-compatible inference server using **nothing but pure C++20 and native CUDA C++**.

Every stage of the modern LLM lifecycle — multi-core corpus cleaning & deduplication, byte-level BPE tokenizer training, hand-tuned Blackwell / multi-architecture CUDA kernels, BF16 mixed-precision pretraining with activation checkpointing, ChatML SFT & DPO alignment, INT8/W4A16 quantization, Paged KV Cache + CUDA Graph inference, and apples-to-apples peer benchmarking — is implemented transparently in this repository, paired with complete bilingual documentation so anyone with an NVIDIA GPU (8 GB to 96 GB) can study and reproduce every single result.

<p align="center">
  <img src="docs/assets/lifecycle_overview.svg" alt="FlintLM 7-Stage Pure C++20/CUDA Full-Lifecycle Architecture" width="100%"/>
</p>

---

## Why FlintLM?

| Pillar | Engineering Decision | Why It Matters |
| :--- | :--- | :--- |
| **100% Pure C++20 / CUDA** | Zero Python, zero PyTorch, zero external ML runtimes. Only `g++`, `nvcc`, `cudart`, and `cublasLt`. | Eliminates framework black boxes and Python dispatch overhead; every byte and kernel launch is inspectable. |
| **Complete 7-Stage Lifecycle** | Data → BPE → Kernels → Pretrain → SFT/DPO → Quant/Serve → Benchmarks under one unified CLI (`flint`). | Not a toy forward-pass demo — a full end-to-end pipeline producing real aligned, quantized, deployable models. |
| **Modern Deep-Narrow Design** | Pre-RMSNorm + Per-Head QK-Norm + NeoX RoPE + GQA + SwiGLU + Tied Embeddings (`Flint-125M` & `Flint-320M`). | Maximizes reasoning depth per parameter while shrinking KV cache by up to **7×** (`32 MiB` @ 2K ctx on 320M). |
| **Deterministic ≤ 15 GiB VRAM** | Static `MemoryArena`, activation checkpointing, chunked online cross-entropy, and dynamic NVML safety guard. | Safe to train on shared production GPUs (hard 15 GiB cap + automatic co-tenancy yield) and 16 GB consumer cards. |
| **Multi-Arch CUDA Native** | Auto-detects `sm_80 / sm_86 / sm_89 / sm_90 / sm_120`, with `ARCH=sm_120a` Blackwell tuning and `ARCH_ALL=1`. | Tuned on RTX PRO 6000 Blackwell (`sm_120a`, CUDA 13.2) while compiling cleanly on Ampere / Ada / Hopper GPUs. |
| **Evidence-First Open Docs** | Every chart, loss curve, `ncu` roofline, and benchmark score comes strictly from verified execution logs. | Zero fabricated metrics; every stage includes exact one-command reproduction steps and troubleshooting notes. |

---

## Model Family: Flint-125M & Flint-320M

FlintLM ships two tightly aligned configurations: **Flint-125M** (rapid end-to-end verification & 8 GB GPU friendly) and **Flint-320M** (deep-narrow 32-layer flagship model inspired by MobileLLM / SmolLM2 depth scaling).

<p align="center">
  <img src="docs/assets/model_architecture.svg" alt="FlintLM Deep-Narrow Transformer Architecture" width="100%"/>
</p>

| Parameter | Flint-125M (`configs/flint_125m.conf`) | Flint-320M (`configs/flint_320m.conf`) |
| :--- | :---: | :---: |
| **Architecture** | Pre-RMSNorm · QK-Norm · NeoX RoPE · GQA · SwiGLU | Pre-RMSNorm · QK-Norm · NeoX RoPE · GQA · SwiGLU |
| **Vocabulary (`vocab_size`)** | `32,768` (Byte-Level BPE, 8 fixed ChatML IDs) | `32,768` (Byte-Level BPE, 8 fixed ChatML IDs) |
| **Hidden Size (`d_model`)** | `768` | `896` |
| **Layers (`n_layers`)** | `16` | `32` *(Deep-Narrow, aspect ratio 28)* |
| **Attention Heads (`n_heads` : `n_kv_heads`)** | `12 : 2` *(GQA 6:1)* | `14 : 2` *(GQA 7:1)* |
| **Head Dimension (`head_dim`)** | `64` | `64` |
| **SwiGLU FFN Width (`d_ff`)** | `2,048` | `2,688` |
| **Max Context (`max_seq_len`)** | `2,048` | `2,048` |
| **Tied Embedding Params** | `25,165,824` (`25.17M`) | `29,360,128` (`29.36M`) |
| **Non-Embedding Params** | `97,544,960` (`97.54M`) | `289,993,600` (`289.99M`) |
| **Exact Total Parameters** | **`122,710,784` (`122.71M`)** | **`319,353,728` (`319.35M`)** |
| **Static Train States (18 B/param)** | `2.06 GiB` *(BF16 W + FP32 Master/Grad/AdamW)* | `5.35 GiB` *(BF16 W + FP32 Master/Grad/AdamW)* |
| **BF16 KV Cache @ `T = 2048`** | `16.00 MiB` (`8.00 KiB / tok`) | `32.00 MiB` (`16.00 KiB / tok`) |
| **Inference Weights (BF16 / INT8 / W4A16)** | `234 MiB` / `~142 MiB` / `~96 MiB` | `609 MiB` / `~334 MiB` / `~199 MiB` |

> Deep architectural derivations, exact byte-level binary protocols (`.fbin`, `.ftok`, `.flint`, `.fckpt`), and `NvmlGuard` code walkthroughs are documented in [**Chapter 01: Architecture & 15 GiB VRAM Engineering**](docs/en/01-architecture.md).

---

## Static 15 GiB VRAM Engineering & Multi-GPU Profiles

FlintLM never relies on opaque dynamic allocator growth. Before any CUDA training allocation executes, `NvmlGuard` (`src/common/nvml_guard.cpp`) validates both the process budget ceiling and remaining host GPU headroom. On shared production GPUs (such as our development host RTX PRO 6000 Blackwell 96 GB), FlintLM enforces a strict **15 GiB hard cap (14 GiB default target)** and automatically sleeps briefly between optimizer steps whenever co-located services spike GPU utilization.

<p align="center">
  <img src="docs/assets/vram_layout_15gb.svg" alt="Static 15 GiB VRAM Budget and Multi-GPU Profiles" width="100%"/>
</p>

Overlay any VRAM profile after your model configuration file (`flint <cmd> configs/flint_320m.conf configs/vram_16g.conf`):

| Profile File | Target Hardware | Micro-Batch / Accum / Seq | `max_vram_mb` | NVML Yield | Recommended Workload |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`configs/vram_8g.conf`](configs/vram_8g.conf) | 8 GB GPUs (RTX 3070 / 4060 / Laptop) | `2 × 32 × 1024` | `7,168 MiB` (`7.0 GiB`) | Off | Flint-125M Pretrain/SFT · Flint-320M W4A16 Infer |
| [`configs/vram_16g.conf`](configs/vram_16g.conf) | 16 GB GPUs & Shared Hosts *(Default)* | `4 × 32 × 2048` | `14,336 MiB` (`14.0 GiB`) | **On** (`≥ 50%`) | Flint-320M Full Pretrain + SFT + DPO |
| [`configs/vram_24g.conf`](configs/vram_24g.conf) | Dedicated 24 GB+ (RTX 3090 / 4090 / A10G) | `8 × 16 × 2048` | `22,528 MiB` (`22.0 GiB`)¹ | Off | Flint-320M High-Throughput Pretraining |

<sub>¹ By default FlintLM clamps any requested budget to `15,360 MiB` (`15 GiB`) to protect shared hosts. On dedicated single-tenant 24 GB+ GPUs, export `FLINT_ALLOW_HIGH_VRAM=1` explicitly to unlock `vram_24g.conf`.</sub>

---

## Quickstart & Reproduction

### Prerequisites
- **Compiler**: `g++` ≥ 11 (C++20 required; verified on `g++ 13.3`)
- **CUDA Toolkit** *(for GPU builds)*: CUDA 12.x / 13.x (`nvcc`, `cublasLt`, `cudart`; verified on CUDA `13.2.51`, `sm_120a`)
- **Standard Tools**: `make`, `ar`, `bash`, `curl`, `zstd` / `gzip` *(zero Python packages required)*

### 1. Build FlintLM

```bash
git clone https://github.com/kittors/flint-lm.git
cd flint-lm

# Inspect detected toolchain & GPU SM architecture
make info

# Default build (auto-detects GPU compute capability via nvidia-smi)
make -j$(nproc)

# Optional overrides:
make ARCH=sm_120a -j$(nproc)   # Target Blackwell architecture-accelerated features
make ARCH=sm_89   -j$(nproc)   # Target Ada Lovelace (RTX 4090 / L4) explicitly
make ARCH=sm_80   -j$(nproc)   # Target Ampere (A100 / RTX 3090 via sm_86)
make ARCH_ALL=1   -j$(nproc)   # Multi-arch fatbin (sm_80/86/89/90/120 + PTX)
make CPU_ONLY=1   -j$(nproc)   # Pure C++20 CPU-only build (data / tokenizer / config tools)
```

### 2. Verify Architecture Contracts & NVML Safety Guard (Milestone 0)

```bash
# Run full Milestone 0 self-checks (version, 4 config overlays, and 15 GiB guard rejection test)
make test-m0

# Or inspect individual components directly:
./build/flint version
./build/flint check-config configs/flint_320m.conf configs/vram_16g.conf
./build/flint check-gpu --config configs/vram_16g.conf --simulate-alloc-mb 12288
```

### 3. End-to-End Lifecycle CLI Overview

FlintLM exposes every lifecycle phase through a single native binary (`./build/flint`):

| Command | Stage | Status |
| :--- | :--- | :---: |
| `flint version` / `status` / `check-config` / `check-gpu` | M0: Contracts, config overlays & NVML guard | ✅ Active |
| `flint data` | M1: 24-core C++20 corpus cleaning, dedup & mixing | 🚧 In Progress |
| `flint tokenizer` | M1: Byte-Level 32K BPE training (`.ftok`) & `.fbin` packing | 🚧 In Progress |
| `make tests && make benchmarks` | M2: CUDA kernel FP64/gradcheck, `compute-sanitizer`, `ncu` | 🚧 In Progress |
| `flint train` | M3/M5: BF16 pretraining + annealing (`Flint-125M` / `320M`) | ⏳ Scheduled |
| `flint sft` / `flint dpo` | M3/M5: ChatML assistant-mask SFT & Reference-Logprob DPO | ⏳ Scheduled |
| `flint quantize` / `flint serve` / `flint chat` | M4: BF16/INT8/W4A16 export, CUDA Graph SSE server & CLI | ⏳ Scheduled |
| `flint eval` / `flint bench` | M4/M5: PPL, HellaSwag, PIQA, ARC-E, JSON & peer benchmarks | ⏳ Scheduled |

---

## Bilingual Textbook Documentation (7 Chapters)

Every milestone ships synchronized **English** and **Chinese** chapters containing design trade-offs, mathematical derivations, byte-level data structure diagrams, annotated C++/CUDA walkthroughs, exact reproduction commands, and troubleshooting checklists.

| # | Chapter | English | 简体中文 | Visuals & Artifacts | Status |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **01** | **Architecture, Binary Formats & 15 GiB VRAM Engineering** | [01-architecture.md](docs/en/01-architecture.md) | [01-architecture.md](docs/zh-CN/01-architecture.md) | `lifecycle_overview.svg`, `model_architecture.svg`, `vram_layout_15gb.svg` | ✅ Ready |
| **02** | **24-Core Pure C++20 Data Cleaning, Dedup & Mixing** | `docs/en/02-data-pipeline.md` | `docs/zh-CN/02-data-pipeline.md` | Cleaning funnel & corpus mix chart | 🚧 Pending M1 logs |
| **03** | **Byte-Level 32K BPE Tokenizer from Scratch** | `docs/en/03-bpe-tokenizer.md` | `docs/zh-CN/03-bpe-tokenizer.md` | EN/ZH compression & throughput chart | 🚧 Pending M1 logs |
| **04** | **Hand-Tuned Blackwell & Multi-Arch CUDA Kernels** | `docs/en/04-cuda-kernels.md` | `docs/zh-CN/04-cuda-kernels.md` | `ncu` bandwidth & TFLOPS before/after chart | 🚧 Pending M2 captures |
| **05** | **Pretraining Engine: Mixed Precision & Convergence** | `docs/en/05-pretraining.md` | `docs/zh-CN/05-pretraining.md` | 125M & 320M Loss / PPL / MFU curves | ⏳ Pending M3/M5 runs |
| **06** | **Post-Training Alignment: ChatML SFT & DPO** | `docs/en/06-sft-and-dpo.md` | `docs/zh-CN/06-sft-and-dpo.md` | SFT/DPO margins & live bilingual samples | ⏳ Pending M3/M5 runs |
| **07** | **Quantization, CUDA Graph Server & Peer Benchmarks** | `docs/en/07-inference-and-benchmarks.md` | `docs/zh-CN/07-inference-and-benchmarks.md` | TTFT / Decode tok/s & peer leaderboard | ⏳ Pending M4/M5 runs |

---

## Live Experimental Results & Benchmarks

> **Strict Zero-Fabrication Policy:** Every number in the tables below will be backfilled exclusively from verified execution logs, TSV training traces, `compute-sanitizer` reports, and `ncu` profiles collected on hardware. No placeholder estimates are presented as measured results.

### Milestone 1–2: Data Pipeline, Tokenizer & CUDA Kernels
*Pending verified M1 & M2 execution logs (corpus funnel stats, BPE EN/ZH compression ratios, kernel FP64 error bounds, `compute-sanitizer` 0-error audit, and `ncu` GB/s & TFLOPS comparisons).*

### Milestone 3–5: Training, Alignment, Inference Throughput & Peer Benchmarks

| Model | Params | Precision | Val PPL (EN / ZH) | HellaSwag | PIQA | ARC-E | JSON Valid | Decode tok/s | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M** | `122.71M` | BF16 / INT8 / W4A16 | *Pending M3* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending M4* | *≤ 14 GiB* |
| **Flint-320M** | `319.35M` | BF16 / INT8 / W4A16 | *Pending M5* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending M5* | *≤ 14 GiB* |
| *Peer Baselines (GPT-2M / SmolLM2-360M / Gemma-3-270M)* | *270M–360M* | *Same-host fair eval* | *Pending M5* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending M5* | — |

---

## Repository Layout

```text
flint-lm/
├── Makefile                    # Multi-arch C++20/CUDA build (auto sm_80..120, ARCH_ALL, CPU_ONLY)
├── LICENSE                     # Apache-2.0
├── README.md                   # English documentation entry point
├── README.zh-CN.md             # Chinese documentation entry point
├── configs/
│   ├── flint_125m.conf         # Flint-125M model, pretrain, SFT/DPO & infer defaults
│   ├── flint_320m.conf         # Flint-320M deep-narrow flagship configuration
│   ├── vram_8g.conf            # 8 GB consumer GPU overlay (7.0 GiB cap)
│   ├── vram_16g.conf           # 16 GB & shared-host safe overlay (14.0 GiB cap + NVML yield)
│   └── vram_24g.conf           # 24 GB dedicated GPU overlay (requires FLINT_ALLOW_HIGH_VRAM=1)
├── include/flint/
│   ├── types.hpp               # Scalar/BF16 types, 15 GiB constants, 8 special token IDs, Status
│   ├── config.hpp              # ModelConfig, Train/Align/Infer/VramGuardConfig, ConfigLoader
│   ├── format.hpp              # Exact packed binary headers: .fbin, .ftok, .flint, .fckpt
│   ├── tensor.hpp              # Non-owning TensorView & VramAllocationBreakdown
│   ├── model.hpp               # LayerWeightViews, LayerGradViews, PagedKVCacheSpec, CLI hooks
│   ├── nvml_guard.hpp          # Runtime NVML monitor, VRAM gate & step-level polite yield
│   └── kernels.hpp             # Unified CUDA kernel contract (BSHD, FP32 grads, Graph-safe)
├── src/
│   ├── main.cpp                # Unified `flint` CLI router
│   ├── common/                 # config.cpp, nvml_guard.cpp, cuda_probe.cu
│   ├── data/                   # 24-core C++20 cleaner, deduplicator & mixer (M1)
│   ├── tokenizer/              # Byte-level BPE trainer, encoder/decoder & .fbin packer (M1)
│   ├── kernels/                # Hand-tuned CUDA C++ forward/backward/quant kernels (M2)
│   ├── model/                  # Transformer graph, activation checkpointing & MemoryArena (M3)
│   ├── train/                  # Async pinned DataLoader, BF16 trainer & TSV telemetry (M3)
│   ├── align/                  # ChatML SFT & Reference-Logprob DPO (M3)
│   ├── infer/                  # Quantizer, Paged KV, CUDA Graph engine & epoll SSE server (M4)
│   └── eval/                   # PPL, HellaSwag, PIQA, ARC-E, JSON & throughput benchmarker (M4)
├── scripts/                    # End-to-end reproducible shell pipelines (01..07)
├── tests/                      # C++20 unit tests, FP64 kernel grad checks & benchmarks
├── data/                       # Open-source dataset manifest (SHA-256 & licenses)
└── docs/
    ├── en/                     # English 7-chapter engineering manual
    ├── zh-CN/                  # Chinese 7-chapter engineering manual
    └── assets/                 # High-resolution Light/Dark-compatible SVG figures
```

---

## License

Released under the [Apache License 2.0](LICENSE). All code, binary format specifications, configuration files, and documentation are open for study, modification, and commercial or academic reproduction.
