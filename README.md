<div align="center">

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flintlm-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/flintlm-logo-light.svg">
  <img alt="FlintLM — Pure C++20 and CUDA Full-Lifecycle LLM" src="docs/assets/flintlm-logo-light.svg" width="320">
</picture>

<br/><br/>

**End-to-End Bilingual Large Language Model in Pure C++20 & Native CUDA C++**
<br/>
<sub>Zero Python · Zero PyTorch · Zero ML Runtimes · Deterministic ≤ 15 GiB Static VRAM</sub>

<br/>

[![Docs](https://img.shields.io/badge/Docs-Online%20EN%2FZH-B83B17?style=flat-square&labelColor=1F2937)](https://kittors.github.io/flint-lm/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-1F4E79?style=flat-square&labelColor=1F2937)](Makefile)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%20%E2%86%92%20sm__120a-2E6B4E?style=flat-square&labelColor=1F2937)](Makefile)
[![Python Runtime](https://img.shields.io/badge/Python%20Runtime-0%25-A63A24?style=flat-square&labelColor=1F2937)](docs/en/01-architecture.md)
[![VRAM Cap](https://img.shields.io/badge/Static%20VRAM-%E2%89%A4%2015%20GiB-374151?style=flat-square&labelColor=1F2937)](configs/vram_16g.conf)
[![License](https://img.shields.io/badge/License-Apache--2.0-1F4E79?style=flat-square&labelColor=1F2937)](LICENSE)

<br/>

**English** · [**简体中文**](README.zh-CN.md) · [**Live Docs**](https://kittors.github.io/flint-lm/en/)
&nbsp;&nbsp;|&nbsp;&nbsp;
[Architecture](#system-architecture) · [Models & VRAM](#model-family--static-vram-engineering) · [Benchmarks](#verified-benchmarks) · [Quickstart](#quickstart) · [Manual](#bilingual-engineering-manual) · [Citation](#citation)

</div>

---

**FlintLM** (`kittors/flint-lm`) is an open, fully auditable, single-binary systems blueprint that implements the **complete 7-stage lifecycle** of a modern bilingual (English / Chinese) language model — from raw Parquet/JSONL corpus curation and byte-level BPE training, through hand-tuned Blackwell/multi-architecture CUDA kernels, BF16 pretraining, ChatML SFT & anti-drift DPO alignment, to BF16/INT8/W4A16 quantization, Paged KV Cache + CUDA Graph SSE serving, and peer-scale benchmarking — using **100% pure C++20 and native CUDA C++**.

### Key Verified Highlights

| Runtime & Purity | Blackwell Kernel Peak (`sm_120a`, Idle) | Pure C++20 Data & 32K BPE | Safety & Correctness Gate |
| :--- | :--- | :--- | :--- |
| **0% Python / PyTorch**<br/>Single `flint` binary (`g++`, `nvcc`, `cublasLt`) | **292.45 TFLOPS** BF16 GEMM (`cuBLASLt`)<br/>**192.6 / 145.7 TF** FA-2 v3 PTX (**6.3–8.6×**) | **4.46B** packed pretrain + anneal tokens<br/>**411.26 MB/s** EN BPE · `18.97s` vocab train | **97 / 97** FP64 & gradcheck PASS<br/>**0 errors** `mem/race/initcheck` · **89.7K** 320M tok/s |

> **All Milestones Verified (Phase 1 M0–M5 Complete · Phase 2.1 Systems/Kernels Landed):**
> - **M0–M1 (Verified):** Multi-arch C++20/CUDA build, binary contracts, per-PID NVML guard, 24-core cleaner/13-gram filter & 32K Byte-Level BPE (`77/77` unit tests).
> - **M2 + Phase 2.1 Kernels (Verified):** Full forward/backward CUDA suite upgraded to **FlashAttention-2 v3 PTX `mma.m16n8k16` + `ldmatrix` + XOR-Swizzle** (`192.6 TF` Fwd / `145.7 TF` Bwd, `0 B spill`, `2–3 blk/SM`), full cuBLASLt descriptor cache (`292.45 TF`), and `97/97` gradcheck + triple Sanitizer `0 errors`.
> - **Phase 2.1 Engine & Distill (Verified):** Selective Activation Checkpointing (`--ckpt-every-k` / `--auto-ckpt`, `3.73e-9` FP32 grad equivalence) + zero-bubble async loss drives **Flint-320M to `89,660 tok/s` (`171.8 TF`, `3.20×` vs v1) @ `12.28 GiB` VRAM**; plus native POSIX-socket **`flint distill`** (zero Python/libcurl) & default `rep_penalty=1.12`.
> - **M3–M4 (Verified — Flint-125M Loop):** Pretrain (`145.8K tok/s`, `4,008 MiB` VRAM) → `T=2048` Anneal (`EN 87.41 / ZH 42.57 PPL`) → SFT → DPO → W4A16 **`2,057.6 tok/s`** (`B=1`) / BF16 **`9,460.6 tok/s`** (`B=8`) / pure C++ SSE **`1,783.6 tok/s`** (`TTFT 4.02 ms`).
> - **M5 (Verified — Flint-320M Phase 1 Loop; Phase 2 6.4B+ Chinchilla + Qwen4 Distill Active):** Phase 1 32L pretrain (`8,076 MiB` VRAM) → Anneal (`WT2 45.02`, `HellaSwag 34.2%`) → SFT-HQ & anti-drift DPO (`r_w=+0.416`, **`100%` JSON Valid/Schema**) → W4A16 **`203.12 MiB` (3.00×, `<1%` PPL delta)** serving **`787.3 tok/s`** at **`3.51 ms` TTFT** (`1,178 MiB` VRAM).

---

## System Architecture

<p align="center">
  <img src="docs/assets/lifecycle_overview.svg" alt="Figure 1: FlintLM 7-Stage Pure C++20/CUDA Full-Lifecycle Architecture" width="100%"/>
  <br/>
  <sub><em>Figure 1: End-to-end pure C++20/CUDA lifecycle of FlintLM. Every handoff uses fixed, zero-copy binary schemas documented in <code>include/flint/format.hpp</code>.</em></sub>
</p>

| Design Pillar | Engineering Implementation | Practical Impact |
| :--- | :--- | :--- |
| **Zero-Framework Runtime** | Pure C++20 + native CUDA C++; no Python, PyTorch, or third-party inference runtime. | Eliminates framework black boxes and host dispatch overhead; every byte and kernel is auditable. |
| **End-to-End Unified CLI** | Single native executable (`./build/flint`) covering `data`, `tokenizer`, `train`, `sft`, `dpo`, `quantize`, `serve`, `eval`. | Reproducible from raw public datasets to streaming OpenAI-compatible HTTP serving. |
| **Deep-Narrow Decoder** | Pre-RMSNorm + Per-Head QK-Norm + NeoX RoPE + GQA + SwiGLU + Tied Embeddings (`125M` / `320M`). | Maximizes depth per parameter (MobileLLM/SmolLM2 scaling) and cuts 2K KV cache 7× to **32 MiB**. |
| **Deterministic ≤ 15 GiB VRAM** | Contiguous `MemoryArena`, activation checkpointing, chunked online cross-entropy, and per-PID NVML throttling. | Verified at `3.91 GiB` (125M) and `7.89 GiB` (320M) on a shared production GPU with zero interference. |
| **Multi-Arch CUDA Native** | Auto-detects `sm_80 / sm_86 / sm_89 / sm_90 / sm_120`; supports `ARCH=sm_120a` and `ARCH_ALL=1`. | Tuned on RTX PRO 6000 Blackwell (`CUDA 13.2.51`) while compiling cleanly across Ampere, Ada, and Hopper. |
| **Zero-Fabrication Evidence** | Every table, curve, and generation sample comes verbatim from verified hardware logs and `compute-sanitizer` audits. | Complete scientific transparency, including explicit token budgets and honest failure-mode diagnostics. |

---

## Model Family & Static VRAM Engineering

FlintLM ships two fully trained & verified configurations sharing identical binary and kernel contracts: **Flint-125M** (fast verification & 8 GB GPU reproduction) and **Flint-320M** (32-layer deep-narrow flagship demonstrating clear scaling gains and `100%` JSON schema compliance).

<p align="center">
  <img src="docs/assets/model_architecture.svg" alt="Figure 2: FlintLM Deep-Narrow Transformer Architecture and Specifications" width="100%"/>
  <br/>
  <sub><em>Figure 2: Layer computation graph, contract hyperparameters, and parameter budget breakdown. See <a href="docs/en/01-architecture.md">Chapter 01</a> for derivations and binary schemas.</em></sub>
</p>

| Model | Config | Exact Params | Depth × Width | GQA (`Q:KV`) | `d_ff` | Static Train States (`18 B/p`) | BF16 KV (`T=2048`) | Verified `.flint` (`BF16 / INT8 / W4A16`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M** | [`flint_125m.conf`](configs/flint_125m.conf) | `122.71M` | `16L × 768` | `12 : 2` (`6:1`) | `2,048` | `2.06 GiB` | `16.0 MiB` | `234.1 / 141.5 / 97.5 MiB` |
| **Flint-320M** | [`flint_320m.conf`](configs/flint_320m.conf) | `319.35M` | `32L × 896` | `14 : 2` (`7:1`) | `2,688` | `5.35 GiB` | `32.0 MiB` | `609.2 / 333.7 / 203.1 MiB` |

### Static 15 GiB MemoryArena & Multi-GPU Reproducibility

Before any CUDA allocation executes, `NvmlGuard` (`src/common/nvml_guard.cpp`) verifies both process cap and host headroom, refusing allocation before OOM can disturb co-located services. Overlay any hardware preset via `flint <cmd> configs/flint_320m.conf configs/vram_16g.conf`:

<p align="center">
  <img src="docs/assets/vram_layout_15gb.svg" alt="Figure 3: Static 15 GiB VRAM Arena and Multi-GPU Reproducibility Profiles" width="100%"/>
  <br/>
  <sub><em>Figure 3: Production host isolation, analytical MemoryArena footprint inside the 15.0 GiB hard ceiling, and drop-in VRAM presets for 8 GB to 96 GB GPUs.</em></sub>
</p>

| Profile | Target Hardware | Micro-Batch × Accum × Seq | `max_vram_mb` | NVML Yield | Recommended Scope |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`vram_8g.conf`](configs/vram_8g.conf) | 8 GB Consumer (RTX 3070 / 4060) | `2 × 32 × 1024` | `7,168 MiB` (`7.0G`) | Off | 125M Train/SFT · 320M W4A16 Infer (`1.15G`) |
| [`vram_16g.conf`](configs/vram_16g.conf) | 16 GB & Shared Hosts *(Default)* | `4 × 32 × 2048` | `14,336 MiB` (`14.0G`) | **On** (`≥ 50%`) | 125M & 320M Full Pretrain + SFT + DPO |
| [`vram_24g.conf`](configs/vram_24g.conf) | Dedicated 24 GB+ (RTX 3090 / 4090) | `8 × 16 × 2048` | `22,528 MiB` (`22.0G`)¹ | Off | 320M High-Throughput Pretraining |

<sub>¹ Requests above `15,360 MiB` (`15 GiB`) are clamped by default to protect shared hosts. Export `FLINT_ALLOW_HIGH_VRAM=1` explicitly on dedicated single-tenant 24 GB+ GPUs.</sub>

---

## Verified Benchmarks

> **Strict Zero-Fabrication Policy:** Every number below is taken verbatim from verified hardware execution logs, `compute-sanitizer` audits, and exclusive-idle `bench_kernels` runs on **RTX PRO 6000 Blackwell (`sm_120a`)**.

### 1. Pure C++20 Corpus Pipeline & 32K Byte-Level BPE (Intel Ultra 9 285K · 24 Cores)

<p align="center">
  <img src="docs/assets/data_and_bpe_stats.svg" alt="Figure 4: Pure C++20 Corpus Cleaning Funnel and 32K BPE Compression & Throughput" width="100%"/>
  <br/>
  <sub><em>Figure 4: Measured corpus deduplication/decontamination funnel and 32K Byte-Level BPE compression ratio &amp; multi-threaded encoding throughput.</em></sub>
</p>

| Pipeline Stage | Verified Measurement | Details |
| :--- | :---: | :--- |
| **Flint-320M Cleaning & Dedup Funnel** | `3,138,503 → 3,005,243 docs` (`95.75%`) | `16.14 GiB → 15,063.44 MiB` · `50,996` PII masked · `943` eval 13-gram decontaminated |
| **Packed Zero-Copy `.fbin` Shards** | **`3.943B` + `512.34M` tokens** | Plus `634.72M` (125M), `91,453` SFT-HQ dialogs (30% JSON), `19,452` 1:1 EN/ZH DPO pairs |
| **32K BPE Training (`600.12 MiB` mix)** | **`18.97s` total** (`77/77` unit tests) | `8.08s` pre-tokenize (`77.9 MB/s`) + `10.24s` `32,504` incremental heap merges |
| **Compression & 24-Core Encode Speed** | **EN `4.149` / ZH `4.188` / Code `2.960` B/tok** | Peak **`411.26 MB/s`** (EN), `389.39 MB/s` (Code), `134.09 MB/s` (ZH), 100% lossless |

### 2. Hand-Tuned Blackwell CUDA Kernels (`RTX PRO 6000 sm_120a`, Exclusive Idle GPU)

> **Audit Gate:** `97 / 97` FP64 & Finite-Difference GradCheck **PASS** · `compute-sanitizer` **`memcheck` = 0 / `racecheck` = 0 / `initcheck` = 0** · `0` warnings across `ARCH_ALL=1`.

<p align="center">
  <img src="docs/assets/kernel_ncu_profile.svg" alt="Figure 5: Blackwell CUDA Kernel Bandwidth, TFLOPS and Speedup Benchmarks" width="100%"/>
  <br/>
  <sub><em>Figure 5: Exclusive-idle kernel latency, speedup over naive baselines, effective HBM/L2 bandwidth, and BF16 Tensor Core throughput on RTX PRO 6000 Blackwell.</em></sub>
</p>

| Kernel (`Flint-320M` Shape, Exclusive Idle) | Naive / v1 Baseline | FlintLM Optimized | Speedup | Measured Bandwidth / Compute |
| :--- | :---: | :---: | :---: | :--- |
| **BF16 GEMM (`4096×2688×896`)** | `11.3317 ms` (`1.74 TF`) | Hand `cp.async` WMMA `0.1006 ms` / cuBLASLt **`0.0675 ms`** | **112.6× / 168.0×** | **`196.11 TF`** (67.1% cuBLASLt) / **`292.45 TF`** |
| **Fused Res + RMSNorm (`8192×896`)** | `0.4749 ms` (`123.7 GB/s`) | Fused Vec8 **`0.0105 ms`** | **45.41×** | **`5,619.8 GB/s`** (L2-Hot) |
| **Fused Online Cross-Entropy (`N=2048,V=32K`)** | `0.8121 ms` (`+256 MiB`) | Online In-Place **`0.1715 ms`** (`0 MiB` temp) | **4.74×** | **`1,565.6 GB/s`**, `ignore_index=-100` |
| **FlashAttn-2 v3 Fwd/Bwd (`320M T=2048`)** | v1: `0.860 / 3.863 ms` | v3 PTX `mma` **`0.171 / 0.579 ms`** (`0 B` spill) | **5.03× / 6.67×** | **`176.0 / 129.9 TF`** (125M **`192.6 / 145.7 TF`**) |
| **Cold-DRAM 64L Decode GEMV (`294 MiB`)** | BF16 `0.2753 ms` | INT8 `0.2089 ms` / W4A16 **`0.1590 ms`** | **1.32× / 1.73×** | BF16 `1,121.6 GB/s` · FlashDecoding 16-split **12.09×** |
| **Fused AdamW (`16M params`)** | — | Fused Vec4 **`0.3155 ms`** | — | **`1,596.8 GB/s`** (~89% GDDR7 peak) |

### 3. Training, Alignment, Inference & Peer-Model Leaderboard

<p align="center">
  <img src="docs/assets/pretrain_curves.svg" alt="Figure 6: Flint-125M and Flint-320M Real Pretraining and T=2048 Annealing Telemetry" width="100%"/>
  <br/>
  <sub><em>Figure 6: Real TSV pretraining &amp; T=2048 annealing curves for Flint-125M (341M tok) and Flint-320M (275M tok), demonstrating deep-narrow scaling and locked ≤ 7.89 GiB VRAM.</em></sub>
</p>

<p align="center">
  <img src="docs/assets/inference_and_benchmarks.svg" alt="Figure 8: FlintLM Quantized Inference Scaling, HTTP SSE Serving, Same-Window Quantization Fidelity, and Peer Reference" width="100%"/>
  <br/>
  <sub><em>Figure 8: Verified BF16/INT8/W4A16 CUDA Graph decode scaling, same-host pure-C++ epoll vs. vLLM HTTP SSE latency, strict same-32K quantization audit, and peer-scale open-model reference.</em></sub>
</p>

| Model / Stage | Params | Train Tokens | `WT2` PPL | HellaSwag | PIQA | ARC-E | JSON Valid / Schema | Decode (`B=1 / B=8`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M** *(Pure C++/CUDA)* | `123M` | **`0.34B`** | `66.59` | `33.8%` | **`60.0%`** | `37.8%` | `20% / 10%` *(SFT)* | W4A16 **`2,058`** / BF16 **`9,461`** | `4,008M` train · **`932M`** infer |
| **Flint-320M** *(Pure C++/CUDA)* | `319M` | **`0.275B`** | **`45.02`** | **`34.2%`** | `59.6%` | `35.8%` | **`100% / 100%`** *(53.8–61.5% EM)* | W4A16 **`755`** / BF16 **`4,343`** | `8,076M` train · **`1,178M`** infer |
| *GPT-2 Small (Radford '19)* | *124M* | *~10B* | *29.41* | *31.1%* | *~62.9%* | *~43.8%* | — | — | — |
| *GPT-2 Medium (Radford '19)* | *355M* | *~10B* | *22.76* | *~33–43%* | *~65–68%* | *~45–49%* | — | — | — |
| *SmolLM2-135M / 360M (arXiv:2502)* | *135M / 360M* | *2.0T / 4.0T* | — | *42.1% / 54.5%* | *68.4% / 71.7%* | *43.9% / 53.0%\** | — | — | — |
| *Gemma-3-270M (Model Card)* | *270M* | *6.0T* | — | *37.7% (IT)* | *67.7% (PT)* | *57.7% (PT)* | — | — | — |
| *Qwen3-0.6B (Tech Report)* | *600M* | *36.0T* | — | *~52.9%* | *69.7%* | *66.2%* | — | — | — |

> **Pure C++20 `epoll` OpenAI HTTP/SSE (`flint serve`, Warm 128 tok):** **Flint-125M W4A16** serves **`1,783.6 tok/s`** at **`4.02 ms` TTFT** (`932 MiB` VRAM); **Flint-320M W4A16** serves **`787.3 tok/s`** at **`3.51 ms` TTFT** (`1,178 MiB` VRAM); same-host `vLLM Qwen3.5-0.8B` (`800M`) serves `575.5 tok/s` at `22.32 ms` TTFT. Flint rows show best verified stage per metric; full per-stage tables, SFT/DPO curves (Fig. 7), same-32K quantization audit (`<1%` W4A16 delta), and verbatim samples are in [Chapters 05–07](docs/en/07-inference-and-benchmarks.md).

---

## Quickstart

**Prerequisites:** `g++ ≥ 11` (C++20), NVIDIA CUDA Toolkit `12.x / 13.x` (`nvcc`, `cublasLt`, `cudart`), `make`, `curl`, `zstd` — **zero Python packages required**.

```bash
# 1. Clone and build (auto-detects GPU SM architecture via nvidia-smi)
git clone https://github.com/kittors/flint-lm.git && cd flint-lm
make -j$(nproc)

# 2. Verify binary contracts, config overlays, 15 GiB guard & run tests/benchmarks
make test-m0
make tests && make benchmarks
./build/test_data_tok && ./build/test_kernels && ./build/bench_kernels

# 3. Inspect CLI & hardware telemetry
./build/flint version
./build/flint check-gpu --config configs/vram_16g.conf --simulate-alloc-mb 12288
```

<details>
<summary><strong>Build Targets, Multi-Arch Overrides &amp; Full CLI Reference</strong></summary>

```bash
make info                      # Print detected compiler, CUDA version & target SM
make ARCH=sm_120a -j$(nproc)   # Blackwell accelerated build (RTX PRO 6000 / B200)
make ARCH=sm_89   -j$(nproc)   # Ada Lovelace (RTX 4090 / L4)
make ARCH=sm_80   -j$(nproc)   # Ampere (A100; use sm_86 for RTX 3090)
make ARCH_ALL=1   -j$(nproc)   # Multi-arch fatbin (sm_80/86/89/90/120 + PTX)
make CPU_ONLY=1   -j$(nproc)   # Pure C++20 CPU build (data / tokenizer / config tools)
```

| Subcommand | Lifecycle Stage | Status |
| :--- | :--- | :---: |
| `flint version` / `status` / `check-config` / `check-gpu` | M0: Contracts, config overlays & per-PID NVML guard | ✅ Verified |
| `flint data` | M1: 24-core C++20 Parquet/JSONL cleaner, dedup, SFT-HQ & DPO balancer | ✅ Verified |
| `flint tokenizer` | M1: Byte-Level 32K BPE training (`.ftok`) & `.fbin` packing | ✅ Verified |
| `make tests && make benchmarks` *(build)* | M2: Build `test_data_tok` (77/77), `test_kernels` (97/97), `test_engine` & `bench_kernels` | ✅ Verified |
| `flint train` / `flint sft` / `flint dpo` / `flint distill` | M3/M5/P2: Selective-ckpt pretrain (`89.7K tok/s`), SFT, DPO & POSIX-socket distillation | ✅ Verified (125M & 320M) |
| `flint quantize` / `flint serve` / `flint chat` | M4/M5: BF16/INT8/W4A16 export, pure C++20 CUDA Graph SSE server & CLI | ✅ Verified (125M & 320M) |
| `flint eval` / `flint bench` | M4/M5: PPL, HellaSwag, PIQA, ARC-E, C-Eval, JSON & same-32K quant audit | ✅ Verified (125M & 320M) |

</details>

<details>
<summary><strong>Repository Layout</strong></summary>

```text
flint-lm/
├── Makefile                    # Multi-arch C++20/CUDA build (auto sm_80..120, ARCH_ALL, CPU_ONLY)
├── LICENSE                     # Apache-2.0
├── README.md / README.zh-CN.md # Mirrored bilingual entry points
├── configs/                    # flint_125m.conf, flint_320m.conf, vram_{8g,16g,24g}.conf
├── include/flint/              # types, config, format, tensor, model, nvml_guard, kernels
├── src/
│   ├── main.cpp                # Unified `flint` CLI router
│   ├── common/                 # config.cpp, nvml_guard.cpp, cuda_probe.cu
│   ├── data/                   # 24-core C++20 Parquet/JSONL cleaner, dedup & mixer
│   ├── tokenizer/              # Byte-Level 32K BPE trainer, encoder/decoder & .fbin packer
│   ├── kernels/                # Hand-tuned CUDA forward/backward/quantization kernels
│   ├── model/                  # Deep-narrow Transformer, activation checkpointing & MemoryArena
│   ├── train/ & align/         # Async pinned DataLoader, BF16 trainer, ChatML SFT & DPO
│   └── infer/ & eval/          # Quantizer, Paged KV, CUDA Graph SSE server & evaluator
├── scripts/                    # Reproducible end-to-end stage scripts (01..07)
├── tests/                      # C++20 unit suites, FP64 kernel gradcheck & microbenchmarks
├── data/                       # Open-source dataset manifest (URLs, licenses, SHA-256)
└── docs/                       # Mirrored EN/ZH 7-chapter manual, FIGURE_STYLE.md & SVG assets
```

</details>

---

## Bilingual Engineering Manual

Every milestone is documented symmetrically in **English** and **Chinese**, covering design trade-offs, mathematical derivations, byte-level format layouts, annotated C++/CUDA walkthroughs, and exact reproduction commands.

| Ch. | Title | English | 简体中文 | Figures | Status |
| :-: | :--- | :--- | :--- | :--- | :---: |
| **01** | **Architecture, Binary Formats & 15 GiB VRAM Engineering** | [01-architecture.md](docs/en/01-architecture.md) | [01-architecture.md](docs/zh-CN/01-architecture.md) | Figs. 1–3 | ✅ Final Verified |
| **02** | **24-Core Pure C++20 Data Cleaning, Dedup & Mixing** | [02-data-pipeline.md](docs/en/02-data-pipeline.md) | [02-data-pipeline.md](docs/zh-CN/02-data-pipeline.md) | Fig. 4 | ✅ Final Verified |
| **03** | **Byte-Level 32K BPE Tokenizer from Scratch** | [03-bpe-tokenizer.md](docs/en/03-bpe-tokenizer.md) | [03-bpe-tokenizer.md](docs/zh-CN/03-bpe-tokenizer.md) | Fig. 4 | ✅ Final Verified |
| **04** | **Hand-Tuned Blackwell & Multi-Arch CUDA Kernels** | [04-cuda-kernels.md](docs/en/04-cuda-kernels.md) | [04-cuda-kernels.md](docs/zh-CN/04-cuda-kernels.md) | Fig. 5 | ✅ Final Verified |
| **05** | **Pretraining Engine: Mixed Precision & Real Convergence** | [05-pretraining.md](docs/en/05-pretraining.md) | [05-pretraining.md](docs/zh-CN/05-pretraining.md) | Fig. 6 | ✅ Final Verified |
| **06** | **Post-Training Alignment: ChatML SFT & Anti-Drift DPO** | [06-sft-and-dpo.md](docs/en/06-sft-and-dpo.md) | [06-sft-and-dpo.md](docs/zh-CN/06-sft-and-dpo.md) | Fig. 7 | ✅ Final Verified |
| **07** | **Quantization, CUDA Graph Server & Peer Benchmarks** | [07-inference-and-benchmarks.md](docs/en/07-inference-and-benchmarks.md) | [07-inference-and-benchmarks.md](docs/zh-CN/07-inference-and-benchmarks.md) | Fig. 8 | ✅ Final Verified |
| **08** | **Hard Problems, Postmortems & Full Engineering Path** | [08-engineering-postmortems.md](docs/en/08-engineering-postmortems.md) | [08-engineering-postmortems.md](docs/zh-CN/08-engineering-postmortems.md) | Fig. 9 | ✅ Final Verified |

---

## Citation

If you reference FlintLM's pure C++/CUDA kernel implementations, static memory arena design, or reproducible benchmarks, please cite:

```bibtex
@software{flintlm2027,
  title   = {FlintLM: End-to-End Bilingual Large Language Model in Pure C++20 and Native CUDA},
  author  = {kittors and FlintLM Contributors},
  year    = {2027},
  url     = {https://github.com/kittors/flint-lm},
  license = {Apache-2.0}
}
```

## License

Released under the [Apache License 2.0](LICENSE). All C++20/CUDA source code, binary format contracts, configuration files, and bilingual documentation are open for study, modification, and commercial or academic reproduction.
