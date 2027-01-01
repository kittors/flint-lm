# Chapter 05 — Pretraining Engine: Mixed Precision, Checkpointing & Real Convergence

**English** | [**简体中文**](../zh-CN/05-pretraining.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & End-to-End Training Engine

A production pretraining loop must solve four simultaneous systems problems without leaking VRAM or stalling Tensor Cores: deterministic static memory allocation, asynchronous host-to-device streaming, lossless BF16/FP32 mixed-precision optimization, and graceful fault-tolerant resumption.

**FlintLM** implements the complete pretraining engine in four pure C++20/CUDA modules (`src/model/memory_arena.{hpp,cu}`, `src/model/transformer.{hpp,cu}`, `src/train/dataloader.{hpp,cu}`, `src/train/trainer.cu`) — zero Python, zero PyTorch, and **zero dynamic `cudaMalloc` calls inside the step loop**.

```mermaid
flowchart LR
    FBIN[".fbin Shard (mmap Zero-Copy)"] --> DL["Async Pinned DataLoader (Double Buffer + cudaEvent H2D)"]
    DL --> FWD["Forward Pass (BF16 Tensor Cores + Save L Layer Inputs)"]
    FWD --> CE["Fused Chunked Cross-Entropy (In-Place BF16 dLogits)"]
    CE --> BWD["Backward Pass (1-Layer Activation Recompute -> FP32 dWeight Accum)"]
    BWD --> CLIP["Device-Side Global Grad Norm + Fused AdamW (FP32 Master/m/v -> BF16)"]
    CLIP --> NVML["NvmlGuard Per-PID Yield + Structured TSV Telemetry + .fckpt"]
```

### Core Systems Components
1. **Static `MemoryArena` (`src/model/memory_arena.{hpp,cu}`)**: Pre-calculates every weight, FP32 master, FP32 gradient, AdamW `m/v`, activation checkpoint boundary, recompute scratchpad, and cuBLASLt workspace tensor at 256-byte alignment, passes the total byte count through `NvmlGuard::check_allocation_allowed()`, and performs a single contiguous allocation. If a config exceeds the budget, FlintLM refuses cleanly **before** touching CUDA memory.
2. **Double-Buffered Pinned DataLoader (`src/train/dataloader.{hpp,cu}`)**: Maps `.fbin` shards via `FbinReader` (`mmap`) and prefetches micro-batches into pinned host memory (`cudaHostAlloc`), synchronizing host-to-device DMA via `cudaEvent` so the compute stream never stalls waiting on disk or host copies.
3. **Activation Checkpointing + FP32 Lossless Accumulation (`src/model/transformer.cu`)**: Stores only the `L` layer input boundary tensors during forward (`192 MiB` on Flint-125M, `448 MiB` on Flint-320M at `B=4, T=2048`), recomputing one Transformer block at a time during backward while accumulating all parameter gradients into FP32 `dweight` buffers across `grad_accum_steps` micro-steps.
4. **Warmup → Cosine → Linear Annealing Schedule (`src/train/trainer.cu`)**: Linearly warms up for `warmup_steps`, decays smoothly along a cosine curve to an intermediate floor (`max(min_lr, 0.25 * max_lr)`), and linearly anneals to `min_lr` — plus a dedicated `--anneal-only` mode for high-quality context-extension annealing (e.g., `T = 1024 → T = 2048` on `anneal_hq.fbin`).
5. **Bit-Exact Checkpointing (`.fckpt`)**: Persists `step`, `tokens_seen`, `data_cursor`, `rng_seed`, and contiguous FP32 master/m/v tensors so `--resume latest.fckpt` recovers bit-identical logits (`max_diff = 0.000000` in `test_engine`).

---

## 2. Verified Real Pretraining & Annealing Curves (`kzhy`, Blackwell `sm_120a`)

All curves below are plotted point-by-point from verified TSV logs (`runs/flint_{125m,320m}/{pretrain/train_log.tsv,anneal/anneal_log.tsv}`) collected on **NVIDIA RTX PRO 6000 Blackwell** (`325W` Max-Q TDP, CUDA `13.2.51`, `g++ 13.3`) with **0 NaN, 0 Inf, and 0 OOM events across both full loops**.

<p align="center">
  <img src="../assets/pretrain_curves.svg" alt="Figure 6: Flint-125M and Flint-320M Real Pretraining and T=2048 Annealing Telemetry" width="100%"/>
</p>

### 2.1 Flint-125M Loop 1: Full Pretraining, FA-2 v2 Hot-Swap & Annealing (`340.79M` Tokens)

- **Pretraining (`T = 1024`, `B = 16`, `GA = 8`, `2,400 steps = 314.57M` tokens)**:
  - **Live Kernel Hot-Swap (`step 400`)**: Steps `1..400` ran on FlashAttention-2 v1 at `115.2–115.9K tok/s`. Resuming seamlessly from `latest.fckpt` with our 4-Warp register-resident **FlashAttention-2 v2 (`sm_120a`)** binary instantly lifted throughput to **`143.6K–145.8K tok/s` (+26.5%)** (`107.3 TFLOPS` effective $6N$, **`~143.1 TFLOPS`** $8N$ actual FLOPs with checkpointing).
  - **Production Safety Under Load**: Total process VRAM stayed locked at **`4,008 MiB` (`3.91 GiB`)** across all 2,600 steps (vs. `15 GiB` cap). During co-located inference bursts, `NvmlGuard` yielded 5 times (`1.2 s` total) with zero interference.
- **High-Quality `T = 2048` Annealing (`B = 8`, `GA = 8`, `200 steps = 26.21M` tokens on `anneal_hq.fbin`)**:
  - Sustained **`113.3K tok/s`** (**`1.68×`** faster than v1's `67.3K tok/s`), driving holdout PPL down to **`en_val = 87.41`** and **`zh_val = 42.57`**.

| Flint-125M Step | Cumulative Tokens | Phase / Seq Len | Train Loss | `en_val` Loss / PPL (C4) | `zh_val` Loss / PPL | Throughput (`tok/s`) | Process VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `step 1` | `0.13M` | Pretrain (`T=1024`, FA-2 v1) | `10.5611` | `10.4730` / `35,349` | `10.5097` / `36,670` | `100.7K` | `4,008 MiB` |
| `step 400` | `52.43M` | Hot-Swap → **FA-2 v2** | `4.8158` | `5.7402` / `311.13` | `5.8690` / `353.90` | `115.2K → 145.8K` | `4,008 MiB` |
| `step 1200` | `157.29M` | Pretrain (`T=1024`, FA-2 v2) | `3.3156` | `4.7703` / `117.95` | — | `143.7K` | `4,008 MiB` |
| `step 2400` | `314.57M` | Pretrain End (`T=1024`) | `3.0058` | `4.5113` / `91.04` | `3.8192` / `45.57` | `143.6K` | `4,008 MiB` |
| **`anneal 200`** | **`340.79M`** | **HQ Anneal (`T=2048`)** | **`2.95–3.41`** | **`4.4706` / `87.41`** | **`3.7511` / `42.57`** | **`113.3K` (`1.68×`)** | **`4,008 MiB`** |

### 2.2 Flint-320M Flagship Loop 2: Deep-Narrow Scaling Advantage (`275.25M` Tokens)

The 32-layer deep-narrow **Flint-320M** (`319.35M` params) trained cleanly end-to-end on `pretrain_320m_train.fbin` (`3.943B` unique tokens) + `anneal_hq.fbin` (`512.34M` tokens) with **zero NaN, zero OOM, and only 1 brief per-PID yield (`200 ms`)** across 2,100 total steps (`5,188 s` wall-clock):
- **Static `MemoryArena` & Sustained Speed**: Arena `7,457.95 MiB`, total process VRAM locked at **`8,076 MiB` (`7.89 GiB`)** — leaving **`> 6.1 GiB`** headroom under the `14 GiB` target. Steady pretrain speed hit **`57.3K–58.6K tok/s`** (**`2.10×`** over v1's `28.0K`), delivering **`109.8 TFLOPS`** ($6N$) / **`146.4 TFLOPS`** ($8N$ with checkpointing) inside `325W` Max-Q; `T = 2048` annealing held **`45.9K tok/s`** (`1.64×` vs v1).
- **Textbook Deep-Narrow Scaling Win**: By `step 1000` (**just `131.07M` tokens**), Flint-320M reached `en_val PPL = 85.10` — **already outperforming Flint-125M's fully annealed `340.79M`-token final (`87.41`) using 2.6× fewer tokens!** At `step 1050`, a transient `grad_norm = 18.11` spike was cleanly clipped at `1.0` without loss divergence, finishing at **`en_val PPL = 61.47`** (`pretrain s1800`) and **`62.56` / `zh_val = 46.10`** (`T = 2048` anneal — **`-24.85 PPL` better than 125M on EN** and **`WikiText-2 = 45.02` vs `66.59`**!).

| Flint-320M Step | Cumulative Tokens | Phase / Seq Len | Train Loss | `en_val` Loss / PPL (C4) | `zh_val` Loss / PPL | Throughput (`tok/s`) | Process VRAM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `step 1` | `0.13M` | Pretrain (`T=1024`, FA-2 v2) | `10.5615` | `10.4364` / `34,077` | — | `54.5K` | `8,076 MiB` |
| `step 200` | `26.21M` | Pretrain (`T=1024`, FA-2 v2) | `6.4487` | `6.1027` / `447.07` | — | `57.4K` | `8,076 MiB` |
| `step 600` | `78.64M` | Pretrain (`T=1024`, FA-2 v2) | `4.5494` | `5.0390` / `154.31` | `5.403` / `222.15` | `57.3K` | `8,076 MiB` |
| **`step 1000`** | **`131.07M`** | **Surpasses 125M Final (`87.41`)!** | `4.0650` | **`4.4438` / `85.10`** | — | `57.3K` | `8,076 MiB` |
| `step 1600` | `209.72M` | Pretrain (`T=1024`, FA-2 v2) | `3.7296` | `4.1828` / `65.55` | `4.037` / `56.65` | `57.4K` | `8,076 MiB` |
| **`step 1800`** | **`235.93M`** | **Pretrain End (`T=1024`)** | `3.7319` | **`4.1186` / `61.47`** | `3.984` / `53.71` | **`57.3K`** | **`8,076 MiB`** |
| **`anneal 300`** | **`275.25M`** | **HQ Anneal (`T=2048`)** | **`3.1728`** | **`4.1361` / `62.56`** | **`3.8308` / `46.10`** | **`45.9K` (`1.64×`)** | **`8,076 MiB`** |

---

## 3. Exact Reproduction Commands & Troubleshooting

### 3.1 Reproduce Flint-125M & Flint-320M Pretraining + Annealing (8 GB / 16 GB / 24 GB GPUs)

```bash
# 1. Build unified native binary
make -j$(nproc) ARCH=sm_120a flint   # Or plain `make -j$(nproc) flint` for auto-detected SM

# 2. Reproduce Flint-125M (341M tok, 4,008 MiB VRAM) or Flint-320M Flagship (275M tok, 8,076 MiB VRAM)
export FLINT_DATA_DIR=./data/corpus
MAX_STEPS=2400 ANNEAL_STEPS=200 MICRO_BATCH=16 GRAD_ACCUM=8 SEQ_LEN=1024 bash scripts/03_train_125m.sh

./build/flint train \
    --config configs/flint_320m.conf --config configs/vram_16g.conf \
    --train-data "$FLINT_DATA_DIR/tokenized/pretrain_320m_train.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --val-data-zh "$FLINT_DATA_DIR/tokenized/zh_val.fbin" \
    --seq-len 1024 --micro-batch 16 --grad-accum 8 --max-steps 1800 \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/pretrain" \
    --tsv-log "$FLINT_DATA_DIR/runs/flint_320m/pretrain/train_log.tsv"

# 3. Context-extension T=2048 high-quality annealing (init from pretrain final.flint)
./build/flint train \
    --config configs/flint_320m.conf --config configs/vram_16g.conf --anneal-only \
    --init-from "$FLINT_DATA_DIR/runs/flint_320m/pretrain/final.flint" \
    --train-data "$FLINT_DATA_DIR/tokenized/anneal_hq.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --val-data-zh "$FLINT_DATA_DIR/tokenized/zh_val.fbin" \
    --seq-len 2048 --micro-batch 8 --grad-accum 8 --max-steps 300 --lr 1e-4 \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/anneal" \
    --tsv-log "$FLINT_DATA_DIR/runs/flint_320m/anneal/anneal_log.tsv"

# 4. On 8 GB consumer GPUs (e.g., RTX 4060 / 3070), overlay configs/vram_8g.conf (125M) or lower --micro-batch
./build/flint train --config configs/flint_125m.conf --config configs/vram_8g.conf \
    --train-data "$FLINT_DATA_DIR/tokenized/pretrain_125m_train.fbin" \
    --val-data "$FLINT_DATA_DIR/tokenized/en_val.fbin" --output-dir runs/flint_125m_8g
```

### 3.2 Troubleshooting

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| `VRAM budget exceeded` on startup | Requested `micro_batch_size × seq_len` exceeds `max_vram_mb` | Lower `--micro-batch` (e.g., `16 → 8 → 4`) and increase `--grad-accum` proportionally to keep global batch tokens unchanged. |
| Reported `MFU` looks numerically small (~14–15%) | `trainer.cu` divides $6N \cdot \text{tok/s}$ by a full desktop BF16 peak (`750 TFLOPS`) without counting checkpoint recompute | Set `FLINT_PEAK_TFLOPS` to your GPU's real dense sustained TDP peak (e.g., Max-Q `325W`) and note actual hardware FLOPs with checkpointing are $\approx 8N \cdot \text{tok/s}$. |
| Sudden throughput dip on shared host | Co-located GPU process spiked SM utilization and triggered `NvmlGuard` yield | Inspect `yield_ms` column in `train_log.tsv`; on dedicated single-tenant GPUs, disable yielding via `enable_yield = false`. |
| Transient gradient norm spike (`15.5` on 125M / `18.1` on 320M) | Occasional high-loss micro-batch or early BF16 warmup transient | Handled automatically by device-side `grad_clip = 1.0` inside `adamw_step_fused`; verify steady-state norm recovers to `0.3–0.6` with `0 NaN`. |

---

**Navigation:** [← Chapter 04: Hand-Tuned Blackwell CUDA Kernels](04-cuda-kernels.md) · [Chapter 06: Post-Training Alignment (ChatML SFT & DPO) →](06-sft-and-dpo.md)
