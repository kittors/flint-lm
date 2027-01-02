# Chapter 08: Hard Problems, Postmortems, and Full Engineering Path

**English** | [**简体中文**](../zh-CN/08-engineering-postmortems.md) · [← Back to English README](../../README.md)

---

Writing a complete language model stack in pure C++20 and CUDA rarely stalls on boilerplate. Progress stalls on concrete low-level failures. This chapter records seven real engineering bottlenecks we hit on a shared 96 GiB RTX PRO 6000 host, the measurements that exposed each root cause, the exact fixes in code, and the staged path from an empty directory to a full 6.55B-token training run.

<p align="center">
  <img src="../assets/evolution_roadmap.svg" alt="Figure 9: FlintLM throughput progression and full-lifecycle engineering path" width="100%"/>
</p>

---

## 1. Self-Deadlock on a Shared Production GPU

**Symptom.** Our RTX PRO 6000 host runs Qwen4, Unlimited-OCR-2, PaddleOCR-VL, Milvus, BGE, and voice services that permanently hold about 68 GiB of VRAM. To avoid hurting daytime latency for coworkers, `src/common/nvml_guard.cpp` throttled training whenever GPU utilization crossed 50%. On the first live test, training immediately started sleeping after every step and throughput fell by more than half.

**Root cause.** The initial implementation queried `nvmlDeviceGetUtilizationRates()`, which returns whole-GPU utilization. When FlintLM pushed SM utilization to 99%, the guard could not distinguish our own process from neighboring services and yielded to itself.

**Fix.** In commit `bd6b4e0`, we switched to `nvmlDeviceGetProcessUtilization()`, summed SM utilization across all active PIDs except `getpid()`, and triggered step-boundary sleep only when other processes exceeded the threshold or host free VRAM dropped below 4 GiB. Before any `cudaMalloc`, static `MemoryArena` totals are checked against a 15 GiB hard cap so over-budget runs fail cleanly before touching device memory. Over 2,600 Flint-125M steps, the guard yielded 5 times (1.2 s total); over 2,100 Flint-320M steps, it yielded once (200 ms total), with zero OOM events.

---

## 2. Three Rewrites of FlashAttention-2 on Blackwell (28.5 TF to 192.6 TF)

**Symptom.** Once the initial `Flint-320M` loop compiled and converged, board power sat around 240 W and throughput stalled at 28.0K tok/s. Per-operator CUDA Event timing showed that attention forward and backward took roughly 80% of step time while dense GEMMs took the minority.

**Diagnosis without privileged counters.** On this shared non-privileged environment, `ncu` returned `ERR_NVGPUCTRPERM` when reading hardware PMU counters. Instead of guessing, we combined three unprivileged diagnostics:
1. `-Xptxas=-v` compiler reports for exact per-kernel register counts, local memory spill bytes, and shared memory footprint.
2. `cudaOccupancyMaxActiveBlocksPerMultiprocessor` queries inside our benchmark binary to measure true active blocks per SM.
3. Warm and cold CUDA Event timings compared directly against theoretical FLOPs and 1,792 GB/s GDDR7 bandwidth.

**Three iterations.**
1. **v1 naive tiling.** Tiles staged in shared memory with scalar inner loops capped 320M training at 28.0K tok/s.
2. **v2 4-warp register-resident kernel** (`d80e91d`). Keeping accumulators in registers and removing global `atomicAdd` contention on `dK`/`dV` achieved 0 bytes of register spill and doubled 320M throughput to 57.3K tok/s. During the 125M run, hot-swapping from v1 to v2 via `--resume` at step 400 jumped throughput from 115.2K to 145.8K tok/s on the next step. Even so, attention backward remained at 28.53 TFLOPS because scalar FMA left Tensor Cores idle.
3. **v3 PTX Tensor Core rewrite** (`3cc9cf5`). We replaced scalar inner loops in `src/kernels/flash_attn.cu` with inline PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, added XOR shared-memory swizzling to remove bank conflicts, cached `cuBLASLt` descriptors, and vectorized QK-Norm with `nv_bfloat162`. Measured forward throughput reached **192.6 TFLOPS**, backward reached **121.3 TFLOPS**, occupancy held at 2 to 3 blocks/SM, and triple `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`) passed with zero errors.

---

## 3. Pushing 320M Throughput by Another 56% via Selective Checkpointing

**Symptom.** After switching to FlashAttention-2 v3, full-layer activation checkpointing (`--ckpt-every-k 1`) ran at 72.9K tok/s while using only 7.89 GiB of VRAM. Roughly 6 GiB of our 14 GiB safe budget sat unused while backward recomputed all 32 layers and spent an extra third of total FLOPs.

**Fix.** In `src/model/transformer.cu` (`ee75d60`), we shipped three coordinated changes:
1. **Selective checkpointing.** Added `--ckpt-every-k <N>` (`0` caches all layers, `1` recomputes every layer, `k >= 2` recomputes every k-th layer) and `--auto-ckpt`. Even with `k = 0`, we recompute the cheap SwiGLU activation in 0.11 ms during backward, saving 1.31 GiB so all 32 layers fit inside **12.28 GiB**.
2. **Fused residual and RMSNorm backward.** Combined `uint4` 8-way residual additions with `fused_residual_rmsnorm_backward` to drop redundant global memory passes.
3. **3-slot async step loss.** Previously each micro-batch synchronized the host to read scalar loss, creating pipeline bubbles. Switching to a 3-slot pinned ring buffer removed the sync stall.

**Result.** `Flint-320M` (`T=1024, B=8, GA=8, k=0`) reached **89,660 tok/s** (**3.20x** over v1 at 12.28 GiB VRAM), and `T=2048` annealing reached **80,063 tok/s**. Gradient parity between `k = 0` and `k = 1` held at `max |diff| = 3.73e-09`, with bit-identical loss across the initial steps.

---

## 4. Zero-Python Parquet Parsing and 13-Gram Decontamination

**Symptom.** Public high-density corpora on HuggingFace (FineWeb-Edu, Cosmopedia, Wikipedia, Chinese educational text) ship almost exclusively as Snappy- or Zstd-compressed Parquet files. Pulling in Python and PyArrow just to read shards would break the zero-Python contract.

**Fix.** We wrote a compact native Parquet reader in C++20 under `src/data/` (`3b978ef`) that parses Thrift Compact footers directly from byte offsets, decodes Plain, Dictionary, and RLE/Bit-Packed pages, and links system Snappy and Zstd libraries. On the 24-core Ultra 9 285K, cleaning throughput exceeded **220 MB/s**, turning 37 GiB of raw files into a verified **9.35B-token** `.fbin` dataset in minutes.

**Decontamination evidence.** We indexed 13-grams from WikiText-2, HellaSwag, PIQA, ARC-Easy, and C-Eval before deduplication. On the 9.35B Wave 3 corpus, the filter caught and dropped **2,894** contaminated training documents (including 875 WikiText-2 overlaps inside English Wikipedia), keeping held-out perplexity honest.

---

## 5. Diagnosing Positive-Reward Collapse in 125M DPO

**Symptom.** After the first `Flint-125M` DPO run (`lr = 1.5e-5`, `sft_reg = 0.05`, English-skewed preference pairs), reward margin grew, yet chosen reward turned negative (`reward_w = -0.525`). The policy earned margin by pushing rejected probabilities down to `-3.069` rather than lifting chosen answers. Valid JSON dropped from 20% after SFT back to 0%, and Chinese prompts drifted into English bullet lists.

**Fix.** For `Flint-320M`, we changed three parameters together:
1. Cut learning rate by 3x to `5e-6` to slow KL drift from the SFT reference policy.
2. Raised RPO chosen-NLL anchor weight `sft_reg` by 5x (`0.05` to `0.25`) to pin chosen likelihoods.
3. Built a pure C++20 balancer producing a strict 1:1 Chinese/English `dpo_320m_balanced.jsonl` (19,452 pairs).

**Result.** Final 320M DPO metrics ended at `reward_w = +0.4161`, `reward_l = -0.7000`, `reward_margin = +1.1161`, and `reward_acc = 93.75%`. Negative drift vanished and strict JSON schema validity held at 100%.

---

## 6. Fixing the "Nested JSON Repetition Virus" in Early 320M SFT

**Symptom.** While `Flint-320M v1` scored 100% valid JSON on the structured extraction benchmark, manual inspection of open-ended Chinese prompts revealed a failure mode: ordinary explanation or summary prompts occasionally triggered nested object-array JSON or looping phrases.

**Root cause.** Auditing `sft_320m_hq.jsonl` exposed two biases. First, a 30% JSON share skewed the small model's output prior too heavily toward braces. Second, upstream function-calling sets contained deeply nested JSON arrays and pseudo-JSON fragments that a 320M model overfits quickly.

**Fix.** Phase 2.2 rebuilt both alignment data and decoding defaults:
1. Added `flint data prepare-sft-v2` (`3afc6be` and follow-ups) to strip 1,146 nested/pseudo-JSON and BIO-tagging rows, lower strict flat KV JSON to **11.8%**, and rebalance with Chinese QA (COIG), rewriting/summarization (Firefly), and clean coding sets (CodeAlpaca + Python-18k), yielding 82,021 clean base dialogs.
2. Wrote a zero-Python POSIX-socket concurrent distillation client (`flint distill` in `src/align/distill.cpp`) calling our local Qwen4-35B endpoint off-peak with `"reasoning_effort": "none"` and `<think>` tag stripping, producing 6,000 bilingual dialogs and 6,000 structured textbooks for a balanced **93,613-dialog** `sft_320m_v2_distilled.jsonl`.
3. Set default `rep_penalty = 1.12` in inference and added `--batch-jsonl` to harvest real student errors for on-policy DPO.

---

## 7. Staged Engineering Path

Rather than launching a multi-day run blindly before kernels and alignment loops were proven, we split execution into five gated stages:

| Stage | Deliverable | Measured VRAM | Verification Gate |
| :--- | :--- | :---: | :--- |
| **M0 Foundation** | Multi-SM `Makefile`, 4 binary header contracts, per-PID NVML guard | `0 MiB` | `make test-m0` PASS, hard reject above 15 GiB |
| **M1 Data & BPE** | 24-core C++ Parquet/JSONL cleaner, 32K Byte-Level BPE | CPU RAM only | 72/72 tests PASS, 411 MB/s encode, 18.97 s vocab train |
| **M2 CUDA Kernels** | 12 fwd/bwd kernel suites, FA-2 v1 → v2 → v3, W4A16 GEMV | `≤ 8 GiB` | 97/97 FP64 & gradcheck, 0 sanitizer errors, 292.5 TF GEMM |
| **M3–M4 Closed Loop** | `Flint-125M` (0.34B tok) & `Flint-320M v1` (0.275B tok) full pipeline | `3.91 / 7.89 GiB` | End-to-end Pretrain → Anneal → SFT → DPO → W4A16 SSE (2,057 / 787 tok/s) |
| **Phase 2 Full Scale** | Selective ckpt (89.7K tok/s), 9.35B corpus, 12K Qwen4 distill, 6.55B train + on-policy DPO | `12.28 GiB` | 3.20x training speedup over v1, past 6.4B Chinchilla floor |

For independent reproduction on your own GPU, follow the same order: run `make test-m0 && make tests` first to confirm kernel parity and VRAM caps, run a short `Flint-125M` pass to verify loss curves, `<|im_end|>` stopping, and HTTP SSE streaming, then switch to `Flint-320M` for multi-billion-token training.
