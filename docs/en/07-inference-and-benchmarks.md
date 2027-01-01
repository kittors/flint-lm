# Chapter 07 — Quantization, CUDA Graph Inference Server & Peer Benchmarks

**English** | [**简体中文**](../zh-CN/07-inference-and-benchmarks.md) · [← Back to README](../../README.md)

---

## 1. Zero-Dependency Serving Architecture

Deploying a trained model usually requires exporting to GGUF/Safetensors and standing up a heavyweight Python/vLLM/TensorRT-LLM runtime. **FlintLM** ships its own production-grade inference stack directly inside the same `./build/flint` binary (`src/infer/quantize.cu`, `src/infer/engine.{hpp,cu}`, `src/infer/http_server.cpp`, `src/eval/evaluator.cu`):

```mermaid
flowchart LR
    FLINT[".flint (BF16 / INT8 / W4A16, mmap Zero-Copy)"] --> ENG["InferenceEngine (Static Arena + Paged KV block=16)"]
    ENG --> PRE["Prefill Path (cuBLASLt BF16 + FlashAttn-2)"]
    ENG --> DEC["Decode Path (Quant GEMV + FlashDecoding 16-split + CUDA Graph)"]
    DEC --> SAMP["Sampling (Rep-Penalty + Temp + Top-K / Top-P / Min-P)"]
    SAMP --> UTF8["Utf8StreamDecoder (Zero-Mojibake SSE Chunking)"]
    UTF8 --> HTTP["Pure C++20 epoll Server (/v1/chat/completions SSE) & CLI Chat"]
```

### Key Inference Optimizations
1. **Offline Weight Quantization (`src/infer/quantize.cu`)**: Keeps `embed.weight` and all RMSNorm/QK-Norm weights in BF16 for numerical fidelity while quantizing all Linear layers (`attn.{wq,wk,wv,wo}`, `ffn.{w_gate,w_up,w_down}`):
   - **INT8 Per-Channel (`qtype = 3`)**: Symmetric row-wise `int8[N, K] + fp32 scale[N]` → **`1.65×`** on Flint-125M (`234.08 → 141.50 MiB`) and **`1.83×`** on Flint-320M (`609.17 → 333.71 MiB`), weight reconstruction Rel-L2 error **`0.785%`**.
   - **W4A16 Group-128 (`qtype = 4`)**: Symmetric 4-bit weights packed `8× uint4` per `uint32` with BF16 group-128 scales → **`2.40×`** on Flint-125M (`97.51 MiB`) and **`3.00×`** on Flint-320M (`609.17 → 203.12 MiB`), Rel-L2 error **`9.976%`**.
2. **Zero-Copy `mmap` + Static Paged KV Cache (`src/infer/engine.cu`)**: Maps 256B-aligned `.flint` payloads directly into host virtual memory and pre-allocates a single static GPU arena (`307.19 MiB` on Flint-125M W4A16 incl. `128 MiB` KV; **`553.37 MiB`** on Flint-320M W4A16 incl. **`256 MiB` Paged KV Cache** = `1,024 blocks × 16 tokens = 16,384` concurrent token slots!).
3. **1-Shot CUDA Graph Decode Capture**: Because `rope_forward`, `paged_kv_cache_append`, and `flash_decoding_paged` read dynamic positions, sequence lengths, and page tables strictly via **device pointers**, `InferenceEngine` captures one CUDA Graph per batch size and replays the entire 16-layer or 32-layer Transformer decode step in a single `cudaGraphLaunch` — lifting `B=1` W4A16 decode to **`2,057.6 tok/s`** (125M) and **`755.4 tok/s`** (320M).
4. **Pure C++20 `epoll` OpenAI HTTP/SSE Server (`src/infer/http_server.cpp`)**: Implements `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (both non-streaming JSON and streaming `text/event-stream` SSE via `Utf8StreamDecoder`) backed by Continuous Batching, atomic `free_blocks_count_`, and graceful client drain on `SIGINT/SIGTERM` (zero VRAM residue after exit).

---

## 2. Verified Throughput, Quantization Fidelity & Peer Benchmarks (`kzhy`, `sm_120a`)

All FlintLM numbers below come verbatim from verified `runs/flint_{125m,320m}/benchmarks/` TSV logs and live HTTP benchmarks on **RTX PRO 6000 Blackwell** (`sm_120a`).

<p align="center">
  <img src="../assets/inference_and_benchmarks.svg" alt="Figure 8: FlintLM Quantized Inference Scaling, Same-Host HTTP SSE Serving, Quantization Fidelity, and Peer Reference" width="100%"/>
</p>

### 2.1 Engine Micro-Benchmarks (`flint bench`, Warm TTFT & Decode Scaling)

> **Cold vs. Warm Note:** The first `cuda_graph=0` invocation includes one-time cuBLASLt heuristic initialization (`~116–119 ms`); all subsequent requests run at warm TTFT (`1.01–3.32 ms` @ `P=128`).

| Model & Weight Format (`.flint` Size) | Process VRAM | Warm TTFT (`P=128` / `1024`) | Prefill (`P=1024`) | `B=1` Decode (Graph OFF → **ON**) | `B=4` Decode (Graph ON) | `B=8` Decode (Graph ON) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **125M BF16** (`234.08 MiB`, `1.00×`) | `1,066 MiB` | **`1.01 ms`** / **`5.90 ms`** | **`173,657 tok/s`** | `1,463.6` → **`1,566.2 tok/s`** | **`5,482.5 tok/s`** | **`9,460.6 tok/s`** |
| **125M INT8** (`141.50 MiB`, `1.65×`) | `976 MiB` | `1.43 ms` / `6.25 ms` | `163,824 tok/s` | `1,446.7` → **`1,548.1 tok/s`** | `4,656.5 tok/s` | `6,217.8 tok/s` |
| **125M W4A16** (`97.51 MiB`, `2.40×`) | **`932 MiB`** *(Arena `307M`)* | `1.36 ms` / `6.33 ms` | `161,854 tok/s` | `1,886.5` → **`2,057.6 tok/s`** | `5,391.5 tok/s` | `6,761.1 tok/s` |
| **320M BF16** (`609.17 MiB`, `1.00×`) | `1,580 MiB` | **`2.17 ms`** / **`10.09 ms`** | **`101,507 tok/s`** | `666.4` → **`708.0 tok/s`** | **`2,485.6 tok/s`** | **`4,342.5 tok/s`** |
| **320M INT8** (`333.71 MiB`, `1.83×`) | `1,308 MiB` | `3.28 ms` / `11.00 ms` | `93,054 tok/s` | `700.0` → **`745.7 tok/s`** | `2,224.4 tok/s` | `2,885.5 tok/s` |
| **320M W4A16** (`203.12 MiB`, `3.00×`) | **`1,178 MiB`** *(Arena `553M`)* | `3.32 ms` / `11.02 ms` | `92,932 tok/s` | `709.1` → **`755.4 tok/s`** | `2,206.5 tok/s` | `2,863.3 tok/s` |

*Classic Roofline Crossover:* At `B=1`, decode is strictly DRAM-bandwidth bound so 4-bit W4A16 wins on both models (`2,057.6` and `755.4 tok/s`); by `B=4..8`, arithmetic intensity rises and Tensor Core BF16 `cuBLASLt` overtakes scalar-unpacked GEMV (`9,460.6` and `4,342.5 tok/s`).

### 2.2 Strict Same-Window (`32,767` tok) Quantization Fidelity Audit (`Flint-320M DPO`)

Evaluated over the **exact same `32,767`-token slice** (`eval_quant_same32k_{bf16,int8,w4a16}.tsv`), eliminating the Loop 1 slice mismatch:

| Flint-320M DPO Format | Disk Size (Ratio) | Rel-L2 Err | `en_val` PPL (`32K`) | `WikiText-2` PPL (`32K`) | JSON Valid / Schema / Field EM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 Baseline** (`qtype=1`) | `609.17 MiB` (`1.00×`) | `0.000%` | `73.79` | `63.55` | `100.0% / 100.0% / 53.8%` |
| **INT8 Per-Channel** (`qtype=3`) | `333.71 MiB` (`1.83×`) | `0.785%` | **`73.77`** *(Δ `-0.02`)* | **`63.58`** *(Δ `+0.03`)* | **`100.0% / 100.0% / 53.8%`** *(virtually lossless!)* |
| **W4A16 Group-128** (`qtype=4`) | **`203.12 MiB`** (**`3.00×`**) | `9.976%` | **`74.13`** *(`+0.46%`)* | **`64.12`** *(`+0.90%`)* | **`90.0% / 90.0% / 61.5%`** *(`<1%` PPL delta!)* |

### 2.3 Live Same-Host OpenAI HTTP/SSE Comparison (`http_compare.txt`, Warm 128 tok)

| Server & Model (Identical Blackwell GPU, Warm Single-Request SSE) | Params | Runtime Stack | End-to-End HTTP TTFT | End-to-End SSE Decode | Footprint |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`flint serve` — Flint-125M W4A16** | `122.71M` | **100% Pure C++20 `epoll` + CUDA Graph** | **`4.02 ms`** | **`1,783.6 tok/s`** | **`932 MiB` VRAM** (`307M` Arena) |
| **`flint serve` — Flint-320M W4A16** | `319.35M` | **100% Pure C++20 `epoll` + CUDA Graph** | **`3.51–3.69 ms`** | **`786.7–787.3 tok/s`** | **`1,176–1,178 MiB`** (`553M` Arena) |
| Co-located `vLLM` — `Qwen3.5-0.8B` (`:8005`) *(reference)* | `~800M` | Python + PyTorch + vLLM | `22.32–23.51 ms` | `575.5–576.0 tok/s` | Host online service |

*(Parameter scales differ: `125M` vs `320M` vs `~800M`; all three are reported transparently on the identical GPU to highlight pure-C++ `epoll` vs. Python/vLLM HTTP dispatch latency.)*

### 2.4 Full Public Benchmark Evaluation & Peer-Scale Reference (Explicit Token Scale)

| Model / Checkpoint | Params | Train Tokens | `WikiText-2` PPL | `en_val` / `zh_val` PPL | HellaSwag (`acc_norm`) | PIQA (`acc_norm`) | ARC-E (`acc_norm`) | C-Eval (`acc_norm`) | JSON Valid / Schema / EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M Base (Anneal, BF16)** | `123M` | **`0.34B`** | `66.59` | `95.44` *(87.41@2K)* / `45.48` *(42.57)* | `32.80%` | **`60.00%`** | `33.20%` | `26.02%` | `0% / 0% / 0%` |
| **Flint-125M + SFT / + DPO (BF16)** | `123M` | **`0.34B`** | `81.52` / `85.24` | `99.21` / `102.29` | **`33.80%`** *(DPO)* | `59.00%` | **`37.80%`** *(SFT)* | **`28.06%`** *(DPO)* | `20% / 10%` *(SFT)* |
| **Flint-320M Base (Anneal, BF16)** | `319M` | **`0.275B`** | **`45.02`** | **`66.85`** *(62.56@2K)* / **`48.98`** *(46.10)* | **`34.20%`** | `59.60%` | `35.80%` | `21.94%` | `0% / 0% / 0%` |
| **Flint-320M + SFT-HQ (BF16)** | `319M` | **`0.275B`** | `57.02` | `76.69` / — | `31.60%` | `56.20%` | `34.80%` | `21.43%` | **`100% / 100% / 53.8%`** |
| **Flint-320M + Bal. DPO (BF16)** | `319M` | **`0.275B`** | `56.59` | `77.75` / `52.45` | `32.80%` | `55.80%` | `34.80%` | `20.92%` | **`100% / 100% / 53.8%`** |
| *GPT-2 Small (Radford '19 / lm-eval)* | *124M* | *~10B* | *29.41* | — | *31.1%* | *~62.9%* | *~43.8%* | — | — |
| *GPT-2 Medium (Radford '19 / lm-eval)* | *355M* | *~10B* | *22.76* | — | *~33–43%* | *~65–68%* | *~45–49%* | — | — |
| *SmolLM2-135M / 360M (arXiv:2502.02737)* | *135M / 360M* | *2.0T / 4.0T* | — | — | *42.1% / 54.5%* | *68.4% / 71.7%* | *43.9% / 53.0%¹* | — | — |
| *Gemma-3-270M (Official Model Card)* | *270M* | *6.0T* | — | — | *37.7% (IT)* | *66.2% (IT) / 67.7% (PT)* | *57.7% (PT)* | — | — |
| *Qwen3-0.6B (Official Tech Report)* | *600M* | *36.0T* | — | — | *~52.9%* | *69.7%* | *66.2%* | — | — |

<sub>¹ Objective positioning note: All FlintLM rows are evaluated over `T=1024, 262,143` tokens (PPL) and `n=500` (`C-Eval n=196`, `JSON n=10`) with pure C++20/CUDA `flint eval`. Published references are cited directly from their papers/model cards (`SmolLM2` reports ARC avg) and train on **30×–130,000× more tokens**; FlintLM's 320M model already surpasses GPT-2 Small on HellaSwag (`34.2%` vs `31.1%`) with `0.275B` tokens trained from scratch with zero frameworks.</sub>

---

## 3. Exact Reproduction Commands & Troubleshooting

### 3.1 Quantize, Serve OpenAI SSE API, Chat & Benchmark (`Flint-320M` / `Flint-125M`)

```bash
# 1. Export INT8 Per-Channel (333.71 MiB, 1.83x) and W4A16 Group-128 (203.12 MiB, 3.00x) .flint weights
./build/flint quantize --mode int8 \
    --input "$FLINT_DATA_DIR/runs/flint_320m/dpo/dpo_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_int8.flint"

./build/flint quantize --mode w4a16 --group-size 128 \
    --input "$FLINT_DATA_DIR/runs/flint_320m/dpo/dpo_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint"

# 2. Start Pure C++20 epoll OpenAI-compatible HTTP/SSE server (1,178 MiB VRAM; CUDA Graph enabled by default, pass --no-cuda-graph to disable)
./build/flint serve \
    --model "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --host 127.0.0.1 --port 18080 --max-batch 8

# 3. Query streaming SSE from any OpenAI client or plain curl:
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flint-320m-w4a16",
    "stream": true,
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [
      {"role": "user", "content": "请提取事件日期和地点，输出 JSON，键为 \"date\" 和 \"location\"。文本：技术峰会定于2026-05-18在杭州国际博览中心举办。"}
    ]
  }'

# 4. Interactive terminal CLI chat:
./build/flint chat \
    --model "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok"

# 5. Run full throughput & public benchmark suites (strict same-window quantization audit uses --ppl-max-tokens 32768):
./build/flint bench --model "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint" --tsv-out bench_w4a16.tsv
./build/flint eval  --model "$FLINT_DATA_DIR/runs/flint_320m/dpo/dpo_final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --ppl-fbin "$FLINT_DATA_DIR/tokenized/en_val.fbin" \
    --hellaswag "$FLINT_DATA_DIR/eval/clean/hellaswag_val.jsonl" \
    --piqa "$FLINT_DATA_DIR/eval/clean/piqa_dev.jsonl" \
    --arc-easy "$FLINT_DATA_DIR/eval/clean/arc_easy_test.jsonl" \
    --ceval "$FLINT_DATA_DIR/eval/clean/ceval_val.jsonl" \
    --max-samples 500 --json-eval
```

### 3.2 Troubleshooting

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| First request TTFT is `~116–119 ms`, then drops to `~1–4 ms` | First-step cuBLASLt heuristic search + CUDA Graph capture warmup | Expected cold-start behavior; send one short warmup prompt after server boot if measuring strict P99 TTFT. |
| `flint bench` rejects `prompt_len + decode_steps` near `max_seq_len` | `benchmark()` reserves `3` internal warmup decode steps to prevent block-table overflow | Keep `prompt_len + decode_steps + 3 < max_seq_len` (e.g., `1024 + 128 < 2048`). |
| `GET /health` shows low free KV blocks under heavy load | Concurrent long prompts temporarily occupy the 1,024-block pool | Increase `--kv-blocks` (each 1,024 blocks = `128 MiB` on 125M, `256 MiB` on 320M) within your GPU VRAM cap. |
| `SIGINT` waits briefly before exiting `flint serve` | Graceful shutdown drains active HTTP client threads before releasing GPU arena | Normal safety behavior (eliminates use-after-free on in-flight SSE streams and guarantees `0 MiB` VRAM residue). |

---

**Navigation:** [← Chapter 06: Post-Training Alignment (ChatML SFT & DPO)](06-sft-and-dpo.md) · [↑ Back to README](../../README.md)
