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
   - **INT8 Per-Channel (`qtype = 3`)**: Symmetric row-wise `int8[N, K] + fp32 scale[N]` → **`1.65×` disk compression** (`234.08 → 141.50 MiB`), weight reconstruction Rel-L2 error only **`0.78%`**.
   - **W4A16 Group-128 (`qtype = 4`)**: Symmetric 4-bit weights packed `8× uint4` per `uint32` with BF16 group-128 scales → **`2.40×` disk compression** (`234.08 → 97.51 MiB`), Rel-L2 error **`9.98%`**.
2. **Zero-Copy `mmap` + Static Paged KV Cache (`src/infer/engine.cu`)**: Maps 256B-aligned `.flint` payloads directly into host virtual memory and pre-allocates a static GPU arena (`307.19 MiB` total for Flint-125M W4A16, including `128.00 MiB` Paged KV Cache = `1,024 blocks × 16 tokens = 16,384` concurrent token slots!).
3. **1-Shot CUDA Graph Decode Capture**: Because `rope_forward`, `paged_kv_cache_append`, and `flash_decoding_paged` read dynamic positions, sequence lengths, and page tables strictly via **device pointers**, `InferenceEngine` captures one CUDA Graph per batch size and replays the entire 16-layer (or 32-layer) Transformer decode step in a single `cudaGraphLaunch` — eliminating host launch latency overhead and boosting W4A16 `B=1` decode from `1,886.5` to **`2,057.6 tok/s`**!
4. **Pure C++20 `epoll` OpenAI HTTP/SSE Server (`src/infer/http_server.cpp`)**: Implements `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (both non-streaming JSON and streaming `text/event-stream` SSE via `Utf8StreamDecoder`) backed by a Continuous Batching scheduler, atomic `free_blocks_count_`, and graceful client drain on `SIGINT/SIGTERM`.

---

## 2. Verified Throughput, Quantization & Evaluation Benchmarks (`kzhy`, Blackwell `sm_120a`)

All numbers below come directly from verified `benchmarks/bench_{bf16,int8,w4a16}.tsv`, `benchmarks/eval_*.tsv`, and `serve_test.log` on **RTX PRO 6000 Blackwell** (`sm_120a`).

<p align="center">
  <img src="../assets/inference_and_benchmarks.svg" alt="Figure 8: Flint-125M Quantized Inference Throughput, CUDA Graph Scaling, and Evaluation Summary" width="100%"/>
</p>

### 2.1 Engine Micro-Benchmarks (`flint bench`, Warm TTFT & Decode Scaling)

> **Cold vs. Warm Note:** The first `cuda_graph=0` invocation includes one-time cuBLASLt heuristic initialization (`~116 ms`); all subsequent requests run at warm TTFT (`0.98–1.43 ms` @ `P=128`).

| Weight Format (`.flint` Size) | Process VRAM | Warm TTFT (`P=128` / `1024`) | Prefill (`P=1024`) | `B=1` Decode (Graph OFF → **ON**) | `B=4` Decode (Graph ON) | `B=8` Decode (Graph ON) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16** (`234.08 MiB`, `1.00×`) | `1,066 MiB` | **`1.01 ms`** / **`5.90 ms`** | **`173,657 tok/s`** | `1,463.6` → **`1,566.2 tok/s`** | **`5,482.5 tok/s`** | **`9,460.6 tok/s`** |
| **INT8** (`141.50 MiB`, `1.65×`) | `976 MiB` | `1.43 ms` / `6.25 ms` | `163,824 tok/s` | `1,446.7` → **`1,548.1 tok/s`** | `4,656.5 tok/s` | `6,217.8 tok/s` |
| **W4A16** (`97.51 MiB`, `2.40×`) | **`932 MiB`** *(Arena `307 MiB`)* | `1.36 ms` / `6.33 ms` | `161,854 tok/s` | `1,886.5` → **`2,057.6 tok/s`** | `5,391.5 tok/s` | `6,761.1 tok/s` |

*Why does W4A16 win at `B=1` (`2,057.6 tok/s`) while BF16 wins at `B=8` (`9,460.6 tok/s`)?* At `B=1`, decode is strictly memory-bandwidth bound so 4-bit weights cut DRAM traffic ~2.4×; at `B=8`, arithmetic intensity increases and Tensor Core BF16 `cuBLASLt` overtakes scalar-unpacked GEMV — classic textbook roofline crossover!

### 2.2 Live End-to-End HTTP SSE Serving & Same-Host Comparison

| Server & Model (Same Blackwell GPU, Warm Single-Request SSE) | Params | Runtime Stack | End-to-End HTTP TTFT | End-to-End SSE Decode | Footprint |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`flint serve` — Flint-125M W4A16** | `122.71M` | **100% Pure C++20 `epoll` + CUDA Graph** | **`4.02 ms`** | **`1,783.6 tok/s`** | **`932 MiB` VRAM** (`307 MiB` Arena) |
| Co-located `vLLM` — `Qwen3.5-0.8B` (`:8005`) *(reference)* | `~800M` | Python + PyTorch + vLLM | `23.51 ms` | `576.0 tok/s` | Host online service |

*(Parameter scales differ by ~6.4×; both runs are reported transparently on the identical GPU to illustrate pure-C++ HTTP/SSE dispatch overhead.)*

### 2.3 Full Public Benchmark Evaluation (`flint eval`)

| Model / Checkpoint | Tokens Trained | Eval Window | `WikiText-2` PPL | `en_val` PPL | `zh_val` PPL | HellaSwag (`acc_norm`) | PIQA (`acc_norm`) | ARC-E (`acc_norm`) | C-Eval (`acc_norm`) | JSON Valid / Schema |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M Base (Anneal) BF16** | `0.34B` | `T=1024, 262K` | **66.59** | **95.44** *(87.41 @ 2K)* | **45.48** *(42.57 @ 2K)* | `32.80%` | **`60.00%`** | `33.20%` | `26.02%` | `0% / 0%` |
| **Flint-125M + SFT BF16** | `0.34B + SFT` | `T=1024, 262K` | `81.52` | `99.21` | — | `33.20%` | `58.60%` | **`37.80%`** | `27.55%` | **`20% / 10%`** |
| **Flint-125M + DPO BF16** | `0.34B + DPO` | `T=1024, 262K` | `85.24` | `102.29` | — | **`33.80%`** | `59.00%` | `37.00%` | **`28.06%`** | `0% / 0%` |
| **Flint-125M DPO INT8** *(32K slice¹)* | `0.34B + DPO` | `T=1024, 32K` | `98.90` | `98.45` | — | — | — | — | — | `0% / 0%` |
| **Flint-125M DPO W4A16** *(32K slice¹)* | `0.34B + DPO` | `T=1024, 32K` | `99.36` | `99.73` | — | — | — | — | — | `0% / 0%` |
| *GPT-2 Small (124M, lit. ref)* | *~40B* | *Published* | *~29–37* | — | — | *31.1%* | *62.9%* | *43.8%* | — | — |
| **Flint-320M Flagship** | *Loop 2 Running* | *Same-window* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

<sub>¹ Transparent window note: Quantized INT8/W4A16 PPLs on Loop 1 were evaluated on a `32,767`-token slice (`eval_dpo_{int8,w4a16}.tsv`), distinct from the `262,143`-token BF16 window — do not interpret the slightly lower `en_val` number on the 32K slice as quantization improving PPL. Flint-320M Loop 2 will evaluate BF16, INT8, and W4A16 over identical `--ppl-max-tokens`.</sub>

---

## 3. Exact Reproduction Commands & Troubleshooting

### 3.1 Quantize, Serve OpenAI SSE API, Chat & Benchmark

```bash
# 1. Export INT8 Per-Channel and W4A16 Group-128 .flint weights (zero Python)
./build/flint quantize --mode int8 \
    --input "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_int8.flint"

./build/flint quantize --mode w4a16 --group-size 128 \
    --input "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint"

# 2. Start Pure C++20 epoll OpenAI-compatible HTTP/SSE server (932 MiB VRAM total; CUDA Graph enabled by default, pass --no-cuda-graph to disable)
./build/flint serve \
    --model "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --host 127.0.0.1 --port 18080 --max-batch 8

# 3. Query streaming SSE from any OpenAI client or plain curl:
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flint-125m-w4a16",
    "stream": true,
    "max_tokens": 128,
    "temperature": 0.7,
    "messages": [
      {"role": "user", "content": "Explain in 3 concise sentences how a GPU accelerates neural network training."}
    ]
  }'

# 4. Interactive terminal CLI chat:
./build/flint chat \
    --model "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok"

# 5. Run full throughput & public benchmark suites:
./build/flint bench --model "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint" --tsv-out bench_w4a16.tsv
./build/flint eval  --model "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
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
| First request TTFT is `~116 ms`, then drops to `~1–4 ms` | First-step cuBLASLt heuristic search + CUDA Graph capture warmup | Expected cold-start behavior; send one short warmup prompt after server boot if measuring strict P99 TTFT. |
| `flint bench` rejects `prompt_len + decode_steps` near `max_seq_len` | `benchmark()` reserves `3` internal warmup decode steps to prevent block-table overflow | Keep `prompt_len + decode_steps + 3 < max_seq_len` (e.g., `1024 + 128 < 2048`). |
| `GET /health` shows low free KV blocks under heavy load | Concurrent long prompts temporarily occupy the 1,024-block pool | Increase `--kv-blocks` (each 1,024 blocks = `128 MiB` on 125M, `256 MiB` on 320M) within your GPU VRAM cap. |
| `SIGINT` waits briefly before exiting `flint serve` | Graceful shutdown drains active HTTP client threads before releasing GPU arena | Normal safety behavior (eliminates use-after-free on in-flight SSE streams). |

---

**Navigation:** [← Chapter 06: Post-Training Alignment (ChatML SFT & DPO)](06-sft-and-dpo.md) · [↑ Back to README](../../README.md)
