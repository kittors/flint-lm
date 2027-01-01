# 第 07 章 — 量化、CUDA Graph 极速推理服务与同体量评测

[**English**](../en/07-inference-and-benchmarks.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 零依赖极速推理服务架构

传统大模型部署往往需要导出 GGUF/Safetensors 并架设沉重的 Python/vLLM/TensorRT-LLM 运行时。**FlintLM** 将完整的生产级推理服务栈直接集成在同一个原生二进制 `./build/flint` 中（`src/infer/quantize.cu`、`src/infer/engine.{hpp,cu}`、`src/infer/http_server.cpp`、`src/eval/evaluator.cu`）：

```mermaid
flowchart LR
    FLINT[".flint (BF16 / INT8 / W4A16, mmap 零拷贝)"] --> ENG["InferenceEngine (静态显存池 + Paged KV block=16)"]
    ENG --> PRE["Prefill 路径 (cuBLASLt BF16 + FlashAttn-2)"]
    ENG --> DEC["Decode 路径 (量化 GEMV + 16-Split FlashDecoding + CUDA Graph)"]
    DEC --> SAMP["采样器 (重复惩罚 + 温度 + Top-K / Top-P / Min-P)"]
    SAMP --> UTF8["Utf8StreamDecoder (零乱码流式 UTF-8 组装)"]
    UTF8 --> HTTP["纯 C++20 epoll 服务 (/v1/chat/completions SSE) 与终端 CLI"]
```

### 核心系统特性
1. **离线权重量化（`src/infer/quantize.cu`）**：保留 `embed.weight` 与全部 RMSNorm/QK-Norm 为 BF16 以守住精度底座，对所有线性层（`attn.{wq,wk,wv,wo}`、`ffn.{w_gate,w_up,w_down}`）执行离线量化：
   - **INT8 Per-Channel（`qtype = 3`）**：逐行对称 `int8[N, K] + fp32 scale[N]` → 磁盘体积压缩 **`1.65×`**（`234.08 → 141.50 MiB`），权重重构 Rel-L2 误差仅 **`0.78%`**。
   - **W4A16 Group-128（`qtype = 4`）**：对称 4-bit 权重按每 `uint32` 打包 `8× uint4` 搭配 Group-128 BF16 缩放因子 → 磁盘体积压缩 **`2.40×`**（`234.08 → 97.51 MiB`），Rel-L2 误差 **`9.98%`**。
2. **零拷贝 `mmap` + 静态分页 KV Cache（`src/infer/engine.cu`）**：直接 `mmap` 映射 256B 对齐的 `.flint` 数据区，单次预分配静态显存池（Flint-125M W4A16 仅 **`307.19 MiB`**，已含 `128.00 MiB` Paged KV Cache = `1,024 blocks × 16 tokens = 16,384` 个并发 Token 槽位！）。
3. **单次 CUDA Graph Decode 捕获**：由于 `rope_forward`、`paged_kv_cache_append` 与 `flash_decoding_paged` 全部通过**设备端指针**读取动态位置、序列长度与页表，`InferenceEngine` 对每个 Batch Size 仅捕获一次 CUDA Graph，单次 `cudaGraphLaunch` 即可重放整网 16 层（或 32 层）解码——彻底消除主机 Kernel Launch 开销，将 W4A16 单路解码从 `1,886.5` 推升至 **`2,057.6 tok/s`**！
4. **纯 C++20 `epoll` OpenAI HTTP/SSE 服务（`src/infer/http_server.cpp`）**：原生实现 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持非流式 JSON 与经 `Utf8StreamDecoder` 保护的中文零乱码 `text/event-stream` 流式 SSE），底层由 Continuous Batching 调度器、原子 `free_blocks_count_` 与 `SIGINT/SIGTERM` 优雅排水机制护航。

---

## 2. 真机吞吐、量化与全套评测实测（`kzhy`, Blackwell `sm_120a`）

以下全部数据均直接取自 `kzhy`（**RTX PRO 6000 Blackwell**，`sm_120a`）上经独立核验的 `benchmarks/bench_{bf16,int8,w4a16}.tsv`、`benchmarks/eval_*.tsv` 与 `serve_test.log`。

<p align="center">
  <img src="../assets/inference_and_benchmarks.svg" alt="图 8：Flint-125M 量化推理吞吐、CUDA Graph 扩展曲线与评测汇总" width="100%"/>
</p>

### 2.1 推理引擎微基准（`flint bench`，暖态 TTFT 与多路并发扩展）

> **冷热态透明说明**：首次 `cuda_graph=0` 调用包含一次性 cuBLASLt 启发式算法初始化（`~116 ms`）；此后全部请求均为暖态 TTFT（`P=128` 仅 **`0.98–1.43 ms`**）。

| 权重格式（`.flint` 体积） | 进程总显存 | 暖态 TTFT (`P=128` / `1024`) | Prefill (`P=1024`) | `B=1` 解码 (Graph OFF → **ON**) | `B=4` 解码 (Graph ON) | `B=8` 解码 (Graph ON) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16** (`234.08 MiB`, `1.00×`) | `1,066 MiB` | **`1.01 ms`** / **`5.90 ms`** | **`173,657 tok/s`** | `1,463.6` → **`1,566.2 tok/s`** | **`5,482.5 tok/s`** | **`9,460.6 tok/s`** |
| **INT8** (`141.50 MiB`, `1.65×`) | `976 MiB` | `1.43 ms` / `6.25 ms` | `163,824 tok/s` | `1,446.7` → **`1,548.1 tok/s`** | `4,656.5 tok/s` | `6,217.8 tok/s` |
| **W4A16** (`97.51 MiB`, `2.40×`) | **`932 MiB`** *（池 `307 MiB`）* | `1.36 ms` / `6.33 ms` | `161,854 tok/s` | `1,886.5` → **`2,057.6 tok/s`** | `5,391.5 tok/s` | `6,761.1 tok/s` |

*为何 `B=1` 时 W4A16 最快（`2,057.6 tok/s`），而 `B=8` 时 BF16 反超至 `9,460.6 tok/s`？* 在 `B=1` 下解码严格受限于显存带宽，4-bit 打包将 DRAM 读取量压缩约 2.4×；当并发升至 `B=8` 时计算密度抬升，Tensor Core `cuBLASLt` BF16 迅速反超标量解包 GEMV——教科书级的 Roofline 拐点实证！

### 2.2 端到端 HTTP SSE 流式服务与同卡线上对照

| 服务与模型（同张 Blackwell 显卡，暖态单请求 HTTP SSE） | 参数量 | 运行时栈 | 端到端 HTTP TTFT | 端到端 SSE 解码 | 显存占用 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`flint serve` — Flint-125M W4A16** | `122.71M` | **100% 纯 C++20 `epoll` + CUDA Graph** | **`4.02 ms`** | **`1,783.6 tok/s`** | **`932 MiB` 进程总显存**（静态池 `307 MiB`） |
| 同卡线上 `vLLM` — `Qwen3.5-0.8B` (`:8005`) *（参考对照）* | `~800M` | Python + PyTorch + vLLM | `23.51 ms` | `576.0 tok/s` | 宿主机线上常驻服务 |

*（注：两者参数量相差约 6.4×，同卡实测仅作零 Python 纯 C++ HTTP/SSE 端到端调度开销的透明参考。）*

### 2.3 公开基准全量评测（`flint eval`）

| 模型 / 检查点 | 训练量 | 评测窗口 | `WikiText-2` PPL | `en_val` PPL | `zh_val` PPL | HellaSwag (`acc_norm`) | PIQA (`acc_norm`) | ARC-E (`acc_norm`) | C-Eval (`acc_norm`) | JSON 合法 / Schema |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M Base (Anneal) BF16** | `0.34B` | `T=1024, 262K` | **66.59** | **95.44** *(`87.41` @ 2K)* | **45.48** *(`42.57` @ 2K)* | `32.80%` | **`60.00%`** | `33.20%` | `26.02%` | `0% / 0%` |
| **Flint-125M + SFT BF16** | `0.34B + SFT` | `T=1024, 262K` | `81.52` | `99.21` | — | `33.20%` | `58.60%` | **`37.80%`** | `27.55%` | **`20% / 10%`** |
| **Flint-125M + DPO BF16** | `0.34B + DPO` | `T=1024, 262K` | `85.24` | `102.29` | — | **`33.80%`** | `59.00%` | `37.00%` | **`28.06%`** | `0% / 0%` |
| **Flint-125M DPO INT8** *（32K 切片¹）* | `0.34B + DPO` | `T=1024, 32K` | `98.90` | `98.45` | — | — | — | — | — | `0% / 0%` |
| **Flint-125M DPO W4A16** *（32K 切片¹）* | `0.34B + DPO` | `T=1024, 32K` | `99.36` | `99.73` | — | — | — | — | — | `0% / 0%` |
| *GPT-2 Small (124M, 公开文献参考)* | *~40B* | *公开基准* | *~29–37* | — | — | *31.1%* | *62.9%* | *43.8%* | — | — |
| **Flint-320M 主力旗舰版** | *Loop 2 实训中* | *同窗口对拍* | *待回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待回填* |

<sub>¹ 窗口口径透明声明：第一闭环中 INT8/W4A16 的 PPL 是在前 `32,767` tokens 切片上测得（`eval_dpo_{int8,w4a16}.tsv`），与 BF16 的 `262,143` tokens 窗口不同，切勿误读为量化后 `en_val` PPL 低于 BF16；第二闭环 Flint-320M 将对 BF16/INT8/W4A16 采用完全相同的 `--ppl-max-tokens` 同窗口对拍。</sub>

---

## 3. 一键复现命令与踩坑排查

### 3.1 量化导出、启动 OpenAI SSE 服务、终端对话与基准评测

```bash
# 1. 零 Python 离线导出 INT8 Per-Channel 与 W4A16 Group-128 .flint 权重
./build/flint quantize --mode int8 \
    --input "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_int8.flint"

./build/flint quantize --mode w4a16 --group-size 128 \
    --input "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint"

# 2. 启动纯 C++20 epoll OpenAI 兼容 HTTP/SSE 服务（进程总显存仅 932 MiB；默认启用 CUDA Graph，传 --no-cuda-graph 可关闭）
./build/flint serve \
    --model "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --host 127.0.0.1 --port 18080 --max-batch 8

# 3. 使用标准 curl 或任意 OpenAI SDK 请求流式 SSE 对话：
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

# 4. 启动纯 C++ 交互式终端对话：
./build/flint chat \
    --model "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok"

# 5. 运行全套吞吐压测与公开基准评测：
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

### 3.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 首条请求 TTFT 约 `116 ms`，第二条起降至 `1–4 ms` | 首步执行一次性的 cuBLASLt 启发式选择与 CUDA Graph 捕获预热 | 正常冷启动现象；测 P99 延迟前请先发一条短预热请求。 |
| `flint bench` 在 `prompt_len + decode_steps` 逼近 `max_seq_len` 时报错 | `benchmark()` 内部预留 `3` 步预热解码防止页表越界 | 保持 `prompt_len + decode_steps + 3 < max_seq_len`（如 `1024 + 128 < 2048`）。 |
| 高并发长上下文下 `/health` 显示空闲 KV 块偏低 | 默认 1,024 块（16,384 槽位）被长序列占满 | 按显存余量调高 `--kv-blocks`（每 1,024 块在 125M 上占 `128 MiB`，320M 上占 `256 MiB`）。 |
| `Ctrl+C` 停止 `flint serve` 时有极短等待 | 优雅退出逻辑等待在途 HTTP/SSE 客户端线程全部排空再释放 GPU 显存 | 正常防 UAF 保护机制，切勿强行 `kill -9`。 |

---

**章节导航**：[← 第 06 章：后训练对齐（ChatML 多轮 SFT 与 DPO）](06-sft-and-dpo.md) · [↑ 返回中文 README](../../README.zh-CN.md)
