# 第 07 章 — 离线量化、CUDA Graph 极速推理服务与同体量评测

[**English**](../en/07-inference-and-benchmarks.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 零框架依赖推理服务架构

传统大模型部署通常需要转换 GGUF/Safetensors 并架设沉重的 Python/vLLM/TensorRT-LLM 运行时。**FlintLM** 直接在同一原生 `./build/flint` 二进制内集成了完整的生产级推理与评测栈（`src/infer/quantize.cu`、`src/infer/engine.{hpp,cu}`、`src/infer/http_server.cpp`、`src/eval/evaluator.cu`）：

```mermaid
flowchart LR
    FLINT[".flint (BF16 / INT8 / W4A16, mmap 零拷贝)"] --> ENG["InferenceEngine (静态显存池 + Paged KV block=16)"]
    ENG --> PRE["Prefill 路径 (cuBLASLt BF16 + FlashAttn-2)"]
    ENG --> DEC["Decode 路径 (量化 GEMV + FlashDecoding 16-split + CUDA Graph)"]
    DEC --> SAMP["设备端采样 (重复惩罚 + Temp + Top-K / Top-P / Min-P)"]
    SAMP --> UTF8["Utf8StreamDecoder (零乱码 SSE 分片)"]
    UTF8 --> HTTP["纯 C++20 epoll 服务 (/v1/chat/completions SSE) 与 CLI 对话"]
```

### 核心推理优化
1. **离线权重量化（`src/infer/quantize.cu`）**：`embed.weight` 与全部 RMSNorm/QK-Norm 权重保持 BF16 守住数值精度，其余所有线性层（`attn.{wq,wk,wv,wo}`、`ffn.{w_gate,w_up,w_down}`）均支持离线量化：
   - **INT8 逐通道（`qtype = 3`）**：对称逐行 `int8[N, K] + fp32 scale[N]` → 125M 压缩 **`1.65×`**（`234.08 → 141.50 MiB`）、320M 压缩 **`1.83×`**（`609.17 → 333.71 MiB`），权重重构 Rel-L2 误差 **`0.785%`**。
   - **W4A16 Group-128（`qtype = 4`）**：对称 4-bit 权重按 `8× uint4` 打包进 `uint32` 并附 Group-128 BF16 Scale → 125M 压缩 **`2.40×`**（`97.51 MiB`）、320M 压缩 **`3.00×`**（`609.17 → 203.12 MiB`），Rel-L2 误差 **`9.976%`**。
2. **零拷贝 `mmap` + 静态分页 KV Cache（`src/infer/engine.cu`）**：直接 `mmap` 映射 256B 对齐 `.flint` 权重并在启动时预分配单块静态 GPU 显存池（Flint-125M W4A16 仅 `307.19 MiB` 含 `128 MiB` KV；Flint-320M W4A16 仅 **`553.37 MiB`** 含 **`256 MiB` Paged KV Cache** = `1,024 blocks × 16 tokens = 16,384` 并发槽位！）。
3. **一次捕获 CUDA Graph 解码**：得益于 `rope_forward`、`paged_kv_cache_append` 与 `flash_decoding_paged` 全部经由**设备端指针**读取位置、序列长与页表，`InferenceEngine` 为每个 Batch 规格仅捕获一次 CUDA Graph，单次 `cudaGraphLaunch` 即可重放整套 16 层或 32 层 Transformer——将单流 W4A16 解码推至 **`2,057.6 tok/s`**（125M）与 **`755.4 tok/s`**（320M）。
4. **纯 C++20 `epoll` OpenAI HTTP/SSE 服务（`src/infer/http_server.cpp`）**：原生实现 `GET /health`、`GET /v1/models` 与 `POST /v1/chat/completions`（非流式 JSON 及经 `Utf8StreamDecoder` 零乱码切分的 `text/event-stream` SSE），内置连续批处理、原子化 `free_blocks_count_` 与 `SIGINT/SIGTERM` 优雅排空停机（退出后显存 0 残留）。

---

## 2. 经独立核验的推理吞吐、量化保真度与同体量评测（`kzhy`, `sm_120a`）

下表全部 FlintLM 数据均逐字取自 `runs/flint_{125m,320m}/benchmarks/` 真实 TSV 日志与 **RTX PRO 6000 Blackwell**（`sm_120a`）真机 HTTP 实测。

<p align="center">
  <img src="../assets/inference_and_benchmarks.svg" alt="图 8：FlintLM 量化推理吞吐扩展、同卡 HTTP SSE 对比、同窗口量化保真度与同体量公开榜单" width="100%"/>
</p>

### 2.1 推理引擎微基准（`flint bench`，暖态 TTFT 与多并发扩展）

> **冷态与暖态口径说明：** 首次 `cuda_graph=0` 调用包含一次性 cuBLASLt 启发式初始化（`~116–119 ms`）；后续所有请求均在暖态延迟下运行（`P=128` 时 TTFT 仅 `1.01–3.32 ms`）。

| 模型与权重格式（`.flint` 实测大小） | 进程总 VRAM | 暖态 TTFT（`P=128` / `1024`） | Prefill（`P=1024`） | `B=1` 解码（Graph 关 → **开**） | `B=4` 解码（Graph 开） | `B=8` 解码（Graph 开） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **125M BF16** (`234.08 MiB`, `1.00×`) | `1,066 MiB` | **`1.01 ms`** / **`5.90 ms`** | **`173,657 tok/s`** | `1,463.6` → **`1,566.2 tok/s`** | **`5,482.5 tok/s`** | **`9,460.6 tok/s`** |
| **125M INT8** (`141.50 MiB`, `1.65×`) | `976 MiB` | `1.43 ms` / `6.25 ms` | `163,824 tok/s` | `1,446.7` → **`1,548.1 tok/s`** | `4,656.5 tok/s` | `6,217.8 tok/s` |
| **125M W4A16** (`97.51 MiB`, `2.40×`) | **`932 MiB`** *（池 `307M`）* | `1.36 ms` / `6.33 ms` | `161,854 tok/s` | `1,886.5` → **`2,057.6 tok/s`** | `5,391.5 tok/s` | `6,761.1 tok/s` |
| **320M BF16** (`609.17 MiB`, `1.00×`) | `1,580 MiB` | **`2.17 ms`** / **`10.09 ms`** | **`101,507 tok/s`** | `666.4` → **`708.0 tok/s`** | **`2,485.6 tok/s`** | **`4,342.5 tok/s`** |
| **320M INT8** (`333.71 MiB`, `1.83×`) | `1,308 MiB` | `3.28 ms` / `11.00 ms` | `93,054 tok/s` | `700.0` → **`745.7 tok/s`** | `2,224.4 tok/s` | `2,885.5 tok/s` |
| **320M W4A16** (`203.12 MiB`, `3.00×`) | **`1,178 MiB`** *（池 `553M`）* | `3.32 ms` / `11.02 ms` | `92,932 tok/s` | `709.1` → **`755.4 tok/s`** | `2,206.5 tok/s` | `2,863.3 tok/s` |

*经典 Roofline 交叉实证：* 在 `B=1` 下解码严格受显存带宽瓶颈支配，4-bit W4A16 在两款模型上均稳居第一（`2,057.6` 与 `755.4 tok/s`）；当并发增至 `B=4..8` 时计算强度跃升，Tensor Core BF16 `cuBLASLt` 反超标量解包 GEMV（达 `9,460.6` 与 `4,342.5 tok/s`）。

### 2.2 严格同窗口（`32,767` tok）量化保真度对拍（`Flint-320M DPO`）

三档精度在**完全相同的 `32,767` Token 切片**上严格对拍（`eval_quant_same32k_{bf16,int8,w4a16}.tsv`），彻底杜绝窗口口径偏差：

| Flint-320M DPO 精度格式 | 磁盘体积（压缩比） | Rel-L2 误差 | `en_val` PPL (`32K`) | `WikiText-2` PPL (`32K`) | JSON 合法 / Schema / Field EM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 基线** (`qtype=1`) | `609.17 MiB` (`1.00×`) | `0.000%` | `73.79` | `63.55` | `100.0% / 100.0% / 53.8%` |
| **INT8 逐通道** (`qtype=3`) | `333.71 MiB` (`1.83×`) | `0.785%` | **`73.77`** *（Δ `-0.02`）* | **`63.58`** *（Δ `+0.03`）* | **`100.0% / 100.0% / 53.8%`** *（几乎零损！）* |
| **W4A16 Group-128** (`qtype=4`) | **`203.12 MiB`**（**`3.00×`**） | `9.976%` | **`74.13`** *（`+0.46%`）* | **`64.12`** *（`+0.90%`）* | **`90.0% / 90.0% / 61.5%`** *（PPL 波动 `<1%`！）* |

### 2.3 同卡真实 OpenAI HTTP/SSE 端到端实测对照（`http_compare.txt`, 暖态 128 tok）

| 服务与模型（同一张 Blackwell GPU，单请求暖态 SSE） | 参数规模 | 运行时技术栈 | 端到端 HTTP TTFT | 端到端 SSE 解码速度 | 显存占用 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`flint serve` — Flint-125M W4A16** | `122.71M` | **100% 纯 C++20 `epoll` + CUDA Graph** | **`4.02 ms`** | **`1,783.6 tok/s`** | **`932 MiB` VRAM**（静态池 `307M`） |
| **`flint serve` — Flint-320M W4A16** | `319.35M` | **100% 纯 C++20 `epoll` + CUDA Graph** | **`3.51–3.69 ms`** | **`786.7–787.3 tok/s`** | **`1,176–1,178 MiB`**（静态池 `553M`） |
| 同卡线上 `vLLM` — `Qwen3.5-0.8B` (`:8005`) *（参考）* | `~800M` | Python + PyTorch + vLLM | `22.32–23.51 ms` | `575.5–576.0 tok/s` | 宿主机常驻服务 |

*（三者参数量不同：`125M` vs `320M` vs `~800M`，同卡透明并列呈现用于直观展示纯 C++ `epoll` 与 Python/vLLM 服务框架的端到端调度开销差异。）*

### 2.4 全套公开基准评测与同体量公开模型参考（严格标明训练 Token 规模）

| 模型 / 阶段 | 参数量 | 训练 Token 量 | `WikiText-2` PPL | `en_val` / `zh_val` PPL | HellaSwag (`acc_norm`) | PIQA (`acc_norm`) | ARC-E (`acc_norm`) | C-Eval (`acc_norm`) | JSON 合法 / Schema / EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flint-125M Base (退火, BF16)** | `123M` | **`0.34B`** | `66.59` | `95.44` *(2K:87.41)* / `45.48` *(42.57)* | `32.80%` | **`60.00%`** | `33.20%` | `26.02%` | `0% / 0% / 0%` |
| **Flint-125M + SFT / + DPO (BF16)** | `123M` | **`0.34B`** | `81.52` / `85.24` | `99.21` / `102.29` | **`33.80%`** *（DPO）* | `59.00%` | **`37.80%`** *（SFT）* | **`28.06%`** *（DPO）* | `20% / 10%` *（SFT）* |
| **Flint-320M Base (退火, BF16)** | `319M` | **`0.275B`** | **`45.02`** | **`66.85`** *(2K:62.56)* / **`48.98`** *(46.10)* | **`34.20%`** | `59.60%` | `35.80%` | `21.94%` | `0% / 0% / 0%` |
| **Flint-320M + SFT-HQ (BF16)** | `319M` | **`0.275B`** | `57.02` | `76.69` / — | `31.60%` | `56.20%` | `34.80%` | `21.43%` | **`100% / 100% / 53.8%`** |
| **Flint-320M + 均衡 DPO (BF16)** | `319M` | **`0.275B`** | `56.59` | `77.75` / `52.45` | `32.80%` | `55.80%` | `34.80%` | `20.92%` | **`100% / 100% / 53.8%`** |
| *GPT-2 Small (Radford '19 / lm-eval)* | *124M* | *~10B* | *29.41* | — | *31.1%* | *~62.9%* | *~43.8%* | — | — |
| *GPT-2 Medium (Radford '19 / lm-eval)* | *355M* | *~10B* | *22.76* | — | *~33–43%* | *~65–68%* | *~45–49%* | — | — |
| *SmolLM2-135M / 360M (arXiv:2502.02737)* | *135M / 360M* | *2.0T / 4.0T* | — | — | *42.1% / 54.5%* | *68.4% / 71.7%* | *43.9% / 53.0%¹* | — | — |
| *Gemma-3-270M (官方模型卡)* | *270M* | *6.0T* | — | — | *37.7% (IT)* | *66.2% (IT) / 67.7% (PT)* | *57.7% (PT)* | — | — |
| *Qwen3-0.6B (官方技术报告)* | *600M* | *36.0T* | — | — | *~52.9%* | *69.7%* | *66.2%* | — | — |

<sub>¹ 客观定位说明：所有 FlintLM 行均使用纯 C++20/CUDA `flint eval` 在 `T=1024, 262,143` Token（PPL）与 `n=500`（`C-Eval n=196`、`JSON n=10`）上实测。公开模型行直接援引原始论文/官方模型卡（`SmolLM2` 为 ARC 均值），其预训练 Token 规模为本项目的 **30×–130,000×**；Flint-320M 仅用零框架从零实训的 `0.275B` Token 即在 HellaSwag 上超越 GPT-2 Small（`34.2%` vs `31.1%`）并实现 100% 严格 JSON 输出。</sub>

---

## 3. 精确一键复现命令与踩坑排查

### 3.1 量化导出、OpenAI 流式服务启动、对话与评测（`Flint-320M` / `Flint-125M`）

```bash
# 1. 导出 INT8 逐通道（333.71 MiB, 1.83×）与 W4A16 Group-128（203.12 MiB, 3.00×）.flint 权重
./build/flint quantize --mode int8 \
    --input "$FLINT_DATA_DIR/runs/flint_320m/dpo/dpo_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_int8.flint"

./build/flint quantize --mode w4a16 --group-size 128 \
    --input "$FLINT_DATA_DIR/runs/flint_320m/dpo/dpo_final.flint" \
    --output "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint"

# 2. 启动纯 C++20 epoll OpenAI 兼容 HTTP/SSE 服务（显存 1,178 MiB；CUDA Graph 默认开启，如需禁用加 --no-cuda-graph）
./build/flint serve \
    --model "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --host 127.0.0.1 --port 18080 --max-batch 8

# 3. 用任意 OpenAI SDK 或标准 curl 发起流式 SSE 对话：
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

# 4. 启动交互式终端 CLI 对话：
./build/flint chat \
    --model "$FLINT_DATA_DIR/runs/flint_320m/export/flint_320m_w4a16.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok"

# 5. 运行全套吞吐压测与公开基准评测（严格同窗口量化对拍加 --ppl-max-tokens 32768）：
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

### 3.2 常见踩坑与排查（Troubleshooting）

| 现象 / 报错 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| 首条请求 TTFT 约 `116–119 ms`，之后稳定在 `1–4 ms` | 首次推理包含 cuBLASLt 启发式搜索与 CUDA Graph 捕获预热 | 正常冷启动开销；如需测严格暖态 P99 TTFT，在服务就绪后先发一条短预热请求。 |
| `flint bench` 在接近 `max_seq_len` 时拒绝运行 | `benchmark()` 内部预留 `3` 步预热 Decode 以防页表越界 | 确保 `prompt_len + decode_steps + 3 < max_seq_len`（如 `1024 + 128 < 2048`）。 |
| 高并发压测时 `GET /health` 显示剩余 KV Block 偏低 | 多条长提示同时占用了默认的 1,024 块静态 KV 池 | 在显存上限内增大 `--kv-blocks`（每 1,024 块在 125M 占 `128 MiB`，320M 占 `256 MiB`）。 |
| 按 `Ctrl+C` (`SIGINT`) 后服务短暂等待后退出 | 优雅停机机制会先排空在途 HTTP 线程再释放 GPU Arena | 正常安全保护（杜绝在途 SSE 悬空指针访问并确保退出后显存 `0 MiB` 残留）。 |

---

**章节导航**：[← 第 06 章：后训练对齐（ChatML SFT 与 DPO）](06-sft-and-dpo.md) · [↑ 返回中文 README](../../README.zh-CN.md)
