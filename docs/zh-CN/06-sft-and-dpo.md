# 第 06 章 — 后训练对齐：ChatML 多轮 SFT 与防漂移 DPO

[**English**](../en/06-sft-and-dpo.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与单静态显存池对齐架构

完成预训练与退火的基座模型虽然具备流畅的续写能力，却无法可靠地遵循对话指令、在轮次末尾干净停机或符合人类偏好。**FlintLM** 直接复用同一套 `Transformer`、`BPETokenizer` 与 `MemoryArena` 基础设施，以纯 C++20/CUDA 原生实现了后训练全流程（`src/align/chat_data.hpp`、`src/align/sft.cu`、`src/align/dpo.cu`）——Flint-125M 全程显存仅 **`3,432–3,520 MiB`**，Flint-320M 仅 **`7,154–7,532 MiB`**（不足 `15 GiB` 红线的一半）。

```mermaid
flowchart LR
    BASE["退火基座 .flint (BF16)"] --> SFT["阶段 5a: ChatML SFT (sft.cu, 紧凑打包, ignore_index=-100)"]
    SFTJSON["sft_320m_hq.jsonl (91,453 条高密双语 + 30% 严格 JSON)"] --> SFT
    SFT --> SFTW["sft_final.flint (BF16)"]
    SFTW --> REF["冻结 Reference 权重 (同静态显存池, 仅前向 NLL)"]
    SFTW --> POL["可训练 Policy 权重 (前向 + 反向)"]
    DPOJSON["dpo_320m_balanced.jsonl (19,452 对 1:1 中英均衡偏好)"] --> DPO["阶段 5b: Reference-Logprob DPO (dpo.cu, token_grad_scales)"]
    REF --> DPO
    POL --> DPO
    DPO --> DPOW["dpo_final.flint (BF16)"]
```

---

## 2. ChatML 有监督微调（`src/align/sft.cu`）

### 2.1 严格 Assistant-Only 损失掩码（Shift-1 契约）
每条多轮对话（`{"messages":[{"role":"system|user|assistant","content":"..."}]}`）启动时通过 `BPETokenizer::encode(..., /*allow_special=*/true)` 渲染为我们冻结的特殊 Token 模板：

```text
<|im_start|><|system|>...<|im_end|>\n<|im_start|><|user|>...<|im_end|>\n<|im_start|><|assistant|>...<|im_end|>\n
```

为避免小模型把宝贵容量浪费在背诵用户提问或系统提示上，`chat_data.hpp` 构建了精确的 **Shift-1 目标掩码**：
- 所有预测 `<|system|>`、`<|user|>` 与角色头的目标位置均置为 `target[t] = -100`（`special_tokens::IGNORE_INDEX`）。
- 仅严格位于 **`<|assistant|>` 之后直至包含 `<|im_end|>`** 的回复区间保留真实目标 ID，确保模型同时学会高质量作答与**干净的轮次终止（`finish=stop`）**。
- 多条对话紧凑打包为定长 `seq_len = 1024` 序列（Flint-125M：`107,300` 条对话 → `63,846` 条打包序列；Flint-320M SFT-HQ：`91,453` 条高密精选双语对话，含 **30.0% 严格 RFC-8259 JSON** 抽取任务），彻底消除 Padding 算力浪费。
- 在 `fused_cross_entropy_fwd_bwd` 内部，遇到 `target == -100` 直接跳过第一遍 Softmax 并以 128-bit 向量零写回。

---

## 3. 直接偏好优化 DPO（`src/align/dpo.cu`）

### 3.1 数学公式与 Chosen-NLL 正则项
给定提示词 $x$、更优回复 $y_w$、较劣回复 $y_l$、策略模型 $\pi_\theta$ 与冻结 SFT 参考模型 $\pi_{\text{ref}}$，DPO 定义隐式奖励边际：

$$r_w = \beta \left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right), \qquad r_l = \beta \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)$$
$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma(r_w - r_l) + \lambda_{\text{sft}} \cdot \left(-\frac{1}{|y_w|} \log \pi_\theta(y_w \mid x)\right)$$

其中 $\beta = 0.1$ 约束策略相对 $\pi_{\text{ref}}$ 的 KL 偏离，$\lambda_{\text{sft}}$（`--sft-reg`，RPO 风格正样本 NLL 锚定项）用于防止 $\log \pi_\theta(y_w \mid x)$ 发生负漂移。

### 3.2 借助 `token_grad_scales` 实现单次批量反向传播
`dpo.cu` 不做低效的逐样本循环，而是将 `2 × micro_batch` 条序列（`[chosen_0, rejected_0, ...]`）打成一个整批：
1. **冻结 Reference 仅前向推理**：在 `dlogits == nullptr` 下运行 $\pi_{\text{ref}}$ 提取回复区间精确 `per_token_nll`，与 Policy **完全复用同一块静态激活暂存区**——因此 **Policy + 冻结 Ref 双模型总显存**在 125M 上仅 **`3,520 MiB`**，在 320M 上仅 **`7,532 MiB`**（仅比 SFT 多 `+378 MiB`！）。
2. **批量 Policy 前向 + 解析梯度缩放单遍反向**：计算 $w_{\text{dpo}} = \beta \cdot \sigma(-(r_w - r_l))$，将逐 Token 缩放数组 `token_grad_scales[t]` 在正样本回复位设为 `+(w_dpo + sft_reg / |y_w|)`、负样本回复位设为 `-w_dpo`（提示词与填充位为 `0`），一次融合调用 `fused_cross_entropy_fwd_bwd` 与 Transformer 反向即完成更新！

### 3.3 纯 C++20 零 Python 并发知识蒸馏与 On-Policy 纠偏 DPO（`src/align/distill.cpp`）

为了在 320M 精干参数量内榨出极致可用性且不引入任何 Python 或第三方网络库（`ldd ./build/flint` **零 Python / libcurl / OpenSSL 依赖**），FlintLM 内置了纯 POSIX Socket OpenAI 兼容并发蒸馏引擎（`flint distill`）：
- **共享主机礼貌防护**：并发上限硬钳位 `<= 8`（默认 `4`）、配置 `SO_RCVTIMEO/SO_SNDTIMEO` 超时、`MSG_NOSIGNAL`/`SIGPIPE` 保护、16 MiB 响应上限与 Chunked 解码；遇 `408/409/429/5xx` 或慢响应（`--slow-response-ms`）自动触发全局指数退避；零私钥硬编码（仅读 `--api-key-file` 或 `FLINT_API_KEY` 环境变量且绝不打印进日志）。
- **零思维链纯净正文抽取**：默认透传 `"reasoning_effort": "none"`（实测兼容推理服务 `reasoning_tokens=0`）并配纯 C++ 双保险剥离 `<think>...</think>` 与孤立 `</think>` 标签，支持按 `id` 断点续传（`--resume`）。
- **三大统一模式（`--mode textbook | sft | dpo_refine`）**：一站产出双语教科书退火语料（`textbook`）、ChatML 黄金对话（`sft`），以及 **On-Policy 学生自错纠偏 DPO 对**（`dpo_refine` ——先用 `flint chat --batch-jsonl --rep-penalty 1.12` 采集学生模型真实回答作 `rejected`，再请教师模型精准纠偏作 `chosen`）。

---

## 4. 真实对齐实测与防漂移工程闭环案例

下图与表格全部直取 `kzhy` 上 **Flint-125M（Loop 1）** 与 **Flint-320M（Loop 2）** 的真实 `sft_log.tsv`、`dpo_log.tsv` 与 `benchmarks/eval_*.tsv`。

<p align="center">
  <img src="../assets/posttrain_alignment.svg" alt="图 7：后训练对齐实证对照——Flint-125M 负漂移诊断 vs. Flint-320M SFT-HQ 与防漂移 DPO 根治" width="100%"/>
</p>

### 4.1 教科书级闭环调优：诊断 `125M` 负漂移并在 `320M` 彻底根治

与其粉饰早期小模型对齐瑕疵，FlintLM 的两轮闭环实跑提供了极具工程价值的真实前后对照实证：
1. **Loop 1 问题诊断（`Flint-125M`, `lr = 1.5e-5`, `sft_reg = 0.05`, 英文偏斜 DPO）**：
   - SFT（`600 步`, `19.14M` 回复 Token, `3,432 MiB`）将验证损失从 `3.5462` 降至 `2.9544`，拉升 **ARC-E `+4.60 pp`**（`37.80%`）与 **JSON Valid `0% → 20%`**，并稳定学会 `<|im_end|>` 停机。
   - 但激进的 DPO（`200 步`, `3,520 MiB`）主要通过剧烈压低负样本概率（`r_l = -3.069`, 最低 `-5.02`）来拉大 Margin，导致正样本奖励向下负漂移（**`r_w = -0.525`**）。尽管 HellaSwag 升至 `33.80%`、C-Eval 升至 `28.06%`，英文偏斜偏好数据却将 JSON 合法率拉回 `0%`，并引发中文问题飘成英文编号列表。
2. **Loop 2 工程根治（`Flint-320M`, `sft_320m_hq.jsonl` + `dpo_320m_balanced.jsonl`, `lr = 5e-6`, `sft_reg = 0.25`）**：
   - **高密度 SFT-HQ（`800 步`, `23.04M` 回复 Token, 显存 `7,154 MiB`）**：训练损失降至 **`3.5425 → 2.1879`**，留出验证损失暴降至 **`3.5081 → 2.5023`**（比 125M 低 **`-0.452 nats`**！），结构化 **JSON 合法率与 Schema 遵从率从 `0%` 飙升至 `100.0% / 100.0%`**（`Field EM = 53.8%`）。
   - **1:1 均衡防漂移 DPO（`160 步`, 显存 `7,532 MiB`）**：将学习率下调 `3×`（`5e-6`）、正样本 NLL 锚定增强 `5×`（`0.25`）并强制 1:1 中英偏好对均衡（`19,452` 对）后，**彻底根治了负漂移**：终值 **`reward_w = +0.4161`**、`reward_l = -0.7000`、**`reward_margin = +1.1161`**（峰值 `+2.3636` @ s90）、**`reward_acc = 93.75%`**（峰值 **`100.0%`** @ s90），且 DPO 后 **JSON Valid / Schema 纹丝不动保持 `100.0% / 100.0%`**（`Field EM = 53.8%`，W4A16 达 `61.5%`）！

### 4.2 未经润色的真实生成样例与坦诚的能力边界说明

以下逐字摘录自 `runs/flint_320m/samples/{json_extract,dpo}_samples.txt` 与 `runs/flint_125m/samples/{base,sft,dpo}_samples.txt`：

| 模型与精度 | 测试提示词（Prompt） | 未经润色的真实输出摘录与现象观察 | 停机与速度 |
| :--- | :--- | :--- | :---: |
| **Flint-320M DPO (`BF16`)** | *“请提取事件日期和地点，输出 JSON，键为 `"date"` 和 `"location"`。文本：技术峰会定于2026-05-18在杭州国际博览中心举办。”* | **`{"date": "2026-05-18", "location": "杭州国际博览中心"}`** *（严格 RFC-8259 合法 JSON，日期与会址一字不差提取，精准停在 `<\|im_end\|>`）* | **`finish=stop`** · `634.3 tok/s` |
| **Flint-320M DPO (`BF16`)** | *“请从下面文本中提取姓名和城市，输出严格 JSON 对象，包含键 `"name"` 和 `"city"`。文本：张伟目前在北京从事芯片研发工作。”* | `{"name": "张伟", "city": "上海"}` *（Schema 严格合法、姓名精准且干净停机，但城市发生偏移——坦诚呈现 0.275B 早期预训练的实体幻觉现象）* | **`finish=stop`** · `648.3 tok/s` |
| **Flint-320M DPO (`W4A16`)** | *（同上事件抽取提示词，经 `flint serve` HTTP SSE 实测）* | 同样严格输出合法 UTF-8 流式 JSON、精准日期与 `<\|im_end\|>` 停机，存在轻微 4-bit 实体偏移（与同 32K 窗口 `90%` 合法 / `61.5%` Field EM 一致）。 | **`finish=stop`** · `787.3 tok/s` |
| **Flint-125M Base → SFT → DPO (`BF16`)** | *“Explain in 3 concise sentences how a GPU accelerates neural network training.”* | **Base** 无限续写教材段落（`finish=length`）；**SFT** 生成结构化分段落回复并干净停机（`finish=stop`）；**DPO** 转向偏好数据青睐的编号要点格式。 | `1,414–1,417 tok/s` |

> **客观工程边界说明：** Flint-125M（`0.34B` tok）与 Flint-320M（`0.275B` tok）均在单张共享工作站卡上约 2 小时算力预算内从零冷启动训练（预训练 Token 数仅为 2T–36T 商业小模型的 1/30 至 1/130,000），因此开放域自由问答在 `T=0` 贪心解码下仍存在事实幻觉或局部短语重复。上述日志扎实证明的是：**100% 纯 C++20/CUDA 原生对齐引擎**已完整打通严格 ChatML 格式、精准 EOS 停机、100% JSON Schema 涌现与正 `r_w` 防漂移偏好优化。

---

## 5. 精确一键复现命令与踩坑排查

```bash
# 1. 运行 Flint-320M 高密度 SFT-HQ（显存 7,154 MiB；换 configs/flint_125m.conf 仅占 3,432 MiB）
./build/flint sft \
    --config configs/flint_320m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_320m/anneal/final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/sft/clean/sft_320m_hq.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/sft" \
    --steps 800 --lr 6e-5 --micro-batch 4 --grad-accum 8 --seq-len 1024

# 2. 运行 Flint-320M 1:1 均衡防漂移 DPO（显存 7,532 MiB，Policy + 冻结 Ref 共用同一静态显存池）
./build/flint dpo \
    --config configs/flint_320m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_320m/sft/sft_final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/dpo/clean/dpo_320m_balanced.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/dpo" \
    --steps 160 --lr 5e-6 --beta 0.1 --sft-reg 0.25 --micro-batch 2 --grad-accum 8 --seq-len 768
# 3. 纯 C++20 教师蒸馏（textbook / sft）与 On-Policy 纠偏 DPO 流水线：
./build/flint distill --mode sft \
    --endpoint http://127.0.0.1:5000/v1/chat/completions --model qwen4 \
    --api-key-file /path/to/api.key --concurrency 4 --reasoning-effort none --resume \
    --input distill_sft_prompts.jsonl --output distill_sft_teacher.jsonl

./build/flint chat --model runs/flint_320m/sft/sft_final.flint --tokenizer flint_bpe_32k.ftok \
    --batch-jsonl eval_prompts.jsonl --out-jsonl student_rollouts.jsonl --rep-penalty 1.12 --resume

./build/flint distill --mode dpo_refine \
    --endpoint http://127.0.0.1:5000/v1/chat/completions --model qwen4 \
    --api-key-file /path/to/api.key --concurrency 4 --resume \
    --input student_rollouts.jsonl --output dpo_onpolicy_pairs.jsonl
```

| 现象 / 问题 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| DPO `reward_w` 跌破 `-0.5` 而 Margin 仍不断扩大 | 学习率过大或正样本 NLL 正则偏弱导致整体概率塌缩 | 将 `--lr` 降至 `5e-6` 并将 `--sft-reg` 提高至 `0.25`（320M 实测已将 `r_w` 由 `-0.525` 扭转为 `+0.4161`）。 |
| SFT 模型一直续写直到 `max_tokens`（`finish=length`） | 目标掩码构造时误将 `<|im_end|>` 屏蔽为 `-100` | 确认 `chat_data.hpp` 将回复末尾的 `<|im_end|>`（ID `3`）纳入有效监督，且推理开启 `stop_on_im_end = true`。 |
| DPO 后 JSON 合法率回退或中文提问漂移为英文回复 | 偏好数据集单一语种偏斜或全为自由长文本 | 执行 1:1 中英偏好对均衡（`dpo_320m_balanced.jsonl`）并配合 `--sft-reg 0.25` 稳住 SFT 结构化输出能力。 |

---

**章节导航**：[← 第 05 章：预训练引擎与收敛实录](05-pretraining.md) · [第 07 章：量化、CUDA Graph 极速推理服务与同体量评测 →](07-inference-and-benchmarks.md)
