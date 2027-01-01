# 第 06 章 — 后训练对齐：ChatML 多轮 SFT 与 DPO 偏好优化

[**English**](../en/06-sft-and-dpo.md) | **简体中文** · [← 返回中文 README](../../README.zh-CN.md)

---

## 1. 设计动机与单显存池对齐架构

完成预训练与退火后的基座模型虽能续写流利文本，却尚未学会遵循指令、在对话轮次末尾干净停止，或贴合人类偏好。**FlintLM** 在纯 C++20/CUDA（`src/align/chat_data.hpp`、`src/align/sft.cu`、`src/align/dpo.cu`）中直接复用 `Transformer`、`BPETokenizer` 与 `MemoryArena` 实现完整的 SFT 与 DPO 对齐引擎——Flint-125M 全程显存严格控制在 **`3.5 GiB` 以内**（Flint-320M 亦远低于 `14 GiB` 水位）。

```mermaid
flowchart LR
    BASE["退火基座 .flint (BF16)"] --> SFT["阶段 5a: ChatML SFT (sft.cu, 序列打包, ignore_index=-100)"]
    SFTJSON["sft_train.jsonl (107,300 条中英对话)"] --> SFT
    SFT --> SFTW["sft_final.flint (BF16)"]
    SFTW --> REF["冻结 Reference 权重 (共享静态显存池, 仅前向求 NLL)"]
    SFTW --> POL["可训练 Policy 权重 (前向 + 反向)"]
    DPOJSON["dpo_train.jsonl (28,691 条偏好对)"] --> DPO["阶段 5b: Reference-Logprob DPO (dpo.cu, token_grad_scales)"]
    REF --> DPO
    POL --> DPO
    DPO --> DPOW["dpo_final.flint (BF16)"]
```

---

## 2. ChatML 多轮监督微调（`src/align/sft.cu`）

### 2.1 严格的 Assistant-Only Shift-1 损失遮罩
`sft_train.jsonl` 中每条对话（`{"messages":[{"role":"system|user|assistant","content":"..."}]}`）在启动时由纯 C++ `BPETokenizer::encode(..., /*allow_special=*/true)` 按不可变特殊 Token 契约拼接为：

```text
<|im_start|><|system|>...<|im_end|>\n<|im_start|><|user|>...<|im_end|>\n<|im_start|><|assistant|>...<|im_end|>\n
```

为避免模型浪费容量死记用户提问或系统提示，`chat_data.hpp` 构造精确的 **Shift-1 目标遮罩**：
- 所有预测 `<|system|>`、`<|user|>` 与角色头的目标位统一置为 `-100`（`special_tokens::IGNORE_INDEX`）；
- 仅对 **`<|assistant|>` 之后直至包含 `<|im_end|>`** 的区间保留真实目标 ID，使模型同时习得优质回复与**干净停止（`finish=stop`）**；
- 多条对话紧凑打包为 `seq_len = 1024` 序列（`107,300` 条对话打包为 `63,846` 条序列 / `31.76M` 助手 Token），彻底消除 Padding 算力浪费；
- 在 `fused_cross_entropy_fwd_bwd` 内核中，遇到 `target == -100` 直接跳过第一遍 Softmax 并以 128-bit 零写回。

---

## 3. 直接偏好优化 DPO（`src/align/dpo.cu`）

### 3.1 数学推导与防漂移 NLL 正则项
给定提示 $x$、优选回复 $y_w$、劣选回复 $y_l$、策略模型 $\pi_\theta$ 与冻结 SFT 参考模型 $\pi_{\text{ref}}$，DPO 定义隐式奖励与损失函数：

$$r_w = \beta \left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right), \qquad r_l = \beta \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)$$
$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma(r_w - r_l) + \lambda_{\text{sft}} \cdot \left(-\frac{1}{|y_w|} \log \pi_\theta(y_w \mid x)\right)$$

其中 $\beta = 0.1$ 约束偏离 $\pi_{\text{ref}}$ 的 KL 散度，$\lambda_{\text{sft}}$（`--sft-reg`，RPO 风格优选回复 NLL 锚定项）用于防止优选回复似然度发生负漂移。

### 3.2 共享静态池与 `token_grad_scales` 单内核批量反传
`dpo.cu` 将 `2 × micro_batch` 条序列（`[chosen_0, rejected_0, ...]`）打包为单批次并发执行：
1. **冻结参考前向（无额外激活池）**：以 `dlogits == nullptr` 运行 $\pi_{\text{ref}}$ 获取逐 Token `per_token_nll`，直接复用同一静态激活工作区——**Policy + Reference 双模型在 Flint-125M 上合计仅占 `3,520 MiB`**（比单模型 SFT 仅多 `+88 MiB`！）。
2. **单次内核批量 DPO 反传**：解析计算 $w_{\text{dpo}} = \beta \cdot \sigma(-(r_w - r_l))$，为每个 Token 填入 `token_grad_scales[t]`（优选回复段为 `+(w_dpo + sft_reg / |y_w|)`，劣选段为 `-w_dpo`，Prompt/Pad 段为 `0`），一次调用 `fused_cross_entropy_fwd_bwd` 即可全批次并发完成 DPO 反传！

---

## 4. 真机对齐实测曲线与调参诊断案例

下图全部数据严格来源于 `kzhy` 实跑产出的 `sft/sft_log.tsv`、`dpo/dpo_log.tsv` 与 `benchmarks/eval_*.tsv`。

<p align="center">
  <img src="../assets/posttrain_alignment.svg" alt="图 7：Flint-125M 后训练对齐曲线（SFT、DPO 奖励动态与能力演进）" width="100%"/>
</p>

### 4.1 Flint-125M 量化指标演进

- **ChatML SFT（`600` 步，实训 `19.14M` 助手 Token，`VRAM 3,432 MiB`，耗时 `284.6s`）**：
  - 助手区训练 Loss 平滑下降 **`3.6868 → 2.8078`**；5% 留出验证集 Loss 单调收敛 **`3.5462 → 2.9544`**（0 NaN、无过拟合）。
  - 下游跃升：**ARC-Easy `+4.60 pp`**（`33.20% → 37.80%`）、**C-Eval `+1.53 pp`**（`26.02% → 27.55%`）、**JSON 合法率 `0% → 20.0%`**（`Schema 10.0%`），并学会干净输出 `<|im_end|>` 停止。
- **DPO（`200` 步，`28,691` 双语偏好对，`beta = 0.1`, `lr = 1.5e-5`, `sft_reg = 0.05`, `VRAM 3,520 MiB`, `43.5s`）**：
  - 偏好准确率从 `0%` 飙升至**峰值 `93.75%`**（`step 60 & 100`，终值 `75.0%`），奖励间隔峰值 **`+4.6104`**（终值 **`+2.5439`**）。
  - 下游跃升：**HellaSwag 达 `33.80%`** *（仅用 `0.34B` tokens 即反超 GPT-2 124M 参考线 `31.1%`！）*，**C-Eval 升至 `28.06%`**。

### 4.2 真实工程诊断：小模型 DPO `r_w` 负漂移现象与调优对策

在 `dpo_log.tsv`（图 7c）与 `samples/dpo_samples.txt` 中，我们如实捕捉到了经典的小模型 DPO 漂移现象（绝不粉饰，直接沉淀为调参教材）：
- 在 `lr = 1.5e-5` 搭配较弱 `sft_reg = 0.05` 时，策略主要通过大幅压低劣选回复似然度（`r_l = -3.069`）拉开 Margin，却让优选回复隐式奖励滑落至负值（`r_w = -0.525`）。
- 叠加 `dpo_train.jsonl` 中英文编号列表回复偏多，导致 125M DPO 在部分中文提示下飘成英文列表，并将 JSON 合法率从 `20%` 拉回 `0%`。
- **针对性工程改进（直接应用于 Flint-320M 第二闭环）**：
  1. DPO 学习率下调 3 倍（`1.5e-5 → 5e-6`），优选 NLL 锚定增强 5 倍（`sft_reg: 0.05 → 0.25`），将 `r_w` 稳守在非负区间；
  2. 在 DPO 采样端强制中英 1:1 均衡，并在 SFT 阶段接入更高密度的中文问答、摘要与严格 JSON Schema 数据集（`sft_320m_hq.jsonl`）。

### 4.3 未经润色的 Base → SFT → DPO 真实生成对比（`Flint-125M`, `0.34B` Tokens）

原文节选自 `runs/flint_125m/samples/{base,sft,dpo}_samples.txt`（单路 CUDA Graph 解码 **`~1,400–1,418 tok/s`**）：

| 测试提示词 | 阶段 | 真实生成节选与行为观察 | 停止状态 / 速率 |
| :--- | :---: | :--- | :---: |
| *"Explain in 3 concise sentences how a GPU accelerates neural network training."* | **Base** | *"Regressor: A simple yet effective algorithm for solving the following problems: \* **Complexing of the input data:** ... Now let's talk about some common types..."* *（典型教材续写风格，不主动停止）* | `finish=length` · `1,415 tok/s` |
| *（同上英文提示）* | **+ SFT** | *"The simplest yet powerful machine learning model for the input data is... In summary, this computer model is a versatile and efficient programming language... from basic tasks like classification, data analysis to more advanced topics such as machine learning."* *（形成带总结段的两段式回答，并干净触发 EOS 停止！）* | **`finish=stop`** · `1,414 tok/s` |
| *（同上英文提示）* | **+ DPO** | *"1. 'A GPU accelerating neural network learning' - This is a computer program that can train and analyze data... 2. 'The GPU accelerates neural network learning' - This is a class of algorithms that allow for the creation of large, high-dimensional models..."* *（采用人类偏好的分点编号格式，紧扣 GPU 主题）* | `finish=length` · `1,417 tok/s` |
| *"请用简短清晰的中文解释什么是大语言模型的注意力机制（Attention）。"* | **Base / SFT / DPO** | **Base** 复读碎片句；**SFT** 学会产出 Markdown 二级标题（`## 大词义词的注意力机制`）与通顺中文段落（受限于 `0.34B` 训练量事实知识仍浅）；**DPO** 暴露出英文编号列表漂移——直接印证了 `Flint-320M` 中英均衡 + `sft_reg=0.25` 改进的必要性。 | `1,403–1,408 tok/s` |

---

## 5. 一键复现命令与踩坑排查

```bash
# 1. 运行 ChatML Assistant-Only SFT（Flint-125M 显存仅 ~3.4 GiB）
./build/flint sft \
    --config configs/flint_125m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_125m/anneal/final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/sft/clean/sft_train.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_125m/sft" \
    --steps 600 --lr 1e-4 --micro-batch 4 --grad-accum 8 --seq-len 1024

# 2. 运行 Reference-Logprob DPO（Flint-125M 显存仅 ~3.5 GiB；已采用推荐防漂移超参）
./build/flint dpo \
    --config configs/flint_125m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/dpo/clean/dpo_train.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_125m/dpo" \
    --steps 200 --lr 5e-6 --beta 0.1 --sft-reg 0.25 --micro-batch 2 --grad-accum 8 --seq-len 768
```

| 现象 / 报错信息 | 根因定位 | 解决方案 |
| :--- | :--- | :--- |
| DPO 阶段 `reward_w` 跌破 `-0.5` | 学习率过高或 NLL 锚定权重偏小 | 将 `--lr` 下调至 `5e-6`，同时把 `--sft-reg` 提高至 `0.20–0.25`。 |
| SFT 后模型生成永不停止（`finish=length`） | 构造目标遮罩时误把 `<|im_end|>` 也标成了 `-100` | 确保 `chat_data.hpp` 将助手末尾 `<|im_end|>`（ID `3`）纳入计损区间，且推理开启 `stop_on_im_end = true`。 |
| DPO 后中文提问偶发漂移成英文回答 | 偏好对语料中英文占比偏高 | 在传入 `flint dpo --dataset` 前按 1:1 平衡中英文偏好对比例。 |

---

**章节导航**：[← 第 05 章：预训练引擎与收敛实录](05-pretraining.md) · [第 07 章：量化、CUDA Graph 极速推理服务与同体量评测 →](07-inference-and-benchmarks.md)
