# Chapter 06 — Post-Training Alignment: ChatML SFT & Reference-Logprob DPO

**English** | [**简体中文**](../zh-CN/06-sft-and-dpo.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & Single-Arena Alignment Architecture

After pretraining and annealing, a base model predicts fluent next tokens but does not reliably follow instructions, stop cleanly at turn boundaries, or align with human response preferences. **FlintLM** implements both post-training alignment stages natively in pure C++20/CUDA (`src/align/chat_data.hpp`, `src/align/sft.cu`, `src/align/dpo.cu`) using the exact same `Transformer`, `BPETokenizer`, and `MemoryArena` infrastructure — keeping total VRAM strictly under **`3.5 GiB`** on Flint-125M (and comfortably under `14 GiB` on Flint-320M).

```mermaid
flowchart LR
    BASE["Annealed Base .flint (BF16)"] --> SFT["Stage 5a: ChatML SFT (sft.cu, Packed Sequences, ignore_index=-100)"]
    SFTJSON["sft_train.jsonl (107,300 Bilingual Dialogs)"] --> SFT
    SFT --> SFTW["sft_final.flint (BF16)"]
    SFTW --> REF["Frozen Ref Weights (Shared Static Arena, Forward-Only NLL)"]
    SFTW --> POL["Trainable Policy Weights (Forward + Backward)"]
    DPOJSON["dpo_train.jsonl (28,691 Preference Pairs)"] --> DPO["Stage 5b: Reference-Logprob DPO (dpo.cu, token_grad_scales)"]
    REF --> DPO
    POL --> DPO
    DPO --> DPOW["dpo_final.flint (BF16)"]
```

---

## 2. ChatML Supervised Fine-Tuning (`src/align/sft.cu`)

### 2.1 Strict Assistant-Only Loss Masking (Shift-1 Contract)
Every multi-turn dialog in `sft_train.jsonl` (`{"messages":[{"role":"system|user|assistant","content":"..."}]}`) is tokenized on startup using `BPETokenizer::encode(..., /*allow_special=*/true)` into our frozen special-token template:

```text
<|im_start|><|system|>...<|im_end|>\n<|im_start|><|user|>...<|im_end|>\n<|im_start|><|assistant|>...<|im_end|>\n
```

To prevent the model from wasting capacity memorizing user prompts or system headers, `chat_data.hpp` constructs an exact **Shift-1 target mask**:
- For every position predicting a `<|system|>`, `<|user|>`, or header token, `target[t] = -100` (`special_tokens::IGNORE_INDEX`).
- Only tokens strictly **after `<|assistant|>` up to and including `<|im_end|>`** retain real target IDs so the model learns both helpful content and **clean turn termination (`finish=stop`)**.
- Multiple conversations are tightly packed into `seq_len = 1024` sequences (`107,300` bilingual dialogs → `63,846` packed sequences / `31.76M` assistant tokens) to eliminate padding waste.
- Inside `fused_cross_entropy_fwd_bwd`, rows with `target == -100` skip Pass 1 completely and write zero gradients via 128-bit stores.

---

## 3. Direct Preference Optimization (`src/align/dpo.cu`)

### 3.1 Mathematical Formulation & Optional NLL Regularization
Given a prompt $x$, preferred completion $y_w$, rejected completion $y_l$, policy $\pi_\theta$, and frozen SFT reference $\pi_{\text{ref}}$, DPO defines the implicit reward margin:

$$r_w = \beta \left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right), \qquad r_l = \beta \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)$$
$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma(r_w - r_l) + \lambda_{\text{sft}} \cdot \left(-\frac{1}{|y_w|} \log \pi_\theta(y_w \mid x)\right)$$

where $\beta = 0.1$ controls KL divergence from $\pi_{\text{ref}}$, and $\lambda_{\text{sft}}$ (`--sft-reg`, RPO-style NLL regularizer on chosen tokens) stabilizes $\log \pi_\theta(y_w \mid x)$ against negative reward drift.

### 3.2 Batched Single-Kernel DPO Backward via `token_grad_scales`
Instead of looping sample-by-sample, `dpo.cu` packs `2 × micro_batch` sequences (`[chosen_0, rejected_0, ...]`) into a single batch:
1. **Frozen Reference Pass (Forward-Only)**: Runs $\pi_{\text{ref}}$ with `dlogits == nullptr` to extract exact `per_token_nll` on response tokens — reusing the **same** static activation scratchpad, so **Policy + Frozen Ref combined consume only `3,520 MiB`** on Flint-125M (just `+88 MiB` over SFT!).
2. **Batched Policy Forward + Analytic Scaled Backward**: Computes $w_{\text{dpo}} = \beta \cdot \sigma(-(r_w - r_l))$, sets per-token gradient multipliers `token_grad_scales[t]` to `+(w_dpo + sft_reg / |y_w|)` on chosen tokens and `-w_dpo` on rejected tokens (`0` on prompt/pad tokens), and runs a **single** `fused_cross_entropy_fwd_bwd` + Transformer backward pass!

---

## 4. Verified Real Alignment Results & Diagnostic Case Study

All plots below come directly from verified `sft/sft_log.tsv`, `dpo/dpo_log.tsv`, and `benchmarks/eval_*.tsv` logs on `kzhy`.

<p align="center">
  <img src="../assets/posttrain_alignment.svg" alt="Figure 7: Flint-125M Post-Training Alignment Dynamics and Downstream Progression" width="100%"/>
</p>

### 4.1 Flint-125M Quantitative Alignment Summary

- **SFT (`600` steps, `19.14M` assistant tokens seen, `VRAM 3,432 MiB`, `284.6 s`)**:
  - Train assistant-only loss dropped smoothly from **`3.6868 → 2.8078`**; 5% holdout validation loss dropped monotonically from **`3.5462 → 2.9544`** (0 NaN, 0 overfitting).
  - Downstream lift: **ARC-Easy `+4.60 pp`** (`33.20% → 37.80%`), **C-Eval `+1.53 pp`** (`26.02% → 27.55%`), **JSON Valid `0% → 20.0%`** (`Schema 10.0%`), and learned clean `<|im_end|>` turn termination.
- **DPO (`200` steps, `28,691` bilingual pairs, `beta = 0.1`, `lr = 1.5e-5`, `sft_reg = 0.05`, `VRAM 3,520 MiB`, `43.5 s`)**:
  - Implicit preference accuracy rose from `0%` to a **peak of `93.75%`** (`step 60 & 100`, final `75.0%`), with reward margin peaking at **`+4.6104`** (final **`+2.5439`**).
  - Downstream lift: **HellaSwag `33.80%`** *(surpassing GPT-2 124M's `31.1%` reference with only `0.34B` tokens trained!)* and **C-Eval `28.06%`**.

### 4.2 Honest Diagnostic Case Study: Why Small-Model DPO Exhibited `r_w` Negative Drift

A key empirical lesson surfaced directly in `dpo_log.tsv` (Figure 7c) and `samples/dpo_samples.txt` — and we document it transparently rather than cherry-picking:
- Under `lr = 1.5e-5` and mild `sft_reg = 0.05`, the policy satisfied the preference objective mostly by pushing rejected log-likelihood sharply down (`r_l = -3.069`) while letting chosen log-likelihood drift slightly negative (`r_w = -0.525`).
- Because `dpo_train.jsonl` leaned toward English numbered-list responses, this mild over-optimization caused `Flint-125M + DPO` to drift into English numbered lists on a Chinese prompt and pulled `JSON Valid` back from `20% → 0%`.
- **Actionable Engineering Fix (Applied to Flint-320M Loop 2)**:
  1. Cut DPO learning rate `3×` (`1.5e-5 → 5e-6`) and strengthen chosen NLL anchor `5×` (`sft_reg: 0.05 → 0.25`) to keep `r_w >= 0`.
  2. Enforce strict 1:1 EN/ZH preference balance and inject higher-density structured JSON / Chinese QA dialogs (`sft_320m_hq.jsonl`) before DPO.

### 4.3 Unedited Base → SFT → DPO Real Generation Samples (`Flint-125M`, `0.34B` Tokens)

Excerpted verbatim from `runs/flint_125m/samples/{base,sft,dpo}_samples.txt` (`TTFT ~116 ms` cold first-call, **`~1,400–1,418 tok/s`** single-stream CUDA Graph decode):

| Prompt | Stage | Verbatim Excerpt & Observed Behavior | Stop / Speed |
| :--- | :---: | :--- | :---: |
| *"Explain in 3 concise sentences how a GPU accelerates neural network training."* | **Base** | *"Regressor: A simple yet effective algorithm for solving the following problems: \* **Complexing of the input data:** ... Now let's talk about some common types..."* *(textbook continuation, never stops)* | `finish=length` · `1,415 tok/s` |
| *(same prompt)* | **+ SFT** | *"The simplest yet powerful machine learning model for the input data is... In summary, this computer model is a versatile and efficient programming language... from basic tasks like classification, data analysis to more advanced topics such as machine learning."* *(structured two-paragraph answer + clean EOS stop!)* | **`finish=stop`** · `1,414 tok/s` |
| *(same prompt)* | **+ DPO** | *"1. 'A GPU accelerating neural network learning' - This is a computer program that can train and analyze data... 2. 'The GPU accelerates neural network learning' - This is a class of algorithms that allow for the creation of large, high-dimensional models..."* *(adopts preference-favored numbered format; stays on-topic)* | `finish=length` · `1,417 tok/s` |
| *"请用简短清晰的中文解释什么是大语言模型的注意力机制（Attention）。"* | **Base / SFT / DPO** | **Base** repeats numbered fragments; **SFT** produces a Markdown heading (`## 大词义词的注意力机制`) and coherent Chinese grammatical structure (limited factual accuracy at `0.34B` tokens); **DPO** exhibits English numbered-list language drift — directly motivating the `Flint-320M` bilingual balance & `sft_reg=0.25` upgrade. | `1,403–1,408 tok/s` |

---

## 5. Exact Reproduction Commands & Troubleshooting

```bash
# 1. Run ChatML Assistant-Only SFT (VRAM ~3.4 GiB on Flint-125M)
./build/flint sft \
    --config configs/flint_125m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_125m/anneal/final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/sft/clean/sft_train.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_125m/sft" \
    --steps 600 --lr 1e-4 --micro-batch 4 --grad-accum 8 --seq-len 1024

# 2. Run Reference-Logprob DPO (VRAM ~3.5 GiB on Flint-125M; recommended anti-drift hyperparams shown)
./build/flint dpo \
    --config configs/flint_125m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_125m/sft/sft_final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/dpo/clean/dpo_train.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_125m/dpo" \
    --steps 200 --lr 5e-6 --beta 0.1 --sft-reg 0.25 --micro-batch 2 --grad-accum 8 --seq-len 768
```

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| DPO `reward_w` drops below `-0.5` while margin grows | Learning rate too aggressive or weak NLL anchor | Lower `--lr` to `5e-6` and raise `--sft-reg` to `0.20–0.25`. |
| SFT model never stops generating (`finish=length`) | `<|im_end|>` masked out during target construction | Verify `chat_data.hpp` includes `<|im_end|>` (ID `3`) inside the unmasked assistant span and inference enables `stop_on_im_end = true`. |
| DPO causes language drift on Chinese prompts | Preference dataset skewed toward English chosen responses | Balance EN/ZH pairs 1:1 before passing `--dataset` to `flint dpo`. |

---

**Navigation:** [← Chapter 05: Pretraining Engine](05-pretraining.md) · [Chapter 07: Quantization, CUDA Graph Server & Peer Benchmarks →](07-inference-and-benchmarks.md)
