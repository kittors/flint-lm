# Chapter 06 — Post-Training Alignment: ChatML SFT & Anti-Drift DPO

**English** | [**简体中文**](../zh-CN/06-sft-and-dpo.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & Single-Arena Alignment Architecture

After pretraining and annealing, a base model predicts fluent next tokens but does not reliably follow instructions, stop cleanly at turn boundaries, or align with human preferences. **FlintLM** implements both post-training alignment stages natively in pure C++20/CUDA (`src/align/chat_data.hpp`, `src/align/sft.cu`, `src/align/dpo.cu`) using the exact same `Transformer`, `BPETokenizer`, and `MemoryArena` infrastructure — keeping total VRAM strictly at **`3,432–3,520 MiB`** on Flint-125M and **`7,154–7,532 MiB`** on Flint-320M (half of the `15 GiB` ceiling).

```mermaid
flowchart LR
    BASE["Annealed Base .flint (BF16)"] --> SFT["Stage 5a: ChatML SFT (sft.cu, Packed Sequences, ignore_index=-100)"]
    SFTJSON["sft_320m_hq.jsonl (91,453 Bilingual + 30% Strict JSON)"] --> SFT
    SFT --> SFTW["sft_final.flint (BF16)"]
    SFTW --> REF["Frozen Ref Weights (Shared Static Arena, Forward-Only NLL)"]
    SFTW --> POL["Trainable Policy Weights (Forward + Backward)"]
    DPOJSON["dpo_320m_balanced.jsonl (19,452 1:1 EN/ZH Pairs)"] --> DPO["Stage 5b: Reference-Logprob DPO (dpo.cu, token_grad_scales)"]
    REF --> DPO
    POL --> DPO
    DPO --> DPOW["dpo_final.flint (BF16)"]
```

---

## 2. ChatML Supervised Fine-Tuning (`src/align/sft.cu`)

### 2.1 Strict Assistant-Only Loss Masking (Shift-1 Contract)
Every multi-turn dialog (`{"messages":[{"role":"system|user|assistant","content":"..."}]}`) is tokenized on startup using `BPETokenizer::encode(..., /*allow_special=*/true)` into our frozen special-token template:

```text
<|im_start|><|system|>...<|im_end|>\n<|im_start|><|user|>...<|im_end|>\n<|im_start|><|assistant|>...<|im_end|>\n
```

To prevent the model from wasting capacity memorizing user prompts or system headers, `chat_data.hpp` constructs an exact **Shift-1 target mask**:
- Every position predicting `<|system|>`, `<|user|>`, or header tokens receives `target[t] = -100` (`special_tokens::IGNORE_INDEX`).
- Only tokens strictly **after `<|assistant|>` up to and including `<|im_end|>`** retain real target IDs so the model learns both helpful responses and **clean turn termination (`finish=stop`)**.
- Multiple dialogs are tightly packed into `seq_len = 1024` sequences (Flint-125M: `107,300` dialogs → `63,846` packed sequences; Flint-320M SFT-HQ: `91,453` curated bilingual dialogs with **30.0% strict RFC-8259 JSON** schemas) to eliminate padding waste.
- Inside `fused_cross_entropy_fwd_bwd`, rows with `target == -100` skip Pass 1 completely and write zero gradients via 128-bit stores.

---

## 3. Direct Preference Optimization (`src/align/dpo.cu`)

### 3.1 Mathematical Formulation & Chosen-NLL Regularization
Given prompt $x$, preferred completion $y_w$, rejected completion $y_l$, policy $\pi_\theta$, and frozen SFT reference $\pi_{\text{ref}}$, DPO defines the implicit reward margin:

$$r_w = \beta \left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right), \qquad r_l = \beta \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)$$
$$\mathcal{L}_{\text{DPO}}(\theta) = -\log \sigma(r_w - r_l) + \lambda_{\text{sft}} \cdot \left(-\frac{1}{|y_w|} \log \pi_\theta(y_w \mid x)\right)$$

where $\beta = 0.1$ regulates KL divergence from $\pi_{\text{ref}}$, and $\lambda_{\text{sft}}$ (`--sft-reg`, RPO-style NLL anchor on chosen tokens) prevents $\log \pi_\theta(y_w \mid x)$ from drifting negative.

### 3.2 Batched Single-Kernel DPO Backward via `token_grad_scales`
Instead of looping sample-by-sample, `dpo.cu` packs `2 × micro_batch` sequences (`[chosen_0, rejected_0, ...]`) into one batch:
1. **Frozen Reference Pass (Forward-Only)**: Runs $\pi_{\text{ref}}$ with `dlogits == nullptr` to extract exact `per_token_nll` on response tokens while reusing the **same** static activation scratchpad — so **Policy + Frozen Ref combined consume only `3,520 MiB`** on Flint-125M and **`7,532 MiB`** on Flint-320M (just `+378 MiB` over SFT!).
2. **Batched Policy Forward + Analytic Scaled Backward**: Computes $w_{\text{dpo}} = \beta \cdot \sigma(-(r_w - r_l))$, assigns per-token gradient multipliers `token_grad_scales[t]` to `+(w_dpo + sft_reg / |y_w|)` on chosen tokens and `-w_dpo` on rejected tokens (`0` on prompt/pad tokens), and runs a **single** `fused_cross_entropy_fwd_bwd` + Transformer backward pass!

### 3.3 Pure C++20 Concurrent Knowledge Distillation & On-Policy DPO (`src/align/distill.cpp`)

To maximize capability within a 320M parameter budget without introducing Python/HTTP library dependencies (`ldd ./build/flint` has **zero Python, libcurl, or OpenSSL links**), FlintLM ships a native POSIX-socket OpenAI-compatible teacher distillation engine (`flint distill`):
- **Polite Shared-Host Safety**: Enforces `concurrency <= 8` (default `4`), `SO_RCVTIMEO/SO_SNDTIMEO` timeouts, `MSG_NOSIGNAL`/`SIGPIPE` shielding, 16 MiB response cap, HTTP chunked decoding, global exponential backoff on `408/409/429/5xx` or slow responses (`--slow-response-ms`), and zero hardcoded API keys (`--api-key-file` or `FLINT_API_KEY` env var, never logged).
- **Clean Output Extraction**: Defaults to `"reasoning_effort": "none"` (verified `reasoning_tokens=0` on OpenAI-compatible reasoning servers) paired with deterministic C++ stripping of `<think>...</think>` and stray `</think>` blocks, plus `--resume` by record `id`.
- **Three Unified Modes (`--mode textbook | sft | dpo_refine`)**: Generates bilingual textbook annealing data (`textbook`), ChatML SFT dialogs (`sft`), and **On-Policy Error-Correction DPO pairs** (`dpo_refine` — taking real student outputs produced by `flint chat --batch-jsonl --rep-penalty 1.12` as `rejected` and having the teacher refine them into exact `chosen` answers).

---

## 4. Verified Alignment Results & Anti-Drift Engineering Case Study

All curves and tables below come verbatim from verified `sft/sft_log.tsv`, `dpo/dpo_log.tsv`, and `benchmarks/eval_*.tsv` logs across both **Flint-125M (Loop 1)** and **Flint-320M (Loop 2)** on `kzhy`.

<p align="center">
  <img src="../assets/posttrain_alignment.svg" alt="Figure 7: Post-Training Alignment Comparison — Flint-125M Drift Diagnosis vs. Flint-320M SFT-HQ and Anti-Drift DPO" width="100%"/>
</p>

### 4.1 Closed-Loop Engineering Case Study: Diagnosing `r_w` Drift (`125M`) & Curing It (`320M`)

Rather than hiding early alignment quirks, FlintLM's two-loop execution provides a textbook empirical before-and-after proof:
1. **Loop 1 Diagnosis (`Flint-125M`, `lr = 1.5e-5`, `sft_reg = 0.05`, English-skewed DPO)**:
   - SFT (`600 steps`, `19.14M` asst tok, `3,432 MiB`) reduced val loss `3.5462 → 2.9544`, boosted **ARC-E `+4.60 pp`** (`37.80%`) and **JSON Valid `0% → 20%`**, and taught clean `<|im_end|>` stopping.
   - However, aggressive DPO (`200 steps`, `3,520 MiB`) satisfied the margin mainly by pushing rejected log-likelihood sharply down (`r_l = -3.069`, min `-5.02`) while letting chosen reward drift negative (**`r_w = -0.525`**). Though HellaSwag rose to `33.80%` and C-Eval to `28.06%`, English-skewed preference pairs pulled JSON Valid back to `0%` and caused English list drift on Chinese prompts.
2. **Loop 2 Cure (`Flint-320M`, `sft_320m_hq.jsonl` + `dpo_320m_balanced.jsonl`, `lr = 5e-6`, `sft_reg = 0.25`)**:
   - **High-Density SFT-HQ (`800 steps`, `23.04M` asst tok, `VRAM 7,154 MiB`)**: Train loss dropped **`3.5425 → 2.1879`**, and holdout val loss plummeted **`3.5081 → 2.5023`** (**`-0.452 nats`** better than 125M!). Structured **JSON Valid / Schema Compliance surged from `0% → 100.0% / 100.0%`** (`Field EM = 53.8%`).
   - **1:1 Balanced Anti-Drift DPO (`160 steps`, `VRAM 7,532 MiB`)**: Cutting `lr` `3×` (`5e-6`), strengthening `sft_reg` `5×` (`0.25`), and balancing EN/ZH preference pairs 1:1 (`19,452` pairs) **completely cured negative reward drift**: final **`reward_w = +0.4161`**, `reward_l = -0.7000`, **`reward_margin = +1.1161`** (peak `+2.3636` @ s90), **`reward_acc = 93.75%`** (peak **`100.0%`** @ s90), while keeping **JSON Valid / Schema rock-solid at `100.0% / 100.0%`** (`Field EM = 53.8%`, rising to `61.5%` on W4A16)!

### 4.2 Unedited Real Generation Samples & Honest Capability Boundaries

Excerpted verbatim from `runs/flint_320m/samples/{json_extract,dpo}_samples.txt` and `runs/flint_125m/samples/{base,sft,dpo}_samples.txt`:

| Model & Precision | Prompt | Verbatim Output Excerpt & Observed Behavior | Stop / Speed |
| :--- | :--- | :--- | :---: |
| **Flint-320M DPO (`BF16`)** | *"请提取事件日期和地点，输出 JSON，键为 `"date"` 和 `"location"`。文本：技术峰会定于2026-05-18在杭州国际博览中心举办。"* | **`{"date": "2026-05-18", "location": "杭州国际博览中心"}`** *(exact RFC-8259 JSON, exact date & venue extraction, stops cleanly at `<\|im_end\|>`)* | **`finish=stop`** · `634.3 tok/s` |
| **Flint-320M DPO (`BF16`)** | *"请从下面文本中提取姓名和城市，输出严格 JSON 对象，包含键 `"name"` 和 `"city"`。文本：张伟目前在北京从事芯片研发工作。"* | `{"name": "张伟", "city": "上海"}` *(strict schema + exact name + clean EOS, but swaps city — honest example of 0.275B early-pretrain entity hallucination)* | **`finish=stop`** · `648.3 tok/s` |
| **Flint-320M DPO (`W4A16`)** | *(same event extraction prompt via `flint serve` HTTP SSE)* | Valid UTF-8 streaming JSON with exact date & `<\|im_end\|>` stop, with slight 4-bit entity shift (consistent with same-32K `90%` valid / `61.5%` Field EM). | **`finish=stop`** · `787.3 tok/s` |
| **Flint-125M Base → SFT → DPO (`BF16`)** | *"Explain in 3 concise sentences how a GPU accelerates neural network training."* | **Base** rambles textbook fragments (`finish=length`); **SFT** writes structured paragraphs and stops cleanly (`finish=stop`); **DPO** shifts to preference-favored numbered bullets. | `1,414–1,417 tok/s` |

> **Transparent Engineering Note:** Because Flint-125M (`0.34B` tok) and Flint-320M (`0.275B` tok) were pretrained from scratch on a single shared workstation within a ~2-hour compute budget (30×–130,000× fewer tokens than commercial 2T–36T models), free-form open-domain QA still exhibits factual hallucinations and occasional phrase repetition at greedy `T=0`. What these logs decisively prove is that the **100% pure C++20/CUDA alignment pipeline** learns strict ChatML structure, clean EOS stopping, 100% JSON schema compliance, and positive-`r_w` preference optimization end-to-end.

---

## 5. Exact Reproduction Commands & Troubleshooting

```bash
# 1. Run Flint-320M High-Density SFT-HQ (VRAM 7,154 MiB; swap configs/flint_125m.conf for 3,432 MiB)
./build/flint sft \
    --config configs/flint_320m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_320m/anneal/final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/sft/clean/sft_320m_hq.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/sft" \
    --steps 800 --lr 6e-5 --micro-batch 4 --grad-accum 8 --seq-len 1024

# 2. Run Flint-320M 1:1 Balanced Anti-Drift DPO (VRAM 7,532 MiB, Policy + Frozen Ref in one static arena)
./build/flint dpo \
    --config configs/flint_320m.conf --config configs/vram_16g.conf \
    --init-from "$FLINT_DATA_DIR/runs/flint_320m/sft/sft_final.flint" \
    --tokenizer "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --dataset "$FLINT_DATA_DIR/dpo/clean/dpo_320m_balanced.jsonl" \
    --output-dir "$FLINT_DATA_DIR/runs/flint_320m/dpo" \
    --steps 160 --lr 5e-6 --beta 0.1 --sft-reg 0.25 --micro-batch 2 --grad-accum 8 --seq-len 768
# 3. Pure C++20 teacher distillation (textbook / sft) and On-Policy Error-Correction DPO:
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

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| DPO `reward_w` drops below `-0.5` while margin grows | Learning rate too aggressive or weak NLL anchor | Lower `--lr` to `5e-6` and raise `--sft-reg` to `0.25` (verified on 320M: `r_w: -0.525 → +0.4161`). |
| SFT model never stops generating (`finish=length`) | `<|im_end|>` masked out during target construction | Verify `chat_data.hpp` includes `<|im_end|>` (ID `3`) inside the unmasked assistant span and inference enables `stop_on_im_end = true`. |
| DPO degrades JSON compliance or causes language drift | Preference pairs skewed toward one language or free-form prose | Balance EN/ZH pairs 1:1 (`dpo_320m_balanced.jsonl`) and use `--sft-reg 0.25` to preserve SFT JSON schema fidelity. |

---

**Navigation:** [← Chapter 05: Pretraining Engine](05-pretraining.md) · [Chapter 07: Quantization, CUDA Graph Server & Peer Benchmarks →](07-inference-and-benchmarks.md)
