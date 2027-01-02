#!/usr/bin/env bash
set -euo pipefail

# Stage 5: Supervised Fine-Tuning (Assistant-only mask) + DPO Preference Alignment
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${FLINT_DATA_DIR:-${ROOT_DIR}/data}"
FLINT_BIN="${FLINT_BIN:-${ROOT_DIR}/build/flint}"

MODEL_SIZE="${MODEL_SIZE:-125m}"
MODEL_CONF="${ROOT_DIR}/configs/flint_${MODEL_SIZE}.conf"
RUN_DIR="${FLINT_RUN_DIR:-${DATA_DIR}/runs/flint_${MODEL_SIZE}}"
TOK_PATH="${DATA_DIR}/tokenizer/flint_bpe_32k.ftok"
SFT_JSONL="${SFT_JSONL:-${DATA_DIR}/sft/clean/sft_train.jsonl}"
DPO_JSONL="${DPO_JSONL:-${DATA_DIR}/dpo/clean/dpo_train.jsonl}"

BASE_MODEL="${BASE_MODEL:-${RUN_DIR}/anneal/final.flint}"
if [[ ! -f "${BASE_MODEL}" ]]; then
    BASE_MODEL="${RUN_DIR}/pretrain/final.flint"
fi

mkdir -p "${RUN_DIR}/sft" "${RUN_DIR}/dpo"

echo "=== [Flint-${MODEL_SIZE}] Stage 5A: SFT (Assistant-Only Loss Mask) ==="
"${FLINT_BIN}" sft \
    --config "${MODEL_CONF}" \
    --config "${ROOT_DIR}/configs/vram_16g.conf" \
    --init-from "${BASE_MODEL}" \
    --tokenizer "${TOK_PATH}" \
    --dataset "${SFT_JSONL}" \
    --output-dir "${RUN_DIR}/sft" \
    --tsv-log "${RUN_DIR}/sft/sft_log.tsv" \
    --steps "${SFT_STEPS:-400}" \
    --lr "${SFT_LR:-8e-5}" \
    --micro-batch "${SFT_MB:-4}" \
    --grad-accum "${SFT_GA:-8}" \
    --seq-len "${SFT_SEQ:-1024}" \
    --eval-interval 50 \
    --log-interval 10 \
    --auto-ckpt

echo "=== [Flint-${MODEL_SIZE}] Stage 5B: DPO Preference Alignment ==="
"${FLINT_BIN}" dpo \
    --config "${MODEL_CONF}" \
    --config "${ROOT_DIR}/configs/vram_16g.conf" \
    --init-from "${RUN_DIR}/sft/sft_final.flint" \
    --tokenizer "${TOK_PATH}" \
    --dataset "${DPO_JSONL}" \
    --output-dir "${RUN_DIR}/dpo" \
    --tsv-log "${RUN_DIR}/dpo/dpo_log.tsv" \
    --steps "${DPO_STEPS:-200}" \
    --lr "${DPO_LR:-1.5e-5}" \
    --beta "${DPO_BETA:-0.1}" \
    --sft-reg "${DPO_SFT_REG:-0.05}" \
    --micro-batch "${DPO_MB:-2}" \
    --grad-accum "${DPO_GA:-8}" \
    --seq-len "${DPO_SEQ:-768}" \
    --log-interval 10 \
    --auto-ckpt
