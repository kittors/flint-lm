#!/usr/bin/env bash
set -euo pipefail

# Stage 3 (Smoke & Full-Pipeline Loop 1): Pretrain + Anneal Flint-125M (<= 14 GiB VRAM)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${FLINT_DATA_DIR:-${ROOT_DIR}/data}"
RUN_DIR="${FLINT_RUN_DIR:-${DATA_DIR}/runs/flint_125m}"
FLINT_BIN="${FLINT_BIN:-${ROOT_DIR}/build/flint}"

TRAIN_FBIN="${DATA_DIR}/tokenized/pretrain_125m_train.fbin"
ANNEAL_FBIN="${DATA_DIR}/tokenized/anneal_hq.fbin"
VAL_EN_FBIN="${DATA_DIR}/tokenized/en_val.fbin"
VAL_ZH_FBIN="${DATA_DIR}/tokenized/zh_val.fbin"

MAX_STEPS="${MAX_STEPS:-1200}"
ANNEAL_STEPS="${ANNEAL_STEPS:-200}"
MICRO_BATCH="${MICRO_BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
SEQ_LEN="${SEQ_LEN:-2048}"

mkdir -p "${RUN_DIR}/pretrain" "${RUN_DIR}/anneal"

echo "=== [Flint-125M] Phase 1: Pretraining (${MAX_STEPS} steps, B=${MICRO_BATCH}xGA=${GRAD_ACCUM}xT=${SEQ_LEN}) ==="
"${FLINT_BIN}" train \
    --config "${ROOT_DIR}/configs/flint_125m.conf" \
    --config "${ROOT_DIR}/configs/vram_16g.conf" \
    --train-data "${TRAIN_FBIN}" \
    --val-data "${VAL_EN_FBIN}" \
    --val-data-zh "${VAL_ZH_FBIN}" \
    --output-dir "${RUN_DIR}/pretrain" \
    --tsv-log "${RUN_DIR}/pretrain/train_log.tsv" \
    --max-steps "${MAX_STEPS}" \
    --warmup-steps "$((MAX_STEPS / 12))" \
    --anneal-steps "$((MAX_STEPS / 10))" \
    --micro-batch "${MICRO_BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --seq-len "${SEQ_LEN}" \
    --eval-interval 100 \
    --save-interval 300 \
    --log-interval 10

if [[ -f "${ANNEAL_FBIN}" ]]; then
    echo "=== [Flint-125M] Phase 2: High-Quality Annealing (${ANNEAL_STEPS} steps) ==="
    "${FLINT_BIN}" train \
        --config "${ROOT_DIR}/configs/flint_125m.conf" \
        --config "${ROOT_DIR}/configs/vram_16g.conf" \
        --init-from "${RUN_DIR}/pretrain/final.flint" \
        --anneal-only \
        --train-data "${ANNEAL_FBIN}" \
        --val-data "${VAL_EN_FBIN}" \
        --val-data-zh "${VAL_ZH_FBIN}" \
        --output-dir "${RUN_DIR}/anneal" \
        --tsv-log "${RUN_DIR}/anneal/anneal_log.tsv" \
        --max-steps "${ANNEAL_STEPS}" \
        --warmup-steps 10 \
        --lr 1.5e-4 \
        --min-lr 1.5e-5 \
        --micro-batch "${MICRO_BATCH}" \
        --grad-accum "${GRAD_ACCUM}" \
        --seq-len "${SEQ_LEN}" \
        --eval-interval 50 \
        --save-interval "${ANNEAL_STEPS}" \
        --log-interval 10
fi
