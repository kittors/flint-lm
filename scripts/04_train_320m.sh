#!/usr/bin/env bash
set -euo pipefail

# Stage 4 (Flagship Loop 2): Pretrain + High-Quality Annealing for Flint-320M Deep-Narrow (<= 14 GiB VRAM)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${FLINT_DATA_DIR:-${ROOT_DIR}/data}"
RUN_DIR="${FLINT_RUN_DIR:-${DATA_DIR}/runs/flint_320m}"
FLINT_BIN="${FLINT_BIN:-${ROOT_DIR}/build/flint}"

TRAIN_FBIN="${DATA_DIR}/tokenized/pretrain_320m_train.fbin"
ANNEAL_FBIN="${DATA_DIR}/tokenized/anneal_hq.fbin"
VAL_EN_FBIN="${DATA_DIR}/tokenized/en_val.fbin"
VAL_ZH_FBIN="${DATA_DIR}/tokenized/zh_val.fbin"

MAX_STEPS="${MAX_STEPS:-4000}"
ANNEAL_STEPS="${ANNEAL_STEPS:-400}"
MICRO_BATCH="${MICRO_BATCH:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
SEQ_LEN="${SEQ_LEN:-2048}"
MILESTONE_INTERVAL="${MILESTONE_INTERVAL:-0}"
AUTO_CKPT_ARGS=(--auto-ckpt)
if [[ -n "${CKPT_EVERY_K:-}" ]]; then
    AUTO_CKPT_ARGS=(--ckpt-every-k "${CKPT_EVERY_K}")
fi

mkdir -p "${RUN_DIR}/pretrain" "${RUN_DIR}/anneal"

RESUME_ARGS=()
if [[ -f "${RUN_DIR}/pretrain/latest.fckpt" && "${FRESH_START:-0}" != "1" ]]; then
    echo "=== [Flint-320M] Resuming from ${RUN_DIR}/pretrain/latest.fckpt ==="
    RESUME_ARGS=(--resume "${RUN_DIR}/pretrain/latest.fckpt")
fi

echo "=== [Flint-320M] Phase 1: Deep-Narrow Pretraining (${MAX_STEPS} steps, B=${MICRO_BATCH}xGA=${GRAD_ACCUM}xT=${SEQ_LEN}) ==="
"${FLINT_BIN}" train \
    --config "${ROOT_DIR}/configs/flint_320m.conf" \
    --config "${ROOT_DIR}/configs/vram_16g.conf" \
    --train-data "${TRAIN_FBIN}" \
    --val-data "${VAL_EN_FBIN}" \
    --val-data-zh "${VAL_ZH_FBIN}" \
    --output-dir "${RUN_DIR}/pretrain" \
    --tsv-log "${RUN_DIR}/pretrain/train_log.tsv" \
    --max-steps "${MAX_STEPS}" \
    --warmup-steps 200 \
    --anneal-steps 400 \
    --lr 4e-4 \
    --min-lr 4e-5 \
    --micro-batch "${MICRO_BATCH}" \
    --grad-accum "${GRAD_ACCUM}" \
    --seq-len "${SEQ_LEN}" \
    --eval-interval 200 \
    --save-interval 500 \
    --milestone-interval "${MILESTONE_INTERVAL}" \
    --log-interval 10 \
    "${AUTO_CKPT_ARGS[@]}" \
    "${RESUME_ARGS[@]}"

if [[ -f "${ANNEAL_FBIN}" ]]; then
    echo "=== [Flint-320M] Phase 2: High-Quality Annealing (${ANNEAL_STEPS} steps) ==="
    "${FLINT_BIN}" train \
        --config "${ROOT_DIR}/configs/flint_320m.conf" \
        --config "${ROOT_DIR}/configs/vram_16g.conf" \
        --init-from "${RUN_DIR}/pretrain/final.flint" \
        --anneal-only \
        --train-data "${ANNEAL_FBIN}" \
        --val-data "${VAL_EN_FBIN}" \
        --val-data-zh "${VAL_ZH_FBIN}" \
        --output-dir "${RUN_DIR}/anneal" \
        --tsv-log "${RUN_DIR}/anneal/anneal_log.tsv" \
        --max-steps "${ANNEAL_STEPS}" \
        --warmup-steps 20 \
        --lr 1e-4 \
        --min-lr 1e-5 \
        --micro-batch "${MICRO_BATCH}" \
        --grad-accum "${GRAD_ACCUM}" \
        --seq-len "${SEQ_LEN}" \
        --eval-interval 100 \
        --save-interval "${ANNEAL_STEPS}" \
        --log-interval 10 \
        "${AUTO_CKPT_ARGS[@]}"
fi
