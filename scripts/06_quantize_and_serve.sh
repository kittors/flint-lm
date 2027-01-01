#!/usr/bin/env bash
set -euo pipefail

# Stage 6: Quantization Export (INT8 Per-Channel & W4A16 Group-128) + HTTP SSE Server Launcher
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${FLINT_DATA_DIR:-${ROOT_DIR}/data}"
FLINT_BIN="${FLINT_BIN:-${ROOT_DIR}/build/flint}"

MODEL_SIZE="${MODEL_SIZE:-125m}"
RUN_DIR="${FLINT_RUN_DIR:-${DATA_DIR}/runs/flint_${MODEL_SIZE}}"
TOK_PATH="${DATA_DIR}/tokenizer/flint_bpe_32k.ftok"
SRC_BF16="${SRC_BF16:-${RUN_DIR}/dpo/dpo_final.flint}"
OUT_DIR="${RUN_DIR}/export"

mkdir -p "${OUT_DIR}"
cp -f "${SRC_BF16}" "${OUT_DIR}/flint_${MODEL_SIZE}_bf16.flint"

echo "=== [Flint-${MODEL_SIZE}] Exporting INT8 Per-Channel ==="
"${FLINT_BIN}" quantize \
    --input "${OUT_DIR}/flint_${MODEL_SIZE}_bf16.flint" \
    --output "${OUT_DIR}/flint_${MODEL_SIZE}_int8.flint" \
    --mode int8

echo "=== [Flint-${MODEL_SIZE}] Exporting W4A16 Group-128 ==="
"${FLINT_BIN}" quantize \
    --input "${OUT_DIR}/flint_${MODEL_SIZE}_bf16.flint" \
    --output "${OUT_DIR}/flint_${MODEL_SIZE}_w4a16.flint" \
    --mode w4a16 \
    --group-size 128

if [[ "${START_SERVER:-0}" == "1" ]]; then
    SERVE_MODEL="${OUT_DIR}/flint_${MODEL_SIZE}_${SERVE_DTYPE:-w4a16}.flint"
    echo "=== Starting Pure C++20 epoll OpenAI HTTP/SSE Server on :${PORT:-8080} ==="
    exec "${FLINT_BIN}" serve \
        --model "${SERVE_MODEL}" \
        --tokenizer "${TOK_PATH}" \
        --host "${HOST:-127.0.0.1}" \
        --port "${PORT:-8080}" \
        --max-batch 8 \
        --kv-blocks 1024
fi
