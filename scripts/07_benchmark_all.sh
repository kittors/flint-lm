#!/usr/bin/env bash
set -euo pipefail

# Stage 7: Full Quality & Throughput Benchmark Suite (PPL, HellaSwag, PIQA, ARC-E, C-Eval, JSON Schema, TTFT & Decode tok/s)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${FLINT_DATA_DIR:-${ROOT_DIR}/data}"
FLINT_BIN="${FLINT_BIN:-${ROOT_DIR}/build/flint}"

MODEL_SIZE="${MODEL_SIZE:-125m}"
RUN_DIR="${FLINT_RUN_DIR:-${DATA_DIR}/runs/flint_${MODEL_SIZE}}"
EXPORT_DIR="${RUN_DIR}/export"
BENCH_DIR="${RUN_DIR}/benchmarks"
TOK_PATH="${DATA_DIR}/tokenizer/flint_bpe_32k.ftok"
EVAL_DIR="${DATA_DIR}/eval/clean"

mkdir -p "${BENCH_DIR}"

BF16_MODEL="${EXPORT_DIR}/flint_${MODEL_SIZE}_bf16.flint"
INT8_MODEL="${EXPORT_DIR}/flint_${MODEL_SIZE}_int8.flint"
W4A16_MODEL="${EXPORT_DIR}/flint_${MODEL_SIZE}_w4a16.flint"

echo "=== [1/3] Quality Evaluation (BF16): PPL + HellaSwag + PIQA + ARC-Easy + C-Eval + JSON Schema ==="
EVAL_ARGS=(
    --model "${BF16_MODEL}"
    --tokenizer "${TOK_PATH}"
    --seq-len 1024
    --max-samples "${MAX_SAMPLES:-500}"
    --json-eval
    --tsv-out "${BENCH_DIR}/eval_bf16.tsv"
)
[[ -f "${DATA_DIR}/tokenized/en_val.fbin" ]] && EVAL_ARGS+=(--ppl-fbin "${DATA_DIR}/tokenized/en_val.fbin")
[[ -f "${EVAL_DIR}/wikitext2_test.txt" ]]    && EVAL_ARGS+=(--ppl-text "${EVAL_DIR}/wikitext2_test.txt")
[[ -f "${EVAL_DIR}/hellaswag_val.jsonl" ]]   && EVAL_ARGS+=(--hellaswag "${EVAL_DIR}/hellaswag_val.jsonl")
[[ -f "${EVAL_DIR}/piqa_dev.jsonl" ]]        && EVAL_ARGS+=(--piqa "${EVAL_DIR}/piqa_dev.jsonl")
[[ -f "${EVAL_DIR}/arc_easy_test.jsonl" ]]   && EVAL_ARGS+=(--arc-easy "${EVAL_DIR}/arc_easy_test.jsonl")
[[ -f "${EVAL_DIR}/ceval_val.jsonl" ]]       && EVAL_ARGS+=(--ceval "${EVAL_DIR}/ceval_val.jsonl")

"${FLINT_BIN}" eval "${EVAL_ARGS[@]}"

if [[ -f "${DATA_DIR}/tokenized/zh_val.fbin" ]]; then
    echo "=== [1b] Chinese Validation PPL (BF16) ==="
    "${FLINT_BIN}" eval \
        --model "${BF16_MODEL}" \
        --ppl-fbin "${DATA_DIR}/tokenized/zh_val.fbin" \
        --seq-len 1024 \
        --tsv-out "${BENCH_DIR}/eval_zh_ppl.tsv"
fi

echo "=== [2/3] Quantization PPL Preservation Check (INT8 & W4A16) ==="
for dtype in int8 w4a16; do
    qmodel="${EXPORT_DIR}/flint_${MODEL_SIZE}_${dtype}.flint"
    if [[ -f "${qmodel}" && -f "${DATA_DIR}/tokenized/en_val.fbin" ]]; then
        "${FLINT_BIN}" eval \
            --model "${qmodel}" \
            --tokenizer "${TOK_PATH}" \
            --ppl-fbin "${DATA_DIR}/tokenized/en_val.fbin" \
            --json-eval \
            --tsv-out "${BENCH_DIR}/eval_${dtype}.tsv"
    fi
done

echo "=== [3/3] Inference Throughput & Latency Benchmarks (BF16 vs INT8 vs W4A16, Graph OFF vs ON, B=1/4/8) ==="
for dtype in bf16 int8 w4a16; do
    mpath="${EXPORT_DIR}/flint_${MODEL_SIZE}_${dtype}.flint"
    if [[ -f "${mpath}" ]]; then
        echo "--- Benchmarking ${mpath} ---"
        "${FLINT_BIN}" bench \
            --model "${mpath}" \
            --prompt-lens 128,512,1024 \
            --batches 1,4,8 \
            --decode-steps 128 \
            --compare-graph \
            --tsv-out "${BENCH_DIR}/bench_${dtype}.tsv"
    fi
done
