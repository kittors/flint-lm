#!/usr/bin/env bash
# ==============================================================================
# FlintLM Stage 1: Reproducible Open-Source Corpus Fetcher (Zero Python!)
#
# Downloads 100% public, non-gated, license-clear English/Chinese/Code pretrain
# corpora, bilingual SFT/DPO alignment datasets, and standard eval benchmarks.
#
# Usage:
#   ./scripts/01_fetch_data.sh --preset 125m --data-dir /path/to/flint-lm-data
#   ./scripts/01_fetch_data.sh --preset 320m --data-dir /path/to/flint-lm-data
#   ./scripts/01_fetch_data.sh --preset 320m-full --data-dir /path/to/flint-lm-data
#
# Environment:
#   HF_ENDPOINT : Defaults to https://huggingface.co (set https://hf-mirror.com
#                 for Mainland China acceleration; auto-fallback supported).
#   JOBS        : Parallel download workers (default: 6).
# ==============================================================================
set -euo pipefail

PRESET="125m"
DATA_DIR="${FLINT_DATA_DIR:-./data/corpus}"
JOBS="${JOBS:-6}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)   PRESET="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --jobs)     JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

# Auto-detect reachable HuggingFace endpoint unless explicitly specified
if [[ -z "${HF_ENDPOINT:-}" ]]; then
  if curl -sSfI --connect-timeout 4 --max-time 6 "https://huggingface.co/" >/dev/null 2>&1; then
    HF_ENDPOINT="https://huggingface.co"
  else
    echo "[INFO] huggingface.co unreachable; falling back to https://hf-mirror.com"
    HF_ENDPOINT="https://hf-mirror.com"
  fi
fi
export HF_ENDPOINT

mkdir -p "$DATA_DIR/raw"/{en_cosmopedia,en_fineweb_edu,en_wiki,en_val_c4,zh_fineweb_edu,zh_fineweb_edu_val,zh_wiki,zh_skypile,code_parrot} \
         "$DATA_DIR/sft/raw" "$DATA_DIR/dpo/raw" "$DATA_DIR/eval/raw/ceval" \
         "$DATA_DIR"/{clean,tokenized,tokenizer,manifests,distill}

dl() {
  local url="$1"
  local out="$2"
  if [[ -s "$out" ]]; then
    return 0
  fi
  local tmp="${out}.part"
  curl -fL --retry 5 --retry-delay 2 --connect-timeout 15 --max-time 1800 \
       -sS -o "$tmp" "$url" && mv "$tmp" "$out"
  echo "[OK] $(basename "$out") ($(wc -c < "$out" | tr -d ' ') B)"
}
export -f dl

echo "=================================================================="
echo " FlintLM Open-Source Data Fetcher"
echo " Preset      : $PRESET"
echo " Data Dir    : $DATA_DIR"
echo " HF Endpoint : $HF_ENDPOINT"
echo " Jobs        : $JOBS"
echo "=================================================================="

echo "=== [1/6] Public Evaluation Benchmarks ==="
dl "$HF_ENDPOINT/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" \
   "$DATA_DIR/eval/raw/wikitext-2-raw-v1.zip" &
dl "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip" \
   "$DATA_DIR/eval/raw/physicaliqa-train-dev.zip" &
dl "$HF_ENDPOINT/datasets/Rowan/hellaswag/resolve/main/data/validation-00000-of-00001.parquet" \
   "$DATA_DIR/eval/raw/hellaswag_val.parquet" &
dl "$HF_ENDPOINT/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet" \
   "$DATA_DIR/eval/raw/arc_easy_test.parquet" &
dl "$HF_ENDPOINT/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet" \
   "$DATA_DIR/eval/raw/arc_challenge_test.parquet" &
for subj in computer_network operating_system computer_architecture college_physics \
            high_school_history high_school_chinese middle_school_biology \
            middle_school_geography law logic; do
  dl "$HF_ENDPOINT/datasets/ceval/ceval-exam/resolve/main/${subj}/val-00000-of-00001.parquet" \
     "$DATA_DIR/eval/raw/ceval/${subj}_val.parquet" &
done
wait

echo "=== [2/6] Bilingual DPO Preference Datasets (Apache-2.0) ==="
dl "$HF_ENDPOINT/datasets/llamafactory/DPO-En-Zh-20k/resolve/main/dpo_en.json" \
   "$DATA_DIR/dpo/raw/dpo_en.json" &
dl "$HF_ENDPOINT/datasets/llamafactory/DPO-En-Zh-20k/resolve/main/dpo_zh.json" \
   "$DATA_DIR/dpo/raw/dpo_zh.json" &
dl "$HF_ENDPOINT/datasets/Intel/orca_dpo_pairs/resolve/main/orca_rlhf.jsonl" \
   "$DATA_DIR/dpo/raw/orca_rlhf.jsonl" &
wait

echo "=== [3/6] Bilingual SFT & JSON-Mode Instruction Datasets ==="
dl "$HF_ENDPOINT/datasets/m-a-p/COIG-CQIA/resolve/main/COIG-CQIA-full.jsonl" \
   "$DATA_DIR/sft/raw/COIG-CQIA-full.jsonl" &
dl "$HF_ENDPOINT/datasets/NousResearch/hermes-function-calling-v1/resolve/main/json-mode-singleturn.json" \
   "$DATA_DIR/sft/raw/hermes_json_single.json" &
dl "$HF_ENDPOINT/datasets/NousResearch/hermes-function-calling-v1/resolve/main/json-mode-agentic.json" \
   "$DATA_DIR/sft/raw/hermes_json_agentic.json" &
dl "$HF_ENDPOINT/datasets/NousResearch/hermes-function-calling-v1/resolve/main/func-calling-singleturn.json" \
   "$DATA_DIR/sft/raw/hermes_func_single.json" &
dl "$HF_ENDPOINT/datasets/Open-Orca/SlimOrca/resolve/main/oo-labeled_correct.gpt4.sharegpt.jsonl" \
   "$DATA_DIR/sft/raw/slimorca.jsonl" &
wait

echo "=== [4/6] Holdout Validation Shards (Zero-Leakage En + Zh) ==="
dl "$HF_ENDPOINT/datasets/allenai/c4/resolve/main/en/c4-validation.00000-of-00008.json.gz" \
   "$DATA_DIR/raw/en_val_c4/c4-val-00000.json.gz" &
seq 995 999 | xargs -P 5 -I {} bash -c \
  "i=\$(printf '%06d' {}); dl \"$HF_ENDPOINT/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/\${i}.parquet\" \"$DATA_DIR/raw/zh_fineweb_edu_val/\${i}.parquet\""
wait

echo "=== [5/6] Pretraining Wave 1 (Flint-125M: Cosmopedia-v2 + Zh-Edu 0..59 + CodeParrot 1) ==="
dl "$HF_ENDPOINT/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-00000-of-00104.parquet" \
   "$DATA_DIR/raw/en_cosmopedia/train-00000.parquet" &
dl "$HF_ENDPOINT/datasets/codeparrot/codeparrot-clean/resolve/main/file-000000000001.json.gz" \
   "$DATA_DIR/raw/code_parrot/file-000000000001.json.gz" &
seq 0 59 | xargs -P "$JOBS" -I {} bash -c \
  "i=\$(printf '%06d' {}); dl \"$HF_ENDPOINT/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/\${i}.parquet\" \"$DATA_DIR/raw/zh_fineweb_edu/\${i}.parquet\""
wait

if [[ "$PRESET" == "320m" || "$PRESET" == "320m-full" || "$PRESET" == "all" ]]; then
  echo "=== [6/6] Pretraining Wave 2 (Flint-320M: FineWeb-Edu 10BT + Zh-Edu 60..299 + SkyPile + CodeParrot 2..3) ==="
  dl "$HF_ENDPOINT/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet" \
     "$DATA_DIR/raw/en_fineweb_edu/000_00000.parquet" &
  dl "$HF_ENDPOINT/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/001_00000.parquet" \
     "$DATA_DIR/raw/en_fineweb_edu/001_00000.parquet" &
  dl "$HF_ENDPOINT/datasets/Skywork/SkyPile-150B/resolve/main/data/2020-40_zh_head_0000.jsonl" \
     "$DATA_DIR/raw/zh_skypile/2020-40_zh_head_0000.jsonl" &
  dl "$HF_ENDPOINT/datasets/codeparrot/codeparrot-clean/resolve/main/file-000000000002.json.gz" \
     "$DATA_DIR/raw/code_parrot/file-000000000002.json.gz" &
  dl "$HF_ENDPOINT/datasets/codeparrot/codeparrot-clean/resolve/main/file-000000000003.json.gz" \
     "$DATA_DIR/raw/code_parrot/file-000000000003.json.gz" &
  seq 60 299 | xargs -P "$JOBS" -I {} bash -c \
    "i=\$(printf '%06d' {}); dl \"$HF_ENDPOINT/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/\${i}.parquet\" \"$DATA_DIR/raw/zh_fineweb_edu/\${i}.parquet\"" &

  echo "=== [6b/6] High-Density 320M Bilingual SFT & Code/JSON Datasets ==="
  dl "$HF_ENDPOINT/datasets/ChristianAzinn/json-training/resolve/main/json-training.json" \
     "$DATA_DIR/sft/raw/json_training_1.json" &
  dl "$HF_ENDPOINT/datasets/ChristianAzinn/json-training/resolve/main/json-training-2.json" \
     "$DATA_DIR/sft/raw/json_training_2.json" &
  dl "$HF_ENDPOINT/datasets/zjunlp/InstructIE/resolve/main/train_zh.json" \
     "$DATA_DIR/sft/raw/instructie_zh.json" &
  dl "$HF_ENDPOINT/datasets/zjunlp/InstructIE/resolve/main/train_en.json" \
     "$DATA_DIR/sft/raw/instructie_en.json" &
  dl "$HF_ENDPOINT/datasets/YeungNLP/firefly-train-1.1M/resolve/main/firefly-train-1.1M.jsonl" \
     "$DATA_DIR/sft/raw/firefly_1.1m.jsonl" &
  dl "$HF_ENDPOINT/datasets/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json" \
     "$DATA_DIR/sft/raw/code_alpaca_20k.json" &
  dl "$HF_ENDPOINT/datasets/iamtarun/python_code_instructions_18k_alpaca/resolve/main/data/train-00000-of-00001-8b6e212f3e1ece96.parquet" \
     "$DATA_DIR/sft/raw/python_code_18k.parquet" &
  wait
fi

if [[ "$PRESET" == "320m-full" || "$PRESET" == "all" ]]; then
  echo "=== [7/7] Pretraining Wave 3 (Chinchilla 7.5B+ Full Pool: Wikipedia ZH/EN + FineWeb-Edu 002..003 + Cosmopedia 1..2 + Zh-Edu 300..699 + CodeParrot 4..5) ==="
  for i in 0 1 2 3 4 5; do
    dl "$HF_ENDPOINT/datasets/wikimedia/wikipedia/resolve/main/20231101.zh/train-0000${i}-of-00006.parquet" \
       "$DATA_DIR/raw/zh_wiki/train-0000${i}.parquet" &
  done
  for i in 0 1 2; do
    dl "$HF_ENDPOINT/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-0000${i}-of-00041.parquet" \
       "$DATA_DIR/raw/en_wiki/train-0000${i}.parquet" &
  done
  wait
  dl "$HF_ENDPOINT/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/002_00000.parquet" \
     "$DATA_DIR/raw/en_fineweb_edu/002_00000.parquet" &
  dl "$HF_ENDPOINT/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/003_00000.parquet" \
     "$DATA_DIR/raw/en_fineweb_edu/003_00000.parquet" &
  dl "$HF_ENDPOINT/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-00001-of-00104.parquet" \
     "$DATA_DIR/raw/en_cosmopedia/train-00001.parquet" &
  dl "$HF_ENDPOINT/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-00002-of-00104.parquet" \
     "$DATA_DIR/raw/en_cosmopedia/train-00002.parquet" &
  dl "$HF_ENDPOINT/datasets/codeparrot/codeparrot-clean/resolve/main/file-000000000004.json.gz" \
     "$DATA_DIR/raw/code_parrot/file-000000000004.json.gz" &
  dl "$HF_ENDPOINT/datasets/codeparrot/codeparrot-clean/resolve/main/file-000000000005.json.gz" \
     "$DATA_DIR/raw/code_parrot/file-000000000005.json.gz" &
  seq 300 699 | xargs -P "$JOBS" -I {} bash -c \
    "i=\$(printf '%06d' {}); dl \"$HF_ENDPOINT/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/\${i}.parquet\" \"$DATA_DIR/raw/zh_fineweb_edu/\${i}.parquet\"" &
  wait
fi

echo "=== Fetch Complete ($PRESET) ==="
du -sh "$DATA_DIR/raw"/* "$DATA_DIR/sft/raw" "$DATA_DIR/dpo/raw" "$DATA_DIR/eval/raw" 2>/dev/null || true
