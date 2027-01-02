#!/usr/bin/env bash
# ==============================================================================
# FlintLM Stage 2: 100% Pure C++20 Multi-Core Corpus Pipeline & 32K BPE Builder
#
# Zero Python runtime dependencies! Runs native C++20 Parquet/JSONL/GZIP/ZIP
# readers, 24-core heuristic cleaner, 128-bit exact + 64-bit SimHash dedup,
# 13-gram benchmark decontamination, deterministic mixer, 32768-vocab BPE
# trainer, and mmap-verified .fbin shard packer.
#
# Usage:
#   ./scripts/02_prepare_corpus.sh --preset 125m --data-dir /path/to/flint-lm-data
#   ./scripts/02_prepare_corpus.sh --preset 320m --data-dir /path/to/flint-lm-data
#   ./scripts/02_prepare_corpus.sh --preset 320m-full --data-dir /path/to/flint-lm-data \
#       [--distilled-sft /path/to/distill_sft.jsonl] \
#       [--distilled-textbook /path/to/distill_textbook.jsonl]
# ==============================================================================
set -euo pipefail

PRESET="125m"
DATA_DIR="${FLINT_DATA_DIR:-./data/corpus}"
FLINT_BIN="${FLINT_BIN:-./build/flint}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
SEED="${SEED:-42}"
DISTILLED_SFT=""
DISTILLED_TEXTBOOK=""
DISTILLED_REPEAT="${DISTILLED_REPEAT:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)             PRESET="$2"; shift 2 ;;
    --data-dir)           DATA_DIR="$2"; shift 2 ;;
    --flint)              FLINT_BIN="$2"; shift 2 ;;
    --threads)            THREADS="$2"; shift 2 ;;
    --seed)               SEED="$2"; shift 2 ;;
    --distilled-sft)      DISTILLED_SFT="$2"; shift 2 ;;
    --distilled-textbook) DISTILLED_TEXTBOOK="$2"; shift 2 ;;
    --distilled-repeat)   DISTILLED_REPEAT="$2"; shift 2 ;;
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

if [[ ! -x "$FLINT_BIN" ]]; then
  echo "[INFO] Building $FLINT_BIN..."
  make -j"$THREADS" flint
fi

mkdir -p "$DATA_DIR"/{clean,tokenized,tokenizer,sft/clean,dpo/clean,eval/clean,manifests}
CLEAN_REPORT="$DATA_DIR/manifests/clean_${PRESET}.tsv"
rm -f "$CLEAN_REPORT"

echo "=================================================================="
echo " FlintLM Pure C++20 Corpus & Tokenizer Pipeline"
echo " Preset  : $PRESET | Threads : $THREADS | Seed : $SEED"
echo " Binary  : $FLINT_BIN"
echo " DataDir : $DATA_DIR"
echo "=================================================================="

echo "=== [1/7] Standardize Public Evaluation Benchmarks (Pure C++20) ==="
"$FLINT_BIN" data prepare-eval \
  --raw-dir "$DATA_DIR/eval/raw" \
  --out-dir "$DATA_DIR/eval/clean"

echo "=== [2/7] Standardize Bilingual SFT & DPO Alignment Datasets ==="
"$FLINT_BIN" data prepare-sft \
  --input "$DATA_DIR/sft/raw/slimorca.jsonl" \
  --output "$DATA_DIR/sft/clean/_slimorca_60k.jsonl" \
  --max-records 60000 --seed "$SEED"

"$FLINT_BIN" data prepare-sft \
  --input "$DATA_DIR/sft/raw/COIG-CQIA-full.jsonl" \
  --input "$DATA_DIR/sft/raw/hermes_json_single.json" \
  --input "$DATA_DIR/sft/raw/hermes_json_agentic.json" \
  --input "$DATA_DIR/sft/raw/hermes_func_single.json" \
  --input "$DATA_DIR/sft/clean/_slimorca_60k.jsonl" \
  --output "$DATA_DIR/sft/clean/sft_train.jsonl" \
  --seed "$SEED"
rm -f "$DATA_DIR/sft/clean/_slimorca_60k.jsonl"

"$FLINT_BIN" data prepare-dpo \
  --input "$DATA_DIR/dpo/raw/dpo_en.json" \
  --input "$DATA_DIR/dpo/raw/dpo_zh.json" \
  --input "$DATA_DIR/dpo/raw/orca_rlhf.jsonl" \
  --output "$DATA_DIR/dpo/clean/dpo_train.jsonl" \
  --seed "$SEED"

if [[ "$PRESET" == "320m" || "$PRESET" == "320m-full" || "$PRESET" == "all" ]]; then
  echo "=== [2b/7] Build Balanced SFT-v2 (~11% Flat JSON + Code + ZH Summary/QA) & 1:1 Balanced DPO ==="
  SFT_V2_ARGS=(
    --coig "$DATA_DIR/sft/raw/COIG-CQIA-full.jsonl"
    --slimorca "$DATA_DIR/sft/raw/slimorca.jsonl"
    --max-coig 28000 --max-firefly-zh 20000 --max-code 11000
    --max-slimorca 17000 --max-firefly-json 2000
    --max-instructie-zh 4200 --max-instructie-en 3300
    --seed "$SEED"
    --output "$DATA_DIR/sft/clean/sft_320m_v2_open.jsonl"
  )
  [[ -s "$DATA_DIR/sft/raw/firefly_1.1m.jsonl" ]]       && SFT_V2_ARGS+=(--firefly "$DATA_DIR/sft/raw/firefly_1.1m.jsonl")
  [[ -s "$DATA_DIR/sft/raw/code_alpaca_20k.json" ]]     && SFT_V2_ARGS+=(--code-alpaca "$DATA_DIR/sft/raw/code_alpaca_20k.json")
  [[ -s "$DATA_DIR/sft/raw/python_code_18k.parquet" ]]  && SFT_V2_ARGS+=(--python-code-pq "$DATA_DIR/sft/raw/python_code_18k.parquet")
  [[ -s "$DATA_DIR/sft/raw/instructie_zh.json" ]]       && SFT_V2_ARGS+=(--instructie-zh "$DATA_DIR/sft/raw/instructie_zh.json")
  [[ -s "$DATA_DIR/sft/raw/instructie_en.json" ]]       && SFT_V2_ARGS+=(--instructie-en "$DATA_DIR/sft/raw/instructie_en.json")
  "$FLINT_BIN" data prepare-sft-v2 "${SFT_V2_ARGS[@]}"

  if [[ -n "$DISTILLED_SFT" && -s "$DISTILLED_SFT" ]]; then
    SFT_V2_DIST_ARGS=(
      --coig "$DATA_DIR/sft/raw/COIG-CQIA-full.jsonl"
      --slimorca "$DATA_DIR/sft/raw/slimorca.jsonl"
      --distilled "$DISTILLED_SFT"
      --distilled-repeat "$DISTILLED_REPEAT"
      --max-coig 28000 --max-firefly-zh 20000 --max-code 11000
      --max-slimorca 17000 --max-firefly-json 2000
      --max-instructie-zh 4200 --max-instructie-en 3300
      --seed "$SEED"
      --output "$DATA_DIR/sft/clean/sft_320m_v2_distilled.jsonl"
    )
    [[ -s "$DATA_DIR/sft/raw/firefly_1.1m.jsonl" ]]      && SFT_V2_DIST_ARGS+=(--firefly "$DATA_DIR/sft/raw/firefly_1.1m.jsonl")
    [[ -s "$DATA_DIR/sft/raw/code_alpaca_20k.json" ]]    && SFT_V2_DIST_ARGS+=(--code-alpaca "$DATA_DIR/sft/raw/code_alpaca_20k.json")
    [[ -s "$DATA_DIR/sft/raw/python_code_18k.parquet" ]] && SFT_V2_DIST_ARGS+=(--python-code-pq "$DATA_DIR/sft/raw/python_code_18k.parquet")
    [[ -s "$DATA_DIR/sft/raw/instructie_zh.json" ]]      && SFT_V2_DIST_ARGS+=(--instructie-zh "$DATA_DIR/sft/raw/instructie_zh.json")
    [[ -s "$DATA_DIR/sft/raw/instructie_en.json" ]]      && SFT_V2_DIST_ARGS+=(--instructie-en "$DATA_DIR/sft/raw/instructie_en.json")
    "$FLINT_BIN" data prepare-sft-v2 "${SFT_V2_DIST_ARGS[@]}"
  fi

  "$FLINT_BIN" data prepare-dpo-balanced \
    --zh "$DATA_DIR/dpo/raw/dpo_zh.json" \
    --en "$DATA_DIR/dpo/raw/dpo_en.json" \
    --en "$DATA_DIR/dpo/raw/orca_rlhf.jsonl" \
    --seed "$SEED" \
    --output "$DATA_DIR/dpo/clean/dpo_320m_balanced.jsonl"
fi

echo "=== [3/7] Multi-Core Heuristic Cleaning & PII Redaction ==="
"$FLINT_BIN" data clean --source en_cosmopedia --lang en --field text --threads "$THREADS" \
  --input "$DATA_DIR/raw/en_cosmopedia" \
  --output "$DATA_DIR/clean/en_cosmopedia.fdoc" \
  --report "$CLEAN_REPORT"

"$FLINT_BIN" data clean --source zh_fineweb_edu --lang zh --field text --threads "$THREADS" \
  --input "$DATA_DIR/raw/zh_fineweb_edu" \
  --output "$DATA_DIR/clean/zh_fineweb_edu.fdoc" \
  --report "$CLEAN_REPORT"

"$FLINT_BIN" data clean --source code_parrot --lang code --field content --threads "$THREADS" \
  --input "$DATA_DIR/raw/code_parrot" \
  --output "$DATA_DIR/clean/code_parrot.fdoc" \
  --report "$CLEAN_REPORT"

"$FLINT_BIN" data clean --source zh_val_holdout --lang zh --field text --threads "$THREADS" \
  --input "$DATA_DIR/raw/zh_fineweb_edu_val" \
  --output "$DATA_DIR/clean/zh_val_clean.fdoc" \
  --report "$CLEAN_REPORT"

if [[ -d "$DATA_DIR/raw/en_val_c4" && -n "$(ls -A "$DATA_DIR/raw/en_val_c4" 2>/dev/null)" ]]; then
  "$FLINT_BIN" data clean --source en_val_holdout --lang en --field text --threads "$THREADS" \
    --max-output-bytes 67108864 \
    --input "$DATA_DIR/raw/en_val_c4" \
    --output "$DATA_DIR/clean/en_val_clean.fdoc" \
    --report "$CLEAN_REPORT"
fi

if [[ "$PRESET" == "320m" || "$PRESET" == "320m-full" || "$PRESET" == "all" ]]; then
  "$FLINT_BIN" data clean --source en_fineweb_edu --lang en --field text --threads "$THREADS" \
    --input "$DATA_DIR/raw/en_fineweb_edu" \
    --output "$DATA_DIR/clean/en_fineweb_edu.fdoc" \
    --report "$CLEAN_REPORT"

  if [[ -d "$DATA_DIR/raw/zh_skypile" && -n "$(ls -A "$DATA_DIR/raw/zh_skypile" 2>/dev/null)" ]]; then
    "$FLINT_BIN" data clean --source zh_skypile --lang zh --field text --threads "$THREADS" \
      --input "$DATA_DIR/raw/zh_skypile" \
      --output "$DATA_DIR/clean/zh_skypile.fdoc" \
      --report "$CLEAN_REPORT"
  fi
  if [[ -d "$DATA_DIR/raw/zh_wiki" && -n "$(ls -A "$DATA_DIR/raw/zh_wiki" 2>/dev/null)" ]]; then
    "$FLINT_BIN" data clean --source zh_wiki --lang zh --field text --threads "$THREADS" \
      --input "$DATA_DIR/raw/zh_wiki" \
      --output "$DATA_DIR/clean/zh_wiki.fdoc" \
      --report "$CLEAN_REPORT"
  fi
  if [[ -d "$DATA_DIR/raw/en_wiki" && -n "$(ls -A "$DATA_DIR/raw/en_wiki" 2>/dev/null)" ]]; then
    "$FLINT_BIN" data clean --source en_wiki --lang en --field text --threads "$THREADS" \
      --input "$DATA_DIR/raw/en_wiki" \
      --output "$DATA_DIR/clean/en_wiki.fdoc" \
      --report "$CLEAN_REPORT"
  fi
fi

echo "=== [4/7] Two-Stage Dedup (128-bit Exact + 64-bit SimHash) & 13-gram Decontamination ==="
"$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
  --input "$DATA_DIR/clean/en_cosmopedia.fdoc" \
  --output "$DATA_DIR/clean/en_cosmopedia.dedup.fdoc" \
  --report "$DATA_DIR/manifests/dedup_en_cosmopedia.tsv"

"$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
  --input "$DATA_DIR/clean/zh_fineweb_edu.fdoc" \
  --output "$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc" \
  --report "$DATA_DIR/manifests/dedup_zh_fineweb_edu.tsv"

"$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
  --input "$DATA_DIR/clean/code_parrot.fdoc" \
  --output "$DATA_DIR/clean/code_parrot.dedup.fdoc" \
  --report "$DATA_DIR/manifests/dedup_code_parrot.tsv"

if [[ "$PRESET" == "320m" || "$PRESET" == "320m-full" || "$PRESET" == "all" ]]; then
  "$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
    --input "$DATA_DIR/clean/en_fineweb_edu.fdoc" \
    --output "$DATA_DIR/clean/en_fineweb_edu.dedup.fdoc" \
    --report "$DATA_DIR/manifests/dedup_en_fineweb_edu.tsv"

  if [[ -s "$DATA_DIR/clean/zh_skypile.fdoc" ]]; then
    "$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
      --input "$DATA_DIR/clean/zh_skypile.fdoc" \
      --output "$DATA_DIR/clean/zh_skypile.dedup.fdoc" \
      --report "$DATA_DIR/manifests/dedup_zh_skypile.tsv"
  fi
  if [[ -s "$DATA_DIR/clean/zh_wiki.fdoc" ]]; then
    "$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
      --input "$DATA_DIR/clean/zh_wiki.fdoc" \
      --output "$DATA_DIR/clean/zh_wiki.dedup.fdoc" \
      --report "$DATA_DIR/manifests/dedup_zh_wiki.tsv"
  fi
  if [[ -s "$DATA_DIR/clean/en_wiki.fdoc" ]]; then
    "$FLINT_BIN" data dedup --threads "$THREADS" --eval-decontam "$DATA_DIR/eval/clean" \
      --input "$DATA_DIR/clean/en_wiki.fdoc" \
      --output "$DATA_DIR/clean/en_wiki.dedup.fdoc" \
      --report "$DATA_DIR/manifests/dedup_en_wiki.tsv"
  fi
fi

echo "=== [5/7] Train 32,768-Vocab Bilingual Byte-Level BPE Tokenizer ==="
TOK_MODEL="$DATA_DIR/tokenizer/flint_bpe_32k.ftok"
if [[ ! -s "$TOK_MODEL" ]]; then
  "$FLINT_BIN" data mix --seed "$SEED" --target-bytes 629145600 \
    --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.45" \
    --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.45" \
    --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.10" \
    --output "$DATA_DIR/clean/bpe_train_mix.fdoc"

  "$FLINT_BIN" tokenizer train --vocab-size 32768 --threads "$THREADS" \
    --input "$DATA_DIR/clean/bpe_train_mix.fdoc" \
    --output "$TOK_MODEL"
fi
"$FLINT_BIN" tokenizer inspect --model "$TOK_MODEL" --bench "$DATA_DIR/clean/zh_val_clean.fdoc" --threads "$THREADS"

echo "=== [6/7] Deterministic Domain Mixing & Multi-Core .fbin Packing ==="
if [[ "$PRESET" == "125m" ]]; then
  "$FLINT_BIN" data mix --seed "$SEED" \
    --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.45" \
    --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.42" \
    --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.13" \
    --output "$DATA_DIR/clean/pretrain_125m_mix.fdoc"

  "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
    --input "$DATA_DIR/clean/pretrain_125m_mix.fdoc" \
    --output "$DATA_DIR/tokenized/pretrain_125m_train.fbin"
elif [[ "$PRESET" == "320m-full" || "$PRESET" == "all" ]]; then
  MIX_FULL_ARGS=(
    --source "en_fineweb_edu:$DATA_DIR/clean/en_fineweb_edu.dedup.fdoc:0.32"
    --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.11"
    --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.30"
    --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.13"
  )
  [[ -s "$DATA_DIR/clean/en_wiki.dedup.fdoc" ]]    && MIX_FULL_ARGS+=(--source "en_wiki:$DATA_DIR/clean/en_wiki.dedup.fdoc:0.05")
  [[ -s "$DATA_DIR/clean/zh_wiki.dedup.fdoc" ]]    && MIX_FULL_ARGS+=(--source "zh_wiki:$DATA_DIR/clean/zh_wiki.dedup.fdoc:0.06")
  [[ -s "$DATA_DIR/clean/zh_skypile.dedup.fdoc" ]] && MIX_FULL_ARGS+=(--source "zh_skypile:$DATA_DIR/clean/zh_skypile.dedup.fdoc:0.03")

  "$FLINT_BIN" data mix --seed "$SEED" "${MIX_FULL_ARGS[@]}" \
    --output "$DATA_DIR/clean/pretrain_320m_full_mix.fdoc"

  "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
    --input "$DATA_DIR/clean/pretrain_320m_full_mix.fdoc" \
    --output "$DATA_DIR/tokenized/pretrain_320m_full.fbin"

  # High-density v2 annealing pool (~700M+ tokens: textbooks + ZH/EN Wikipedia + clean code)
  ANNEAL_V2_ARGS=(
    --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.32"
    --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.32"
    --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.12"
  )
  [[ -s "$DATA_DIR/clean/en_wiki.dedup.fdoc" ]] && ANNEAL_V2_ARGS+=(--source "en_wiki:$DATA_DIR/clean/en_wiki.dedup.fdoc:0.12")
  [[ -s "$DATA_DIR/clean/zh_wiki.dedup.fdoc" ]] && ANNEAL_V2_ARGS+=(--source "zh_wiki:$DATA_DIR/clean/zh_wiki.dedup.fdoc:0.12")

  "$FLINT_BIN" data mix --seed $((SEED + 2)) --target-bytes 3113851289 "${ANNEAL_V2_ARGS[@]}" \
    --output "$DATA_DIR/clean/anneal_hq_v2_mix.fdoc"

  "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
    --input "$DATA_DIR/clean/anneal_hq_v2_mix.fdoc" \
    --output "$DATA_DIR/tokenized/anneal_hq_v2.fbin"

  if [[ -n "$DISTILLED_TEXTBOOK" && -s "$DISTILLED_TEXTBOOK" ]]; then
    "$FLINT_BIN" data distill-to-fdoc \
      --input "$DISTILLED_TEXTBOOK" \
      --repeat 4 \
      --output "$DATA_DIR/clean/distill_textbook.fdoc"

    ANNEAL_DIST_ARGS=(
      --source "distill_textbook:$DATA_DIR/clean/distill_textbook.fdoc:0.10"
      --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.28"
      --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.28"
      --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.12"
    )
    [[ -s "$DATA_DIR/clean/en_wiki.dedup.fdoc" ]] && ANNEAL_DIST_ARGS+=(--source "en_wiki:$DATA_DIR/clean/en_wiki.dedup.fdoc:0.11")
    [[ -s "$DATA_DIR/clean/zh_wiki.dedup.fdoc" ]] && ANNEAL_DIST_ARGS+=(--source "zh_wiki:$DATA_DIR/clean/zh_wiki.dedup.fdoc:0.11")

    "$FLINT_BIN" data mix --seed $((SEED + 3)) --target-bytes 3113851289 "${ANNEAL_DIST_ARGS[@]}" \
      --output "$DATA_DIR/clean/anneal_distilled_mix.fdoc"

    "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
      --input "$DATA_DIR/clean/anneal_distilled_mix.fdoc" \
      --output "$DATA_DIR/tokenized/anneal_distilled.fbin"
  fi
else
  MIX_ARGS=(
    --source "en_fineweb_edu:$DATA_DIR/clean/en_fineweb_edu.dedup.fdoc:0.35"
    --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.15"
    --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.30"
    --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.12"
  )
  if [[ -s "$DATA_DIR/clean/zh_skypile.dedup.fdoc" ]]; then
    MIX_ARGS+=(--source "zh_skypile:$DATA_DIR/clean/zh_skypile.dedup.fdoc:0.08")
  fi
  "$FLINT_BIN" data mix --seed "$SEED" "${MIX_ARGS[@]}" \
    --output "$DATA_DIR/clean/pretrain_320m_mix.fdoc"

  "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
    --input "$DATA_DIR/clean/pretrain_320m_mix.fdoc" \
    --output "$DATA_DIR/tokenized/pretrain_320m_train.fbin"

  # High-density annealing mix (textbook Cosmopedia + score 4-5 Zh Edu + clean Code)
  "$FLINT_BIN" data mix --seed $((SEED + 1)) --target-bytes 2147483648 \
    --source "en_cosmopedia:$DATA_DIR/clean/en_cosmopedia.dedup.fdoc:0.42" \
    --source "zh_fineweb_edu:$DATA_DIR/clean/zh_fineweb_edu.dedup.fdoc:0.43" \
    --source "code_parrot:$DATA_DIR/clean/code_parrot.dedup.fdoc:0.15" \
    --output "$DATA_DIR/clean/anneal_hq_mix.fdoc"

  "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
    --input "$DATA_DIR/clean/anneal_hq_mix.fdoc" \
    --output "$DATA_DIR/tokenized/anneal_hq.fbin"
fi

# Pack holdout validation & WikiText-2 shards
"$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
  --input "$DATA_DIR/clean/zh_val_clean.fdoc" \
  --output "$DATA_DIR/tokenized/zh_val.fbin"

if [[ -s "$DATA_DIR/clean/en_val_clean.fdoc" ]]; then
  "$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" \
    --input "$DATA_DIR/clean/en_val_clean.fdoc" \
    --output "$DATA_DIR/tokenized/en_val.fbin"
fi

"$FLINT_BIN" tokenizer encode --model "$TOK_MODEL" --threads "$THREADS" --plain-text \
  --input "$DATA_DIR/eval/clean/wikitext2_test.txt" \
  --output "$DATA_DIR/tokenized/wikitext2_test.fbin"

echo "=== [7/7] mmap Verify All Packed .fbin Shards ==="
for f in "$DATA_DIR"/tokenized/*.fbin; do
  "$FLINT_BIN" tokenizer verify-fbin --input "$f"
done
