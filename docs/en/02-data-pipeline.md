# Chapter 02 — 24-Core Pure C++20 Data Cleaning, Deduplication & Mixing

**English** | [**简体中文**](../zh-CN/02-data-pipeline.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & Zero-Python Data Architecture

Data preparation is traditionally the most Python-heavy phase of LLM engineering (`datasets`, `pyarrow`, `datatrove`, `pandas`). **FlintLM** eliminates that entire Python stack by implementing a native **24-core C++20 data engine** (`src/data/`) that reads raw compressed **Apache Parquet (Snappy/GZIP)**, **JSONL**, **ZIP**, and plain-text archives directly via `curl`-fetched open-source files — with zero compile-time external libraries beyond the C++20 standard library (`libstdc++`, `libc`, `libm`, runtime `dlopen` for `libz`, and optional `zstd -dc` streaming for `.zst` inputs; all Parquet Snappy shards decode 100% in-process).

Four architectural properties make this pipeline both auditable and fast:
1. **Native Binary Format Readers (`src/data/format_readers.{hpp,cpp}`)**: Handcrafted RFC 8259 JSON parser, handcrafted Snappy block decompressor, pure C++ ZIP archive reader, and a native **Thrift Compact Protocol Apache Parquet reader** supporting both scalar and nested `LIST` columns.
2. **NUL-Delimited `.fdoc` Intermediate Stream**: Cleaned documents are emitted separated by `'\0'` bytes, giving zero-escaping `O(1)` boundary scanning across multi-gigabyte multi-threaded stages.
3. **100% Exact Document Accounting**: Every document entering `flint data clean` and `flint data dedup` is accounted for in either `kept_docs` or an explicit rejection bucket — verified on **3,138,503 raw documents (16.14 GiB)**.
4. **Strict Benchmark Decontamination**: Before emitting final training corpora, Stage 2 indexes **1,267,562 unique 13-grams** from all 6 clean evaluation suites (`WikiText-2`, `HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge`, `C-Eval`) and strips contaminated training documents automatically.

<p align="center">
  <img src="../assets/data_and_bpe_stats.svg" alt="Figure 4: Pure C++20 Corpus Filtering Funnel and 32K Byte-Level BPE Performance" width="100%"/>
</p>

---

## 2. Public Open-Source Corpus Manifest (`data/manifest.json`)

Every dataset URL, license, SHA-256 checksum, cleaning threshold, and mixing weight is frozen in [`data/manifest.json`](../../data/manifest.json). All sources are **100% public, non-gated**, and downloadable with plain `curl` (with automatic `HF_ENDPOINT` fallback to `https://hf-mirror.com` in `scripts/01_fetch_data.sh`).

### 2.1 Flint-320M Pretraining Funnel & Exact Per-Source Accounting

| Dataset Source | License | Raw Docs (`MiB`) | Clean Speed | Dedup Speed | Final Kept Docs | Final Net Size | Mix Share |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `HuggingFaceFW/fineweb-edu` (`sample/10BT`, 2 shards) | `ODC-BY-1.0` | `1,455,000` (`6,620.44`) | `220.46 MB/s` | `221.21 MB/s` | `1,445,558` | `6,525.44 MiB` | **43.3%** |
| `opencsg/Fineweb-Edu-Chinese-V2.1` (`4_5`, 300 shards) | `Apache-2.0` | `538,664` (`4,340.83`) | `237.63 MB/s` | `178.09 MB/s` | `523,379` | `4,165.63 MiB` | **27.7%** |
| `codeparrot/codeparrot-clean` (3 shards) | `MIT/BSD/Apache` | `300,000` (`2,953.41`) | `175.11 MB/s` | `261.51 MB/s` | `238,703` | `1,906.46 MiB` | **12.7%** |
| `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | `ODC-BY-1.0` | `376,289` (`1,345.64`) | `246.42 MB/s` | `258.05 MB/s` | `371,968` | `1,326.27 MiB` | **8.8%** |
| `Skywork/SkyPile-150B` (shard 0) | `Skywork Community` | `468,550` (`1,262.53`) | `290.20 MB/s` | `182.25 MB/s` | `425,635` | `1,139.64 MiB` | **7.6%** |
| **Total (Exact Audit Identity)** | — | **`3,138,503` (`16.14 GiB`)** | `175–290 MB/s` | `178–262 MB/s` | **`3,005,243`** | **`15,063.44 MiB`** | **100%** |

> **Exact Funnel Identity**:
> $$\underbrace{3{,}138{,}503}_{\text{Raw}} - \underbrace{56{,}964}_{\text{Stage 1 Clean}} - \underbrace{76{,}296}_{\text{Stage 2 Dedup + 13-gram}} = \mathbf{3{,}005{,}243\text{ kept docs}}\quad (\mathbf{95.75\%}\text{ docs} \;/\; \mathbf{91.17\%}\text{ bytes})$$

### 2.2 Complete Downstream Corpus Inventory (Verified via `mmap`)

| Artifact | Purpose | Scale / Records | Binary / File Size | Composition & Notes |
| :--- | :--- | :---: | :---: | :--- |
| `pretrain_125m_train.fbin` | Flint-125M rapid full-loop | **`634,717,313` tokens** | `1,210.63 MiB` | Balanced EN / ZH / Code (`4.251 B/tok`) |
| `pretrain_320m_train.fbin` | Flint-320M flagship pretrain | **`3,943,305,197` tokens** | `7,521.26 MiB` | 5-source Wave 2 mix (`4.006 B/tok`, `max_id=32767`) |
| `anneal_hq.fbin` | High-quality LR annealing | **`512,343,565` tokens** | `977.22 MiB` | 42% Cosmopedia + 43% Fineweb-Edu-Zh 4–5 + 15% Code |
| `en_val.fbin` / `zh_val.fbin` / `wikitext2_test.fbin` | Holdout perplexity shards | `16.19M` / `17.80M` / `362K` tok | `31` / `34` / `0.7 MiB` | Strictly excluded from train & tokenizer fit |
| `sft/clean/sft_train.jsonl` | Bilingual ChatML SFT | **`107,300` dialogs** (`274,569` turns) | `238.57 MiB` | 43.5K COIG-CQIA ZH + 3.8K Hermes JSON + 60K SlimOrca EN |
| `dpo/clean/dpo_train.jsonl` | Bilingual preference pairs | **`28,691` pairs** | `86.97 MiB` | Unified `{system, prompt, chosen, rejected}` schema |
| `eval/clean/*.{txt,jsonl}` | 6 public benchmarks | WT2, HS (`10,042`), PIQA (`1,838`), ARC-E (`2,376`), ARC-C (`1,172`), C-Eval (`196`) | Clean JSONL/TXT | All 13-grams indexed for pretrain decontamination |

---

## 3. Algorithms & Data Structures Deep Dive

```mermaid
flowchart LR
    RAW["Raw Parquet / JSONL / ZIP / GZ / ZST"] --> DEC["format_readers.cpp (Thrift Compact + Snappy + RFC8259 JSON)"]
    DEC --> CLN["Stage 1: cleaner.cpp (UTF-8 + Ratios + Boilerplate + PII Redaction)"]
    CLN --> DED1["Stage 2a: Exact 128-bit SplitMix Hash"]
    DED1 --> DED2["Stage 2b: 64-bit SimHash + 4x16-bit Band LSH (H <= 3)"]
    DED2 --> DEC13["Stage 2c: 13-gram Eval Decontamination (1.27M Index)"]
    DEC13 --> MIX["Stage 3: Deterministic Seeded Mixer -> .fdoc"]
```

### 3.1 Stage 1 — Multi-Threaded Heuristic Cleaner (`src/data/cleaner.cpp`)

Each worker thread processes independent document batches using `CleanConfig` (`src/data/data_pipeline.hpp`):
1. **Strict UTF-8 Validation & Sanitization**: Strips NUL bytes, C0 control characters, BOM (`0xEF 0xBB 0xBF`), and zero-width invisible characters; rejects documents with `> 5%` invalid UTF-8 bytes (`drop_empty_or_utf8 = 447`).
2. **Length & Density Bounds**: Enforces `120 <= bytes <= 262,144` (`drop_too_short = 198`, `drop_too_long = 516`), `>= 40` Unicode codepoints, `max_symbol_ratio = 0.35` (`0.55` for code), and `max_digit_ratio = 0.40` (`0.45` for code; `drop_symbol_digit = 1,272`).
3. **Repetition & Boilerplate Suppression**: Flags excessive duplicate lines (`> 35%`), repeated 24-byte shingles (`> 25%`), and pathological character runs (`> 64` identical chars) — removing **`54,527` repetitive low-information documents** (95.7% of all Stage 1 drops) plus `4` boilerplate pages.
4. **PII Redaction**: Masks emails (`<EMAIL>`), Chinese 11-digit mobile numbers (`<PHONE>`), and Chinese 18-digit resident IDs (`<ID_NUM>`) across natural language corpora (**`50,996` PII redactions**; disabled on source code to preserve numeric literals).

### 3.2 Stage 2 — Two-Stage Deduplication & 13-Gram Decontamination (`src/data/dedup.cpp`)

1. **Exact Deduplication (128-bit SplitMix Canonical Hash)**: Normalizes documents (lowercase + whitespace collapse) and hashes into a `(u64 hi, u64 lo)` pair. Eliminated **`49,122` exact duplicates**.
2. **Near Deduplication (64-bit SimHash + 4×16-bit Band LSH)**: Extracts 9-byte sliding shingles, computes a 64-bit SimHash fingerprint, and partitions it into **4 bands of 16 bits**. By the pigeonhole principle, any two documents within **Hamming distance ≤ 3** are guaranteed to collide in at least one 16-bit band (**100% recall** without $O(N^2)$ pairwise scans!). Eliminated **`26,231` near-duplicates**.
3. **13-Gram Benchmark Decontamination**: Builds a hash index of `1,267,562` word/CJK 13-grams from all 6 clean evaluation datasets and drops any training document matching an evaluation 13-gram (**`943` contaminated documents removed**).

### 3.3 Stage 3 — Deterministic Corpus Mixer (`src/data/mixer.cpp`)

Takes weighted `.fdoc` streams (`--source name:path:weight[:max_bytes]`) and performs seeded deterministic reservoir/interleaved mixing (`--seed 42`) so identical inputs always yield byte-identical mixed corpora.

---

## 4. Exact Reproduction Commands & Troubleshooting

### 4.1 Build, Unit-Test & Run the Complete Data Pipeline

```bash
# 1. Build pure C++20 `flint` and the 72-case data/tokenizer unit test suite (CPU-only works anywhere!)
make -j$(nproc) CPU_ONLY=1 flint build/test_data_tok

# 2. Verify all 72 unit tests pass (JSON/Snappy, cleaner, PII, SimHash, 13-gram, BPE, .fbin mmap)
./build/test_data_tok
# Expected: [PASS] test_data_tok: passed=72 failed=0

# 3. Fetch 100% public non-gated open datasets (override FLINT_DATA_DIR as desired)
export FLINT_DATA_DIR=./data/corpus
bash scripts/01_fetch_data.sh --preset 125m    # Fast ~3 GB fetch for Flint-125M closed loop
# Or full flagship corpus (~16 GiB raw):
bash scripts/01_fetch_data.sh --preset 320m

# 4. Run 100% pure C++20 cleaning, dedup, 13-gram decontamination, BPE train & .fbin packing
bash scripts/02_prepare_corpus.sh --preset 125m
# Or for Flint-320M + 512M HQ annealing corpus:
bash scripts/02_prepare_corpus.sh --preset 320m

# 5. Inspect any Parquet file directly without Python/pyarrow:
./build/flint data inspect-parquet --input "$FLINT_DATA_DIR/raw/en_cosmopedia/train-00000.parquet" --preview 2
```

### 4.2 Troubleshooting

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| HuggingFace download slow or timed out | Direct `huggingface.co` throttled in current network region | `scripts/01_fetch_data.sh` auto-detects connectivity and falls back to `https://hf-mirror.com`, or set `export HF_ENDPOINT=https://hf-mirror.com`. |
| `.zst` archive fails to stream | Standard `zstd` CLI utility not installed on minimal OS image | Install `zstd` (`apt install zstd` / `brew install zstd`). Note: all FlintLM Parquet Snappy shards decode 100% in-process via our handcrafted Snappy decompressor with zero external dependencies. |
| `test_data_tok` fails or runs slowly in Debug mode | Built with `DEBUG=1` (`-O0`) | Rebuild with default `-O3` (`make -j$(nproc) CPU_ONLY=1 build/test_data_tok`). |
| High memory usage during 320M dedup | `dedup` holds 128-bit exact hashes, 4×16-bit SimHash LSH tables, and 1.27M 13-grams in RAM | Expected ~6–10 GiB host RAM for 3.14M docs; on 16 GiB RAM machines, run per-source dedup or use `--preset 125m`. |

---

**Navigation:** [← Chapter 01: Architecture & 15 GiB VRAM](01-architecture.md) · [Chapter 03: Byte-Level 32K BPE Tokenizer →](03-bpe-tokenizer.md)
