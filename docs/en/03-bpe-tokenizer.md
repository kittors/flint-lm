# Chapter 03 — Byte-Level 32K BPE Tokenizer from Scratch in C++20

**English** | [**简体中文**](../zh-CN/03-bpe-tokenizer.md) · [← Back to README](../../README.md)

---

## 1. Design Motivation & Vocabulary Contract

A tokenizer defines the interface between human language and every Tensor Core inside an LLM. Rather than linking SentencePiece, HuggingFace `tokenizers` (Rust/Python), or `tiktoken`, **FlintLM** implements a complete **Byte-Level Byte-Pair Encoding (BPE)** trainer, multi-threaded encoder, streaming UTF-8 decoder, and `mmap` `.fbin` shard packer in **pure C++20** (`src/tokenizer/bpe.{hpp,cpp}`, `tokenizer_cli.cpp`).

Why **32,768 Byte-Level BPE**?
- **Zero `<unk>` Losslessness**: Because IDs `8..263` cover every raw byte `0x00..0xFF`, any arbitrary UTF-8 string (English, Chinese, emoji, rare CJK, source code, control bytes) encodes and decodes with **100% byte-exact roundtrip fidelity**.
- **Power-of-Two Tensor Core Alignment**: `vocab_size = 32,768` (`2^15`) aligns cleanly to 128-bit `uint4` loads (`Bf16Vec8`) in Fused Chunked Cross-Entropy and `WMMA_BN = 128` tiles in the Tied LM Head GEMM, while fitting comfortably inside `uint16_t` token shards (`.fbin`).
- **Balanced Bilingual Efficiency**: Training on a **45% English / 45% Chinese / 10% Code** `600.12 MiB` balanced mix avoids the classic English-heavy tokenizer tax where a single Chinese character fragments into 2–3 byte tokens.

<p align="center">
  <img src="../assets/data_and_bpe_stats.svg" alt="Figure 4: Pure C++20 Corpus Filtering Funnel and 32K Byte-Level BPE Performance" width="100%"/>
</p>

---

## 2. Architecture & Fast C++20 Algorithms (`src/tokenizer/bpe.cpp`)

### 2.1 Handcrafted UTF-8 State-Machine Pre-Tokenizer
Regex engines (`std::regex`) are notoriously slow and lack full Unicode property support. `bpe.cpp` implements a zero-allocation **UTF-8 state machine** that splits text cleanly before BPE merging:
- Separates contractions and alphabetic/CJK runs without gluing punctuation across semantic boundaries.
- Applies **3-digit numeric chunking** (inspired by GPT-4 / Llama-3) so numbers never explode the merge vocabulary and arithmetic stays predictable.
- Keeps leading whitespace attached to English words (`" the"`) while allowing multi-character Chinese phrases to merge freely across UTF-8 byte boundaries.

### 2.2 24-Core Incremental Priority-Queue BPE Training (`18.97s` Total)

Naive BPE training rescans the entire corpus on each of `32,504` merges ($O(M \cdot N)$). FlintLM achieves **18.97 seconds** total training time on **`600.12 MiB` (`116,575` documents)** using three classic data-structure optimizations:

```mermaid
flowchart LR
    CORP["600.12 MiB Balanced Mix (45% EN / 45% ZH / 10% Code)"] --> PT["24-Core UTF-8 Pre-Tokenizer (8.08s @ 77.9 MB/s)"]
    PT --> DED["Unique Chunk Frequency Table (Top-K <= 1.5M Chunks)"]
    DED --> PQ["Max-Heap Priority Queue + Pair -> Chunk Inverted Index"]
    PQ --> MG["32,504 Incremental Local Merges (10.24s, No Full Rescan)"]
    MG --> FTOK["Serialize FLNTTOK1 (.ftok · 969 KiB)"]
```

1. **Pre-Tokenization Compression (`8.08s` @ `77.9 MB/s`)**: 24 worker threads pre-tokenize documents in parallel into local chunk frequency maps and merge them into a single deduplicated table (`max_unique_chunks = 1,500,000`, dropping singleton noise with `min_chunk_freq = 2`).
2. **Incremental Inverted-Index Merging (`10.24s` for `32,504` merges)**: Maintains a max-heap over `(pair_freq, pair_id)` and an inverted posting list mapping each adjacent symbol pair `(a, b)` to only the unique chunks containing it. Merging the top pair updates only affected neighbor counts in-place — never rescanning untouched chunks — and caps piece length at `max_token_bytes = 32` to prevent junk long tokens.
3. **Immutable `.ftok` Serialization (`969 KiB`, SHA-256 `1cbccfde...`)**: Writes the exact 64B `FtokHeader` + `32,504 × 16B` `FtokMergeRule` + `32,768 × 8B` `FtokVocabEntry` + trailing raw byte pool defined in [`include/flint/format.hpp`](../../include/flint/format.hpp).

### 2.3 High-Throughput Lock-Free Encoding (`411.26 MB/s`) & Streaming UTF-8 Decoding

- **Open-Addressing Flat-Hash Merge Table**: At `load()`, all `32,504` `(left_id, right_id) -> (merged_id, rank)` rules are packed into a cache-friendly power-of-two open-addressing flat hash table instead of `std::unordered_map`, cutting pointer chasing during BPE merge loops.
- **Thread-Local Zipf Piece Cache**: Because natural-language pre-tokenized chunks follow a steep Zipf distribution, each worker thread maintains a fast thread-local LRU/direct cache mapping frequent chunks directly to their finalized `u16` token sequence — yielding **zero lock contention** across 24 threads and **bit-identical** output compared to single-threaded encoding.
- **SSE-Safe `Utf8StreamDecoder`**: Because a 3-byte Chinese character or 4-byte emoji can occasionally span two partial-byte tokens during autoregressive generation, `Utf8StreamDecoder::push()` holds incomplete trailing UTF-8 byte sequences until the next token completes the codepoint — guaranteeing zero mojibake (`U+FFFD` replacement characters) on streaming HTTP SSE and CLI chat output.
- **Zero-Copy `FbinReader` & Buffered `FbinWriter`**: `FbinReader::open()` maps `.fbin` shards via `mmap(PROT_READ)` and validates header magic (`FLNTBIN1`), file size, and `max_token_id < vocab_size` directly in memory.

---

## 3. Verified Compression & Throughput Benchmarks (24-Core Ultra 9 285K)

All metrics below were measured natively on `kzhy` using `flint_bpe_32k.ftok` (`969 KiB`, 100% byte-lossless roundtrip verified across all splits):

| Corpus / Holdout Split | Raw Size | Output Tokens | Bytes / Token | Chars / Token | Encoding Throughput | Threads / Time |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| **English Holdout (`en_val`, C4 val)** | `64.04 MiB` | `16,185,825` | **`4.149`** | `4.126` | **`411.26 MB/s`** | `24c` |
| **Chinese Holdout (`zh_val`, Fineweb-Edu-Zh 4–5)** | `71.10 MiB` | `17,803,275` | **`4.188`** | **`1.470`** | **`134.09 MB/s`** | `24c` |
| **Source Code (`codeparrot`, 64 MiB bench)** | `64.00 MiB` | *in-memory bench* | **`2.960`** | `2.959` | **`389.39 MB/s`** | `24c` |
| **WikiText-2 Test** | `1.23 MiB` | `362,404` | **`3.561`** | — | — | — |
| **Flint-125M Pretrain Mix** | `2.51 GiB` | `634,717,313` | **`4.251`** | — | **`278.14 MB/s`** | `24c` (`9.70s`) |
| **Anneal HQ Mix** | `2.00 GiB` | `512,343,565` | **`4.192`** | — | — | — |
| **Flint-320M Pretrain Mix** | `14.71 GiB` | `3,943,305,197` | **`4.006`** | — | **`184.02 MB/s`** | `16c` (`85.85s`) |

> **Why Chinese Compression `4.188 B/tok` Is Strong**: In UTF-8, each Chinese character occupies `3` bytes. Achieving **`4.188 B/tok` (`1.470 Chinese characters / token`)** means common 2-character Chinese words frequently map to a single token — comparable to modern dedicated bilingual tokenizers while using only a compact `32,768` vocabulary.

---

## 4. Exact Reproduction Commands & Troubleshooting

### 4.1 Train, Benchmark, Pack & Verify `.ftok` / `.fbin`

```bash
# 1. Build pure C++20 `flint` and unit tests
make -j$(nproc) CPU_ONLY=1 flint build/test_data_tok
./build/test_data_tok

# 2. Train a 32,768-vocab Byte-Level BPE tokenizer from cleaned .fdoc corpora (~19s on 24 cores)
./build/flint tokenizer train \
    --input "$FLINT_DATA_DIR/clean/bpe_train_mix.fdoc" \
    --output "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --vocab-size 32768 --threads 24

# 3. Inspect tokenizer & benchmark encoding throughput + byte-lossless roundtrip on any file
./build/flint tokenizer inspect \
    --model "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --bench "$FLINT_DATA_DIR/clean/en_val_clean.fdoc" --threads 24

# 4. Pack cleaned .fdoc corpus into zero-copy mmap .fbin shard (auto-appends <|endoftext|>=0)
./build/flint tokenizer encode \
    --model "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --input "$FLINT_DATA_DIR/clean/pretrain_320m_mix.fdoc" \
    --output "$FLINT_DATA_DIR/tokenized/pretrain_320m_train.fbin" \
    --threads 16

# 5. Verify .fbin 64-byte header, file length, token ID bounds (max_id < 32768) & decode preview
./build/flint tokenizer verify-fbin \
    --input "$FLINT_DATA_DIR/tokenized/pretrain_320m_train.fbin" \
    --model "$FLINT_DATA_DIR/tokenizer/flint_bpe_32k.ftok" \
    --preview 64
```

### 4.2 Troubleshooting

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| Special tokens like `<\|im_start\|>` split into plain ASCII tokens | `encode(text, allow_special=false)` treats special strings as literal text by default (safe for raw pretraining web text!) | Pass `allow_special = true` in ChatML SFT/DPO/Infer paths so IDs `0..7` emit atomically. |
| Streaming Chinese output prints `U+FFFD` replacement characters at token boundaries | Decoding single tokens individually splits multi-byte UTF-8 sequences | Always pipe `tok.decode_token(id)` through `flint::Utf8StreamDecoder::push()` and call `flush()` at EOS. |
| `.fbin` verification fails with `Truncated .fbin shard file` | Encoder process killed before `FbinWriter::finalize()` patched `num_tokens` in the 64B header | Re-run `flint tokenizer encode` and verify with `flint tokenizer verify-fbin`. |
| BPE training stops below `32,768` tokens | Tiny toy training corpus ran out of pairs with frequency `>= min_pair_freq` | Provide a larger corpus or lower `--min-freq 1` for unit-test/toy runs. |

---

**Navigation:** [← Chapter 02: 24-Core Pure C++20 Data Pipeline](02-data-pipeline.md) · [Chapter 04: Hand-Tuned Blackwell CUDA Kernels →](04-cuda-kernels.md)
