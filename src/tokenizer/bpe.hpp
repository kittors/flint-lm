#pragma once

#include "flint/format.hpp"
#include "flint/types.hpp"

#include <cstddef>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace flint {

// ============================================================================
// BPE Training Configuration & Telemetry
// ============================================================================
struct BpeTrainConfig {
    u32 vocab_size       = DEFAULT_VOCAB_SIZE; // 32768 (8 special + 256 bytes + 32504 merges)
    u32 num_threads      = 0;                  // 0 = auto hardware_concurrency
    u32 min_pair_freq    = 2;                  // Stop early if top pair count < min_pair_freq
    u32 min_chunk_freq   = 2;                  // Drop singleton chunks when corpus is huge
    u32 max_token_bytes  = 32;                 // Cap merged piece length to prevent junk tokens
    u64 max_train_bytes  = 0;                  // 0 = unlimited; else stop sampling after N bytes
    u64 max_unique_chunks = 1500000;           // Keep top-K unique pre-tokenized chunks by freq
    bool verbose         = true;
};

struct BpeTrainStats {
    u64 input_bytes       = 0;
    u64 input_docs        = 0;
    u64 total_chunks      = 0;
    u64 unique_chunks     = 0;
    u32 final_vocab_size  = 0;
    u32 num_merges        = 0;
    f64 pretok_sec        = 0.0;
    f64 merge_sec         = 0.0;
    f64 total_sec         = 0.0;
};

struct TokenizeFileStats {
    u64 input_bytes   = 0;
    u64 input_docs    = 0;
    u64 output_tokens = 0;
    f64 elapsed_sec   = 0.0;
    f64 mb_per_sec    = 0.0;
    f64 bytes_per_tok = 0.0;
};

// ============================================================================
// Streaming UTF-8 Decoder (holds incomplete trailing UTF-8 bytes across tokens)
// ============================================================================
class Utf8StreamDecoder {
public:
    // Feed raw bytes of a decoded token; returns complete valid UTF-8 prefix ready to emit.
    std::string push(std::string_view raw_bytes);
    // Flush any remaining buffered bytes at end-of-generation (replaces broken tail with U+FFFD).
    std::string flush();
    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

// ============================================================================
// .fbin Zero-Copy mmap Reader & Buffered Writer
// ============================================================================
class FbinReader {
public:
    FbinReader() = default;
    ~FbinReader();

    FbinReader(const FbinReader&) = delete;
    FbinReader& operator=(const FbinReader&) = delete;
    FbinReader(FbinReader&& other) noexcept;
    FbinReader& operator=(FbinReader&& other) noexcept;

    Status open(const std::string& path);
    void close();

    bool is_open() const noexcept { return mapped_ != nullptr; }
    const FbinHeader& header() const noexcept { return header_; }
    const u16* data() const noexcept { return tokens_; }
    u64 num_tokens() const noexcept { return header_.num_tokens; }
    u32 vocab_size() const noexcept { return header_.vocab_size; }
    u64 file_size() const noexcept { return file_size_; }

    // Validate header + scan all token IDs < vocab_size (returns max ID seen).
    Status verify(u16* max_token_id_out = nullptr) const;

private:
    int        fd_        = -1;
    void*      mapped_    = nullptr;
    u64        file_size_ = 0;
    FbinHeader header_{};
    const u16* tokens_    = nullptr;
};

class FbinWriter {
public:
    FbinWriter() = default;
    ~FbinWriter();

    FbinWriter(const FbinWriter&) = delete;
    FbinWriter& operator=(const FbinWriter&) = delete;

    Status open(const std::string& path, u32 vocab_size = DEFAULT_VOCAB_SIZE, u32 flags = FBIN_FLAG_DOC_BOUNDARIES);
    Status write_tokens(const u16* data, size_t count);
    Status write_tokens(const std::vector<u16>& tokens) {
        return write_tokens(tokens.data(), tokens.size());
    }
    Status finalize();
    u64 num_tokens() const noexcept { return num_tokens_; }

private:
    std::FILE* fp_         = nullptr;
    u32        vocab_size_ = DEFAULT_VOCAB_SIZE;
    u32        flags_      = 0;
    u64        num_tokens_ = 0;
    bool       finalized_  = false;
};

// ============================================================================
// Pure C++20 Byte-Level BPE Tokenizer
// Contract:
//   IDs 0..7       : fixed special tokens (<|endoftext|>, <|pad|>, <|im_start|>,
//                    <|im_end|>, <|system|>, <|user|>, <|assistant|>, <|reserved_7|>)
//   IDs 8..263     : 256 raw single-byte tokens (id = 8 + byte)
//   IDs 264..32767 : learned BPE merge tokens
// ============================================================================
class BPETokenizer {
public:
    static constexpr u32 BYTE_TOKEN_OFFSET  = special_tokens::NUM_SPECIAL;      // 8
    static constexpr u32 MERGE_TOKEN_OFFSET = special_tokens::NUM_SPECIAL + 256; // 264

    BPETokenizer();

    // Train from a list of plain-text/cleaned corpus files (separated by \0 or \n\n / <|endoftext|>)
    // or directly from in-memory document strings.
    Status train_from_files(const std::vector<std::string>& input_paths,
                            const BpeTrainConfig& cfg,
                            BpeTrainStats* stats = nullptr);

    Status train_from_documents(const std::vector<std::string>& docs,
                                const BpeTrainConfig& cfg,
                                BpeTrainStats* stats = nullptr);

    // Binary .ftok (FLNTTOK1) serialization matching include/flint/format.hpp
    Status save(const std::string& ftok_path) const;
    Status load(const std::string& ftok_path);

    // Encoding & Decoding (thread-safe after train/load)
    std::vector<u16> encode(std::string_view text, bool allow_special = false) const;
    void encode_into(std::string_view text, std::vector<u16>& out, bool allow_special = false) const;

    std::string decode(const u16* tokens, size_t count, bool skip_special = false) const;
    std::string decode(const std::vector<u16>& tokens, bool skip_special = false) const {
        return decode(tokens.data(), tokens.size(), skip_special);
    }
    std::string decode_token(u16 id) const;

    // Multi-threaded corpus -> .fbin encoder (reads NUL-delimited or line/doc corpus files)
    Status encode_corpus_to_fbin(const std::vector<std::string>& input_paths,
                                 const std::string& output_fbin,
                                 u32 num_threads = 0,
                                 bool append_eot_per_doc = true,
                                 bool nul_delimited_docs = true,
                                 TokenizeFileStats* stats = nullptr) const;

    // Inspection & Metadata
    bool is_loaded() const noexcept { return !vocab_.empty(); }
    u32 vocab_size() const noexcept { return static_cast<u32>(vocab_.size()); }
    u32 num_merges() const noexcept { return static_cast<u32>(merges_.size()); }
    bool is_special(u16 id) const noexcept { return id < special_tokens::NUM_SPECIAL; }
    std::string_view token_bytes(u16 id) const noexcept;
    // Returns 0xFFFF if piece is not in vocab.
    u16 token_to_id(std::string_view piece) const;

    // Exposed pre-tokenizer (UTF-8 state machine, 100% lossless concatenation)
    static void pretokenize_piece(std::string_view text, std::vector<std::string_view>& out_chunks);

private:
    struct MergeHashSlot {
        u64 key       = 0; // (u64(left) << 32) | right; 0xFFFFFFFFFFFFFFFFULL = empty
        u32 rank      = 0;
        u32 merged_id = 0;
    };

    static constexpr u64 EMPTY_SLOT_KEY = ~0ULL;

    void init_base_vocab();
    void rebuild_lookup_tables();
    bool lookup_merge(u32 left, u32 right, u32& out_rank, u32& out_merged) const noexcept;
    void encode_chunk_raw(std::string_view chunk, std::vector<u16>& out) const;
    void encode_ordinary_span(std::string_view span, std::vector<u16>& out) const;

    Status train_from_chunk_counts(std::unordered_map<std::string, u64>& chunk_counts,
                                   const BpeTrainConfig& cfg,
                                   BpeTrainStats& stats);

    std::vector<std::string>   vocab_;
    std::vector<u16>           vocab_flags_;
    std::vector<FtokMergeRule> merges_;

    // Open-addressed flat hash table for O(1) merge lookup during encoding
    std::vector<MergeHashSlot> merge_table_;
    size_t                     merge_mask_ = 0;

    // Exact piece -> ID map for inspection / special lookup
    std::unordered_map<std::string, u16> piece_to_id_;
};

} // namespace flint
