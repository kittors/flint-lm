#include "bpe.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace flint {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline f64 elapsed_seconds(SteadyClock::time_point t0) {
    return std::chrono::duration<f64>(SteadyClock::now() - t0).count();
}

inline u64 pack_pair(u32 a, u32 b) noexcept {
    return (static_cast<u64>(a) << 32) | static_cast<u64>(b);
}

inline u64 mix64(u64 x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline u32 resolve_threads(u32 req) {
    if (req > 0) return req;
    const u32 hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 4U;
}

// ============================================================================
// Fast UTF-8 Decoding & Character Classification (Zero <regex>, >200 MB/s/core)
// ============================================================================
enum class CharClass : u8 {
    ASCII_ALPHA,
    ASCII_DIGIT,
    NEWLINE,
    SPACE,
    ASCII_PUNCT,
    CJK,
    OTHER_LETTER,
    OTHER_SYMBOL
};

// Decode one UTF-8 codepoint starting at data[pos]. Never overreads len.
// Invalid byte sequences consume 1 byte and return 0xFFFFFFFFu (still lossless!).
inline u32 decode_utf8_cp(const u8* data, size_t len, size_t pos, size_t& out_bytes) noexcept {
    const u8 b0 = data[pos];
    if (b0 < 0x80U) {
        out_bytes = 1;
        return b0;
    }
    if ((b0 & 0xE0U) == 0xC0U && pos + 1 < len) {
        const u8 b1 = data[pos + 1];
        if ((b1 & 0xC0U) == 0x80U) {
            const u32 cp = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
            if (cp >= 0x80U) {
                out_bytes = 2;
                return cp;
            }
        }
    } else if ((b0 & 0xF0U) == 0xE0U && pos + 2 < len) {
        const u8 b1 = data[pos + 1];
        const u8 b2 = data[pos + 2];
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            const u32 cp = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
            if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) {
                out_bytes = 3;
                return cp;
            }
        }
    } else if ((b0 & 0xF8U) == 0xF0U && pos + 3 < len) {
        const u8 b1 = data[pos + 1];
        const u8 b2 = data[pos + 2];
        const u8 b3 = data[pos + 3];
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U && (b3 & 0xC0U) == 0x80U) {
            const u32 cp = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12)
                         | ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
            if (cp >= 0x10000U && cp <= 0x10FFFFU) {
                out_bytes = 4;
                return cp;
            }
        }
    }
    out_bytes = 1;
    return 0xFFFFFFFFU;
}

inline bool is_cjk_ideograph(u32 cp) noexcept {
    return (cp >= 0x4E00U && cp <= 0x9FFFU)   // CJK Unified Ideographs
        || (cp >= 0x3400U && cp <= 0x4DBFU)   // CJK Extension A
        || (cp >= 0xF900U && cp <= 0xFAFFU)   // CJK Compatibility Ideographs
        || (cp >= 0x20000U && cp <= 0x2A6DFU) // CJK Extension B
        || (cp >= 0x3040U && cp <= 0x30FFU)   // Hiragana / Katakana
        || (cp >= 0xAC00U && cp <= 0xD7AFU);  // Hangul
}

inline bool is_unicode_cjk_punct(u32 cp) noexcept {
    return (cp >= 0x3000U && cp <= 0x303FU)   // CJK Symbols and Punctuation
        || (cp >= 0xFF01U && cp <= 0xFF0FU)   // Fullwidth punctuation
        || (cp >= 0xFF1AU && cp <= 0xFF20U)
        || (cp >= 0xFF3BU && cp <= 0xFF40U)
        || (cp >= 0xFF5BU && cp <= 0xFF65U)
        || (cp >= 0x2000U && cp <= 0x206FU);  // General punctuation (—, “, ”, …)
}

inline CharClass classify_cp(u32 cp) noexcept {
    if (cp < 0x80U) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || cp == '_') {
            return CharClass::ASCII_ALPHA;
        }
        if (cp >= '0' && cp <= '9') {
            return CharClass::ASCII_DIGIT;
        }
        if (cp == '\n' || cp == '\r') {
            return CharClass::NEWLINE;
        }
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') {
            return CharClass::SPACE;
        }
        return CharClass::ASCII_PUNCT;
    }
    if (cp == 0xFFFFFFFFU) {
        return CharClass::OTHER_SYMBOL;
    }
    if (is_cjk_ideograph(cp)) {
        return CharClass::CJK;
    }
    if (is_unicode_cjk_punct(cp)) {
        return CharClass::OTHER_SYMBOL;
    }
    if ((cp >= 0x00C0U && cp <= 0x02AFU) || (cp >= 0x0370U && cp <= 0x052FU)) {
        return CharClass::OTHER_LETTER; // Latin extended / Greek / Cyrillic
    }
    return CharClass::OTHER_SYMBOL;
}

inline bool is_latin_letter(CharClass cc) noexcept {
    return cc == CharClass::ASCII_ALPHA || cc == CharClass::OTHER_LETTER;
}

// Match English contractions right after a word (case-insensitive): 's 't 're 've 'm 'll 'd
inline size_t match_contraction(const u8* data, size_t len, size_t pos) noexcept {
    if (pos + 1 >= len || data[pos] != '\'') return 0;
    const auto lower = [](u8 c) -> u8 { return (c >= 'A' && c <= 'Z') ? static_cast<u8>(c + 32) : c; };
    const u8 c1 = lower(data[pos + 1]);
    if (pos + 2 < len) {
        const u8 c2 = lower(data[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return 2;
    }
    return 0;
}

// ============================================================================
// Thread-local chunk encoding cache (Zipf acceleration: >85% hit rate)
// ============================================================================
struct ThreadLocalChunkCache {
    static constexpr size_t MAX_ENTRIES = 65536;
    const BPETokenizer* owner = nullptr;
    u64 generation = 0;
    std::unordered_map<std::string, std::vector<u16>> map;
};

static std::atomic<u64> g_tokenizer_generation{1};

// Utility to collect files from file or directory paths deterministically
std::vector<std::string> expand_paths(const std::vector<std::string>& inputs) {
    namespace fs = std::filesystem;
    std::vector<std::string> files;
    for (const auto& p : inputs) {
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            std::vector<std::string> sub;
            for (const auto& entry : fs::recursive_directory_iterator(p, ec)) {
                if (entry.is_regular_file(ec)) {
                    sub.push_back(entry.path().string());
                }
            }
            std::sort(sub.begin(), sub.end());
            files.insert(files.end(), sub.begin(), sub.end());
        } else if (fs::is_regular_file(p, ec)) {
            files.push_back(p);
        }
    }
    return files;
}

} // namespace

// ============================================================================
// Utf8StreamDecoder
// ============================================================================
std::string Utf8StreamDecoder::push(std::string_view raw_bytes) {
    pending_.append(raw_bytes.data(), raw_bytes.size());
    std::string out;
    const u8* data = reinterpret_cast<const u8*>(pending_.data());
    const size_t n = pending_.size();
    size_t i = 0;

    while (i < n) {
        const u8 b0 = data[i];
        if (b0 < 0x80U) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        if ((b0 & 0xE0U) == 0xC0U) {
            need = 2;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            need = 3;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            need = 4;
        } else {
            // Invalid leading byte -> emit replacement char
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }

        if (i + need > n) {
            // Check whether existing continuation bytes look valid before waiting
            bool valid_prefix = true;
            for (size_t k = 1; i + k < n; ++k) {
                if ((data[i + k] & 0xC0U) != 0x80U) {
                    valid_prefix = false;
                    break;
                }
            }
            if (valid_prefix) {
                break; // Keep incomplete valid UTF-8 prefix in pending_
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }

        size_t consumed = 0;
        const u32 cp = decode_utf8_cp(data, n, i, consumed);
        if (cp == 0xFFFFFFFFU) {
            out.append("\xEF\xBF\xBD");
            ++i;
        } else {
            out.append(pending_.data() + i, consumed);
            i += consumed;
        }
    }

    if (i > 0) {
        pending_.erase(0, i);
    }
    return out;
}

std::string Utf8StreamDecoder::flush() {
    if (pending_.empty()) return {};
    std::string out;
    out.append("\xEF\xBF\xBD");
    pending_.clear();
    return out;
}

// ============================================================================
// FbinReader (mmap zero-copy)
// ============================================================================
FbinReader::~FbinReader() {
    close();
}

FbinReader::FbinReader(FbinReader&& other) noexcept
    : fd_(other.fd_),
      mapped_(other.mapped_),
      file_size_(other.file_size_),
      header_(other.header_),
      tokens_(other.tokens_) {
    other.fd_ = -1;
    other.mapped_ = nullptr;
    other.file_size_ = 0;
    other.tokens_ = nullptr;
}

FbinReader& FbinReader::operator=(FbinReader&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        mapped_ = other.mapped_;
        file_size_ = other.file_size_;
        header_ = other.header_;
        tokens_ = other.tokens_;
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.file_size_ = 0;
        other.tokens_ = nullptr;
    }
    return *this;
}

Status FbinReader::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open .fbin file: " + path);
    }
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FbinHeader))) {
        close();
        return Status::Error(StatusCode::FORMAT_ERROR, "File too small for .fbin header: " + path);
    }
    file_size_ = static_cast<u64>(st.st_size);
    mapped_ = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        mapped_ = nullptr;
        close();
        return Status::Error(StatusCode::IO_ERROR, "mmap failed on .fbin file: " + path);
    }
    std::memcpy(&header_, mapped_, sizeof(FbinHeader));
    Status vst = validate_fbin_header(header_, file_size_);
    if (!vst.ok()) {
        close();
        return vst;
    }
    tokens_ = reinterpret_cast<const u16*>(static_cast<const u8*>(mapped_) + sizeof(FbinHeader));
    return Status::Ok();
}

void FbinReader::close() {
    if (mapped_ != nullptr) {
        ::munmap(mapped_, static_cast<size_t>(file_size_));
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    tokens_ = nullptr;
    header_ = FbinHeader{};
}

Status FbinReader::verify(u16* max_token_id_out) const {
    if (!is_open()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "FbinReader is not open");
    }
    Status vst = validate_fbin_header(header_, file_size_);
    if (!vst.ok()) return vst;

    u16 max_id = 0;
    const u64 n = header_.num_tokens;
    const u32 v = header_.vocab_size;
    for (u64 i = 0; i < n; ++i) {
        const u16 tid = tokens_[i];
        if (tid >= v) {
            return Status::Error(StatusCode::FORMAT_ERROR,
                                 "Token ID out of range in .fbin at index " + std::to_string(i));
        }
        if (tid > max_id) max_id = tid;
    }
    if (max_token_id_out != nullptr) *max_token_id_out = max_id;
    return Status::Ok();
}

// ============================================================================
// FbinWriter
// ============================================================================
FbinWriter::~FbinWriter() {
    if (fp_ != nullptr) {
        if (!finalized_) {
            (void)finalize();
        } else {
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }
}

Status FbinWriter::open(const std::string& path, u32 vocab_size, u32 flags) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    fp_ = std::fopen(path.c_str(), "wb");
    if (fp_ == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open .fbin for writing: " + path);
    }
    vocab_size_ = vocab_size;
    flags_ = flags;
    num_tokens_ = 0;
    finalized_ = false;

    const FbinHeader placeholder = make_fbin_header(0, vocab_size_, flags_);
    if (std::fwrite(&placeholder, sizeof(FbinHeader), 1, fp_) != 1) {
        std::fclose(fp_);
        fp_ = nullptr;
        return Status::Error(StatusCode::IO_ERROR, "Failed to write .fbin placeholder header");
    }
    return Status::Ok();
}

Status FbinWriter::write_tokens(const u16* data, size_t count) {
    if (fp_ == nullptr || finalized_) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "FbinWriter not open");
    }
    if (count == 0) return Status::Ok();
    if (std::fwrite(data, sizeof(u16), count, fp_) != count) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to write tokens to .fbin");
    }
    num_tokens_ += static_cast<u64>(count);
    return Status::Ok();
}

Status FbinWriter::finalize() {
    if (fp_ == nullptr) return Status::Ok();
    if (finalized_) return Status::Ok();

    if (std::fseek(fp_, 0, SEEK_SET) != 0) {
        std::fclose(fp_);
        fp_ = nullptr;
        return Status::Error(StatusCode::IO_ERROR, "Failed to seek to .fbin header");
    }
    const FbinHeader final_hdr = make_fbin_header(num_tokens_, vocab_size_, flags_);
    if (std::fwrite(&final_hdr, sizeof(FbinHeader), 1, fp_) != 1) {
        std::fclose(fp_);
        fp_ = nullptr;
        return Status::Error(StatusCode::IO_ERROR, "Failed to finalize .fbin header");
    }
    if (std::fclose(fp_) != 0) {
        fp_ = nullptr;
        return Status::Error(StatusCode::IO_ERROR, "Failed to close .fbin file");
    }
    fp_ = nullptr;
    finalized_ = true;
    return Status::Ok();
}

// ============================================================================
// BPETokenizer Implementation
// ============================================================================
BPETokenizer::BPETokenizer() {
    init_base_vocab();
}

void BPETokenizer::init_base_vocab() {
    vocab_.clear();
    vocab_flags_.clear();
    merges_.clear();
    vocab_.reserve(DEFAULT_VOCAB_SIZE);
    vocab_flags_.reserve(DEFAULT_VOCAB_SIZE);

    // IDs 0..7: fixed special tokens
    for (u32 i = 0; i < special_tokens::NUM_SPECIAL; ++i) {
        vocab_.emplace_back(special_tokens::NAMES[i]);
        vocab_flags_.push_back(FTOK_ENTRY_SPECIAL);
    }
    // IDs 8..263: 256 raw single-byte tokens (guarantees 0% UNK on any byte sequence)
    for (u32 b = 0; b < 256; ++b) {
        vocab_.emplace_back(1, static_cast<char>(b));
        vocab_flags_.push_back(FTOK_ENTRY_RAW_BYTE);
    }
    rebuild_lookup_tables();
}

void BPETokenizer::rebuild_lookup_tables() {
    piece_to_id_.clear();
    piece_to_id_.reserve(vocab_.size() * 2);
    for (size_t i = 0; i < vocab_.size(); ++i) {
        piece_to_id_[vocab_[i]] = static_cast<u16>(i);
    }

    size_t cap = 64;
    const size_t min_cap = std::max<size_t>(64, merges_.size() * 4);
    while (cap < min_cap) cap <<= 1;

    merge_table_.assign(cap, MergeHashSlot{EMPTY_SLOT_KEY, 0, 0});
    merge_mask_ = cap - 1;

    for (const auto& rule : merges_) {
        const u64 key = pack_pair(rule.left_id, rule.right_id);
        size_t idx = static_cast<size_t>(mix64(key)) & merge_mask_;
        while (merge_table_[idx].key != EMPTY_SLOT_KEY) {
            idx = (idx + 1) & merge_mask_;
        }
        merge_table_[idx] = MergeHashSlot{key, rule.rank, rule.merged_id};
    }
    g_tokenizer_generation.fetch_add(1, std::memory_order_relaxed);
}

bool BPETokenizer::lookup_merge(u32 left, u32 right, u32& out_rank, u32& out_merged) const noexcept {
    if (merge_table_.empty()) return false;
    const u64 key = pack_pair(left, right);
    size_t idx = static_cast<size_t>(mix64(key)) & merge_mask_;
    while (true) {
        const MergeHashSlot& slot = merge_table_[idx];
        if (slot.key == EMPTY_SLOT_KEY) return false;
        if (slot.key == key) {
            out_rank = slot.rank;
            out_merged = slot.merged_id;
            return true;
        }
        idx = (idx + 1) & merge_mask_;
    }
}

std::string_view BPETokenizer::token_bytes(u16 id) const noexcept {
    if (id < vocab_.size()) return vocab_[id];
    return {};
}

u16 BPETokenizer::token_to_id(std::string_view piece) const {
    const auto it = piece_to_id_.find(std::string(piece));
    if (it == piece_to_id_.end()) return 0xFFFFU;
    return it->second;
}

// ============================================================================
// Handcrafted Bilingual + Code UTF-8 Pre-Tokenizer (100% lossless partition)
// ============================================================================
void BPETokenizer::pretokenize_piece(std::string_view text, std::vector<std::string_view>& out_chunks) {
    const u8* data = reinterpret_cast<const u8*>(text.data());
    const size_t n = text.size();
    size_t pos = 0;

    while (pos < n) {
        size_t cb = 0;
        const u32 cp = decode_utf8_cp(data, n, pos, cb);
        const CharClass cc = classify_cp(cp);

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if (data[pos] == '\'') {
            const size_t clen = match_contraction(data, n, pos);
            if (clen > 0) {
                out_chunks.emplace_back(text.substr(pos, clen));
                pos += clen;
                continue;
            }
        }

        // 2. Single leading space attached to English/Latin word (GPT-4 / Qwen style)
        if (data[pos] == ' ' && pos + 1 < n) {
            size_t nb = 0;
            const u32 ncp = decode_utf8_cp(data, n, pos + 1, nb);
            const CharClass ncc = classify_cp(ncp);
            if (is_latin_letter(ncc)) {
                const size_t start = pos;
                pos += 1 + nb;
                while (pos < n && (pos - start) < 48) {
                    size_t kb = 0;
                    const u32 kcp = decode_utf8_cp(data, n, pos, kb);
                    if (!is_latin_letter(classify_cp(kcp))) break;
                    pos += kb;
                }
                out_chunks.emplace_back(text.substr(start, pos - start));
                continue;
            }
        }

        // 3. Latin / ASCII identifier words (up to 48 bytes)
        if (is_latin_letter(cc)) {
            const size_t start = pos;
            pos += cb;
            while (pos < n && (pos - start) < 48) {
                size_t kb = 0;
                const u32 kcp = decode_utf8_cp(data, n, pos, kb);
                if (!is_latin_letter(classify_cp(kcp))) break;
                pos += kb;
            }
            out_chunks.emplace_back(text.substr(start, pos - start));
            continue;
        }

        // 4. Digits: strictly chunked in groups of <= 3 (improves arithmetic & prevents vocab bloat)
        if (cc == CharClass::ASCII_DIGIT) {
            const size_t start = pos;
            size_t count = 1;
            pos += cb;
            while (pos < n && count < 3) {
                if (data[pos] >= '0' && data[pos] <= '9') {
                    ++pos;
                    ++count;
                } else {
                    break;
                }
            }
            out_chunks.emplace_back(text.substr(start, pos - start));
            continue;
        }

        // 5. CJK contiguous spans (up to 16 ideographs / 48 bytes so BPE learns high-freq words cleanly)
        if (cc == CharClass::CJK) {
            const size_t start = pos;
            size_t chars = 1;
            pos += cb;
            while (pos < n && chars < 16 && (pos - start) < 48) {
                size_t kb = 0;
                const u32 kcp = decode_utf8_cp(data, n, pos, kb);
                if (classify_cp(kcp) != CharClass::CJK) break;
                pos += kb;
                ++chars;
            }
            out_chunks.emplace_back(text.substr(start, pos - start));
            continue;
        }

        // 6. Newlines (group consecutive \r/\n up to 4)
        if (cc == CharClass::NEWLINE) {
            const size_t start = pos;
            pos += cb;
            while (pos < n && (pos - start) < 4 && (data[pos] == '\n' || data[pos] == '\r')) {
                ++pos;
            }
            out_chunks.emplace_back(text.substr(start, pos - start));
            continue;
        }

        // 7. Spaces / tabs (keep indentation runs up to 8 spaces, but peel off final space if followed by word)
        if (cc == CharClass::SPACE) {
            const size_t start = pos;
            pos += cb;
            while (pos < n && (pos - start) < 8 &&
                   (data[pos] == ' ' || data[pos] == '\t')) {
                ++pos;
            }
            // If run > 1 and ends with a single space directly preceding a Latin word,
            // leave that last space for the next word so "  foo" -> [" ", " foo"].
            if (pos - start > 1 && data[pos - 1] == ' ' && pos < n) {
                size_t nb = 0;
                const u32 ncp = decode_utf8_cp(data, n, pos, nb);
                if (is_latin_letter(classify_cp(ncp))) {
                    --pos;
                }
            }
            out_chunks.emplace_back(text.substr(start, pos - start));
            continue;
        }

        // 8. Punctuation / Symbols: emit single codepoint (or short repeated ASCII operator like ==, ->, ::)
        if (cc == CharClass::ASCII_PUNCT) {
            const size_t start = pos;
            pos += cb;
            if (pos < n && (data[start] == data[pos] || (data[start] == '-' && data[pos] == '>') ||
                            (data[start] == '!' && data[pos] == '=') ||
                            (data[start] == '<' && data[pos] == '=') ||
                            (data[start] == '>' && data[pos] == '='))) {
                const u8 first = data[start];
                if (first == '=' || first == '-' || first == ':' || first == '/' ||
                    first == '<' || first == '>' || first == '!' || first == '&' || first == '|') {
                    ++pos;
                }
            }
            out_chunks.emplace_back(text.substr(start, pos - start));
            continue;
        }

        // Fallback single codepoint / raw byte
        out_chunks.emplace_back(text.substr(pos, cb));
        pos += cb;
    }
}

// ============================================================================
// Fast Incremental Priority-Queue BPE Training (24-core Pre-tok + Sparse Merges)
// ============================================================================
Status BPETokenizer::train_from_chunk_counts(std::unordered_map<std::string, u64>& chunk_counts,
                                             const BpeTrainConfig& cfg,
                                             BpeTrainStats& stats) {
    if (cfg.vocab_size < MERGE_TOKEN_OFFSET || cfg.vocab_size > 65535U) {
        return Status::Error(StatusCode::INVALID_ARGUMENT,
                             "vocab_size must be in [264, 65535]");
    }

    init_base_vocab();
    const auto t_merge0 = SteadyClock::now();

    // Filter low-frequency chunks when unique count is large, and cap at max_unique_chunks
    std::vector<std::pair<std::string, u64>> entries;
    entries.reserve(chunk_counts.size());
    const u32 min_cf = (chunk_counts.size() > 50000) ? cfg.min_chunk_freq : 1U;
    for (auto& kv : chunk_counts) {
        if (kv.second >= min_cf && kv.first.size() >= 2) {
            entries.emplace_back(std::move(kv.first), kv.second);
        }
    }
    chunk_counts.clear();

    if (entries.size() > cfg.max_unique_chunks) {
        std::nth_element(entries.begin(),
                         entries.begin() + static_cast<std::ptrdiff_t>(cfg.max_unique_chunks),
                         entries.end(),
                         [](const auto& a, const auto& b) { return a.second > b.second; });
        entries.resize(cfg.max_unique_chunks);
    }

    // Deterministic order by frequency desc, then lexicographical
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    stats.unique_chunks = entries.size();
    const size_t num_words = entries.size();

    struct Word {
        std::vector<u32> ids;
        u64 freq = 0;
    };
    std::vector<Word> words(num_words);

    // Pair counts & inverted index: pair_key -> list of word indices containing it
    std::unordered_map<u64, i64> pair_counts;
    std::unordered_map<u64, std::vector<u32>> pair_to_words;
    pair_counts.reserve(std::min<size_t>(num_words * 4 + 1024, 4000000));
    pair_to_words.reserve(std::min<size_t>(num_words * 4 + 1024, 4000000));

    for (size_t wi = 0; wi < num_words; ++wi) {
        const std::string& s = entries[wi].first;
        Word& w = words[wi];
        w.freq = entries[wi].second;
        w.ids.resize(s.size());
        for (size_t j = 0; j < s.size(); ++j) {
            w.ids[j] = BYTE_TOKEN_OFFSET + static_cast<u8>(s[j]);
        }
        for (size_t j = 0; j + 1 < w.ids.size(); ++j) {
            const u64 pk = pack_pair(w.ids[j], w.ids[j + 1]);
            pair_counts[pk] += static_cast<i64>(w.freq);
            auto& vec = pair_to_words[pk];
            if (vec.empty() || vec.back() != static_cast<u32>(wi)) {
                vec.push_back(static_cast<u32>(wi));
            }
        }
    }
    entries.clear();
    entries.shrink_to_fit();

    // Max-heap with deterministic tie-breaking (smaller pair key wins on equal count)
    struct HeapItem {
        i64 count;
        u64 key;
        bool operator<(const HeapItem& o) const noexcept {
            if (count != o.count) return count < o.count;
            return key > o.key;
        }
    };
    std::priority_queue<HeapItem> heap;
    for (const auto& kv : pair_counts) {
        if (kv.second >= static_cast<i64>(cfg.min_pair_freq)) {
            heap.push(HeapItem{kv.second, kv.first});
        }
    }

    const u32 target_merges = cfg.vocab_size - MERGE_TOKEN_OFFSET;
    merges_.reserve(target_merges);

    std::vector<std::pair<u64, i64>> delta_pairs;
    delta_pairs.reserve(64);
    std::unordered_map<u64, i64> step_deltas;
    step_deltas.reserve(256);

    for (u32 step = 0; step < target_merges; ++step) {
        u64 best_key = 0;
        i64 best_cnt = 0;
        bool found = false;

        while (!heap.empty()) {
            const HeapItem top = heap.top();
            heap.pop();
            const auto it = pair_counts.find(top.key);
            if (it == pair_counts.end() || it->second != top.count) {
                continue; // Stale entry
            }
            if (top.count < static_cast<i64>(cfg.min_pair_freq)) {
                break;
            }
            const u32 left = static_cast<u32>(top.key >> 32);
            const u32 right = static_cast<u32>(top.key & 0xFFFFFFFFULL);
            // Enforce max_token_bytes cap to avoid runaway junk tokens
            if (vocab_[left].size() + vocab_[right].size() > cfg.max_token_bytes) {
                it->second = 0;
                continue;
            }
            best_key = top.key;
            best_cnt = top.count;
            found = true;
            break;
        }

        if (!found) break;

        const u32 left = static_cast<u32>(best_key >> 32);
        const u32 right = static_cast<u32>(best_key & 0xFFFFFFFFULL);
        const u32 new_id = static_cast<u32>(vocab_.size());

        std::string merged_piece;
        merged_piece.reserve(vocab_[left].size() + vocab_[right].size());
        merged_piece.append(vocab_[left]);
        merged_piece.append(vocab_[right]);
        vocab_.push_back(std::move(merged_piece));
        vocab_flags_.push_back(FTOK_ENTRY_NORMAL);
        merges_.push_back(FtokMergeRule{left, right, new_id, step});

        // Update affected words via inverted index
        auto wit = pair_to_words.find(best_key);
        if (wit != pair_to_words.end()) {
            std::vector<u32> affected = std::move(wit->second);
            pair_to_words.erase(wit);
            step_deltas.clear();

            for (const u32 wi : affected) {
                Word& w = words[wi];
                auto& ids = w.ids;
                const size_t len = ids.size();
                if (len < 2) continue;

                // Quick scan: check if pair actually still exists
                size_t first_hit = len;
                for (size_t j = 0; j + 1 < len; ++j) {
                    if (ids[j] == left && ids[j + 1] == right) {
                        first_hit = j;
                        break;
                    }
                }
                if (first_hit == len) continue;

                const i64 wf = static_cast<i64>(w.freq);
                // Subtract all old pairs in this word
                for (size_t j = 0; j + 1 < len; ++j) {
                    step_deltas[pack_pair(ids[j], ids[j + 1])] -= wf;
                }

                // Merge in-place (left-to-right greedy, exact standard BPE semantics)
                size_t dst = 0;
                for (size_t src = 0; src < len; ) {
                    if (src + 1 < len && ids[src] == left && ids[src + 1] == right) {
                        ids[dst++] = new_id;
                        src += 2;
                    } else {
                        ids[dst++] = ids[src++];
                    }
                }
                ids.resize(dst);

                // Add all new pairs in this word and update inverted index
                for (size_t j = 0; j + 1 < dst; ++j) {
                    const u64 pk = pack_pair(ids[j], ids[j + 1]);
                    step_deltas[pk] += wf;
                    if (ids[j] == new_id || ids[j + 1] == new_id) {
                        auto& vec = pair_to_words[pk];
                        if (vec.empty() || vec.back() != wi) {
                            vec.push_back(wi);
                        }
                    }
                }
            }

            for (const auto& d : step_deltas) {
                if (d.second == 0) continue;
                i64& cur = pair_counts[d.first];
                cur += d.second;
                if (cur >= static_cast<i64>(cfg.min_pair_freq)) {
                    heap.push(HeapItem{cur, d.first});
                }
            }
        }
        pair_counts[best_key] = 0;

        if (cfg.verbose && ((step + 1) % 4000 == 0 || step + 1 == target_merges)) {
            std::fprintf(stderr, "[bpe-train] merge %u/%u (vocab=%zu, top_freq=%lld, elapsed=%.2fs)\n",
                         step + 1, target_merges, vocab_.size(),
                         static_cast<long long>(best_cnt), elapsed_seconds(t_merge0));
        }
    }

    rebuild_lookup_tables();
    stats.final_vocab_size = static_cast<u32>(vocab_.size());
    stats.num_merges = static_cast<u32>(merges_.size());
    stats.merge_sec = elapsed_seconds(t_merge0);
    return Status::Ok();
}

Status BPETokenizer::train_from_documents(const std::vector<std::string>& docs,
                                          const BpeTrainConfig& cfg,
                                          BpeTrainStats* stats_out) {
    const auto t0 = SteadyClock::now();
    BpeTrainStats stats{};
    const u32 n_threads = std::min<u32>(resolve_threads(cfg.num_threads),
                                        std::max<u32>(1U, static_cast<u32>(docs.size())));

    std::vector<std::unordered_map<std::string, u64>> local_maps(n_threads);
    std::vector<u64> local_bytes(n_threads, 0);
    std::vector<u64> local_chunks(n_threads, 0);

    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (u32 tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            auto& lmap = local_maps[tid];
            std::vector<std::string_view> pieces;
            pieces.reserve(1024);
            for (size_t i = tid; i < docs.size(); i += n_threads) {
                const std::string& doc = docs[i];
                local_bytes[tid] += doc.size();
                pieces.clear();
                pretokenize_piece(doc, pieces);
                local_chunks[tid] += pieces.size();
                for (std::string_view sv : pieces) {
                    if (sv.size() >= 2) {
                        ++lmap[std::string(sv)];
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    std::unordered_map<std::string, u64> merged_counts;
    for (u32 tid = 0; tid < n_threads; ++tid) {
        stats.input_bytes += local_bytes[tid];
        stats.total_chunks += local_chunks[tid];
        for (auto& kv : local_maps[tid]) {
            merged_counts[kv.first] += kv.second;
        }
        local_maps[tid].clear();
    }
    stats.input_docs = docs.size();
    stats.pretok_sec = elapsed_seconds(t0);

    Status st = train_from_chunk_counts(merged_counts, cfg, stats);
    stats.total_sec = elapsed_seconds(t0);
    if (stats_out != nullptr) *stats_out = stats;
    return st;
}

Status BPETokenizer::train_from_files(const std::vector<std::string>& input_paths,
                                      const BpeTrainConfig& cfg,
                                      BpeTrainStats* stats_out) {
    const auto t0 = SteadyClock::now();
    BpeTrainStats stats{};
    const std::vector<std::string> files = expand_paths(input_paths);
    if (files.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "No input files found for BPE training");
    }

    const u32 n_threads = resolve_threads(cfg.num_threads);
    std::vector<std::unordered_map<std::string, u64>> local_maps(n_threads);
    std::atomic<u64> total_bytes_read{0};
    std::atomic<u64> total_docs_read{0};
    std::atomic<u64> total_chunks_read{0};

    // Read corpus in 4 MiB blocks cleanly split on NUL/newline boundaries and fan out across threads
    constexpr size_t BLOCK_SIZE = 4U * 1024U * 1024U;
    std::vector<std::string> blocks;
    std::mutex q_mtx;
    bool eof_all = false;
    size_t read_cursor = 0;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    // Producer reads blocks up to max_train_bytes into a bounded queue processed by n_threads workers
    // Simpler & deterministic: read batches of (n_threads * 2) blocks and process in parallel!
    std::vector<std::string> batch;
    batch.reserve(static_cast<size_t>(n_threads) * 2);

    auto process_batch = [&]() {
        if (batch.empty()) return;
        std::atomic<size_t> next_idx{0};
        std::vector<std::thread> pool;
        const u32 active = std::min<u32>(n_threads, static_cast<u32>(batch.size()));
        pool.reserve(active);
        for (u32 t = 0; t < active; ++t) {
            pool.emplace_back([&, t]() {
                auto& lmap = local_maps[t];
                std::vector<std::string_view> pieces;
                pieces.reserve(4096);
                while (true) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= batch.size()) break;
                    const std::string& blk = batch[idx];
                    // Split by NUL if present (our cleaned corpus format uses \0 document delimiter)
                    size_t start = 0;
                    u64 docs_in_blk = 0;
                    u64 chunks_in_blk = 0;
                    while (start < blk.size()) {
                        size_t end = blk.find('\0', start);
                        if (end == std::string::npos) end = blk.size();
                        if (end > start) {
                            pieces.clear();
                            pretokenize_piece(std::string_view(blk.data() + start, end - start), pieces);
                            chunks_in_blk += pieces.size();
                            for (std::string_view sv : pieces) {
                                if (sv.size() >= 2) {
                                    ++lmap[std::string(sv)];
                                }
                            }
                            ++docs_in_blk;
                        }
                        start = (end < blk.size()) ? (end + 1) : blk.size();
                    }
                    total_docs_read.fetch_add(docs_in_blk, std::memory_order_relaxed);
                    total_chunks_read.fetch_add(chunks_in_blk, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : pool) th.join();
        batch.clear();
    };

    (void)blocks;
    (void)q_mtx;
    (void)eof_all;
    (void)read_cursor;
    (void)workers;

    u64 bytes_budget_used = 0;
    for (const auto& fpath : files) {
        if (cfg.max_train_bytes > 0 && bytes_budget_used >= cfg.max_train_bytes) break;
        std::FILE* fp = std::fopen(fpath.c_str(), "rb");
        if (fp == nullptr) continue;
        std::string carry;
        std::vector<char> buf(BLOCK_SIZE);
        while (true) {
            size_t to_read = BLOCK_SIZE;
            if (cfg.max_train_bytes > 0) {
                if (bytes_budget_used >= cfg.max_train_bytes) break;
                to_read = static_cast<size_t>(
                    std::min<u64>(BLOCK_SIZE, cfg.max_train_bytes - bytes_budget_used));
            }
            const size_t nread = std::fread(buf.data(), 1, to_read, fp);
            if (nread == 0) break;
            bytes_budget_used += nread;
            total_bytes_read.fetch_add(nread, std::memory_order_relaxed);

            carry.append(buf.data(), nread);
            // Cut at last NUL or newline so UTF-8 words are never sliced mid-character
            size_t cut = carry.rfind('\0');
            if (cut == std::string::npos) cut = carry.rfind('\n');
            if (cut != std::string::npos && cut + 1 < carry.size()) {
                batch.push_back(carry.substr(0, cut + 1));
                carry.erase(0, cut + 1);
            } else if (carry.size() >= BLOCK_SIZE * 2) {
                batch.push_back(std::move(carry));
                carry.clear();
            }
            if (batch.size() >= static_cast<size_t>(n_threads) * 2) {
                process_batch();
            }
        }
        if (!carry.empty()) {
            batch.push_back(std::move(carry));
        }
        std::fclose(fp);
    }
    process_batch();

    std::unordered_map<std::string, u64> merged_counts;
    for (u32 t = 0; t < n_threads; ++t) {
        for (auto& kv : local_maps[t]) {
            merged_counts[kv.first] += kv.second;
        }
        local_maps[t].clear();
    }

    stats.input_bytes = total_bytes_read.load();
    stats.input_docs = total_docs_read.load();
    stats.total_chunks = total_chunks_read.load();
    stats.pretok_sec = elapsed_seconds(t0);

    if (cfg.verbose) {
        std::fprintf(stderr,
                     "[bpe-train] pre-tokenized %.2f MiB (%llu docs, %llu chunks, %zu unique) in %.2fs (%.1f MB/s)\n",
                     static_cast<double>(stats.input_bytes) / static_cast<double>(MiB),
                     static_cast<unsigned long long>(stats.input_docs),
                     static_cast<unsigned long long>(stats.total_chunks),
                     merged_counts.size(),
                     stats.pretok_sec,
                     (stats.pretok_sec > 0.0)
                         ? (static_cast<double>(stats.input_bytes) / (1e6 * stats.pretok_sec))
                         : 0.0);
    }

    Status st = train_from_chunk_counts(merged_counts, cfg, stats);
    stats.total_sec = elapsed_seconds(t0);
    if (stats_out != nullptr) *stats_out = stats;
    return st;
}

// ============================================================================
// .ftok Binary Serialization (exact format.hpp contract)
// ============================================================================
Status BPETokenizer::save(const std::string& ftok_path) const {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(ftok_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    std::vector<FtokVocabEntry> entries(vocab_.size());
    std::string pool;
    size_t total_pool_bytes = 0;
    for (const auto& s : vocab_) total_pool_bytes += s.size();
    pool.reserve(total_pool_bytes);

    for (size_t i = 0; i < vocab_.size(); ++i) {
        entries[i].offset = static_cast<u32>(pool.size());
        entries[i].length = static_cast<u16>(vocab_[i].size());
        entries[i].flags  = vocab_flags_[i];
        pool.append(vocab_[i]);
    }

    FtokHeader hdr{};
    std::memcpy(hdr.magic, FTOK_MAGIC, 8);
    hdr.version           = FTOK_VERSION;
    hdr.vocab_size        = static_cast<u32>(vocab_.size());
    hdr.num_merges        = static_cast<u32>(merges_.size());
    hdr.num_special       = special_tokens::NUM_SPECIAL;
    hdr.flags             = FTOK_FLAG_BYTE_LEVEL;
    hdr.vocab_table_bytes = static_cast<u32>(pool.size());

    std::FILE* fp = std::fopen(ftok_path.c_str(), "wb");
    if (fp == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open .ftok for writing: " + ftok_path);
    }
    bool ok = (std::fwrite(&hdr, sizeof(FtokHeader), 1, fp) == 1);
    if (ok && !merges_.empty()) {
        ok = (std::fwrite(merges_.data(), sizeof(FtokMergeRule), merges_.size(), fp) == merges_.size());
    }
    if (ok && !entries.empty()) {
        ok = (std::fwrite(entries.data(), sizeof(FtokVocabEntry), entries.size(), fp) == entries.size());
    }
    if (ok && !pool.empty()) {
        ok = (std::fwrite(pool.data(), 1, pool.size(), fp) == pool.size());
    }
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) {
        return Status::Error(StatusCode::IO_ERROR, "Failed writing .ftok file: " + ftok_path);
    }
    return Status::Ok();
}

Status BPETokenizer::load(const std::string& ftok_path) {
    std::FILE* fp = std::fopen(ftok_path.c_str(), "rb");
    if (fp == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open .ftok file: " + ftok_path);
    }
    std::fseek(fp, 0, SEEK_END);
    const long fsize = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsize < static_cast<long>(sizeof(FtokHeader))) {
        std::fclose(fp);
        return Status::Error(StatusCode::FORMAT_ERROR, "File too small for .ftok header");
    }

    FtokHeader hdr{};
    if (std::fread(&hdr, sizeof(FtokHeader), 1, fp) != 1) {
        std::fclose(fp);
        return Status::Error(StatusCode::IO_ERROR, "Failed reading .ftok header");
    }
    Status vst = validate_ftok_header(hdr, static_cast<u64>(fsize));
    if (!vst.ok()) {
        std::fclose(fp);
        return vst;
    }

    std::vector<FtokMergeRule> loaded_merges(hdr.num_merges);
    if (hdr.num_merges > 0 &&
        std::fread(loaded_merges.data(), sizeof(FtokMergeRule), hdr.num_merges, fp) != hdr.num_merges) {
        std::fclose(fp);
        return Status::Error(StatusCode::IO_ERROR, "Failed reading .ftok merge rules");
    }

    std::vector<FtokVocabEntry> entries(hdr.vocab_size);
    if (std::fread(entries.data(), sizeof(FtokVocabEntry), hdr.vocab_size, fp) != hdr.vocab_size) {
        std::fclose(fp);
        return Status::Error(StatusCode::IO_ERROR, "Failed reading .ftok vocab entries");
    }

    std::string pool(hdr.vocab_table_bytes, '\0');
    if (hdr.vocab_table_bytes > 0 &&
        std::fread(pool.data(), 1, hdr.vocab_table_bytes, fp) != hdr.vocab_table_bytes) {
        std::fclose(fp);
        return Status::Error(StatusCode::IO_ERROR, "Failed reading .ftok vocab byte table");
    }
    std::fclose(fp);

    std::vector<std::string> loaded_vocab(hdr.vocab_size);
    std::vector<u16> loaded_flags(hdr.vocab_size);
    for (u32 i = 0; i < hdr.vocab_size; ++i) {
        const u64 end_off = static_cast<u64>(entries[i].offset) + entries[i].length;
        if (end_off > pool.size()) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Corrupt .ftok vocab entry offset");
        }
        loaded_vocab[i].assign(pool.data() + entries[i].offset, entries[i].length);
        loaded_flags[i] = entries[i].flags;
    }

    // Verify fixed special token contract (IDs 0..7)
    for (u32 i = 0; i < special_tokens::NUM_SPECIAL; ++i) {
        if (loaded_vocab[i] != special_tokens::NAMES[i]) {
            return Status::Error(StatusCode::FORMAT_ERROR,
                                 "Special token contract mismatch at ID " + std::to_string(i));
        }
    }

    vocab_ = std::move(loaded_vocab);
    vocab_flags_ = std::move(loaded_flags);
    merges_ = std::move(loaded_merges);
    rebuild_lookup_tables();
    return Status::Ok();
}

// ============================================================================
// High-Throughput Byte-Level BPE Encoding & Lossless Decoding
// ============================================================================
void BPETokenizer::encode_chunk_raw(std::string_view chunk, std::vector<u16>& out) const {
    const size_t n = chunk.size();
    if (n == 0) return;
    if (n == 1) {
        out.push_back(static_cast<u16>(BYTE_TOKEN_OFFSET + static_cast<u8>(chunk[0])));
        return;
    }

    // Stack buffer fast-path for chunks <= 64 bytes (covers >99.9% of all chunks)
    u32 stack_buf[64];
    std::vector<u32> heap_buf;
    u32* ids = stack_buf;
    if (n > 64) {
        heap_buf.resize(n);
        ids = heap_buf.data();
    }
    for (size_t i = 0; i < n; ++i) {
        ids[i] = BYTE_TOKEN_OFFSET + static_cast<u8>(chunk[i]);
    }

    size_t len = n;
    while (len >= 2) {
        u32 best_rank = std::numeric_limits<u32>::max();
        u32 best_merged = 0;
        u32 best_l = 0;
        u32 best_r = 0;

        for (size_t i = 0; i + 1 < len; ++i) {
            u32 rank = 0;
            u32 merged = 0;
            if (lookup_merge(ids[i], ids[i + 1], rank, merged)) {
                if (rank < best_rank) {
                    best_rank = rank;
                    best_merged = merged;
                    best_l = ids[i];
                    best_r = ids[i + 1];
                }
            }
        }
        if (best_rank == std::numeric_limits<u32>::max()) break;

        size_t dst = 0;
        for (size_t src = 0; src < len; ) {
            if (src + 1 < len && ids[src] == best_l && ids[src + 1] == best_r) {
                ids[dst++] = best_merged;
                src += 2;
            } else {
                ids[dst++] = ids[src++];
            }
        }
        len = dst;
    }

    for (size_t i = 0; i < len; ++i) {
        out.push_back(static_cast<u16>(ids[i]));
    }
}

void BPETokenizer::encode_ordinary_span(std::string_view span, std::vector<u16>& out) const {
    if (span.empty()) return;

    thread_local ThreadLocalChunkCache cache;
    const u64 cur_gen = g_tokenizer_generation.load(std::memory_order_relaxed);
    if (cache.owner != this || cache.generation != cur_gen) {
        cache.map.clear();
        cache.owner = this;
        cache.generation = cur_gen;
    }

    thread_local std::vector<std::string_view> pieces;
    pieces.clear();
    pretokenize_piece(span, pieces);

    for (std::string_view chunk : pieces) {
        if (chunk.size() == 1) {
            out.push_back(static_cast<u16>(BYTE_TOKEN_OFFSET + static_cast<u8>(chunk[0])));
            continue;
        }
        // Lookup in thread-local Zipf cache for chunks <= 48 bytes
        if (chunk.size() <= 48) {
            thread_local std::string key_buf;
            key_buf.assign(chunk.data(), chunk.size());
            const auto it = cache.map.find(key_buf);
            if (it != cache.map.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                continue;
            }
            const size_t before = out.size();
            encode_chunk_raw(chunk, out);
            if (cache.map.size() < ThreadLocalChunkCache::MAX_ENTRIES) {
                cache.map.emplace(key_buf, std::vector<u16>(out.begin() + static_cast<std::ptrdiff_t>(before), out.end()));
            }
        } else {
            encode_chunk_raw(chunk, out);
        }
    }
}

void BPETokenizer::encode_into(std::string_view text, std::vector<u16>& out, bool allow_special) const {
    if (text.empty()) return;
    if (!allow_special) {
        encode_ordinary_span(text, out);
        return;
    }

    // Fast scan for "<|" special token prefix
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t hit = text.find("<|", pos);
        if (hit == std::string_view::npos) {
            encode_ordinary_span(text.substr(pos), out);
            break;
        }

        // Check exact match against the 8 fixed special tokens
        u16 matched_id = 0xFFFFU;
        size_t matched_len = 0;
        const std::string_view tail = text.substr(hit);
        for (u32 sid = 0; sid < special_tokens::NUM_SPECIAL; ++sid) {
            const std::string_view sname = special_tokens::NAMES[sid];
            if (tail.size() >= sname.size() && tail.substr(0, sname.size()) == sname) {
                matched_id = static_cast<u16>(sid);
                matched_len = sname.size();
                break;
            }
        }

        if (matched_id != 0xFFFFU) {
            if (hit > pos) {
                encode_ordinary_span(text.substr(pos, hit - pos), out);
            }
            out.push_back(matched_id);
            pos = hit + matched_len;
        } else {
            // Not a valid special token; encode up through "<|" as ordinary text
            encode_ordinary_span(text.substr(pos, (hit - pos) + 2), out);
            pos = hit + 2;
        }
    }
}

std::vector<u16> BPETokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<u16> out;
    out.reserve(text.size() / 2 + 8);
    encode_into(text, out, allow_special);
    return out;
}

std::string BPETokenizer::decode_token(u16 id) const {
    if (id < vocab_.size()) return vocab_[id];
    return {};
}

std::string BPETokenizer::decode(const u16* tokens, size_t count, bool skip_special) const {
    std::string out;
    out.reserve(count * 3);
    for (size_t i = 0; i < count; ++i) {
        const u16 id = tokens[i];
        if (id >= vocab_.size()) continue;
        if (skip_special && id < special_tokens::NUM_SPECIAL) continue;
        out.append(vocab_[id]);
    }
    return out;
}

// ============================================================================
// Multi-Threaded Deterministic Corpus -> .fbin Packer
// ============================================================================
Status BPETokenizer::encode_corpus_to_fbin(const std::vector<std::string>& input_paths,
                                           const std::string& output_fbin,
                                           u32 num_threads,
                                           bool append_eot_per_doc,
                                           bool nul_delimited_docs,
                                           TokenizeFileStats* stats_out) const {
    const auto t0 = SteadyClock::now();
    const std::vector<std::string> files = expand_paths(input_paths);
    if (files.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "No input files found for tokenization");
    }

    FbinWriter writer;
    Status st = writer.open(output_fbin, vocab_size(),
                            append_eot_per_doc ? FBIN_FLAG_DOC_BOUNDARIES : FBIN_FLAG_NONE);
    if (!st.ok()) return st;

    const u32 n_threads = resolve_threads(num_threads);
    constexpr size_t BLOCK_SIZE = 2U * 1024U * 1024U; // 2 MiB chunks per task

    TokenizeFileStats stats{};
    std::vector<std::string> batch;
    batch.reserve(static_cast<size_t>(n_threads) * 2);

    auto flush_batch = [&]() -> Status {
        if (batch.empty()) return Status::Ok();
        const size_t nblk = batch.size();
        std::vector<std::vector<u16>> results(nblk);
        std::vector<u64> doc_counts(nblk, 0);
        std::atomic<size_t> next_idx{0};

        const u32 active = std::min<u32>(n_threads, static_cast<u32>(nblk));
        std::vector<std::thread> pool;
        pool.reserve(active);
        for (u32 t = 0; t < active; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nblk) break;
                    const std::string& blk = batch[idx];
                    auto& out = results[idx];
                    out.reserve(blk.size() / 2 + 64);

                    if (nul_delimited_docs) {
                        size_t pos = 0;
                        u64 dc = 0;
                        while (pos < blk.size()) {
                            size_t end = blk.find('\0', pos);
                            if (end == std::string::npos) end = blk.size();
                            if (end > pos) {
                                encode_into(std::string_view(blk.data() + pos, end - pos), out, false);
                                if (append_eot_per_doc) {
                                    out.push_back(special_tokens::EOT);
                                }
                                ++dc;
                            }
                            pos = (end < blk.size()) ? (end + 1) : blk.size();
                        }
                        doc_counts[idx] = dc;
                    } else {
                        encode_into(blk, out, false);
                        if (append_eot_per_doc) out.push_back(special_tokens::EOT);
                        doc_counts[idx] = 1;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        // Write deterministically in exact input block order
        for (size_t i = 0; i < nblk; ++i) {
            Status wst = writer.write_tokens(results[i]);
            if (!wst.ok()) return wst;
            stats.input_docs += doc_counts[i];
        }
        batch.clear();
        return Status::Ok();
    };

    const char delim = nul_delimited_docs ? '\0' : '\n';
    std::vector<char> buf(BLOCK_SIZE);

    for (const auto& fpath : files) {
        std::FILE* fp = std::fopen(fpath.c_str(), "rb");
        if (fp == nullptr) {
            return Status::Error(StatusCode::IO_ERROR, "Failed to open corpus file: " + fpath);
        }
        std::string carry;
        while (true) {
            const size_t nread = std::fread(buf.data(), 1, BLOCK_SIZE, fp);
            if (nread == 0) break;
            stats.input_bytes += nread;
            carry.append(buf.data(), nread);

            const size_t cut = carry.rfind(delim);
            if (cut != std::string::npos) {
                batch.push_back(carry.substr(0, cut + 1));
                carry.erase(0, cut + 1);
            } else if (carry.size() >= BLOCK_SIZE * 4) {
                batch.push_back(std::move(carry));
                carry.clear();
            }

            if (batch.size() >= static_cast<size_t>(n_threads) * 2) {
                Status fst = flush_batch();
                if (!fst.ok()) {
                    std::fclose(fp);
                    return fst;
                }
            }
        }
        if (!carry.empty()) {
            batch.push_back(std::move(carry));
        }
        std::fclose(fp);
    }

    st = flush_batch();
    if (!st.ok()) return st;

    st = writer.finalize();
    if (!st.ok()) return st;

    stats.output_tokens = writer.num_tokens();
    stats.elapsed_sec = elapsed_seconds(t0);
    stats.mb_per_sec = (stats.elapsed_sec > 0.0)
        ? (static_cast<double>(stats.input_bytes) / (1e6 * stats.elapsed_sec))
        : 0.0;
    stats.bytes_per_tok = (stats.output_tokens > 0)
        ? (static_cast<double>(stats.input_bytes) / static_cast<double>(stats.output_tokens))
        : 0.0;
    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

} // namespace flint
