#include "data_pipeline.hpp"
#include "format_readers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flint {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline f64 elapsed_sec(SteadyClock::time_point t0) {
    return std::chrono::duration<f64>(SteadyClock::now() - t0).count();
}

inline u32 resolve_threads(u32 req) {
    if (req > 0) return req;
    const u32 hw = std::thread::hardware_concurrency();
    return hw > 0 ? hw : 4U;
}

inline u64 splitmix64(u64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline u64 hash64_seeded(const char* data, size_t len, u64 seed) noexcept {
    u64 h = seed ^ (static_cast<u64>(len) * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        u64 w = 0;
        std::memcpy(&w, data + i, 8);
        h ^= splitmix64(w);
        h = (h << 27) | (h >> 37);
        h = h * 5ULL + 0x52dce729ULL;
        i += 8;
    }
    u64 tail = 0;
    for (size_t k = 0; i + k < len; ++k) {
        tail |= static_cast<u64>(static_cast<u8>(data[i + k])) << (k * 8U);
    }
    h ^= splitmix64(tail ^ 0x517cc1b727220a95ULL);
    return splitmix64(h);
}

// Lowercase & collapse whitespace for canonical exact/13-gram hashing
std::string canonicalize_for_hash(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    bool last_sp = true;
    for (unsigned char c : text) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            if (!last_sp) {
                out.push_back(' ');
                last_sp = true;
            }
        } else {
            out.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c + 32) : c));
            last_sp = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

// Extract normalized word/CJK tokens for 13-gram benchmark decontamination
void extract_decontam_tokens(const std::string& text, std::vector<std::string>& tokens) {
    tokens.clear();
    const u8* p = reinterpret_cast<const u8*>(text.data());
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        const u8 b0 = p[i];
        if (b0 < 0x80U) {
            if (std::isalnum(b0)) {
                const size_t start = i;
                std::string tok;
                while (i < n && p[i] < 0x80U && std::isalnum(p[i])) {
                    const u8 c = p[i++];
                    tok.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c + 32) : c));
                }
                (void)start;
                tokens.push_back(std::move(tok));
            } else {
                ++i;
            }
        } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < n) {
            // 3-byte UTF-8 (covers CJK ideographs)
            tokens.emplace_back(reinterpret_cast<const char*>(p + i), 3);
            i += 3;
        } else {
            ++i;
        }
    }
}

void index_13grams(const std::string& text, std::unordered_set<u64>& out_set) {
    std::vector<std::string> toks;
    extract_decontam_tokens(text, toks);
    constexpr size_t N = 13;
    if (toks.size() < N) return;
    std::vector<u64> th(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        th[i] = hash64_seeded(toks[i].data(), toks[i].size(), 0x13131313ULL);
    }
    for (size_t i = 0; i + N <= th.size(); ++i) {
        u64 h = 0x243f6a8885a308d3ULL;
        for (size_t k = 0; k < N; ++k) {
            h = splitmix64(h ^ (th[i + k] + static_cast<u64>(k) * 0x9e3779b97f4a7c15ULL));
        }
        out_set.insert(h);
    }
}

bool doc_matches_13gram(const std::string& text, const std::unordered_set<u64>& eval_ngrams) {
    if (eval_ngrams.empty()) return false;
    std::vector<std::string> toks;
    extract_decontam_tokens(text, toks);
    constexpr size_t N = 13;
    if (toks.size() < N) return false;
    std::vector<u64> th(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        th[i] = hash64_seeded(toks[i].data(), toks[i].size(), 0x13131313ULL);
    }
    for (size_t i = 0; i + N <= th.size(); ++i) {
        u64 h = 0x243f6a8885a308d3ULL;
        for (size_t k = 0; k < N; ++k) {
            h = splitmix64(h ^ (th[i + k] + static_cast<u64>(k) * 0x9e3779b97f4a7c15ULL));
        }
        if (eval_ngrams.find(h) != eval_ngrams.end()) {
            return true;
        }
    }
    return false;
}

struct Hash128 {
    u64 hi;
    u64 lo;
    bool operator==(const Hash128& o) const noexcept { return hi == o.hi && lo == o.lo; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.hi ^ splitmix64(h.lo));
    }
};

// 4-Band 16-bit LSH index over 64-bit SimHash:
// By Pigeonhole Principle, any two 64-bit fingerprints with Hamming distance <= 3
// MUST share at least one identical 16-bit band! (100% recall for Hamming <= 3!)
class SimHashLshIndex {
public:
    SimHashLshIndex() {
        for (auto& band : bands_) {
            band.resize(65536);
        }
    }

    // Returns true if a near-duplicate within max_hamming already exists; otherwise inserts fp.
    bool check_and_insert(u64 fp, u32 max_hamming) {
        const u16 keys[4] = {
            static_cast<u16>(fp & 0xFFFFU),
            static_cast<u16>((fp >> 16) & 0xFFFFU),
            static_cast<u16>((fp >> 32) & 0xFFFFU),
            static_cast<u16>((fp >> 48) & 0xFFFFU)
        };

        for (int b = 0; b < 4; ++b) {
            const auto& bucket = bands_[static_cast<size_t>(b)][keys[b]];
            for (const u64 existing : bucket) {
                if (static_cast<u32>(std::popcount(fp ^ existing)) <= max_hamming) {
                    return true;
                }
            }
        }

        // Cap per-bucket length slightly to guarantee O(1) bounded memory/latency on pathological hashes
        for (int b = 0; b < 4; ++b) {
            auto& bucket = bands_[static_cast<size_t>(b)][keys[b]];
            if (bucket.size() < 256) {
                bucket.push_back(fp);
            }
        }
        return false;
    }

private:
    std::array<std::vector<std::vector<u64>>, 4> bands_;
};

void load_eval_decontam_ngrams(const std::vector<std::string>& paths, std::unordered_set<u64>& out) {
    namespace fs = std::filesystem;
    std::vector<std::string> files;
    for (const auto& p : paths) {
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            for (const auto& e : fs::recursive_directory_iterator(p, ec)) {
                if (e.is_regular_file(ec)) files.push_back(e.path().string());
            }
        } else if (fs::is_regular_file(p, ec)) {
            files.push_back(p);
        }
    }

    for (const auto& f : files) {
        if (f.size() >= 6 && f.substr(f.size() - 6) == ".jsonl") {
            (void)stream_json_records(f, [&](const JsonValue& rec) {
                if (!rec.is_object()) return true;
                for (const char* k : {"ctx", "question", "goal", "sol1", "sol2", "text"}) {
                    const std::string v = rec.get_string(k);
                    if (!v.empty()) index_13grams(v, out);
                }
                const JsonValue* ends = rec.get("endings");
                if (ends && ends->is_array()) {
                    for (const auto& e : ends->arr_val) {
                        if (e.is_string()) index_13grams(e.str_val, out);
                    }
                }
                return true;
            });
        } else if (f.size() >= 4 && f.substr(f.size() - 4) == ".txt") {
            std::ifstream ifs(f, std::ios::binary);
            std::string line;
            while (std::getline(ifs, line)) {
                if (line.size() >= 32) index_13grams(line, out);
            }
        }
    }
}

} // namespace

void compute_exact_hash128(const std::string& text, u64& hi, u64& lo) {
    const std::string canon = canonicalize_for_hash(text);
    hi = hash64_seeded(canon.data(), canon.size(), 0x243f6a8885a308d3ULL);
    lo = hash64_seeded(canon.data(), canon.size(), 0x13198a2e03707344ULL);
}

u64 compute_simhash64(const std::string& text) {
    const std::string canon = canonicalize_for_hash(text);
    std::array<i32, 64> acc{};
    acc.fill(0);

    // Build overlapping 9-byte character shingles across up to first 16 KiB (fast & bilingual)
    const size_t limit = std::min<size_t>(canon.size(), 16384);
    constexpr size_t W = 9;
    constexpr size_t STEP = 3;

    if (limit < W) {
        return hash64_seeded(canon.data(), canon.size(), 0x73696d68617368ULL);
    }

    for (size_t i = 0; i + W <= limit; i += STEP) {
        const u64 h = hash64_seeded(canon.data() + i, W, 0x73696d68617368ULL);
        for (int bit = 0; bit < 64; ++bit) {
            if ((h >> bit) & 1ULL) {
                acc[static_cast<size_t>(bit)] += 1;
            } else {
                acc[static_cast<size_t>(bit)] -= 1;
            }
        }
    }

    u64 fp = 0;
    for (int bit = 0; bit < 64; ++bit) {
        if (acc[static_cast<size_t>(bit)] > 0) {
            fp |= (1ULL << bit);
        }
    }
    return fp;
}

Status run_dedup(const std::vector<std::string>& input_fdocs,
                 const std::string& output_fdoc,
                 const DedupConfig& cfg,
                 DedupStats* stats_out) {
    const auto t0 = SteadyClock::now();
    if (input_fdocs.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "No input .fdoc files for dedup");
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_fdoc);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    std::FILE* out_fp = std::fopen(output_fdoc.c_str(), "wb");
    if (out_fp == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open dedup output: " + output_fdoc);
    }

    DedupStats stats{};
    std::unordered_set<u64> eval_ngrams;
    if (!cfg.eval_decontam_paths.empty()) {
        load_eval_decontam_ngrams(cfg.eval_decontam_paths, eval_ngrams);
        stats.eval_ngrams_indexed = eval_ngrams.size();
        if (cfg.verbose) {
            std::fprintf(stderr, "[dedup] indexed %llu eval 13-grams for decontamination\n",
                         static_cast<unsigned long long>(stats.eval_ngrams_indexed));
        }
    }

    std::unordered_set<Hash128, Hash128Hasher> seen_exact;
    seen_exact.reserve(1024 * 1024);
    SimHashLshIndex simhash_index;

    const u32 n_threads = resolve_threads(cfg.num_threads);
    constexpr size_t BATCH_DOCS = 8192;
    std::vector<std::string> batch;
    batch.reserve(BATCH_DOCS);

    struct DocFingerprints {
        Hash128 exact{};
        u64 simhash = 0;
        bool contaminated = false;
    };

    auto process_batch = [&]() {
        if (batch.empty()) return;
        const size_t n = batch.size();
        std::vector<DocFingerprints> fps(n);
        std::atomic<size_t> cursor{0};

        const u32 active = std::min<u32>(n_threads, static_cast<u32>(n));
        std::vector<std::thread> pool;
        pool.reserve(active);
        for (u32 t = 0; t < active; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    const size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n) break;
                    const std::string& doc = batch[idx];
                    if (cfg.enable_exact) {
                        compute_exact_hash128(doc, fps[idx].exact.hi, fps[idx].exact.lo);
                    }
                    if (cfg.enable_near_simhash) {
                        fps[idx].simhash = compute_simhash64(doc);
                    }
                    if (!eval_ngrams.empty()) {
                        fps[idx].contaminated = doc_matches_13gram(doc, eval_ngrams);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        std::string write_buf;
        write_buf.reserve(4 * 1024 * 1024);
        for (size_t i = 0; i < n; ++i) {
            const std::string& doc = batch[i];
            ++stats.input_docs;
            stats.input_bytes += doc.size();

            if (fps[i].contaminated) {
                ++stats.drop_decontaminated;
                continue;
            }
            if (cfg.enable_exact && !seen_exact.insert(fps[i].exact).second) {
                ++stats.drop_exact_dup;
                continue;
            }
            if (cfg.enable_near_simhash &&
                simhash_index.check_and_insert(fps[i].simhash, cfg.simhash_max_hamming)) {
                ++stats.drop_near_simhash;
                continue;
            }

            ++stats.kept_docs;
            stats.kept_bytes += doc.size();
            write_buf.append(doc);
            write_buf.push_back('\0');
        }
        if (!write_buf.empty()) {
            std::fwrite(write_buf.data(), 1, write_buf.size(), out_fp);
        }
        batch.clear();
    };

    for (const auto& fpath : input_fdocs) {
        Status st = stream_documents_from_file(fpath, "text", [&](std::string&& doc) {
            batch.push_back(std::move(doc));
            if (batch.size() >= BATCH_DOCS) {
                process_batch();
            }
            return true;
        });
        if (!st.ok()) {
            std::fclose(out_fp);
            return st;
        }
    }
    process_batch();
    std::fclose(out_fp);

    stats.elapsed_sec = elapsed_sec(t0);
    stats.mb_per_sec = (stats.elapsed_sec > 0.0)
        ? (static_cast<double>(stats.input_bytes) / (1e6 * stats.elapsed_sec))
        : 0.0;

    if (cfg.verbose) {
        std::fprintf(stderr,
                     "[dedup] in=%llu docs (%.1f MiB) -> kept=%llu docs (%.1f MiB) | "
                     "exact_dup=%llu near_simhash=%llu decontam=%llu | %.1f MB/s (%.2fs)\n",
                     static_cast<unsigned long long>(stats.input_docs),
                     static_cast<double>(stats.input_bytes) / static_cast<double>(MiB),
                     static_cast<unsigned long long>(stats.kept_docs),
                     static_cast<double>(stats.kept_bytes) / static_cast<double>(MiB),
                     static_cast<unsigned long long>(stats.drop_exact_dup),
                     static_cast<unsigned long long>(stats.drop_near_simhash),
                     static_cast<unsigned long long>(stats.drop_decontaminated),
                     stats.mb_per_sec, stats.elapsed_sec);
    }

    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

} // namespace flint
