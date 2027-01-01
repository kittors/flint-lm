#include "data_pipeline.hpp"
#include "format_readers.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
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

inline u64 fnv1a_64(const char* data, size_t len) noexcept {
    u64 h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<u8>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Validate & normalize UTF-8, strip NUL / invalid bytes / C0 control chars (keep \n and \t),
// normalize CRLF -> LF, collapse >=3 consecutive blank lines to 2.
bool normalize_utf8_and_whitespace(const std::string& raw,
                                   std::string& out,
                                   u32& out_total_cp,
                                   u32& out_latin_cp,
                                   u32& out_cjk_cp,
                                   u32& out_digit_cp,
                                   u32& out_symbol_cp,
                                   u32& out_code_signals) {
    out.clear();
    out.reserve(raw.size());

    const u8* p = reinterpret_cast<const u8*>(raw.data());
    const size_t n = raw.size();
    size_t i = 0;
    u32 bad_bytes = 0;
    u32 consecutive_nl = 0;

    out_total_cp = 0;
    out_latin_cp = 0;
    out_cjk_cp = 0;
    out_digit_cp = 0;
    out_symbol_cp = 0;
    out_code_signals = 0;

    while (i < n) {
        const u8 b0 = p[i];
        if (b0 < 0x80U) {
            ++i;
            if (b0 == '\r') {
                if (i < n && p[i] == '\n') ++i;
                if (++consecutive_nl <= 2) out.push_back('\n');
                continue;
            }
            if (b0 == '\n') {
                if (++consecutive_nl <= 2) out.push_back('\n');
                continue;
            }
            if (b0 == '\t' || b0 == ' ') {
                consecutive_nl = 0;
                out.push_back(static_cast<char>(b0));
                continue;
            }
            if (b0 < 0x20U || b0 == 0x7FU) {
                ++bad_bytes;
                continue; // Strip control chars & NUL
            }
            consecutive_nl = 0;
            out.push_back(static_cast<char>(b0));
            ++out_total_cp;
            if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z')) {
                ++out_latin_cp;
            } else if (b0 >= '0' && b0 <= '9') {
                ++out_digit_cp;
            } else {
                ++out_symbol_cp;
                if (b0 == '{' || b0 == '}' || b0 == ';' || b0 == '_' || b0 == '(' || b0 == ')') {
                    ++out_code_signals;
                }
            }
            continue;
        }

        // Multi-byte UTF-8 decode & strict validation
        u32 cp = 0;
        size_t len = 0;
        if ((b0 & 0xE0U) == 0xC0U && i + 1 < n && (p[i + 1] & 0xC0U) == 0x80U) {
            cp = ((b0 & 0x1FU) << 6) | (p[i + 1] & 0x3FU);
            if (cp >= 0x80U) len = 2;
        } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < n &&
                   (p[i + 1] & 0xC0U) == 0x80U && (p[i + 2] & 0xC0U) == 0x80U) {
            cp = ((b0 & 0x0FU) << 12) | ((p[i + 1] & 0x3FU) << 6) | (p[i + 2] & 0x3FU);
            if (cp >= 0x800U && (cp < 0xD800U || cp > 0xDFFFU)) len = 3;
        } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < n &&
                   (p[i + 1] & 0xC0U) == 0x80U && (p[i + 2] & 0xC0U) == 0x80U &&
                   (p[i + 3] & 0xC0U) == 0x80U) {
            cp = ((b0 & 0x07U) << 18) | ((p[i + 1] & 0x3FU) << 12)
               | ((p[i + 2] & 0x3FU) << 6) | (p[i + 3] & 0x3FU);
            if (cp >= 0x10000U && cp <= 0x10FFFFU) len = 4;
        }

        if (len == 0) {
            ++bad_bytes;
            ++i;
            continue;
        }

        // Strip BOM / zero-width junk
        if (cp == 0xFEFFU || cp == 0x200BU || cp == 0x200CU || cp == 0x200DU) {
            i += len;
            continue;
        }
        // Normalize NBSP / ideographic space to regular space when outside CJK
        if (cp == 0x00A0U) {
            out.push_back(' ');
            i += len;
            continue;
        }

        consecutive_nl = 0;
        out.append(reinterpret_cast<const char*>(p + i), len);
        i += len;
        ++out_total_cp;

        if ((cp >= 0x4E00U && cp <= 0x9FFFU) || (cp >= 0x3400U && cp <= 0x4DBFU) ||
            (cp >= 0xF900U && cp <= 0xFAFFU)) {
            ++out_cjk_cp;
        } else if ((cp >= 0x00C0U && cp <= 0x02AFU) || (cp >= 0x0370U && cp <= 0x052FU)) {
            ++out_latin_cp;
        } else {
            ++out_symbol_cp;
        }
    }

    // Trim leading/trailing whitespace
    size_t l = 0;
    while (l < out.size() && (out[l] == ' ' || out[l] == '\t' || out[l] == '\n')) ++l;
    size_t r = out.size();
    while (r > l && (out[r - 1] == ' ' || out[r - 1] == '\t' || out[r - 1] == '\n')) --r;
    if (l > 0 || r < out.size()) {
        out = out.substr(l, r - l);
    }

    // Reject severely corrupted binary/non-UTF-8 blobs (>5% invalid bytes)
    if (n > 0 && static_cast<f64>(bad_bytes) / static_cast<f64>(n) > 0.05) {
        return false;
    }
    return !out.empty();
}

// Fast linear-time PII scrubber (emails, China 11-digit mobile numbers, 18-digit ID numbers)
u64 scrub_pii_inplace(std::string& s) {
    u64 count = 0;
    std::string out;
    out.reserve(s.size());

    const auto is_email_char = [](unsigned char c) {
        return std::isalnum(c) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-';
    };

    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        // 1. Email detection around '@'
        if (s[i] == '@' && !out.empty() && i + 3 < n) {
            // Walk back into `out` to find local-part start
            size_t local_len = 0;
            while (local_len < out.size() && local_len < 64 &&
                   is_email_char(static_cast<unsigned char>(out[out.size() - 1 - local_len]))) {
                ++local_len;
            }
            size_t dom_end = i + 1;
            bool has_dot = false;
            while (dom_end < n && (dom_end - i) < 128) {
                const unsigned char c = static_cast<unsigned char>(s[dom_end]);
                if (std::isalnum(c) || c == '-' || c == '.') {
                    if (c == '.') has_dot = true;
                    ++dom_end;
                } else {
                    break;
                }
            }
            if (local_len >= 2 && has_dot && dom_end > i + 4 && s[dom_end - 1] != '.') {
                out.resize(out.size() - local_len);
                out.append("<EMAIL>");
                i = dom_end;
                ++count;
                continue;
            }
        }

        // 2. Numeric PII (18-digit CN ID or 11-digit CN mobile 1[3-9]xxxxxxxxx)
        if (s[i] >= '0' && s[i] <= '9') {
            const bool prev_is_digit = (i > 0 && std::isdigit(static_cast<unsigned char>(s[i - 1])));
            if (!prev_is_digit) {
                size_t j = i;
                while (j < n && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
                const size_t dlen = j - i;
                const bool next_is_x = (dlen == 17 && j < n && (s[j] == 'X' || s[j] == 'x'));
                if ((dlen == 18 || next_is_x) && (s[i] >= '1' && s[i] <= '8')) {
                    const size_t end = next_is_x ? (j + 1) : j;
                    if (end == n || !std::isalnum(static_cast<unsigned char>(s[end]))) {
                        out.append("<ID_NUM>");
                        i = end;
                        ++count;
                        continue;
                    }
                }
                if (dlen == 11 && s[i] == '1' && (s[i + 1] >= '3' && s[i + 1] <= '9')) {
                    if (j == n || !std::isalnum(static_cast<unsigned char>(s[j]))) {
                        out.append("<PHONE>");
                        i = j;
                        ++count;
                        continue;
                    }
                }
            }
        }

        out.push_back(s[i++]);
    }

    if (count > 0) {
        s = std::move(out);
    }
    return count;
}

bool contains_excessive_boilerplate(const std::string& s) {
    // Fast case-insensitive check for classic low-value web spam / cookie banners
    static const char* kSpamNeedles[] = {
        "accept all cookies", "we use cookies to", "enable javascript to view",
        "404 page not found", "403 forbidden", "please turn on javascript",
        "all rights reserved. privacy policy", "本站仅提供存储服务",
        "点击查看更多精彩内容", "扫码关注公众号", "免责声明：本文仅代表作者",
        "本文由第三方自动采集"
    };
    std::string lower_head;
    const size_t scan_len = std::min<size_t>(s.size(), 4096);
    lower_head.resize(scan_len);
    for (size_t i = 0; i < scan_len; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        lower_head[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + 32) : c);
    }

    int hits = 0;
    for (const char* needle : kSpamNeedles) {
        if (lower_head.find(needle) != std::string::npos) {
            ++hits;
            if (hits >= 2 || s.size() < 400) return true;
        }
    }

    // Excessive URL density (> 4 URLs per 500 bytes)
    size_t url_hits = 0;
    size_t pos = 0;
    while ((pos = lower_head.find("http://", pos)) != std::string::npos) { ++url_hits; pos += 7; }
    pos = 0;
    while ((pos = lower_head.find("https://", pos)) != std::string::npos) { ++url_hits; pos += 8; }
    if (url_hits >= 8 && (static_cast<f64>(url_hits * 40) / static_cast<f64>(scan_len)) > 0.35) {
        return true;
    }
    return false;
}

bool has_excessive_repetition(const std::string& s, const CleanConfig& cfg) {
    // 1. Line-level duplication ratio (ignore short lines <= 16 bytes)
    std::unordered_set<u64> seen_lines;
    u64 long_lines = 0;
    u64 dup_lines = 0;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find('\n', start);
        if (end == std::string::npos) end = s.size();
        const size_t len = end - start;
        if (len >= 20) {
            ++long_lines;
            const u64 h = fnv1a_64(s.data() + start, len);
            if (!seen_lines.insert(h).second) {
                ++dup_lines;
            }
        }
        start = (end < s.size()) ? (end + 1) : s.size();
    }
    if (long_lines >= 6 &&
        static_cast<f64>(dup_lines) / static_cast<f64>(long_lines) > cfg.max_dup_line_ratio) {
        return true;
    }

    // 2. Character run check (e.g. "==================" or "哈哈哈哈哈哈哈哈哈哈哈哈")
    u32 max_char_run = 1;
    u32 cur_run = 1;
    for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] == s[i - 1] && s[i] != ' ' && s[i] != '\t' && s[i] != '\n') {
            ++cur_run;
            if (cur_run > max_char_run) max_char_run = cur_run;
        } else {
            cur_run = 1;
        }
    }
    if (max_char_run >= 64) return true;

    // 3. Strided 24-byte sliding shingle repetition ratio (catches both EN & ZH looping spam)
    if (s.size() >= 384) {
        constexpr size_t W = 24;
        constexpr size_t STEP = 8;
        std::unordered_set<u64> seen_shingles;
        u64 total_sh = 0;
        u64 dup_sh = 0;
        const size_t limit = std::min<size_t>(s.size(), 16384);
        for (size_t p = 0; p + W <= limit; p += STEP) {
            ++total_sh;
            const u64 h = fnv1a_64(s.data() + p, W);
            if (!seen_shingles.insert(h).second) ++dup_sh;
        }
        if (total_sh >= 32 &&
            static_cast<f64>(dup_sh) / static_cast<f64>(total_sh) > cfg.max_ngram_rep_ratio) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> collect_input_files(const std::vector<std::string>& inputs) {
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    for (const auto& p : inputs) {
        std::error_code ec;
        if (fs::is_directory(p, ec)) {
            std::vector<std::string> sub;
            for (const auto& e : fs::recursive_directory_iterator(p, ec)) {
                if (e.is_regular_file(ec)) {
                    const std::string fp = e.path().string();
                    if (fp.find(".part") == std::string::npos &&
                        fp.find("_fetch") == std::string::npos &&
                        fp.find("_probe") == std::string::npos) {
                        sub.push_back(fp);
                    }
                }
            }
            std::sort(sub.begin(), sub.end());
            out.insert(out.end(), sub.begin(), sub.end());
        } else if (fs::is_regular_file(ec ? fs::path{} : fs::path(p), ec)) {
            out.push_back(p);
        }
    }
    return out;
}

} // namespace

// reject_bucket: 0=kept, 1=empty/utf8, 2=too_short, 3=too_long, 4=symbol/digit, 5=boilerplate, 6=repetition
// lang_bucket:   0=en, 1=zh, 2=code, 3=mixed
bool clean_single_document(const std::string& raw,
                           const CleanConfig& cfg,
                           std::string& cleaned_out,
                           u64& pii_count_out,
                           int& reject_bucket_out,
                           int& lang_bucket_out) {
    pii_count_out = 0;
    reject_bucket_out = 0;
    lang_bucket_out = 3;

    u32 total_cp = 0, latin_cp = 0, cjk_cp = 0, digit_cp = 0, symbol_cp = 0, code_sig = 0;
    if (!normalize_utf8_and_whitespace(raw, cleaned_out,
                                       total_cp, latin_cp, cjk_cp, digit_cp, symbol_cp, code_sig)) {
        reject_bucket_out = 1;
        return false;
    }

    if (cleaned_out.size() < cfg.min_bytes || total_cp < cfg.min_chars) {
        reject_bucket_out = 2;
        return false;
    }
    if (cleaned_out.size() > cfg.max_bytes) {
        reject_bucket_out = 3;
        return false;
    }

    const f64 inv_cp = 1.0 / static_cast<f64>(std::max<u32>(total_cp, 1U));
    const f64 cjk_ratio   = static_cast<f64>(cjk_cp) * inv_cp;
    const f64 latin_ratio = static_cast<f64>(latin_cp) * inv_cp;
    const f64 digit_ratio = static_cast<f64>(digit_cp) * inv_cp;
    const f64 sym_ratio   = static_cast<f64>(symbol_cp) * inv_cp;
    const f64 code_ratio  = static_cast<f64>(code_sig) * inv_cp;

    const bool is_code = (cfg.lang_hint == "code") || (code_ratio > 0.055 && cjk_ratio < 0.05);
    const f64 sym_limit = is_code ? std::max(cfg.max_symbol_ratio, 0.55) : cfg.max_symbol_ratio;
    const f64 dig_limit = is_code ? std::max(cfg.max_digit_ratio, 0.45) : cfg.max_digit_ratio;

    if (sym_ratio > sym_limit || digit_ratio > dig_limit) {
        reject_bucket_out = 4;
        return false;
    }

    // Require meaningful linguistic or code content
    if ((cjk_ratio + latin_ratio) < (is_code ? 0.35 : 0.45)) {
        reject_bucket_out = 4;
        return false;
    }

    if (!is_code && contains_excessive_boilerplate(cleaned_out)) {
        reject_bucket_out = 5;
        return false;
    }

    if (has_excessive_repetition(cleaned_out, cfg)) {
        reject_bucket_out = 6;
        return false;
    }

    if (cfg.mask_pii && !is_code) {
        pii_count_out = scrub_pii_inplace(cleaned_out);
    }

    if (is_code) {
        lang_bucket_out = 2;
    } else if (cjk_ratio >= 0.30) {
        lang_bucket_out = 1;
    } else if (latin_ratio >= 0.55 && cjk_ratio < 0.05) {
        lang_bucket_out = 0;
    } else {
        lang_bucket_out = 3;
    }
    return true;
}

Status run_cleaner(const std::vector<std::string>& input_paths,
                   const std::string& output_fdoc,
                   const CleanConfig& cfg,
                   CleanStats* stats_out) {
    const auto t0 = SteadyClock::now();
    const std::vector<std::string> files = collect_input_files(input_paths);
    if (files.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "No input files found for cleaner");
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_fdoc);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    std::FILE* out_fp = std::fopen(output_fdoc.c_str(), "wb");
    if (out_fp == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open cleaned output: " + output_fdoc);
    }

    const u32 n_threads = resolve_threads(cfg.num_threads);
    CleanStats stats{};
    stats.source_name = cfg.source_name;

    std::mutex write_mtx;
    std::atomic<bool> stop_budget{false};
    std::atomic<u64> kept_bytes_atomic{0};

    constexpr size_t BATCH_DOCS = 4096;
    std::vector<std::string> batch;
    batch.reserve(BATCH_DOCS);

    auto process_batch = [&]() {
        if (batch.empty()) return;
        const size_t n = batch.size();
        std::vector<std::string> cleaned(n);
        std::vector<u8> keep_flag(n, 0);
        std::vector<u8> rej_code(n, 0);
        std::vector<u8> lang_code(n, 3);
        std::vector<u64> pii_counts(n, 0);

        const u32 active = std::min<u32>(n_threads, static_cast<u32>(n));
        std::atomic<size_t> cursor{0};

        std::vector<std::thread> pool;
        pool.reserve(active);
        for (u32 t = 0; t < active; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    const size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= n) break;
                    const std::string& raw = batch[idx];

                    u64 pii = 0;
                    int rej = 0;
                    int lang = 3;
                    std::string out_doc;
                    if (clean_single_document(raw, cfg, out_doc, pii, rej, lang)) {
                        pii_counts[idx] = pii;
                        lang_code[idx] = static_cast<u8>(lang);
                        cleaned[idx] = std::move(out_doc);
                        keep_flag[idx] = 1;
                    } else {
                        rej_code[idx] = static_cast<u8>(rej);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        // Accumulate exact accounting invariants (input_docs == kept_docs + sum(drops),
        // kept_docs == docs_en + docs_zh + docs_code + docs_mixed) even under max_output_bytes cap.
        std::string write_buf;
        write_buf.reserve(4 * 1024 * 1024);
        for (size_t i = 0; i < n; ++i) {
            if (cfg.max_output_bytes > 0 && stats.kept_bytes >= cfg.max_output_bytes) {
                stop_budget.store(true, std::memory_order_relaxed);
                break;
            }
            ++stats.input_docs;
            stats.input_bytes += batch[i].size();
            if (!keep_flag[i]) {
                switch (rej_code[i]) {
                    case 1: ++stats.drop_empty_or_utf8; break;
                    case 2: ++stats.drop_too_short; break;
                    case 3: ++stats.drop_too_long; break;
                    case 4: ++stats.drop_symbol_digit; break;
                    case 5: ++stats.drop_boilerplate; break;
                    case 6: ++stats.drop_repetition; break;
                    default: ++stats.drop_empty_or_utf8; break;
                }
                continue;
            }
            stats.kept_docs += 1;
            stats.kept_bytes += cleaned[i].size();
            stats.pii_redactions += pii_counts[i];
            if (lang_code[i] == 0) ++stats.docs_en;
            else if (lang_code[i] == 1) ++stats.docs_zh;
            else if (lang_code[i] == 2) ++stats.docs_code;
            else ++stats.docs_mixed;
            write_buf.append(cleaned[i]);
            write_buf.push_back('\0');
        }
        kept_bytes_atomic.store(stats.kept_bytes, std::memory_order_relaxed);

        if (!write_buf.empty()) {
            std::lock_guard<std::mutex> lk(write_mtx);
            std::fwrite(write_buf.data(), 1, write_buf.size(), out_fp);
        }
        batch.clear();
    };

    for (size_t fi = 0; fi < files.size(); ++fi) {
        if (stop_budget.load(std::memory_order_relaxed)) break;
        Status st = stream_documents_from_file(files[fi], cfg.text_field, [&](std::string&& doc) {
            batch.push_back(std::move(doc));
            if (batch.size() >= BATCH_DOCS) {
                process_batch();
            }
            return !stop_budget.load(std::memory_order_relaxed);
        });
        if (!st.ok()) {
            std::fprintf(stderr, "[cleaner][WARN] Skipping %s: %s\n",
                         files[fi].c_str(), st.message.c_str());
        }
        if (cfg.verbose && ((fi + 1) % 20 == 0 || fi + 1 == files.size())) {
            process_batch();
            std::fprintf(stderr,
                         "[cleaner:%s] file %zu/%zu | in=%llu docs (%.1f MiB) | kept=%llu docs (%.1f MiB, %.1f%%)\n",
                         cfg.source_name.c_str(), fi + 1, files.size(),
                         static_cast<unsigned long long>(stats.input_docs),
                         static_cast<double>(stats.input_bytes) / static_cast<double>(MiB),
                         static_cast<unsigned long long>(stats.kept_docs),
                         static_cast<double>(stats.kept_bytes) / static_cast<double>(MiB),
                         stats.doc_keep_ratio() * 100.0);
        }
    }
    process_batch();
    std::fclose(out_fp);

    stats.elapsed_sec = elapsed_sec(t0);
    stats.mb_per_sec = (stats.elapsed_sec > 0.0)
        ? (static_cast<double>(stats.input_bytes) / (1e6 * stats.elapsed_sec))
        : 0.0;
    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

} // namespace flint
