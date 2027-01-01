#include "data_pipeline.hpp"
#include "format_readers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flint {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline f64 elapsed_sec(SteadyClock::time_point t0) {
    return std::chrono::duration<f64>(SteadyClock::now() - t0).count();
}

struct DocSpan {
    u64 offset = 0;
    u32 length = 0;
    u16 src_id = 0;
};

// Scan a NUL-delimited .fdoc file and index (offset, length) of every document
Status index_fdoc_file(const std::string& path, u16 src_id,
                       std::vector<DocSpan>& spans, u64& total_bytes_out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open .fdoc for indexing: " + path);
    }
    constexpr size_t BUF_SZ = 4 * 1024 * 1024;
    std::vector<char> buf(BUF_SZ);
    u64 file_off = 0;
    u64 doc_start = 0;
    total_bytes_out = 0;

    while (true) {
        const size_t nr = std::fread(buf.data(), 1, BUF_SZ, fp);
        if (nr == 0) break;
        for (size_t i = 0; i < nr; ++i) {
            if (buf[i] == '\0') {
                const u64 cur_pos = file_off + i;
                if (cur_pos > doc_start) {
                    const u64 len = cur_pos - doc_start;
                    spans.push_back(DocSpan{doc_start, static_cast<u32>(len), src_id});
                    total_bytes_out += len;
                }
                doc_start = cur_pos + 1;
            }
        }
        file_off += nr;
    }
    if (file_off > doc_start) {
        const u64 len = file_off - doc_start;
        spans.push_back(DocSpan{doc_start, static_cast<u32>(len), src_id});
        total_bytes_out += len;
    }
    std::fclose(fp);
    return Status::Ok();
}

std::string normalize_role(const std::string& raw) {
    if (raw == "system") return "system";
    if (raw == "human" || raw == "user") return "user";
    if (raw == "gpt" || raw == "assistant" || raw == "bot" || raw == "model") return "assistant";
    return {};
}

std::string trim_copy(const std::string& s) {
    size_t l = 0;
    while (l < s.size() && (s[l] == ' ' || s[l] == '\t' || s[l] == '\r' || s[l] == '\n')) ++l;
    size_t r = s.size();
    while (r > l && (s[r - 1] == ' ' || s[r - 1] == '\t' || s[r - 1] == '\r' || s[r - 1] == '\n')) --r;
    return s.substr(l, r - l);
}

bool valid_utf8_basic(std::string_view s) {
    const u8* p = reinterpret_cast<const u8*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const u8 b0 = p[i];
        if (b0 < 0x80U) {
            if (b0 == 0) return false;
            ++i;
        } else if ((b0 & 0xE0U) == 0xC0U && i + 1 < n && (p[i + 1] & 0xC0U) == 0x80U) {
            i += 2;
        } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < n &&
                   (p[i + 1] & 0xC0U) == 0x80U && (p[i + 2] & 0xC0U) == 0x80U) {
            i += 3;
        } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < n &&
                   (p[i + 1] & 0xC0U) == 0x80U && (p[i + 2] & 0xC0U) == 0x80U &&
                   (p[i + 3] & 0xC0U) == 0x80U) {
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

// ============================================================================
// 1. Deterministic Proportional Corpus Mixer
// ============================================================================
Status run_mixer(const std::vector<MixSource>& sources,
                 const std::string& output_fdoc,
                 const MixConfig& cfg,
                 MixStats* stats_out) {
    const auto t0 = SteadyClock::now();
    if (sources.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Mixer requires at least 1 source");
    }

    MixStats stats{};
    stats.sources.resize(sources.size());

    std::vector<std::vector<DocSpan>> per_src_spans(sources.size());
    f64 total_weight = 0.0;
    u64 sum_avail_bytes = 0;

    for (size_t si = 0; si < sources.size(); ++si) {
        stats.sources[si].name = sources[si].name;
        Status st = index_fdoc_file(sources[si].path, static_cast<u16>(si),
                                    per_src_spans[si], stats.sources[si].available_bytes);
        if (!st.ok()) return st;
        stats.sources[si].available_docs = per_src_spans[si].size();
        total_weight += std::max(0.0, sources[si].weight);
        sum_avail_bytes += stats.sources[si].available_bytes;
    }

    if (total_weight <= 0.0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Total mixer weights must be positive");
    }

    const u64 target_total = (cfg.target_total_bytes > 0) ? cfg.target_total_bytes : sum_avail_bytes;
    std::mt19937_64 rng(cfg.seed);

    std::vector<DocSpan> selected;
    for (size_t si = 0; si < sources.size(); ++si) {
        auto& spans = per_src_spans[si];
        if (spans.empty()) continue;

        // Shuffle deterministically per source before sampling to target budget
        std::shuffle(spans.begin(), spans.end(), rng);

        u64 src_budget = sources[si].max_bytes;
        if (src_budget == 0) {
            src_budget = static_cast<u64>(
                static_cast<f64>(target_total) * (sources[si].weight / total_weight));
        }

        u64 acc = 0;
        for (const auto& sp : spans) {
            if (cfg.target_total_bytes > 0 || sources[si].max_bytes > 0) {
                if (acc >= src_budget) break;
            }
            selected.push_back(sp);
            acc += sp.length;
            ++stats.sources[si].selected_docs;
            stats.sources[si].selected_bytes += sp.length;
        }
    }

    // Global deterministic interleave across all sources
    std::shuffle(selected.begin(), selected.end(), rng);

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_fdoc);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    std::FILE* out_fp = std::fopen(output_fdoc.c_str(), "wb");
    if (out_fp == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open mixer output: " + output_fdoc);
    }

    std::vector<std::FILE*> src_fps(sources.size(), nullptr);
    for (size_t si = 0; si < sources.size(); ++si) {
        src_fps[si] = std::fopen(sources[si].path.c_str(), "rb");
        if (src_fps[si] == nullptr) {
            for (auto* f : src_fps) { if (f) std::fclose(f); }
            std::fclose(out_fp);
            return Status::Error(StatusCode::IO_ERROR, "Failed reopening source: " + sources[si].path);
        }
    }

    std::string doc_buf;
    std::string write_buf;
    write_buf.reserve(4 * 1024 * 1024);

    for (const auto& sp : selected) {
        std::FILE* sfp = src_fps[sp.src_id];
        doc_buf.resize(sp.length);
        if (std::fseek(sfp, static_cast<long>(sp.offset), SEEK_SET) != 0 ||
            std::fread(doc_buf.data(), 1, sp.length, sfp) != sp.length) {
            continue;
        }
        write_buf.append(doc_buf);
        write_buf.push_back('\0');
        ++stats.total_docs;
        stats.total_bytes += sp.length;
        if (write_buf.size() >= 4 * 1024 * 1024) {
            std::fwrite(write_buf.data(), 1, write_buf.size(), out_fp);
            write_buf.clear();
        }
    }
    if (!write_buf.empty()) {
        std::fwrite(write_buf.data(), 1, write_buf.size(), out_fp);
    }

    for (auto* f : src_fps) std::fclose(f);
    std::fclose(out_fp);

    stats.elapsed_sec = elapsed_sec(t0);
    if (cfg.verbose) {
        std::fprintf(stderr, "[mixer] wrote %llu docs (%.2f MiB) -> %s in %.2fs\n",
                     static_cast<unsigned long long>(stats.total_docs),
                     static_cast<double>(stats.total_bytes) / static_cast<double>(MiB),
                     output_fdoc.c_str(), stats.elapsed_sec);
        for (const auto& ss : stats.sources) {
            const f64 pct = stats.total_bytes > 0
                ? (100.0 * static_cast<f64>(ss.selected_bytes) / static_cast<f64>(stats.total_bytes))
                : 0.0;
            std::fprintf(stderr, "  - %-22s: %llu/%llu docs | %.2f/%.2f MiB (%.1f%%)\n",
                         ss.name.c_str(),
                         static_cast<unsigned long long>(ss.selected_docs),
                         static_cast<unsigned long long>(ss.available_docs),
                         static_cast<double>(ss.selected_bytes) / static_cast<double>(MiB),
                         static_cast<double>(ss.available_bytes) / static_cast<double>(MiB),
                         pct);
        }
    }
    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

// ============================================================================
// 2. Bilingual Multi-Turn SFT Dataset Standardizer (Pure C++20)
// Output schema: {"messages":[{"role":"system|user|assistant","content":"..."}]}
// ============================================================================
Status prepare_sft_dataset(const std::vector<std::string>& input_paths,
                           const std::string& output_jsonl,
                           u64 max_records,
                           u64 seed,
                           SftPrepStats* stats_out) {
    SftPrepStats stats{};
    struct SftItem {
        std::string line;
        u64 turns = 0;
    };
    std::vector<SftItem> formatted_lines;
    std::unordered_set<u64> seen_hashes;
    seen_hashes.reserve(262144);

    auto emit_messages = [&](const std::vector<std::pair<std::string, std::string>>& msgs) {
        if (msgs.size() < 2) { ++stats.dropped_records; return; }
        bool has_user = false;
        bool has_asst = false;
        size_t total_len = 0;
        for (const auto& m : msgs) {
            if (!valid_utf8_basic(m.second)) { ++stats.dropped_records; return; }
            if (m.first == "user") has_user = true;
            if (m.first == "assistant") has_asst = true;
            total_len += m.second.size();
        }
        // Keep well-formed examples that comfortably fit 2048-token context window
        if (!has_user || !has_asst || total_len < 24 || total_len > 12000) {
            ++stats.dropped_records;
            return;
        }
        // Deduplicate on first user + assistant turn
        std::string key;
        for (const auto& m : msgs) {
            if (m.first == "user" || m.first == "assistant") {
                key.append(m.second);
                key.push_back('|');
            }
        }
        u64 h1 = 0, h2 = 0;
        compute_exact_hash128(key, h1, h2);
        if (!seen_hashes.insert(h1 ^ h2).second) {
            ++stats.dedup_dropped;
            return;
        }

        std::string line = "{\"messages\":[";
        for (size_t i = 0; i < msgs.size(); ++i) {
            if (i > 0) line.push_back(',');
            line.append("{\"role\":\"");
            line.append(msgs[i].first);
            line.append("\",\"content\":\"");
            line.append(json_escape(msgs[i].second));
            line.append("\"}");
        }
        line.append("]}");
        formatted_lines.push_back(SftItem{std::move(line), static_cast<u64>(msgs.size())});
    };

    for (const auto& path : input_paths) {
        Status st = stream_json_records(path, [&](const JsonValue& rec) {
            if (!rec.is_object()) return true;
            ++stats.input_records;

            std::vector<std::pair<std::string, std::string>> msgs;

            // Format A: ShareGPT / SlimOrca / Hermes ("conversations": [{"from", "value"}])
            if (const JsonValue* conv = rec.get("conversations"); conv != nullptr && conv->is_array()) {
                for (const auto& turn : conv->arr_val) {
                    if (!turn.is_object()) continue;
                    std::string role = normalize_role(turn.get_string("from"));
                    if (role.empty()) role = normalize_role(turn.get_string("role"));
                    std::string val = trim_copy(turn.get_string("value"));
                    if (val.empty()) val = trim_copy(turn.get_string("content"));
                    if (!role.empty() && !val.empty()) {
                        msgs.emplace_back(std::move(role), std::move(val));
                    }
                }
            }
            // Format B: OpenAI messages ("messages": [{"role", "content"}])
            else if (const JsonValue* ml = rec.get("messages"); ml != nullptr && ml->is_array()) {
                for (const auto& turn : ml->arr_val) {
                    if (!turn.is_object()) continue;
                    std::string role = normalize_role(turn.get_string("role"));
                    std::string val = trim_copy(turn.get_string("content"));
                    if (!role.empty() && !val.empty()) {
                        msgs.emplace_back(std::move(role), std::move(val));
                    }
                }
            }
            // Format C: Alpaca / COIG-CQIA ("instruction", "input", "output")
            else {
                const std::string instr = trim_copy(rec.get_string("instruction"));
                const std::string inp   = trim_copy(rec.get_string("input"));
                const std::string out   = trim_copy(rec.get_string("output"));
                const std::string sys   = trim_copy(rec.get_string("system"));
                if (!instr.empty() && !out.empty()) {
                    if (!sys.empty()) msgs.emplace_back("system", sys);
                    std::string user_msg = instr;
                    if (!inp.empty()) {
                        user_msg.append("\n\n");
                        user_msg.append(inp);
                    }
                    msgs.emplace_back("user", std::move(user_msg));
                    msgs.emplace_back("assistant", out);
                }
            }

            emit_messages(msgs);
            return true;
        });
        if (!st.ok()) {
            std::fprintf(stderr, "[sft][WARN] Skipping %s: %s\n", path.c_str(), st.message.c_str());
        }
    }

    std::mt19937_64 rng(seed);
    std::shuffle(formatted_lines.begin(), formatted_lines.end(), rng);
    if (max_records > 0 && formatted_lines.size() > max_records) {
        formatted_lines.resize(static_cast<size_t>(max_records));
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_jsonl);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    std::ofstream ofs(output_jsonl, std::ios::binary);
    if (!ofs) {
        return Status::Error(StatusCode::IO_ERROR, "Failed writing SFT JSONL: " + output_jsonl);
    }
    for (const auto& item : formatted_lines) {
        ofs.write(item.line.data(), static_cast<std::streamsize>(item.line.size()));
        ofs.put('\n');
        stats.total_turns += item.turns;
        stats.total_bytes += item.line.size() + 1;
    }
    stats.kept_records = formatted_lines.size();
    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

// ============================================================================
// 3. Bilingual DPO Preference Pair Standardizer (Pure C++20)
// Output schema: {"system":"...","prompt":"...","chosen":"...","rejected":"..."}
// ============================================================================
Status prepare_dpo_dataset(const std::vector<std::string>& input_paths,
                           const std::string& output_jsonl,
                           u64 max_records,
                           u64 seed,
                           DpoPrepStats* stats_out) {
    DpoPrepStats stats{};
    std::vector<std::string> lines;
    std::unordered_set<u64> seen_hashes;
    seen_hashes.reserve(65536);

    for (const auto& path : input_paths) {
        Status st = stream_json_records(path, [&](const JsonValue& rec) {
            if (!rec.is_object()) return true;
            ++stats.input_records;

            std::string sys = trim_copy(rec.get_string("system"));
            std::string prompt;
            std::string chosen;
            std::string rejected;

            // Format A: DPO-En-Zh-20k ("conversations": [...], "chosen": {"value"}, "rejected": {"value"})
            if (const JsonValue* conv = rec.get("conversations"); conv != nullptr && conv->is_array()) {
                std::string history;
                for (const auto& turn : conv->arr_val) {
                    if (!turn.is_object()) continue;
                    const std::string r = normalize_role(turn.get_string("from"));
                    const std::string v = trim_copy(turn.get_string("value"));
                    if (v.empty()) continue;
                    if (r == "system" && sys.empty()) {
                        sys = v;
                    } else if (r == "user") {
                        if (!history.empty()) history.append("\n\n");
                        history.append(v);
                    } else if (r == "assistant") {
                        history.append("\n\nAssistant: ");
                        history.append(v);
                    }
                }
                prompt = trim_copy(history);
                if (const JsonValue* ch = rec.get("chosen"); ch != nullptr) {
                    chosen = ch->is_object() ? trim_copy(ch->get_string("value")) : trim_copy(ch->str_val);
                }
                if (const JsonValue* rj = rec.get("rejected"); rj != nullptr) {
                    rejected = rj->is_object() ? trim_copy(rj->get_string("value")) : trim_copy(rj->str_val);
                }
            }
            // Format B: Intel/orca_dpo_pairs ("system", "question", "chosen", "rejected")
            else {
                prompt = trim_copy(rec.get_string("question"));
                if (prompt.empty()) prompt = trim_copy(rec.get_string("prompt"));
                chosen   = trim_copy(rec.get_string("chosen"));
                rejected = trim_copy(rec.get_string("rejected"));
            }

            if (prompt.size() < 8 || chosen.size() < 8 || rejected.size() < 8 ||
                chosen == rejected ||
                (prompt.size() + chosen.size() + rejected.size()) > 10000 ||
                !valid_utf8_basic(prompt) || !valid_utf8_basic(chosen) || !valid_utf8_basic(rejected)) {
                ++stats.dropped_records;
                return true;
            }

            u64 h1 = 0, h2 = 0;
            compute_exact_hash128(prompt + "|" + chosen, h1, h2);
            if (!seen_hashes.insert(h1 ^ h2).second) {
                ++stats.dedup_dropped;
                return true;
            }

            std::string line = "{\"system\":\"" + json_escape(sys)
                             + "\",\"prompt\":\"" + json_escape(prompt)
                             + "\",\"chosen\":\"" + json_escape(chosen)
                             + "\",\"rejected\":\"" + json_escape(rejected) + "\"}";
            lines.push_back(std::move(line));
            return true;
        });
        if (!st.ok()) {
            std::fprintf(stderr, "[dpo][WARN] Skipping %s: %s\n", path.c_str(), st.message.c_str());
        }
    }

    std::mt19937_64 rng(seed);
    std::shuffle(lines.begin(), lines.end(), rng);
    if (max_records > 0 && lines.size() > max_records) {
        lines.resize(static_cast<size_t>(max_records));
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_jsonl);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    std::ofstream ofs(output_jsonl, std::ios::binary);
    if (!ofs) {
        return Status::Error(StatusCode::IO_ERROR, "Failed writing DPO JSONL: " + output_jsonl);
    }
    for (const auto& line : lines) {
        ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
        ofs.put('\n');
        stats.total_bytes += line.size() + 1;
    }
    stats.kept_records = lines.size();
    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

// ============================================================================
// 4. Pure C++20 Public Evaluation Suite Converter (Zero Python!)
// Converts WikiText-2 zip, PIQA zip, HellaSwag parquet, ARC parquet, C-Eval parquets
// ============================================================================
Status prepare_eval_suite(const std::string& raw_eval_dir,
                          const std::string& clean_eval_dir,
                          EvalPrepStats* stats_out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(clean_eval_dir, ec);
    EvalPrepStats stats{};

    // 1. WikiText-2 (wikitext-2-raw-v1.zip -> wikitext2_test.txt & wikitext2_valid.txt)
    const std::string wt_zip = raw_eval_dir + "/wikitext-2-raw-v1.zip";
    if (fs::exists(wt_zip, ec)) {
        std::string wt_test;
        Status st = extract_zip_entry(wt_zip, "wiki.test.raw", wt_test);
        if (!st.ok()) return st;
        std::ofstream ofs(clean_eval_dir + "/wikitext2_test.txt", std::ios::binary);
        ofs.write(wt_test.data(), static_cast<std::streamsize>(wt_test.size()));
        stats.wikitext2_bytes = wt_test.size();

        std::string wt_val;
        if (extract_zip_entry(wt_zip, "wiki.valid.raw", wt_val).ok()) {
            std::ofstream vfs(clean_eval_dir + "/wikitext2_valid.txt", std::ios::binary);
            vfs.write(wt_val.data(), static_cast<std::streamsize>(wt_val.size()));
        }
    }

    // 2. PIQA (physicaliqa-train-dev.zip -> piqa_dev.jsonl)
    const std::string piqa_zip = raw_eval_dir + "/physicaliqa-train-dev.zip";
    if (fs::exists(piqa_zip, ec)) {
        std::string dev_jsonl, dev_labels;
        Status st1 = extract_zip_entry(piqa_zip, "dev.jsonl", dev_jsonl);
        Status st2 = extract_zip_entry(piqa_zip, "dev-labels.lst", dev_labels);
        if (!st1.ok()) return st1;
        if (!st2.ok()) return st2;

        std::istringstream jss(dev_jsonl);
        std::istringstream lss(dev_labels);
        std::ofstream ofs(clean_eval_dir + "/piqa_dev.jsonl", std::ios::binary);
        std::string jline, lline;
        while (std::getline(jss, jline) && std::getline(lss, lline)) {
            JsonValue rec;
            if (!parse_json(jline, rec).ok() || !rec.is_object()) continue;
            const int lbl = std::atoi(trim_copy(lline).c_str());
            const std::string goal = rec.get_string("goal");
            const std::string sol1 = rec.get_string("sol1");
            const std::string sol2 = rec.get_string("sol2");
            if (goal.empty() || sol1.empty() || sol2.empty()) continue;
            ofs << "{\"goal\":\"" << json_escape(goal)
                << "\",\"sol1\":\"" << json_escape(sol1)
                << "\",\"sol2\":\"" << json_escape(sol2)
                << "\",\"label\":" << lbl << "}\n";
            ++stats.piqa_items;
        }
    }

    // 3. HellaSwag (hellaswag_val.parquet -> hellaswag_val.jsonl)
    const std::string hs_pq = raw_eval_dir + "/hellaswag_val.parquet";
    if (fs::exists(hs_pq, ec)) {
        std::ofstream ofs(clean_eval_dir + "/hellaswag_val.jsonl", std::ios::binary);
        Status st = read_parquet_rows(hs_pq, {"ctx", "endings", "label"}, [&](const ParquetRow& row) {
            const std::string ctx = row.get_str("ctx");
            const auto& endings = row.get_list("endings");
            const std::string lbl_s = row.get_str("label");
            if (ctx.empty() || endings.size() != 4 || lbl_s.empty()) return true;
            const int lbl = std::atoi(lbl_s.c_str());
            ofs << "{\"ctx\":\"" << json_escape(ctx) << "\",\"endings\":[";
            for (size_t i = 0; i < endings.size(); ++i) {
                if (i > 0) ofs << ',';
                ofs << '"' << json_escape(endings[i]) << '"';
            }
            ofs << "],\"label\":" << lbl << "}\n";
            ++stats.hellaswag_items;
            return true;
        });
        if (!st.ok()) return st;
    }

    // 4. ARC-Easy & ARC-Challenge (parquet -> arc_easy_test.jsonl, arc_challenge_test.jsonl)
    auto convert_arc = [&](const std::string& pq_path, const std::string& out_path, u64& counter) -> Status {
        if (!fs::exists(pq_path, ec)) return Status::Ok();
        std::ofstream ofs(out_path, std::ios::binary);
        return read_parquet_rows(pq_path, {"question", "choices.text", "choices.label", "answerKey"},
                                 [&](const ParquetRow& row) {
            const std::string q = row.get_str("question");
            const auto& ctext = row.get_list("choices.text");
            const auto& clbl  = row.get_list("choices.label");
            const std::string ans = row.get_str("answerKey");
            if (q.empty() || ctext.empty() || ans.empty()) return true;

            int label_idx = -1;
            for (size_t i = 0; i < clbl.size(); ++i) {
                if (clbl[i] == ans) { label_idx = static_cast<int>(i); break; }
            }
            if (label_idx < 0 && ans.size() == 1) {
                if (ans[0] >= 'A' && ans[0] <= 'E') label_idx = ans[0] - 'A';
                else if (ans[0] >= '1' && ans[0] <= '5') label_idx = ans[0] - '1';
            }
            if (label_idx < 0 || static_cast<size_t>(label_idx) >= ctext.size()) return true;

            ofs << "{\"question\":\"" << json_escape(q) << "\",\"choices\":[";
            for (size_t i = 0; i < ctext.size(); ++i) {
                if (i > 0) ofs << ',';
                ofs << '"' << json_escape(ctext[i]) << '"';
            }
            ofs << "],\"label\":" << label_idx << "}\n";
            ++counter;
            return true;
        });
    };

    Status st_ae = convert_arc(raw_eval_dir + "/arc_easy_test.parquet",
                               clean_eval_dir + "/arc_easy_test.jsonl", stats.arc_easy_items);
    if (!st_ae.ok()) return st_ae;
    Status st_ac = convert_arc(raw_eval_dir + "/arc_challenge_test.parquet",
                               clean_eval_dir + "/arc_challenge_test.jsonl", stats.arc_chal_items);
    if (!st_ac.ok()) return st_ac;

    // 5. C-Eval (ceval/*_val.parquet -> ceval_val.jsonl)
    const std::string ceval_dir = raw_eval_dir + "/ceval";
    if (fs::is_directory(ceval_dir, ec)) {
        std::vector<fs::path> pfiles;
        for (const auto& e : fs::directory_iterator(ceval_dir, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".parquet") {
                pfiles.push_back(e.path());
            }
        }
        std::sort(pfiles.begin(), pfiles.end());

        std::ofstream ofs(clean_eval_dir + "/ceval_val.jsonl", std::ios::binary);
        for (const auto& pf : pfiles) {
            std::string subj = pf.stem().string();
            const size_t pos = subj.rfind("_val");
            if (pos != std::string::npos) subj.resize(pos);

            Status st = read_parquet_rows(pf.string(), {"question", "A", "B", "C", "D", "answer"},
                                          [&](const ParquetRow& row) {
                const std::string q = row.get_str("question");
                const std::string a = row.get_str("A");
                const std::string b = row.get_str("B");
                const std::string c = row.get_str("C");
                const std::string d = row.get_str("D");
                const std::string ans = trim_copy(row.get_str("answer"));
                if (q.empty() || ans.empty()) return true;
                int lbl = -1;
                if (ans[0] >= 'A' && ans[0] <= 'D') lbl = ans[0] - 'A';
                if (lbl < 0) return true;
                ofs << "{\"subject\":\"" << json_escape(subj)
                    << "\",\"question\":\"" << json_escape(q)
                    << "\",\"choices\":[\"" << json_escape(a) << "\",\"" << json_escape(b)
                    << "\",\"" << json_escape(c) << "\",\"" << json_escape(d)
                    << "\"],\"label\":" << lbl << "}\n";
                ++stats.ceval_items;
                return true;
            });
            if (!st.ok()) return st;
        }
    }

    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

// ============================================================================
// 5. High-Density Bilingual SFT Builder for Flint-320M (Pure C++20)
//    - Strict quality filtering (UTF-8, repetition, refusal boilerplate, length)
//    - RFC-8259 verified strict JSON Object outputs (zero markdown wrappers)
//    - Bilingual flat-KV + nested Schema JSON extraction from open datasets
//    - Exact 128-bit + SimHash near-deduplication
// ============================================================================
namespace {

inline u64 fnv1a_sft(const char* d, size_t n) noexcept {
    u64 h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<u8>(d[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool sft_text_has_repetition_or_refusal(const std::string& s) {
    if (s.empty() || !valid_utf8_basic(s)) return true;

    // 1. Character run >= 24 (e.g., "==========", "哈哈哈哈...")
    u32 run = 1;
    for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] == s[i - 1] && s[i] != ' ' && s[i] != '\t' && s[i] != '\n') {
            if (++run >= 24) return true;
        } else {
            run = 1;
        }
    }

    // 2. Line-level repetition (>25% duplicate long lines)
    std::unordered_set<u64> seen_lines;
    u64 long_lines = 0, dup_lines = 0;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find('\n', pos);
        if (end == std::string::npos) end = s.size();
        const size_t len = end - pos;
        if (len >= 18) {
            ++long_lines;
            if (!seen_lines.insert(fnv1a_sft(s.data() + pos, len)).second) ++dup_lines;
        }
        pos = (end < s.size()) ? (end + 1) : s.size();
    }
    if (long_lines >= 5 && static_cast<f64>(dup_lines) / static_cast<f64>(long_lines) > 0.25) {
        return true;
    }

    // 3. Strided 24-byte shingle repetition (>22%)
    if (s.size() >= 320) {
        std::unordered_set<u64> seen_sh;
        u64 total_sh = 0, dup_sh = 0;
        const size_t lim = std::min<size_t>(s.size(), 8192);
        for (size_t p = 0; p + 24 <= lim; p += 8) {
            ++total_sh;
            if (!seen_sh.insert(fnv1a_sft(s.data() + p, 24)).second) ++dup_sh;
        }
        if (total_sh >= 24 && static_cast<f64>(dup_sh) / static_cast<f64>(total_sh) > 0.22) {
            return true;
        }
    }

    // 4. Generic boilerplate refusal check on short/medium assistant outputs
    if (s.size() < 600) {
        std::string low;
        low.resize(std::min<size_t>(s.size(), 300));
        for (size_t i = 0; i < low.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            low[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c + 32) : c);
        }
        static const char* kBadRefusals[] = {
            "as an ai language model", "as an artificial intelligence",
            "作为一个人工智能语言模型", "作为ai语言模型", "作为一款人工智能",
            "抱歉，我无法回答", "对不起，我无法提供"
        };
        for (const char* needle : kBadRefusals) {
            if (low.find(needle) != std::string::npos) return true;
        }
    }
    return false;
}

// Strip optional ```json ... ``` fences and verify payload is a valid non-empty JSON Object.
bool normalize_strict_json_object(const std::string& raw, std::string& clean_out) {
    std::string cand = trim_copy(raw);
    if (cand.size() >= 6 && cand.compare(0, 3, "```") == 0) {
        const size_t nl = cand.find('\n');
        const size_t end_fence = cand.rfind("```");
        if (nl != std::string::npos && end_fence != std::string::npos && end_fence > nl) {
            cand = trim_copy(cand.substr(nl + 1, end_fence - nl - 1));
        }
    }
    if (cand.size() < 4 || cand.front() != '{' || cand.back() != '}') return false;
    JsonValue parsed;
    if (!parse_json(cand, parsed).ok() || !parsed.is_object() || parsed.obj_val.empty()) {
        return false;
    }
    clean_out = std::move(cand);
    return true;
}

// Serialize a clean flat JSON object {"k1": "v1", "k2": "v2"}
std::string build_flat_json_obj(const std::vector<std::pair<std::string, std::string>>& kvs) {
    std::string out = "{";
    for (size_t i = 0; i < kvs.size(); ++i) {
        if (i > 0) out.append(", ");
        out.push_back('"');
        out.append(json_escape(kvs[i].first));
        out.append("\": \"");
        out.append(json_escape(kvs[i].second));
        out.push_back('"');
    }
    out.push_back('}');
    return out;
}

// Map common InstructIE relation names to clean canonical English JSON keys for bilingual diversity
std::string map_ie_relation_to_en_key(const std::string& rel, bool is_zh) {
    if (is_zh) {
        if (rel == "位于" || rel == "所在地" || rel == "地点" || rel == "总部地点" || rel == "地理位置") return "location";
        if (rel == "出生地" || rel == "籍贯" || rel == "所在城市") return "city";
        if (rel == "国籍" || rel == "所属国家" || rel == "国家") return "country";
        if (rel == "出生日期" || rel == "创建时间" || rel == "成立时间" || rel == "上映时间" || rel == "发行时间" || rel == "日期") return "date";
        if (rel == "年份" || rel == "成立年份") return "year";
        if (rel == "作者" || rel == "编剧" || rel == "原著") return "author";
        if (rel == "导演" || rel == "主演") return "director";
        if (rel == "出版社" || rel == "出版商" || rel == "出品公司" || rel == "所属公司" || rel == "开发商" || rel == "制造商") return "company";
        if (rel == "职业" || rel == "职务") return "occupation";
        if (rel == "毕业院校" || rel == "所属机构") return "organization";
        if (rel == "首都") return "capital";
        if (rel == "类型" || rel == "所属分类") return "category";
        if (rel == "代表作品" || rel == "作品") return "work";
        if (rel == "面积" || rel == "人口" || rel == "价格") return "value";
        if (rel == "语言") return "language";
        return {};
    }
    std::string low = rel;
    for (char& c : low) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        else if (c == ' ' || c == '-') c = '_';
    }
    if (low == "located_in" || low == "place_of_birth" || low == "location" || low == "headquarters_location") return "location";
    if (low == "country" || low == "country_of_citizenship" || low == "country_of_origin") return "country";
    if (low == "date_of_birth" || low == "inception" || low == "creation_time" || low == "publication_date") return "date";
    if (low == "author" || low == "creator" || low == "written_by") return "author";
    if (low == "director") return "director";
    if (low == "publisher" || low == "developer" || low == "manufacturer" || low == "employer") return "company";
    if (low == "occupation") return "occupation";
    if (low == "genre" || low == "category" || low == "instance_of") return "category";
    if (low == "language" || low == "languages_spoken") return "language";
    if (low == "capital") return "capital";
    // Keep clean short snake_case ASCII keys directly
    if (low.size() >= 2 && low.size() <= 24) {
        bool ok = true;
        for (char c : low) {
            if (!((c >= 'a' && c <= 'z') || c == '_')) { ok = false; break; }
        }
        if (ok) return low;
    }
    return {};
}

std::string serialize_chat_messages(const std::vector<std::pair<std::string, std::string>>& msgs) {
    std::string line = "{\"messages\":[";
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (i > 0) line.push_back(',');
        line.append("{\"role\":\"");
        line.append(msgs[i].first);
        line.append("\",\"content\":\"");
        line.append(json_escape(msgs[i].second));
        line.append("\"}");
    }
    line.append("]}");
    return line;
}

std::string format_key_list_zh(const std::vector<std::string>& keys) {
    std::string s;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) s.append(i + 1 == keys.size() ? " 和 " : "、");
        s.push_back('"');
        s.append(keys[i]);
        s.push_back('"');
    }
    return s;
}

std::string format_key_list_en(const std::vector<std::string>& keys) {
    std::string s;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) s.append(i + 1 == keys.size() ? " and " : ", ");
        s.push_back('"');
        s.append(keys[i]);
        s.push_back('"');
    }
    return s;
}

struct SftHqRecord {
    std::string line;
    u64 turns = 0;
    bool is_strict_json = false;
};

} // namespace

Status prepare_sft_hq_dataset(const SftHqConfig& cfg,
                              const std::string& output_jsonl,
                              SftHqStats* stats_out) {
    SftHqStats stats{};
    std::mt19937_64 rng(cfg.seed);
    std::unordered_set<u64> seen_exact;
    seen_exact.reserve(262144);

    // 4-Band 16-bit SimHash LSH (Hamming <= 2) for near-duplicate removal across SFT pools
    std::array<std::vector<std::vector<u64>>, 4> sim_bands;
    for (auto& b : sim_bands) b.resize(65536);

    auto check_and_insert_dedup = [&](const std::string& dedup_key, bool use_simhash) -> bool {
        u64 h1 = 0, h2 = 0;
        compute_exact_hash128(dedup_key, h1, h2);
        if (!seen_exact.insert(h1 ^ h2).second) return false;
        if (!use_simhash || dedup_key.size() < 64) return true;
        const u64 fp = compute_simhash64(dedup_key);
        const u16 ks[4] = {
            static_cast<u16>(fp & 0xFFFFU),
            static_cast<u16>((fp >> 16) & 0xFFFFU),
            static_cast<u16>((fp >> 32) & 0xFFFFU),
            static_cast<u16>((fp >> 48) & 0xFFFFU)
        };
        for (int b = 0; b < 4; ++b) {
            for (const u64 ex : sim_bands[static_cast<size_t>(b)][ks[b]]) {
                if (static_cast<u32>(std::popcount(fp ^ ex)) <= 2U) return false;
            }
        }
        for (int b = 0; b < 4; ++b) {
            auto& bucket = sim_bands[static_cast<size_t>(b)][ks[b]];
            if (bucket.size() < 128) bucket.push_back(fp);
        }
        return true;
    };

    auto try_accept_record = [&](const std::vector<std::pair<std::string, std::string>>& msgs,
                                 bool strict_json,
                                 bool use_simhash,
                                 std::vector<SftHqRecord>& pool) -> bool {
        if (msgs.size() < 2 || msgs.back().first != "assistant") {
            ++stats.dropped_quality;
            return false;
        }
        bool has_user = false;
        size_t total_len = 0;
        std::string dedup_key;
        for (const auto& m : msgs) {
            if (m.second.empty() || sft_text_has_repetition_or_refusal(m.second)) {
                ++stats.dropped_quality;
                return false;
            }
            if (m.first == "user") has_user = true;
            total_len += m.second.size();
            if (m.first == "user" || m.first == "assistant") {
                dedup_key.append(m.second);
                dedup_key.push_back('|');
            }
        }
        if (!has_user || total_len < 28 || total_len > cfg.max_record_bytes) {
            ++stats.dropped_quality;
            return false;
        }
        if (!check_and_insert_dedup(dedup_key, use_simhash)) {
            ++stats.dropped_dedup;
            return false;
        }
        pool.push_back(SftHqRecord{serialize_chat_messages(msgs), static_cast<u64>(msgs.size()), strict_json});
        return true;
    };

    std::vector<SftHqRecord> all_records;
    auto take_capped = [&](std::vector<SftHqRecord>& pool, u64 cap, u64& kept_counter) {
        std::shuffle(pool.begin(), pool.end(), rng);
        if (cap > 0 && pool.size() > cap) pool.resize(static_cast<size_t>(cap));
        kept_counter += pool.size();
        for (auto& r : pool) {
            if (r.is_strict_json) ++stats.total_json_strict;
            all_records.push_back(std::move(r));
        }
        pool.clear();
    };

    // ------------------------------------------------------------------------
    // Pool 1: Hermes Strict JSON Mode (Apache-2.0, RFC-8259 verified)
    // ------------------------------------------------------------------------
    {
        std::vector<SftHqRecord> pool;
        for (const auto& p : cfg.hermes_json_paths) {
            (void)stream_json_records(p, [&](const JsonValue& rec) {
                const JsonValue* conv = rec.get("conversations");
                if (!conv || !conv->is_array()) return true;
                std::vector<std::pair<std::string, std::string>> msgs;
                bool ok_json = true;
                for (const auto& t : conv->arr_val) {
                    if (!t.is_object()) continue;
                    std::string r = normalize_role(t.get_string("from"));
                    if (r.empty()) r = normalize_role(t.get_string("role"));
                    std::string v = trim_copy(t.get_string("value"));
                    if (v.empty()) v = trim_copy(t.get_string("content"));
                    if (r.empty() || v.empty()) continue;
                    if (r == "assistant") {
                        std::string clean_js;
                        if (!normalize_strict_json_object(v, clean_js)) { ok_json = false; break; }
                        v = std::move(clean_js);
                    }
                    msgs.emplace_back(std::move(r), std::move(v));
                }
                if (!ok_json) { ++stats.dropped_invalid_json; return true; }
                (void)try_accept_record(msgs, true, true, pool);
                return true;
            });
        }
        take_capped(pool, cfg.max_hermes_json, stats.kept_hermes_json);
    }

    // ------------------------------------------------------------------------
    // Pool 2: ChristianAzinn/json-training (Apache-2.0, Strict JSON Schema)
    // ------------------------------------------------------------------------
    {
        std::vector<SftHqRecord> pool;
        u64 idx_cnt = 0;
        for (const auto& p : cfg.json_training_paths) {
            (void)stream_json_records(p, [&](const JsonValue& rec) {
                if (!rec.is_object()) return true;
                const std::string q = trim_copy(rec.get_string("query"));
                const std::string sc = trim_copy(rec.get_string("schema"));
                const std::string resp_raw = trim_copy(rec.get_string("response"));
                if (q.empty() || resp_raw.empty()) return true;
                std::string clean_js;
                if (!normalize_strict_json_object(resp_raw, clean_js)) {
                    ++stats.dropped_invalid_json;
                    return true;
                }
                if (q.size() + sc.size() + clean_js.size() > 3800) {
                    ++stats.dropped_quality;
                    return true;
                }

                // Extract top-level keys from validated JSON object to diversify prompt styles
                JsonValue parsed_resp;
                (void)parse_json(clean_js, parsed_resp);
                std::vector<std::string> top_keys;
                for (const auto& kv : parsed_resp.obj_val) top_keys.push_back(kv.first);

                std::vector<std::pair<std::string, std::string>> msgs;
                const u64 style = idx_cnt++ % 3;
                if (style == 0 || sc.empty()) {
                    msgs.emplace_back("system", "You are a precise assistant that responds strictly with a valid JSON object and no extra text.");
                    msgs.emplace_back("user", q + "\nReturn a strict JSON object with keys " + format_key_list_en(top_keys) + ".");
                } else if (style == 1) {
                    msgs.emplace_back("system", "Respond strictly with a valid JSON object adhering to the provided JSON Schema.");
                    msgs.emplace_back("user", q + "\n\nJSON Schema:\n" + sc);
                } else {
                    msgs.emplace_back("user", "Output only a valid JSON object matching the schema below.\nSchema:\n" + sc + "\n\nRequest: " + q);
                }
                msgs.emplace_back("assistant", clean_js);
                (void)try_accept_record(msgs, true, true, pool);
                return true;
            });
        }
        take_capped(pool, cfg.max_json_training, stats.kept_json_training);
    }

    // ------------------------------------------------------------------------
    // Pool 3 & 4: ZJU InstructIE (ZH & EN -> Flat Key-Value Strict JSON Extraction)
    // ------------------------------------------------------------------------
    auto process_instructie = [&](const std::vector<std::string>& paths, bool is_zh, u64 cap, u64& kept_counter) {
        std::vector<SftHqRecord> pool;
        u64 seq = 0;
        // Scan broadly across entire file (stride if huge) so all domains (Person/Org/Work/Event/Location) are covered
        const u64 scan_limit = (cap > 0) ? std::max<u64>(cap * 16, 120000ULL) : 120000ULL;
        for (const auto& p : paths) {
            (void)stream_json_records(p, [&](const JsonValue& rec) {
                if (pool.size() >= scan_limit) return false;
                if (!rec.is_object()) return true;
                std::string text = trim_copy(rec.get_string("text"));
                if (text.empty()) text = trim_copy(rec.get_string("input"));
                const JsonValue* rels = rec.get("relation");
                if (text.size() < 24 || text.size() > 900 || !rels || !rels->is_array() || rels->arr_val.empty()) {
                    return true;
                }

                // Group valid grounded (tail appears in text) relations by head entity
                std::string main_head;
                std::vector<std::pair<std::string, std::string>> pairs;
                std::unordered_set<std::string> used_keys;
                const bool prefer_en_keys = (!is_zh) || ((seq % 2) == 0);

                for (const auto& r : rels->arr_val) {
                    if (!r.is_object()) continue;
                    const std::string head = trim_copy(r.get_string("head"));
                    const std::string rel  = trim_copy(r.get_string("relation"));
                    const std::string tail = trim_copy(r.get_string("tail"));
                    if (head.empty() || rel.empty() || tail.empty()) continue;
                    if (head.size() > 80 || tail.size() > 80) continue;
                    // Grounding check: ensure entity and value actually appear in the input passage
                    if (text.find(head) == std::string::npos || text.find(tail) == std::string::npos) continue;

                    if (main_head.empty()) {
                        main_head = head;
                        const std::string hkey = prefer_en_keys ? "name" : "名称";
                        pairs.emplace_back(hkey, head);
                        used_keys.insert(hkey);
                    }
                    if (head != main_head) continue;

                    std::string k = prefer_en_keys ? map_ie_relation_to_en_key(rel, is_zh) : rel;
                    if (k.empty()) k = rel;
                    if (used_keys.insert(k).second) {
                        pairs.emplace_back(k, tail);
                        if (pairs.size() >= 4) break;
                    }
                }
                if (pairs.size() < 2) return true;

                const std::string json_out = build_flat_json_obj(pairs);
                std::string verified;
                if (!normalize_strict_json_object(json_out, verified)) {
                    ++stats.dropped_invalid_json;
                    return true;
                }

                std::vector<std::string> keys;
                keys.reserve(pairs.size());
                for (const auto& kv : pairs) keys.push_back(kv.first);

                std::string user_prompt;
                const u64 tmpl = (seq++) % 4;
                if (is_zh) {
                    const std::string klist = format_key_list_zh(keys);
                    if (tmpl == 0) {
                        user_prompt = "请从下面文本中提取关键信息，输出严格 JSON 对象，包含键 " + klist + "。\n文本：" + text;
                    } else if (tmpl == 1) {
                        user_prompt = "阅读以下短文并提取字段 " + klist + "，仅输出标准 JSON（不要附加解释）：\n" + text;
                    } else if (tmpl == 2) {
                        user_prompt = "请从文本中抽取信息并以 JSON 格式返回，键名为 " + klist + "。\n文本：" + text;
                    } else {
                        user_prompt = "Extract fields " + format_key_list_en(keys) + " from the Chinese text as a strict JSON object.\nText: " + text;
                    }
                } else {
                    const std::string klist = format_key_list_en(keys);
                    if (tmpl == 0) {
                        user_prompt = "Extract the requested fields as a JSON object with keys " + klist + ".\nText: " + text;
                    } else if (tmpl == 1) {
                        user_prompt = "Read the text below and output only a valid JSON object containing keys " + klist + ".\nText: " + text;
                    } else if (tmpl == 2) {
                        user_prompt = "Parse the following passage into strict JSON with keys " + klist + " (no markdown or explanation).\nPassage: " + text;
                    } else {
                        user_prompt = "From the text, extract " + klist + " as a strict JSON object.\nText: " + text;
                    }
                }

                std::vector<std::pair<std::string, std::string>> msgs;
                if ((seq % 3) == 0) {
                    msgs.emplace_back("system", is_zh
                        ? "你是一个结构化信息抽取助手，请只输出合法的 JSON 对象。"
                        : "You are an information extraction assistant. Output only a valid JSON object.");
                }
                msgs.emplace_back("user", std::move(user_prompt));
                msgs.emplace_back("assistant", std::move(verified));
                (void)try_accept_record(msgs, true, false, pool);
                return true;
            });
        }
        take_capped(pool, cap, kept_counter);
    };
    process_instructie(cfg.instructie_zh_paths, true,  cfg.max_instructie_zh, stats.kept_instructie_zh);
    process_instructie(cfg.instructie_en_paths, false, cfg.max_instructie_en, stats.kept_instructie_en);

    // ------------------------------------------------------------------------
    // Pool 5: Firefly-1.1M (Selected Practical ZH Summary/Rewrite/MRC/Translation
    //         + Sentiment -> Strict JSON Classification)
    // ------------------------------------------------------------------------
    {
        std::vector<SftHqRecord> zh_pool;
        std::vector<SftHqRecord> sent_json_pool;
        u64 sent_seq = 0;

        const auto is_practical_kind = [](const std::string& k) -> bool {
            return k == "Summary" || k == "MRC" || k == "OpenQA" || k == "QA" ||
                   k == "Paraphrase" || k == "Rewrite" || k == "TextCorrection" ||
                   k == "Translation" || k == "KeywordRecognition" || k == "KeywordExtraction" ||
                   k == "NLI" || k == "CommonSenseQA" || k == "TitleGeneration" || k == "SentimentAnalyze";
        };

        for (const auto& p : cfg.firefly_paths) {
            (void)stream_json_records(p, [&](const JsonValue& rec) {
                if (zh_pool.size() >= cfg.max_firefly_zh * 3 &&
                    sent_json_pool.size() >= cfg.max_firefly_json_sent * 3) {
                    return false;
                }
                if (!rec.is_object()) return true;
                const std::string kind = rec.get_string("kind");
                if (!is_practical_kind(kind)) return true;

                const std::string inp = trim_copy(rec.get_string("input"));
                const std::string tgt = trim_copy(rec.get_string("target"));
                if (inp.size() < 16 || tgt.empty() || inp.size() + tgt.size() > 3600) return true;

                // Convert SentimentAnalyze samples into strict JSON sentiment classification
                if (kind == "SentimentAnalyze" && sent_json_pool.size() < cfg.max_firefly_json_sent * 3) {
                    std::string sent_en;
                    if (tgt.find("积极") != std::string::npos || tgt.find("正面") != std::string::npos ||
                        tgt.find("正向") != std::string::npos || tgt == "好评") {
                        sent_en = "positive";
                    } else if (tgt.find("消极") != std::string::npos || tgt.find("负面") != std::string::npos ||
                               tgt.find("负向") != std::string::npos || tgt == "差评") {
                        sent_en = "negative";
                    } else if (tgt.find("中立") != std::string::npos || tgt.find("中性") != std::string::npos) {
                        sent_en = "neutral";
                    }
                    if (!sent_en.empty()) {
                        // Strip Firefly prompt prefix/suffix lines so only the clean sentence remains
                        std::vector<std::string> slines;
                        std::istringstream iss(inp);
                        std::string sl;
                        while (std::getline(iss, sl)) {
                            sl = trim_copy(sl);
                            if (sl.empty()) continue;
                            if (sl.find("情感分析") != std::string::npos ||
                                sl.find("评论表达") != std::string::npos ||
                                sl.find("选项：") != std::string::npos ||
                                sl.find("哪种情感") != std::string::npos ||
                                sl.find("消极还是积极") != std::string::npos ||
                                sl.find("积极还是消极") != std::string::npos ||
                                sl.find("判断下面") != std::string::npos) {
                                continue;
                            }
                            slines.push_back(std::move(sl));
                        }
                        std::string core;
                        for (size_t li = 0; li < slines.size(); ++li) {
                            if (li > 0) core.push_back(' ');
                            core.append(slines[li]);
                        }
                        if (core.size() >= 12 && core.size() <= 600) {
                            const u64 s = sent_seq++;
                            std::string prompt;
                            if ((s % 2) == 0) {
                                prompt = "请判断下面句子的情感倾向，输出严格 JSON 对象 {\"sentiment\": \"positive\"|\"negative\"|\"neutral\"}。\n文本：" + core;
                            } else {
                                prompt = "Classify the sentiment of the sentence as JSON {\"sentiment\": \"positive\"|\"negative\"|\"neutral\"}.\nText: " + core;
                            }
                            const std::string js = "{\"sentiment\": \"" + sent_en + "\"}";
                            std::vector<std::pair<std::string, std::string>> msgs = {
                                {"user", std::move(prompt)},
                                {"assistant", js}
                            };
                            (void)try_accept_record(msgs, true, true, sent_json_pool);
                            return true;
                        }
                    }
                }

                // Keep natural practical ZH tasks (require substantive output >= 12 bytes for summary/QA)
                if (tgt.size() >= 12 && zh_pool.size() < cfg.max_firefly_zh * 3) {
                    std::vector<std::pair<std::string, std::string>> msgs = {
                        {"user", inp},
                        {"assistant", tgt}
                    };
                    (void)try_accept_record(msgs, false, true, zh_pool);
                }
                return true;
            });
        }
        take_capped(zh_pool, cfg.max_firefly_zh, stats.kept_firefly_zh);
        take_capped(sent_json_pool, cfg.max_firefly_json_sent, stats.kept_firefly_json);
    }

    // ------------------------------------------------------------------------
    // Pool 6: COIG-CQIA (Apache-2.0, High-Quality Curated Chinese QA)
    // ------------------------------------------------------------------------
    {
        std::vector<SftHqRecord> pool;
        for (const auto& p : cfg.coig_paths) {
            (void)stream_json_records(p, [&](const JsonValue& rec) {
                if (!rec.is_object()) return true;
                const std::string instr = trim_copy(rec.get_string("instruction"));
                const std::string inp   = trim_copy(rec.get_string("input"));
                const std::string out   = trim_copy(rec.get_string("output"));
                if (instr.empty() || out.size() < 16) return true;
                std::string u = instr;
                if (!inp.empty()) { u.append("\n\n"); u.append(inp); }
                std::vector<std::pair<std::string, std::string>> msgs = {
                    {"user", std::move(u)},
                    {"assistant", out}
                };
                (void)try_accept_record(msgs, false, true, pool);
                return true;
            });
        }
        take_capped(pool, cfg.max_coig, stats.kept_coig_zh);
    }

    // ------------------------------------------------------------------------
    // Pool 7: SlimOrca (MIT, Concise High-Density English Reasoning)
    // ------------------------------------------------------------------------
    {
        std::vector<SftHqRecord> pool;
        const u64 scan_cap = (cfg.max_slimorca > 0) ? (cfg.max_slimorca * 4) : 100000ULL;
        for (const auto& p : cfg.slimorca_paths) {
            (void)stream_json_records(p, [&](const JsonValue& rec) {
                if (pool.size() >= scan_cap) return false;
                const JsonValue* conv = rec.get("conversations");
                if (!conv || !conv->is_array()) return true;
                std::vector<std::pair<std::string, std::string>> msgs;
                size_t total_sz = 0;
                for (const auto& t : conv->arr_val) {
                    if (!t.is_object()) continue;
                    std::string r = normalize_role(t.get_string("from"));
                    std::string v = trim_copy(t.get_string("value"));
                    if (r.empty() || v.empty()) continue;
                    total_sz += v.size();
                    msgs.emplace_back(std::move(r), std::move(v));
                }
                if (total_sz > 3500) { ++stats.dropped_quality; return true; }
                (void)try_accept_record(msgs, false, true, pool);
                return true;
            });
        }
        take_capped(pool, cfg.max_slimorca, stats.kept_slimorca_en);
    }

    // Final deterministic shuffle & write
    std::shuffle(all_records.begin(), all_records.end(), rng);

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_jsonl);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    std::ofstream ofs(output_jsonl, std::ios::binary);
    if (!ofs) {
        return Status::Error(StatusCode::IO_ERROR, "Failed writing HQ SFT JSONL: " + output_jsonl);
    }
    for (const auto& item : all_records) {
        ofs.write(item.line.data(), static_cast<std::streamsize>(item.line.size()));
        ofs.put('\n');
        stats.total_turns += item.turns;
        stats.total_bytes += item.line.size() + 1;
    }
    stats.total_kept = all_records.size();
    if (stats_out != nullptr) *stats_out = stats;
    return Status::Ok();
}

// ============================================================================
// 6. Balanced 1:1 ZH/EN DPO Dataset Builder
// ============================================================================
Status prepare_dpo_balanced_dataset(const std::vector<std::string>& zh_paths,
                                    const std::vector<std::string>& en_paths,
                                    const std::string& output_jsonl,
                                    u64 max_per_lang,
                                    u64 seed,
                                    DpoPrepStats* stats_out) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path op(output_jsonl);
    if (op.has_parent_path()) fs::create_directories(op.parent_path(), ec);

    const std::string tmp_zh = output_jsonl + ".zh.tmp";
    const std::string tmp_en = output_jsonl + ".en.tmp";
    DpoPrepStats sz{}, se{};
    Status st1 = prepare_dpo_dataset(zh_paths, tmp_zh, max_per_lang, seed, &sz);
    if (!st1.ok()) return st1;
    const u64 en_cap = (max_per_lang > 0) ? std::min(max_per_lang, sz.kept_records) : sz.kept_records;
    Status st2 = prepare_dpo_dataset(en_paths, tmp_en, en_cap, seed + 1, &se);
    if (!st2.ok()) {
        std::remove(tmp_zh.c_str());
        return st2;
    }

    std::vector<std::string> lines;
    auto read_all = [&](const std::string& p) {
        std::ifstream ifs(p, std::ios::binary);
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) lines.push_back(std::move(line));
        }
    };
    read_all(tmp_zh);
    read_all(tmp_en);
    std::remove(tmp_zh.c_str());
    std::remove(tmp_en.c_str());

    std::mt19937_64 rng(seed);
    std::shuffle(lines.begin(), lines.end(), rng);

    std::ofstream ofs(output_jsonl, std::ios::binary);
    if (!ofs) return Status::Error(StatusCode::IO_ERROR, "Failed writing balanced DPO: " + output_jsonl);
    DpoPrepStats total{};
    total.input_records   = sz.input_records + se.input_records;
    total.dropped_records = sz.dropped_records + se.dropped_records;
    total.dedup_dropped   = sz.dedup_dropped + se.dedup_dropped;
    total.kept_records    = lines.size();
    for (const auto& l : lines) {
        ofs.write(l.data(), static_cast<std::streamsize>(l.size()));
        ofs.put('\n');
        total.total_bytes += l.size() + 1;
    }
    if (stats_out != nullptr) *stats_out = total;
    return Status::Ok();
}

} // namespace flint
