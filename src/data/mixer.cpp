#include "data_pipeline.hpp"
#include "format_readers.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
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

} // namespace flint
