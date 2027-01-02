#include "data_pipeline.hpp"
#include "format_readers.hpp"
#include "flint/model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace flint {

namespace {

void print_data_usage() {
    std::printf(
        "Usage: flint data <subcommand> [options]\n\n"
        "Subcommands:\n"
        "  clean           --input <path>... --output <out.fdoc> [--source <name>] [--field text]\n"
        "                  [--lang auto|en|zh|code] [--threads 24] [--max-output-bytes 0]\n"
        "                  [--report <stats.tsv>]\n"
        "  dedup           --input <in.fdoc>... --output <out.fdoc> [--threads 24]\n"
        "                  [--eval-decontam <dir|file>...] [--no-simhash] [--report <stats.tsv>]\n"
        "  mix             --source <name:path:weight[:max_bytes]>... --output <mixed.fdoc>\n"
        "                  [--target-bytes 0] [--seed 42]\n"
        "  prepare-sft     --input <path>... --output <sft.jsonl> [--max-records 0] [--seed 42]\n"
        "  prepare-sft-hq  --output <sft_320m_hq.jsonl> [--coig <p>] [--firefly <p>]\n"
        "                  [--hermes-json <p>] [--json-training <p>] [--instructie-zh <p>]\n"
        "                  [--instructie-en <p>] [--slimorca <p>] [--seed 42]\n"
        "  prepare-sft-v2  --output <sft_v2.jsonl> [--coig <p>] [--firefly <p>] [--code-alpaca <p>]\n"
        "                  [--python-code-pq <p>] [--instructie-zh <p>] [--instructie-en <p>]\n"
        "                  [--slimorca <p>] [--distilled <p>] [--distilled-repeat 2] [--seed 42]\n"
        "  distill-to-fdoc --input <distill.jsonl>... --output <distill.fdoc> [--repeat 1]\n"
        "  gen-distill-seeds --zh-wiki <fdoc> --en-wiki <fdoc> --zh-edu <fdoc> --en-edu <fdoc>\n"
        "                  --instructie-zh <json> --instructie-en <json>\n"
        "                  --out-textbook <tb.jsonl> --out-sft <sft.jsonl>\n"
        "  prepare-dpo     --input <path>... --output <dpo.jsonl> [--max-records 0] [--seed 42]\n"
        "  prepare-dpo-balanced --zh <p>... --en <p>... --output <dpo.jsonl> [--max-per-lang 0] [--seed 42]\n"
        "  prepare-eval    --raw-dir <eval/raw> --out-dir <eval/clean>\n"
        "  inspect-parquet --input <file.parquet> [--preview 2]\n");
}

int cmd_data_clean(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string output;
    std::string report_path;
    CleanConfig cfg;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) inputs.emplace_back(argv[++i]);
        else if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--source" && i + 1 < argc) cfg.source_name = argv[++i];
        else if (a == "--field" && i + 1 < argc) cfg.text_field = argv[++i];
        else if (a == "--lang" && i + 1 < argc) cfg.lang_hint = argv[++i];
        else if (a == "--threads" && i + 1 < argc) cfg.num_threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--min-bytes" && i + 1 < argc) cfg.min_bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-output-bytes" && i + 1 < argc) cfg.max_output_bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--report" && i + 1 < argc) report_path = argv[++i];
        else if (a == "--no-pii") cfg.mask_pii = false;
        else if (a == "--quiet") cfg.verbose = false;
        else {
            std::fprintf(stderr, "[data clean] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    if (inputs.empty() || output.empty()) {
        print_data_usage();
        return 1;
    }

    CleanStats st_res{};
    Status st = run_cleaner(inputs, output, cfg, &st_res);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
        return 1;
    }

    std::printf(
        "[OK] Cleaned [%s] -> %s\n"
        "  input           : %llu docs (%.2f MiB)\n"
        "  kept            : %llu docs (%.2f MiB) | doc_keep=%.2f%% byte_keep=%.2f%%\n"
        "  drops           : utf8/empty=%llu short=%llu long=%llu sym/dig=%llu boilerplate=%llu repeat=%llu\n"
        "  lang_breakdown  : en=%llu zh=%llu code=%llu mixed=%llu | pii_masked=%llu\n"
        "  throughput      : %.2f MB/s (%.2fs)\n",
        st_res.source_name.c_str(), output.c_str(),
        static_cast<unsigned long long>(st_res.input_docs),
        static_cast<double>(st_res.input_bytes) / static_cast<double>(MiB),
        static_cast<unsigned long long>(st_res.kept_docs),
        static_cast<double>(st_res.kept_bytes) / static_cast<double>(MiB),
        st_res.doc_keep_ratio() * 100.0, st_res.byte_keep_ratio() * 100.0,
        static_cast<unsigned long long>(st_res.drop_empty_or_utf8),
        static_cast<unsigned long long>(st_res.drop_too_short),
        static_cast<unsigned long long>(st_res.drop_too_long),
        static_cast<unsigned long long>(st_res.drop_symbol_digit),
        static_cast<unsigned long long>(st_res.drop_boilerplate),
        static_cast<unsigned long long>(st_res.drop_repetition),
        static_cast<unsigned long long>(st_res.docs_en),
        static_cast<unsigned long long>(st_res.docs_zh),
        static_cast<unsigned long long>(st_res.docs_code),
        static_cast<unsigned long long>(st_res.docs_mixed),
        static_cast<unsigned long long>(st_res.pii_redactions),
        st_res.mb_per_sec, st_res.elapsed_sec);

    if (!report_path.empty()) {
        const bool need_header = !std::ifstream(report_path).good();
        std::ofstream rfs(report_path, std::ios::app);
        if (need_header) {
            rfs << "source\tinput_docs\tinput_bytes\tkept_docs\tkept_bytes\t"
                   "drop_utf8\tdrop_short\tdrop_long\tdrop_sym_dig\tdrop_boiler\tdrop_rep\t"
                   "pii_masked\tdocs_en\tdocs_zh\tdocs_code\tdocs_mixed\telapsed_s\tmb_s\n";
        }
        rfs << st_res.source_name << '\t' << st_res.input_docs << '\t' << st_res.input_bytes << '\t'
            << st_res.kept_docs << '\t' << st_res.kept_bytes << '\t'
            << st_res.drop_empty_or_utf8 << '\t' << st_res.drop_too_short << '\t'
            << st_res.drop_too_long << '\t' << st_res.drop_symbol_digit << '\t'
            << st_res.drop_boilerplate << '\t' << st_res.drop_repetition << '\t'
            << st_res.pii_redactions << '\t' << st_res.docs_en << '\t' << st_res.docs_zh << '\t'
            << st_res.docs_code << '\t' << st_res.docs_mixed << '\t'
            << st_res.elapsed_sec << '\t' << st_res.mb_per_sec << '\n';
    }
    return 0;
}

int cmd_data_dedup(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string output;
    std::string report_path;
    DedupConfig cfg;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) inputs.emplace_back(argv[++i]);
        else if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--threads" && i + 1 < argc) cfg.num_threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--eval-decontam" && i + 1 < argc) cfg.eval_decontam_paths.emplace_back(argv[++i]);
        else if (a == "--no-simhash") cfg.enable_near_simhash = false;
        else if (a == "--no-exact") cfg.enable_exact = false;
        else if (a == "--max-hamming" && i + 1 < argc) cfg.simhash_max_hamming = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--report" && i + 1 < argc) report_path = argv[++i];
        else if (a == "--quiet") cfg.verbose = false;
        else {
            std::fprintf(stderr, "[data dedup] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    if (inputs.empty() || output.empty()) {
        print_data_usage();
        return 1;
    }

    DedupStats dstats{};
    Status st = run_dedup(inputs, output, cfg, &dstats);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
        return 1;
    }

    if (!report_path.empty()) {
        std::ofstream rfs(report_path);
        rfs << "input_docs\tinput_bytes\tkept_docs\tkept_bytes\tdrop_exact\tdrop_simhash\tdrop_decontam\teval_ngrams\telapsed_s\tmb_s\n"
            << dstats.input_docs << '\t' << dstats.input_bytes << '\t'
            << dstats.kept_docs << '\t' << dstats.kept_bytes << '\t'
            << dstats.drop_exact_dup << '\t' << dstats.drop_near_simhash << '\t'
            << dstats.drop_decontaminated << '\t' << dstats.eval_ngrams_indexed << '\t'
            << dstats.elapsed_sec << '\t' << dstats.mb_per_sec << '\n';
    }
    return 0;
}

int cmd_data_mix(int argc, char** argv) {
    std::vector<MixSource> sources;
    std::string output;
    MixConfig cfg;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--source" && i + 1 < argc) {
            // Format: name:path:weight[:max_bytes]
            const std::string spec = argv[++i];
            std::vector<std::string> parts;
            size_t p = 0;
            while (p <= spec.size()) {
                size_t c = spec.find(':', p);
                if (c == std::string::npos) {
                    parts.push_back(spec.substr(p));
                    break;
                }
                parts.push_back(spec.substr(p, c - p));
                p = c + 1;
            }
            if (parts.size() < 3) {
                std::fprintf(stderr, "[data mix] Invalid --source spec (expected name:path:weight[:max_bytes]): %s\n", spec.c_str());
                return 1;
            }
            MixSource ms;
            ms.name = parts[0];
            ms.path = parts[1];
            ms.weight = std::strtod(parts[2].c_str(), nullptr);
            if (parts.size() >= 4 && !parts[3].empty()) {
                ms.max_bytes = std::strtoull(parts[3].c_str(), nullptr, 10);
            }
            sources.push_back(std::move(ms));
        } else if ((a == "--output" || a == "-o") && i + 1 < argc) {
            output = argv[++i];
        } else if (a == "--target-bytes" && i + 1 < argc) {
            cfg.target_total_bytes = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--seed" && i + 1 < argc) {
            cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        } else {
            std::fprintf(stderr, "[data mix] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    if (sources.empty() || output.empty()) {
        print_data_usage();
        return 1;
    }

    MixStats mstats{};
    Status st = run_mixer(sources, output, cfg, &mstats);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
        return 1;
    }
    return 0;
}

int cmd_data_prepare_sft(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string output;
    u64 max_records = 0;
    u64 seed = 42;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) inputs.emplace_back(argv[++i]);
        else if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--max-records" && i + 1 < argc) max_records = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "[data prepare-sft] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (inputs.empty() || output.empty()) { print_data_usage(); return 1; }

    SftPrepStats stats{};
    Status st = prepare_sft_dataset(inputs, output, max_records, seed, &stats);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[OK] SFT dataset -> %s | in=%llu kept=%llu dropped=%llu dedup=%llu turns=%llu size=%.2f MiB\n",
                output.c_str(),
                static_cast<unsigned long long>(stats.input_records),
                static_cast<unsigned long long>(stats.kept_records),
                static_cast<unsigned long long>(stats.dropped_records),
                static_cast<unsigned long long>(stats.dedup_dropped),
                static_cast<unsigned long long>(stats.total_turns),
                static_cast<double>(stats.total_bytes) / static_cast<double>(MiB));
    return 0;
}

int cmd_data_prepare_dpo(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string output;
    u64 max_records = 0;
    u64 seed = 42;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) inputs.emplace_back(argv[++i]);
        else if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--max-records" && i + 1 < argc) max_records = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "[data prepare-dpo] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (inputs.empty() || output.empty()) { print_data_usage(); return 1; }

    DpoPrepStats stats{};
    Status st = prepare_dpo_dataset(inputs, output, max_records, seed, &stats);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[OK] DPO dataset -> %s | in=%llu kept=%llu dropped=%llu dedup=%llu size=%.2f MiB\n",
                output.c_str(),
                static_cast<unsigned long long>(stats.input_records),
                static_cast<unsigned long long>(stats.kept_records),
                static_cast<unsigned long long>(stats.dropped_records),
                static_cast<unsigned long long>(stats.dedup_dropped),
                static_cast<double>(stats.total_bytes) / static_cast<double>(MiB));
    return 0;
}

int cmd_data_prepare_eval(int argc, char** argv) {
    std::string raw_dir, out_dir;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--raw-dir" && i + 1 < argc) raw_dir = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else { std::fprintf(stderr, "[data prepare-eval] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (raw_dir.empty() || out_dir.empty()) { print_data_usage(); return 1; }

    EvalPrepStats stats{};
    Status st = prepare_eval_suite(raw_dir, out_dir, &stats);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[OK] Eval suite -> %s | WikiText2=%llu B | HellaSwag=%llu | PIQA=%llu | ARC-E=%llu | ARC-C=%llu | C-Eval=%llu\n",
                out_dir.c_str(),
                static_cast<unsigned long long>(stats.wikitext2_bytes),
                static_cast<unsigned long long>(stats.hellaswag_items),
                static_cast<unsigned long long>(stats.piqa_items),
                static_cast<unsigned long long>(stats.arc_easy_items),
                static_cast<unsigned long long>(stats.arc_chal_items),
                static_cast<unsigned long long>(stats.ceval_items));
    return 0;
}

int cmd_data_inspect_parquet(int argc, char** argv) {
    std::string input;
    u32 preview = 1;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) input = argv[++i];
        else if (a == "--preview" && i + 1 < argc) preview = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
    }
    if (input.empty()) { print_data_usage(); return 1; }

    ParquetFileSummary sum{};
    Status st = inspect_parquet_file(input, sum);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("Parquet: %s | rows=%lld | row_groups=%zu | created_by=%s\n",
                input.c_str(), static_cast<long long>(sum.num_rows),
                sum.num_row_groups, sum.created_by.c_str());
    for (size_t i = 0; i < sum.leaf_columns.size(); ++i) {
        const char* codec = (i < sum.codecs.size()) ? sum.codecs[i].c_str() : "?";
        std::printf("  col[%zu]: %-32s codec=%s\n", i, sum.leaf_columns[i].c_str(), codec);
    }

    if (preview > 0) {
        u32 shown = 0;
        st = read_parquet_rows(input, {}, [&](const ParquetRow& row) {
            std::printf("--- row %u ---\n", shown);
            for (const auto& kv : row.cols) {
                if (!kv.second.list.empty()) {
                    std::printf("  %s: [list len=%zu, first=\"%.80s\"]\n",
                                kv.first.c_str(), kv.second.list.size(), kv.second.list[0].c_str());
                } else {
                    std::printf("  %s: \"%.120s\"\n", kv.first.c_str(), kv.second.scalar.c_str());
                }
            }
            return ++shown < preview;
        });
        if (!st.ok()) { std::fprintf(stderr, "[ERROR] preview failed: %s\n", st.message.c_str()); return 1; }
    }
    return 0;
}

int cmd_data_prepare_sft_hq(int argc, char** argv) {
    SftHqConfig cfg;
    std::string output;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--coig" && i + 1 < argc) cfg.coig_paths.emplace_back(argv[++i]);
        else if (a == "--firefly" && i + 1 < argc) cfg.firefly_paths.emplace_back(argv[++i]);
        else if (a == "--hermes-json" && i + 1 < argc) cfg.hermes_json_paths.emplace_back(argv[++i]);
        else if (a == "--json-training" && i + 1 < argc) cfg.json_training_paths.emplace_back(argv[++i]);
        else if (a == "--instructie-zh" && i + 1 < argc) cfg.instructie_zh_paths.emplace_back(argv[++i]);
        else if (a == "--instructie-en" && i + 1 < argc) cfg.instructie_en_paths.emplace_back(argv[++i]);
        else if (a == "--slimorca" && i + 1 < argc) cfg.slimorca_paths.emplace_back(argv[++i]);
        else if (a == "--max-coig" && i + 1 < argc) cfg.max_coig = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-firefly-zh" && i + 1 < argc) cfg.max_firefly_zh = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-firefly-json" && i + 1 < argc) cfg.max_firefly_json_sent = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-hermes-json" && i + 1 < argc) cfg.max_hermes_json = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-json-training" && i + 1 < argc) cfg.max_json_training = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-instructie-zh" && i + 1 < argc) cfg.max_instructie_zh = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-instructie-en" && i + 1 < argc) cfg.max_instructie_en = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-slimorca" && i + 1 < argc) cfg.max_slimorca = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed" && i + 1 < argc) cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "[data prepare-sft-hq] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (output.empty()) { print_data_usage(); return 1; }

    SftHqStats stats{};
    Status st = prepare_sft_hq_dataset(cfg, output, &stats);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    const f64 json_pct = stats.total_kept > 0
        ? (100.0 * static_cast<f64>(stats.total_json_strict) / static_cast<f64>(stats.total_kept))
        : 0.0;
    std::printf(
        "[OK] SFT-HQ dataset -> %s\n"
        "  total_kept     : %llu records (%llu turns, %.2f MiB)\n"
        "  strict_json    : %llu (%.1f%%, 100%% RFC-8259 verified)\n"
        "  breakdown      : coig_zh=%llu firefly_zh=%llu firefly_json=%llu hermes_json=%llu "
        "json_train=%llu instructie_zh=%llu instructie_en=%llu slimorca_en=%llu\n"
        "  filtered_out   : quality=%llu invalid_json=%llu dedup=%llu\n",
        output.c_str(),
        static_cast<unsigned long long>(stats.total_kept),
        static_cast<unsigned long long>(stats.total_turns),
        static_cast<double>(stats.total_bytes) / static_cast<double>(MiB),
        static_cast<unsigned long long>(stats.total_json_strict), json_pct,
        static_cast<unsigned long long>(stats.kept_coig_zh),
        static_cast<unsigned long long>(stats.kept_firefly_zh),
        static_cast<unsigned long long>(stats.kept_firefly_json),
        static_cast<unsigned long long>(stats.kept_hermes_json),
        static_cast<unsigned long long>(stats.kept_json_training),
        static_cast<unsigned long long>(stats.kept_instructie_zh),
        static_cast<unsigned long long>(stats.kept_instructie_en),
        static_cast<unsigned long long>(stats.kept_slimorca_en),
        static_cast<unsigned long long>(stats.dropped_quality),
        static_cast<unsigned long long>(stats.dropped_invalid_json),
        static_cast<unsigned long long>(stats.dropped_dedup));
    return 0;
}

int cmd_data_prepare_dpo_balanced(int argc, char** argv) {
    std::vector<std::string> zh_paths, en_paths;
    std::string output;
    u64 max_per_lang = 0;
    u64 seed = 42;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--zh" && i + 1 < argc) zh_paths.emplace_back(argv[++i]);
        else if (a == "--en" && i + 1 < argc) en_paths.emplace_back(argv[++i]);
        else if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--max-per-lang" && i + 1 < argc) max_per_lang = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "[data prepare-dpo-balanced] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (zh_paths.empty() || en_paths.empty() || output.empty()) { print_data_usage(); return 1; }

    DpoPrepStats stats{};
    Status st = prepare_dpo_balanced_dataset(zh_paths, en_paths, output, max_per_lang, seed, &stats);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[OK] Balanced 1:1 DPO -> %s | in=%llu kept=%llu dropped=%llu dedup=%llu size=%.2f MiB\n",
                output.c_str(),
                static_cast<unsigned long long>(stats.input_records),
                static_cast<unsigned long long>(stats.kept_records),
                static_cast<unsigned long long>(stats.dropped_records),
                static_cast<unsigned long long>(stats.dedup_dropped),
                static_cast<double>(stats.total_bytes) / static_cast<double>(MiB));
    return 0;
}

int cmd_data_prepare_sft_v2(int argc, char** argv) {
    SftV2Config cfg;
    std::string output;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--coig" && i + 1 < argc) cfg.coig_paths.emplace_back(argv[++i]);
        else if (a == "--firefly" && i + 1 < argc) cfg.firefly_paths.emplace_back(argv[++i]);
        else if (a == "--code-alpaca" && i + 1 < argc) cfg.code_alpaca_paths.emplace_back(argv[++i]);
        else if (a == "--python-code-pq" && i + 1 < argc) cfg.python_code_parquets.emplace_back(argv[++i]);
        else if (a == "--instructie-zh" && i + 1 < argc) cfg.instructie_zh_paths.emplace_back(argv[++i]);
        else if (a == "--instructie-en" && i + 1 < argc) cfg.instructie_en_paths.emplace_back(argv[++i]);
        else if (a == "--slimorca" && i + 1 < argc) cfg.slimorca_paths.emplace_back(argv[++i]);
        else if (a == "--distilled" && i + 1 < argc) cfg.distilled_sft_paths.emplace_back(argv[++i]);
        else if (a == "--distilled-repeat" && i + 1 < argc) cfg.distilled_repeat = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--max-coig" && i + 1 < argc) cfg.max_coig = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-firefly-zh" && i + 1 < argc) cfg.max_firefly_zh = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-firefly-json" && i + 1 < argc) cfg.max_firefly_json_sent = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-code" && i + 1 < argc) cfg.max_code_sft = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-instructie-zh" && i + 1 < argc) cfg.max_instructie_zh = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-instructie-en" && i + 1 < argc) cfg.max_instructie_en = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-slimorca" && i + 1 < argc) cfg.max_slimorca = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--max-record-bytes" && i + 1 < argc) cfg.max_record_bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--seed" && i + 1 < argc) cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "[data prepare-sft-v2] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (output.empty()) { print_data_usage(); return 1; }

    SftV2Stats stats{};
    Status st = prepare_sft_v2_dataset(cfg, output, &stats);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    const f64 json_pct = stats.total_kept > 0
        ? (100.0 * static_cast<f64>(stats.total_json_strict) / static_cast<f64>(stats.total_kept))
        : 0.0;
    std::printf(
        "[OK] SFT-v2 balanced dataset -> %s\n"
        "  total_kept     : %llu records (%llu turns, %.2f MiB)\n"
        "  strict_flat_js : %llu (%.1f%%, 100%% flat-KV RFC-8259 verified)\n"
        "  breakdown      : coig_zh=%llu firefly_zh=%llu code=%llu slimorca_en=%llu "
        "firefly_js=%llu ie_zh_js=%llu ie_en_js=%llu distilled=%llu\n"
        "  filtered_out   : quality=%llu nested_or_bad_json=%llu dedup=%llu\n",
        output.c_str(),
        static_cast<unsigned long long>(stats.total_kept),
        static_cast<unsigned long long>(stats.total_turns),
        static_cast<double>(stats.total_bytes) / static_cast<double>(MiB),
        static_cast<unsigned long long>(stats.total_json_strict), json_pct,
        static_cast<unsigned long long>(stats.kept_coig_zh),
        static_cast<unsigned long long>(stats.kept_firefly_zh),
        static_cast<unsigned long long>(stats.kept_code_sft),
        static_cast<unsigned long long>(stats.kept_slimorca_en),
        static_cast<unsigned long long>(stats.kept_firefly_json),
        static_cast<unsigned long long>(stats.kept_instructie_zh),
        static_cast<unsigned long long>(stats.kept_instructie_en),
        static_cast<unsigned long long>(stats.kept_distilled),
        static_cast<unsigned long long>(stats.dropped_quality),
        static_cast<unsigned long long>(stats.dropped_nested_json),
        static_cast<unsigned long long>(stats.dropped_dedup));
    return 0;
}

int cmd_data_distill_to_fdoc(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string output;
    u32 repeat = 1;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) inputs.emplace_back(argv[++i]);
        else if ((a == "--output" || a == "-o") && i + 1 < argc) output = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) repeat = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        else { std::fprintf(stderr, "[data distill-to-fdoc] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (inputs.empty() || output.empty()) { print_data_usage(); return 1; }
    u64 docs = 0, bytes = 0;
    Status st = distill_jsonl_to_fdoc(inputs, output, &docs, &bytes, repeat);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[OK] Distilled JSONL -> %s | docs=%llu (repeat=%u) bytes=%llu (%.2f MiB)\n",
                output.c_str(), static_cast<unsigned long long>(docs), repeat,
                static_cast<unsigned long long>(bytes),
                static_cast<double>(bytes) / static_cast<double>(MiB));
    return 0;
}

int cmd_data_gen_distill_seeds(int argc, char** argv) {
    DistillPromptGenConfig cfg;
    std::string out_tb, out_sft;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--zh-wiki" && i + 1 < argc) cfg.zh_wiki_fdoc = argv[++i];
        else if (a == "--en-wiki" && i + 1 < argc) cfg.en_wiki_fdoc = argv[++i];
        else if (a == "--zh-edu" && i + 1 < argc) cfg.zh_edu_fdoc = argv[++i];
        else if (a == "--en-edu" && i + 1 < argc) cfg.en_edu_fdoc = argv[++i];
        else if (a == "--instructie-zh" && i + 1 < argc) cfg.instructie_zh_path = argv[++i];
        else if (a == "--instructie-en" && i + 1 < argc) cfg.instructie_en_path = argv[++i];
        else if (a == "--num-textbook" && i + 1 < argc) cfg.num_textbook_prompts = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--num-sft" && i + 1 < argc) cfg.num_sft_prompts = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out-textbook" && i + 1 < argc) out_tb = argv[++i];
        else if (a == "--out-sft" && i + 1 < argc) out_sft = argv[++i];
        else if (a == "--seed" && i + 1 < argc) cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "[data gen-distill-seeds] Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (out_tb.empty() || out_sft.empty()) { print_data_usage(); return 1; }
    u64 tb = 0, sft = 0;
    Status st = generate_distill_prompt_seeds(cfg, out_tb, out_sft, &tb, &sft);
    if (!st.ok()) { std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[OK] Generated distill prompt seeds | textbook=%llu -> %s | sft=%llu -> %s\n",
                static_cast<unsigned long long>(tb), out_tb.c_str(),
                static_cast<unsigned long long>(sft), out_sft.c_str());
    return 0;
}

} // namespace

int cmd_data(int argc, char** argv) {
    if (argc < 1 || std::strcmp(argv[0], "-h") == 0 || std::strcmp(argv[0], "--help") == 0) {
        print_data_usage();
        return 0;
    }
    const std::string sub = argv[0];
    if (sub == "clean")                return cmd_data_clean(argc - 1, argv + 1);
    if (sub == "dedup")                return cmd_data_dedup(argc - 1, argv + 1);
    if (sub == "mix")                  return cmd_data_mix(argc - 1, argv + 1);
    if (sub == "prepare-sft")          return cmd_data_prepare_sft(argc - 1, argv + 1);
    if (sub == "prepare-sft-hq")       return cmd_data_prepare_sft_hq(argc - 1, argv + 1);
    if (sub == "prepare-sft-v2")       return cmd_data_prepare_sft_v2(argc - 1, argv + 1);
    if (sub == "distill-to-fdoc")      return cmd_data_distill_to_fdoc(argc - 1, argv + 1);
    if (sub == "gen-distill-seeds")    return cmd_data_gen_distill_seeds(argc - 1, argv + 1);
    if (sub == "prepare-dpo")          return cmd_data_prepare_dpo(argc - 1, argv + 1);
    if (sub == "prepare-dpo-balanced") return cmd_data_prepare_dpo_balanced(argc - 1, argv + 1);
    if (sub == "prepare-eval")         return cmd_data_prepare_eval(argc - 1, argv + 1);
    if (sub == "inspect-parquet")      return cmd_data_inspect_parquet(argc - 1, argv + 1);

    std::fprintf(stderr, "[data] Unknown subcommand: %s\n", sub.c_str());
    print_data_usage();
    return 1;
}

} // namespace flint
