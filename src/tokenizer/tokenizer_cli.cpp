#include "bpe.hpp"
#include "flint/model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace flint {

namespace {

void print_tok_usage() {
    std::printf(
        "Usage: flint tokenizer <subcommand> [options]\n\n"
        "Subcommands:\n"
        "  train       --input <path> [--input <path>...] --output <model.ftok>\n"
        "              [--vocab-size 32768] [--threads 24] [--max-bytes 0] [--min-freq 2]\n"
        "  encode      --model <model.ftok> --input <path> [--input <path>...] --output <out.fbin>\n"
        "              [--threads 24] [--no-eot] [--plain-text]\n"
        "  inspect     --model <model.ftok> [--bench <file>] [--threads 24]\n"
        "  verify-fbin --input <shard.fbin> [--model <model.ftok> --preview 64]\n");
}

int cmd_tok_train(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string output;
    BpeTrainConfig cfg;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) {
            inputs.emplace_back(argv[++i]);
        } else if ((a == "--output" || a == "-o") && i + 1 < argc) {
            output = argv[++i];
        } else if (a == "--vocab-size" && i + 1 < argc) {
            cfg.vocab_size = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--threads" && i + 1 < argc) {
            cfg.num_threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--max-bytes" && i + 1 < argc) {
            cfg.max_train_bytes = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--min-freq" && i + 1 < argc) {
            cfg.min_pair_freq = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--max-unique-chunks" && i + 1 < argc) {
            cfg.max_unique_chunks = std::strtoull(argv[++i], nullptr, 10);
        } else if (a == "--quiet") {
            cfg.verbose = false;
        } else {
            std::fprintf(stderr, "[tokenizer train] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (inputs.empty() || output.empty()) {
        print_tok_usage();
        return 1;
    }

    BPETokenizer tok;
    BpeTrainStats stats{};
    Status st = tok.train_from_files(inputs, cfg, &stats);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] BPE training failed: %s\n", st.message.c_str());
        return 1;
    }
    st = tok.save(output);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] Failed saving tokenizer: %s\n", st.message.c_str());
        return 1;
    }

    std::printf(
        "[OK] Trained Byte-Level BPE tokenizer -> %s\n"
        "  vocab_size     : %u (%u merges + 256 bytes + 8 special)\n"
        "  input_bytes    : %llu (%.2f MiB, %llu docs)\n"
        "  chunks         : %llu total, %llu unique kept\n"
        "  timing         : pretok=%.2fs, merge=%.2fs, total=%.2fs\n",
        output.c_str(),
        stats.final_vocab_size, stats.num_merges,
        static_cast<unsigned long long>(stats.input_bytes),
        static_cast<double>(stats.input_bytes) / static_cast<double>(MiB),
        static_cast<unsigned long long>(stats.input_docs),
        static_cast<unsigned long long>(stats.total_chunks),
        static_cast<unsigned long long>(stats.unique_chunks),
        stats.pretok_sec, stats.merge_sec, stats.total_sec);
    return 0;
}

int cmd_tok_encode(int argc, char** argv) {
    std::string model_path;
    std::vector<std::string> inputs;
    std::string output;
    u32 threads = 0;
    bool append_eot = true;
    bool nul_delim = true;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--model" || a == "-m") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((a == "--input" || a == "-i") && i + 1 < argc) {
            inputs.emplace_back(argv[++i]);
        } else if ((a == "--output" || a == "-o") && i + 1 < argc) {
            output = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--no-eot") {
            append_eot = false;
        } else if (a == "--plain-text") {
            nul_delim = false;
        } else {
            std::fprintf(stderr, "[tokenizer encode] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty() || inputs.empty() || output.empty()) {
        print_tok_usage();
        return 1;
    }

    BPETokenizer tok;
    Status st = tok.load(model_path);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] Failed loading tokenizer: %s\n", st.message.c_str());
        return 1;
    }

    TokenizeFileStats stats{};
    st = tok.encode_corpus_to_fbin(inputs, output, threads, append_eot, nul_delim, &stats);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] Encoding failed: %s\n", st.message.c_str());
        return 1;
    }

    std::printf(
        "[OK] Packed .fbin shard -> %s\n"
        "  input_bytes    : %llu (%.2f MiB, %llu docs)\n"
        "  output_tokens  : %llu (%.2f M tokens, %.2f MiB on disk)\n"
        "  compression    : %.3f bytes/token\n"
        "  throughput     : %.2f MB/s (elapsed=%.2fs)\n",
        output.c_str(),
        static_cast<unsigned long long>(stats.input_bytes),
        static_cast<double>(stats.input_bytes) / static_cast<double>(MiB),
        static_cast<unsigned long long>(stats.input_docs),
        static_cast<unsigned long long>(stats.output_tokens),
        static_cast<double>(stats.output_tokens) / 1e6,
        static_cast<double>(sizeof(FbinHeader) + stats.output_tokens * sizeof(u16)) / static_cast<double>(MiB),
        stats.bytes_per_tok,
        stats.mb_per_sec,
        stats.elapsed_sec);
    return 0;
}

int cmd_tok_inspect(int argc, char** argv) {
    std::string model_path;
    std::string bench_path;
    u32 threads = 0;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--model" || a == "-m") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--bench" && i + 1 < argc) {
            bench_path = argv[++i];
        } else if (a == "--threads" && i + 1 < argc) {
            threads = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr, "[tokenizer inspect] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty()) {
        print_tok_usage();
        return 1;
    }

    BPETokenizer tok;
    Status st = tok.load(model_path);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
        return 1;
    }

    std::printf("Tokenizer: %s | vocab_size=%u | merges=%u\n",
                model_path.c_str(), tok.vocab_size(), tok.num_merges());

    const char* sample_en =
        "Transformer language models combine multi-head self-attention, rotary position embeddings, "
        "and SwiGLU feed-forward networks to achieve strong in-context reasoning across 2048 tokens.";
    const char* sample_zh =
        "大语言模型通过字节级子词分词、旋转位置编码与分组查询注意力机制，在有限显存条件下实现了高效的中英文理解、代码生成与多轮对话能力。";
    const char* sample_code =
        "template <typename T>\nvoid rmsnorm_forward(const T* x, T* out, int rows, int dim) {\n"
        "    for (int i = 0; i < rows; ++i) out[i] = x[i];\n}\n";

    auto report_sample = [&](const char* label, const char* text) {
        const std::string_view sv(text);
        const auto ids = tok.encode(sv, false);
        const std::string dec = tok.decode(ids, false);
        const bool lossless = (dec == sv);
        std::printf("  [%s] bytes=%zu tokens=%zu bytes/tok=%.3f lossless=%s\n",
                    label, sv.size(), ids.size(),
                    ids.empty() ? 0.0 : static_cast<double>(sv.size()) / static_cast<double>(ids.size()),
                    lossless ? "PASS" : "FAIL");
    };

    report_sample("EN  ", sample_en);
    report_sample("ZH  ", sample_zh);
    report_sample("CODE", sample_code);

    if (!bench_path.empty()) {
        std::string tmp_fbin = "/tmp/flint_tok_bench.fbin";
        TokenizeFileStats stats{};
        st = tok.encode_corpus_to_fbin({bench_path}, tmp_fbin, threads, true, true, &stats);
        std::remove(tmp_fbin.c_str());
        if (!st.ok()) {
            std::fprintf(stderr, "[ERROR] bench failed: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("  [BENCH] file=%s bytes=%.2f MiB tokens=%llu bytes/tok=%.3f throughput=%.2f MB/s (%.2fs)\n",
                    bench_path.c_str(),
                    static_cast<double>(stats.input_bytes) / static_cast<double>(MiB),
                    static_cast<unsigned long long>(stats.output_tokens),
                    stats.bytes_per_tok,
                    stats.mb_per_sec,
                    stats.elapsed_sec);
    }
    return 0;
}

int cmd_tok_verify(int argc, char** argv) {
    std::string input;
    std::string model_path;
    u32 preview = 0;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--input" || a == "-i") && i + 1 < argc) {
            input = argv[++i];
        } else if ((a == "--model" || a == "-m") && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--preview" && i + 1 < argc) {
            preview = static_cast<u32>(std::strtoul(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr, "[tokenizer verify-fbin] Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }
    if (input.empty()) {
        print_tok_usage();
        return 1;
    }

    FbinReader reader;
    Status st = reader.open(input);
    if (!st.ok()) {
        std::fprintf(stderr, "[FAIL] %s\n", st.message.c_str());
        return 1;
    }
    u16 max_id = 0;
    st = reader.verify(&max_id);
    if (!st.ok()) {
        std::fprintf(stderr, "[FAIL] %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[PASS] %s | version=%u vocab=%u tokens=%llu (%.2f M) max_id=%u flags=0x%x size=%.2f MiB\n",
                input.c_str(),
                reader.header().version,
                reader.vocab_size(),
                static_cast<unsigned long long>(reader.num_tokens()),
                static_cast<double>(reader.num_tokens()) / 1e6,
                static_cast<unsigned>(max_id),
                reader.header().flags,
                static_cast<double>(reader.file_size()) / static_cast<double>(MiB));

    if (!model_path.empty() && preview > 0) {
        BPETokenizer tok;
        st = tok.load(model_path);
        if (st.ok()) {
            const size_t n = std::min<size_t>(preview, static_cast<size_t>(reader.num_tokens()));
            std::printf("--- Preview (%zu tokens) ---\n%s\n",
                        n, tok.decode(reader.data(), n, false).c_str());
        }
    }
    return 0;
}

} // namespace

int cmd_tokenizer(int argc, char** argv) {
    if (argc < 1 || std::strcmp(argv[0], "-h") == 0 || std::strcmp(argv[0], "--help") == 0) {
        print_tok_usage();
        return 0;
    }
    const std::string sub = argv[0];
    if (sub == "train")       return cmd_tok_train(argc - 1, argv + 1);
    if (sub == "encode")      return cmd_tok_encode(argc - 1, argv + 1);
    if (sub == "inspect")     return cmd_tok_inspect(argc - 1, argv + 1);
    if (sub == "verify-fbin") return cmd_tok_verify(argc - 1, argv + 1);

    std::fprintf(stderr, "[tokenizer] Unknown subcommand: %s\n", sub.c_str());
    print_tok_usage();
    return 1;
}

} // namespace flint
