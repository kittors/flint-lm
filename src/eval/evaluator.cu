#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/types.hpp"
#include "../align/chat_data.hpp"
#include "../infer/engine.hpp"
#include "../model/transformer.hpp"
#include "../tokenizer/bpe.hpp"
#include "../train/dataloader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace flint {

namespace {

// Read header from .flint file to inspect architecture and weight dtype
Status read_flint_file_header(const std::string& path, FlintHeader& out_hdr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return Status::Error(StatusCode::IO_ERROR, "Cannot open .flint: " + path);
    ifs.read(reinterpret_cast<char*>(&out_hdr), sizeof(out_hdr));
    if (!ifs) return Status::Error(StatusCode::FORMAT_ERROR, "Short read on .flint header");
    return validate_flint_header(out_hdr, 0);
}

// Compute sum of NLL over masked target positions using BF16 FlintModel (fast path)
double score_continuation_bf16(FlintModel& model,
                               const std::vector<u16>& full_tokens,
                               std::size_t ctx_len,
                               i32* d_in,
                               i32* d_tg,
                               cudaStream_t stream,
                               i32* out_valid = nullptr) {
    if (full_tokens.size() < 2) {
        if (out_valid) *out_valid = 0;
        return 0.0;
    }
    const u32 max_T = model.max_seq_len();
    std::size_t start = 0;
    if (full_tokens.size() > static_cast<std::size_t>(max_T) + 1) {
        start = full_tokens.size() - (static_cast<std::size_t>(max_T) + 1);
    }
    const u32 T = static_cast<u32>(full_tokens.size() - 1 - start);
    std::vector<i32> h_in(T), h_tg(T, special_tokens::IGNORE_INDEX);
    for (u32 i = 0; i < T; ++i) {
        const std::size_t pos = start + i;
        h_in[i] = static_cast<i32>(full_tokens[pos]);
        if (pos + 1 >= ctx_len) {
            h_tg[i] = static_cast<i32>(full_tokens[pos + 1]);
        }
    }
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), T * sizeof(i32), cudaMemcpyHostToDevice, stream));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), T * sizeof(i32), cudaMemcpyHostToDevice, stream));
    float loss_sum = 0.0f;
    i32 valid = 0;
    model.forward_backward(d_in, d_tg, 1, T, 0.0f, false, &loss_sum, &valid, nullptr, nullptr, nullptr, stream);
    if (out_valid) *out_valid = valid;
    return static_cast<double>(loss_sum);
}

// Compute sum of NLL over masked target positions using InferenceEngine (works for BF16/INT8/W4A16)
double score_continuation_engine(InferenceEngine& engine,
                                 const std::vector<u16>& full_tokens,
                                 std::size_t ctx_len,
                                 i32* out_valid = nullptr) {
    if (full_tokens.size() < 2) {
        if (out_valid) *out_valid = 0;
        return 0.0;
    }
    const u32 max_T = engine.model_config().max_seq_len;
    std::size_t start = 0;
    if (full_tokens.size() > static_cast<std::size_t>(max_T) + 1) {
        start = full_tokens.size() - (static_cast<std::size_t>(max_T) + 1);
    }
    const std::size_t T = full_tokens.size() - 1 - start;
    std::vector<u16> in_toks(full_tokens.begin() + static_cast<std::ptrdiff_t>(start),
                             full_tokens.begin() + static_cast<std::ptrdiff_t>(start + T));
    std::vector<f32> logits;
    if (!engine.forward_prompt_logits_host(in_toks, logits).ok()) {
        if (out_valid) *out_valid = 0;
        return 1e9;
    }
    const std::size_t V = engine.model_config().vocab_size;
    double nll_sum = 0.0;
    i32 valid = 0;
    for (std::size_t i = 0; i < T; ++i) {
        const std::size_t pos = start + i;
        if (pos + 1 < ctx_len) continue;
        const u16 target = full_tokens[pos + 1];
        const float* row = logits.data() + i * V;
        float maxv = -1e30f;
        for (std::size_t v = 0; v < V; ++v) maxv = std::max(maxv, row[v]);
        double sum_exp = 0.0;
        for (std::size_t v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(row[v] - maxv));
        const double lse = static_cast<double>(maxv) + std::log(sum_exp);
        nll_sum += lse - static_cast<double>(row[target]);
        ++valid;
    }
    if (out_valid) *out_valid = valid;
    return nll_sum;
}

struct McqItem {
    std::string context;
    std::vector<std::string> choices;
    int label = 0;
};

bool load_mcq_dataset(const std::string& path, const std::string& task, std::vector<McqItem>& out, u32 max_items) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    out.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        json::Value root;
        if (!json::parse(line, root) || !root.is_object()) continue;
        McqItem item;
        if (task == "hellaswag") {
            item.context = root.get_string("ctx");
            const json::Value* ends = root.get("endings");
            if (!ends || !ends->is_array()) continue;
            for (const auto& e : ends->aval) {
                if (e.is_string()) item.choices.push_back(" " + e.sval);
            }
            item.label = static_cast<int>(root.get_int("label", -1));
        } else if (task == "piqa") {
            item.context = "Question: " + root.get_string("goal") + "\nAnswer:";
            item.choices.push_back(" " + root.get_string("sol1"));
            item.choices.push_back(" " + root.get_string("sol2"));
            item.label = static_cast<int>(root.get_int("label", -1));
        } else if (task == "arc_easy") {
            item.context = "Question: " + root.get_string("question") + "\nAnswer:";
            const json::Value* ch = root.get("choices");
            if (!ch || !ch->is_array()) continue;
            for (const auto& c : ch->aval) {
                if (c.is_string()) item.choices.push_back(" " + c.sval);
            }
            item.label = static_cast<int>(root.get_int("label", -1));
        } else if (task == "ceval") {
            item.context = "题目：" + root.get_string("question") + "\n答案：";
            const json::Value* ch = root.get("choices");
            if (!ch || !ch->is_array()) continue;
            for (const auto& c : ch->aval) {
                if (c.is_string()) item.choices.push_back(c.sval);
            }
            item.label = static_cast<int>(root.get_int("label", -1));
        }
        if (!item.choices.empty() && item.label >= 0 && item.label < static_cast<int>(item.choices.size())) {
            out.push_back(std::move(item));
            if (max_items > 0 && out.size() >= max_items) break;
        }
    }
    return !out.empty();
}

struct JsonEvalCase {
    std::string prompt;
    std::vector<std::string> required_keys;
    std::vector<std::pair<std::string, std::string>> expected_kv;
};

std::vector<JsonEvalCase> builtin_json_eval_cases() {
    return {
        {"Extract the person's name and city as a JSON object with keys \"name\" and \"city\".\nText: Alice Wang moved to Shanghai last spring.",
         {"name", "city"}, {{"name", "Alice Wang"}, {"city", "Shanghai"}}},
        {"Extract product and price as JSON with keys \"product\" and \"price\".\nText: The new Mechanical Keyboard costs 129 dollars.",
         {"product", "price"}, {{"product", "Mechanical Keyboard"}}},
        {"请从下面文本中提取姓名和城市，输出严格 JSON 对象，包含键 \"name\" 和 \"city\"。\n文本：张伟目前在北京从事芯片研发工作。",
         {"name", "city"}, {{"name", "张伟"}, {"city", "北京"}}},
        {"请从下面文本中提取公司名称与年份，输出严格 JSON，包含键 \"company\" 和 \"year\"。\n文本：华为在2024年发布了多款开源工具。",
         {"company", "year"}, {{"company", "华为"}}},
        {"Classify the sentiment of the sentence as JSON {\"sentiment\": \"positive\"|\"negative\"|\"neutral\"}.\nText: This GPU compiler is remarkably fast and reliable!",
         {"sentiment"}, {{"sentiment", "positive"}}},
        {"Classify the sentiment as JSON {\"sentiment\": \"positive\"|\"negative\"|\"neutral\"}.\nText: The package arrived broken and support never replied.",
         {"sentiment"}, {{"sentiment", "negative"}}},
        {"请提取订单金额和币种，输出 JSON 对象，包含键 \"amount\" 和 \"currency\"。\n文本：本次采购总计 5800 CNY。",
         {"amount", "currency"}, {{"currency", "CNY"}}},
        {"Extract book title and author as JSON with keys \"title\" and \"author\".\nText: \"The C Programming Language\" was written by Brian Kernighan.",
         {"title", "author"}, {{"author", "Brian Kernighan"}}},
        {"请提取事件日期和地点，输出 JSON，键为 \"date\" 和 \"location\"。\n文本：技术峰会定于2026-05-18在杭州国际博览中心举办。",
         {"date", "location"}, {{"date", "2026-05-18"}}},
        {"Extract language and framework as JSON with keys \"language\" and \"framework\".\nText: The engine is built in C++20 using CUDA without Python.",
         {"language", "framework"}, {{"language", "C++20"}, {"framework", "CUDA"}}}
    };
}

void print_eval_usage() {
    std::printf(
        "Usage: flint eval --model <model.flint> [options]\n"
        "  --model <path>           Path to .flint weights (BF16/INT8/W4A16, required)\n"
        "  --tokenizer <path>       Path to .ftok tokenizer (required for text/MCQ/JSON tasks)\n"
        "  --ppl-fbin <path>        Evaluate PPL on tokenized .fbin validation shard\n"
        "  --ppl-text <path>        Evaluate PPL on plain text file (e.g. wikitext2_test.txt)\n"
        "  --ppl-max-tokens <N>     Cap tokens for PPL evaluation (default 262144)\n"
        "  --hellaswag <jsonl>      Evaluate HellaSwag accuracy (raw & length-normalized)\n"
        "  --piqa <jsonl>           Evaluate PIQA accuracy\n"
        "  --arc-easy <jsonl>       Evaluate ARC-Easy accuracy\n"
        "  --ceval <jsonl>          Evaluate C-Eval accuracy\n"
        "  --max-samples <N>        Max items per MCQ benchmark (default 200; 0 = all)\n"
        "  --json-eval              Run structured JSON Schema extraction compliance eval\n"
        "  --seq-len <N>            Context length for PPL/eval (default 1024)\n"
        "  --tsv-out <path>         Save structured evaluation metrics to TSV\n"
        "  --max-vram-mb <N>        VRAM budget in MiB (<= 15360)\n");
}

void print_bench_usage() {
    std::printf(
        "Usage: flint bench --model <model.flint> [options]\n"
        "  --model <path>           Path to .flint weights (BF16/INT8/W4A16, required)\n"
        "  --prompt-lens <csv>      Prompt lengths to test (default 128,512,1024)\n"
        "  --batches <csv>          Batch sizes for decode throughput (default 1,4,8)\n"
        "  --decode-steps <N>       Timed decode steps per run (default 128)\n"
        "  --compare-graph          Benchmark both CUDA Graph OFF and ON\n"
        "  --tsv-out <path>         Write structured TSV benchmark table\n"
        "  --max-vram-mb <N>        VRAM budget in MiB (<= 15360)\n");
}

std::vector<u32> parse_csv_u32(const std::string& s) {
    std::vector<u32> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            int v = std::atoi(item.c_str());
            if (v > 0) res.push_back(static_cast<u32>(v));
        }
    }
    return res;
}

} // namespace

int cmd_eval(int argc, char** argv) {
    std::string model_path, tok_path, ppl_fbin, ppl_text;
    std::string hellaswag_path, piqa_path, arc_path, ceval_path, tsv_out;
    u32 ppl_max_tokens = 262144;
    u32 max_samples    = 200;
    u32 seq_len        = 1024;
    bool run_json_eval = false;
    u64 max_vram_mb    = DEFAULT_VRAM_BUDGET_MB;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[eval] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_eval_usage(); return 0; }
        else if (a == "--model" || a == "-m")     { if (auto* v = need(a.c_str())) model_path = v; else return 1; }
        else if (a == "--tokenizer" || a == "-t") { if (auto* v = need(a.c_str())) tok_path = v; else return 1; }
        else if (a == "--ppl-fbin")               { if (auto* v = need(a.c_str())) ppl_fbin = v; else return 1; }
        else if (a == "--ppl-text")               { if (auto* v = need(a.c_str())) ppl_text = v; else return 1; }
        else if (a == "--ppl-max-tokens")         { if (auto* v = need(a.c_str())) ppl_max_tokens = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--hellaswag")              { if (auto* v = need(a.c_str())) hellaswag_path = v; else return 1; }
        else if (a == "--piqa")                   { if (auto* v = need(a.c_str())) piqa_path = v; else return 1; }
        else if (a == "--arc-easy")               { if (auto* v = need(a.c_str())) arc_path = v; else return 1; }
        else if (a == "--ceval")                  { if (auto* v = need(a.c_str())) ceval_path = v; else return 1; }
        else if (a == "--max-samples")            { if (auto* v = need(a.c_str())) max_samples = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--seq-len")                { if (auto* v = need(a.c_str())) seq_len = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--tsv-out")                { if (auto* v = need(a.c_str())) tsv_out = v; else return 1; }
        else if (a == "--max-vram-mb")            { if (auto* v = need(a.c_str())) max_vram_mb = std::strtoull(v, nullptr, 10); else return 1; }
        else if (a == "--json-eval")              { run_json_eval = true; }
        else { std::fprintf(stderr, "[eval] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "[eval][ERROR] --model is required.\n");
        return 1;
    }

    FlintHeader hdr{};
    Status st = read_flint_file_header(model_path, hdr);
    if (!st.ok()) { std::fprintf(stderr, "[eval][ERROR] %s\n", st.message.c_str()); return 1; }
    const ModelConfig mcfg = model_config_from_header(hdr);
    const DType wdtype = static_cast<DType>(hdr.weight_dtype);
    seq_len = std::min<u32>(seq_len, mcfg.max_seq_len);

    BPETokenizer tok;
    const bool has_tok = !tok_path.empty();
    if (has_tok) {
        st = tok.load(tok_path);
        if (!st.ok()) { std::fprintf(stderr, "[eval][ERROR] Tokenizer: %s\n", st.message.c_str()); return 1; }
    }

    VramGuardConfig vcfg;
    vcfg.max_vram_mb = max_vram_mb;
    NvmlGuard guard;
    (void)guard.init(vcfg);

    std::vector<std::pair<std::string, std::string>> metrics_rows;
    auto record_metric = [&](const std::string& name, const std::string& val) {
        metrics_rows.emplace_back(name, val);
        std::printf("[eval] %-28s : %s\n", name.c_str(), val.c_str());
        std::fflush(stdout);
    };

    std::printf("[eval] Model: %s (%s, %s, %.2fM params)\n",
                model_path.c_str(), mcfg.name.c_str(), dtype_name(wdtype),
                static_cast<double>(mcfg.estimate_params()) / 1e6);

    const bool need_bf16_fast = (wdtype == DType::BF16) &&
        (!ppl_fbin.empty() || !ppl_text.empty() || !hellaswag_path.empty() ||
         !piqa_path.empty() || !arc_path.empty() || !ceval_path.empty());

    // Fast BF16 evaluation path via FlintModel (forward-only, zero optimizer memory)
    if (need_bf16_fast) {
        FlintModel model;
        st = model.init(mcfg, 1, seq_len, false, false, false, &guard, 1024);
        if (!st.ok()) { std::fprintf(stderr, "[eval][ERROR] FlintModel init: %s\n", st.message.c_str()); return 1; }

        cudaStream_t stream = nullptr;
        FLINT_CUDA_CHECK(cudaStreamCreate(&stream));
        st = model.load_flint(model_path, false, stream);
        if (!st.ok()) { std::fprintf(stderr, "[eval][ERROR] Load weights: %s\n", st.message.c_str()); cudaStreamDestroy(stream); return 1; }

        i32 *d_in = nullptr, *d_tg = nullptr;
        FLINT_CUDA_CHECK(cudaMalloc(&d_in, seq_len * sizeof(i32)));
        FLINT_CUDA_CHECK(cudaMalloc(&d_tg, seq_len * sizeof(i32)));

        auto eval_tokens_ppl = [&](const std::vector<u16>& toks, const std::string& label) {
            if (toks.size() < 2) return;
            const std::size_t limit = std::min<std::size_t>(toks.size(), ppl_max_tokens);
            double nll_sum = 0.0;
            u64 valid_sum = 0;
            const std::size_t stride = seq_len;
            for (std::size_t off = 0; off + 2 <= limit; off += stride) {
                const u32 cur_T = static_cast<u32>(std::min<std::size_t>(seq_len, limit - 1 - off));
                std::vector<i32> h_in(cur_T), h_tg(cur_T);
                for (u32 i = 0; i < cur_T; ++i) {
                    h_in[i] = static_cast<i32>(toks[off + i]);
                    h_tg[i] = static_cast<i32>(toks[off + i + 1]);
                }
                FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), cur_T * sizeof(i32), cudaMemcpyHostToDevice, stream));
                FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), cur_T * sizeof(i32), cudaMemcpyHostToDevice, stream));
                float ls = 0.0f; i32 vc = 0;
                model.forward_backward(d_in, d_tg, 1, cur_T, 0.0f, false, &ls, &vc, nullptr, nullptr, nullptr, stream);
                nll_sum += ls; valid_sum += static_cast<u64>(std::max<i32>(0, vc));
            }
            const double avg_nll = valid_sum > 0 ? nll_sum / static_cast<double>(valid_sum) : 0.0;
            const double ppl = std::exp(std::min(avg_nll, 20.0));
            char buf[128];
            std::snprintf(buf, sizeof(buf), "loss=%.4f  ppl=%.2f  (tokens=%llu)",
                          avg_nll, ppl, static_cast<unsigned long long>(valid_sum));
            record_metric(label, buf);
        };

        if (!ppl_fbin.empty()) {
            FbinDataset ds;
            if (ds.open(ppl_fbin, mcfg.vocab_size).ok()) {
                const u64 n = std::min<u64>(ds.total_tokens(), ppl_max_tokens);
                std::vector<i32> tmp_i32(static_cast<std::size_t>(n));
                ds.read_tokens_i32(0, n, tmp_i32.data());
                std::vector<u16> toks(static_cast<std::size_t>(n));
                for (u64 i = 0; i < n; ++i) toks[static_cast<std::size_t>(i)] = static_cast<u16>(tmp_i32[static_cast<std::size_t>(i)]);
                eval_tokens_ppl(toks, "PPL(" + ppl_fbin + ")");
            }
        }

        if (!ppl_text.empty() && has_tok) {
            std::ifstream ifs(ppl_text);
            if (ifs) {
                std::stringstream buf;
                buf << ifs.rdbuf();
                std::vector<u16> toks = tok.encode(buf.str(), false);
                eval_tokens_ppl(toks, "PPL(" + ppl_text + ")");
            }
        }

        auto run_mcq = [&](const std::string& path, const std::string& task_name) {
            if (path.empty() || !has_tok) return;
            std::vector<McqItem> items;
            if (!load_mcq_dataset(path, task_name, items, max_samples)) {
                std::fprintf(stderr, "[eval][WARN] Failed loading MCQ dataset: %s\n", path.c_str());
                return;
            }
            u32 hit_raw = 0, hit_norm = 0;
            for (const auto& item : items) {
                const std::vector<u16> ctx_toks = tok.encode(item.context, false);
                int best_raw = 0, best_norm = 0;
                double min_raw = 1e30, min_norm = 1e30;
                for (int c = 0; c < static_cast<int>(item.choices.size()); ++c) {
                    std::vector<u16> full = tok.encode(item.context + item.choices[c], false);
                    const std::size_t ctx_len = std::min(ctx_toks.size(), full.size() > 1 ? full.size() - 1 : 0);
                    i32 valid = 0;
                    const double nll = score_continuation_bf16(model, full, ctx_len, d_in, d_tg, stream, &valid);
                    const double norm = nll / static_cast<double>(std::max<std::size_t>(1, item.choices[c].size()));
                    if (nll  < min_raw)  { min_raw  = nll;  best_raw  = c; }
                    if (norm < min_norm) { min_norm = norm; best_norm = c; }
                }
                if (best_raw  == item.label) ++hit_raw;
                if (best_norm == item.label) ++hit_norm;
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "acc=%.2f%%  acc_norm=%.2f%%  (n=%zu)",
                          100.0 * static_cast<double>(hit_raw)  / static_cast<double>(items.size()),
                          100.0 * static_cast<double>(hit_norm) / static_cast<double>(items.size()),
                          items.size());
            record_metric(task_name, buf);
        };

        run_mcq(hellaswag_path, "hellaswag");
        run_mcq(piqa_path,      "piqa");
        run_mcq(arc_path,       "arc_easy");
        run_mcq(ceval_path,     "ceval");

        cudaFree(d_in);
        cudaFree(d_tg);
        cudaStreamDestroy(stream);
    }

    // Quantized PPL/MCQ or JSON Schema generative evaluation via InferenceEngine
    const bool need_engine = run_json_eval || (wdtype != DType::BF16 &&
        (!ppl_fbin.empty() || !ppl_text.empty() || !hellaswag_path.empty() ||
         !piqa_path.empty() || !arc_path.empty() || !ceval_path.empty()));

    if (need_engine) {
        InferConfig icfg;
        icfg.model_path     = model_path;
        icfg.tokenizer_path = tok_path;
        icfg.max_batch_size = 1;
        icfg.max_seq_len    = seq_len;
        icfg.kv_num_blocks  = std::max<u32>(256, (seq_len / KV_BLOCK_SIZE + 2) * 2);
        icfg.use_cuda_graph = true;

        InferenceEngine engine;
        st = engine.init(icfg, vcfg, has_tok ? &tok : nullptr);
        if (!st.ok()) { std::fprintf(stderr, "[eval][ERROR] InferenceEngine init: %s\n", st.message.c_str()); return 1; }

        if (wdtype != DType::BF16) {
            auto eval_quant_tokens_ppl = [&](const std::vector<u16>& toks, const std::string& label) {
                if (toks.size() < 2) return;
                const std::size_t limit = std::min<std::size_t>(toks.size(), std::min<u32>(ppl_max_tokens, 32768U));
                double nll_sum = 0.0;
                u64 valid_sum = 0;
                const u32 win = std::min<u32>(seq_len, 512U);
                for (std::size_t off = 0; off + 2 <= limit; off += win) {
                    const std::size_t end = std::min<std::size_t>(limit, off + win + 1);
                    std::vector<u16> sub(toks.begin() + static_cast<std::ptrdiff_t>(off),
                                         toks.begin() + static_cast<std::ptrdiff_t>(end));
                    i32 vc = 0;
                    nll_sum += score_continuation_engine(engine, sub, 1, &vc);
                    valid_sum += static_cast<u64>(std::max<i32>(0, vc));
                }
                const double avg = valid_sum > 0 ? nll_sum / static_cast<double>(valid_sum) : 0.0;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "loss=%.4f  ppl=%.2f  (tokens=%llu, %s)",
                              avg, std::exp(std::min(avg, 20.0)),
                              static_cast<unsigned long long>(valid_sum), dtype_name(wdtype));
                record_metric(label, buf);
            };

            if (!ppl_fbin.empty()) {
                FbinDataset ds;
                if (ds.open(ppl_fbin, mcfg.vocab_size).ok()) {
                    const u64 n = std::min<u64>(ds.total_tokens(), std::min<u32>(ppl_max_tokens, 32768U));
                    std::vector<i32> tmp_i32(static_cast<std::size_t>(n));
                    ds.read_tokens_i32(0, n, tmp_i32.data());
                    std::vector<u16> toks(static_cast<std::size_t>(n));
                    for (u64 i = 0; i < n; ++i) toks[static_cast<std::size_t>(i)] = static_cast<u16>(tmp_i32[static_cast<std::size_t>(i)]);
                    eval_quant_tokens_ppl(toks, "PPL_quant(" + ppl_fbin + ")");
                }
            }

            if (!ppl_text.empty() && has_tok) {
                std::ifstream ifs(ppl_text);
                if (ifs) {
                    std::stringstream buf;
                    buf << ifs.rdbuf();
                    std::vector<u16> toks = tok.encode(buf.str(), false);
                    eval_quant_tokens_ppl(toks, "PPL_quant(" + ppl_text + ")");
                }
            }

            auto run_mcq_quant = [&](const std::string& path, const std::string& task_name) {
                if (path.empty() || !has_tok) return;
                std::vector<McqItem> items;
                if (!load_mcq_dataset(path, task_name, items, max_samples)) {
                    std::fprintf(stderr, "[eval][WARN] Failed loading MCQ dataset: %s\n", path.c_str());
                    return;
                }
                u32 hit_raw = 0, hit_norm = 0;
                for (const auto& item : items) {
                    const std::vector<u16> ctx_toks = tok.encode(item.context, false);
                    int best_raw = 0, best_norm = 0;
                    double min_raw = 1e30, min_norm = 1e30;
                    for (int c = 0; c < static_cast<int>(item.choices.size()); ++c) {
                        std::vector<u16> full = tok.encode(item.context + item.choices[c], false);
                        const std::size_t ctx_len = std::min(ctx_toks.size(), full.size() > 1 ? full.size() - 1 : 0);
                        i32 valid = 0;
                        const double nll = score_continuation_engine(engine, full, ctx_len, &valid);
                        const double norm = nll / static_cast<double>(std::max<std::size_t>(1, item.choices[c].size()));
                        if (nll  < min_raw)  { min_raw  = nll;  best_raw  = c; }
                        if (norm < min_norm) { min_norm = norm; best_norm = c; }
                    }
                    if (best_raw  == item.label) ++hit_raw;
                    if (best_norm == item.label) ++hit_norm;
                }
                char buf[128];
                std::snprintf(buf, sizeof(buf), "acc=%.2f%%  acc_norm=%.2f%%  (n=%zu, %s)",
                              100.0 * static_cast<double>(hit_raw)  / static_cast<double>(items.size()),
                              100.0 * static_cast<double>(hit_norm) / static_cast<double>(items.size()),
                              items.size(), dtype_name(wdtype));
                record_metric(task_name + "_" + dtype_name(wdtype), buf);
            };

            run_mcq_quant(hellaswag_path, "hellaswag");
            run_mcq_quant(piqa_path,      "piqa");
            run_mcq_quant(arc_path,       "arc_easy");
            run_mcq_quant(ceval_path,     "ceval");
        }

        if (run_json_eval && has_tok) {
            const auto cases = builtin_json_eval_cases();
            u32 valid_json = 0, schema_ok = 0, kv_hits = 0, kv_total = 0;
            SamplingParams sp;
            sp.temperature        = 0.0f; // Deterministic greedy decoding
            sp.top_k              = 1;
            sp.repetition_penalty = 1.0f;
            sp.max_new_tokens     = 96;

            for (const auto& tc : cases) {
                std::vector<ChatMessage> msgs = {
                    {"system", "You are a precise JSON extraction engine. Respond ONLY with a valid JSON object."},
                    {"user", tc.prompt}
                };
                std::vector<u16> prompt_toks;
                std::vector<u8> dummy;
                encode_chatml_raw(tok, msgs, true, prompt_toks, dummy);

                GenerationResult r = engine.generate(prompt_toks, sp);
                json::Value parsed;
                if (json::parse_first_json_object(r.text, parsed) && parsed.is_object()) {
                    ++valid_json;
                    bool all_keys = true;
                    for (const auto& k : tc.required_keys) {
                        if (!parsed.has(k)) { all_keys = false; break; }
                    }
                    if (all_keys) ++schema_ok;
                    for (const auto& kv : tc.expected_kv) {
                        ++kv_total;
                        const json::Value* v = parsed.get(kv.first);
                        if (v && v->is_string() && v->sval.find(kv.second) != std::string::npos) {
                            ++kv_hits;
                        }
                    }
                } else {
                    kv_total += static_cast<u32>(tc.expected_kv.size());
                }
            }

            char buf[160];
            std::snprintf(buf, sizeof(buf), "valid_json=%.1f%%  schema=%.1f%%  field_em=%.1f%%  (n=%zu)",
                          100.0 * static_cast<double>(valid_json) / static_cast<double>(cases.size()),
                          100.0 * static_cast<double>(schema_ok)  / static_cast<double>(cases.size()),
                          kv_total > 0 ? 100.0 * static_cast<double>(kv_hits) / static_cast<double>(kv_total) : 0.0,
                          cases.size());
            record_metric("json_schema_eval", buf);
        }
    }

    if (!tsv_out.empty()) {
        std::ofstream ofs(tsv_out, std::ios::trunc);
        ofs << "metric\tvalue\n";
        for (const auto& r : metrics_rows) {
            ofs << r.first << "\t" << r.second << "\n";
        }
    }
    return 0;
}

int cmd_bench(int argc, char** argv) {
    std::string model_path, tsv_out;
    std::string prompt_lens_csv = "128,512,1024";
    std::string batches_csv     = "1,4,8";
    u32 decode_steps = 128;
    bool compare_graph = true;
    u64 max_vram_mb = DEFAULT_VRAM_BUDGET_MB;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[bench] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_bench_usage(); return 0; }
        else if (a == "--model" || a == "-m") { if (auto* v = need(a.c_str())) model_path = v; else return 1; }
        else if (a == "--prompt-lens")        { if (auto* v = need(a.c_str())) prompt_lens_csv = v; else return 1; }
        else if (a == "--batches")            { if (auto* v = need(a.c_str())) batches_csv = v; else return 1; }
        else if (a == "--decode-steps")       { if (auto* v = need(a.c_str())) decode_steps = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--tsv-out")            { if (auto* v = need(a.c_str())) tsv_out = v; else return 1; }
        else if (a == "--max-vram-mb")        { if (auto* v = need(a.c_str())) max_vram_mb = std::strtoull(v, nullptr, 10); else return 1; }
        else if (a == "--compare-graph")      { compare_graph = true; }
        else { std::fprintf(stderr, "[bench] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "[bench][ERROR] --model is required.\n");
        return 1;
    }

    auto prompt_lens = parse_csv_u32(prompt_lens_csv);
    auto batches     = parse_csv_u32(batches_csv);
    if (prompt_lens.empty()) prompt_lens = {128};
    if (batches.empty())     batches     = {1};
    const u32 max_B = *std::max_element(batches.begin(), batches.end());
    const u32 max_P = *std::max_element(prompt_lens.begin(), prompt_lens.end());

    InferConfig icfg;
    icfg.model_path     = model_path;
    icfg.max_batch_size = max_B;
    icfg.max_seq_len    = std::max<u32>(2048U, max_P + decode_steps + 32U);
    icfg.kv_num_blocks  = std::max<u32>(1024U, max_B * ((icfg.max_seq_len + KV_BLOCK_SIZE - 1U) / KV_BLOCK_SIZE));
    icfg.use_cuda_graph = true;

    VramGuardConfig vcfg;
    vcfg.max_vram_mb = max_vram_mb;

    InferenceEngine engine;
    Status st = engine.init(icfg, vcfg, nullptr);
    if (!st.ok()) {
        std::fprintf(stderr, "[bench][ERROR] Engine init failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("%s\n", engine.arena().format_report("FlintLM Benchmark Arena").c_str());
    std::printf("\n| Model | DType | Batch | Prompt | Decode | Graph | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | VRAM (MiB) |\n");
    std::printf("|-------|-------|------:|-------:|-------:|:-----:|----------:|----------------:|---------------:|-----------:|\n");

    std::ofstream tsv;
    if (!tsv_out.empty()) {
        tsv.open(tsv_out, std::ios::trunc);
        tsv << "model\tdtype\tbatch\tprompt_len\tdecode_steps\tcuda_graph\tttft_ms\tprefill_tok_s\tdecode_tok_s\tvram_mb\n";
    }

    auto run_one = [&](u32 B, u32 P, bool graph) {
        InferenceEngine::BenchMetrics bm;
        Status bst = engine.benchmark(B, P, decode_steps, graph, bm);
        if (!bst.ok()) {
            std::fprintf(stderr, "[bench][WARN] B=%u P=%u graph=%d failed: %s\n", B, P, graph ? 1 : 0, bst.message.c_str());
            return;
        }
        std::printf("| %s | %s | %5u | %6u | %6u |  %s  | %9.2f | %15.1f | %14.1f | %10.1f |\n",
                    engine.model_config().name.c_str(), dtype_name(engine.weight_dtype()),
                    bm.batch_size, bm.prompt_len, bm.decode_steps,
                    bm.cuda_graph_used ? " ON" : "OFF",
                    bm.ttft_ms, bm.prefill_tok_s, bm.decode_tok_s, bm.vram_mb);
        std::fflush(stdout);
        if (tsv.is_open()) {
            tsv << engine.model_config().name << "\t" << dtype_name(engine.weight_dtype()) << "\t"
                << bm.batch_size << "\t" << bm.prompt_len << "\t" << bm.decode_steps << "\t"
                << (bm.cuda_graph_used ? 1 : 0) << "\t"
                << bm.ttft_ms << "\t" << bm.prefill_tok_s << "\t" << bm.decode_tok_s << "\t" << bm.vram_mb << "\n";
            tsv.flush();
        }
    };

    // 1. Prompt scaling at B=1 (TTFT & Prefill throughput)
    for (u32 P : prompt_lens) {
        if (compare_graph && P == prompt_lens.front()) {
            run_one(1, P, false);
        }
        run_one(1, P, true);
    }
    // 2. Continuous Batching decode scaling at prompt=128
    const u32 base_P = prompt_lens.front();
    for (u32 B : batches) {
        if (B == 1) continue;
        if (compare_graph) run_one(B, base_P, false);
        run_one(B, base_P, true);
    }
    return 0;
}

} // namespace flint
