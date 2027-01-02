#include "chat_data.hpp"
#include "flint/config.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "../model/transformer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace flint {

namespace {

float cosine_lr(u32 step, u32 max_steps, u32 warmup, float peak_lr, float min_lr) {
    if (warmup > 0 && step < warmup) {
        return peak_lr * static_cast<float>(step + 1) / static_cast<float>(warmup);
    }
    if (step >= max_steps) return min_lr;
    const float prog = static_cast<float>(step - warmup) / static_cast<float>(std::max<u32>(1, max_steps - warmup));
    const float c = 0.5f * (1.0f + std::cos(3.14159265358979323846f * std::clamp(prog, 0.0f, 1.0f)));
    return min_lr + (peak_lr - min_lr) * c;
}

void print_sft_usage() {
    std::printf(
        "Usage: flint sft [options]\n"
        "  --config <path>          Config file (repeatable)\n"
        "  --init-from <file.flint> Pretrained BF16 .flint checkpoint (required)\n"
        "  --tokenizer <file.ftok>  BPE tokenizer .ftok (required)\n"
        "  --dataset <sft.jsonl>    ChatML SFT JSONL dataset (required)\n"
        "  --val-dataset <jsonl>    Optional validation SFT JSONL (else 5%% split)\n"
        "  --output-dir <dir>       Output directory\n"
        "  --tsv-log <path>         TSV log path\n"
        "  --steps <N>              Override align.sft_steps\n"
        "  --lr <float>             Override align.sft_lr\n"
        "  --micro-batch <N>        Override align.sft_micro_batch_size\n"
        "  --grad-accum <N>         Override align.sft_grad_accum_steps\n"
        "  --seq-len <N>            Sequence length (default 1024)\n"
        "  --no-pack                Disable sequence packing (1 conversation per row)\n"
        "  --eval-interval <N>      Evaluate every N steps (default 50)\n"
        "  --log-interval <N>       Log every N steps (default 10)\n"
        "  --ckpt-every-k <N>       Selective checkpointing: 0=off(fastest), 1=all, k>=2=every k-th layer\n"
        "  --auto-ckpt              Auto-pick fastest ckpt-every-k fitting inside VRAM budget\n"
        "  --max-vram-mb <N>        VRAM budget in MiB (<= 15360)\n"
        "  --seed <N>               Shuffle seed (default 42)\n");
}

} // namespace

int cmd_sft(int argc, char** argv) {
    FlintConfig cfg;
    std::vector<std::string> config_files;
    std::string init_from, tokenizer_path, dataset_path, val_dataset_path, output_dir, tsv_log;
    u32 seq_len       = 1024;
    u32 eval_interval = 50;
    u32 log_interval  = 10;
    bool pack         = true;
    i64 steps_ov = -1, mb_ov = -1, ga_ov = -1, max_vram_ov = -1, ckpt_k_ov = -1;
    bool auto_ckpt_ov = false;
    double lr_ov = -1.0;
    u64 seed = 42;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[sft] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_sft_usage(); return 0; }
        else if (a == "--config" || a == "-c") { if (auto* v = need(a.c_str())) config_files.emplace_back(v); else return 1; }
        else if (a == "--init-from")     { if (auto* v = need(a.c_str())) init_from = v; else return 1; }
        else if (a == "--tokenizer")     { if (auto* v = need(a.c_str())) tokenizer_path = v; else return 1; }
        else if (a == "--dataset")       { if (auto* v = need(a.c_str())) dataset_path = v; else return 1; }
        else if (a == "--val-dataset")   { if (auto* v = need(a.c_str())) val_dataset_path = v; else return 1; }
        else if (a == "--output-dir")    { if (auto* v = need(a.c_str())) output_dir = v; else return 1; }
        else if (a == "--tsv-log")       { if (auto* v = need(a.c_str())) tsv_log = v; else return 1; }
        else if (a == "--steps")         { if (auto* v = need(a.c_str())) steps_ov = std::atoll(v); else return 1; }
        else if (a == "--lr")            { if (auto* v = need(a.c_str())) lr_ov = std::atof(v); else return 1; }
        else if (a == "--micro-batch")   { if (auto* v = need(a.c_str())) mb_ov = std::atoll(v); else return 1; }
        else if (a == "--grad-accum")    { if (auto* v = need(a.c_str())) ga_ov = std::atoll(v); else return 1; }
        else if (a == "--seq-len")       { if (auto* v = need(a.c_str())) seq_len = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--no-pack")       { pack = false; }
        else if (a == "--eval-interval") { if (auto* v = need(a.c_str())) eval_interval = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--log-interval")  { if (auto* v = need(a.c_str())) log_interval = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--ckpt-every-k")  { if (auto* v = need(a.c_str())) ckpt_k_ov = std::atoll(v); else return 1; }
        else if (a == "--auto-ckpt")     { auto_ckpt_ov = true; }
        else if (a == "--max-vram-mb")   { if (auto* v = need(a.c_str())) max_vram_ov = std::atoll(v); else return 1; }
        else if (a == "--seed")          { if (auto* v = need(a.c_str())) seed = std::strtoull(v, nullptr, 10); else return 1; }
        else { std::fprintf(stderr, "[sft] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (!config_files.empty()) {
        Status st = ConfigLoader::load_files(config_files, cfg);
        if (!st.ok()) { std::fprintf(stderr, "[sft][ERROR] %s\n", st.message.c_str()); return 1; }
    }
    if (!init_from.empty()) cfg.align.init_model_path = init_from;
    if (!dataset_path.empty()) cfg.align.dataset_path = dataset_path;
    if (!output_dir.empty()) cfg.align.output_dir = output_dir;
    if (steps_ov > 0) cfg.align.sft_steps = static_cast<u32>(steps_ov);
    if (mb_ov > 0)    cfg.align.sft_micro_batch_size = static_cast<u32>(mb_ov);
    if (ga_ov > 0)    cfg.align.sft_grad_accum_steps = static_cast<u32>(ga_ov);
    if (lr_ov > 0.0)  cfg.align.sft_lr = static_cast<f32>(lr_ov);
    if (max_vram_ov > 0) cfg.vram_guard.max_vram_mb = static_cast<u64>(max_vram_ov);

    if (cfg.align.init_model_path.empty() || tokenizer_path.empty() || cfg.align.dataset_path.empty()) {
        std::fprintf(stderr, "[sft][ERROR] --init-from, --tokenizer, and --dataset are required.\n");
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg.align.output_dir, ec);
    if (tsv_log.empty()) tsv_log = cfg.align.output_dir + "/sft_log.tsv";

    BPETokenizer tok;
    Status st = tok.load(tokenizer_path);
    if (!st.ok()) { std::fprintf(stderr, "[sft][ERROR] Tokenizer load: %s\n", st.message.c_str()); return 1; }

    std::vector<EncodedTurnSequence> all_seqs, val_seqs;
    u64 raw_convs = 0;
    st = load_sft_jsonl(cfg.align.dataset_path, tok, seq_len, pack, all_seqs, &raw_convs);
    if (!st.ok()) { std::fprintf(stderr, "[sft][ERROR] %s\n", st.message.c_str()); return 1; }

    if (!val_dataset_path.empty()) {
        st = load_sft_jsonl(val_dataset_path, tok, seq_len, false, val_seqs);
        if (!st.ok()) { std::fprintf(stderr, "[sft][WARN] Val SFT load failed: %s\n", st.message.c_str()); }
    } else if (all_seqs.size() >= 20) {
        const std::size_t n_val = std::max<std::size_t>(4, std::min<std::size_t>(64, all_seqs.size() / 20));
        val_seqs.assign(all_seqs.end() - static_cast<std::ptrdiff_t>(n_val), all_seqs.end());
        all_seqs.resize(all_seqs.size() - n_val);
    }

    u64 total_asst_toks = 0;
    for (const auto& s : all_seqs) total_asst_toks += s.valid_tokens;
    std::printf("[sft] Loaded %llu conversations -> %zu train sequences (%llu assistant tokens, pack=%s), %zu val sequences\n",
                static_cast<unsigned long long>(raw_convs), all_seqs.size(),
                static_cast<unsigned long long>(total_asst_toks),
                pack ? "on" : "off", val_seqs.size());

    FLINT_CUDA_CHECK(cudaSetDevice(cfg.vram_guard.device_id));
    NvmlGuard guard;
    (void)guard.init(cfg.vram_guard);

    const u32 B  = cfg.align.sft_micro_batch_size;
    const u32 GA = cfg.align.sft_grad_accum_steps;
    u32 eff_ckpt_k = (ckpt_k_ov >= 0) ? static_cast<u32>(ckpt_k_ov) : cfg.train.ckpt_every_k_layers;
    if (auto_ckpt_ov || cfg.train.auto_selective_ckpt) {
        const u64 cap_bytes = guard.effective_max_vram_bytes();
        const u64 target = cap_bytes > (1024ULL * MiB) ? (cap_bytes - 1024ULL * MiB) : cap_bytes;
        eff_ckpt_k = FlintModel::choose_best_ckpt_k(cfg.model, B, seq_len, true, false, target, 1024);
    }
    FlintModel model;
    st = model.init(cfg.model, B, seq_len, true, true, false, &guard, 1024, 64ULL * MiB, eff_ckpt_k);
    if (!st.ok()) { std::fprintf(stderr, "[sft][ERROR] Model init: %s\n", st.message.c_str()); return 1; }
    std::printf("[sft] Selective Checkpointing: ckpt_every_k=%u (%u/%u layers cached)\n",
                model.ckpt_every_k_layers(), model.cached_layer_count(), cfg.model.n_layers);
    std::printf("%s\n", model.arena().format_report("FlintLM SFT Arena").c_str());

    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    st = model.load_flint(cfg.align.init_model_path, false, stream);
    if (!st.ok()) {
        std::fprintf(stderr, "[sft][ERROR] Load init model: %s\n", st.message.c_str());
        cudaStreamDestroy(stream);
        return 1;
    }
    model.zero_optimizer(stream);

    const std::size_t tok_bytes = static_cast<std::size_t>(B) * seq_len * sizeof(i32);
    i32 *d_in = nullptr, *d_tg = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&d_in, tok_bytes));
    FLINT_CUDA_CHECK(cudaMalloc(&d_tg, tok_bytes));
    std::vector<i32> h_in(static_cast<std::size_t>(B) * seq_len);
    std::vector<i32> h_tg(static_cast<std::size_t>(B) * seq_len);

    auto eval_val = [&]() -> double {
        if (val_seqs.empty()) return -1.0;
        double sum = 0.0;
        u64 cnt = 0;
        for (std::size_t off = 0; off < val_seqs.size(); off += B) {
            const u32 cur_b = static_cast<u32>(std::min<std::size_t>(B, val_seqs.size() - off));
            for (u32 b = 0; b < cur_b; ++b) {
                std::memcpy(h_in.data() + static_cast<std::size_t>(b) * seq_len, val_seqs[off + b].input_ids.data(), seq_len * sizeof(i32));
                std::memcpy(h_tg.data() + static_cast<std::size_t>(b) * seq_len, val_seqs[off + b].target_ids.data(), seq_len * sizeof(i32));
            }
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), static_cast<std::size_t>(cur_b) * seq_len * sizeof(i32), cudaMemcpyHostToDevice, stream));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), static_cast<std::size_t>(cur_b) * seq_len * sizeof(i32), cudaMemcpyHostToDevice, stream));
            float ls = 0.0f; i32 vc = 0;
            model.forward_backward(d_in, d_tg, cur_b, seq_len, 0.0f, false, &ls, &vc, nullptr, nullptr, nullptr, stream);
            sum += ls; cnt += static_cast<u64>(std::max<i32>(0, vc));
        }
        return cnt > 0 ? sum / static_cast<double>(cnt) : -1.0;
    };

    std::ofstream tsv(tsv_log, std::ios::trunc);
    tsv << "step\tasst_tokens\tloss\tval_loss\tlr\tgrad_norm\tvram_mb\telapsed_s\n";
    tsv.flush();

    std::vector<std::size_t> order(all_seqs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    std::size_t cursor = 0;

    const u32 warmup = std::max<u32>(10, cfg.align.sft_steps / 15);
    const float min_lr = cfg.align.sft_lr * 0.1f;
    double best_val = 1e9;
    u64 seen_asst_tokens = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (u32 step = 0; step < cfg.align.sft_steps; ++step) {
        model.zero_grads(stream);

        // Pre-select GA * B sequences and count total valid assistant tokens across the step
        std::vector<std::size_t> batch_indices(static_cast<std::size_t>(GA) * B);
        u64 step_expected_valid = 0;
        for (std::size_t k = 0; k < batch_indices.size(); ++k) {
            if (cursor >= order.size()) {
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            batch_indices[k] = order[cursor++];
            step_expected_valid += all_seqs[batch_indices[k]].valid_tokens;
        }
        const f32 grad_scale = 1.0f / static_cast<f32>(std::max<u64>(1, step_expected_valid));

        for (u32 ga = 0; ga < GA; ++ga) {
            for (u32 b = 0; b < B; ++b) {
                const auto& seq = all_seqs[batch_indices[static_cast<std::size_t>(ga) * B + b]];
                std::memcpy(h_in.data() + static_cast<std::size_t>(b) * seq_len, seq.input_ids.data(), seq_len * sizeof(i32));
                std::memcpy(h_tg.data() + static_cast<std::size_t>(b) * seq_len, seq.target_ids.data(), seq_len * sizeof(i32));
            }
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), tok_bytes, cudaMemcpyHostToDevice, stream));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), tok_bytes, cudaMemcpyHostToDevice, stream));

            model.forward_backward(d_in, d_tg, B, seq_len, grad_scale, true, nullptr, nullptr, nullptr, nullptr, nullptr, stream);
        }

        float step_loss_f32 = 0.0f;
        i32   step_valid_i32 = 0;
        model.fetch_step_loss(&step_loss_f32, &step_valid_i32, false, stream);

        const float lr = cosine_lr(step, cfg.align.sft_steps, warmup, cfg.align.sft_lr, min_lr);
        float gnorm = 0.0f;
        model.optimizer_step(lr, 0.9f, 0.95f, 1e-8f, 0.01f, 1.0f, step + 1, &gnorm, stream);

        const u64 step_valid = static_cast<u64>(std::max<i32>(0, step_valid_i32));
        const float loss = step_valid > 0 ? static_cast<float>(step_loss_f32 / static_cast<double>(step_valid)) : 0.0f;

        if (!std::isfinite(loss) || !std::isfinite(gnorm)) {
            std::fprintf(stderr, "[sft][FATAL] NaN/Inf detected at step %u (loss=%.4f, gnorm=%.4f)\n",
                         step + 1, loss, gnorm);
            cudaFree(d_in); cudaFree(d_tg); cudaStreamDestroy(stream);
            return 2;
        }

        seen_asst_tokens += step_valid;
        (void)guard.yield_if_needed(nullptr);
        if (((step + 1) % log_interval == 0) || step == 0) {
            Status b_st = guard.assert_within_budget();
            if (!b_st.ok()) {
                std::fprintf(stderr, "[sft][FATAL] %s\n", b_st.message.c_str());
                cudaFree(d_in); cudaFree(d_tg); cudaStreamDestroy(stream);
                return 3;
            }
        }

        const bool do_eval = ((step + 1) % eval_interval == 0) || step == 0 || (step + 1 == cfg.align.sft_steps);
        const bool do_log  = do_eval || ((step + 1) % log_interval == 0);

        double vloss = -1.0;
        if (do_eval) {
            vloss = eval_val();
            if (vloss > 0.0 && vloss < best_val) {
                best_val = vloss;
                (void)model.save_flint(cfg.align.output_dir + "/sft_best.flint", stream);
            }
        }
        if (do_log) {
            const GpuSnapshot snap = guard.query();
            const double vram_mb = snap.nvml_available && snap.self_vram_bytes > 0
                                 ? static_cast<double>(snap.self_vram_bytes) / static_cast<double>(MiB)
                                 : static_cast<double>(model.arena().peak_bytes()) / static_cast<double>(MiB);
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            char buf[256];
            if (vloss >= 0.0) {
                std::snprintf(buf, sizeof(buf), "%u\t%llu\t%.5f\t%.5f\t%.6e\t%.4f\t%.1f\t%.1f\n",
                              step + 1, static_cast<unsigned long long>(seen_asst_tokens), loss, vloss, lr, gnorm, vram_mb, elapsed);
                std::printf("[sft %4u/%u] loss=%.4f | val=%.4f | lr=%.2e | gnorm=%.3f | vram=%.0fMiB\n",
                            step + 1, cfg.align.sft_steps, loss, vloss, lr, gnorm, vram_mb);
            } else {
                std::snprintf(buf, sizeof(buf), "%u\t%llu\t%.5f\tNaN\t%.6e\t%.4f\t%.1f\t%.1f\n",
                              step + 1, static_cast<unsigned long long>(seen_asst_tokens), loss, lr, gnorm, vram_mb, elapsed);
                std::printf("[sft %4u/%u] loss=%.4f | lr=%.2e | gnorm=%.3f | vram=%.0fMiB\n",
                            step + 1, cfg.align.sft_steps, loss, lr, gnorm, vram_mb);
            }
            tsv << buf;
            tsv.flush();
            std::fflush(stdout);
        }
    }

    st = model.save_flint(cfg.align.output_dir + "/sft_final.flint", stream);
    if (!st.ok()) {
        std::fprintf(stderr, "[sft][ERROR] Save final failed: %s\n", st.message.c_str());
    } else {
        std::printf("[sft][DONE] Saved %s/sft_final.flint (best_val=%.4f)\n",
                    cfg.align.output_dir.c_str(), best_val);
    }

    cudaFree(d_in);
    cudaFree(d_tg);
    cudaStreamDestroy(stream);
    return 0;
}

} // namespace flint
