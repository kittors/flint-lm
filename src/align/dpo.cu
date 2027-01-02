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

inline double softplus(double x) {
    return (x > 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = std::exp(x);
        return e / (1.0 + e);
    }
}

float dpo_lr(u32 step, u32 max_steps, u32 warmup, float peak_lr, float min_lr) {
    if (warmup > 0 && step < warmup) {
        return peak_lr * static_cast<float>(step + 1) / static_cast<float>(warmup);
    }
    if (step >= max_steps) return min_lr;
    const float prog = static_cast<float>(step - warmup) / static_cast<float>(std::max<u32>(1, max_steps - warmup));
    const float c = 0.5f * (1.0f + std::cos(3.14159265358979323846f * std::clamp(prog, 0.0f, 1.0f)));
    return min_lr + (peak_lr - min_lr) * c;
}

void print_dpo_usage() {
    std::printf(
        "Usage: flint dpo [options]\n"
        "  --config <path>          Config file (repeatable)\n"
        "  --init-from <sft.flint>  Policy init BF16 .flint (required)\n"
        "  --ref-model <sft.flint>  Reference BF16 .flint (defaults to --init-from)\n"
        "  --tokenizer <file.ftok>  BPE tokenizer .ftok (required)\n"
        "  --dataset <dpo.jsonl>    DPO JSONL {system,prompt,chosen,rejected} (required)\n"
        "  --output-dir <dir>       Output directory\n"
        "  --tsv-log <path>         TSV log path\n"
        "  --steps <N>              Override align.dpo_steps\n"
        "  --lr <float>             Override align.dpo_lr\n"
        "  --beta <float>           Override align.dpo_beta (default 0.1)\n"
        "  --sft-reg <float>        Optional RPO/NLL regularization on chosen (default 0.05)\n"
        "  --micro-batch <N>        Pairs per micro-batch (batch=2*N sequences, default 2)\n"
        "  --grad-accum <N>         Gradient accumulation steps\n"
        "  --seq-len <N>            Sequence length (default 768)\n"
        "  --log-interval <N>       Log every N steps (default 10)\n"
        "  --ckpt-every-k <N>       Selective checkpointing: 0=off(fastest), 1=all, k>=2=every k-th layer\n"
        "  --auto-ckpt              Auto-pick fastest ckpt-every-k fitting inside VRAM budget\n"
        "  --max-vram-mb <N>        VRAM budget in MiB (<= 15360)\n"
        "  --seed <N>               Shuffle seed (default 42)\n");
}

} // namespace

int cmd_dpo(int argc, char** argv) {
    FlintConfig cfg;
    std::vector<std::string> config_files;
    std::string init_from, ref_model, tokenizer_path, dataset_path, output_dir, tsv_log;
    u32 seq_len      = 768;
    u32 log_interval = 10;
    float sft_reg    = 0.05f;
    i64 steps_ov = -1, mb_ov = -1, ga_ov = -1, max_vram_ov = -1, ckpt_k_ov = -1;
    bool auto_ckpt_ov = false;
    double lr_ov = -1.0, beta_ov = -1.0;
    u64 seed = 42;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[dpo] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_dpo_usage(); return 0; }
        else if (a == "--config" || a == "-c") { if (auto* v = need(a.c_str())) config_files.emplace_back(v); else return 1; }
        else if (a == "--init-from")     { if (auto* v = need(a.c_str())) init_from = v; else return 1; }
        else if (a == "--ref-model")     { if (auto* v = need(a.c_str())) ref_model = v; else return 1; }
        else if (a == "--tokenizer")     { if (auto* v = need(a.c_str())) tokenizer_path = v; else return 1; }
        else if (a == "--dataset")       { if (auto* v = need(a.c_str())) dataset_path = v; else return 1; }
        else if (a == "--output-dir")    { if (auto* v = need(a.c_str())) output_dir = v; else return 1; }
        else if (a == "--tsv-log")       { if (auto* v = need(a.c_str())) tsv_log = v; else return 1; }
        else if (a == "--steps")         { if (auto* v = need(a.c_str())) steps_ov = std::atoll(v); else return 1; }
        else if (a == "--lr")            { if (auto* v = need(a.c_str())) lr_ov = std::atof(v); else return 1; }
        else if (a == "--beta")          { if (auto* v = need(a.c_str())) beta_ov = std::atof(v); else return 1; }
        else if (a == "--sft-reg")       { if (auto* v = need(a.c_str())) sft_reg = static_cast<float>(std::atof(v)); else return 1; }
        else if (a == "--micro-batch")   { if (auto* v = need(a.c_str())) mb_ov = std::atoll(v); else return 1; }
        else if (a == "--grad-accum")    { if (auto* v = need(a.c_str())) ga_ov = std::atoll(v); else return 1; }
        else if (a == "--seq-len")       { if (auto* v = need(a.c_str())) seq_len = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--log-interval")  { if (auto* v = need(a.c_str())) log_interval = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--ckpt-every-k")  { if (auto* v = need(a.c_str())) ckpt_k_ov = std::atoll(v); else return 1; }
        else if (a == "--auto-ckpt")     { auto_ckpt_ov = true; }
        else if (a == "--max-vram-mb")   { if (auto* v = need(a.c_str())) max_vram_ov = std::atoll(v); else return 1; }
        else if (a == "--seed")          { if (auto* v = need(a.c_str())) seed = std::strtoull(v, nullptr, 10); else return 1; }
        else { std::fprintf(stderr, "[dpo] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (!config_files.empty()) {
        Status st = ConfigLoader::load_files(config_files, cfg);
        if (!st.ok()) { std::fprintf(stderr, "[dpo][ERROR] %s\n", st.message.c_str()); return 1; }
    }
    if (!init_from.empty()) cfg.align.init_model_path = init_from;
    if (!ref_model.empty()) cfg.align.ref_model_path = ref_model;
    if (cfg.align.ref_model_path.empty()) cfg.align.ref_model_path = cfg.align.init_model_path;
    if (!dataset_path.empty()) cfg.align.dataset_path = dataset_path;
    if (!output_dir.empty()) cfg.align.output_dir = output_dir;
    if (steps_ov > 0) cfg.align.dpo_steps = static_cast<u32>(steps_ov);
    if (mb_ov > 0)    cfg.align.dpo_micro_batch_size = static_cast<u32>(mb_ov);
    if (ga_ov > 0)    cfg.align.dpo_grad_accum_steps = static_cast<u32>(ga_ov);
    if (lr_ov > 0.0)  cfg.align.dpo_lr = static_cast<f32>(lr_ov);
    if (beta_ov > 0.0) cfg.align.dpo_beta = static_cast<f32>(beta_ov);
    if (max_vram_ov > 0) cfg.vram_guard.max_vram_mb = static_cast<u64>(max_vram_ov);

    if (cfg.align.init_model_path.empty() || tokenizer_path.empty() || cfg.align.dataset_path.empty()) {
        std::fprintf(stderr, "[dpo][ERROR] --init-from, --tokenizer, and --dataset are required.\n");
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg.align.output_dir, ec);
    if (tsv_log.empty()) tsv_log = cfg.align.output_dir + "/dpo_log.tsv";

    BPETokenizer tok;
    Status st = tok.load(tokenizer_path);
    if (!st.ok()) { std::fprintf(stderr, "[dpo][ERROR] Tokenizer load: %s\n", st.message.c_str()); return 1; }

    std::vector<EncodedDpoPair> pairs;
    st = load_dpo_jsonl(cfg.align.dataset_path, tok, seq_len, pairs);
    if (!st.ok()) { std::fprintf(stderr, "[dpo][ERROR] %s\n", st.message.c_str()); return 1; }
    std::printf("[dpo] Loaded %zu preference pairs (beta=%.3f, sft_reg=%.3f, seq_len=%u)\n",
                pairs.size(), cfg.align.dpo_beta, sft_reg, seq_len);

    FLINT_CUDA_CHECK(cudaSetDevice(cfg.vram_guard.device_id));
    NvmlGuard guard;
    (void)guard.init(cfg.vram_guard);

    const u32 P  = cfg.align.dpo_micro_batch_size;
    const u32 B  = 2U * P; // [chosen_0, rejected_0, chosen_1, rejected_1, ...]
    const u32 GA = cfg.align.dpo_grad_accum_steps;

    // Allocate model with frozen reference BF16 weights inside the same static <= 15 GiB arena
    u32 eff_ckpt_k = (ckpt_k_ov >= 0) ? static_cast<u32>(ckpt_k_ov) : cfg.train.ckpt_every_k_layers;
    if (auto_ckpt_ov || cfg.train.auto_selective_ckpt) {
        const u64 cap_bytes = guard.effective_max_vram_bytes();
        const u64 target = cap_bytes > (1024ULL * MiB) ? (cap_bytes - 1024ULL * MiB) : cap_bytes;
        eff_ckpt_k = FlintModel::choose_best_ckpt_k(cfg.model, B, seq_len, true, true, target, 1024);
    }
    FlintModel model;
    st = model.init(cfg.model, B, seq_len, true, true, true /* with_ref_weights */, &guard, 1024, 64ULL * MiB, eff_ckpt_k);
    if (!st.ok()) { std::fprintf(stderr, "[dpo][ERROR] Model init: %s\n", st.message.c_str()); return 1; }
    std::printf("[dpo] Selective Checkpointing: ckpt_every_k=%u (%u/%u layers cached)\n",
                model.ckpt_every_k_layers(), model.cached_layer_count(), cfg.model.n_layers);
    std::printf("%s\n", model.arena().format_report("FlintLM DPO Arena (Policy + Frozen Ref)").c_str());

    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    st = model.load_flint(cfg.align.init_model_path, false, stream);
    if (!st.ok()) { std::fprintf(stderr, "[dpo][ERROR] Load policy: %s\n", st.message.c_str()); cudaStreamDestroy(stream); return 1; }
    if (cfg.align.ref_model_path == cfg.align.init_model_path) {
        model.snapshot_weights_to_ref(stream);
    } else {
        st = model.load_flint(cfg.align.ref_model_path, true, stream);
        if (!st.ok()) { std::fprintf(stderr, "[dpo][ERROR] Load ref: %s\n", st.message.c_str()); cudaStreamDestroy(stream); return 1; }
    }
    model.zero_optimizer(stream);

    const std::size_t S_total = static_cast<std::size_t>(B) * seq_len;
    i32 *d_in = nullptr, *d_tg = nullptr;
    float *d_ref_nll = nullptr, *d_pi_nll = nullptr, *d_tok_scales = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&d_in,         S_total * sizeof(i32)));
    FLINT_CUDA_CHECK(cudaMalloc(&d_tg,         S_total * sizeof(i32)));
    FLINT_CUDA_CHECK(cudaMalloc(&d_ref_nll,    S_total * sizeof(float)));
    FLINT_CUDA_CHECK(cudaMalloc(&d_pi_nll,     S_total * sizeof(float)));
    FLINT_CUDA_CHECK(cudaMalloc(&d_tok_scales, S_total * sizeof(float)));

    std::vector<i32>   h_in(S_total), h_tg(S_total);
    std::vector<float> h_ref_nll(S_total), h_pi_nll(S_total), h_scales(S_total);

    std::ofstream tsv(tsv_log, std::ios::trunc);
    tsv << "step\tloss\treward_w\treward_l\treward_margin\treward_acc\tlr\tgrad_norm\tvram_mb\telapsed_s\n";
    tsv.flush();

    std::vector<std::size_t> order(pairs.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    std::size_t cursor = 0;

    const u32 warmup = std::max<u32>(10, cfg.align.dpo_steps / 10);
    const float min_lr = cfg.align.dpo_lr * 0.1f;
    const double beta = static_cast<double>(cfg.align.dpo_beta);
    const double inv_total_pairs = 1.0 / static_cast<double>(static_cast<u64>(P) * GA);
    const auto t0 = std::chrono::steady_clock::now();

    for (u32 step = 0; step < cfg.align.dpo_steps; ++step) {
        model.zero_grads(stream);

        double sum_loss = 0.0, sum_rw = 0.0, sum_rl = 0.0;
        u64 acc_hits = 0, total_p = 0;

        for (u32 ga = 0; ga < GA; ++ga) {
            for (u32 p = 0; p < P; ++p) {
                if (cursor >= order.size()) {
                    std::shuffle(order.begin(), order.end(), rng);
                    cursor = 0;
                }
                const auto& pair = pairs[order[cursor++]];
                const std::size_t off_w = static_cast<std::size_t>(2U * p) * seq_len;
                const std::size_t off_l = static_cast<std::size_t>(2U * p + 1U) * seq_len;
                std::memcpy(h_in.data() + off_w, pair.chosen.input_ids.data(),    seq_len * sizeof(i32));
                std::memcpy(h_tg.data() + off_w, pair.chosen.target_ids.data(),   seq_len * sizeof(i32));
                std::memcpy(h_in.data() + off_l, pair.rejected.input_ids.data(),  seq_len * sizeof(i32));
                std::memcpy(h_tg.data() + off_l, pair.rejected.target_ids.data(), seq_len * sizeof(i32));
            }

            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), S_total * sizeof(i32), cudaMemcpyHostToDevice, stream));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), S_total * sizeof(i32), cudaMemcpyHostToDevice, stream));

            // 1. Frozen Reference forward (no activation saving, no backward)
            model.forward_hidden(d_in, B, seq_len, false, true, nullptr, stream);
            model.compute_chunked_ce(d_tg, B, seq_len, 0.0f, false, true, nullptr, nullptr, d_ref_nll, nullptr, stream);

            // 2. Policy forward (saves layer boundary activations for single-pass checkpointed backward)
            model.forward_hidden(d_in, B, seq_len, true, false, nullptr, stream);
            model.compute_chunked_ce(d_tg, B, seq_len, 0.0f, false, false, nullptr, nullptr, d_pi_nll, nullptr, stream);

            FLINT_CUDA_CHECK(cudaMemcpyAsync(h_ref_nll.data(), d_ref_nll, S_total * sizeof(float), cudaMemcpyDeviceToHost, stream));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(h_pi_nll.data(),  d_pi_nll,  S_total * sizeof(float), cudaMemcpyDeviceToHost, stream));
            FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));

            // 3. Compute exact DPO loss, implicit rewards, and per-token gradient multipliers
            std::fill(h_scales.begin(), h_scales.end(), 0.0f);
            for (u32 p = 0; p < P; ++p) {
                const std::size_t off_w = static_cast<std::size_t>(2U * p) * seq_len;
                const std::size_t off_l = static_cast<std::size_t>(2U * p + 1U) * seq_len;

                double ref_logp_w = 0.0, pi_logp_w = 0.0;
                double ref_logp_l = 0.0, pi_logp_l = 0.0;
                u32 valid_w = 0, valid_l = 0;

                for (u32 t = 0; t < seq_len; ++t) {
                    if (h_tg[off_w + t] != special_tokens::IGNORE_INDEX) {
                        ref_logp_w -= static_cast<double>(h_ref_nll[off_w + t]);
                        pi_logp_w  -= static_cast<double>(h_pi_nll[off_w + t]);
                        ++valid_w;
                    }
                    if (h_tg[off_l + t] != special_tokens::IGNORE_INDEX) {
                        ref_logp_l -= static_cast<double>(h_ref_nll[off_l + t]);
                        pi_logp_l  -= static_cast<double>(h_pi_nll[off_l + t]);
                        ++valid_l;
                    }
                }

                const double rw     = beta * (pi_logp_w - ref_logp_w);
                const double rl     = beta * (pi_logp_l - ref_logp_l);
                const double margin = rw - rl;
                const double dpo_l  = softplus(-margin);
                const double nll_w  = (valid_w > 0) ? (-pi_logp_w / static_cast<double>(valid_w)) : 0.0;
                const double loss_p = dpo_l + static_cast<double>(sft_reg) * nll_w;

                sum_loss += loss_p;
                sum_rw   += rw;
                sum_rl   += rl;
                if (rw > rl) ++acc_hits;
                ++total_p;

                // dL/d(nll_w_t) = +beta * sigmoid(-margin) + sft_reg / valid_w
                // dL/d(nll_l_t) = -beta * sigmoid(-margin)
                const double sig_neg_m = sigmoid(-margin);
                const float scale_w = static_cast<float>(
                    (beta * sig_neg_m + (valid_w > 0 ? static_cast<double>(sft_reg) / static_cast<double>(valid_w) : 0.0))
                    * inv_total_pairs);
                const float scale_l = static_cast<float>((-beta * sig_neg_m) * inv_total_pairs);

                for (u32 t = 0; t < seq_len; ++t) {
                    if (h_tg[off_w + t] != special_tokens::IGNORE_INDEX) h_scales[off_w + t] = scale_w;
                    if (h_tg[off_l + t] != special_tokens::IGNORE_INDEX) h_scales[off_l + t] = scale_l;
                }
            }

            // 4. Batched Policy backward using saved layer_inputs and per-token gradient scales
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tok_scales, h_scales.data(), S_total * sizeof(float), cudaMemcpyHostToDevice, stream));
            model.compute_chunked_ce(d_tg, B, seq_len, 1.0f, true, false, nullptr, nullptr, nullptr, d_tok_scales, stream);
            model.backward_from_hidden(d_in, B, seq_len, nullptr, stream);
        }

        const float lr = dpo_lr(step, cfg.align.dpo_steps, warmup, cfg.align.dpo_lr, min_lr);
        float gnorm = 0.0f;
        model.optimizer_step(lr, 0.9f, 0.95f, 1e-8f, 0.01f, 1.0f, step + 1, &gnorm, stream);

        if (!std::isfinite(sum_loss) || !std::isfinite(gnorm)) {
            std::fprintf(stderr, "[dpo][FATAL] NaN/Inf detected at step %u (loss=%.4f, gnorm=%.4f)\n",
                         step + 1, sum_loss, gnorm);
            cudaFree(d_in); cudaFree(d_tg); cudaFree(d_ref_nll); cudaFree(d_pi_nll); cudaFree(d_tok_scales);
            cudaStreamDestroy(stream);
            return 2;
        }

        (void)guard.yield_if_needed(nullptr);
        if (((step + 1) % log_interval == 0) || step == 0) {
            Status b_st = guard.assert_within_budget();
            if (!b_st.ok()) {
                std::fprintf(stderr, "[dpo][FATAL] %s\n", b_st.message.c_str());
                cudaFree(d_in); cudaFree(d_tg); cudaFree(d_ref_nll); cudaFree(d_pi_nll); cudaFree(d_tok_scales);
                cudaStreamDestroy(stream);
                return 3;
            }
        }

        if (((step + 1) % log_interval == 0) || step == 0 || (step + 1 == cfg.align.dpo_steps)) {
            const double avg_loss = total_p > 0 ? sum_loss / static_cast<double>(total_p) : 0.0;
            const double avg_rw   = total_p > 0 ? sum_rw / static_cast<double>(total_p) : 0.0;
            const double avg_rl   = total_p > 0 ? sum_rl / static_cast<double>(total_p) : 0.0;
            const double acc      = total_p > 0 ? static_cast<double>(acc_hits) / static_cast<double>(total_p) : 0.0;
            const GpuSnapshot snap = guard.query();
            const double vram_mb = snap.nvml_available && snap.self_vram_bytes > 0
                                 ? static_cast<double>(snap.self_vram_bytes) / static_cast<double>(MiB)
                                 : static_cast<double>(model.arena().peak_bytes()) / static_cast<double>(MiB);
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            char buf[320];
            std::snprintf(buf, sizeof(buf), "%u\t%.5f\t%.4f\t%.4f\t%.4f\t%.4f\t%.6e\t%.4f\t%.1f\t%.1f\n",
                          step + 1, avg_loss, avg_rw, avg_rl, avg_rw - avg_rl, acc, lr, gnorm, vram_mb, elapsed);
            tsv << buf;
            tsv.flush();
            std::printf("[dpo %4u/%u] loss=%.4f | rw=%.3f rl=%.3f margin=%.3f | acc=%.1f%% | lr=%.2e | gnorm=%.3f | vram=%.0fMiB\n",
                        step + 1, cfg.align.dpo_steps, avg_loss, avg_rw, avg_rl, avg_rw - avg_rl, acc * 100.0, lr, gnorm, vram_mb);
            std::fflush(stdout);
        }
    }

    st = model.save_flint(cfg.align.output_dir + "/dpo_final.flint", stream);
    if (!st.ok()) {
        std::fprintf(stderr, "[dpo][ERROR] Save final failed: %s\n", st.message.c_str());
    } else {
        std::printf("[dpo][DONE] Saved %s/dpo_final.flint\n", cfg.align.output_dir.c_str());
    }

    cudaFree(d_in);
    cudaFree(d_tg);
    cudaFree(d_ref_nll);
    cudaFree(d_pi_nll);
    cudaFree(d_tok_scales);
    cudaStreamDestroy(stream);
    return 0;
}

} // namespace flint
