#include "dataloader.hpp"
#include "flint/config.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/types.hpp"
#include "../model/transformer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace flint {

namespace {

// Estimate theoretical BF16 Tensor Core peak TFLOPS for MFU reporting (override via FLINT_PEAK_TFLOPS).
double detect_peak_bf16_tflops(int device_id) {
    if (const char* env = std::getenv("FLINT_PEAK_TFLOPS")) {
        double v = std::atof(env);
        if (v > 1.0) return v;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) == cudaSuccess) {
        const int cc = prop.major * 10 + prop.minor;
        if (cc >= 120) return 750.0; // RTX PRO 6000 Blackwell Max-Q dense BF16 reference
        if (cc >= 90)  return 989.0; // H100 SXM
        if (cc >= 89)  return 330.0; // RTX 4090 / L40S
        if (cc >= 80)  return 312.0; // A100
    }
    return 312.0;
}

// Warmup + Cosine Decay + Final Linear Annealing schedule
float compute_lr(u32 step,
                 u32 max_steps,
                 u32 warmup_steps,
                 u32 anneal_steps,
                 float max_lr,
                 float min_lr,
                 bool anneal_only) {
    if (step < warmup_steps && warmup_steps > 0) {
        return max_lr * static_cast<float>(step + 1) / static_cast<float>(warmup_steps);
    }
    if (step >= max_steps) {
        return min_lr;
    }
    if (anneal_only) {
        const u32 decay_len = std::max<u32>(1, max_steps - warmup_steps);
        const float prog = static_cast<float>(step - warmup_steps) / static_cast<float>(decay_len);
        return max_lr + (min_lr - max_lr) * std::clamp(prog, 0.0f, 1.0f);
    }

    const u32 eff_anneal = std::min<u32>(anneal_steps, max_steps > warmup_steps ? (max_steps - warmup_steps) / 2 : 0);
    const u32 cosine_end = max_steps - eff_anneal;

    if (eff_anneal == 0) {
        const u32 decay_len = std::max<u32>(1, max_steps - warmup_steps);
        const float prog = static_cast<float>(step - warmup_steps) / static_cast<float>(decay_len);
        const float cos_val = 0.5f * (1.0f + std::cos(3.14159265358979323846f * std::clamp(prog, 0.0f, 1.0f)));
        return min_lr + (max_lr - min_lr) * cos_val;
    }

    // Cosine down to intermediate floor (25% of max_lr, clamped >= min_lr), then linear anneal to min_lr
    const float mid_lr = std::max(min_lr, max_lr * 0.25f);
    if (step < cosine_end) {
        const u32 cos_len = std::max<u32>(1, cosine_end - warmup_steps);
        const float prog = static_cast<float>(step - warmup_steps) / static_cast<float>(cos_len);
        const float cos_val = 0.5f * (1.0f + std::cos(3.14159265358979323846f * std::clamp(prog, 0.0f, 1.0f)));
        return mid_lr + (max_lr - mid_lr) * cos_val;
    } else {
        const float prog = static_cast<float>(step - cosine_end) / static_cast<float>(std::max<u32>(1, eff_anneal));
        return mid_lr + (min_lr - mid_lr) * std::clamp(prog, 0.0f, 1.0f);
    }
}

double run_validation(FlintModel& model,
                      const FbinDataset& val_ds,
                      u32 B,
                      u32 T,
                      u32 max_val_batches,
                      i32* d_inputs,
                      i32* d_targets,
                      cudaStream_t stream) {
    const u64 stride = static_cast<u64>(T) + 1ULL;
    const u64 max_possible = std::max<u64>(1, val_ds.total_tokens() / (static_cast<u64>(B) * T));
    const u32 num_batches = static_cast<u32>(std::min<u64>(max_val_batches, max_possible));

    std::vector<i32> h_in(static_cast<std::size_t>(B) * T);
    std::vector<i32> h_tg(static_cast<std::size_t>(B) * T);
    std::vector<i32> tmp(static_cast<std::size_t>(stride));

    double total_loss = 0.0;
    u64 total_valid   = 0;
    u64 cursor        = 0;

    for (u32 bi = 0; bi < num_batches; ++bi) {
        for (u32 b = 0; b < B; ++b) {
            val_ds.read_tokens_i32(cursor, stride, tmp.data());
            std::memcpy(h_in.data() + static_cast<std::size_t>(b) * T, tmp.data(),     static_cast<std::size_t>(T) * sizeof(i32));
            std::memcpy(h_tg.data() + static_cast<std::size_t>(b) * T, tmp.data() + 1, static_cast<std::size_t>(T) * sizeof(i32));
            cursor = (cursor + T) % val_ds.total_tokens();
        }
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_inputs,  h_in.data(), h_in.size() * sizeof(i32), cudaMemcpyHostToDevice, stream));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_targets, h_tg.data(), h_tg.size() * sizeof(i32), cudaMemcpyHostToDevice, stream));

        float batch_loss_sum = 0.0f;
        i32   batch_valid    = 0;
        model.forward_backward(d_inputs, d_targets, B, T, 0.0f, false, &batch_loss_sum, &batch_valid, nullptr, nullptr, nullptr, stream);
        total_loss  += static_cast<double>(batch_loss_sum);
        total_valid += static_cast<u64>(std::max<i32>(0, batch_valid));
    }

    return total_valid > 0 ? (total_loss / static_cast<double>(total_valid)) : std::numeric_limits<double>::quiet_NaN();
}

void print_train_usage() {
    std::printf(
        "Usage: flint train [options]\n"
        "  --config <path>          Load INI config (repeatable, e.g. model.conf + vram_16g.conf)\n"
        "  --train-data <fbin,...>  Training .fbin shard(s)\n"
        "  --val-data <fbin>        Validation .fbin shard (primary)\n"
        "  --val-data-zh <fbin>     Optional secondary Chinese validation .fbin shard\n"
        "  --output-dir <dir>       Output directory for checkpoints, .flint weights, and TSV logs\n"
        "  --tsv-log <path>         Explicit path for structured TSV log\n"
        "  --init-from <file.flint> Initialize BF16 weights from pretrained .flint (e.g. annealing)\n"
        "  --resume <file.fckpt>    Resume full training state (master, m, v, step, cursor)\n"
        "  --anneal-only            Use pure linear annealing schedule (warmup + linear decay)\n"
        "  --max-steps <N>          Override train.max_steps\n"
        "  --warmup-steps <N>       Override train.warmup_steps\n"
        "  --anneal-steps <N>       Override train.anneal_steps\n"
        "  --lr <float>             Override peak learning rate\n"
        "  --min-lr <float>         Override minimum learning rate\n"
        "  --weight-decay <float>   Override AdamW weight decay\n"
        "  --micro-batch <N>        Override micro_batch_size\n"
        "  --grad-accum <N>         Override grad_accum_steps\n"
        "  --seq-len <N>            Override sequence length\n"
        "  --eval-interval <N>      Evaluate every N steps\n"
        "  --save-interval <N>      Checkpoint every N steps\n"
        "  --milestone-interval <N> Also preserve immutable step_<N>.flint every N steps (0=off)\n"
        "  --log-interval <N>       Log every N steps\n"
        "  --val-batches <N>        Number of micro-batches per validation pass (default 24)\n"
        "  --ce-chunk <N>           Chunked CE token block size (default 1024)\n"
        "  --ckpt-every-k <N>       Selective checkpointing: 0=off(fastest), 1=all, k>=2=every k-th layer\n"
        "  --auto-ckpt              Auto-pick fastest ckpt-every-k fitting inside VRAM budget\n"
        "  --max-vram-mb <N>        Override VRAM budget in MiB (clamped <= 15360 MiB)\n"
        "  --seed <N>               Override RNG seed\n");
}

} // namespace

int cmd_train(int argc, char** argv) {
    FlintConfig cfg;
    std::vector<std::string> config_files;
    std::string val_data_zh;
    std::string init_from;
    bool anneal_only = false;
    u32 val_batches = 24;
    u32 ce_chunk    = 1024;
    u32 milestone_interval = 0;

    // CLI override slots (applied after loading config files)
    struct Overrides {
        std::string train_data, val_data, output_dir, resume, tsv_log;
        i64 max_steps = -1, warmup_steps = -1, anneal_steps = -1;
        i64 micro_batch = -1, grad_accum = -1, seq_len = -1;
        i64 eval_interval = -1, save_interval = -1, log_interval = -1;
        i64 ckpt_every_k = -1;
        bool auto_ckpt = false;
        i64 max_vram_mb = -1;
        i64 seed = -1;
        double lr = -1.0, min_lr = -1.0, wd = -1.0;
    } ov;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[train] Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_train_usage(); return 0; }
        else if (a == "--config" || a == "-c") { if (auto* v = need_val(a.c_str())) config_files.emplace_back(v); else return 1; }
        else if (a == "--train-data")    { if (auto* v = need_val(a.c_str())) ov.train_data = v; else return 1; }
        else if (a == "--val-data")      { if (auto* v = need_val(a.c_str())) ov.val_data = v; else return 1; }
        else if (a == "--val-data-zh")   { if (auto* v = need_val(a.c_str())) val_data_zh = v; else return 1; }
        else if (a == "--output-dir")    { if (auto* v = need_val(a.c_str())) ov.output_dir = v; else return 1; }
        else if (a == "--tsv-log")       { if (auto* v = need_val(a.c_str())) ov.tsv_log = v; else return 1; }
        else if (a == "--init-from")     { if (auto* v = need_val(a.c_str())) init_from = v; else return 1; }
        else if (a == "--resume")        { if (auto* v = need_val(a.c_str())) ov.resume = v; else return 1; }
        else if (a == "--anneal-only")   { anneal_only = true; }
        else if (a == "--max-steps")     { if (auto* v = need_val(a.c_str())) ov.max_steps = std::atoll(v); else return 1; }
        else if (a == "--warmup-steps")  { if (auto* v = need_val(a.c_str())) ov.warmup_steps = std::atoll(v); else return 1; }
        else if (a == "--anneal-steps")  { if (auto* v = need_val(a.c_str())) ov.anneal_steps = std::atoll(v); else return 1; }
        else if (a == "--lr")            { if (auto* v = need_val(a.c_str())) ov.lr = std::atof(v); else return 1; }
        else if (a == "--min-lr")        { if (auto* v = need_val(a.c_str())) ov.min_lr = std::atof(v); else return 1; }
        else if (a == "--weight-decay")  { if (auto* v = need_val(a.c_str())) ov.wd = std::atof(v); else return 1; }
        else if (a == "--micro-batch")   { if (auto* v = need_val(a.c_str())) ov.micro_batch = std::atoll(v); else return 1; }
        else if (a == "--grad-accum")    { if (auto* v = need_val(a.c_str())) ov.grad_accum = std::atoll(v); else return 1; }
        else if (a == "--seq-len")       { if (auto* v = need_val(a.c_str())) ov.seq_len = std::atoll(v); else return 1; }
        else if (a == "--eval-interval") { if (auto* v = need_val(a.c_str())) ov.eval_interval = std::atoll(v); else return 1; }
        else if (a == "--save-interval") { if (auto* v = need_val(a.c_str())) ov.save_interval = std::atoll(v); else return 1; }
        else if (a == "--milestone-interval") { if (auto* v = need_val(a.c_str())) milestone_interval = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--log-interval")  { if (auto* v = need_val(a.c_str())) ov.log_interval = std::atoll(v); else return 1; }
        else if (a == "--val-batches")   { if (auto* v = need_val(a.c_str())) val_batches = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--ce-chunk")      { if (auto* v = need_val(a.c_str())) ce_chunk = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--ckpt-every-k")  { if (auto* v = need_val(a.c_str())) ov.ckpt_every_k = std::atoll(v); else return 1; }
        else if (a == "--auto-ckpt")     { ov.auto_ckpt = true; }
        else if (a == "--max-vram-mb")   { if (auto* v = need_val(a.c_str())) ov.max_vram_mb = std::atoll(v); else return 1; }
        else if (a == "--seed")          { if (auto* v = need_val(a.c_str())) ov.seed = std::atoll(v); else return 1; }
        else {
            std::fprintf(stderr, "[train] Unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (!config_files.empty()) {
        Status st = ConfigLoader::load_files(config_files, cfg);
        if (!st.ok()) {
            std::fprintf(stderr, "[train][ERROR] %s\n", st.message.c_str());
            return 1;
        }
    }

    if (!ov.train_data.empty()) cfg.train.train_data_path = ov.train_data;
    if (!ov.val_data.empty())   cfg.train.val_data_path   = ov.val_data;
    if (!ov.output_dir.empty()) cfg.train.output_dir      = ov.output_dir;
    if (!ov.resume.empty())     cfg.train.resume_from     = ov.resume;
    if (!ov.tsv_log.empty())    cfg.train.tsv_log_path    = ov.tsv_log;
    if (ov.max_steps >= 0)      cfg.train.max_steps       = static_cast<u32>(ov.max_steps);
    if (ov.warmup_steps >= 0)   cfg.train.warmup_steps    = static_cast<u32>(ov.warmup_steps);
    if (ov.anneal_steps >= 0)   cfg.train.anneal_steps    = static_cast<u32>(ov.anneal_steps);
    if (ov.micro_batch > 0)     cfg.train.micro_batch_size = static_cast<u32>(ov.micro_batch);
    if (ov.grad_accum > 0)      cfg.train.grad_accum_steps = static_cast<u32>(ov.grad_accum);
    if (ov.seq_len > 0)         cfg.train.seq_len         = static_cast<u32>(ov.seq_len);
    if (ov.eval_interval > 0)   cfg.train.eval_interval   = static_cast<u32>(ov.eval_interval);
    if (ov.save_interval > 0)   cfg.train.save_interval   = static_cast<u32>(ov.save_interval);
    if (ov.log_interval > 0)    cfg.train.log_interval    = static_cast<u32>(ov.log_interval);
    if (ov.ckpt_every_k >= 0)   cfg.train.ckpt_every_k_layers = static_cast<u32>(ov.ckpt_every_k);
    if (ov.auto_ckpt)           cfg.train.auto_selective_ckpt = true;
    if (!cfg.train.activation_checkpointing) cfg.train.ckpt_every_k_layers = 0;
    if (ov.max_vram_mb > 0)     cfg.vram_guard.max_vram_mb = static_cast<u64>(ov.max_vram_mb);
    if (ov.seed >= 0)           cfg.train.seed            = static_cast<u64>(ov.seed);
    if (ov.lr > 0.0)            cfg.train.learning_rate   = static_cast<f32>(ov.lr);
    if (ov.min_lr >= 0.0)       cfg.train.min_lr          = static_cast<f32>(ov.min_lr);
    if (ov.wd >= 0.0)           cfg.train.weight_decay    = static_cast<f32>(ov.wd);

    if (cfg.train.train_data_path.empty()) {
        std::fprintf(stderr, "[train][ERROR] --train-data is required.\n");
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg.train.output_dir, ec);
    if (cfg.train.tsv_log_path.empty()) {
        cfg.train.tsv_log_path = cfg.train.output_dir + "/train_log.tsv";
    }

    // 1. Initialize NVML guard & CUDA device
    FLINT_CUDA_CHECK(cudaSetDevice(cfg.vram_guard.device_id));
    NvmlGuard guard;
    Status st = guard.init(cfg.vram_guard);
    if (!st.ok()) {
        std::fprintf(stderr, "[train][WARN] NVML guard init: %s\n", st.message.c_str());
    }
    const GpuSnapshot init_snap = guard.query();
    std::printf("[train] %s\n", ConfigLoader::summary(cfg).c_str());
    std::printf("[train] %s\n", NvmlGuard::format_snapshot(init_snap).c_str());

    // 2. Plan & allocate static GPU MemoryArena via FlintModel (with optional auto selective checkpointing)
    u32 eff_ckpt_k = cfg.train.ckpt_every_k_layers;
    if (cfg.train.auto_selective_ckpt) {
        const u64 cap_bytes = guard.effective_max_vram_bytes();
        // Reserve 1.0 GiB headroom for CUDA runtime context + driver overhead inside effective cap
        const u64 arena_target = cap_bytes > (1024ULL * MiB) ? (cap_bytes - 1024ULL * MiB) : cap_bytes;
        eff_ckpt_k = FlintModel::choose_best_ckpt_k(
            cfg.model, cfg.train.micro_batch_size, cfg.train.seq_len,
            true, false, arena_target, ce_chunk);
        std::printf("[train] Auto Selective Checkpointing selected ckpt_every_k=%u (target arena <= %.2f GiB)\n",
                    eff_ckpt_k, static_cast<double>(arena_target) / static_cast<double>(GiB));
    }

    FlintModel model;
    st = model.init(cfg.model, cfg.train.micro_batch_size, cfg.train.seq_len,
                    true, true, false, &guard, ce_chunk, 64ULL * MiB, eff_ckpt_k);
    if (!st.ok()) {
        std::fprintf(stderr, "[train][ERROR] FlintModel init failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[train] Selective Checkpointing: ckpt_every_k=%u (%u/%u layers cached, zero recompute)\n",
                model.ckpt_every_k_layers(), model.cached_layer_count(), cfg.model.n_layers);
    std::printf("%s\n", model.arena().format_report("FlintLM Training Arena").c_str());

    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    // Allocate tiny device token buffers (B * T * 4B * 2 << 1 MiB)
    const std::size_t tok_bytes = static_cast<std::size_t>(cfg.train.micro_batch_size) * cfg.train.seq_len * sizeof(i32);
    i32* d_inputs  = nullptr;
    i32* d_targets = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&d_inputs, tok_bytes));
    FLINT_CUDA_CHECK(cudaMalloc(&d_targets, tok_bytes));

    // 3. Initialize weights / resume checkpoint
    CheckpointMeta meta{};
    meta.rng_seed = cfg.train.seed;
    if (!cfg.train.resume_from.empty()) {
        st = model.load_checkpoint(cfg.train.resume_from, meta, stream);
        if (!st.ok()) {
            std::fprintf(stderr, "[train][ERROR] Resume failed: %s\n", st.message.c_str());
            cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
            return 1;
        }
        std::printf("[train] Resumed from %s at step=%u, tokens=%llu, cursor=%llu, best_val=%.4f\n",
                    cfg.train.resume_from.c_str(), meta.step,
                    static_cast<unsigned long long>(meta.tokens_seen),
                    static_cast<unsigned long long>(meta.data_cursor),
                    meta.best_val_loss);
    } else if (!init_from.empty()) {
        st = model.load_flint(init_from, false, stream);
        if (!st.ok()) {
            std::fprintf(stderr, "[train][ERROR] --init-from failed: %s\n", st.message.c_str());
            cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
            return 1;
        }
        model.zero_optimizer(stream);
        std::printf("[train] Initialized weights from %s (anneal_only=%s)\n",
                    init_from.c_str(), anneal_only ? "true" : "false");
    } else {
        st = model.init_weights_random(cfg.train.seed, stream);
        if (!st.ok()) {
            std::fprintf(stderr, "[train][ERROR] Random init failed: %s\n", st.message.c_str());
            cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
            return 1;
        }
    }

    // 4. Open Async Pinned Memory DataLoader & optional Validation datasets
    AsyncFbinDataLoader loader;
    st = loader.init(cfg.train.train_data_path, cfg.train.micro_batch_size, cfg.train.seq_len,
                     meta.data_cursor, cfg.model.vocab_size);
    if (!st.ok()) {
        std::fprintf(stderr, "[train][ERROR] Train DataLoader failed: %s\n", st.message.c_str());
        cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
        return 1;
    }

    FbinDataset val_ds, val_ds_zh;
    if (!cfg.train.val_data_path.empty()) {
        st = val_ds.open(cfg.train.val_data_path, cfg.model.vocab_size);
        if (!st.ok()) {
            std::fprintf(stderr, "[train][ERROR] Val dataset open failed: %s\n", st.message.c_str());
            loader.stop(); cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
            return 1;
        }
    }
    if (!val_data_zh.empty()) {
        st = val_ds_zh.open(val_data_zh, cfg.model.vocab_size);
        if (!st.ok()) {
            std::fprintf(stderr, "[train][WARN] Secondary ZH val open failed: %s\n", st.message.c_str());
        }
    }

    // 5. Open structured TSV log
    const bool append_tsv = (!cfg.train.resume_from.empty() && std::filesystem::exists(cfg.train.tsv_log_path));
    std::ofstream tsv(cfg.train.tsv_log_path, append_tsv ? std::ios::app : std::ios::trunc);
    if (!append_tsv) {
        tsv << "step\ttokens\tloss\tval_loss\tppl\tlr\tgrad_norm\ttok_s\tmfu\tvram_mb\tyield_ms\telapsed_s\n";
        tsv.flush();
    }

    const u32 B = cfg.train.micro_batch_size;
    const u32 T = cfg.train.seq_len;
    const u32 GA = cfg.train.grad_accum_steps;
    const u64 tokens_per_step = static_cast<u64>(B) * T * GA;
    const double peak_flops = detect_peak_bf16_tflops(cfg.vram_guard.device_id) * 1e12;
    const double flops_per_step = 6.0 * static_cast<double>(model.total_params()) * static_cast<double>(tokens_per_step);

    std::printf("[train] Starting loop: steps=%u..%u, tokens/step=%llu (B=%u x T=%u x GA=%u), dataset=%llu tokens, peak_ref=%.0f TFLOPS\n",
                meta.step, cfg.train.max_steps,
                static_cast<unsigned long long>(tokens_per_step),
                B, T, GA,
                static_cast<unsigned long long>(loader.total_tokens()),
                peak_flops / 1e12);
    std::fflush(stdout);

    const auto t_start = std::chrono::steady_clock::now();
    u64 cursor_after = meta.data_cursor;

    for (u32 step = meta.step; step < cfg.train.max_steps; ++step) {
        const auto t_step0 = std::chrono::steady_clock::now();
        model.zero_grads(stream);

        const f32 grad_scale = 1.0f / static_cast<f32>(tokens_per_step);

        for (u32 ga = 0; ga < GA; ++ga) {
            st = loader.next_batch(d_inputs, d_targets, &cursor_after, stream);
            if (!st.ok()) {
                std::fprintf(stderr, "[train][ERROR] DataLoader next_batch failed: %s\n", st.message.c_str());
                break;
            }
            // Pass nullptr for host loss outputs so micro-batches pipeline with zero stream sync bubbles!
            model.forward_backward(d_inputs, d_targets, B, T, grad_scale, true,
                                   nullptr, nullptr, nullptr, nullptr, nullptr, stream);
        }

        float step_loss_f32 = 0.0f;
        i32   step_valid_i32 = 0;
        model.fetch_step_loss(&step_loss_f32, &step_valid_i32, false, stream);

        const float lr = compute_lr(step, cfg.train.max_steps, cfg.train.warmup_steps,
                                    cfg.train.anneal_steps, cfg.train.learning_rate, cfg.train.min_lr, anneal_only);

        float grad_norm = 0.0f;
        // Single stream sync per optimizer step synchronizes both grad_norm and step_loss_f32/step_valid_i32
        model.optimizer_step(lr, cfg.train.beta1, cfg.train.beta2, cfg.train.eps,
                             cfg.train.weight_decay, cfg.train.grad_clip, step + 1, &grad_norm, stream);

        const float train_loss = step_valid_i32 > 0
                               ? (step_loss_f32 / static_cast<float>(step_valid_i32))
                               : 0.0f;

        if (!std::isfinite(train_loss) || !std::isfinite(grad_norm)) {
            std::fprintf(stderr, "[train][FATAL] NaN/Inf detected at step %u (loss=%.4f, grad_norm=%.4f)\n",
                         step + 1, train_loss, grad_norm);
            loader.stop(); cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
            return 2;
        }

        meta.step            = step + 1;
        meta.tokens_seen    += tokens_per_step;
        meta.data_cursor     = cursor_after;
        meta.last_train_loss = train_loss;

        const auto t_step1 = std::chrono::steady_clock::now();
        const double step_dt = std::max(1e-6, std::chrono::duration<double>(t_step1 - t_step0).count());
        const double tok_s   = static_cast<double>(tokens_per_step) / step_dt;
        const double mfu     = (flops_per_step / step_dt) / peak_flops * 100.0;

        // NVML polite yield & hard VRAM cap check between steps
        std::string yield_reason;
        const u32 yielded_ms = guard.yield_if_needed(&yield_reason);
        if (yielded_ms > 0) {
            std::printf("[train][YIELD] step=%u slept=%ums (%s)\n", meta.step, yielded_ms, yield_reason.c_str());
        }
        if ((meta.step % cfg.train.log_interval) == 0 || meta.step == 1) {
            Status b_st = guard.assert_within_budget();
            if (!b_st.ok()) {
                std::fprintf(stderr, "[train][FATAL] %s\n", b_st.message.c_str());
                loader.stop(); cudaFree(d_inputs); cudaFree(d_targets); cudaStreamDestroy(stream);
                return 3;
            }
        }

        const bool do_eval = val_ds.is_open() &&
            ((meta.step % cfg.train.eval_interval) == 0 || meta.step == 1 || meta.step == cfg.train.max_steps);
        const bool do_log = do_eval || ((meta.step % cfg.train.log_interval) == 0) || meta.step == 1 || meta.step == cfg.train.max_steps;

        double val_loss = -1.0;
        double val_ppl  = -1.0;
        if (do_eval) {
            val_loss = run_validation(model, val_ds, B, T, val_batches, d_inputs, d_targets, stream);
            val_ppl  = std::exp(std::min(val_loss, 20.0));
            if (std::isfinite(val_loss) && val_loss < meta.best_val_loss) {
                meta.best_val_loss = static_cast<f32>(val_loss);
                Status sst = model.save_flint(cfg.train.output_dir + "/best.flint", stream);
                if (!sst.ok()) {
                    std::fprintf(stderr, "[train][WARN] Failed to save best.flint: %s\n", sst.message.c_str());
                }
            }
            if (val_ds_zh.is_open()) {
                const double zh_loss = run_validation(model, val_ds_zh, B, T, val_batches, d_inputs, d_targets, stream);
                std::printf("[train][VAL-ZH] step=%u zh_val_loss=%.4f zh_ppl=%.2f\n",
                            meta.step, zh_loss, std::exp(std::min(zh_loss, 20.0)));
            }
        }

        if (do_log) {
            const GpuSnapshot snap = guard.query();
            const double vram_mb = snap.nvml_available && snap.self_vram_bytes > 0
                                 ? static_cast<double>(snap.self_vram_bytes) / static_cast<double>(MiB)
                                 : static_cast<double>(model.arena().peak_bytes()) / static_cast<double>(MiB);
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

            char line[512];
            if (val_loss >= 0.0) {
                std::snprintf(line, sizeof(line),
                              "%u\t%llu\t%.5f\t%.5f\t%.3f\t%.6e\t%.4f\t%.1f\t%.2f\t%.1f\t%u\t%.1f\n",
                              meta.step, static_cast<unsigned long long>(meta.tokens_seen),
                              train_loss, val_loss, val_ppl, lr, grad_norm,
                              tok_s, mfu, vram_mb, yielded_ms, elapsed);
                std::printf("[step %5u/%u] tok=%7.2fM | loss=%.4f | val=%.4f (ppl=%.2f) | lr=%.2e | gnorm=%.3f | %.0f tok/s (MFU %.1f%%) | vram=%.0fMiB\n",
                            meta.step, cfg.train.max_steps,
                            static_cast<double>(meta.tokens_seen) / 1e6,
                            train_loss, val_loss, val_ppl, lr, grad_norm, tok_s, mfu, vram_mb);
            } else {
                std::snprintf(line, sizeof(line),
                              "%u\t%llu\t%.5f\tNaN\tNaN\t%.6e\t%.4f\t%.1f\t%.2f\t%.1f\t%u\t%.1f\n",
                              meta.step, static_cast<unsigned long long>(meta.tokens_seen),
                              train_loss, lr, grad_norm, tok_s, mfu, vram_mb, yielded_ms, elapsed);
                std::printf("[step %5u/%u] tok=%7.2fM | loss=%.4f | lr=%.2e | gnorm=%.3f | %.0f tok/s (MFU %.1f%%) | vram=%.0fMiB\n",
                            meta.step, cfg.train.max_steps,
                            static_cast<double>(meta.tokens_seen) / 1e6,
                            train_loss, lr, grad_norm, tok_s, mfu, vram_mb);
            }
            tsv << line;
            tsv.flush();
            std::fflush(stdout);
        }

        if ((meta.step % cfg.train.save_interval) == 0 || meta.step == cfg.train.max_steps) {
            Status s1 = model.save_flint(cfg.train.output_dir + "/latest.flint", stream);
            Status s2 = model.save_checkpoint(cfg.train.output_dir + "/latest.fckpt", meta, stream);
            if (!s1.ok() || !s2.ok()) {
                std::fprintf(stderr, "[train][WARN] Checkpoint save issue: %s %s\n",
                             s1.message.c_str(), s2.message.c_str());
            } else {
                std::printf("[train] Saved checkpoint at step %u -> %s/latest.{flint,fckpt}\n",
                            meta.step, cfg.train.output_dir.c_str());
            }
        }
        if (milestone_interval > 0 && (meta.step % milestone_interval) == 0) {
            const std::string ms_path = cfg.train.output_dir + "/step_" + std::to_string(meta.step) + ".flint";
            Status sm = model.save_flint(ms_path, stream);
            if (sm.ok()) {
                std::printf("[train] Saved scaling milestone -> %s (tokens=%.2fM)\n",
                            ms_path.c_str(), static_cast<double>(meta.tokens_seen) / 1e6);
            } else {
                std::fprintf(stderr, "[train][WARN] Milestone save failed: %s\n", sm.message.c_str());
            }
        }
    }

    Status sf = model.save_flint(cfg.train.output_dir + "/final.flint", stream);
    if (!sf.ok()) {
        std::fprintf(stderr, "[train][ERROR] Failed to save final.flint: %s\n", sf.message.c_str());
    }
    const double total_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("[train][DONE] steps=%u, tokens=%llu, best_val=%.4f, elapsed=%.1fs, yields=%llu (%llums)\n",
                meta.step,
                static_cast<unsigned long long>(meta.tokens_seen),
                meta.best_val_loss,
                total_elapsed,
                static_cast<unsigned long long>(guard.total_yield_count()),
                static_cast<unsigned long long>(guard.total_yield_ms()));

    loader.stop();
    cudaFree(d_inputs);
    cudaFree(d_targets);
    cudaStreamDestroy(stream);
    return 0;
}

} // namespace flint
