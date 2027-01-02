#pragma once

#include "flint/types.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace flint {

struct ModelConfig {
    std::string name = "flint-125m";
    u32 vocab_size     = 32768;
    u32 d_model        = 768;
    u32 n_layers       = 16;
    u32 n_heads        = 12;
    u32 n_kv_heads     = 2;
    u32 head_dim       = 64;
    u32 d_ff           = 2048;
    u32 max_seq_len    = 2048;
    f32 rope_theta     = 10000.0f;
    f32 rms_norm_eps   = 1e-5f;
    bool use_qk_norm   = true;
    bool tie_embeddings = true;

    static ModelConfig flint_125m() {
        ModelConfig c;
        c.name           = "flint-125m";
        c.vocab_size     = 32768;
        c.d_model        = 768;
        c.n_layers       = 16;
        c.n_heads        = 12;
        c.n_kv_heads     = 2;
        c.head_dim       = 64;
        c.d_ff           = 2048;
        c.max_seq_len    = 2048;
        c.rope_theta     = 10000.0f;
        c.rms_norm_eps   = 1e-5f;
        c.use_qk_norm    = true;
        c.tie_embeddings = true;
        return c;
    }

    static ModelConfig flint_320m() {
        ModelConfig c;
        c.name           = "flint-320m";
        c.vocab_size     = 32768;
        c.d_model        = 896;
        c.n_layers       = 32;
        c.n_heads        = 14;
        c.n_kv_heads     = 2;
        c.head_dim       = 64;
        c.d_ff           = 2688;
        c.max_seq_len    = 2048;
        c.rope_theta     = 10000.0f;
        c.rms_norm_eps   = 1e-5f;
        c.use_qk_norm    = true;
        c.tie_embeddings = true;
        return c;
    }

    u32 q_dim() const noexcept { return n_heads * head_dim; }
    u32 kv_dim() const noexcept { return n_kv_heads * head_dim; }
    u32 gqa_ratio() const noexcept { return n_kv_heads > 0 ? (n_heads / n_kv_heads) : 0; }

    u64 estimate_params() const noexcept {
        const u64 embed = static_cast<u64>(vocab_size) * d_model;
        const u64 q_w   = static_cast<u64>(q_dim()) * d_model;
        const u64 k_w   = static_cast<u64>(kv_dim()) * d_model;
        const u64 v_w   = static_cast<u64>(kv_dim()) * d_model;
        const u64 o_w   = static_cast<u64>(d_model) * q_dim();
        const u64 ffn_w = 3ULL * static_cast<u64>(d_ff) * d_model;
        const u64 norms = 2ULL * d_model + (use_qk_norm ? 2ULL * head_dim : 0ULL);
        const u64 per_layer = q_w + k_w + v_w + o_w + ffn_w + norms;
        const u64 lm_head = tie_embeddings ? 0ULL : embed;
        return embed + static_cast<u64>(n_layers) * per_layer + d_model + lm_head;
    }

    bool validate(std::string* err = nullptr) const;
};

struct TrainConfig {
    u32 micro_batch_size = 4;
    u32 grad_accum_steps = 16;
    u32 seq_len          = 2048;
    u32 max_steps        = 4000;
    u32 warmup_steps     = 200;
    u32 anneal_steps     = 400;
    f32 learning_rate    = 6e-4f;
    f32 min_lr           = 6e-5f;
    f32 weight_decay     = 0.1f;
    f32 beta1            = 0.9f;
    f32 beta2            = 0.95f;
    f32 eps              = 1e-8f;
    f32 grad_clip        = 1.0f;
    bool activation_checkpointing = true;
    // Selective activation checkpointing cadence:
    //   0      = disabled (keep all layer activations in VRAM, fastest)
    //   1      = checkpoint every layer (recompute all layers, minimum VRAM)
    //   k >= 2 = recompute every k-th layer (layer_idx % k == 0); keep activations for other layers
    u32 ckpt_every_k_layers = 1;
    bool auto_selective_ckpt = false;
    bool use_bf16        = true;
    u64 seed             = 42;
    u32 eval_interval    = 200;
    u32 save_interval    = 500;
    u32 log_interval     = 10;
    std::string train_data_path;
    std::string val_data_path;
    std::string output_dir = "runs/flint";
    std::string resume_from;
    std::string tsv_log_path;
};

struct AlignConfig {
    f32 sft_lr               = 1e-4f;
    u32 sft_steps            = 600;
    u32 sft_micro_batch_size = 4;
    u32 sft_grad_accum_steps = 8;
    f32 dpo_beta             = 0.1f;
    f32 dpo_lr               = 2e-5f;
    u32 dpo_steps            = 300;
    u32 dpo_micro_batch_size = 2;
    u32 dpo_grad_accum_steps = 8;
    std::string init_model_path;
    std::string ref_model_path;
    std::string dataset_path;
    std::string output_dir = "runs/align";
};

struct InferConfig {
    std::string model_path;
    std::string tokenizer_path;
    std::string quant_mode = "bf16"; // bf16 | int8 | w4a16
    u32 max_batch_size     = 8;
    u32 max_seq_len        = 2048;
    u32 kv_block_size      = KV_BLOCK_SIZE;
    u32 kv_num_blocks      = 1024;
    bool use_cuda_graph    = true;
    f32 temperature        = 0.7f;
    i32 top_k              = 40;
    f32 top_p              = 0.9f;
    f32 min_p              = 0.05f;
    f32 repetition_penalty = 1.12f;
    u32 max_new_tokens     = 512;
    std::string http_host  = "127.0.0.1";
    u16 http_port          = 8080;
};

struct DistillConfig {
    std::string endpoint_url = "http://127.0.0.1:5000/v1/chat/completions";
    std::string model        = "qwen4";
    std::string api_key_file; // Optional path to bearer key file (never hardcoded in repo)
    std::string input_path;   // Input prompts / seed records JSONL
    std::string output_path;  // Output distilled JSONL (append & resume-safe)
    std::string mode         = "sft"; // textbook | sft | dpo_refine
    u32 concurrency          = 4;     // Polite cap (<= 4 on shared production hosts)
    u32 max_tokens           = 1024;
    f32 temperature          = 0.7f;
    f32 top_p                = 0.9f;
    std::string reasoning_effort = "none"; // Sent in request payload (e.g. "none" / "low" / "")
    bool terse               = true;  // Request concise teacher answers without verbose filler
    bool strip_think_tags    = true;  // Strip <think>...</think> blocks automatically
    u32 timeout_sec          = 120;
    u32 max_retries          = 6;
    u32 backoff_base_ms      = 1000;  // Exponential backoff on 409/429/5xx/slow responses
    u32 slow_response_ms     = 15000; // Shared-host latency guard threshold
    bool resume              = true;  // Skip already-completed IDs in output_path
};

struct VramGuardConfig {
    i32 device_id            = 0;
    u64 max_vram_mb          = DEFAULT_VRAM_BUDGET_MB; // Target cap (clamped to <=15 GiB by default)
    u64 min_system_free_mb   = 4096;                   // Leave >=4 GiB headroom for co-located services
    u32 yield_other_util_pct = 50;                     // Yield when other processes drive GPU util >= threshold
    u32 yield_sleep_ms       = 200;                    // Base sleep duration when yielding
    u32 max_yield_sleep_ms   = 5000;                   // Upper bound for single step yield sleep
    bool enable_yield        = true;
    bool enforce_hard_cap    = true;
};

struct FlintConfig {
    ModelConfig     model;
    TrainConfig     train;
    AlignConfig     align;
    InferConfig     infer;
    DistillConfig   distill;
    VramGuardConfig vram_guard;
};

// Simple INI/conf key-value loader supporting overlays (e.g. model.conf + vram_16g.conf)
class ConfigLoader {
public:
    static Status load_file(const std::string& path, FlintConfig& cfg);
    static Status load_files(const std::vector<std::string>& paths, FlintConfig& cfg);
    static std::string summary(const FlintConfig& cfg);
};

} // namespace flint
