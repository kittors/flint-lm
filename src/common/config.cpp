#include "flint/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace flint {

namespace {

std::string trim(std::string s) {
    auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::string strip_comment(const std::string& line) {
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '#' || line[i] == ';') {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string to_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool parse_bool(const std::string& val, bool& out) {
    const std::string low = to_lower(val);
    if (low == "1" || low == "true" || low == "yes" || low == "on") {
        out = true;
        return true;
    }
    if (low == "0" || low == "false" || low == "no" || low == "off") {
        out = false;
        return true;
    }
    return false;
}

bool parse_u64(const std::string& val, u64& out) {
    try {
        std::size_t pos = 0;
        const unsigned long long v = std::stoull(val, &pos, 10);
        if (pos != val.size()) return false;
        out = static_cast<u64>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u32(const std::string& val, u32& out) {
    u64 tmp = 0;
    if (!parse_u64(val, tmp) || tmp > 0xFFFFFFFFULL) return false;
    out = static_cast<u32>(tmp);
    return true;
}

bool parse_u16(const std::string& val, u16& out) {
    u64 tmp = 0;
    if (!parse_u64(val, tmp) || tmp > 0xFFFFULL) return false;
    out = static_cast<u16>(tmp);
    return true;
}

bool parse_i32(const std::string& val, i32& out) {
    try {
        std::size_t pos = 0;
        const long long v = std::stoll(val, &pos, 10);
        if (pos != val.size()) return false;
        out = static_cast<i32>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_f32(const std::string& val, f32& out) {
    try {
        std::size_t pos = 0;
        const float v = std::stof(val, &pos);
        if (pos != val.size() || !std::isfinite(v)) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace

bool ModelConfig::validate(std::string* err) const {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (vocab_size < special_tokens::NUM_SPECIAL || vocab_size > 65536U) {
        return fail("vocab_size must be in [8, 65536]");
    }
    if (d_model == 0 || (d_model % 64U) != 0) {
        return fail("d_model must be a non-zero multiple of 64");
    }
    if (n_layers == 0) {
        return fail("n_layers must be > 0");
    }
    if (n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0) {
        return fail("n_heads must be divisible by n_kv_heads (> 0)");
    }
    if (head_dim == 0 || (head_dim % 2U) != 0) {
        return fail("head_dim must be a positive even number for RoPE");
    }
    if (n_heads * head_dim != d_model) {
        return fail("n_heads * head_dim must equal d_model");
    }
    if (d_ff == 0 || (d_ff % 64U) != 0) {
        return fail("d_ff must be a non-zero multiple of 64");
    }
    if (max_seq_len == 0 || (max_seq_len % KV_BLOCK_SIZE) != 0) {
        return fail("max_seq_len must be a non-zero multiple of KV_BLOCK_SIZE (16)");
    }
    if (!(rope_theta > 0.0f) || !(rms_norm_eps > 0.0f)) {
        return fail("rope_theta and rms_norm_eps must be > 0");
    }
    return true;
}

Status ConfigLoader::load_file(const std::string& path, FlintConfig& cfg) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open config file: " + path);
    }

    std::string section;
    std::string raw_line;
    int line_no = 0;

    while (std::getline(ifs, raw_line)) {
        ++line_no;
        std::string line = trim(strip_comment(raw_line));
        if (line.empty()) continue;

        if (line.front() == '[' && line.back() == ']') {
            section = to_lower(trim(line.substr(1, line.size() - 2)));
            continue;
        }

        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) {
            return Status::Error(StatusCode::FORMAT_ERROR,
                path + ":" + std::to_string(line_no) + ": expected key = value");
        }

        const std::string key = to_lower(trim(line.substr(0, eq)));
        const std::string val = trim(line.substr(eq + 1));

        bool ok = true;
        if (section == "model") {
            if (key == "name")                cfg.model.name = val;
            else if (key == "vocab_size")     ok = parse_u32(val, cfg.model.vocab_size);
            else if (key == "d_model")        ok = parse_u32(val, cfg.model.d_model);
            else if (key == "n_layers")       ok = parse_u32(val, cfg.model.n_layers);
            else if (key == "n_heads")        ok = parse_u32(val, cfg.model.n_heads);
            else if (key == "n_kv_heads")     ok = parse_u32(val, cfg.model.n_kv_heads);
            else if (key == "head_dim")       ok = parse_u32(val, cfg.model.head_dim);
            else if (key == "d_ff")           ok = parse_u32(val, cfg.model.d_ff);
            else if (key == "max_seq_len")    ok = parse_u32(val, cfg.model.max_seq_len);
            else if (key == "rope_theta")     ok = parse_f32(val, cfg.model.rope_theta);
            else if (key == "rms_norm_eps")   ok = parse_f32(val, cfg.model.rms_norm_eps);
            else if (key == "use_qk_norm")    ok = parse_bool(val, cfg.model.use_qk_norm);
            else if (key == "tie_embeddings") ok = parse_bool(val, cfg.model.tie_embeddings);
            else ok = false;
        } else if (section == "train") {
            if (key == "micro_batch_size")             ok = parse_u32(val, cfg.train.micro_batch_size);
            else if (key == "grad_accum_steps")        ok = parse_u32(val, cfg.train.grad_accum_steps);
            else if (key == "seq_len")                 ok = parse_u32(val, cfg.train.seq_len);
            else if (key == "max_steps")               ok = parse_u32(val, cfg.train.max_steps);
            else if (key == "warmup_steps")            ok = parse_u32(val, cfg.train.warmup_steps);
            else if (key == "anneal_steps")            ok = parse_u32(val, cfg.train.anneal_steps);
            else if (key == "learning_rate")           ok = parse_f32(val, cfg.train.learning_rate);
            else if (key == "min_lr")                  ok = parse_f32(val, cfg.train.min_lr);
            else if (key == "weight_decay")            ok = parse_f32(val, cfg.train.weight_decay);
            else if (key == "beta1")                   ok = parse_f32(val, cfg.train.beta1);
            else if (key == "beta2")                   ok = parse_f32(val, cfg.train.beta2);
            else if (key == "eps")                     ok = parse_f32(val, cfg.train.eps);
            else if (key == "grad_clip")               ok = parse_f32(val, cfg.train.grad_clip);
            else if (key == "activation_checkpointing") ok = parse_bool(val, cfg.train.activation_checkpointing);
            else if (key == "ckpt_every_k_layers")     ok = parse_u32(val, cfg.train.ckpt_every_k_layers);
            else if (key == "auto_selective_ckpt")     ok = parse_bool(val, cfg.train.auto_selective_ckpt);
            else if (key == "use_bf16")                ok = parse_bool(val, cfg.train.use_bf16);
            else if (key == "seed")                    ok = parse_u64(val, cfg.train.seed);
            else if (key == "eval_interval")           ok = parse_u32(val, cfg.train.eval_interval);
            else if (key == "save_interval")           ok = parse_u32(val, cfg.train.save_interval);
            else if (key == "log_interval")            ok = parse_u32(val, cfg.train.log_interval);
            else if (key == "train_data_path")         cfg.train.train_data_path = val;
            else if (key == "val_data_path")           cfg.train.val_data_path = val;
            else if (key == "output_dir")              cfg.train.output_dir = val;
            else if (key == "resume_from")             cfg.train.resume_from = val;
            else if (key == "tsv_log_path")            cfg.train.tsv_log_path = val;
            else ok = false;
        } else if (section == "align") {
            if (key == "sft_lr")                    ok = parse_f32(val, cfg.align.sft_lr);
            else if (key == "sft_steps")            ok = parse_u32(val, cfg.align.sft_steps);
            else if (key == "sft_micro_batch_size") ok = parse_u32(val, cfg.align.sft_micro_batch_size);
            else if (key == "sft_grad_accum_steps") ok = parse_u32(val, cfg.align.sft_grad_accum_steps);
            else if (key == "dpo_beta")             ok = parse_f32(val, cfg.align.dpo_beta);
            else if (key == "dpo_lr")               ok = parse_f32(val, cfg.align.dpo_lr);
            else if (key == "dpo_steps")            ok = parse_u32(val, cfg.align.dpo_steps);
            else if (key == "dpo_micro_batch_size") ok = parse_u32(val, cfg.align.dpo_micro_batch_size);
            else if (key == "dpo_grad_accum_steps") ok = parse_u32(val, cfg.align.dpo_grad_accum_steps);
            else if (key == "init_model_path")      cfg.align.init_model_path = val;
            else if (key == "ref_model_path")       cfg.align.ref_model_path = val;
            else if (key == "dataset_path")         cfg.align.dataset_path = val;
            else if (key == "output_dir")           cfg.align.output_dir = val;
            else ok = false;
        } else if (section == "infer") {
            if (key == "model_path")               cfg.infer.model_path = val;
            else if (key == "tokenizer_path")      cfg.infer.tokenizer_path = val;
            else if (key == "quant_mode")          cfg.infer.quant_mode = to_lower(val);
            else if (key == "max_batch_size")      ok = parse_u32(val, cfg.infer.max_batch_size);
            else if (key == "max_seq_len")         ok = parse_u32(val, cfg.infer.max_seq_len);
            else if (key == "kv_block_size")       ok = parse_u32(val, cfg.infer.kv_block_size);
            else if (key == "kv_num_blocks")       ok = parse_u32(val, cfg.infer.kv_num_blocks);
            else if (key == "use_cuda_graph")      ok = parse_bool(val, cfg.infer.use_cuda_graph);
            else if (key == "temperature")         ok = parse_f32(val, cfg.infer.temperature);
            else if (key == "top_k")               ok = parse_i32(val, cfg.infer.top_k);
            else if (key == "top_p")               ok = parse_f32(val, cfg.infer.top_p);
            else if (key == "min_p")               ok = parse_f32(val, cfg.infer.min_p);
            else if (key == "repetition_penalty")  ok = parse_f32(val, cfg.infer.repetition_penalty);
            else if (key == "max_new_tokens")      ok = parse_u32(val, cfg.infer.max_new_tokens);
            else if (key == "http_host")           cfg.infer.http_host = val;
            else if (key == "http_port")           ok = parse_u16(val, cfg.infer.http_port);
            else ok = false;
        } else if (section == "distill") {
            if (key == "endpoint_url")           cfg.distill.endpoint_url = val;
            else if (key == "model")             cfg.distill.model = val;
            else if (key == "api_key_file")      cfg.distill.api_key_file = val;
            else if (key == "input_path")        cfg.distill.input_path = val;
            else if (key == "output_path")       cfg.distill.output_path = val;
            else if (key == "mode")              cfg.distill.mode = to_lower(val);
            else if (key == "concurrency")       ok = parse_u32(val, cfg.distill.concurrency);
            else if (key == "max_tokens")        ok = parse_u32(val, cfg.distill.max_tokens);
            else if (key == "temperature")       ok = parse_f32(val, cfg.distill.temperature);
            else if (key == "top_p")             ok = parse_f32(val, cfg.distill.top_p);
            else if (key == "reasoning_effort")  cfg.distill.reasoning_effort = val;
            else if (key == "terse")             ok = parse_bool(val, cfg.distill.terse);
            else if (key == "strip_think_tags")  ok = parse_bool(val, cfg.distill.strip_think_tags);
            else if (key == "timeout_sec")       ok = parse_u32(val, cfg.distill.timeout_sec);
            else if (key == "max_retries")       ok = parse_u32(val, cfg.distill.max_retries);
            else if (key == "backoff_base_ms")   ok = parse_u32(val, cfg.distill.backoff_base_ms);
            else if (key == "slow_response_ms")  ok = parse_u32(val, cfg.distill.slow_response_ms);
            else if (key == "resume")            ok = parse_bool(val, cfg.distill.resume);
            else ok = false;
        } else if (section == "vram_guard") {
            if (key == "device_id")                 ok = parse_i32(val, cfg.vram_guard.device_id);
            else if (key == "max_vram_mb")          ok = parse_u64(val, cfg.vram_guard.max_vram_mb);
            else if (key == "min_system_free_mb")   ok = parse_u64(val, cfg.vram_guard.min_system_free_mb);
            else if (key == "yield_other_util_pct") ok = parse_u32(val, cfg.vram_guard.yield_other_util_pct);
            else if (key == "yield_sleep_ms")       ok = parse_u32(val, cfg.vram_guard.yield_sleep_ms);
            else if (key == "max_yield_sleep_ms")   ok = parse_u32(val, cfg.vram_guard.max_yield_sleep_ms);
            else if (key == "enable_yield")         ok = parse_bool(val, cfg.vram_guard.enable_yield);
            else if (key == "enforce_hard_cap")     ok = parse_bool(val, cfg.vram_guard.enforce_hard_cap);
            else ok = false;
        } else {
            return Status::Error(StatusCode::FORMAT_ERROR,
                path + ":" + std::to_string(line_no) + ": unknown section [" + section + "]");
        }

        if (!ok) {
            return Status::Error(StatusCode::FORMAT_ERROR,
                path + ":" + std::to_string(line_no) + ": invalid key/value [" + section + "]." + key + " = " + val);
        }
    }

    std::string err;
    if (!cfg.model.validate(&err)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "ModelConfig validation failed: " + err);
    }
    return Status::Ok();
}

Status ConfigLoader::load_files(const std::vector<std::string>& paths, FlintConfig& cfg) {
    for (const auto& p : paths) {
        Status st = load_file(p, cfg);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

std::string ConfigLoader::summary(const FlintConfig& cfg) {
    const double params_m = static_cast<double>(cfg.model.estimate_params()) / 1e6;
    const u64 global_batch_tokens = static_cast<u64>(cfg.train.micro_batch_size)
                                  * cfg.train.grad_accum_steps * cfg.train.seq_len;
    std::ostringstream oss;
    oss << "Model: " << cfg.model.name
        << " (" << params_m << "M params, L=" << cfg.model.n_layers
        << ", D=" << cfg.model.d_model
        << ", H=" << cfg.model.n_heads
        << ", KV=" << cfg.model.n_kv_heads
        << ", Hd=" << cfg.model.head_dim
        << ", FF=" << cfg.model.d_ff
        << ", V=" << cfg.model.vocab_size
        << ", Seq=" << cfg.model.max_seq_len
        << ", QK-Norm=" << (cfg.model.use_qk_norm ? "on" : "off")
        << ", Tied=" << (cfg.model.tie_embeddings ? "on" : "off") << ")\n"
        << "Train: micro_bs=" << cfg.train.micro_batch_size
        << ", grad_accum=" << cfg.train.grad_accum_steps
        << ", seq_len=" << cfg.train.seq_len
        << ", tokens/step=" << global_batch_tokens
        << ", ckpt=" << (cfg.train.activation_checkpointing ? "on" : "off")
        << " (every_k=" << cfg.train.ckpt_every_k_layers
        << ", auto=" << (cfg.train.auto_selective_ckpt ? "on" : "off") << ")"
        << ", bf16=" << (cfg.train.use_bf16 ? "on" : "off") << "\n"
        << "Infer: quant=" << cfg.infer.quant_mode
        << ", rep_penalty=" << cfg.infer.repetition_penalty
        << ", cuda_graph=" << (cfg.infer.use_cuda_graph ? "on" : "off") << "\n"
        << "Guard: device=" << cfg.vram_guard.device_id
        << ", max_vram_mb=" << cfg.vram_guard.max_vram_mb
        << " (hard_cap<=" << HARD_VRAM_LIMIT_MB << " MiB default)"
        << ", min_free_mb=" << cfg.vram_guard.min_system_free_mb
        << ", yield=" << (cfg.vram_guard.enable_yield ? "on" : "off")
        << " (util>=" << cfg.vram_guard.yield_other_util_pct << "%)";
    return oss.str();
}

} // namespace flint
