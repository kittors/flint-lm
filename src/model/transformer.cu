#include "transformer.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace flint {

namespace {

inline constexpr u64 PARAM_ELEM_ALIGN = 128ULL; // 128 * 2B = 256B, 128 * 4B = 512B

__global__ void k_fp32_to_bf16(const float* __restrict__ src,
                               bf16* __restrict__ dst,
                               u64 n) {
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

__global__ void k_bf16_to_fp32(const bf16* __restrict__ src,
                               float* __restrict__ dst,
                               u64 n) {
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

__global__ void k_bf16_add(const bf16* __restrict__ a,
                           const bf16* __restrict__ b,
                           bf16* __restrict__ out,
                           u64 n) {
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

__global__ void k_accum_scalar_loss(const float* __restrict__ chunk_loss,
                                    const i32* __restrict__ chunk_valid,
                                    float* __restrict__ total_loss,
                                    i32* __restrict__ total_valid) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *total_loss  += *chunk_loss;
        *total_valid += *chunk_valid;
    }
}

void launch_fp32_to_bf16(const float* src, bf16* dst, u64 n, cudaStream_t stream) {
    if (n == 0) return;
    constexpr u32 kThreads = 256;
    const u32 blocks = static_cast<u32>((n + kThreads - 1ULL) / kThreads);
    k_fp32_to_bf16<<<blocks, kThreads, 0, stream>>>(src, dst, n);
}

void launch_bf16_to_fp32(const bf16* src, float* dst, u64 n, cudaStream_t stream) {
    if (n == 0) return;
    constexpr u32 kThreads = 256;
    const u32 blocks = static_cast<u32>((n + kThreads - 1ULL) / kThreads);
    k_bf16_to_fp32<<<blocks, kThreads, 0, stream>>>(src, dst, n);
}

void launch_bf16_add(const bf16* a, const bf16* b, bf16* out, u64 n, cudaStream_t stream) {
    if (n == 0) return;
    constexpr u32 kThreads = 256;
    const u32 blocks = static_cast<u32>((n + kThreads - 1ULL) / kThreads);
    k_bf16_add<<<blocks, kThreads, 0, stream>>>(a, b, out, n);
}

// Row-Major Linear helpers: Y[M, N] = X[M, K] @ W[N, K]^T
inline void linear_fwd(kernels::GemmContext* ctx,
                       const bf16* X, const bf16* W, bf16* Y,
                       i32 M, i32 N, i32 K,
                       cudaStream_t stream,
                       f32 beta = 0.0f) {
    kernels::gemm_bf16(ctx, false, true, M, N, K, 1.0f, X, K, W, K, beta, Y, N, stream);
}

// dX[M, K] = alpha * dY[M, N] @ W[N, K] + beta * dX[M, K]
inline void linear_bwd_dx(kernels::GemmContext* ctx,
                          const bf16* dY, const bf16* W, bf16* dX,
                          i32 M, i32 N, i32 K,
                          cudaStream_t stream,
                          f32 beta = 0.0f) {
    kernels::gemm_bf16(ctx, false, false, M, K, N, 1.0f, dY, N, W, K, beta, dX, K, stream);
}

// dW[N, K] += dY[M, N]^T @ X[M, K] (FP32 output accumulation)
inline void linear_bwd_dw(kernels::GemmContext* ctx,
                          const bf16* dY, const bf16* X, float* dW,
                          i32 M, i32 N, i32 K,
                          cudaStream_t stream) {
    kernels::gemm_bf16_fp32_out(ctx, true, false, N, K, M, 1.0f, dY, N, X, K, 1.0f, dW, K, stream);
}

// Deterministic SplitMix64 + Box-Muller host Gaussian sampler
struct HostRng {
    u64 state;
    explicit HostRng(u64 seed) : state(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}

    u64 next_u64() {
        u64 z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double next_uniform() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    float next_normal(float stddev) {
        if (has_spare) {
            has_spare = false;
            return spare * stddev;
        }
        double u1 = std::max(next_uniform(), 1e-12);
        double u2 = next_uniform();
        double r  = std::sqrt(-2.0 * std::log(u1));
        double th = 6.28318530717958647692 * u2;
        spare     = static_cast<float>(r * std::sin(th));
        has_spare = true;
        return static_cast<float>(r * std::cos(th)) * stddev;
    }

    bool  has_spare = false;
    float spare     = 0.0f;
};

} // namespace

FlintModel::~FlintModel() {
    release();
}

std::vector<ParamTensorSpec> FlintModel::build_param_specs(const ModelConfig& cfg,
                                                           u64& out_decay_padded,
                                                           u64& out_total_padded,
                                                           u64& out_total_logical) {
    std::vector<ParamTensorSpec> specs;
    u64 cur = 0;
    u64 logical = 0;

    auto add_1d = [&](const std::string& name, u64 d0, bool decay) {
        ParamTensorSpec s;
        s.name        = name;
        s.ndim        = 1;
        s.shape[0]    = d0;
        s.elem_offset = cur;
        s.numel       = d0;
        s.decay       = decay;
        specs.push_back(std::move(s));
        cur     += align_up(d0, PARAM_ELEM_ALIGN);
        logical += d0;
    };

    auto add_2d = [&](const std::string& name, u64 d0, u64 d1, bool decay) {
        ParamTensorSpec s;
        s.name        = name;
        s.ndim        = 2;
        s.shape[0]    = d0;
        s.shape[1]    = d1;
        s.elem_offset = cur;
        s.numel       = d0 * d1;
        s.decay       = decay;
        specs.push_back(std::move(s));
        cur     += align_up(d0 * d1, PARAM_ELEM_ALIGN);
        logical += d0 * d1;
    };

    // Group 0: Decay 2D weights (embed + all layer projections)
    add_2d("embed.weight", cfg.vocab_size, cfg.d_model, true);
    for (u32 l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        add_2d(p + ".attn.wq.weight", cfg.q_dim(), cfg.d_model, true);
        add_2d(p + ".attn.wk.weight", cfg.kv_dim(), cfg.d_model, true);
        add_2d(p + ".attn.wv.weight", cfg.kv_dim(), cfg.d_model, true);
        add_2d(p + ".attn.wo.weight", cfg.d_model, cfg.q_dim(), true);
        add_2d(p + ".ffn.w_gate.weight", cfg.d_ff, cfg.d_model, true);
        add_2d(p + ".ffn.w_up.weight", cfg.d_ff, cfg.d_model, true);
        add_2d(p + ".ffn.w_down.weight", cfg.d_model, cfg.d_ff, true);
    }
    out_decay_padded = cur;

    // Group 1: No-decay 1D RMSNorm weights
    for (u32 l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        add_1d(p + ".attn_norm.weight", cfg.d_model, false);
        if (cfg.use_qk_norm) {
            add_1d(p + ".attn.q_norm.weight", cfg.head_dim, false);
            add_1d(p + ".attn.k_norm.weight", cfg.head_dim, false);
        }
        add_1d(p + ".ffn_norm.weight", cfg.d_model, false);
    }
    add_1d("final_norm.weight", cfg.d_model, false);

    out_total_padded  = cur;
    out_total_logical = logical;
    return specs;
}

u64 FlintModel::plan_vram_bytes(const ModelConfig& cfg,
                                u32 max_batch_size,
                                u32 max_seq_len,
                                bool for_training,
                                bool with_optimizer,
                                bool with_ref_weights,
                                u32 ce_chunk_tokens,
                                u64 cublas_workspace_bytes,
                                VramAllocationBreakdown* out_breakdown) {
    u64 decay_padded = 0, total_padded = 0, total_logical = 0;
    (void)build_param_specs(cfg, decay_padded, total_padded, total_logical);

    const u64 max_S  = static_cast<u64>(max_batch_size) * max_seq_len;
    const u64 q_dim  = cfg.q_dim();
    const u64 kv_dim = cfg.kv_dim();
    const u32 chunk  = std::min<u32>(ce_chunk_tokens, static_cast<u32>(std::max<u64>(1, max_S)));

    ArenaPlanner p;
    // Weights
    p.add(VramCategory::WeightsBF16, total_padded * sizeof(bf16));
    if (with_ref_weights) {
        p.add(VramCategory::WeightsBF16, total_padded * sizeof(bf16));
    }
    if (for_training) {
        p.add(VramCategory::MasterFP32, total_padded * sizeof(float));
        p.add(VramCategory::GradsFP32,  total_padded * sizeof(float));
        if (with_optimizer) {
            p.add(VramCategory::OptimizerMV, total_padded * sizeof(float));
            p.add(VramCategory::OptimizerMV, total_padded * sizeof(float));
        }
    }

    // Layer boundary activations (checkpointing saves only 1 tensor per layer)
    const u64 boundary_slots = for_training ? static_cast<u64>(cfg.n_layers) : 2ULL;
    p.add(VramCategory::Activations, boundary_slots * max_S * cfg.d_model * sizeof(bf16));
    p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // final_hidden
    p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // final_norm_out
    p.add(VramCategory::Activations, max_S * sizeof(float));              // final_rstd

    // Single-layer forward scratch
    p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // act_x_norm
    p.add(VramCategory::Activations, max_S * sizeof(float));              // act_rstd_attn
    p.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));       // act_q_raw
    p.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));      // act_k_raw
    p.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));       // act_q_rope
    p.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));      // act_k_rope
    p.add(VramCategory::Activations, max_S * cfg.n_heads * sizeof(float));    // act_q_rstd
    p.add(VramCategory::Activations, max_S * cfg.n_kv_heads * sizeof(float)); // act_k_rstd
    p.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));      // act_v
    p.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));       // act_attn_out
    p.add(VramCategory::Activations, max_S * cfg.n_heads * sizeof(float)); // act_lse
    p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // act_attn_proj
    p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // act_h_mid
    p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // act_h_norm
    p.add(VramCategory::Activations, max_S * sizeof(float));              // act_rstd_ffn
    p.add(VramCategory::Activations, max_S * cfg.d_ff * sizeof(bf16));    // act_gate
    p.add(VramCategory::Activations, max_S * cfg.d_ff * sizeof(bf16));    // act_up
    p.add(VramCategory::Activations, max_S * cfg.d_ff * sizeof(bf16));    // act_swiglu

    if (for_training) {
        p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // bwd_dx_cur
        p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // bwd_dx_mid
        p.add(VramCategory::Activations, max_S * cfg.d_model * sizeof(bf16)); // bwd_dx_tmp
        p.add(VramCategory::Activations, max_S * cfg.d_ff * sizeof(bf16));    // bwd_dgate
        p.add(VramCategory::Activations, max_S * cfg.d_ff * sizeof(bf16));    // bwd_dup
        p.add(VramCategory::Activations, max_S * cfg.d_ff * sizeof(bf16));    // bwd_dswiglu
        p.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));       // bwd_dq
        p.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));      // bwd_dk
        p.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));      // bwd_dv
        p.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));       // bwd_dq_raw
        p.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));      // bwd_dk_raw
        p.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));       // bwd_dattn_out
        p.add(VramCategory::Workspace,   2ULL * max_S * cfg.n_heads * sizeof(float)); // bwd_flash_ws
    }

    // Chunked logits + scalar buffers (2 slots each: [0]=total, [1]=chunk) + cuBLASLt workspace
    p.add(VramCategory::Workspace, static_cast<u64>(chunk) * cfg.vocab_size * sizeof(bf16));
    p.add(VramCategory::Workspace, 2ULL * sizeof(float));
    p.add(VramCategory::Workspace, 2ULL * sizeof(i32));
    p.add(VramCategory::Workspace, sizeof(float));
    p.add(VramCategory::Workspace, cublas_workspace_bytes);

    if (out_breakdown != nullptr) {
        *out_breakdown = p.breakdown();
    }
    return p.total_bytes();
}

void FlintModel::bind_weight_views(bf16* base_ptr, ModelWeightViews& out_views) const {
    out_views = ModelWeightViews{};
    out_views.config       = cfg_;
    out_views.weight_dtype = DType::BF16;
    out_views.layers.resize(cfg_.n_layers);

    std::unordered_map<std::string, const ParamTensorSpec*> map;
    map.reserve(specs_.size() * 2);
    for (const auto& s : specs_) {
        map.emplace(s.name, &s);
    }

    auto get_view = [&](const std::string& name) -> TensorView {
        auto it = map.find(name);
        if (it == map.end()) return TensorView{};
        const ParamTensorSpec& s = *it->second;
        return TensorView::make_contiguous(
            base_ptr + s.elem_offset, DType::BF16, DeviceType::CUDA,
            s.shape[0], s.shape[1], s.shape[2], s.shape[3]);
    };

    out_views.embed      = get_view("embed.weight");
    out_views.final_norm = get_view("final_norm.weight");
    for (u32 l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto& lw      = out_views.layers[l];
        lw.attn_norm  = get_view(p + ".attn_norm.weight");
        lw.wq         = get_view(p + ".attn.wq.weight");
        lw.wk         = get_view(p + ".attn.wk.weight");
        lw.wv         = get_view(p + ".attn.wv.weight");
        lw.wo         = get_view(p + ".attn.wo.weight");
        if (cfg_.use_qk_norm) {
            lw.q_norm = get_view(p + ".attn.q_norm.weight");
            lw.k_norm = get_view(p + ".attn.k_norm.weight");
        }
        lw.ffn_norm   = get_view(p + ".ffn_norm.weight");
        lw.w_gate     = get_view(p + ".ffn.w_gate.weight");
        lw.w_up       = get_view(p + ".ffn.w_up.weight");
        lw.w_down     = get_view(p + ".ffn.w_down.weight");
    }
}

void FlintModel::bind_grad_views(float* base_ptr, ModelGradViews& out_views) const {
    out_views = ModelGradViews{};
    out_views.layers.resize(cfg_.n_layers);

    std::unordered_map<std::string, const ParamTensorSpec*> map;
    map.reserve(specs_.size() * 2);
    for (const auto& s : specs_) {
        map.emplace(s.name, &s);
    }

    auto get_view = [&](const std::string& name) -> TensorView {
        auto it = map.find(name);
        if (it == map.end()) return TensorView{};
        const ParamTensorSpec& s = *it->second;
        return TensorView::make_contiguous(
            base_ptr + s.elem_offset, DType::FP32, DeviceType::CUDA,
            s.shape[0], s.shape[1], s.shape[2], s.shape[3]);
    };

    out_views.d_embed      = get_view("embed.weight");
    out_views.d_final_norm = get_view("final_norm.weight");
    for (u32 l = 0; l < cfg_.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto& lg       = out_views.layers[l];
        lg.d_attn_norm = get_view(p + ".attn_norm.weight");
        lg.d_wq        = get_view(p + ".attn.wq.weight");
        lg.d_wk        = get_view(p + ".attn.wk.weight");
        lg.d_wv        = get_view(p + ".attn.wv.weight");
        lg.d_wo        = get_view(p + ".attn.wo.weight");
        if (cfg_.use_qk_norm) {
            lg.d_q_norm = get_view(p + ".attn.q_norm.weight");
            lg.d_k_norm = get_view(p + ".attn.k_norm.weight");
        }
        lg.d_ffn_norm  = get_view(p + ".ffn_norm.weight");
        lg.d_w_gate    = get_view(p + ".ffn.w_gate.weight");
        lg.d_w_up      = get_view(p + ".ffn.w_up.weight");
        lg.d_w_down    = get_view(p + ".ffn.w_down.weight");
    }
}

Status FlintModel::init(const ModelConfig& cfg,
                        u32 max_batch_size,
                        u32 max_seq_len,
                        bool for_training,
                        bool with_optimizer,
                        bool with_ref_weights,
                        const NvmlGuard* guard,
                        u32 ce_chunk_tokens,
                        u64 cublas_workspace_bytes) {
    release();

    std::string cfg_err;
    if (!cfg.validate(&cfg_err)) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Invalid ModelConfig: " + cfg_err);
    }
    if (max_batch_size == 0 || max_seq_len == 0 || max_seq_len > cfg.max_seq_len) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Invalid max_batch_size or max_seq_len");
    }

    cfg_                    = cfg;
    max_B_                  = max_batch_size;
    max_T_                  = max_seq_len;
    for_training_           = for_training;
    with_optimizer_         = for_training && with_optimizer;
    with_ref_               = with_ref_weights;
    cublas_workspace_bytes_ = cublas_workspace_bytes;

    const u64 max_S = static_cast<u64>(max_B_) * max_T_;
    ce_chunk_tokens_ = std::min<u32>(ce_chunk_tokens, static_cast<u32>(std::max<u64>(1, max_S)));

    specs_ = build_param_specs(cfg_, num_decay_padded_, total_padded_params_, total_logical_params_);

    const u64 required_bytes = plan_vram_bytes(
        cfg_, max_B_, max_T_, for_training_, with_optimizer_, with_ref_,
        ce_chunk_tokens_, cublas_workspace_bytes_);

    Status st = arena_.init(required_bytes, guard, true);
    if (!st.ok()) {
        return st;
    }

    auto alloc_typed = [&](const std::string& name, VramCategory cat, u64 count, auto** out_ptr) -> Status {
        using ElemT = std::remove_pointer_t<std::remove_reference_t<decltype(*out_ptr)>>;
        void* raw = nullptr;
        Status s = arena_.allocate(name, cat, count * sizeof(ElemT), &raw);
        if (!s.ok()) return s;
        *out_ptr = static_cast<ElemT*>(raw);
        return Status::Ok();
    };

    // Contiguous weights / master / grads / optimizer
    if (!(st = alloc_typed("weights_bf16", VramCategory::WeightsBF16, total_padded_params_, &weights_bf16_base_)).ok()) return st;
    if (with_ref_) {
        if (!(st = alloc_typed("ref_weights_bf16", VramCategory::WeightsBF16, total_padded_params_, &ref_bf16_base_)).ok()) return st;
    }
    if (for_training_) {
        if (!(st = alloc_typed("master_fp32", VramCategory::MasterFP32, total_padded_params_, &master_fp32_base_)).ok()) return st;
        if (!(st = alloc_typed("grads_fp32",  VramCategory::GradsFP32,  total_padded_params_, &grads_fp32_base_)).ok()) return st;
        if (with_optimizer_) {
            if (!(st = alloc_typed("adamw_m", VramCategory::OptimizerMV, total_padded_params_, &opt_m_base_)).ok()) return st;
            if (!(st = alloc_typed("adamw_v", VramCategory::OptimizerMV, total_padded_params_, &opt_v_base_)).ok()) return st;
        }
    }

    bind_weight_views(weights_bf16_base_, weights_);
    if (with_ref_) {
        bind_weight_views(ref_bf16_base_, ref_weights_);
    }
    if (for_training_) {
        bind_grad_views(grads_fp32_base_, grads_);
    }

    const u64 q_dim  = cfg_.q_dim();
    const u64 kv_dim = cfg_.kv_dim();
    const u64 boundary_slots = for_training_ ? static_cast<u64>(cfg_.n_layers) : 2ULL;

    // Boundary & single-layer forward activations
    if (!(st = alloc_typed("layer_inputs",   VramCategory::Activations, boundary_slots * max_S * cfg_.d_model, &layer_inputs_)).ok()) return st;
    if (!(st = alloc_typed("final_hidden",   VramCategory::Activations, max_S * cfg_.d_model, &final_hidden_)).ok()) return st;
    if (!(st = alloc_typed("final_norm_out", VramCategory::Activations, max_S * cfg_.d_model, &final_norm_out_)).ok()) return st;
    if (!(st = alloc_typed("final_rstd",     VramCategory::Activations, max_S, &final_rstd_)).ok()) return st;

    if (!(st = alloc_typed("act_x_norm",     VramCategory::Activations, max_S * cfg_.d_model, &act_x_norm_)).ok()) return st;
    if (!(st = alloc_typed("act_rstd_attn",  VramCategory::Activations, max_S, &act_rstd_attn_)).ok()) return st;
    if (!(st = alloc_typed("act_q_raw",      VramCategory::Activations, max_S * q_dim, &act_q_raw_)).ok()) return st;
    if (!(st = alloc_typed("act_k_raw",      VramCategory::Activations, max_S * kv_dim, &act_k_raw_)).ok()) return st;
    if (!(st = alloc_typed("act_q_rope",     VramCategory::Activations, max_S * q_dim, &act_q_rope_)).ok()) return st;
    if (!(st = alloc_typed("act_k_rope",     VramCategory::Activations, max_S * kv_dim, &act_k_rope_)).ok()) return st;
    if (!(st = alloc_typed("act_q_rstd",     VramCategory::Activations, max_S * cfg_.n_heads, &act_q_rstd_)).ok()) return st;
    if (!(st = alloc_typed("act_k_rstd",     VramCategory::Activations, max_S * cfg_.n_kv_heads, &act_k_rstd_)).ok()) return st;
    if (!(st = alloc_typed("act_v",          VramCategory::Activations, max_S * kv_dim, &act_v_)).ok()) return st;
    if (!(st = alloc_typed("act_attn_out",   VramCategory::Activations, max_S * q_dim, &act_attn_out_)).ok()) return st;
    if (!(st = alloc_typed("act_lse",        VramCategory::Activations, max_S * cfg_.n_heads, &act_lse_)).ok()) return st;
    if (!(st = alloc_typed("act_attn_proj",  VramCategory::Activations, max_S * cfg_.d_model, &act_attn_proj_)).ok()) return st;
    if (!(st = alloc_typed("act_h_mid",      VramCategory::Activations, max_S * cfg_.d_model, &act_h_mid_)).ok()) return st;
    if (!(st = alloc_typed("act_h_norm",     VramCategory::Activations, max_S * cfg_.d_model, &act_h_norm_)).ok()) return st;
    if (!(st = alloc_typed("act_rstd_ffn",   VramCategory::Activations, max_S, &act_rstd_ffn_)).ok()) return st;
    if (!(st = alloc_typed("act_gate",       VramCategory::Activations, max_S * cfg_.d_ff, &act_gate_)).ok()) return st;
    if (!(st = alloc_typed("act_up",         VramCategory::Activations, max_S * cfg_.d_ff, &act_up_)).ok()) return st;
    if (!(st = alloc_typed("act_swiglu",     VramCategory::Activations, max_S * cfg_.d_ff, &act_swiglu_)).ok()) return st;

    if (for_training_) {
        if (!(st = alloc_typed("bwd_dx_cur",    VramCategory::Activations, max_S * cfg_.d_model, &bwd_dx_cur_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dx_mid",    VramCategory::Activations, max_S * cfg_.d_model, &bwd_dx_mid_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dx_tmp",    VramCategory::Activations, max_S * cfg_.d_model, &bwd_dx_tmp_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dgate",     VramCategory::Activations, max_S * cfg_.d_ff, &bwd_dgate_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dup",       VramCategory::Activations, max_S * cfg_.d_ff, &bwd_dup_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dswiglu",   VramCategory::Activations, max_S * cfg_.d_ff, &bwd_dswiglu_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dq",        VramCategory::Activations, max_S * q_dim, &bwd_dq_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dk",        VramCategory::Activations, max_S * kv_dim, &bwd_dk_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dv",        VramCategory::Activations, max_S * kv_dim, &bwd_dv_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dq_raw",    VramCategory::Activations, max_S * q_dim, &bwd_dq_raw_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dk_raw",    VramCategory::Activations, max_S * kv_dim, &bwd_dk_raw_)).ok()) return st;
        if (!(st = alloc_typed("bwd_dattn_out", VramCategory::Activations, max_S * q_dim, &bwd_dattn_out_)).ok()) return st;
        if (!(st = alloc_typed("bwd_flash_ws",  VramCategory::Workspace,   2ULL * max_S * cfg_.n_heads, &bwd_flash_ws_)).ok()) return st;
    }

    if (!(st = alloc_typed("ce_logits",       VramCategory::Workspace, static_cast<u64>(ce_chunk_tokens_) * cfg_.vocab_size, &ce_logits_)).ok()) return st;
    if (!(st = alloc_typed("d_loss_sum",      VramCategory::Workspace, 2, &d_loss_sum_)).ok()) return st;
    if (!(st = alloc_typed("d_valid_count",   VramCategory::Workspace, 2, &d_valid_count_)).ok()) return st;
    if (!(st = alloc_typed("d_grad_norm_sq",  VramCategory::Workspace, 1, &d_grad_norm_sq_)).ok()) return st;
    if (!(st = arena_.allocate("cublas_ws",   VramCategory::Workspace, cublas_workspace_bytes_, &cublas_workspace_)).ok()) return st;

    gemm_ctx_ = kernels::gemm_context_create(cublas_workspace_, static_cast<std::size_t>(cublas_workspace_bytes_));
    if (gemm_ctx_ == nullptr) {
        release();
        return Status::Error(StatusCode::CUDA_ERROR, "Failed to create cuBLASLt GemmContext");
    }

    return Status::Ok();
}

void FlintModel::release() {
    if (gemm_ctx_ != nullptr) {
        kernels::gemm_context_destroy(gemm_ctx_);
        gemm_ctx_ = nullptr;
    }
    arena_.release();
    weights_bf16_base_ = nullptr;
    ref_bf16_base_     = nullptr;
    master_fp32_base_  = nullptr;
    grads_fp32_base_   = nullptr;
    opt_m_base_        = nullptr;
    opt_v_base_        = nullptr;
    cublas_workspace_  = nullptr;
    specs_.clear();
}

Status FlintModel::init_weights_random(u64 seed, cudaStream_t stream) {
    if (weights_bf16_base_ == nullptr) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "FlintModel not initialized");
    }
    std::vector<float> host_master(static_cast<std::size_t>(total_padded_params_), 0.0f);
    HostRng rng(seed);
    const float base_std = 0.02f;
    const float res_std  = base_std / std::sqrt(2.0f * static_cast<float>(cfg_.n_layers));

    for (const auto& s : specs_) {
        float* dst = host_master.data() + s.elem_offset;
        if (!s.decay) {
            // RMSNorm weights initialized to 1.0
            std::fill(dst, dst + s.numel, 1.0f);
        } else {
            const bool is_residual_proj =
                (s.name.find(".attn.wo.weight") != std::string::npos) ||
                (s.name.find(".ffn.w_down.weight") != std::string::npos);
            const float std_val = is_residual_proj ? res_std : base_std;
            for (u64 i = 0; i < s.numel; ++i) {
                dst[i] = rng.next_normal(std_val);
            }
        }
    }

    if (master_fp32_base_ != nullptr) {
        FLINT_CUDA_CHECK(cudaMemcpyAsync(
            master_fp32_base_, host_master.data(),
            static_cast<std::size_t>(total_padded_params_) * sizeof(float),
            cudaMemcpyHostToDevice, stream));
        sync_bf16_from_master(stream);
    } else {
        std::vector<bf16> host_bf16(static_cast<std::size_t>(total_padded_params_));
        for (u64 i = 0; i < total_padded_params_; ++i) {
            host_bf16[i] = float_to_bf16(host_master[i]);
        }
        FLINT_CUDA_CHECK(cudaMemcpyAsync(
            weights_bf16_base_, host_bf16.data(),
            static_cast<std::size_t>(total_padded_params_) * sizeof(bf16),
            cudaMemcpyHostToDevice, stream));
    }

    if (with_ref_) {
        snapshot_weights_to_ref(stream);
    }
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::Ok();
}

void FlintModel::sync_bf16_from_master(cudaStream_t stream) {
    if (master_fp32_base_ && weights_bf16_base_) {
        launch_fp32_to_bf16(master_fp32_base_, weights_bf16_base_, total_padded_params_, stream);
    }
}

void FlintModel::sync_master_from_bf16(cudaStream_t stream) {
    if (master_fp32_base_ && weights_bf16_base_) {
        launch_bf16_to_fp32(weights_bf16_base_, master_fp32_base_, total_padded_params_, stream);
    }
}

void FlintModel::snapshot_weights_to_ref(cudaStream_t stream) {
    if (ref_bf16_base_ && weights_bf16_base_) {
        FLINT_CUDA_CHECK(cudaMemcpyAsync(
            ref_bf16_base_, weights_bf16_base_,
            static_cast<std::size_t>(total_padded_params_) * sizeof(bf16),
            cudaMemcpyDeviceToDevice, stream));
    }
}

void FlintModel::zero_grads(cudaStream_t stream) {
    if (grads_fp32_base_) {
        FLINT_CUDA_CHECK(cudaMemsetAsync(
            grads_fp32_base_, 0,
            static_cast<std::size_t>(total_padded_params_) * sizeof(float), stream));
    }
}

void FlintModel::zero_optimizer(cudaStream_t stream) {
    if (opt_m_base_) {
        FLINT_CUDA_CHECK(cudaMemsetAsync(
            opt_m_base_, 0, static_cast<std::size_t>(total_padded_params_) * sizeof(float), stream));
    }
    if (opt_v_base_) {
        FLINT_CUDA_CHECK(cudaMemsetAsync(
            opt_v_base_, 0, static_cast<std::size_t>(total_padded_params_) * sizeof(float), stream));
    }
}

void FlintModel::layer_forward_impl(u32 layer_idx,
                                    const ModelWeightViews& w,
                                    const bf16* x_in,
                                    bf16* x_out,
                                    u32 B,
                                    u32 T,
                                    bool save_for_bwd,
                                    const i32* d_pos_ids,
                                    cudaStream_t stream) {
    const auto& lw     = w.layers[layer_idx];
    const i32 S        = static_cast<i32>(B * T);
    const i32 D        = static_cast<i32>(cfg_.d_model);
    const i32 q_dim    = static_cast<i32>(cfg_.q_dim());
    const i32 kv_dim   = static_cast<i32>(cfg_.kv_dim());
    const i32 d_ff     = static_cast<i32>(cfg_.d_ff);
    const i32 n_heads  = static_cast<i32>(cfg_.n_heads);
    const i32 n_kv     = static_cast<i32>(cfg_.n_kv_heads);
    const i32 hd       = static_cast<i32>(cfg_.head_dim);
    const f32 eps      = cfg_.rms_norm_eps;
    const f32 scale    = 1.0f / std::sqrt(static_cast<f32>(hd));

    // 1. Pre-Attention RMSNorm
    kernels::rmsnorm_forward(
        x_in, lw.attn_norm.as<bf16>(), act_x_norm_,
        save_for_bwd ? act_rstd_attn_ : nullptr,
        S, D, eps, stream);

    // 2. Q, K, V projections
    linear_fwd(gemm_ctx_, act_x_norm_, lw.wq.as<bf16>(), act_q_raw_, S, q_dim, D, stream);
    linear_fwd(gemm_ctx_, act_x_norm_, lw.wk.as<bf16>(), act_k_raw_, S, kv_dim, D, stream);
    linear_fwd(gemm_ctx_, act_x_norm_, lw.wv.as<bf16>(), act_v_,     S, kv_dim, D, stream);

    // 3. Per-head QK-Norm (writes to act_q_rope_/act_k_rope_, keeping act_q_raw_/act_k_raw_ intact for backward)
    bf16* q_for_rope = act_q_rope_;
    bf16* k_for_rope = act_k_rope_;
    if (cfg_.use_qk_norm) {
        kernels::rmsnorm_forward(
            act_q_raw_, lw.q_norm.as<bf16>(), q_for_rope,
            save_for_bwd ? act_q_rstd_ : nullptr,
            S * n_heads, hd, eps, stream);
        kernels::rmsnorm_forward(
            act_k_raw_, lw.k_norm.as<bf16>(), k_for_rope,
            save_for_bwd ? act_k_rstd_ : nullptr,
            S * n_kv, hd, eps, stream);
    } else {
        FLINT_CUDA_CHECK(cudaMemcpyAsync(q_for_rope, act_q_raw_, static_cast<std::size_t>(S) * q_dim * sizeof(bf16),
                                         cudaMemcpyDeviceToDevice, stream));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(k_for_rope, act_k_raw_, static_cast<std::size_t>(S) * kv_dim * sizeof(bf16),
                                         cudaMemcpyDeviceToDevice, stream));
    }

    // 4. In-place NeoX RoPE
    kernels::rope_forward(
        q_for_rope, k_for_rope, d_pos_ids,
        static_cast<i32>(B), static_cast<i32>(T),
        n_heads, n_kv, hd, cfg_.rope_theta, stream);

    // 5. FlashAttention-2 (Causal + GQA)
    kernels::flash_attn_forward(
        q_for_rope, k_for_rope, act_v_, act_attn_out_,
        save_for_bwd ? act_lse_ : nullptr,
        static_cast<i32>(B), static_cast<i32>(T),
        n_heads, n_kv, hd, scale, true, stream);

    // 6. Output projection
    linear_fwd(gemm_ctx_, act_attn_out_, lw.wo.as<bf16>(), act_attn_proj_, S, D, q_dim, stream);

    // 7. Fused Residual Add + Pre-FFN RMSNorm
    kernels::fused_residual_rmsnorm_forward(
        x_in, act_attn_proj_, lw.ffn_norm.as<bf16>(),
        act_h_mid_, act_h_norm_,
        save_for_bwd ? act_rstd_ffn_ : nullptr,
        S, D, eps, stream);

    // 8. SwiGLU FFN
    linear_fwd(gemm_ctx_, act_h_norm_, lw.w_gate.as<bf16>(), act_gate_, S, d_ff, D, stream);
    linear_fwd(gemm_ctx_, act_h_norm_, lw.w_up.as<bf16>(),   act_up_,   S, d_ff, D, stream);
    kernels::swiglu_forward(act_gate_, act_up_, act_swiglu_, static_cast<i64>(S) * d_ff, stream);
    linear_fwd(gemm_ctx_, act_swiglu_, lw.w_down.as<bf16>(), act_attn_proj_, S, D, d_ff, stream);

    // 9. Second Residual Add: x_out = h_mid + ffn_proj
    launch_bf16_add(act_h_mid_, act_attn_proj_, x_out, static_cast<u64>(S) * D, stream);
}

void FlintModel::forward_hidden(const i32* d_input_ids,
                                u32 B,
                                u32 T,
                                bool save_layer_inputs,
                                bool use_ref_weights,
                                const i32* d_pos_ids,
                                cudaStream_t stream) {
    const ModelWeightViews& w = use_ref_weights ? ref_weights_ : weights_;
    const u64 S               = static_cast<u64>(B) * T;
    const u64 layer_stride    = S * cfg_.d_model;

    // Embedding lookup into layer_inputs_[0]
    kernels::embedding_forward(
        d_input_ids, w.embed.as<bf16>(), layer_inputs_,
        static_cast<i32>(S), static_cast<i32>(cfg_.d_model),
        static_cast<i32>(cfg_.vocab_size), stream);

    for (u32 l = 0; l < cfg_.n_layers; ++l) {
        const bf16* x_in = nullptr;
        bf16* x_out      = nullptr;
        if (save_layer_inputs) {
            x_in  = layer_inputs_ + static_cast<u64>(l) * layer_stride;
            x_out = (l + 1 < cfg_.n_layers)
                  ? (layer_inputs_ + static_cast<u64>(l + 1) * layer_stride)
                  : final_hidden_;
        } else {
            // Ping-pong 2 buffers when not saving checkpoints
            x_in  = layer_inputs_ + static_cast<u64>(l & 1U) * layer_stride;
            x_out = (l + 1 < cfg_.n_layers)
                  ? (layer_inputs_ + static_cast<u64>((l + 1U) & 1U) * layer_stride)
                  : final_hidden_;
        }
        layer_forward_impl(l, w, x_in, x_out, B, T, false, d_pos_ids, stream);
    }

    // Final RMSNorm
    kernels::rmsnorm_forward(
        final_hidden_, w.final_norm.as<bf16>(), final_norm_out_,
        save_layer_inputs ? final_rstd_ : nullptr,
        static_cast<i32>(S), static_cast<i32>(cfg_.d_model),
        cfg_.rms_norm_eps, stream);
}

void FlintModel::compute_chunked_ce(const i32* d_target_ids,
                                    u32 B,
                                    u32 T,
                                    f32 grad_scale,
                                    bool do_backward,
                                    bool use_ref_weights,
                                    f32* out_loss_sum_host,
                                    i32* out_valid_count_host,
                                    f32* d_token_losses,
                                    const f32* d_token_grad_scales,
                                    cudaStream_t stream) {
    const ModelWeightViews& w = use_ref_weights ? ref_weights_ : weights_;
    const u32 S = B * T;
    const i32 D = static_cast<i32>(cfg_.d_model);
    const i32 V = static_cast<i32>(cfg_.vocab_size);

    FLINT_CUDA_CHECK(cudaMemsetAsync(d_loss_sum_, 0, 2 * sizeof(float), stream));
    FLINT_CUDA_CHECK(cudaMemsetAsync(d_valid_count_, 0, 2 * sizeof(i32), stream));

    for (u32 off = 0; off < S; off += ce_chunk_tokens_) {
        const u32 cur = std::min<u32>(ce_chunk_tokens_, S - off);
        const bf16* h_chunk = final_norm_out_ + static_cast<u64>(off) * D;
        const i32*  t_chunk = d_target_ids + off;
        float* tl_chunk     = d_token_losses ? (d_token_losses + off) : nullptr;
        const float* ts_chunk = d_token_grad_scales ? (d_token_grad_scales + off) : nullptr;

        // logits[cur, V] = h_chunk[cur, D] @ embed[V, D]^T
        linear_fwd(gemm_ctx_, h_chunk, w.embed.as<bf16>(), ce_logits_, static_cast<i32>(cur), V, D, stream);

        // In-place fused cross-entropy forward & backward (writes per-chunk loss/count into slot [1])
        kernels::fused_cross_entropy_fwd_bwd(
            ce_logits_, t_chunk,
            do_backward ? ce_logits_ : nullptr,
            tl_chunk, d_loss_sum_ + 1, d_valid_count_ + 1,
            static_cast<i32>(cur), V, special_tokens::IGNORE_INDEX,
            grad_scale, false, stream, ts_chunk);
        k_accum_scalar_loss<<<1, 1, 0, stream>>>(d_loss_sum_ + 1, d_valid_count_ + 1, d_loss_sum_, d_valid_count_);

        if (do_backward) {
            bf16* dh_chunk = bwd_dx_cur_ + static_cast<u64>(off) * D;
            // d_final_norm_out[cur, D] = dlogits[cur, V] @ embed[V, D]
            linear_bwd_dx(gemm_ctx_, ce_logits_, w.embed.as<bf16>(), dh_chunk, static_cast<i32>(cur), V, D, stream, 0.0f);
            // d_embed[V, D] += dlogits[cur, V]^T @ h_chunk[cur, D]
            linear_bwd_dw(gemm_ctx_, ce_logits_, h_chunk, grads_.d_embed.as<float>(), static_cast<i32>(cur), V, D, stream);
        }
    }

    if (out_loss_sum_host != nullptr || out_valid_count_host != nullptr) {
        float h_loss = 0.0f;
        i32   h_cnt  = 0;
        FLINT_CUDA_CHECK(cudaMemcpyAsync(&h_loss, d_loss_sum_, sizeof(float), cudaMemcpyDeviceToHost, stream));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(&h_cnt, d_valid_count_, sizeof(i32), cudaMemcpyDeviceToHost, stream));
        FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (out_loss_sum_host)    *out_loss_sum_host = h_loss;
        if (out_valid_count_host) *out_valid_count_host = h_cnt;
    }
}

void FlintModel::backward_from_hidden(const i32* d_input_ids,
                                      u32 B,
                                      u32 T,
                                      const i32* d_pos_ids,
                                      cudaStream_t stream) {
    const i32 S       = static_cast<i32>(B * T);
    const i32 D       = static_cast<i32>(cfg_.d_model);
    const i32 q_dim   = static_cast<i32>(cfg_.q_dim());
    const i32 kv_dim  = static_cast<i32>(cfg_.kv_dim());
    const i32 d_ff    = static_cast<i32>(cfg_.d_ff);
    const i32 n_heads = static_cast<i32>(cfg_.n_heads);
    const i32 n_kv    = static_cast<i32>(cfg_.n_kv_heads);
    const i32 hd      = static_cast<i32>(cfg_.head_dim);
    const f32 scale   = 1.0f / std::sqrt(static_cast<f32>(hd));
    const u64 layer_stride = static_cast<u64>(S) * D;

    // 1. Final RMSNorm backward: bwd_dx_cur_ (d_final_norm_out) -> bwd_dx_tmp_ (d_final_hidden)
    kernels::rmsnorm_backward(
        bwd_dx_cur_, final_hidden_, weights_.final_norm.as<bf16>(), final_rstd_,
        bwd_dx_tmp_, grads_.d_final_norm.as<float>(), S, D, stream);
    std::swap(bwd_dx_cur_, bwd_dx_tmp_);

    // 2. Reverse through layers with single-layer activation recomputation
    for (i32 l = static_cast<i32>(cfg_.n_layers) - 1; l >= 0; --l) {
        const u32 lu     = static_cast<u32>(l);
        const auto& lw   = weights_.layers[lu];
        auto& lg         = grads_.layers[lu];
        const bf16* x_in = layer_inputs_ + static_cast<u64>(lu) * layer_stride;

        // Recompute layer forward activations into single-layer scratch (write x_out to bwd_dx_tmp_ as unused sink)
        layer_forward_impl(lu, weights_, x_in, bwd_dx_tmp_, B, T, true, d_pos_ids, stream);

        // --- FFN Backward ---
        // d_ffn_proj == bwd_dx_cur_
        linear_bwd_dw(gemm_ctx_, bwd_dx_cur_, act_swiglu_, lg.d_w_down.as<float>(), S, D, d_ff, stream);
        linear_bwd_dx(gemm_ctx_, bwd_dx_cur_, lw.w_down.as<bf16>(), bwd_dswiglu_, S, D, d_ff, stream, 0.0f);

        kernels::swiglu_backward(
            bwd_dswiglu_, act_gate_, act_up_, bwd_dgate_, bwd_dup_,
            static_cast<i64>(S) * d_ff, stream);

        linear_bwd_dw(gemm_ctx_, bwd_dgate_, act_h_norm_, lg.d_w_gate.as<float>(), S, d_ff, D, stream);
        linear_bwd_dw(gemm_ctx_, bwd_dup_,   act_h_norm_, lg.d_w_up.as<float>(),   S, d_ff, D, stream);

        // d_h_norm = d_gate @ w_gate + d_up @ w_up -> stored in bwd_dx_tmp_
        linear_bwd_dx(gemm_ctx_, bwd_dgate_, lw.w_gate.as<bf16>(), bwd_dx_tmp_, S, d_ff, D, stream, 0.0f);
        linear_bwd_dx(gemm_ctx_, bwd_dup_,   lw.w_up.as<bf16>(),   bwd_dx_tmp_, S, d_ff, D, stream, 1.0f);

        // --- Fused Residual + Pre-FFN RMSNorm Backward ---
        // d_x_mid = bwd_dx_cur_ (from FFN residual) + d_norm_dx(bwd_dx_tmp_) -> bwd_dx_mid_
        // With ddelta == nullptr, bwd_dx_mid_ serves as both d_attn_proj and residual grad to x_in.
        kernels::fused_residual_rmsnorm_backward(
            bwd_dx_tmp_, bwd_dx_cur_, act_h_mid_, lw.ffn_norm.as<bf16>(), act_rstd_ffn_,
            bwd_dx_mid_, nullptr, lg.d_ffn_norm.as<float>(), S, D, stream);

        // --- Attention Backward ---
        linear_bwd_dw(gemm_ctx_, bwd_dx_mid_, act_attn_out_, lg.d_wo.as<float>(), S, D, q_dim, stream);
        linear_bwd_dx(gemm_ctx_, bwd_dx_mid_, lw.wo.as<bf16>(), bwd_dattn_out_, S, D, q_dim, stream, 0.0f);

        // Zero dk, dv before FlashAttention-2 backward (GQA accumulation safety)
        FLINT_CUDA_CHECK(cudaMemsetAsync(bwd_dk_, 0, static_cast<std::size_t>(S) * kv_dim * sizeof(bf16), stream));
        FLINT_CUDA_CHECK(cudaMemsetAsync(bwd_dv_, 0, static_cast<std::size_t>(S) * kv_dim * sizeof(bf16), stream));

        kernels::flash_attn_backward(
            act_q_rope_, act_k_rope_, act_v_, act_attn_out_, bwd_dattn_out_, act_lse_,
            bwd_dq_, bwd_dk_, bwd_dv_, bwd_flash_ws_,
            static_cast<i32>(B), static_cast<i32>(T),
            n_heads, n_kv, hd, scale, true, stream);

        // Inverse RoPE in-place on dq, dk
        kernels::rope_backward(
            bwd_dq_, bwd_dk_, d_pos_ids,
            static_cast<i32>(B), static_cast<i32>(T),
            n_heads, n_kv, hd, cfg_.rope_theta, stream);

        const bf16* dq_proj = bwd_dq_;
        const bf16* dk_proj = bwd_dk_;
        if (cfg_.use_qk_norm) {
            kernels::rmsnorm_backward(
                bwd_dq_, act_q_raw_, lw.q_norm.as<bf16>(), act_q_rstd_,
                bwd_dq_raw_, lg.d_q_norm.as<float>(), S * n_heads, hd, stream);
            kernels::rmsnorm_backward(
                bwd_dk_, act_k_raw_, lw.k_norm.as<bf16>(), act_k_rstd_,
                bwd_dk_raw_, lg.d_k_norm.as<float>(), S * n_kv, hd, stream);
            dq_proj = bwd_dq_raw_;
            dk_proj = bwd_dk_raw_;
        }

        linear_bwd_dw(gemm_ctx_, dq_proj, act_x_norm_, lg.d_wq.as<float>(), S, q_dim,  D, stream);
        linear_bwd_dw(gemm_ctx_, dk_proj, act_x_norm_, lg.d_wk.as<float>(), S, kv_dim, D, stream);
        linear_bwd_dw(gemm_ctx_, bwd_dv_, act_x_norm_, lg.d_wv.as<float>(), S, kv_dim, D, stream);

        // d_x_norm = dq_proj @ wq + dk_proj @ wk + dv @ wv -> bwd_dx_tmp_
        linear_bwd_dx(gemm_ctx_, dq_proj, lw.wq.as<bf16>(), bwd_dx_tmp_, S, q_dim,  D, stream, 0.0f);
        linear_bwd_dx(gemm_ctx_, dk_proj, lw.wk.as<bf16>(), bwd_dx_tmp_, S, kv_dim, D, stream, 1.0f);
        linear_bwd_dx(gemm_ctx_, bwd_dv_, lw.wv.as<bf16>(), bwd_dx_tmp_, S, kv_dim, D, stream, 1.0f);

        // Pre-Attention RMSNorm backward -> bwd_dx_cur_
        kernels::rmsnorm_backward(
            bwd_dx_tmp_, x_in, lw.attn_norm.as<bf16>(), act_rstd_attn_,
            bwd_dx_cur_, lg.d_attn_norm.as<float>(), S, D, stream);

        // Combine residual gradient: d_x_in = d_x_mid + d_x_from_norm
        launch_bf16_add(bwd_dx_mid_, bwd_dx_cur_, bwd_dx_cur_, static_cast<u64>(S) * D, stream);
    }

    // 3. Embedding backward (accumulates into tied d_embed)
    kernels::embedding_backward(
        d_input_ids, bwd_dx_cur_, grads_.d_embed.as<float>(),
        S, D, static_cast<i32>(cfg_.vocab_size), stream);
}

void FlintModel::forward_backward(const i32* d_input_ids,
                                  const i32* d_target_ids,
                                  u32 B,
                                  u32 T,
                                  f32 grad_scale,
                                  bool do_backward,
                                  f32* out_loss_sum_host,
                                  i32* out_valid_count_host,
                                  f32* d_token_losses,
                                  const f32* d_token_grad_scales,
                                  const i32* d_pos_ids,
                                  cudaStream_t stream) {
    forward_hidden(d_input_ids, B, T, do_backward, false, d_pos_ids, stream);
    compute_chunked_ce(d_target_ids, B, T, grad_scale, do_backward, false,
                       out_loss_sum_host, out_valid_count_host,
                       d_token_losses, d_token_grad_scales, stream);
    if (do_backward) {
        backward_from_hidden(d_input_ids, B, T, d_pos_ids, stream);
    }
}

Status FlintModel::forward_logits_host(const i32* d_input_ids,
                                       u32 B,
                                       u32 T,
                                       std::vector<f32>& out_logits_fp32,
                                       bool use_ref_weights,
                                       cudaStream_t stream) {
    const u32 S = B * T;
    if (S == 0 || S > max_B_ * max_T_) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "forward_logits_host: B*T out of range");
    }
    forward_hidden(d_input_ids, B, T, false, use_ref_weights, nullptr, stream);

    const ModelWeightViews& w = use_ref_weights ? ref_weights_ : weights_;
    const i32 D = static_cast<i32>(cfg_.d_model);
    const i32 V = static_cast<i32>(cfg_.vocab_size);
    out_logits_fp32.resize(static_cast<std::size_t>(S) * V);
    std::vector<bf16> chunk_bf16(static_cast<std::size_t>(ce_chunk_tokens_) * V);

    for (u32 off = 0; off < S; off += ce_chunk_tokens_) {
        const u32 cur = std::min<u32>(ce_chunk_tokens_, S - off);
        const bf16* h_chunk = final_norm_out_ + static_cast<u64>(off) * D;
        linear_fwd(gemm_ctx_, h_chunk, w.embed.as<bf16>(), ce_logits_, static_cast<i32>(cur), V, D, stream);
        FLINT_CUDA_CHECK(cudaMemcpyAsync(
            chunk_bf16.data(), ce_logits_,
            static_cast<std::size_t>(cur) * V * sizeof(bf16),
            cudaMemcpyDeviceToHost, stream));
        FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < static_cast<std::size_t>(cur) * V; ++i) {
            out_logits_fp32[static_cast<std::size_t>(off) * V + i] = bf16_to_float(chunk_bf16[i]);
        }
    }
    return Status::Ok();
}

void FlintModel::optimizer_step(f32 lr,
                                f32 beta1,
                                f32 beta2,
                                f32 eps,
                                f32 weight_decay,
                                f32 max_grad_norm,
                                u32 step,
                                f32* out_grad_norm,
                                cudaStream_t stream) {
    FLINT_CUDA_CHECK(cudaMemsetAsync(d_grad_norm_sq_, 0, sizeof(float), stream));
    kernels::grad_norm_sq_accumulate(grads_fp32_base_, static_cast<i64>(total_padded_params_), d_grad_norm_sq_, stream);

    // Group 0: 2D matrices with decoupled weight decay
    kernels::adamw_step_fused(
        weights_bf16_base_, master_fp32_base_, grads_fp32_base_, opt_m_base_, opt_v_base_,
        static_cast<i64>(num_decay_padded_),
        lr, beta1, beta2, eps, weight_decay, static_cast<i32>(step),
        d_grad_norm_sq_, max_grad_norm, stream);

    // Group 1: 1D RMSNorm weights without weight decay
    const u64 nodecay_count = total_padded_params_ - num_decay_padded_;
    if (nodecay_count > 0) {
        kernels::adamw_step_fused(
            weights_bf16_base_ + num_decay_padded_,
            master_fp32_base_  + num_decay_padded_,
            grads_fp32_base_   + num_decay_padded_,
            opt_m_base_        + num_decay_padded_,
            opt_v_base_        + num_decay_padded_,
            static_cast<i64>(nodecay_count),
            lr, beta1, beta2, eps, 0.0f, static_cast<i32>(step),
            d_grad_norm_sq_, max_grad_norm, stream);
    }

    if (out_grad_norm != nullptr) {
        float norm_sq = 0.0f;
        FLINT_CUDA_CHECK(cudaMemcpyAsync(&norm_sq, d_grad_norm_sq_, sizeof(float), cudaMemcpyDeviceToHost, stream));
        FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        *out_grad_norm = std::sqrt(std::max(0.0f, norm_sq));
    }
}

Status FlintModel::save_flint(const std::string& path, cudaStream_t stream) const {
    if (weights_bf16_base_ == nullptr) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "FlintModel not initialized");
    }

    std::vector<bf16> host_weights(static_cast<std::size_t>(total_padded_params_));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(
        host_weights.data(), weights_bf16_base_,
        static_cast<std::size_t>(total_padded_params_) * sizeof(bf16),
        cudaMemcpyDeviceToHost, stream));
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));

    FlintHeader hdr = make_flint_header(cfg_, DType::BF16, 0, static_cast<u32>(specs_.size()));
    std::vector<FlintTensorEntry> entries(specs_.size());

    u64 rel_off = 0;
    for (std::size_t i = 0; i < specs_.size(); ++i) {
        const auto& s = specs_[i];
        auto& e       = entries[i];
        std::memset(&e, 0, sizeof(e));
        std::snprintf(e.name, sizeof(e.name), "%s", s.name.c_str());
        e.dtype            = static_cast<u32>(DType::BF16);
        e.ndim             = s.ndim;
        for (u32 d = 0; d < 4; ++d) e.shape[d] = s.shape[d];
        e.byte_offset      = rel_off;
        e.byte_size        = s.numel * sizeof(bf16);
        e.quant_group_size = 0;
        rel_off            = align_up(rel_off + e.byte_size, TENSOR_ALIGNMENT);
    }
    hdr.total_file_bytes = hdr.data_offset + rel_off;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open .flint for writing: " + path);
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(entries.data()),
              static_cast<std::streamsize>(entries.size() * sizeof(FlintTensorEntry)));

    const u64 table_end = sizeof(FlintHeader) + entries.size() * sizeof(FlintTensorEntry);
    const std::vector<char> zeros(TENSOR_ALIGNMENT, 0);
    if (hdr.data_offset > table_end) {
        ofs.write(zeros.data(), static_cast<std::streamsize>(hdr.data_offset - table_end));
    }

    for (std::size_t i = 0; i < specs_.size(); ++i) {
        const auto& s = specs_[i];
        const auto& e = entries[i];
        const bf16* ptr = host_weights.data() + s.elem_offset;
        ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(e.byte_size));
        const u64 pad = align_up(e.byte_size, TENSOR_ALIGNMENT) - e.byte_size;
        if (pad > 0) {
            ofs.write(zeros.data(), static_cast<std::streamsize>(pad));
        }
    }

    if (!ofs) {
        return Status::Error(StatusCode::IO_ERROR, "Write failed for .flint: " + path);
    }
    return Status::Ok();
}

Status FlintModel::load_flint(const std::string& path, bool load_into_ref, cudaStream_t stream) {
    bf16* dst_base = load_into_ref ? ref_bf16_base_ : weights_bf16_base_;
    if (dst_base == nullptr) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "Target weight buffer is not initialized");
    }

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open .flint: " + path);
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(FlintHeader))) {
        ::close(fd);
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .flint file size: " + path);
    }
    const u64 file_size = static_cast<u64>(st_buf.st_size);
    void* mapped = ::mmap(nullptr, static_cast<std::size_t>(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Status::Error(StatusCode::IO_ERROR, "mmap failed for .flint: " + path);
    }

    auto unmap = [&]() { ::munmap(mapped, static_cast<std::size_t>(file_size)); };

    const auto* base_bytes = static_cast<const u8*>(mapped);
    FlintHeader hdr{};
    std::memcpy(&hdr, base_bytes, sizeof(hdr));
    Status vst = validate_flint_header(hdr, file_size);
    if (!vst.ok()) {
        unmap();
        return vst;
    }
    if (hdr.weight_dtype != static_cast<u32>(DType::BF16)) {
        unmap();
        return Status::Error(StatusCode::FORMAT_ERROR,
                             "FlintModel::load_flint expects BF16 weights (use InferenceEngine for INT8/W4A16)");
    }
    if (hdr.vocab_size != cfg_.vocab_size || hdr.d_model != cfg_.d_model ||
        hdr.n_layers != cfg_.n_layers || hdr.n_heads != cfg_.n_heads ||
        hdr.n_kv_heads != cfg_.n_kv_heads || hdr.head_dim != cfg_.head_dim ||
        hdr.d_ff != cfg_.d_ff) {
        unmap();
        return Status::Error(StatusCode::FORMAT_ERROR, ".flint architecture mismatch with ModelConfig");
    }

    std::unordered_map<std::string, const FlintTensorEntry*> file_tensors;
    const auto* entries = reinterpret_cast<const FlintTensorEntry*>(base_bytes + sizeof(FlintHeader));
    for (u32 i = 0; i < hdr.num_tensors; ++i) {
        file_tensors.emplace(std::string(entries[i].name), &entries[i]);
    }

    std::vector<bf16> host_weights(static_cast<std::size_t>(total_padded_params_));
    for (const auto& s : specs_) {
        auto it = file_tensors.find(s.name);
        if (it == file_tensors.end()) {
            unmap();
            return Status::Error(StatusCode::FORMAT_ERROR, "Missing tensor in .flint: " + s.name);
        }
        const FlintTensorEntry& e = *it->second;
        const u64 expected_bytes = s.numel * sizeof(bf16);
        if (e.byte_size != expected_bytes || hdr.data_offset + e.byte_offset + e.byte_size > file_size) {
            unmap();
            return Status::Error(StatusCode::FORMAT_ERROR, "Corrupt tensor size/offset in .flint: " + s.name);
        }
        std::memcpy(host_weights.data() + s.elem_offset,
                    base_bytes + hdr.data_offset + e.byte_offset,
                    static_cast<std::size_t>(expected_bytes));
    }
    unmap();

    FLINT_CUDA_CHECK(cudaMemcpyAsync(
        dst_base, host_weights.data(),
        static_cast<std::size_t>(total_padded_params_) * sizeof(bf16),
        cudaMemcpyHostToDevice, stream));
    if (!load_into_ref && master_fp32_base_ != nullptr) {
        sync_master_from_bf16(stream);
    }
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    return Status::Ok();
}

Status FlintModel::save_checkpoint(const std::string& path, const CheckpointMeta& meta, cudaStream_t stream) const {
    if (!master_fp32_base_ || !opt_m_base_ || !opt_v_base_) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "Checkpoint requires training model with optimizer");
    }

    const u64 vec_bytes = total_padded_params_ * sizeof(float);
    FckptHeader hdr{};
    std::memcpy(hdr.magic, FCKPT_MAGIC, 8);
    hdr.version         = FCKPT_VERSION;
    hdr.step            = meta.step;
    hdr.tokens_seen     = meta.tokens_seen;
    hdr.data_cursor     = meta.data_cursor;
    hdr.rng_seed        = meta.rng_seed;
    hdr.best_val_loss   = meta.best_val_loss;
    hdr.last_train_loss = meta.last_train_loss;
    hdr.num_params      = total_padded_params_;
    hdr.master_offset   = align_up(sizeof(FckptHeader), TENSOR_ALIGNMENT);
    hdr.opt_m_offset    = align_up(hdr.master_offset + vec_bytes, TENSOR_ALIGNMENT);
    hdr.opt_v_offset    = align_up(hdr.opt_m_offset  + vec_bytes, TENSOR_ALIGNMENT);
    hdr.vocab_size      = cfg_.vocab_size;
    hdr.d_model         = cfg_.d_model;
    hdr.n_layers        = cfg_.n_layers;
    hdr.n_heads         = cfg_.n_heads;
    hdr.n_kv_heads      = cfg_.n_kv_heads;
    hdr.head_dim        = cfg_.head_dim;
    hdr.d_ff            = cfg_.d_ff;
    hdr.max_seq_len     = cfg_.max_seq_len;

    std::vector<float> buf(static_cast<std::size_t>(total_padded_params_));
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open .fckpt for writing: " + path);
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    auto write_gpu_vec = [&](const float* dev_ptr, u64 target_offset) -> Status {
        const auto cur = static_cast<u64>(ofs.tellp());
        if (target_offset > cur) {
            std::vector<char> pad(static_cast<std::size_t>(target_offset - cur), 0);
            ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        }
        FLINT_CUDA_CHECK(cudaMemcpyAsync(buf.data(), dev_ptr, static_cast<std::size_t>(vec_bytes),
                                         cudaMemcpyDeviceToHost, stream));
        FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(vec_bytes));
        return ofs ? Status::Ok() : Status::Error(StatusCode::IO_ERROR, "Write failed for .fckpt");
    };

    Status st;
    if (!(st = write_gpu_vec(master_fp32_base_, hdr.master_offset)).ok()) return st;
    if (!(st = write_gpu_vec(opt_m_base_,       hdr.opt_m_offset)).ok())  return st;
    if (!(st = write_gpu_vec(opt_v_base_,       hdr.opt_v_offset)).ok())  return st;
    return Status::Ok();
}

Status FlintModel::load_checkpoint(const std::string& path, CheckpointMeta& out_meta, cudaStream_t stream) {
    if (!master_fp32_base_ || !opt_m_base_ || !opt_v_base_) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "load_checkpoint requires training model with optimizer");
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open .fckpt: " + path);
    }
    FckptHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, FCKPT_MAGIC, 8) != 0 || hdr.version != FCKPT_VERSION) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .fckpt header: " + path);
    }
    if (hdr.num_params != total_padded_params_ || hdr.d_model != cfg_.d_model ||
        hdr.n_layers != cfg_.n_layers || hdr.vocab_size != cfg_.vocab_size) {
        return Status::Error(StatusCode::FORMAT_ERROR, ".fckpt architecture mismatch");
    }

    const u64 vec_bytes = total_padded_params_ * sizeof(float);
    std::vector<float> buf(static_cast<std::size_t>(total_padded_params_));

    auto read_gpu_vec = [&](float* dev_ptr, u64 off) -> Status {
        ifs.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(vec_bytes));
        if (!ifs) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated .fckpt payload");
        FLINT_CUDA_CHECK(cudaMemcpyAsync(dev_ptr, buf.data(), static_cast<std::size_t>(vec_bytes),
                                         cudaMemcpyHostToDevice, stream));
        FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return Status::Ok();
    };

    Status st;
    if (!(st = read_gpu_vec(master_fp32_base_, hdr.master_offset)).ok()) return st;
    if (!(st = read_gpu_vec(opt_m_base_,       hdr.opt_m_offset)).ok())  return st;
    if (!(st = read_gpu_vec(opt_v_base_,       hdr.opt_v_offset)).ok())  return st;

    sync_bf16_from_master(stream);
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));

    out_meta.step            = hdr.step;
    out_meta.tokens_seen     = hdr.tokens_seen;
    out_meta.data_cursor     = hdr.data_cursor;
    out_meta.rng_seed        = hdr.rng_seed;
    out_meta.best_val_loss   = hdr.best_val_loss;
    out_meta.last_train_loss = hdr.last_train_loss;
    return Status::Ok();
}

} // namespace flint
