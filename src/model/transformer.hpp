#pragma once

#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/kernels.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/tensor.hpp"
#include "flint/types.hpp"
#include "memory_arena.hpp"

#include <string>
#include <vector>

namespace flint {

// Describes a single parameter tensor inside the contiguous parameter buffer.
struct ParamTensorSpec {
    std::string name;
    u32 ndim = 0;
    u64 shape[4]{0, 0, 0, 0};
    u64 elem_offset = 0; // Offset in elements (aligned to 128 elements => >=256B for BF16/FP32)
    u64 numel       = 0;
    bool decay      = true;
};

struct CheckpointMeta {
    u32 step            = 0;
    u64 tokens_seen     = 0;
    u64 data_cursor     = 0;
    u64 rng_seed        = 42;
    f32 best_val_loss   = 1e9f;
    f32 last_train_loss = 0.0f;
};

// Full-lifecycle FlintLM Transformer (Pre-RMSNorm + QK-Norm + NeoX RoPE + GQA + SwiGLU + Tied Emb)
// Used by pretraining, SFT, DPO, and evaluation with Activation Checkpointing and a single static MemoryArena.
class FlintModel {
public:
    FlintModel() = default;
    ~FlintModel();

    FlintModel(const FlintModel&) = delete;
    FlintModel& operator=(const FlintModel&) = delete;

    // Plan exact VRAM requirements before allocating GPU memory.
    static u64 plan_vram_bytes(const ModelConfig& cfg,
                               u32 max_batch_size,
                               u32 max_seq_len,
                               bool for_training,
                               bool with_optimizer,
                               bool with_ref_weights,
                               u32 ce_chunk_tokens = 1024,
                               u64 cublas_workspace_bytes = 64ULL * MiB,
                               VramAllocationBreakdown* out_breakdown = nullptr);

    // Initialize static MemoryArena, parameter views, activation checkpoint buffers, and GEMM context.
    Status init(const ModelConfig& cfg,
                u32 max_batch_size,
                u32 max_seq_len,
                bool for_training,
                bool with_optimizer,
                bool with_ref_weights,
                const NvmlGuard* guard,
                u32 ce_chunk_tokens = 1024,
                u64 cublas_workspace_bytes = 64ULL * MiB);

    void release();

    // Deterministic GPT-2/Llama-style weight initialization (N(0, 0.02), residual scaled by 1/sqrt(2*L)).
    Status init_weights_random(u64 seed, cudaStream_t stream = nullptr);

    // Synchronize BF16 weights from FP32 master weights (or copy BF16 weights to ref weights for DPO).
    void sync_bf16_from_master(cudaStream_t stream = nullptr);
    void sync_master_from_bf16(cudaStream_t stream = nullptr);
    void snapshot_weights_to_ref(cudaStream_t stream = nullptr);
    void zero_grads(cudaStream_t stream = nullptr);
    void zero_optimizer(cudaStream_t stream = nullptr);

    // Forward pass through embeddings + all layers + final RMSNorm.
    // When save_layer_inputs=true, saves layer boundary inputs for activation-checkpointed backward.
    // When use_ref_weights=true, runs with frozen DPO reference BF16 weights.
    void forward_hidden(const i32* d_input_ids,
                        u32 B,
                        u32 T,
                        bool save_layer_inputs,
                        bool use_ref_weights = false,
                        const i32* d_pos_ids = nullptr,
                        cudaStream_t stream = nullptr);

    // Chunked LM Head + Fused Cross-Entropy Loss (and optional backward to d_final_norm_out & d_embed).
    // If out_token_losses_d != nullptr, writes per-token FP32 NLL [B * T] on device.
    // If d_token_grad_scales != nullptr, scales per-token CE gradients (used for batched DPO).
    void compute_chunked_ce(const i32* d_target_ids,
                            u32 B,
                            u32 T,
                            f32 grad_scale,
                            bool do_backward,
                            bool use_ref_weights,
                            f32* out_loss_sum_host,
                            i32* out_valid_count_host,
                            f32* d_token_losses = nullptr,
                            const f32* d_token_grad_scales = nullptr,
                            cudaStream_t stream = nullptr);

    // Full layer-by-layer activation-checkpointed backward pass from d_final_norm_out down to d_embed.
    void backward_from_hidden(const i32* d_input_ids,
                              u32 B,
                              u32 T,
                              const i32* d_pos_ids = nullptr,
                              cudaStream_t stream = nullptr);

    // Convenience combined forward (+ optional backward) for Pretrain / SFT / Eval.
    void forward_backward(const i32* d_input_ids,
                          const i32* d_target_ids,
                          u32 B,
                          u32 T,
                          f32 grad_scale,
                          bool do_backward,
                          f32* out_loss_sum_host,
                          i32* out_valid_count_host,
                          f32* d_token_losses = nullptr,
                          const f32* d_token_grad_scales = nullptr,
                          const i32* d_pos_ids = nullptr,
                          cudaStream_t stream = nullptr);

    // Compute exact full logits for small verification batches (B*T <= ce_chunk_tokens) -> host FP32.
    Status forward_logits_host(const i32* d_input_ids,
                               u32 B,
                               u32 T,
                               std::vector<f32>& out_logits_fp32,
                               bool use_ref_weights = false,
                               cudaStream_t stream = nullptr);

    // Global grad norm + decoupled AdamW update (decay group + no-decay norm group).
    // Returns clipped pre-clip L2 grad norm in *out_grad_norm if non-null.
    void optimizer_step(f32 lr,
                        f32 beta1,
                        f32 beta2,
                        f32 eps,
                        f32 weight_decay,
                        f32 max_grad_norm,
                        u32 step,
                        f32* out_grad_norm = nullptr,
                        cudaStream_t stream = nullptr);

    // Serialization (.flint BF16 weights & .fckpt full FP32 resume checkpoint).
    Status save_flint(const std::string& path, cudaStream_t stream = nullptr) const;
    Status load_flint(const std::string& path, bool load_into_ref = false, cudaStream_t stream = nullptr);
    Status save_checkpoint(const std::string& path, const CheckpointMeta& meta, cudaStream_t stream = nullptr) const;
    Status load_checkpoint(const std::string& path, CheckpointMeta& out_meta, cudaStream_t stream = nullptr);

    const ModelConfig& config() const noexcept { return cfg_; }
    const MemoryArena& arena() const noexcept { return arena_; }
    const ModelWeightViews& weights() const noexcept { return weights_; }
    const ModelWeightViews& ref_weights() const noexcept { return ref_weights_; }
    const ModelGradViews& grads() const noexcept { return grads_; }

    u64 total_params() const noexcept { return total_logical_params_; }
    u64 padded_params() const noexcept { return total_padded_params_; }
    u32 max_batch_size() const noexcept { return max_B_; }
    u32 max_seq_len() const noexcept { return max_T_; }
    u32 ce_chunk_tokens() const noexcept { return ce_chunk_tokens_; }

    bf16* weights_bf16_base() noexcept { return weights_bf16_base_; }
    float* master_fp32_base() noexcept { return master_fp32_base_; }
    float* grads_fp32_base() noexcept { return grads_fp32_base_; }
    kernels::GemmContext* gemm_ctx() noexcept { return gemm_ctx_; }

    static std::vector<ParamTensorSpec> build_param_specs(const ModelConfig& cfg,
                                                          u64& out_decay_padded,
                                                          u64& out_total_padded,
                                                          u64& out_total_logical);

private:
    void bind_weight_views(bf16* base_ptr, ModelWeightViews& out_views) const;
    void bind_grad_views(float* base_ptr, ModelGradViews& out_views) const;

    void layer_forward_impl(u32 layer_idx,
                            const ModelWeightViews& w,
                            const bf16* x_in,
                            bf16* x_out,
                            u32 B,
                            u32 T,
                            bool save_for_bwd,
                            const i32* d_pos_ids,
                            cudaStream_t stream);

    ModelConfig cfg_{};
    u32 max_B_           = 0;
    u32 max_T_           = 0;
    u32 ce_chunk_tokens_ = 1024;
    bool for_training_   = false;
    bool with_optimizer_ = false;
    bool with_ref_       = false;

    std::vector<ParamTensorSpec> specs_;
    u64 num_decay_padded_     = 0;
    u64 total_padded_params_  = 0;
    u64 total_logical_params_ = 0;

    MemoryArena arena_;
    kernels::GemmContext* gemm_ctx_ = nullptr;
    void* cublas_workspace_ = nullptr;
    u64 cublas_workspace_bytes_ = 0;

    // Contiguous parameter blocks
    bf16*  weights_bf16_base_ = nullptr;
    bf16*  ref_bf16_base_     = nullptr;
    float* master_fp32_base_  = nullptr;
    float* grads_fp32_base_   = nullptr;
    float* opt_m_base_        = nullptr;
    float* opt_v_base_        = nullptr;

    ModelWeightViews weights_{};
    ModelWeightViews ref_weights_{};
    ModelGradViews   grads_{};

    // Activation checkpointing boundary buffers
    // layer_inputs_: [n_layers, max_B * max_T, d_model] (when for_training_)
    // or 2 ping-pong buffers when inference/eval only.
    bf16*  layer_inputs_     = nullptr;
    bf16*  final_hidden_     = nullptr; // [max_S, d_model]
    bf16*  final_norm_out_   = nullptr; // [max_S, d_model]
    float* final_rstd_       = nullptr; // [max_S]

    // Single-layer forward/recompute scratch buffers (shared across all layers!)
    bf16*  act_x_norm_       = nullptr; // [max_S, d_model]
    float* act_rstd_attn_    = nullptr; // [max_S]
    bf16*  act_q_raw_        = nullptr; // [max_S, q_dim]
    bf16*  act_k_raw_        = nullptr; // [max_S, kv_dim]
    bf16*  act_q_rope_       = nullptr; // [max_S, q_dim]
    bf16*  act_k_rope_       = nullptr; // [max_S, kv_dim]
    float* act_q_rstd_       = nullptr; // [max_S * n_heads]
    float* act_k_rstd_       = nullptr; // [max_S * n_kv_heads]
    bf16*  act_v_            = nullptr; // [max_S, kv_dim]
    bf16*  act_attn_out_     = nullptr; // [max_S, q_dim]
    float* act_lse_          = nullptr; // [max_B * n_heads * max_T]
    bf16*  act_attn_proj_    = nullptr; // [max_S, d_model]
    bf16*  act_h_mid_        = nullptr; // [max_S, d_model]
    bf16*  act_h_norm_       = nullptr; // [max_S, d_model]
    float* act_rstd_ffn_     = nullptr; // [max_S]
    bf16*  act_gate_         = nullptr; // [max_S, d_ff]
    bf16*  act_up_           = nullptr; // [max_S, d_ff]
    bf16*  act_swiglu_       = nullptr; // [max_S, d_ff]

    // Backward scratch buffers (training only)
    bf16*  bwd_dx_cur_       = nullptr; // [max_S, d_model]
    bf16*  bwd_dx_mid_       = nullptr; // [max_S, d_model]
    bf16*  bwd_dx_tmp_       = nullptr; // [max_S, d_model]
    bf16*  bwd_dgate_        = nullptr; // [max_S, d_ff]
    bf16*  bwd_dup_          = nullptr; // [max_S, d_ff]
    bf16*  bwd_dswiglu_      = nullptr; // [max_S, d_ff]
    bf16*  bwd_dq_           = nullptr; // [max_S, q_dim]
    bf16*  bwd_dk_           = nullptr; // [max_S, kv_dim]
    bf16*  bwd_dv_           = nullptr; // [max_S, kv_dim]
    bf16*  bwd_dq_raw_       = nullptr; // [max_S, q_dim]
    bf16*  bwd_dk_raw_       = nullptr; // [max_S, kv_dim]
    bf16*  bwd_dattn_out_    = nullptr; // [max_S, q_dim]
    float* bwd_flash_ws_     = nullptr; // [2 * max_B * n_heads * max_T]

    // Chunked LM Head logits buffer (in-place dlogits) + scalar accumulators
    bf16*  ce_logits_        = nullptr; // [ce_chunk_tokens_, vocab_size]
    float* d_loss_sum_       = nullptr; // [1]
    i32*   d_valid_count_    = nullptr; // [1]
    float* d_grad_norm_sq_   = nullptr; // [1]
};

} // namespace flint
