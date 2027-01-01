#pragma once

#include "flint/types.hpp"

#include <cstddef>
#include <cstdint>

namespace flint::kernels {

using flint::bf16;

// ============================================================================
// Global Kernel Contract
// - All Attention / RoPE / QK-Norm tensors use BSHD layout: [B, T, n_heads, head_dim]
// - All Linear weights are Row-Major [out, in] (Y = X @ W^T)
// - RoPE uses NeoX half-split (rotate_half)
// - No internal cudaMalloc or cudaDeviceSynchronize inside any kernel launcher
// - Decode kernels accept device-side scalar/index pointers for CUDA Graph capture
// ============================================================================

// 1. Embedding Lookup & Backward (embedding.cu)
void embedding_forward(
    const int32_t* ids,
    const bf16* weight,
    bf16* out,
    int num_tokens,
    int d_model,
    int vocab_size,
    cudaStream_t stream = nullptr);

// Accumulates into FP32 dweight (supports tied input/output embedding weights).
void embedding_backward(
    const int32_t* ids,
    const bf16* dout,
    float* dweight,
    int num_tokens,
    int d_model,
    int vocab_size,
    cudaStream_t stream = nullptr);

// 2. RMSNorm / Fused Residual + RMSNorm / QK-Norm (rmsnorm.cu)
// Generic over dim: works for hidden norm (768/896) and per-head QK-Norm (head_dim=64).
// rstd may be nullptr during inference.
void rmsnorm_forward(
    const bf16* x,
    const bf16* weight,
    bf16* out,
    float* rstd,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream = nullptr);

// Accumulates into FP32 dweight.
void rmsnorm_backward(
    const bf16* dout,
    const bf16* x,
    const bf16* weight,
    const float* rstd,
    bf16* dx,
    float* dweight,
    int rows,
    int dim,
    cudaStream_t stream = nullptr);

void fused_residual_rmsnorm_forward(
    const bf16* residual_in,
    const bf16* delta,
    const bf16* weight,
    bf16* residual_out,
    bf16* norm_out,
    float* rstd,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream = nullptr);

// If ddelta == nullptr, writes a single combined gradient into dresidual_in
// (dresidual_in = dresidual_out + dnorm_dx) to save write bandwidth.
void fused_residual_rmsnorm_backward(
    const bf16* dnorm_out,
    const bf16* dresidual_out,
    const bf16* residual_out,
    const bf16* weight,
    const float* rstd,
    bf16* dresidual_in,
    bf16* ddelta,
    float* dweight,
    int rows,
    int dim,
    cudaStream_t stream = nullptr);

// 3. Rotary Position Embeddings - NeoX Half-Split (rope.cu)
// In-place on q [B, T, n_heads, head_dim] and k [B, T, n_kv_heads, head_dim].
// pos_ids == nullptr implies sequential 0..T-1; non-null is device pointer [B * T]
// for CUDA Graph compatible decode and packed sequences.
void rope_forward(
    bf16* q,
    bf16* k,
    const int32_t* pos_ids,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float theta_base,
    cudaStream_t stream = nullptr);

void rope_backward(
    bf16* dq,
    bf16* dk,
    const int32_t* pos_ids,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float theta_base,
    cudaStream_t stream = nullptr);

// 4. Fused SwiGLU (swiglu.cu)
void swiglu_forward(
    const bf16* gate,
    const bf16* up,
    bf16* out,
    int64_t n,
    cudaStream_t stream = nullptr);

void swiglu_backward(
    const bf16* dout,
    const bf16* gate,
    const bf16* up,
    bf16* dgate,
    bf16* dup,
    int64_t n,
    cudaStream_t stream = nullptr);

// Merged gate+up layout: gate_up [rows, 2 * d_ff] -> out [rows, d_ff]
void swiglu_fused_gate_up_forward(
    const bf16* gate_up,
    bf16* out,
    int rows,
    int d_ff,
    cudaStream_t stream = nullptr);

void swiglu_fused_gate_up_backward(
    const bf16* dout,
    const bf16* gate_up,
    bf16* dgate_up,
    int rows,
    int d_ff,
    cudaStream_t stream = nullptr);

// 5. FlashAttention-2 & Paged FlashDecoding (flash_attn.cu)
// q, out: [B, T, n_heads, head_dim]; k, v: [B, T, n_kv_heads, head_dim]; lse: [B, n_heads, T] (nullable)
void flash_attn_forward(
    const bf16* q,
    const bf16* k,
    const bf16* v,
    bf16* out,
    float* lse,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float softmax_scale,
    bool is_causal,
    cudaStream_t stream = nullptr);

// d_workspace must provide at least (B * n_heads * T) floats from static MemoryArena.
void flash_attn_backward(
    const bf16* q,
    const bf16* k,
    const bf16* v,
    const bf16* out,
    const bf16* dout,
    const float* lse,
    bf16* dq,
    bf16* dk,
    bf16* dv,
    float* d_workspace,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float softmax_scale,
    bool is_causal,
    cudaStream_t stream = nullptr);

// Paged KV cache layout: [num_blocks, n_kv_heads, block_size, head_dim] (BF16, default block_size=16)
void paged_kv_cache_append(
    const bf16* k_new,
    const bf16* v_new,
    bf16* k_cache,
    bf16* v_cache,
    const int32_t* slot_mapping,
    int num_tokens,
    int n_kv_heads,
    int head_dim,
    int block_size,
    cudaStream_t stream = nullptr);

size_t flash_decoding_workspace_bytes(
    int B,
    int n_heads,
    int head_dim,
    int num_splits);

// Single-token decode attention over paged KV cache (CUDA Graph safe: block_table & seq_lens on device).
void flash_decoding_paged(
    const bf16* q,
    const bf16* k_cache,
    const bf16* v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    bf16* out,
    void* workspace,
    int B,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    int num_splits,
    float softmax_scale,
    cudaStream_t stream = nullptr);

// 6. Fused Chunked Cross-Entropy Loss & Backward (cross_entropy.cu)
// - Supports dlogits == nullptr (forward-only NLL for eval / DPO reference logp)
// - Supports dlogits == logits (in-place gradient writeback, zero extra VRAM)
// - Supports ignore_index (default -100 for SFT assistant-only loss masking)
// - Optional token_grad_scales [num_tokens]: per-token gradient multiplier for batched DPO backward
void fused_cross_entropy_fwd_bwd(
    const bf16* logits,
    const int32_t* targets,
    bf16* dlogits,
    float* token_losses,
    float* loss_sum,
    int32_t* valid_count,
    int num_tokens,
    int vocab_size,
    int ignore_index,
    float grad_scale,
    bool normalize_by_valid,
    cudaStream_t stream = nullptr,
    const float* token_grad_scales = nullptr);

// 7. GEMM, Decode GEMV & Quantization (gemm.cu, gemv_decode.cu, quant.cu)
enum class GemmBackend : int {
    CublasLt        = 0,
    HandcraftedWmma = 1
};

struct GemmContext;

GemmContext* gemm_context_create(void* workspace, size_t workspace_bytes);
void gemm_context_destroy(GemmContext* ctx);

// Row-Major GEMM: C[M, N] = alpha * op(A) @ op(B) + beta * C[M, N]
void gemm_bf16(
    GemmContext* ctx,
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const bf16* A,
    int lda,
    const bf16* B,
    int ldb,
    float beta,
    bf16* C,
    int ldc,
    cudaStream_t stream = nullptr,
    GemmBackend backend = GemmBackend::CublasLt);

// FP32 output GEMM for lossless weight gradient accumulation: dW += dY^T @ X
void gemm_bf16_fp32_out(
    GemmContext* ctx,
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const bf16* A,
    int lda,
    const bf16* B,
    int ldb,
    float beta,
    float* C,
    int ldc,
    cudaStream_t stream = nullptr,
    GemmBackend backend = GemmBackend::CublasLt);

// Bandwidth-bound decode GEMV: y[M, N] = x[M, K] @ W[N, K]^T
void gemv_bf16(
    const bf16* x,
    const bf16* W,
    bf16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr);

void gemv_int8_per_channel(
    const bf16* x,
    const int8_t* W_q,
    const float* scales,
    bf16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr);

// W_packed [N, K/8] packs 8x uint4 per uint32; scales [N, K/group_size];
// zeros == nullptr selects symmetric quantization with implicit zero = 8.
void gemv_w4a16_groupwise(
    const bf16* x,
    const uint32_t* W_packed,
    const bf16* scales,
    const bf16* zeros,
    bf16* y,
    int M,
    int N,
    int K,
    int group_size,
    cudaStream_t stream = nullptr);

void quantize_bf16_to_int8(
    const bf16* W,
    int8_t* W_q,
    float* scales,
    int N,
    int K,
    cudaStream_t stream = nullptr);

void quantize_bf16_to_w4a16(
    const bf16* W,
    uint32_t* W_packed,
    bf16* scales,
    bf16* zeros,
    int N,
    int K,
    int group_size,
    cudaStream_t stream = nullptr);

// 8. Fused AdamW & Sampling (adamw.cu, sampling.cu)
void grad_norm_sq_accumulate(
    const float* grad,
    int64_t n,
    float* d_norm_sq,
    cudaStream_t stream = nullptr);

void grad_norm_sq_accumulate(
    const bf16* grad,
    int64_t n,
    float* d_norm_sq,
    cudaStream_t stream = nullptr);

void adamw_step_fused(
    bf16* param_bf16,
    float* param_fp32,
    const float* grad,
    float* m,
    float* v,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step,
    const float* d_grad_norm_sq,
    float max_grad_norm,
    cudaStream_t stream = nullptr);

void adamw_step_fused(
    bf16* param_bf16,
    float* param_fp32,
    const bf16* grad,
    float* m,
    float* v,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step,
    const float* d_grad_norm_sq,
    float max_grad_norm,
    cudaStream_t stream = nullptr);

void apply_repetition_penalty(
    bf16* logits,
    const int32_t* history,
    int history_len,
    int vocab_size,
    float penalty,
    cudaStream_t stream = nullptr);

void sample_top_k_top_p_min_p(
    const bf16* logits,
    int32_t* out_tokens,
    uint64_t* rng_states,
    int batch_size,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    cudaStream_t stream = nullptr);

} // namespace flint::kernels
