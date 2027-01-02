#pragma once

#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/tensor.hpp"
#include "flint/types.hpp"

#include <string>
#include <vector>

namespace flint {

// ============================================================================
// Transformer Weight / Gradient / KV-Cache Layout Views
// Shared contract between model, trainer, aligner, quantizer, and inference engine.
// ============================================================================

struct LayerWeightViews {
    TensorView attn_norm; // [d_model] BF16
    TensorView wq;        // [n_heads * head_dim, d_model]
    TensorView wk;        // [n_kv_heads * head_dim, d_model]
    TensorView wv;        // [n_kv_heads * head_dim, d_model]
    TensorView wo;        // [d_model, n_heads * head_dim]
    TensorView q_norm;    // [head_dim] BF16 (per-head RMSNorm)
    TensorView k_norm;    // [head_dim] BF16 (per-head RMSNorm)
    TensorView ffn_norm;  // [d_model] BF16
    TensorView w_gate;    // [d_ff, d_model]
    TensorView w_up;      // [d_ff, d_model]
    TensorView w_down;    // [d_model, d_ff]

    // Optional quantization scales & zeros for INT8 / W4A16 inference
    TensorView wq_scale, wk_scale, wv_scale, wo_scale;
    TensorView w_gate_scale, w_up_scale, w_down_scale;
    TensorView wq_zero, wk_zero, wv_zero, wo_zero;
    TensorView w_gate_zero, w_up_zero, w_down_zero;
};

struct ModelWeightViews {
    ModelConfig config;
    DType       weight_dtype = DType::BF16;
    u32         quant_group_size = 0;

    TensorView embed;      // [vocab_size, d_model] BF16 (tied with lm_head when tie_embeddings=true)
    TensorView final_norm; // [d_model] BF16
    std::vector<LayerWeightViews> layers;
};

struct LayerGradViews {
    TensorView d_attn_norm; // [d_model] FP32
    TensorView d_wq;        // [n_heads * head_dim, d_model] FP32
    TensorView d_wk;        // [n_kv_heads * head_dim, d_model] FP32
    TensorView d_wv;        // [n_kv_heads * head_dim, d_model] FP32
    TensorView d_wo;        // [d_model, n_heads * head_dim] FP32
    TensorView d_q_norm;    // [head_dim] FP32
    TensorView d_k_norm;    // [head_dim] FP32
    TensorView d_ffn_norm;  // [d_model] FP32
    TensorView d_w_gate;    // [d_ff, d_model] FP32
    TensorView d_w_up;      // [d_ff, d_model] FP32
    TensorView d_w_down;    // [d_model, d_ff] FP32
};

struct ModelGradViews {
    TensorView d_embed;      // [vocab_size, d_model] FP32 (accumulates embed + tied lm_head grads)
    TensorView d_final_norm; // [d_model] FP32
    std::vector<LayerGradViews> layers;
};

struct PagedKVCacheSpec {
    u32 n_layers     = 0;
    u32 n_kv_heads   = 0;
    u32 head_dim     = 64;
    u32 block_size   = KV_BLOCK_SIZE; // 16 tokens per block
    u32 num_blocks   = 1024;
    DType dtype      = DType::BF16;

    u64 bytes_per_layer_kv() const noexcept {
        // K and V each: [num_blocks, n_kv_heads, block_size, head_dim]
        const u64 one_side = static_cast<u64>(num_blocks) * n_kv_heads * block_size * head_dim;
        return 2ULL * dtype_bytes_for_numel(dtype, one_side);
    }

    u64 total_bytes() const noexcept {
        return static_cast<u64>(n_layers) * bytes_per_layer_kv();
    }
};

// ============================================================================
// Unified CLI Subcommand Entry Points (implemented by module owners)
// src/main.cpp provides weak fallback stubs so early milestones link cleanly.
// ============================================================================
int cmd_data(int argc, char** argv);
int cmd_tokenizer(int argc, char** argv);
int cmd_train(int argc, char** argv);
int cmd_sft(int argc, char** argv);
int cmd_dpo(int argc, char** argv);
int cmd_distill(int argc, char** argv);
int cmd_quantize(int argc, char** argv);
int cmd_serve(int argc, char** argv);
int cmd_chat(int argc, char** argv);
int cmd_eval(int argc, char** argv);
int cmd_bench(int argc, char** argv);

} // namespace flint
