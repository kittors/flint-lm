#pragma once

#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/kernels.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/types.hpp"
#include "../model/memory_arena.hpp"
#include "../tokenizer/bpe.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace flint {

struct SamplingParams {
    f32 temperature        = 0.7f;
    i32 top_k              = 40;
    f32 top_p              = 0.9f;
    f32 min_p              = 0.05f;
    f32 repetition_penalty = 1.12f;
    u32 max_new_tokens     = 256;
    u64 seed               = 42;
    bool stop_on_im_end    = true;
    bool stop_on_eot       = true;
};

struct GenerationStats {
    u32    prompt_tokens    = 0;
    u32    generated_tokens = 0;
    double ttft_ms          = 0.0;
    double total_ms         = 0.0;
    double decode_tok_s     = 0.0;
    std::string finish_reason = "length"; // "stop" | "length"
};

// Callback invoked for each newly decoded valid UTF-8 chunk during generation.
// Return false to cancel generation early (e.g. client disconnect).
using TokenStreamCallback = std::function<bool(u16 token_id, const std::string& utf8_piece)>;

struct GenerationRequest {
    std::vector<u16>    prompt_tokens;
    SamplingParams      sampling;
    TokenStreamCallback on_token;
};

struct GenerationResult {
    std::string      text;
    std::vector<u16> output_tokens;
    GenerationStats  stats;
    Status           status = Status::Ok();
};

// High-performance pure C++/CUDA inference engine:
// - Zero-copy mmap .flint loader supporting BF16 / INT8 Per-Channel / W4A16 Group-wise
// - Static MemoryArena with NVML <= 15 GiB hard cap
// - Paged KV Cache (BLOCK_SIZE=16) with free-block pool
// - CUDA Graph capture & replay per decode batch size (device-side pos/slot/block_table/seq_lens)
// - Continuous Batching scheduler for concurrent HTTP/SSE requests
class InferenceEngine {
public:
    InferenceEngine() = default;
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    Status init(const InferConfig& infer_cfg,
                const VramGuardConfig& guard_cfg,
                const BPETokenizer* tokenizer = nullptr);
    void release();

    // Start / stop continuous batching worker thread (used by HTTP server).
    void start_scheduler();
    void stop_scheduler();

    // Submit a request through the continuous batching scheduler (blocking until complete,
    // streaming tokens incrementally via req.on_token).
    GenerationResult submit_and_wait(const GenerationRequest& req);

    // Direct synchronous single-request generation (no scheduler thread required).
    GenerationResult generate(const std::vector<u16>& prompt_tokens,
                              const SamplingParams& params,
                              TokenStreamCallback on_token = nullptr);

    // Full-prompt logits verification helper (returns [T, vocab_size] FP32 on host).
    Status forward_prompt_logits_host(const std::vector<u16>& prompt_tokens,
                                      std::vector<f32>& out_logits_fp32);

    // Pure decode + prefill micro-benchmark helpers (used by `flint bench`).
    struct BenchMetrics {
        u32    batch_size       = 1;
        u32    prompt_len       = 128;
        u32    decode_steps     = 128;
        bool   cuda_graph_used  = false;
        double prefill_ms       = 0.0;
        double prefill_tok_s    = 0.0;
        double ttft_ms          = 0.0;
        double decode_ms        = 0.0;
        double decode_tok_s     = 0.0;
        double vram_mb          = 0.0;
    };
    Status benchmark(u32 batch_size, u32 prompt_len, u32 decode_steps, bool use_graph, BenchMetrics& out);

    const ModelConfig& model_config() const noexcept { return mcfg_; }
    DType weight_dtype() const noexcept { return weight_dtype_; }
    u32 quant_group_size() const noexcept { return quant_group_size_; }
    const MemoryArena& arena() const noexcept { return arena_; }
    u32 free_kv_blocks() const noexcept { return free_blocks_count_.load(std::memory_order_relaxed); }
    u32 total_kv_blocks() const noexcept { return kv_num_blocks_; }
    bool is_initialized() const noexcept { return initialized_; }

private:
    struct ActiveSlot {
        bool occupied = false;
        u64  req_id   = 0;
        std::vector<u16> prompt_tokens;
        std::vector<u16> generated_tokens;
        std::vector<i32> history_tokens;
        std::vector<i32> block_table;
        u32 cur_seq_len = 0; // Total tokens stored in KV cache so far
        i32 next_input_token = 0;
        SamplingParams sampling;
        TokenStreamCallback on_token;
        Utf8StreamDecoder utf8_dec;
        std::string full_text;
        GenerationStats stats;
        std::chrono::steady_clock::time_point t_submit;
        std::chrono::steady_clock::time_point t_first_tok;
        bool first_tok_done = false;

        // Synchronization for submit_and_wait callers
        std::shared_ptr<std::mutex> done_mu;
        std::shared_ptr<std::condition_variable> done_cv;
        std::shared_ptr<bool> done_flag;
        std::shared_ptr<GenerationResult> result_out;
    };

    void launch_linear(const bf16* x,
                       const TensorView& w,
                       const TensorView& scale,
                       const TensorView& zero,
                       bf16* y,
                       i32 M,
                       i32 N,
                       i32 K,
                       cudaStream_t stream);

    // Run prefill for a single prompt [T], populating its paged KV blocks and returning last-token logits [V] on device.
    Status run_prefill_single(const std::vector<u16>& tokens,
                              std::vector<i32>& block_table,
                              bf16* d_last_logits_out,
                              std::vector<f32>* optional_all_logits_host = nullptr);

    // Launch one batched decode step for B active slots (graph-capturable: device pointers only!).
    void launch_decode_batch_kernels(u32 B, cudaStream_t stream);

    // Execute batched decode step (using CUDA Graph when enabled & captured for batch B).
    void run_decode_batch(u32 B, bool allow_graph);

    // Sample next token for slot index `slot_b` from `d_logits_row` [V].
    i32 sample_token_from_logits(bf16* d_logits_row,
                                 const std::vector<i32>& history,
                                 const SamplingParams& sp,
                                 u32 rng_slot);

    Status alloc_kv_block(i32& out_block);
    void   free_kv_blocks_vec(std::vector<i32>& blocks);
    void   destroy_cuda_graphs();
    void   scheduler_loop();

    InferConfig  icfg_{};
    ModelConfig  mcfg_{};
    DType        weight_dtype_     = DType::BF16;
    u32          quant_group_size_ = 0;
    const BPETokenizer* tok_       = nullptr;
    bool         initialized_      = false;

    NvmlGuard   guard_;
    MemoryArena arena_;
    kernels::GemmContext* gemm_ctx_ = nullptr;
    cudaStream_t stream_            = nullptr;

    ModelWeightViews weights_{};

    // Paged KV Cache: per-layer [num_blocks, n_kv_heads, block_size, head_dim]
    u32 kv_block_size_      = KV_BLOCK_SIZE;
    u32 kv_num_blocks_      = 1024;
    u32 max_blocks_per_seq_ = 128;
    u32 flash_num_splits_   = 8;
    std::vector<bf16*> k_caches_;
    std::vector<bf16*> v_caches_;
    std::vector<i32>   free_blocks_;
    std::atomic<u32>   free_blocks_count_{0};

    // Reusable GPU buffers (allocated from static MemoryArena)
    bf16* dequant_scratch_  = nullptr; // Largest single linear matrix [max_mat_elems] for quantized prefill
    bf16* buf_h0_           = nullptr; // [max_prefill_T, d_model]
    bf16* buf_h1_           = nullptr; // [max_prefill_T, d_model]
    bf16* buf_x_norm_       = nullptr; // [max_prefill_T, d_model]
    bf16* buf_q_            = nullptr; // [max_prefill_T, q_dim]
    bf16* buf_k_            = nullptr; // [max_prefill_T, kv_dim]
    bf16* buf_v_            = nullptr; // [max_prefill_T, kv_dim]
    bf16* buf_attn_out_     = nullptr; // [max_prefill_T, q_dim]
    bf16* buf_proj_         = nullptr; // [max_prefill_T, d_model]
    bf16* buf_h_mid_        = nullptr; // [max_prefill_T, d_model]
    bf16* buf_gate_         = nullptr; // [max_prefill_T, d_ff]
    bf16* buf_up_           = nullptr; // [max_prefill_T, d_ff]
    bf16* buf_swiglu_       = nullptr; // [max_prefill_T, d_ff]
    bf16* buf_logits_       = nullptr; // [max_B, vocab_size]
    void* buf_fd_ws_        = nullptr; // FlashDecoding workspace
    void* buf_cublas_ws_    = nullptr;

    // Device-side control buffers for CUDA Graph safe decode & prefill
    i32* d_token_ids_       = nullptr; // [max_prefill_T]
    i32* d_pos_ids_         = nullptr; // [max_prefill_T]
    i32* d_slot_mapping_    = nullptr; // [max_prefill_T]
    i32* d_block_tables_    = nullptr; // [max_B * max_blocks_per_seq]
    i32* d_seq_lens_        = nullptr; // [max_B]
    i32* d_history_         = nullptr; // [max_seq_len]
    i32* d_sampled_tokens_  = nullptr; // [max_B]
    u64* d_rng_states_      = nullptr; // [max_B]

    // CUDA Graph cache keyed by decode batch size B
    struct CapturedGraph {
        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        bool            warmed = false;
    };
    std::unordered_map<u32, CapturedGraph> decode_graphs_;

    // Continuous batching scheduler state
    std::mutex sched_mu_;
    std::condition_variable sched_cv_;
    std::deque<ActiveSlot> pending_queue_;
    std::thread sched_thread_;
    std::atomic<bool> sched_running_{false};
    std::atomic<u64>  next_req_id_{1};
};

} // namespace flint
