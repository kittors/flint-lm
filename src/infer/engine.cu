#include "engine.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace flint {

namespace {

__global__ void k_bf16_add_infer(const bf16* __restrict__ a,
                                 const bf16* __restrict__ b,
                                 bf16* __restrict__ out,
                                 u64 n) {
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
    }
}

__global__ void k_dequant_int8_to_bf16(const i8* __restrict__ w_q,
                                       const float* __restrict__ scales,
                                       bf16* __restrict__ out,
                                       i32 N,
                                       i32 K) {
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 total = static_cast<u64>(N) * K;
    if (idx < total) {
        const i32 r = static_cast<i32>(idx / static_cast<u64>(K));
        out[idx] = __float2bfloat16(static_cast<float>(w_q[idx]) * scales[r]);
    }
}

__global__ void k_dequant_w4a16_to_bf16(const u32* __restrict__ w_packed,
                                        const bf16* __restrict__ scales,
                                        const bf16* __restrict__ zeros,
                                        bf16* __restrict__ out,
                                        i32 N,
                                        i32 K,
                                        i32 group_size) {
    const u64 idx = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 total = static_cast<u64>(N) * K;
    if (idx < total) {
        const i32 r = static_cast<i32>(idx / static_cast<u64>(K));
        const i32 c = static_cast<i32>(idx % static_cast<u64>(K));
        const i32 num_groups = K / group_size;
        const i32 g = c / group_size;
        const u32 word = w_packed[static_cast<u64>(r) * (K / 8) + (c >> 3)];
        const u32 q4 = (word >> ((c & 7) * 4)) & 0xFU;
        const float sc = __bfloat162float(scales[static_cast<u64>(r) * num_groups + g]);
        const float zr = zeros ? __bfloat162float(zeros[static_cast<u64>(r) * num_groups + g]) : 8.0f;
        out[idx] = __float2bfloat16((static_cast<float>(q4) - zr) * sc);
    }
}

void launch_add(const bf16* a, const bf16* b, bf16* out, u64 n, cudaStream_t stream) {
    constexpr u32 kT = 256;
    const u32 blocks = static_cast<u32>((n + kT - 1ULL) / kT);
    k_bf16_add_infer<<<blocks, kT, 0, stream>>>(a, b, out, n);
}

} // namespace

InferenceEngine::~InferenceEngine() {
    release();
}

void InferenceEngine::destroy_cuda_graphs() {
    for (auto& kv : decode_graphs_) {
        if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
        if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    decode_graphs_.clear();
}

void InferenceEngine::release() {
    stop_scheduler();
    destroy_cuda_graphs();
    if (gemm_ctx_) {
        kernels::gemm_context_destroy(gemm_ctx_);
        gemm_ctx_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    arena_.release();
    k_caches_.clear();
    v_caches_.clear();
    free_blocks_.clear();
    free_blocks_count_.store(0, std::memory_order_relaxed);
    initialized_ = false;
}

Status InferenceEngine::init(const InferConfig& infer_cfg,
                             const VramGuardConfig& guard_cfg,
                             const BPETokenizer* tokenizer) {
    release();
    if (infer_cfg.model_path.empty()) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "InferConfig::model_path is empty");
    }

    icfg_ = infer_cfg;
    tok_  = tokenizer;

    // 1. mmap .flint weight file (zero-copy header & tensor directory inspection)
    int fd = ::open(icfg_.model_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open .flint model: " + icfg_.model_path);
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(FlintHeader))) {
        ::close(fd);
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .flint size: " + icfg_.model_path);
    }
    const u64 file_size = static_cast<u64>(st_buf.st_size);
    void* mapped = ::mmap(nullptr, static_cast<std::size_t>(file_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Status::Error(StatusCode::IO_ERROR, "mmap failed: " + icfg_.model_path);
    }
    auto unmap = [&]() { ::munmap(mapped, static_cast<std::size_t>(file_size)); };

    const auto* base_bytes = static_cast<const u8*>(mapped);
    FlintHeader hdr{};
    std::memcpy(&hdr, base_bytes, sizeof(hdr));
    Status st = validate_flint_header(hdr, file_size);
    if (!st.ok()) {
        unmap();
        return st;
    }

    mcfg_             = model_config_from_header(hdr);
    weight_dtype_     = static_cast<DType>(hdr.weight_dtype);
    quant_group_size_ = hdr.quant_group_size;
    if (icfg_.max_seq_len == 0 || icfg_.max_seq_len > mcfg_.max_seq_len) {
        icfg_.max_seq_len = mcfg_.max_seq_len;
    }
    if (icfg_.max_batch_size == 0) icfg_.max_batch_size = 8;
    kv_block_size_      = icfg_.kv_block_size > 0 ? icfg_.kv_block_size : KV_BLOCK_SIZE;
    max_blocks_per_seq_ = (icfg_.max_seq_len + kv_block_size_ - 1U) / kv_block_size_;
    kv_num_blocks_      = std::max<u32>(icfg_.kv_num_blocks, icfg_.max_batch_size * max_blocks_per_seq_);
    flash_num_splits_   = 8;

    const auto* entries = reinterpret_cast<const FlintTensorEntry*>(base_bytes + sizeof(FlintHeader));
    std::unordered_map<std::string, const FlintTensorEntry*> file_map;
    u64 total_weight_bytes_aligned = 0;
    for (u32 i = 0; i < hdr.num_tensors; ++i) {
        file_map.emplace(std::string(entries[i].name), &entries[i]);
        total_weight_bytes_aligned += align_up(entries[i].byte_size, TENSOR_ALIGNMENT);
    }

    // 2. Plan exact static GPU MemoryArena budget (strictly <= 15 GiB via NvmlGuard)
    FLINT_CUDA_CHECK(cudaSetDevice(guard_cfg.device_id));
    (void)guard_.init(guard_cfg);

    const u32 max_T = icfg_.max_seq_len;
    const u32 max_B = icfg_.max_batch_size;
    const u64 max_S = std::max<u64>(max_T, max_B); // Buffer handles either [T] prefill or [B] decode
    const u64 q_dim = mcfg_.q_dim();
    const u64 kv_dim = mcfg_.kv_dim();
    const u64 max_linear_elems = std::max<u64>(
        static_cast<u64>(mcfg_.d_ff) * mcfg_.d_model,
        static_cast<u64>(q_dim) * mcfg_.d_model);
    const u64 cublas_ws_bytes = 32ULL * MiB;
    const u64 fd_ws_bytes = static_cast<u64>(
        kernels::flash_decoding_workspace_bytes(static_cast<i32>(max_B), static_cast<i32>(mcfg_.n_heads),
                                                static_cast<i32>(mcfg_.head_dim), static_cast<i32>(flash_num_splits_)));

    ArenaPlanner planner;
    planner.add(VramCategory::WeightsBF16, total_weight_bytes_aligned);
    for (u32 l = 0; l < mcfg_.n_layers; ++l) {
        const u64 side_bytes = static_cast<u64>(kv_num_blocks_) * mcfg_.n_kv_heads * kv_block_size_ * mcfg_.head_dim * sizeof(bf16);
        planner.add(VramCategory::KVCache, side_bytes);
        planner.add(VramCategory::KVCache, side_bytes);
    }
    if (weight_dtype_ != DType::BF16) {
        planner.add(VramCategory::Workspace, max_linear_elems * sizeof(bf16));
    }
    planner.add(VramCategory::Activations, max_S * mcfg_.d_model * sizeof(bf16)); // h0
    planner.add(VramCategory::Activations, max_S * mcfg_.d_model * sizeof(bf16)); // h1
    planner.add(VramCategory::Activations, max_S * mcfg_.d_model * sizeof(bf16)); // x_norm
    planner.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));         // q
    planner.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));        // k
    planner.add(VramCategory::Activations, max_S * kv_dim * sizeof(bf16));        // v
    planner.add(VramCategory::Activations, max_S * q_dim * sizeof(bf16));         // attn_out
    planner.add(VramCategory::Activations, max_S * mcfg_.d_model * sizeof(bf16)); // proj
    planner.add(VramCategory::Activations, max_S * mcfg_.d_model * sizeof(bf16)); // h_mid
    planner.add(VramCategory::Activations, max_S * mcfg_.d_ff * sizeof(bf16));    // gate
    planner.add(VramCategory::Activations, max_S * mcfg_.d_ff * sizeof(bf16));    // up
    planner.add(VramCategory::Activations, max_S * mcfg_.d_ff * sizeof(bf16));    // swiglu
    planner.add(VramCategory::Workspace,   static_cast<u64>(max_B) * mcfg_.vocab_size * sizeof(bf16)); // logits
    planner.add(VramCategory::Workspace,   std::max<u64>(256, fd_ws_bytes));
    planner.add(VramCategory::Workspace,   cublas_ws_bytes);
    // Device metadata arrays
    planner.add(VramCategory::Workspace, max_S * sizeof(i32)); // token_ids
    planner.add(VramCategory::Workspace, max_S * sizeof(i32)); // pos_ids
    planner.add(VramCategory::Workspace, max_S * sizeof(i32)); // slot_mapping
    planner.add(VramCategory::Workspace, static_cast<u64>(max_B) * max_blocks_per_seq_ * sizeof(i32)); // block_tables
    planner.add(VramCategory::Workspace, static_cast<u64>(max_B) * sizeof(i32)); // seq_lens
    planner.add(VramCategory::Workspace, static_cast<u64>(max_T) * sizeof(i32)); // history
    planner.add(VramCategory::Workspace, static_cast<u64>(max_B) * sizeof(i32)); // sampled
    planner.add(VramCategory::Workspace, static_cast<u64>(max_B) * sizeof(u64)); // rng

    // Add 4 MiB alignment headroom for per-tensor 256B rounding
    const u64 arena_bytes = planner.total_bytes() + 4ULL * MiB;
    st = arena_.init(arena_bytes, &guard_, true);
    if (!st.ok()) {
        unmap();
        return st;
    }

    FLINT_CUDA_CHECK(cudaStreamCreate(&stream_));

    // 3. Load all tensors from mmap directly to static GPU MemoryArena
    weights_                  = ModelWeightViews{};
    weights_.config           = mcfg_;
    weights_.weight_dtype     = weight_dtype_;
    weights_.quant_group_size = quant_group_size_;
    weights_.layers.resize(mcfg_.n_layers);

    auto load_tensor = [&](const std::string& name, bool required, TensorView& out_view) -> Status {
        auto it = file_map.find(name);
        if (it == file_map.end()) {
            if (required) {
                return Status::Error(StatusCode::FORMAT_ERROR, "Missing required tensor in .flint: " + name);
            }
            out_view = TensorView{};
            return Status::Ok();
        }
        const FlintTensorEntry& e = *it->second;
        if (hdr.data_offset + e.byte_offset + e.byte_size > file_size) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Tensor out of file bounds: " + name);
        }
        void* dev_ptr = nullptr;
        Status ast = arena_.allocate(name, VramCategory::WeightsBF16, e.byte_size, &dev_ptr);
        if (!ast.ok()) return ast;
        FLINT_CUDA_CHECK(cudaMemcpyAsync(
            dev_ptr, base_bytes + hdr.data_offset + e.byte_offset,
            static_cast<std::size_t>(e.byte_size), cudaMemcpyHostToDevice, stream_));
        out_view = TensorView::make_contiguous(
            dev_ptr, static_cast<DType>(e.dtype), DeviceType::CUDA,
            e.shape[0], e.shape[1], e.shape[2], e.shape[3]);
        return Status::Ok();
    };

    if (!(st = load_tensor("embed.weight", true, weights_.embed)).ok()) { unmap(); release(); return st; }
    if (!(st = load_tensor("final_norm.weight", true, weights_.final_norm)).ok()) { unmap(); release(); return st; }

    const bool need_scale = (weight_dtype_ == DType::INT8 || weight_dtype_ == DType::W4A16);
    for (u32 l = 0; l < mcfg_.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l);
        auto& lw = weights_.layers[l];
        if (!(st = load_tensor(p + ".attn_norm.weight", true, lw.attn_norm)).ok()) { unmap(); release(); return st; }
        if (!(st = load_tensor(p + ".ffn_norm.weight",  true, lw.ffn_norm)).ok())  { unmap(); release(); return st; }
        if (mcfg_.use_qk_norm) {
            if (!(st = load_tensor(p + ".attn.q_norm.weight", true, lw.q_norm)).ok()) { unmap(); release(); return st; }
            if (!(st = load_tensor(p + ".attn.k_norm.weight", true, lw.k_norm)).ok()) { unmap(); release(); return st; }
        }
        auto load_lin = [&](const std::string& sub, TensorView& wv, TensorView& sv, TensorView& zv) -> Status {
            Status s1 = load_tensor(p + "." + sub + ".weight", true, wv);
            if (!s1.ok()) return s1;
            if (need_scale) {
                Status s2 = load_tensor(p + "." + sub + ".scale", true, sv);
                if (!s2.ok()) return s2;
                Status s3 = load_tensor(p + "." + sub + ".zero", false, zv);
                if (!s3.ok()) return s3;
            }
            return Status::Ok();
        };
        if (!(st = load_lin("attn.wq",    lw.wq,     lw.wq_scale,     lw.wq_zero)).ok())     { unmap(); release(); return st; }
        if (!(st = load_lin("attn.wk",    lw.wk,     lw.wk_scale,     lw.wk_zero)).ok())     { unmap(); release(); return st; }
        if (!(st = load_lin("attn.wv",    lw.wv,     lw.wv_scale,     lw.wv_zero)).ok())     { unmap(); release(); return st; }
        if (!(st = load_lin("attn.wo",    lw.wo,     lw.wo_scale,     lw.wo_zero)).ok())     { unmap(); release(); return st; }
        if (!(st = load_lin("ffn.w_gate", lw.w_gate, lw.w_gate_scale, lw.w_gate_zero)).ok()) { unmap(); release(); return st; }
        if (!(st = load_lin("ffn.w_up",   lw.w_up,   lw.w_up_scale,   lw.w_up_zero)).ok())   { unmap(); release(); return st; }
        if (!(st = load_lin("ffn.w_down", lw.w_down, lw.w_down_scale, lw.w_down_zero)).ok()) { unmap(); release(); return st; }
    }
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    unmap();

    // 4. Allocate Paged KV Cache & activation/control buffers from static arena
    auto alloc_typed = [&](const std::string& name, VramCategory cat, u64 count, auto** ptr) -> Status {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*ptr)>>;
        void* raw = nullptr;
        Status s = arena_.allocate(name, cat, count * sizeof(T), &raw);
        if (!s.ok()) return s;
        *ptr = static_cast<T*>(raw);
        return Status::Ok();
    };

    k_caches_.resize(mcfg_.n_layers, nullptr);
    v_caches_.resize(mcfg_.n_layers, nullptr);
    const u64 kv_layer_elems = static_cast<u64>(kv_num_blocks_) * mcfg_.n_kv_heads * kv_block_size_ * mcfg_.head_dim;
    for (u32 l = 0; l < mcfg_.n_layers; ++l) {
        if (!(st = alloc_typed("k_cache_" + std::to_string(l), VramCategory::KVCache, kv_layer_elems, &k_caches_[l])).ok()) { release(); return st; }
        if (!(st = alloc_typed("v_cache_" + std::to_string(l), VramCategory::KVCache, kv_layer_elems, &v_caches_[l])).ok()) { release(); return st; }
    }
    free_blocks_.resize(kv_num_blocks_);
    for (u32 b = 0; b < kv_num_blocks_; ++b) free_blocks_[b] = static_cast<i32>(kv_num_blocks_ - 1U - b);
    free_blocks_count_.store(kv_num_blocks_, std::memory_order_relaxed);

    if (weight_dtype_ != DType::BF16) {
        if (!(st = alloc_typed("dequant_scratch", VramCategory::Workspace, max_linear_elems, &dequant_scratch_)).ok()) { release(); return st; }
    }
    if (!(st = alloc_typed("buf_h0",       VramCategory::Activations, max_S * mcfg_.d_model, &buf_h0_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_h1",       VramCategory::Activations, max_S * mcfg_.d_model, &buf_h1_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_x_norm",   VramCategory::Activations, max_S * mcfg_.d_model, &buf_x_norm_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_q",        VramCategory::Activations, max_S * q_dim, &buf_q_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_k",        VramCategory::Activations, max_S * kv_dim, &buf_k_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_v",        VramCategory::Activations, max_S * kv_dim, &buf_v_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_attn_out", VramCategory::Activations, max_S * q_dim, &buf_attn_out_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_proj",     VramCategory::Activations, max_S * mcfg_.d_model, &buf_proj_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_h_mid",    VramCategory::Activations, max_S * mcfg_.d_model, &buf_h_mid_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_gate",     VramCategory::Activations, max_S * mcfg_.d_ff, &buf_gate_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_up",       VramCategory::Activations, max_S * mcfg_.d_ff, &buf_up_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_swiglu",   VramCategory::Activations, max_S * mcfg_.d_ff, &buf_swiglu_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("buf_logits",   VramCategory::Workspace,   static_cast<u64>(max_B) * mcfg_.vocab_size, &buf_logits_)).ok()) { release(); return st; }
    if (!(st = arena_.allocate("buf_fd_ws",     VramCategory::Workspace, std::max<u64>(256, fd_ws_bytes), &buf_fd_ws_)).ok()) { release(); return st; }
    if (!(st = arena_.allocate("buf_cublas_ws", VramCategory::Workspace, cublas_ws_bytes, &buf_cublas_ws_)).ok()) { release(); return st; }

    if (!(st = alloc_typed("d_token_ids",      VramCategory::Workspace, max_S, &d_token_ids_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_pos_ids",        VramCategory::Workspace, max_S, &d_pos_ids_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_slot_mapping",   VramCategory::Workspace, max_S, &d_slot_mapping_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_block_tables",   VramCategory::Workspace, static_cast<u64>(max_B) * max_blocks_per_seq_, &d_block_tables_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_seq_lens",       VramCategory::Workspace, max_B, &d_seq_lens_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_history",        VramCategory::Workspace, max_T, &d_history_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_sampled_tokens", VramCategory::Workspace, max_B, &d_sampled_tokens_)).ok()) { release(); return st; }
    if (!(st = alloc_typed("d_rng_states",     VramCategory::Workspace, max_B, &d_rng_states_)).ok()) { release(); return st; }

    // Seed RNG states on device
    std::vector<u64> init_rng(max_B);
    for (u32 i = 0; i < max_B; ++i) init_rng[i] = 0x9E3779B97F4A7C15ULL ^ (static_cast<u64>(i + 1) * 0xBF58476D1CE4E5B9ULL);
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_rng_states_, init_rng.data(), max_B * sizeof(u64), cudaMemcpyHostToDevice, stream_));
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));

    gemm_ctx_ = kernels::gemm_context_create(buf_cublas_ws_, static_cast<std::size_t>(cublas_ws_bytes));
    if (!gemm_ctx_) {
        release();
        return Status::Error(StatusCode::CUDA_ERROR, "Failed to create GemmContext for InferenceEngine");
    }

    initialized_ = true;
    return Status::Ok();
}

void InferenceEngine::launch_linear(const bf16* x,
                                    const TensorView& w,
                                    const TensorView& scale,
                                    const TensorView& zero,
                                    bf16* y,
                                    i32 M,
                                    i32 N,
                                    i32 K,
                                    cudaStream_t stream) {
    if (w.dtype == DType::BF16) {
        if (M <= 4) {
            kernels::gemv_bf16(x, w.as<bf16>(), y, M, N, K, stream);
        } else {
            kernels::gemm_bf16(gemm_ctx_, false, true, M, N, K, 1.0f, x, K, w.as<bf16>(), K, 0.0f, y, N, stream);
        }
    } else if (w.dtype == DType::INT8) {
        if (M <= 16) {
            kernels::gemv_int8_per_channel(x, w.as<i8>(), scale.as<float>(), y, M, N, K, stream);
        } else {
            const u64 total = static_cast<u64>(N) * K;
            constexpr u32 kT = 256;
            k_dequant_int8_to_bf16<<<static_cast<u32>((total + kT - 1ULL) / kT), kT, 0, stream>>>(
                w.as<i8>(), scale.as<float>(), dequant_scratch_, N, K);
            kernels::gemm_bf16(gemm_ctx_, false, true, M, N, K, 1.0f, x, K, dequant_scratch_, K, 0.0f, y, N, stream);
        }
    } else {
        // W4A16 packed UINT32
        const i32 gs = static_cast<i32>(quant_group_size_ > 0 ? quant_group_size_ : 128U);
        const bf16* zptr = zero.empty() ? nullptr : zero.as<bf16>();
        if (M <= 16) {
            kernels::gemv_w4a16_groupwise(x, w.as<u32>(), scale.as<bf16>(), zptr, y, M, N, K, gs, stream);
        } else {
            const u64 total = static_cast<u64>(N) * K;
            constexpr u32 kT = 256;
            k_dequant_w4a16_to_bf16<<<static_cast<u32>((total + kT - 1ULL) / kT), kT, 0, stream>>>(
                w.as<u32>(), scale.as<bf16>(), zptr, dequant_scratch_, N, K, gs);
            kernels::gemm_bf16(gemm_ctx_, false, true, M, N, K, 1.0f, x, K, dequant_scratch_, K, 0.0f, y, N, stream);
        }
    }
}

Status InferenceEngine::alloc_kv_block(i32& out_block) {
    if (free_blocks_.empty()) {
        return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, "Paged KV Cache exhausted all physical blocks");
    }
    out_block = free_blocks_.back();
    free_blocks_.pop_back();
    free_blocks_count_.store(static_cast<u32>(free_blocks_.size()), std::memory_order_relaxed);
    return Status::Ok();
}

void InferenceEngine::free_kv_blocks_vec(std::vector<i32>& blocks) {
    for (i32 b : blocks) {
        free_blocks_.push_back(b);
    }
    blocks.clear();
    free_blocks_count_.store(static_cast<u32>(free_blocks_.size()), std::memory_order_relaxed);
}

Status InferenceEngine::run_prefill_single(const std::vector<u16>& tokens,
                                           std::vector<i32>& block_table,
                                           bf16* d_last_logits_out,
                                           std::vector<f32>* optional_all_logits_host) {
    if (tokens.empty() || tokens.size() > icfg_.max_seq_len) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Prompt length out of [1, max_seq_len]");
    }
    const i32 T = static_cast<i32>(tokens.size());
    const u32 blocks_needed = (static_cast<u32>(T) + kv_block_size_ - 1U) / kv_block_size_;

    block_table.clear();
    for (u32 bi = 0; bi < blocks_needed; ++bi) {
        i32 phys = -1;
        Status st = alloc_kv_block(phys);
        if (!st.ok()) {
            free_kv_blocks_vec(block_table);
            return st;
        }
        block_table.push_back(phys);
    }

    std::vector<i32> h_ids(T), h_pos(T), h_slots(T);
    for (i32 t = 0; t < T; ++t) {
        h_ids[t]   = static_cast<i32>(tokens[t]);
        h_pos[t]   = t;
        h_slots[t] = block_table[static_cast<std::size_t>(t / static_cast<i32>(kv_block_size_))] * static_cast<i32>(kv_block_size_)
                   + (t % static_cast<i32>(kv_block_size_));
    }

    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_,    h_ids.data(),   T * sizeof(i32), cudaMemcpyHostToDevice, stream_));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_,      h_pos.data(),   T * sizeof(i32), cudaMemcpyHostToDevice, stream_));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_slot_mapping_, h_slots.data(), T * sizeof(i32), cudaMemcpyHostToDevice, stream_));

    const i32 D       = static_cast<i32>(mcfg_.d_model);
    const i32 q_dim   = static_cast<i32>(mcfg_.q_dim());
    const i32 kv_dim  = static_cast<i32>(mcfg_.kv_dim());
    const i32 d_ff    = static_cast<i32>(mcfg_.d_ff);
    const i32 n_heads = static_cast<i32>(mcfg_.n_heads);
    const i32 n_kv    = static_cast<i32>(mcfg_.n_kv_heads);
    const i32 hd      = static_cast<i32>(mcfg_.head_dim);
    const i32 V       = static_cast<i32>(mcfg_.vocab_size);
    const f32 eps     = mcfg_.rms_norm_eps;
    const f32 scale   = 1.0f / std::sqrt(static_cast<f32>(hd));

    kernels::embedding_forward(d_token_ids_, weights_.embed.as<bf16>(), buf_h0_, T, D, V, stream_);

    bf16* h_in  = buf_h0_;
    bf16* h_out = buf_h1_;
    for (u32 l = 0; l < mcfg_.n_layers; ++l) {
        const auto& lw = weights_.layers[l];
        kernels::rmsnorm_forward(h_in, lw.attn_norm.as<bf16>(), buf_x_norm_, nullptr, T, D, eps, stream_);

        launch_linear(buf_x_norm_, lw.wq, lw.wq_scale, lw.wq_zero, buf_q_, T, q_dim, D, stream_);
        launch_linear(buf_x_norm_, lw.wk, lw.wk_scale, lw.wk_zero, buf_k_, T, kv_dim, D, stream_);
        launch_linear(buf_x_norm_, lw.wv, lw.wv_scale, lw.wv_zero, buf_v_, T, kv_dim, D, stream_);

        if (mcfg_.use_qk_norm) {
            kernels::rmsnorm_forward(buf_q_, lw.q_norm.as<bf16>(), buf_q_, nullptr, T * n_heads, hd, eps, stream_);
            kernels::rmsnorm_forward(buf_k_, lw.k_norm.as<bf16>(), buf_k_, nullptr, T * n_kv,    hd, eps, stream_);
        }

        kernels::rope_forward(buf_q_, buf_k_, d_pos_ids_, 1, T, n_heads, n_kv, hd, mcfg_.rope_theta, stream_);

        // Append all prompt K/V tokens into paged KV cache
        kernels::paged_kv_cache_append(
            buf_k_, buf_v_, k_caches_[l], v_caches_[l], d_slot_mapping_,
            T, n_kv, hd, static_cast<i32>(kv_block_size_), stream_);

        kernels::flash_attn_forward(buf_q_, buf_k_, buf_v_, buf_attn_out_, nullptr,
                                    1, T, n_heads, n_kv, hd, scale, true, stream_);

        launch_linear(buf_attn_out_, lw.wo, lw.wo_scale, lw.wo_zero, buf_proj_, T, D, q_dim, stream_);
        kernels::fused_residual_rmsnorm_forward(h_in, buf_proj_, lw.ffn_norm.as<bf16>(),
                                                buf_h_mid_, buf_x_norm_, nullptr, T, D, eps, stream_);

        launch_linear(buf_x_norm_, lw.w_gate, lw.w_gate_scale, lw.w_gate_zero, buf_gate_, T, d_ff, D, stream_);
        launch_linear(buf_x_norm_, lw.w_up,   lw.w_up_scale,   lw.w_up_zero,   buf_up_,   T, d_ff, D, stream_);
        kernels::swiglu_forward(buf_gate_, buf_up_, buf_swiglu_, static_cast<i64>(T) * d_ff, stream_);
        launch_linear(buf_swiglu_, lw.w_down, lw.w_down_scale, lw.w_down_zero, buf_proj_, T, D, d_ff, stream_);

        launch_add(buf_h_mid_, buf_proj_, h_out, static_cast<u64>(T) * D, stream_);
        std::swap(h_in, h_out);
    }

    if (optional_all_logits_host != nullptr) {
        kernels::rmsnorm_forward(h_in, weights_.final_norm.as<bf16>(), buf_x_norm_, nullptr, T, D, eps, stream_);
        optional_all_logits_host->resize(static_cast<std::size_t>(T) * V);
        std::vector<bf16> row_bf16(V);
        for (i32 t = 0; t < T; ++t) {
            kernels::gemv_bf16(buf_x_norm_ + static_cast<u64>(t) * D, weights_.embed.as<bf16>(), buf_logits_, 1, V, D, stream_);
            FLINT_CUDA_CHECK(cudaMemcpyAsync(row_bf16.data(), buf_logits_, static_cast<std::size_t>(V) * sizeof(bf16),
                                             cudaMemcpyDeviceToHost, stream_));
            FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
            for (i32 v = 0; v < V; ++v) {
                (*optional_all_logits_host)[static_cast<std::size_t>(t) * V + v] = bf16_to_float(row_bf16[v]);
            }
        }
    }

    if (d_last_logits_out != nullptr) {
        const bf16* last_hidden = h_in + static_cast<u64>(T - 1) * D;
        kernels::rmsnorm_forward(last_hidden, weights_.final_norm.as<bf16>(), buf_x_norm_, nullptr, 1, D, eps, stream_);
        kernels::gemv_bf16(buf_x_norm_, weights_.embed.as<bf16>(), d_last_logits_out, 1, V, D, stream_);
    }

    return Status::Ok();
}

void InferenceEngine::launch_decode_batch_kernels(u32 B_u32, cudaStream_t stream) {
    const i32 B       = static_cast<i32>(B_u32);
    const i32 D       = static_cast<i32>(mcfg_.d_model);
    const i32 q_dim   = static_cast<i32>(mcfg_.q_dim());
    const i32 kv_dim  = static_cast<i32>(mcfg_.kv_dim());
    const i32 d_ff    = static_cast<i32>(mcfg_.d_ff);
    const i32 n_heads = static_cast<i32>(mcfg_.n_heads);
    const i32 n_kv    = static_cast<i32>(mcfg_.n_kv_heads);
    const i32 hd      = static_cast<i32>(mcfg_.head_dim);
    const i32 V       = static_cast<i32>(mcfg_.vocab_size);
    const f32 eps     = mcfg_.rms_norm_eps;
    const f32 scale   = 1.0f / std::sqrt(static_cast<f32>(hd));

    kernels::embedding_forward(d_token_ids_, weights_.embed.as<bf16>(), buf_h0_, B, D, V, stream);

    bf16* h_in  = buf_h0_;
    bf16* h_out = buf_h1_;
    for (u32 l = 0; l < mcfg_.n_layers; ++l) {
        const auto& lw = weights_.layers[l];
        kernels::rmsnorm_forward(h_in, lw.attn_norm.as<bf16>(), buf_x_norm_, nullptr, B, D, eps, stream);

        launch_linear(buf_x_norm_, lw.wq, lw.wq_scale, lw.wq_zero, buf_q_, B, q_dim,  D, stream);
        launch_linear(buf_x_norm_, lw.wk, lw.wk_scale, lw.wk_zero, buf_k_, B, kv_dim, D, stream);
        launch_linear(buf_x_norm_, lw.wv, lw.wv_scale, lw.wv_zero, buf_v_, B, kv_dim, D, stream);

        if (mcfg_.use_qk_norm) {
            kernels::rmsnorm_forward(buf_q_, lw.q_norm.as<bf16>(), buf_q_, nullptr, B * n_heads, hd, eps, stream);
            kernels::rmsnorm_forward(buf_k_, lw.k_norm.as<bf16>(), buf_k_, nullptr, B * n_kv,    hd, eps, stream);
        }

        // Device-side pos_ids, slot_mapping, block_tables, seq_lens => 100% CUDA Graph capture safe!
        kernels::rope_forward(buf_q_, buf_k_, d_pos_ids_, B, 1, n_heads, n_kv, hd, mcfg_.rope_theta, stream);

        kernels::paged_kv_cache_append(
            buf_k_, buf_v_, k_caches_[l], v_caches_[l], d_slot_mapping_,
            B, n_kv, hd, static_cast<i32>(kv_block_size_), stream);

        kernels::flash_decoding_paged(
            buf_q_, k_caches_[l], v_caches_[l], d_block_tables_, d_seq_lens_,
            buf_attn_out_, buf_fd_ws_,
            B, n_heads, n_kv, hd,
            static_cast<i32>(kv_block_size_), static_cast<i32>(max_blocks_per_seq_),
            static_cast<i32>(flash_num_splits_), scale, stream);

        launch_linear(buf_attn_out_, lw.wo, lw.wo_scale, lw.wo_zero, buf_proj_, B, D, q_dim, stream);
        kernels::fused_residual_rmsnorm_forward(h_in, buf_proj_, lw.ffn_norm.as<bf16>(),
                                                buf_h_mid_, buf_x_norm_, nullptr, B, D, eps, stream);

        launch_linear(buf_x_norm_, lw.w_gate, lw.w_gate_scale, lw.w_gate_zero, buf_gate_, B, d_ff, D, stream);
        launch_linear(buf_x_norm_, lw.w_up,   lw.w_up_scale,   lw.w_up_zero,   buf_up_,   B, d_ff, D, stream);
        kernels::swiglu_forward(buf_gate_, buf_up_, buf_swiglu_, static_cast<i64>(B) * d_ff, stream);
        launch_linear(buf_swiglu_, lw.w_down, lw.w_down_scale, lw.w_down_zero, buf_proj_, B, D, d_ff, stream);

        launch_add(buf_h_mid_, buf_proj_, h_out, static_cast<u64>(B) * D, stream);
        std::swap(h_in, h_out);
    }

    kernels::rmsnorm_forward(h_in, weights_.final_norm.as<bf16>(), buf_x_norm_, nullptr, B, D, eps, stream);
    if (B <= 4) {
        kernels::gemv_bf16(buf_x_norm_, weights_.embed.as<bf16>(), buf_logits_, B, V, D, stream);
    } else {
        kernels::gemm_bf16(gemm_ctx_, false, true, B, V, D, 1.0f, buf_x_norm_, D, weights_.embed.as<bf16>(), D, 0.0f, buf_logits_, V, stream);
    }
}

void InferenceEngine::run_decode_batch(u32 B, bool allow_graph) {
    if (!allow_graph || !icfg_.use_cuda_graph) {
        launch_decode_batch_kernels(B, stream_);
        return;
    }

    auto& cg = decode_graphs_[B];
    if (cg.exec != nullptr) {
        FLINT_CUDA_CHECK(cudaGraphLaunch(cg.exec, stream_));
        return;
    }
    if (!cg.warmed) {
        // First execution for this batch size warms up kernels & cuBLAS state
        launch_decode_batch_kernels(B, stream_);
        cg.warmed = true;
        return;
    }

    // Second execution captures the full multi-layer decode DAG into a reusable CUDA Graph
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cudaError_t err = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed);
    if (err == cudaSuccess) {
        launch_decode_batch_kernels(B, stream_);
        err = cudaStreamEndCapture(stream_, &cg.graph);
        if (err == cudaSuccess && cg.graph != nullptr) {
            err = cudaGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0);
            if (err == cudaSuccess && cg.exec != nullptr) {
                FLINT_CUDA_CHECK(cudaGraphLaunch(cg.exec, stream_));
                return;
            }
            cudaGraphDestroy(cg.graph);
            cg.graph = nullptr;
        }
    }
    // Fallback if stream capture is unavailable in a restricted environment
    launch_decode_batch_kernels(B, stream_);
}

i32 InferenceEngine::sample_token_from_logits(bf16* d_logits_row,
                                              const std::vector<i32>& history,
                                              const SamplingParams& sp,
                                              u32 rng_slot) {
    const i32 V = static_cast<i32>(mcfg_.vocab_size);
    if (sp.repetition_penalty > 1.001f && !history.empty()) {
        const i32 hlen = static_cast<i32>(std::min<std::size_t>(history.size(), icfg_.max_seq_len));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_history_, history.data() + (history.size() - hlen),
                                         static_cast<std::size_t>(hlen) * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        kernels::apply_repetition_penalty(d_logits_row, d_history_, hlen, V, sp.repetition_penalty, stream_);
    }

    const float temp = (sp.temperature <= 1e-5f) ? 0.0f : sp.temperature;
    const i32   tk   = (temp == 0.0f) ? 1 : sp.top_k;
    kernels::sample_top_k_top_p_min_p(
        d_logits_row, d_sampled_tokens_ + rng_slot, d_rng_states_ + rng_slot,
        1, V, temp, tk, sp.top_p, sp.min_p, stream_);

    i32 tok_id = 0;
    FLINT_CUDA_CHECK(cudaMemcpyAsync(&tok_id, d_sampled_tokens_ + rng_slot, sizeof(i32), cudaMemcpyDeviceToHost, stream_));
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return tok_id;
}

Status InferenceEngine::forward_prompt_logits_host(const std::vector<u16>& prompt_tokens,
                                                   std::vector<f32>& out_logits_fp32) {
    if (!initialized_) return Status::Error(StatusCode::RUNTIME_ERROR, "InferenceEngine not initialized");
    std::vector<i32> block_table;
    Status st = run_prefill_single(prompt_tokens, block_table, nullptr, &out_logits_fp32);
    free_kv_blocks_vec(block_table);
    return st;
}

GenerationResult InferenceEngine::generate(const std::vector<u16>& prompt_tokens,
                                           const SamplingParams& params,
                                           TokenStreamCallback on_token) {
    GenerationResult res;
    if (!initialized_) {
        res.status = Status::Error(StatusCode::RUNTIME_ERROR, "InferenceEngine not initialized");
        return res;
    }
    if (prompt_tokens.empty()) {
        res.status = Status::Error(StatusCode::INVALID_ARGUMENT, "Prompt tokens cannot be empty");
        return res;
    }

    // Re-seed slot 0 RNG deterministically
    u64 seed_val = params.seed == 0 ? 0x9E3779B97F4A7C15ULL : params.seed;
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_rng_states_, &seed_val, sizeof(u64), cudaMemcpyHostToDevice, stream_));

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<u16> clipped_prompt = prompt_tokens;
    if (clipped_prompt.size() >= icfg_.max_seq_len) {
        clipped_prompt.erase(clipped_prompt.begin(),
                             clipped_prompt.begin() + static_cast<std::ptrdiff_t>(clipped_prompt.size() - icfg_.max_seq_len + 1));
    }

    std::vector<i32> block_table;
    res.status = run_prefill_single(clipped_prompt, block_table, buf_logits_, nullptr);
    if (!res.status.ok()) {
        return res;
    }

    res.stats.prompt_tokens = static_cast<u32>(clipped_prompt.size());
    std::vector<i32> history(clipped_prompt.begin(), clipped_prompt.end());
    Utf8StreamDecoder utf8_dec;

    i32 next_tok = sample_token_from_logits(buf_logits_, history, params, 0);
    const auto t_first = std::chrono::steady_clock::now();
    res.stats.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

    u32 cur_len = static_cast<u32>(clipped_prompt.size());
    std::vector<i32> h_bt_padded(max_blocks_per_seq_, 0);

    for (u32 step = 0; step < params.max_new_tokens; ++step) {
        if (params.stop_on_im_end && next_tok == static_cast<i32>(special_tokens::IM_END)) {
            res.stats.finish_reason = "stop";
            break;
        }
        if (params.stop_on_eot && next_tok == static_cast<i32>(special_tokens::EOT)) {
            res.stats.finish_reason = "stop";
            break;
        }

        const u16 tok_u16 = static_cast<u16>(std::clamp<i32>(next_tok, 0, static_cast<i32>(mcfg_.vocab_size) - 1));
        res.output_tokens.push_back(tok_u16);
        history.push_back(static_cast<i32>(tok_u16));

        if (tok_ != nullptr) {
            std::string piece = utf8_dec.push(tok_->token_bytes(tok_u16));
            if (!piece.empty()) {
                res.text += piece;
                if (on_token && !on_token(tok_u16, piece)) {
                    res.stats.finish_reason = "cancelled";
                    break;
                }
            }
        }

        if (step + 1 >= params.max_new_tokens || cur_len + 1 >= icfg_.max_seq_len) {
            break;
        }

        // Allocate new KV block if crossing a block boundary
        const u32 blk_idx = cur_len / kv_block_size_;
        if (blk_idx >= block_table.size()) {
            i32 phys = -1;
            Status bst = alloc_kv_block(phys);
            if (!bst.ok()) {
                res.stats.finish_reason = "kv_full";
                break;
            }
            block_table.push_back(phys);
        }

        const i32 pos_i32  = static_cast<i32>(cur_len);
        const i32 slot_i32 = block_table[blk_idx] * static_cast<i32>(kv_block_size_) + static_cast<i32>(cur_len % kv_block_size_);
        const i32 seq_len_after = static_cast<i32>(cur_len + 1U);
        std::copy(block_table.begin(), block_table.end(), h_bt_padded.begin());

        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_,    &next_tok,          sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_,      &pos_i32,           sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_slot_mapping_, &slot_i32,          sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_block_tables_, h_bt_padded.data(), max_blocks_per_seq_ * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     &seq_len_after,     sizeof(i32), cudaMemcpyHostToDevice, stream_));

        run_decode_batch(1, icfg_.use_cuda_graph);
        next_tok = sample_token_from_logits(buf_logits_, history, params, 0);
        ++cur_len;
    }

    if (tok_ != nullptr) {
        std::string tail = utf8_dec.flush();
        if (!tail.empty()) {
            res.text += tail;
            if (on_token) on_token(special_tokens::EOT, tail);
        }
    }

    free_kv_blocks_vec(block_table);

    const auto t_end = std::chrono::steady_clock::now();
    res.stats.generated_tokens = static_cast<u32>(res.output_tokens.size());
    res.stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
    const double decode_s = std::chrono::duration<double>(t_end - t_first).count();
    res.stats.decode_tok_s = (res.stats.generated_tokens > 1 && decode_s > 1e-6)
                           ? static_cast<double>(res.stats.generated_tokens - 1) / decode_s
                           : (res.stats.total_ms > 0.0 ? static_cast<double>(res.stats.generated_tokens) / (res.stats.total_ms / 1000.0) : 0.0);
    return res;
}

void InferenceEngine::start_scheduler() {
    if (sched_running_.exchange(true)) return;
    sched_thread_ = std::thread(&InferenceEngine::scheduler_loop, this);
}

void InferenceEngine::stop_scheduler() {
    if (!sched_running_.exchange(false)) return;
    sched_cv_.notify_all();
    if (sched_thread_.joinable()) {
        sched_thread_.join();
    }
}

GenerationResult InferenceEngine::submit_and_wait(const GenerationRequest& req) {
    if (!sched_running_.load()) {
        return generate(req.prompt_tokens, req.sampling, req.on_token);
    }

    ActiveSlot slot;
    slot.occupied      = true;
    slot.req_id        = next_req_id_.fetch_add(1);
    slot.prompt_tokens = req.prompt_tokens;
    slot.sampling      = req.sampling;
    slot.on_token      = req.on_token;
    slot.t_submit      = std::chrono::steady_clock::now();
    slot.done_mu       = std::make_shared<std::mutex>();
    slot.done_cv       = std::make_shared<std::condition_variable>();
    slot.done_flag     = std::make_shared<bool>(false);
    slot.result_out    = std::make_shared<GenerationResult>();

    auto mu   = slot.done_mu;
    auto cv   = slot.done_cv;
    auto flag = slot.done_flag;
    auto res  = slot.result_out;

    {
        std::lock_guard<std::mutex> lk(sched_mu_);
        pending_queue_.push_back(std::move(slot));
    }
    sched_cv_.notify_one();

    std::unique_lock<std::mutex> ulk(*mu);
    cv->wait(ulk, [&]() { return *flag; });
    return *res;
}

void InferenceEngine::scheduler_loop() {
    const u32 max_B = icfg_.max_batch_size;
    std::vector<ActiveSlot> active;
    active.reserve(max_B);

    std::vector<i32> h_toks(max_B), h_pos(max_B), h_slots(max_B), h_seqlens(max_B);
    std::vector<i32> h_bts(static_cast<std::size_t>(max_B) * max_blocks_per_seq_, 0);

    auto finish_slot = [&](ActiveSlot& s, const std::string& reason, Status st) {
        if (tok_ != nullptr) {
            std::string tail = s.utf8_dec.flush();
            if (!tail.empty()) {
                s.full_text += tail;
                if (s.on_token) s.on_token(special_tokens::EOT, tail);
            }
        }
        free_kv_blocks_vec(s.block_table);
        const auto t_end = std::chrono::steady_clock::now();
        s.stats.generated_tokens = static_cast<u32>(s.generated_tokens.size());
        s.stats.total_ms = std::chrono::duration<double, std::milli>(t_end - s.t_submit).count();
        const double dec_s = s.first_tok_done ? std::chrono::duration<double>(t_end - s.t_first_tok).count() : 0.0;
        s.stats.decode_tok_s = (s.stats.generated_tokens > 1 && dec_s > 1e-6)
                             ? static_cast<double>(s.stats.generated_tokens - 1) / dec_s : 0.0;
        s.stats.finish_reason = reason;

        s.result_out->text          = std::move(s.full_text);
        s.result_out->output_tokens = std::move(s.generated_tokens);
        s.result_out->stats         = s.stats;
        s.result_out->status        = std::move(st);

        {
            std::lock_guard<std::mutex> lk(*s.done_mu);
            *s.done_flag = true;
        }
        s.done_cv->notify_one();
    };

    while (sched_running_.load() || !active.empty()) {
        // Admit waiting requests up to max_B (Continuous Batching admission)
        {
            std::unique_lock<std::mutex> lk(sched_mu_);
            if (active.empty() && pending_queue_.empty()) {
                sched_cv_.wait(lk, [&]() { return !sched_running_.load() || !pending_queue_.empty(); });
                if (!sched_running_.load() && pending_queue_.empty()) break;
            }
            while (active.size() < max_B && !pending_queue_.empty()) {
                ActiveSlot s = std::move(pending_queue_.front());
                pending_queue_.pop_front();
                lk.unlock();

                if (s.prompt_tokens.empty()) {
                    finish_slot(s, "error", Status::Error(StatusCode::INVALID_ARGUMENT, "Empty prompt"));
                } else {
                    if (s.prompt_tokens.size() >= icfg_.max_seq_len) {
                        s.prompt_tokens.erase(
                            s.prompt_tokens.begin(),
                            s.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(s.prompt_tokens.size() - icfg_.max_seq_len + 1));
                    }
                    Status pst = run_prefill_single(s.prompt_tokens, s.block_table, buf_logits_, nullptr);
                    if (!pst.ok()) {
                        finish_slot(s, "error", pst);
                    } else {
                        s.stats.prompt_tokens = static_cast<u32>(s.prompt_tokens.size());
                        s.cur_seq_len = static_cast<u32>(s.prompt_tokens.size());
                        s.history_tokens.assign(s.prompt_tokens.begin(), s.prompt_tokens.end());

                        const u32 rng_slot = static_cast<u32>(active.size());
                        u64 seed_val = s.sampling.seed ^ (s.req_id * 0x9E3779B97F4A7C15ULL);
                        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_rng_states_ + rng_slot, &seed_val, sizeof(u64), cudaMemcpyHostToDevice, stream_));

                        i32 first_tok = sample_token_from_logits(buf_logits_, s.history_tokens, s.sampling, rng_slot);
                        s.t_first_tok = std::chrono::steady_clock::now();
                        s.first_tok_done = true;
                        s.stats.ttft_ms = std::chrono::duration<double, std::milli>(s.t_first_tok - s.t_submit).count();

                        bool stop = (s.sampling.stop_on_im_end && first_tok == static_cast<i32>(special_tokens::IM_END)) ||
                                    (s.sampling.stop_on_eot    && first_tok == static_cast<i32>(special_tokens::EOT));
                        if (stop || s.sampling.max_new_tokens == 0) {
                            finish_slot(s, "stop", Status::Ok());
                        } else {
                            u16 t16 = static_cast<u16>(std::clamp<i32>(first_tok, 0, static_cast<i32>(mcfg_.vocab_size) - 1));
                            s.generated_tokens.push_back(t16);
                            s.history_tokens.push_back(static_cast<i32>(t16));
                            s.next_input_token = static_cast<i32>(t16);
                            bool cont = true;
                            if (tok_ != nullptr) {
                                std::string piece = s.utf8_dec.push(tok_->token_bytes(t16));
                                if (!piece.empty()) {
                                    s.full_text += piece;
                                    if (s.on_token) cont = s.on_token(t16, piece);
                                }
                            }
                            if (!cont || s.generated_tokens.size() >= s.sampling.max_new_tokens || s.cur_seq_len + 1 >= icfg_.max_seq_len) {
                                finish_slot(s, cont ? "length" : "cancelled", Status::Ok());
                            } else {
                                active.push_back(std::move(s));
                            }
                        }
                    }
                }
                lk.lock();
            }
        }

        if (active.empty()) continue;

        // Run one batched decode iteration across all active requests (CUDA Graph accelerated!)
        const u32 B = static_cast<u32>(active.size());
        std::fill(h_bts.begin(), h_bts.begin() + static_cast<std::ptrdiff_t>(B * max_blocks_per_seq_), 0);

        std::vector<u32> valid_indices;
        valid_indices.reserve(B);
        for (u32 b = 0; b < B; ++b) {
            auto& s = active[b];
            const u32 blk_idx = s.cur_seq_len / kv_block_size_;
            if (blk_idx >= s.block_table.size()) {
                i32 phys = -1;
                if (!alloc_kv_block(phys).ok()) {
                    finish_slot(s, "kv_full", Status::Ok());
                    s.occupied = false;
                    continue;
                }
                s.block_table.push_back(phys);
            }
            const u32 idx = static_cast<u32>(valid_indices.size());
            h_toks[idx]    = s.next_input_token;
            h_pos[idx]     = static_cast<i32>(s.cur_seq_len);
            h_slots[idx]   = s.block_table[blk_idx] * static_cast<i32>(kv_block_size_) + static_cast<i32>(s.cur_seq_len % kv_block_size_);
            h_seqlens[idx] = static_cast<i32>(s.cur_seq_len + 1U);
            std::copy(s.block_table.begin(), s.block_table.end(), h_bts.begin() + static_cast<std::ptrdiff_t>(idx * max_blocks_per_seq_));
            valid_indices.push_back(b);
        }

        const u32 eff_B = static_cast<u32>(valid_indices.size());
        if (eff_B > 0) {
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_,    h_toks.data(),    eff_B * sizeof(i32), cudaMemcpyHostToDevice, stream_));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_,      h_pos.data(),     eff_B * sizeof(i32), cudaMemcpyHostToDevice, stream_));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_slot_mapping_, h_slots.data(),   eff_B * sizeof(i32), cudaMemcpyHostToDevice, stream_));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_block_tables_, h_bts.data(),     eff_B * max_blocks_per_seq_ * sizeof(i32), cudaMemcpyHostToDevice, stream_));
            FLINT_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     h_seqlens.data(), eff_B * sizeof(i32), cudaMemcpyHostToDevice, stream_));

            run_decode_batch(eff_B, icfg_.use_cuda_graph);

            for (u32 idx = 0; idx < eff_B; ++idx) {
                auto& s = active[valid_indices[idx]];
                s.cur_seq_len += 1;
                bf16* row_logits = buf_logits_ + static_cast<u64>(idx) * mcfg_.vocab_size;
                i32 next_tok = sample_token_from_logits(row_logits, s.history_tokens, s.sampling, idx);

                bool stop = (s.sampling.stop_on_im_end && next_tok == static_cast<i32>(special_tokens::IM_END)) ||
                            (s.sampling.stop_on_eot    && next_tok == static_cast<i32>(special_tokens::EOT));
                if (stop) {
                    finish_slot(s, "stop", Status::Ok());
                    s.occupied = false;
                    continue;
                }

                u16 t16 = static_cast<u16>(std::clamp<i32>(next_tok, 0, static_cast<i32>(mcfg_.vocab_size) - 1));
                s.generated_tokens.push_back(t16);
                s.history_tokens.push_back(static_cast<i32>(t16));
                s.next_input_token = static_cast<i32>(t16);

                bool cont = true;
                if (tok_ != nullptr) {
                    std::string piece = s.utf8_dec.push(tok_->token_bytes(t16));
                    if (!piece.empty()) {
                        s.full_text += piece;
                        if (s.on_token) cont = s.on_token(t16, piece);
                    }
                }
                if (!cont || s.generated_tokens.size() >= s.sampling.max_new_tokens || s.cur_seq_len + 1 >= icfg_.max_seq_len) {
                    finish_slot(s, cont ? "length" : "cancelled", Status::Ok());
                    s.occupied = false;
                }
            }
        }

        // Compact finished slots immediately so waiting requests enter on the next iteration
        active.erase(std::remove_if(active.begin(), active.end(),
                                    [](const ActiveSlot& s) { return !s.occupied; }),
                     active.end());
    }
}

Status InferenceEngine::benchmark(u32 batch_size, u32 prompt_len, u32 decode_steps, bool use_graph, BenchMetrics& out) {
    constexpr u32 kWarmupSteps = 3;
    if (!initialized_) return Status::Error(StatusCode::RUNTIME_ERROR, "InferenceEngine not initialized");
    if (batch_size == 0 || batch_size > icfg_.max_batch_size || prompt_len == 0 ||
        static_cast<u64>(prompt_len) + static_cast<u64>(decode_steps) + kWarmupSteps >= icfg_.max_seq_len) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "Invalid benchmark dimensions (exceeds max_seq_len including warmup)");
    }

    out = BenchMetrics{};
    out.batch_size      = batch_size;
    out.prompt_len      = prompt_len;
    out.decode_steps    = decode_steps;
    out.cuda_graph_used = use_graph && icfg_.use_cuda_graph;

    std::vector<u16> prompt(prompt_len, 42);
    std::vector<std::vector<i32>> bts(batch_size);

    // 1. Measure Prefill (single prompt TTFT + batched prefill)
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto tp0 = std::chrono::steady_clock::now();
    for (u32 b = 0; b < batch_size; ++b) {
        Status st = run_prefill_single(prompt, bts[b], buf_logits_ + static_cast<u64>(b) * mcfg_.vocab_size, nullptr);
        if (!st.ok()) {
            for (auto& bt : bts) free_kv_blocks_vec(bt);
            return st;
        }
    }
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto tp1 = std::chrono::steady_clock::now();
    out.prefill_ms    = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    out.ttft_ms       = out.prefill_ms / static_cast<double>(batch_size);
    out.prefill_tok_s = static_cast<double>(static_cast<u64>(batch_size) * prompt_len) / (out.prefill_ms / 1000.0);

    // 2. Warmup 3 decode steps (ensures CUDA Graph is captured before timed window)
    std::vector<i32> h_toks(batch_size, 42), h_pos(batch_size), h_slots(batch_size), h_seqlens(batch_size);
    std::vector<i32> h_bts(static_cast<std::size_t>(batch_size) * max_blocks_per_seq_, 0);
    u32 cur_len = prompt_len;

    auto step_once = [&]() -> Status {
        std::fill(h_bts.begin(), h_bts.end(), 0);
        for (u32 b = 0; b < batch_size; ++b) {
            const u32 blk_idx = cur_len / kv_block_size_;
            if (blk_idx >= bts[b].size()) {
                i32 phys = -1;
                Status st = alloc_kv_block(phys);
                if (!st.ok()) return st;
                bts[b].push_back(phys);
            }
            h_pos[b]     = static_cast<i32>(cur_len);
            h_slots[b]   = bts[b][blk_idx] * static_cast<i32>(kv_block_size_) + static_cast<i32>(cur_len % kv_block_size_);
            h_seqlens[b] = static_cast<i32>(cur_len + 1U);
            std::copy(bts[b].begin(), bts[b].end(), h_bts.begin() + static_cast<std::ptrdiff_t>(b * max_blocks_per_seq_));
        }
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_,    h_toks.data(),    batch_size * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_pos_ids_,      h_pos.data(),     batch_size * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_slot_mapping_, h_slots.data(),   batch_size * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_block_tables_, h_bts.data(),     batch_size * max_blocks_per_seq_ * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(d_seq_lens_,     h_seqlens.data(), batch_size * sizeof(i32), cudaMemcpyHostToDevice, stream_));
        run_decode_batch(batch_size, use_graph);
        ++cur_len;
        return Status::Ok();
    };

    for (u32 w = 0; w < kWarmupSteps; ++w) {
        Status st = step_once();
        if (!st.ok()) { for (auto& bt : bts) free_kv_blocks_vec(bt); return st; }
    }
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));

    // 3. Timed decode window
    const auto td0 = std::chrono::steady_clock::now();
    for (u32 s = 0; s < decode_steps; ++s) {
        Status st = step_once();
        if (!st.ok()) { for (auto& bt : bts) free_kv_blocks_vec(bt); return st; }
    }
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto td1 = std::chrono::steady_clock::now();

    out.decode_ms    = std::chrono::duration<double, std::milli>(td1 - td0).count();
    out.decode_tok_s = static_cast<double>(static_cast<u64>(batch_size) * decode_steps) / (out.decode_ms / 1000.0);

    const GpuSnapshot snap = guard_.query();
    out.vram_mb = snap.nvml_available && snap.self_vram_bytes > 0
                ? static_cast<double>(snap.self_vram_bytes) / static_cast<double>(MiB)
                : static_cast<double>(arena_.peak_bytes()) / static_cast<double>(MiB);

    for (auto& bt : bts) free_kv_blocks_vec(bt);
    return Status::Ok();
}

} // namespace flint
