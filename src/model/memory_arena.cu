#include "memory_arena.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <sstream>

namespace flint {

MemoryArena::~MemoryArena() {
    release();
}

Status MemoryArena::init(u64 capacity_bytes, const NvmlGuard* guard, bool zero_init) {
    release();
    if (capacity_bytes == 0) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "MemoryArena capacity_bytes must be > 0");
    }

    const u64 aligned_cap = align_up(capacity_bytes, TENSOR_ALIGNMENT);

    // Enforce hard production safety ceiling even if no NvmlGuard was passed.
    if (guard != nullptr) {
        Status st = guard->check_allocation_allowed(aligned_cap, 0);
        if (!st.ok()) {
            return st;
        }
    } else if (aligned_cap > HARD_VRAM_LIMIT_BYTES) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "Requested MemoryArena %.2f MiB exceeds hard cap %.2f MiB (15 GiB)",
                      static_cast<double>(aligned_cap) / static_cast<double>(MiB),
                      static_cast<double>(HARD_VRAM_LIMIT_BYTES) / static_cast<double>(MiB));
        return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, buf);
    }

    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, static_cast<std::size_t>(aligned_cap));
    if (err != cudaSuccess) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cudaMalloc(%.2f MiB) failed: %s",
                      static_cast<double>(aligned_cap) / static_cast<double>(MiB),
                      cudaGetErrorString(err));
        return Status::Error(StatusCode::CUDA_ERROR, buf);
    }

    if (zero_init) {
        err = cudaMemset(ptr, 0, static_cast<std::size_t>(aligned_cap));
        if (err != cudaSuccess) {
            cudaFree(ptr);
            return Status::Error(StatusCode::CUDA_ERROR,
                                 std::string("cudaMemset failed: ") + cudaGetErrorString(err));
        }
    }

    base_           = static_cast<u8*>(ptr);
    capacity_bytes_ = aligned_cap;
    offset_         = 0;
    peak_bytes_     = 0;
    breakdown_      = VramAllocationBreakdown{};
    records_.clear();
    return Status::Ok();
}

void MemoryArena::release() {
    if (base_ != nullptr) {
        cudaFree(base_);
        base_ = nullptr;
    }
    capacity_bytes_ = 0;
    offset_         = 0;
    peak_bytes_     = 0;
    breakdown_      = VramAllocationBreakdown{};
    records_.clear();
}

void MemoryArena::add_breakdown(VramCategory cat, u64 bytes) noexcept {
    switch (cat) {
        case VramCategory::WeightsBF16: breakdown_.weights_bf16_bytes += bytes; break;
        case VramCategory::MasterFP32:  breakdown_.master_fp32_bytes  += bytes; break;
        case VramCategory::GradsFP32:   breakdown_.grads_fp32_bytes   += bytes; break;
        case VramCategory::OptimizerMV: breakdown_.optimizer_mv_bytes += bytes; break;
        case VramCategory::Activations: breakdown_.activations_bytes  += bytes; break;
        case VramCategory::KVCache:     breakdown_.kv_cache_bytes     += bytes; break;
        case VramCategory::Workspace:   breakdown_.workspace_bytes    += bytes; break;
    }
}

Status MemoryArena::allocate(const std::string& name, VramCategory category, u64 bytes, void** out_ptr) {
    if (base_ == nullptr) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "MemoryArena not initialized");
    }
    if (out_ptr == nullptr) {
        return Status::Error(StatusCode::INVALID_ARGUMENT, "MemoryArena::allocate out_ptr is null");
    }
    if (bytes == 0) {
        *out_ptr = nullptr;
        return Status::Ok();
    }

    const u64 aligned_off  = align_up(offset_, TENSOR_ALIGNMENT);
    const u64 aligned_size = align_up(bytes, TENSOR_ALIGNMENT);
    if (aligned_off + aligned_size > capacity_bytes_) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "VRAM budget exceeded allocating '%s' (%.2f MiB): used=%.2f MiB, cap=%.2f MiB",
                      name.c_str(),
                      static_cast<double>(aligned_size) / static_cast<double>(MiB),
                      static_cast<double>(aligned_off) / static_cast<double>(MiB),
                      static_cast<double>(capacity_bytes_) / static_cast<double>(MiB));
        return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, buf);
    }

    *out_ptr = base_ + aligned_off;
    offset_  = aligned_off + aligned_size;
    if (offset_ > peak_bytes_) {
        peak_bytes_ = offset_;
    }

    add_breakdown(category, aligned_size);
    records_.push_back(AllocationRecord{name, category, aligned_off, aligned_size});
    return Status::Ok();
}

Status MemoryArena::alloc_tensor(const std::string& name, VramCategory category, DType dt,
                                 u64 d0, u64 d1, u64 d2, u64 d3, TensorView& out_view) {
    TensorView tmp = TensorView::make_contiguous(nullptr, dt, DeviceType::CUDA, d0, d1, d2, d3);
    void* ptr = nullptr;
    Status st = allocate(name, category, tmp.nbytes(), &ptr);
    if (!st.ok()) {
        return st;
    }
    tmp.data = ptr;
    out_view = tmp;
    return Status::Ok();
}

void MemoryArena::reset_to(u64 saved_offset) noexcept {
    if (saved_offset <= offset_) {
        offset_ = saved_offset;
        while (!records_.empty() && records_.back().offset >= saved_offset) {
            const auto& r = records_.back();
            switch (r.category) {
                case VramCategory::WeightsBF16: breakdown_.weights_bf16_bytes -= r.bytes; break;
                case VramCategory::MasterFP32:  breakdown_.master_fp32_bytes  -= r.bytes; break;
                case VramCategory::GradsFP32:   breakdown_.grads_fp32_bytes   -= r.bytes; break;
                case VramCategory::OptimizerMV: breakdown_.optimizer_mv_bytes -= r.bytes; break;
                case VramCategory::Activations: breakdown_.activations_bytes  -= r.bytes; break;
                case VramCategory::KVCache:     breakdown_.kv_cache_bytes     -= r.bytes; break;
                case VramCategory::Workspace:   breakdown_.workspace_bytes    -= r.bytes; break;
            }
            records_.pop_back();
        }
    }
}

std::string MemoryArena::format_report(const std::string& title) const {
    auto to_mb = [](u64 b) { return static_cast<double>(b) / static_cast<double>(MiB); };
    char buf[1024];
    std::snprintf(
        buf, sizeof(buf),
        "[%s] Capacity: %.2f MiB | Used: %.2f MiB | Peak: %.2f MiB (%.1f%%)\n"
        "  Weights(BF16) : %8.2f MiB | Master(FP32)  : %8.2f MiB\n"
        "  Grads(FP32)   : %8.2f MiB | Optimizer(m/v): %8.2f MiB\n"
        "  Activations   : %8.2f MiB | KV Cache      : %8.2f MiB\n"
        "  Workspace     : %8.2f MiB | Records       : %zu",
        title.c_str(),
        to_mb(capacity_bytes_), to_mb(offset_), to_mb(peak_bytes_),
        capacity_bytes_ > 0 ? (100.0 * static_cast<double>(peak_bytes_) / static_cast<double>(capacity_bytes_)) : 0.0,
        to_mb(breakdown_.weights_bf16_bytes), to_mb(breakdown_.master_fp32_bytes),
        to_mb(breakdown_.grads_fp32_bytes),   to_mb(breakdown_.optimizer_mv_bytes),
        to_mb(breakdown_.activations_bytes),  to_mb(breakdown_.kv_cache_bytes),
        to_mb(breakdown_.workspace_bytes),    records_.size());
    return std::string(buf);
}

} // namespace flint
