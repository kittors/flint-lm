#pragma once

#include "flint/types.hpp"

#include <array>
#include <cassert>

namespace flint {

enum class DeviceType : u8 {
    CPU  = 0,
    CUDA = 1
};

// Lightweight non-owning tensor view (zero dynamic allocations; arena-friendly)
struct TensorView {
    void*  data = nullptr;
    DType  dtype = DType::BF16;
    DeviceType device = DeviceType::CUDA;
    u32    ndim = 0;
    std::array<u64, 4> shape{0, 0, 0, 0};
    std::array<u64, 4> strides{0, 0, 0, 0}; // Element strides (row-major by default)

    static TensorView make_contiguous(void* ptr, DType dt, DeviceType dev,
                                      u64 d0, u64 d1 = 0, u64 d2 = 0, u64 d3 = 0) noexcept {
        TensorView t;
        t.data   = ptr;
        t.dtype  = dt;
        t.device = dev;
        if (d3 > 0) {
            t.ndim    = 4;
            t.shape   = {d0, d1, d2, d3};
            t.strides = {d1 * d2 * d3, d2 * d3, d3, 1};
        } else if (d2 > 0) {
            t.ndim    = 3;
            t.shape   = {d0, d1, d2, 0};
            t.strides = {d1 * d2, d2, 1, 0};
        } else if (d1 > 0) {
            t.ndim    = 2;
            t.shape   = {d0, d1, 0, 0};
            t.strides = {d1, 1, 0, 0};
        } else if (d0 > 0) {
            t.ndim    = 1;
            t.shape   = {d0, 0, 0, 0};
            t.strides = {1, 0, 0, 0};
        }
        return t;
    }

    u64 numel() const noexcept {
        if (ndim == 0) return 0;
        u64 n = 1;
        for (u32 i = 0; i < ndim; ++i) {
            n *= shape[i];
        }
        return n;
    }

    u64 nbytes() const noexcept {
        return dtype_bytes_for_numel(dtype, numel());
    }

    bool empty() const noexcept { return data == nullptr || numel() == 0; }

    template <typename T>
    T* as() noexcept {
        return static_cast<T*>(data);
    }

    template <typename T>
    const T* as() const noexcept {
        return static_cast<const T*>(data);
    }

    bool is_contiguous() const noexcept {
        if (ndim == 0) return true;
        u64 expected = 1;
        for (i32 i = static_cast<i32>(ndim) - 1; i >= 0; --i) {
            if (strides[static_cast<std::size_t>(i)] != expected) return false;
            expected *= shape[static_cast<std::size_t>(i)];
        }
        return true;
    }
};

// Static VRAM budget accounting summary (filled by engine-core's MemoryArena)
struct VramAllocationBreakdown {
    u64 weights_bf16_bytes = 0;
    u64 master_fp32_bytes  = 0;
    u64 grads_fp32_bytes   = 0;
    u64 optimizer_mv_bytes = 0;
    u64 activations_bytes  = 0;
    u64 kv_cache_bytes     = 0;
    u64 workspace_bytes    = 0;

    u64 total_bytes() const noexcept {
        return weights_bf16_bytes + master_fp32_bytes + grads_fp32_bytes
             + optimizer_mv_bytes + activations_bytes + kv_cache_bytes
             + workspace_bytes;
    }
};

} // namespace flint
