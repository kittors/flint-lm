#pragma once

#include "flint/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace flint::kernels::detail {

constexpr int WARP_SIZE = 32;

__host__ __device__ inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

__host__ __device__ inline int64_t ceil_div64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

// 128-bit vectorized container holding 8x BF16 elements
struct alignas(16) Bf16Vec8 {
    __nv_bfloat162 v[4];
};

static_assert(sizeof(Bf16Vec8) == 16, "Bf16Vec8 must be 16 bytes");

__device__ __forceinline__ Bf16Vec8 load_bf16x8(const __nv_bfloat16* ptr) {
    Bf16Vec8 res;
    *reinterpret_cast<uint4*>(&res) = *reinterpret_cast<const uint4*>(ptr);
    return res;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const Bf16Vec8& val) {
    *reinterpret_cast<uint4*>(ptr) = *reinterpret_cast<const uint4*>(&val);
}

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL;
}

__host__ inline bool is_aligned_16_host(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

// Block reduction (supports up to 1024 threads / 32 warps).
// Caller provides shared memory float smem[32].
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    float res = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        res = warp_reduce_sum(res);
        if (lane == 0) {
            smem[0] = res;
        }
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    val = warp_reduce_max(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    float res = (threadIdx.x < num_warps) ? smem[lane] : -FLT_MAX;
    if (wid == 0) {
        res = warp_reduce_max(res);
        if (lane == 0) {
            smem[0] = res;
        }
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

struct OnlineSoftmaxState {
    float max_val;
    float sum_exp;
};

__device__ __forceinline__ OnlineSoftmaxState online_softmax_merge(
    OnlineSoftmaxState a,
    OnlineSoftmaxState b) {
    if (a.sum_exp == 0.0f) return b;
    if (b.sum_exp == 0.0f) return a;
    if (a.max_val >= b.max_val) {
        return {a.max_val, a.sum_exp + b.sum_exp * expf(b.max_val - a.max_val)};
    } else {
        return {b.max_val, b.sum_exp + a.sum_exp * expf(a.max_val - b.max_val)};
    }
}

__device__ __forceinline__ OnlineSoftmaxState warp_reduce_online_softmax(OnlineSoftmaxState s) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        OnlineSoftmaxState other;
        other.max_val = __shfl_xor_sync(0xFFFFFFFFU, s.max_val, offset);
        other.sum_exp = __shfl_xor_sync(0xFFFFFFFFU, s.sum_exp, offset);
        s = online_softmax_merge(s, other);
    }
    return s;
}

__device__ __forceinline__ OnlineSoftmaxState block_reduce_online_softmax(
    OnlineSoftmaxState s,
    float* smem_max,
    float* smem_sum) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    s = warp_reduce_online_softmax(s);
    if (lane == 0) {
        smem_max[wid] = s.max_val;
        smem_sum[wid] = s.sum_exp;
    }
    __syncthreads();

    OnlineSoftmaxState res{-FLT_MAX, 0.0f};
    if (wid == 0) {
        if (lane < num_warps) {
            res.max_val = smem_max[lane];
            res.sum_exp = smem_sum[lane];
        }
        res = warp_reduce_online_softmax(res);
        if (lane == 0) {
            smem_max[0] = res.max_val;
            smem_sum[0] = res.sum_exp;
        }
    }
    __syncthreads();
    const OnlineSoftmaxState out{smem_max[0], smem_sum[0]};
    __syncthreads();
    return out;
}

} // namespace flint::kernels::detail
