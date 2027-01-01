#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// ============================================================================
// Bandwidth-Bound Decode GEMV: y[M, N] = x[M, K] @ W[N, K]^T
// ============================================================================

template <int M_BATCH, int WARPS_PER_BLOCK>
__global__ void gemv_bf16_vec8_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ W,
    bf16* __restrict__ y,
    int M,
    int N,
    int K,
    int m_offset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int row           = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (row >= N) return;

    const int k_vec8 = K >> 3;
    const bf16* w_row = W + static_cast<int64_t>(row) * K;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vec8; kv += 32) {
        const int col = kv << 3;
        const detail::Bf16Vec8 w_pack = detail::load_bf16x8(w_row + col);
        float2 wf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf[j] = __bfloat1622float2(w_pack.v[j]);
        }

#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const int gm = m_offset + m;
            if (gm < M) {
                const detail::Bf16Vec8 x_pack =
                    detail::load_bf16x8(x + static_cast<int64_t>(gm) * K + col);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x_pack.v[j]);
                    acc[m] = fmaf(xf.x, wf[j].x, acc[m]);
                    acc[m] = fmaf(xf.y, wf[j].y, acc[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const int gm = m_offset + m;
        if (gm < M) {
            const float sum = detail::warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y[static_cast<int64_t>(gm) * N + row] = detail::f32_to_bf16(sum);
            }
        }
    }
}

__global__ void gemv_bf16_scalar_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ W,
    bf16* __restrict__ y,
    int M,
    int N,
    int K) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = warp_id % N;
    const int m       = warp_id / N;
    if (m >= M) return;

    const bf16* x_row = x + static_cast<int64_t>(m) * K;
    const bf16* w_row = W + static_cast<int64_t>(row) * K;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(detail::bf16_to_f32(x_row[k]), detail::bf16_to_f32(w_row[k]), acc);
    }
    acc = detail::warp_reduce_sum(acc);
    if (lane == 0) {
        y[static_cast<int64_t>(m) * N + row] = detail::f32_to_bf16(acc);
    }
}

// ============================================================================
// INT8 Per-Channel Decode GEMV (128-bit int4 = 16x int8 loads per thread!)
// ============================================================================

template <int M_BATCH, int WARPS_PER_BLOCK>
__global__ void gemv_int8_vec16_kernel(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scales,
    bf16* __restrict__ y,
    int M,
    int N,
    int K,
    int m_offset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int row           = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (row >= N) return;

    const int k_vec16 = K >> 4;
    const int4* w_row_i4 = reinterpret_cast<const int4*>(W_q + static_cast<int64_t>(row) * K);

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vec16; kv += 32) {
        const int col = kv << 4;
        const int4 packed = w_row_i4[kv];
        const int8_t* q16 = reinterpret_cast<const int8_t*>(&packed);

#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const int gm = m_offset + m;
            if (gm < M) {
                const detail::Bf16Vec8 x0 = detail::load_bf16x8(x + static_cast<int64_t>(gm) * K + col);
                const detail::Bf16Vec8 x1 = detail::load_bf16x8(x + static_cast<int64_t>(gm) * K + col + 8);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f0 = __bfloat1622float2(x0.v[j]);
                    const float2 f1 = __bfloat1622float2(x1.v[j]);
                    acc[m] = fmaf(f0.x, static_cast<float>(q16[j * 2]),     acc[m]);
                    acc[m] = fmaf(f0.y, static_cast<float>(q16[j * 2 + 1]), acc[m]);
                    acc[m] = fmaf(f1.x, static_cast<float>(q16[8 + j * 2]),     acc[m]);
                    acc[m] = fmaf(f1.y, static_cast<float>(q16[8 + j * 2 + 1]), acc[m]);
                }
            }
        }
    }

    const float scale = scales[row];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const int gm = m_offset + m;
        if (gm < M) {
            const float sum = detail::warp_reduce_sum(acc[m]) * scale;
            if (lane == 0) {
                y[static_cast<int64_t>(gm) * N + row] = detail::f32_to_bf16(sum);
            }
        }
    }
}

__global__ void gemv_int8_scalar_kernel(
    const bf16* __restrict__ x,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scales,
    bf16* __restrict__ y,
    int M,
    int N,
    int K) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = warp_id % N;
    const int m       = warp_id / N;
    if (m >= M) return;

    const bf16* x_row   = x + static_cast<int64_t>(m) * K;
    const int8_t* w_row = W_q + static_cast<int64_t>(row) * K;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(detail::bf16_to_f32(x_row[k]), static_cast<float>(w_row[k]), acc);
    }
    acc = detail::warp_reduce_sum(acc) * scales[row];
    if (lane == 0) {
        y[static_cast<int64_t>(m) * N + row] = detail::f32_to_bf16(acc);
    }
}

// ============================================================================
// W4A16 Group-Wise Decode GEMV (Fast Algebraic Factored Dequant + 64-bit Loads!)
// Uses algebraic factorization:
//   sum_{i in word} ((q_i - z) * s) * x_i = s * (sum(q_i * x_i) - z * sum(x_i))
// Eliminates per-weight subtraction & multiplication inside the inner FMA loop!
// ============================================================================

__device__ __forceinline__ float fast_u4_to_f32(uint32_t q4) {
    // IEEE-754 float magic: 0x4B400000 | q4 == 12582912.0f + q4 (exact for 0..15)
    return __uint_as_float(0x4B400000U | q4) - 12582912.0f;
}

template <int M_BATCH, int WARPS_PER_BLOCK, bool HAS_ZEROS>
__global__ void gemv_w4a16_vec16_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const bf16* __restrict__ scales,
    const bf16* __restrict__ zeros,
    bf16* __restrict__ y,
    int M,
    int N,
    int K,
    int group_size,
    int m_offset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int row           = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (row >= N) return;

    const int k_vec16        = K >> 4;
    const int num_groups     = K / group_size;
    const int vec16_per_grp  = group_size >> 4;

    const uint2* wp_row = reinterpret_cast<const uint2*>(W_packed + static_cast<int64_t>(row) * (K >> 3));
    const bf16* sc_row  = scales + static_cast<int64_t>(row) * num_groups;
    const bf16* zp_row  = HAS_ZEROS ? (zeros + static_cast<int64_t>(row) * num_groups) : nullptr;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vec16; kv += 32) {
        const int col = kv << 4;
        const int g   = kv / vec16_per_grp;
        const float s = detail::bf16_to_f32(sc_row[g]);
        const float z = HAS_ZEROS ? detail::bf16_to_f32(zp_row[g]) : 8.0f;

        const uint2 words = wp_row[kv];
        const uint32_t w0 = words.x;
        const uint32_t w1 = words.y;

        const float q0 = fast_u4_to_f32(w0 & 0xFU);
        const float q1 = fast_u4_to_f32((w0 >> 4) & 0xFU);
        const float q2 = fast_u4_to_f32((w0 >> 8) & 0xFU);
        const float q3 = fast_u4_to_f32((w0 >> 12) & 0xFU);
        const float q4 = fast_u4_to_f32((w0 >> 16) & 0xFU);
        const float q5 = fast_u4_to_f32((w0 >> 20) & 0xFU);
        const float q6 = fast_u4_to_f32((w0 >> 24) & 0xFU);
        const float q7 = fast_u4_to_f32((w0 >> 28) & 0xFU);

        const float q8  = fast_u4_to_f32(w1 & 0xFU);
        const float q9  = fast_u4_to_f32((w1 >> 4) & 0xFU);
        const float q10 = fast_u4_to_f32((w1 >> 8) & 0xFU);
        const float q11 = fast_u4_to_f32((w1 >> 12) & 0xFU);
        const float q12 = fast_u4_to_f32((w1 >> 16) & 0xFU);
        const float q13 = fast_u4_to_f32((w1 >> 20) & 0xFU);
        const float q14 = fast_u4_to_f32((w1 >> 24) & 0xFU);
        const float q15 = fast_u4_to_f32((w1 >> 28) & 0xFU);

#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const int gm = m_offset + m;
            if (gm < M) {
                const detail::Bf16Vec8 xp0 = detail::load_bf16x8(x + static_cast<int64_t>(gm) * K + col);
                const detail::Bf16Vec8 xp1 = detail::load_bf16x8(x + static_cast<int64_t>(gm) * K + col + 8);

                const float2 a0 = __bfloat1622float2(xp0.v[0]);
                const float2 a1 = __bfloat1622float2(xp0.v[1]);
                const float2 a2 = __bfloat1622float2(xp0.v[2]);
                const float2 a3 = __bfloat1622float2(xp0.v[3]);
                const float2 b0 = __bfloat1622float2(xp1.v[0]);
                const float2 b1 = __bfloat1622float2(xp1.v[1]);
                const float2 b2 = __bfloat1622float2(xp1.v[2]);
                const float2 b3 = __bfloat1622float2(xp1.v[3]);

                float dot_qx = a0.x * q0 + a0.y * q1 + a1.x * q2 + a1.y * q3
                             + a2.x * q4 + a2.y * q5 + a3.x * q6 + a3.y * q7
                             + b0.x * q8 + b0.y * q9 + b1.x * q10 + b1.y * q11
                             + b2.x * q12 + b2.y * q13 + b3.x * q14 + b3.y * q15;
                float sum_x  = (a0.x + a0.y) + (a1.x + a1.y) + (a2.x + a2.y) + (a3.x + a3.y)
                             + (b0.x + b0.y) + (b1.x + b1.y) + (b2.x + b2.y) + (b3.x + b3.y);

                acc[m] = fmaf(s, fmaf(-z, sum_x, dot_qx), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const int gm = m_offset + m;
        if (gm < M) {
            const float sum = detail::warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y[static_cast<int64_t>(gm) * N + row] = detail::f32_to_bf16(sum);
            }
        }
    }
}

template <int M_BATCH, int WARPS_PER_BLOCK, bool HAS_ZEROS>
__global__ void gemv_w4a16_vec8_kernel(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ W_packed,
    const bf16* __restrict__ scales,
    const bf16* __restrict__ zeros,
    bf16* __restrict__ y,
    int M,
    int N,
    int K,
    int group_size,
    int m_offset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const int row           = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (row >= N) return;

    const int k_vec8         = K >> 3;
    const int num_groups     = K / group_size;
    const int vec8_per_group = group_size >> 3;

    const uint32_t* wp_row = W_packed + static_cast<int64_t>(row) * k_vec8;
    const bf16* sc_row     = scales + static_cast<int64_t>(row) * num_groups;
    const bf16* zp_row     = HAS_ZEROS ? (zeros + static_cast<int64_t>(row) * num_groups) : nullptr;

    float acc[M_BATCH];
#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vec8; kv += 32) {
        const int col = kv << 3;
        const int g   = kv / vec8_per_group;
        const float s = detail::bf16_to_f32(sc_row[g]);
        const float z = HAS_ZEROS ? detail::bf16_to_f32(zp_row[g]) : 8.0f;

        const uint32_t word = wp_row[kv];
        float qf[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            qf[b] = fast_u4_to_f32((word >> (b * 4)) & 0xFU);
        }

#pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const int gm = m_offset + m;
            if (gm < M) {
                const detail::Bf16Vec8 x_pack =
                    detail::load_bf16x8(x + static_cast<int64_t>(gm) * K + col);
                float dot_qx = 0.0f, sum_x = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x_pack.v[j]);
                    dot_qx = fmaf(xf.x, qf[j * 2], dot_qx);
                    dot_qx = fmaf(xf.y, qf[j * 2 + 1], dot_qx);
                    sum_x += xf.x + xf.y;
                }
                acc[m] = fmaf(s, fmaf(-z, sum_x, dot_qx), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        const int gm = m_offset + m;
        if (gm < M) {
            const float sum = detail::warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y[static_cast<int64_t>(gm) * N + row] = detail::f32_to_bf16(sum);
            }
        }
    }
}

} // namespace

void gemv_bf16(
    const bf16* x,
    const bf16* W,
    bf16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool can_vec8 = ((K & 7) == 0) &&
                          detail::is_aligned_16_host(x) &&
                          detail::is_aligned_16_host(W);
    if (!can_vec8) {
        constexpr int WARPS = 4;
        const int blocks = detail::ceil_div(M * N, WARPS);
        gemv_bf16_scalar_kernel<<<blocks, WARPS * 32, 0, stream>>>(x, W, y, M, N, K);
        return;
    }

    constexpr int WARPS = 4;
    const int blocks = detail::ceil_div(N, WARPS);

    if (M == 1) {
        gemv_bf16_vec8_kernel<1, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W, y, M, N, K, 0);
    } else if (M <= 2) {
        gemv_bf16_vec8_kernel<2, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W, y, M, N, K, 0);
    } else if (M <= 4) {
        gemv_bf16_vec8_kernel<4, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W, y, M, N, K, 0);
    } else {
        for (int m0 = 0; m0 < M; m0 += 4) {
            gemv_bf16_vec8_kernel<4, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W, y, M, N, K, m0);
        }
    }
}

void gemv_int8_per_channel(
    const bf16* x,
    const int8_t* W_q,
    const float* scales,
    bf16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool can_vec16 = ((K & 15) == 0) &&
                           detail::is_aligned_16_host(x) &&
                           detail::is_aligned_16_host(W_q);
    if (!can_vec16) {
        constexpr int WARPS = 4;
        const int blocks = detail::ceil_div(M * N, WARPS);
        gemv_int8_scalar_kernel<<<blocks, WARPS * 32, 0, stream>>>(x, W_q, scales, y, M, N, K);
        return;
    }

    constexpr int WARPS = 4;
    const int blocks = detail::ceil_div(N, WARPS);
    if (M == 1) {
        gemv_int8_vec16_kernel<1, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W_q, scales, y, M, N, K, 0);
    } else if (M <= 2) {
        gemv_int8_vec16_kernel<2, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W_q, scales, y, M, N, K, 0);
    } else if (M <= 4) {
        gemv_int8_vec16_kernel<4, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W_q, scales, y, M, N, K, 0);
    } else {
        for (int m0 = 0; m0 < M; m0 += 4) {
            gemv_int8_vec16_kernel<4, WARPS><<<blocks, WARPS * 32, 0, stream>>>(x, W_q, scales, y, M, N, K, m0);
        }
    }
}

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
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || group_size <= 0 || (group_size & 7) != 0 || (K & 7) != 0) {
        return;
    }

    constexpr int WARPS = 4;
    const int blocks = detail::ceil_div(N, WARPS);
    const bool can_vec16 = ((K & 15) == 0) && ((group_size & 15) == 0) &&
                           detail::is_aligned_16_host(x) &&
                           ((reinterpret_cast<uintptr_t>(W_packed) & 7ULL) == 0ULL);

    auto dispatch = [&](int m0, int batch_kind) {
        if (can_vec16) {
            if (zeros != nullptr) {
                if (batch_kind == 1)
                    gemv_w4a16_vec16_kernel<1, WARPS, true><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, zeros, y, M, N, K, group_size, m0);
                else if (batch_kind == 2)
                    gemv_w4a16_vec16_kernel<2, WARPS, true><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, zeros, y, M, N, K, group_size, m0);
                else
                    gemv_w4a16_vec16_kernel<4, WARPS, true><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, zeros, y, M, N, K, group_size, m0);
            } else {
                if (batch_kind == 1)
                    gemv_w4a16_vec16_kernel<1, WARPS, false><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, nullptr, y, M, N, K, group_size, m0);
                else if (batch_kind == 2)
                    gemv_w4a16_vec16_kernel<2, WARPS, false><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, nullptr, y, M, N, K, group_size, m0);
                else
                    gemv_w4a16_vec16_kernel<4, WARPS, false><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, nullptr, y, M, N, K, group_size, m0);
            }
        } else {
            if (zeros != nullptr) {
                if (batch_kind == 1)
                    gemv_w4a16_vec8_kernel<1, WARPS, true><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, zeros, y, M, N, K, group_size, m0);
                else if (batch_kind == 2)
                    gemv_w4a16_vec8_kernel<2, WARPS, true><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, zeros, y, M, N, K, group_size, m0);
                else
                    gemv_w4a16_vec8_kernel<4, WARPS, true><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, zeros, y, M, N, K, group_size, m0);
            } else {
                if (batch_kind == 1)
                    gemv_w4a16_vec8_kernel<1, WARPS, false><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, nullptr, y, M, N, K, group_size, m0);
                else if (batch_kind == 2)
                    gemv_w4a16_vec8_kernel<2, WARPS, false><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, nullptr, y, M, N, K, group_size, m0);
                else
                    gemv_w4a16_vec8_kernel<4, WARPS, false><<<blocks, WARPS * 32, 0, stream>>>(x, W_packed, scales, nullptr, y, M, N, K, group_size, m0);
            }
        }
    };

    if (M == 1) {
        dispatch(0, 1);
    } else if (M <= 2) {
        dispatch(0, 2);
    } else if (M <= 4) {
        dispatch(0, 4);
    } else {
        for (int m0 = 0; m0 < M; m0 += 4) {
            dispatch(m0, 4);
        }
    }
}

} // namespace flint::kernels
