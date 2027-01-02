#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// ============================================================================
// RMSNorm Forward
// ============================================================================

// Specialized BF162 vectorized warp-per-row path for dim == 64 (QK-Norm):
// 32 lanes x 1 BF162 (4B) = 128B single coalesced cache line per row, zero smem!
__global__ void rmsnorm_forward_dim64_vec2_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    float* __restrict__ rstd,
    int rows,
    float eps) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= rows) return;

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(warp_id) * 64);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
    __nv_bfloat162* o2       = reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(warp_id) * 64);

    const float2 xv = __bfloat1622float2(x2[lane]);
    const float sum_sq = detail::warp_reduce_sum(xv.x * xv.x + xv.y * xv.y);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 64.0f) + eps);
    if (rstd != nullptr && lane == 0) {
        rstd[warp_id] = inv_rms;
    }
    const float2 wv = __bfloat1622float2(w2[lane]);
    o2[lane] = __float22bfloat162_rn(make_float2(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y));
}

// Fast warp-per-row path for small dim (e.g., QK-Norm dim=64, 128).
// Zero shared memory, zero __syncthreads(), single-pass register cached!
template <int MAX_ELEMS_PER_LANE>
__global__ void rmsnorm_forward_warp_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    float* __restrict__ rstd,
    int rows,
    int dim,
    float eps) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= rows) return;

    const bf16* x_row = x + static_cast<int64_t>(warp_id) * dim;
    bf16* out_row     = out + static_cast<int64_t>(warp_id) * dim;

    float vals[MAX_ELEMS_PER_LANE];
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
        const int col = lane + i * 32;
        if (col < dim) {
            const float v = detail::bf16_to_f32(x_row[col]);
            vals[i] = v;
            sum_sq += v * v;
        }
    }

    sum_sq = detail::warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (rstd != nullptr && lane == 0) {
        rstd[warp_id] = inv_rms;
    }

#pragma unroll
    for (int i = 0; i < MAX_ELEMS_PER_LANE; ++i) {
        const int col = lane + i * 32;
        if (col < dim) {
            const float w = detail::bf16_to_f32(weight[col]);
            out_row[col] = detail::f32_to_bf16(vals[i] * inv_rms * w);
        }
    }
}

// Single-pass vectorized 128-bit (8x BF16) block-per-row RMSNorm for dim <= 4096 (e.g., 768, 896).
// Loads x once into registers, reduces via warp + smem, multiplies weight and stores.
template <int BLOCK_THREADS, int MAX_VEC8_PER_THREAD>
__global__ void rmsnorm_forward_vec8_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    float* __restrict__ rstd,
    int rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int d_vec8 = dim >> 3;
    const bf16* x_row = x + static_cast<int64_t>(row) * dim;
    bf16* out_row     = out + static_cast<int64_t>(row) * dim;

    detail::Bf16Vec8 reg_x[MAX_VEC8_PER_THREAD];
    float sum_sq = 0.0f;

#pragma unroll
    for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
        const int idx = threadIdx.x + iter * BLOCK_THREADS;
        if (idx < d_vec8) {
            const detail::Bf16Vec8 pack = detail::load_bf16x8(x_row + (idx << 3));
            reg_x[iter] = pack;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(pack.v[j]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
    }

    __shared__ float smem[32];
    sum_sq = detail::block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (rstd != nullptr && threadIdx.x == 0) {
        rstd[row] = inv_rms;
    }

#pragma unroll
    for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
        const int idx = threadIdx.x + iter * BLOCK_THREADS;
        if (idx < d_vec8) {
            const detail::Bf16Vec8 w_pack = detail::load_bf16x8(weight + (idx << 3));
            detail::Bf16Vec8 o_pack;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(reg_x[iter].v[j]);
                const float2 wf = __bfloat1622float2(w_pack.v[j]);
                o_pack.v[j] = __float22bfloat162_rn(
                    make_float2(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y));
            }
            detail::store_bf16x8(out_row + (idx << 3), o_pack);
        }
    }
}

// Generic fallback for arbitrary dim or unaligned pointers
__global__ void rmsnorm_forward_generic_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    float* __restrict__ rstd,
    int rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const bf16* x_row = x + static_cast<int64_t>(row) * dim;
    bf16* out_row     = out + static_cast<int64_t>(row) * dim;

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        const float v = detail::bf16_to_f32(x_row[col]);
        sum_sq += v * v;
    }

    __shared__ float smem[32];
    sum_sq = detail::block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (rstd != nullptr && threadIdx.x == 0) {
        rstd[row] = inv_rms;
    }

    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        const float v = detail::bf16_to_f32(x_row[col]);
        const float w = detail::bf16_to_f32(weight[col]);
        out_row[col] = detail::f32_to_bf16(v * inv_rms * w);
    }
}

// ============================================================================
// Fused Residual Add + RMSNorm Forward
// residual_out = residual_in + delta (may alias residual_in)
// norm_out     = RMSNorm(residual_out, weight)
// ============================================================================

template <int BLOCK_THREADS, int MAX_VEC8_PER_THREAD>
__global__ void fused_residual_rmsnorm_forward_vec8_kernel(
    const bf16* __restrict__ residual_in,
    const bf16* __restrict__ delta,
    const bf16* __restrict__ weight,
    bf16* __restrict__ residual_out,
    bf16* __restrict__ norm_out,
    float* __restrict__ rstd,
    int rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int d_vec8 = dim >> 3;
    const int64_t offset = static_cast<int64_t>(row) * dim;
    const bf16* r_in_row = residual_in + offset;
    const bf16* d_row    = delta + offset;
    bf16* r_out_row      = residual_out + offset;
    bf16* n_out_row      = norm_out + offset;

    // Cache summed values in FP32 registers (rounded through BF16 to match residual_out)
    float reg_val[MAX_VEC8_PER_THREAD][8];
    float sum_sq = 0.0f;

#pragma unroll
    for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
        const int idx = threadIdx.x + iter * BLOCK_THREADS;
        if (idx < d_vec8) {
            const detail::Bf16Vec8 r_pack = detail::load_bf16x8(r_in_row + (idx << 3));
            const detail::Bf16Vec8 d_pack = detail::load_bf16x8(d_row + (idx << 3));
            detail::Bf16Vec8 res_pack;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 rf = __bfloat1622float2(r_pack.v[j]);
                const float2 df = __bfloat1622float2(d_pack.v[j]);
                const float s0 = rf.x + df.x;
                const float s1 = rf.y + df.y;
                const __nv_bfloat162 s_bf = __float22bfloat162_rn(make_float2(s0, s1));
                res_pack.v[j] = s_bf;
                // Use the exact stored BF16 residual_out value for RMSNorm so backward matches
                const float2 sf = __bfloat1622float2(s_bf);
                reg_val[iter][j * 2]     = sf.x;
                reg_val[iter][j * 2 + 1] = sf.y;
                sum_sq += sf.x * sf.x + sf.y * sf.y;
            }
            detail::store_bf16x8(r_out_row + (idx << 3), res_pack);
        }
    }

    __shared__ float smem[32];
    sum_sq = detail::block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (rstd != nullptr && threadIdx.x == 0) {
        rstd[row] = inv_rms;
    }

#pragma unroll
    for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
        const int idx = threadIdx.x + iter * BLOCK_THREADS;
        if (idx < d_vec8) {
            const detail::Bf16Vec8 w_pack = detail::load_bf16x8(weight + (idx << 3));
            detail::Bf16Vec8 n_pack;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(w_pack.v[j]);
                const float o0 = reg_val[iter][j * 2] * inv_rms * wf.x;
                const float o1 = reg_val[iter][j * 2 + 1] * inv_rms * wf.y;
                n_pack.v[j] = __float22bfloat162_rn(make_float2(o0, o1));
            }
            detail::store_bf16x8(n_out_row + (idx << 3), n_pack);
        }
    }
}

__global__ void fused_residual_rmsnorm_forward_generic_kernel(
    const bf16* __restrict__ residual_in,
    const bf16* __restrict__ delta,
    const bf16* __restrict__ weight,
    bf16* __restrict__ residual_out,
    bf16* __restrict__ norm_out,
    float* __restrict__ rstd,
    int rows,
    int dim,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;

    const int64_t offset = static_cast<int64_t>(row) * dim;
    const bf16* r_in_row = residual_in + offset;
    const bf16* d_row    = delta + offset;
    bf16* r_out_row      = residual_out + offset;
    bf16* n_out_row      = norm_out + offset;

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        const bf16 s_bf = detail::f32_to_bf16(
            detail::bf16_to_f32(r_in_row[col]) + detail::bf16_to_f32(d_row[col]));
        r_out_row[col] = s_bf;
        const float sf = detail::bf16_to_f32(s_bf);
        sum_sq += sf * sf;
    }

    __shared__ float smem[32];
    sum_sq = detail::block_reduce_sum(sum_sq, smem);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps);
    if (rstd != nullptr && threadIdx.x == 0) {
        rstd[row] = inv_rms;
    }

    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        const float sf = detail::bf16_to_f32(r_out_row[col]);
        const float wf = detail::bf16_to_f32(weight[col]);
        n_out_row[col] = detail::f32_to_bf16(sf * inv_rms * wf);
    }
}

// ============================================================================
// RMSNorm Backward & Fused Residual + RMSNorm Backward
// Uses grid-stride loop over rows with per-block shared-memory dweight accumulation
// to slash global atomicAdd contention by 10-30x on 188-SM Blackwell!
// ============================================================================

template <bool FUSED_RESIDUAL>
__global__ void rmsnorm_backward_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ dresidual_out, // only used when FUSED_RESIDUAL == true
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    const float* __restrict__ rstd,
    bf16* __restrict__ dx_or_dres_in,
    bf16* __restrict__ ddelta,              // optional when FUSED_RESIDUAL == true
    float* __restrict__ dweight,
    int rows,
    int dim) {
    extern __shared__ float smem_all[];
    float* smem_reduce = smem_all;       // 32 floats
    float* smem_dw     = smem_all + 32;  // dim floats (when dim <= 4096)
    const bool use_smem_dw = (dim <= 4096);

    if (use_smem_dw) {
        for (int col = threadIdx.x; col < dim; col += blockDim.x) {
            smem_dw[col] = 0.0f;
        }
        __syncthreads();
    }

    const float inv_dim = 1.0f / static_cast<float>(dim);

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t offset = static_cast<int64_t>(row) * dim;
        const bf16* dy_row   = dout + offset;
        const bf16* x_row    = x + offset;
        bf16* dx_row         = dx_or_dres_in + offset;
        const float inv_rms  = rstd[row];

        // Pass 1: dot = sum_j (dy_j * w_j * x_j)
        float dot = 0.0f;
        for (int col = threadIdx.x; col < dim; col += blockDim.x) {
            const float dy = detail::bf16_to_f32(dy_row[col]);
            const float xv = detail::bf16_to_f32(x_row[col]);
            const float wv = detail::bf16_to_f32(weight[col]);
            dot += dy * wv * xv;
        }
        dot = detail::block_reduce_sum(dot, smem_reduce);
        const float coeff = dot * inv_rms * inv_rms * inv_dim;

        // Pass 2: compute dx and accumulate dw
        for (int col = threadIdx.x; col < dim; col += blockDim.x) {
            const float dy = detail::bf16_to_f32(dy_row[col]);
            const float xv = detail::bf16_to_f32(x_row[col]);
            const float wv = detail::bf16_to_f32(weight[col]);

            float gx = inv_rms * (dy * wv - xv * coeff);
            if constexpr (FUSED_RESIDUAL) {
                if (dresidual_out != nullptr) {
                    gx += detail::bf16_to_f32(dresidual_out[offset + col]);
                }
                const bf16 gx_bf = detail::f32_to_bf16(gx);
                dx_row[col] = gx_bf;
                if (ddelta != nullptr) {
                    ddelta[offset + col] = gx_bf;
                }
            } else {
                dx_row[col] = detail::f32_to_bf16(gx);
            }

            const float gw = dy * xv * inv_rms;
            if (use_smem_dw) {
                smem_dw[col] += gw;
            } else if (dweight != nullptr) {
                atomicAdd(&dweight[col], gw);
            }
        }
        // Keep smem_reduce safe across loop iterations
        __syncthreads();
    }

    if (use_smem_dw && dweight != nullptr) {
        for (int col = threadIdx.x; col < dim; col += blockDim.x) {
            const float acc = smem_dw[col];
            if (acc != 0.0f) {
                atomicAdd(&dweight[col], acc);
            }
        }
    }
}

// Fast vectorized backward for dim % 8 == 0 && dim <= 4096
template <bool FUSED_RESIDUAL, int BLOCK_THREADS, int MAX_VEC8_PER_THREAD>
__global__ void rmsnorm_backward_vec8_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ dresidual_out,
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    const float* __restrict__ rstd,
    bf16* __restrict__ dx_or_dres_in,
    bf16* __restrict__ ddelta,
    float* __restrict__ dweight,
    int rows,
    int dim) {
    const int d_vec8 = dim >> 3;
    const float inv_dim = 1.0f / static_cast<float>(dim);

    // Preload weights into registers & maintain per-thread dweight accumulators in registers!
    float reg_w[MAX_VEC8_PER_THREAD][8];
    float reg_dw[MAX_VEC8_PER_THREAD][8];
#pragma unroll
    for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
        const int idx = threadIdx.x + iter * BLOCK_THREADS;
#pragma unroll
        for (int k = 0; k < 8; ++k) reg_dw[iter][k] = 0.0f;
        if (idx < d_vec8) {
            const detail::Bf16Vec8 w_pack = detail::load_bf16x8(weight + (idx << 3));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(w_pack.v[j]);
                reg_w[iter][j * 2]     = wf.x;
                reg_w[iter][j * 2 + 1] = wf.y;
            }
        }
    }

    __shared__ float smem[32];

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t offset = static_cast<int64_t>(row) * dim;
        const bf16* dy_row   = dout + offset;
        const bf16* x_row    = x + offset;
        bf16* dx_row         = dx_or_dres_in + offset;
        const float inv_rms  = rstd[row];

        float reg_dy[MAX_VEC8_PER_THREAD][8];
        float reg_x[MAX_VEC8_PER_THREAD][8];
        float dot = 0.0f;

#pragma unroll
        for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
            const int idx = threadIdx.x + iter * BLOCK_THREADS;
            if (idx < d_vec8) {
                const detail::Bf16Vec8 dy_pack = detail::load_bf16x8(dy_row + (idx << 3));
                const detail::Bf16Vec8 x_pack  = detail::load_bf16x8(x_row + (idx << 3));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 dyf = __bfloat1622float2(dy_pack.v[j]);
                    const float2 xf  = __bfloat1622float2(x_pack.v[j]);
                    reg_dy[iter][j * 2]     = dyf.x;
                    reg_dy[iter][j * 2 + 1] = dyf.y;
                    reg_x[iter][j * 2]      = xf.x;
                    reg_x[iter][j * 2 + 1]  = xf.y;
                    dot += dyf.x * reg_w[iter][j * 2] * xf.x
                         + dyf.y * reg_w[iter][j * 2 + 1] * xf.y;
                }
            }
        }

        dot = detail::block_reduce_sum(dot, smem);
        const float coeff = dot * inv_rms * inv_rms * inv_dim;

#pragma unroll
        for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
            const int idx = threadIdx.x + iter * BLOCK_THREADS;
            if (idx < d_vec8) {
                detail::Bf16Vec8 dres_pack;
                if constexpr (FUSED_RESIDUAL) {
                    if (dresidual_out != nullptr) {
                        dres_pack = detail::load_bf16x8(dresidual_out + offset + (idx << 3));
                    }
                }
                detail::Bf16Vec8 gx_pack;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = j * 2;
                    const int c1 = j * 2 + 1;
                    float g0 = inv_rms * (reg_dy[iter][c0] * reg_w[iter][c0] - reg_x[iter][c0] * coeff);
                    float g1 = inv_rms * (reg_dy[iter][c1] * reg_w[iter][c1] - reg_x[iter][c1] * coeff);
                    if constexpr (FUSED_RESIDUAL) {
                        if (dresidual_out != nullptr) {
                            const float2 rf = __bfloat1622float2(dres_pack.v[j]);
                            g0 += rf.x;
                            g1 += rf.y;
                        }
                    }
                    gx_pack.v[j] = __float22bfloat162_rn(make_float2(g0, g1));
                    reg_dw[iter][c0] += reg_dy[iter][c0] * reg_x[iter][c0] * inv_rms;
                    reg_dw[iter][c1] += reg_dy[iter][c1] * reg_x[iter][c1] * inv_rms;
                }
                detail::store_bf16x8(dx_row + (idx << 3), gx_pack);
                if constexpr (FUSED_RESIDUAL) {
                    if (ddelta != nullptr) {
                        detail::store_bf16x8(ddelta + offset + (idx << 3), gx_pack);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (dweight != nullptr) {
#pragma unroll
        for (int iter = 0; iter < MAX_VEC8_PER_THREAD; ++iter) {
            const int idx = threadIdx.x + iter * BLOCK_THREADS;
            if (idx < d_vec8) {
                const int base = idx << 3;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (reg_dw[iter][k] != 0.0f) {
                        atomicAdd(&dweight[base + k], reg_dw[iter][k]);
                    }
                }
            }
        }
    }
}

// Fast warp-based backward for small dim <= 128 (e.g. QK-Norm dim=64):
// Each block processes many rows with grid-stride loop and accumulates dweight in shared memory.
__global__ void rmsnorm_backward_small_dim_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ x,
    const bf16* __restrict__ weight,
    const float* __restrict__ rstd,
    bf16* __restrict__ dx,
    float* __restrict__ dweight,
    int rows,
    int dim) {
    // 8 warps per block = 256 threads
    __shared__ float smem_dw[128];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        smem_dw[i] = 0.0f;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;
    const float inv_dim = 1.0f / static_cast<float>(dim);

    float local_dw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w_reg[4]    = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 32;
        if (col < dim) w_reg[i] = detail::bf16_to_f32(weight[col]);
    }

    for (int row = global_warp; row < rows; row += total_warps) {
        const int64_t offset = static_cast<int64_t>(row) * dim;
        const float inv_rms = rstd[row];
        float dy_reg[4];
        float x_reg[4];
        float dot = 0.0f;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * 32;
            if (col < dim) {
                dy_reg[i] = detail::bf16_to_f32(dout[offset + col]);
                x_reg[i]  = detail::bf16_to_f32(x[offset + col]);
                dot += dy_reg[i] * w_reg[i] * x_reg[i];
            }
        }
        dot = detail::warp_reduce_sum(dot);
        const float coeff = dot * inv_rms * inv_rms * inv_dim;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * 32;
            if (col < dim) {
                const float gx = inv_rms * (dy_reg[i] * w_reg[i] - x_reg[i] * coeff);
                dx[offset + col] = detail::f32_to_bf16(gx);
                local_dw[i] += dy_reg[i] * x_reg[i] * inv_rms;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + i * 32;
        if (col < dim) {
            atomicAdd(&smem_dw[col], local_dw[i]);
        }
    }
    __syncthreads();

    if (dweight != nullptr) {
        for (int col = threadIdx.x; col < dim; col += blockDim.x) {
            if (smem_dw[col] != 0.0f) {
                atomicAdd(&dweight[col], smem_dw[col]);
            }
        }
    }
}

} // namespace

void rmsnorm_forward(
    const bf16* x,
    const bf16* weight,
    bf16* out,
    float* rstd,
    int rows,
    int dim,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;

    if (dim == 64 &&
        ((reinterpret_cast<uintptr_t>(x) & 3ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(weight) & 3ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(out) & 3ULL) == 0ULL)) {
        constexpr int THREADS = 256;
        const int blocks = detail::ceil_div(rows, THREADS / 32);
        rmsnorm_forward_dim64_vec2_kernel<<<blocks, THREADS, 0, stream>>>(
            x, weight, out, rstd, rows, eps);
        return;
    }
    if (dim <= 64) {
        constexpr int THREADS = 256; // 8 warps per block = 8 rows per block
        const int blocks = detail::ceil_div(rows, THREADS / 32);
        rmsnorm_forward_warp_kernel<2><<<blocks, THREADS, 0, stream>>>(
            x, weight, out, rstd, rows, dim, eps);
        return;
    }
    if (dim <= 128) {
        constexpr int THREADS = 256;
        const int blocks = detail::ceil_div(rows, THREADS / 32);
        rmsnorm_forward_warp_kernel<4><<<blocks, THREADS, 0, stream>>>(
            x, weight, out, rstd, rows, dim, eps);
        return;
    }

    const bool can_vec8 = ((dim & 7) == 0) &&
                          detail::is_aligned_16_host(x) &&
                          detail::is_aligned_16_host(weight) &&
                          detail::is_aligned_16_host(out);
    if (can_vec8 && dim <= 1024) {
        rmsnorm_forward_vec8_kernel<128, 1><<<rows, 128, 0, stream>>>(
            x, weight, out, rstd, rows, dim, eps);
    } else if (can_vec8 && dim <= 2048) {
        rmsnorm_forward_vec8_kernel<256, 1><<<rows, 256, 0, stream>>>(
            x, weight, out, rstd, rows, dim, eps);
    } else if (can_vec8 && dim <= 4096) {
        rmsnorm_forward_vec8_kernel<256, 2><<<rows, 256, 0, stream>>>(
            x, weight, out, rstd, rows, dim, eps);
    } else {
        const int threads = (dim >= 1024) ? 512 : 256;
        rmsnorm_forward_generic_kernel<<<rows, threads, 0, stream>>>(
            x, weight, out, rstd, rows, dim, eps);
    }
}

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
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;

    const bool can_vec8 = ((dim & 7) == 0) &&
                          detail::is_aligned_16_host(residual_in) &&
                          detail::is_aligned_16_host(delta) &&
                          detail::is_aligned_16_host(weight) &&
                          detail::is_aligned_16_host(residual_out) &&
                          detail::is_aligned_16_host(norm_out);

    if (can_vec8 && dim <= 1024) {
        fused_residual_rmsnorm_forward_vec8_kernel<128, 1><<<rows, 128, 0, stream>>>(
            residual_in, delta, weight, residual_out, norm_out, rstd, rows, dim, eps);
    } else if (can_vec8 && dim <= 2048) {
        fused_residual_rmsnorm_forward_vec8_kernel<256, 1><<<rows, 256, 0, stream>>>(
            residual_in, delta, weight, residual_out, norm_out, rstd, rows, dim, eps);
    } else if (can_vec8 && dim <= 4096) {
        fused_residual_rmsnorm_forward_vec8_kernel<256, 2><<<rows, 256, 0, stream>>>(
            residual_in, delta, weight, residual_out, norm_out, rstd, rows, dim, eps);
    } else {
        const int threads = (dim >= 1024) ? 512 : 256;
        fused_residual_rmsnorm_forward_generic_kernel<<<rows, threads, 0, stream>>>(
            residual_in, delta, weight, residual_out, norm_out, rstd, rows, dim, eps);
    }
}

void rmsnorm_backward(
    const bf16* dout,
    const bf16* x,
    const bf16* weight,
    const float* rstd,
    bf16* dx,
    float* dweight,
    int rows,
    int dim,
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;

    if (dim <= 128) {
        const int max_blocks = 376; // 2x 188 SMs on Blackwell, low atomic contention
        const int needed = detail::ceil_div(rows, 8);
        const int blocks = (needed < max_blocks) ? needed : max_blocks;
        rmsnorm_backward_small_dim_kernel<<<blocks, 256, 0, stream>>>(
            dout, x, weight, rstd, dx, dweight, rows, dim);
        return;
    }

    const bool can_vec8 = ((dim & 7) == 0) &&
                          detail::is_aligned_16_host(dout) &&
                          detail::is_aligned_16_host(x) &&
                          detail::is_aligned_16_host(weight) &&
                          detail::is_aligned_16_host(dx);
    const int max_blocks = 376;
    const int blocks = (rows < max_blocks) ? rows : max_blocks;

    if (can_vec8 && dim <= 1024) {
        rmsnorm_backward_vec8_kernel<false, 128, 1><<<blocks, 128, 0, stream>>>(
            dout, nullptr, x, weight, rstd, dx, nullptr, dweight, rows, dim);
    } else if (can_vec8 && dim <= 2048) {
        rmsnorm_backward_vec8_kernel<false, 256, 1><<<blocks, 256, 0, stream>>>(
            dout, nullptr, x, weight, rstd, dx, nullptr, dweight, rows, dim);
    } else if (can_vec8 && dim <= 4096) {
        rmsnorm_backward_vec8_kernel<false, 256, 2><<<blocks, 256, 0, stream>>>(
            dout, nullptr, x, weight, rstd, dx, nullptr, dweight, rows, dim);
    } else {
        const size_t smem_bytes = (32U + (dim <= 4096 ? static_cast<size_t>(dim) : 0U)) * sizeof(float);
        rmsnorm_backward_kernel<false><<<blocks, 256, smem_bytes, stream>>>(
            dout, nullptr, x, weight, rstd, dx, nullptr, dweight, rows, dim);
    }
}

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
    cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return;

    const bool can_vec8 = ((dim & 7) == 0) &&
                          detail::is_aligned_16_host(dnorm_out) &&
                          (dresidual_out == nullptr || detail::is_aligned_16_host(dresidual_out)) &&
                          detail::is_aligned_16_host(residual_out) &&
                          detail::is_aligned_16_host(weight) &&
                          detail::is_aligned_16_host(dresidual_in) &&
                          (ddelta == nullptr || detail::is_aligned_16_host(ddelta));
    const int max_blocks = 376;
    const int blocks = (rows < max_blocks) ? rows : max_blocks;

    if (can_vec8 && dim <= 1024) {
        rmsnorm_backward_vec8_kernel<true, 128, 1><<<blocks, 128, 0, stream>>>(
            dnorm_out, dresidual_out, residual_out, weight, rstd, dresidual_in, ddelta, dweight, rows, dim);
    } else if (can_vec8 && dim <= 2048) {
        rmsnorm_backward_vec8_kernel<true, 256, 1><<<blocks, 256, 0, stream>>>(
            dnorm_out, dresidual_out, residual_out, weight, rstd, dresidual_in, ddelta, dweight, rows, dim);
    } else if (can_vec8 && dim <= 4096) {
        rmsnorm_backward_vec8_kernel<true, 256, 2><<<blocks, 256, 0, stream>>>(
            dnorm_out, dresidual_out, residual_out, weight, rstd, dresidual_in, ddelta, dweight, rows, dim);
    } else {
        const size_t smem_bytes = (32U + (dim <= 4096 ? static_cast<size_t>(dim) : 0U)) * sizeof(float);
        rmsnorm_backward_kernel<true><<<blocks, 256, smem_bytes, stream>>>(
            dnorm_out, dresidual_out, residual_out, weight, rstd, dresidual_in, ddelta, dweight, rows, dim);
    }
}

} // namespace flint::kernels
