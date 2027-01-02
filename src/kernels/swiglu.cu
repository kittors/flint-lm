#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void swiglu_bwd_elem(
    float dout,
    float g,
    float u,
    float& dg,
    float& du) {
    const float sig  = 1.0f / (1.0f + __expf(-g));
    const float silu = g * sig;
    du = dout * silu;
    const float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
    dg = dout * u * dsilu_dg;
}

// ============================================================================
// Split gate/up SwiGLU Forward & Backward (128-bit float4/Bf16Vec8 vectorized)
// ============================================================================

__global__ void swiglu_forward_vec8_kernel(
    const bf16* __restrict__ gate,
    const bf16* __restrict__ up,
    bf16* __restrict__ out,
    int64_t n_vec8) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_vec8;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const detail::Bf16Vec8 g_pack = detail::load_bf16x8(gate + (idx << 3));
        const detail::Bf16Vec8 u_pack = detail::load_bf16x8(up + (idx << 3));
        detail::Bf16Vec8 o_pack;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __bfloat1622float2(g_pack.v[j]);
            const float2 uf = __bfloat1622float2(u_pack.v[j]);
            o_pack.v[j] = __float22bfloat162_rn(
                make_float2(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y));
        }
        detail::store_bf16x8(out + (idx << 3), o_pack);
    }
}

__global__ void swiglu_forward_scalar_kernel(
    const bf16* __restrict__ gate,
    const bf16* __restrict__ up,
    bf16* __restrict__ out,
    int64_t n) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float g = detail::bf16_to_f32(gate[idx]);
        const float u = detail::bf16_to_f32(up[idx]);
        out[idx] = detail::f32_to_bf16(silu_f32(g) * u);
    }
}

__global__ void swiglu_backward_vec8_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ gate,
    const bf16* __restrict__ up,
    bf16* __restrict__ dgate,
    bf16* __restrict__ dup,
    int64_t n_vec8) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_vec8;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const detail::Bf16Vec8 dy_pack = detail::load_bf16x8(dout + (idx << 3));
        const detail::Bf16Vec8 g_pack  = detail::load_bf16x8(gate + (idx << 3));
        const detail::Bf16Vec8 u_pack  = detail::load_bf16x8(up + (idx << 3));
        detail::Bf16Vec8 dg_pack, du_pack;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 dyf = __bfloat1622float2(dy_pack.v[j]);
            const float2 gf  = __bfloat1622float2(g_pack.v[j]);
            const float2 uf  = __bfloat1622float2(u_pack.v[j]);
            float dg0, du0, dg1, du1;
            swiglu_bwd_elem(dyf.x, gf.x, uf.x, dg0, du0);
            swiglu_bwd_elem(dyf.y, gf.y, uf.y, dg1, du1);
            dg_pack.v[j] = __float22bfloat162_rn(make_float2(dg0, dg1));
            du_pack.v[j] = __float22bfloat162_rn(make_float2(du0, du1));
        }
        detail::store_bf16x8(dgate + (idx << 3), dg_pack);
        detail::store_bf16x8(dup + (idx << 3), du_pack);
    }
}

__global__ void swiglu_backward_scalar_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ gate,
    const bf16* __restrict__ up,
    bf16* __restrict__ dgate,
    bf16* __restrict__ dup,
    int64_t n) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float dg, du;
        swiglu_bwd_elem(detail::bf16_to_f32(dout[idx]),
                        detail::bf16_to_f32(gate[idx]),
                        detail::bf16_to_f32(up[idx]),
                        dg, du);
        dgate[idx] = detail::f32_to_bf16(dg);
        dup[idx]   = detail::f32_to_bf16(du);
    }
}

// ============================================================================
// Merged [rows, 2 * d_ff] layout SwiGLU Forward & Backward
// Row layout: [gate[0..d_ff), up[0..d_ff)]
// ============================================================================

__global__ void swiglu_fused_gate_up_forward_vec8_kernel(
    const bf16* __restrict__ gate_up,
    bf16* __restrict__ out,
    int rows,
    int d_ff) {
    const int d_vec8 = d_ff >> 3;
    const int64_t total_vec8 = static_cast<int64_t>(rows) * d_vec8;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vec8;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / d_vec8);
        const int col_vec = static_cast<int>(idx % d_vec8);
        const int col = col_vec << 3;
        const bf16* row_in = gate_up + static_cast<int64_t>(row) * (2 * d_ff);
        bf16* row_out      = out + static_cast<int64_t>(row) * d_ff;

        const detail::Bf16Vec8 g_pack = detail::load_bf16x8(row_in + col);
        const detail::Bf16Vec8 u_pack = detail::load_bf16x8(row_in + d_ff + col);
        detail::Bf16Vec8 o_pack;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __bfloat1622float2(g_pack.v[j]);
            const float2 uf = __bfloat1622float2(u_pack.v[j]);
            o_pack.v[j] = __float22bfloat162_rn(
                make_float2(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y));
        }
        detail::store_bf16x8(row_out + col, o_pack);
    }
}

__global__ void swiglu_fused_gate_up_forward_scalar_kernel(
    const bf16* __restrict__ gate_up,
    bf16* __restrict__ out,
    int rows,
    int d_ff) {
    const int64_t total = static_cast<int64_t>(rows) * d_ff;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / d_ff);
        const int col = static_cast<int>(idx % d_ff);
        const bf16* row_in = gate_up + static_cast<int64_t>(row) * (2 * d_ff);
        const float g = detail::bf16_to_f32(row_in[col]);
        const float u = detail::bf16_to_f32(row_in[d_ff + col]);
        out[idx] = detail::f32_to_bf16(silu_f32(g) * u);
    }
}

__global__ void swiglu_fused_gate_up_backward_vec8_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ gate_up,
    bf16* __restrict__ dgate_up,
    int rows,
    int d_ff) {
    const int d_vec8 = d_ff >> 3;
    const int64_t total_vec8 = static_cast<int64_t>(rows) * d_vec8;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vec8;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / d_vec8);
        const int col = static_cast<int>(idx % d_vec8) << 3;
        const bf16* row_dy  = dout + static_cast<int64_t>(row) * d_ff;
        const bf16* row_in  = gate_up + static_cast<int64_t>(row) * (2 * d_ff);
        bf16* row_out       = dgate_up + static_cast<int64_t>(row) * (2 * d_ff);

        const detail::Bf16Vec8 dy_pack = detail::load_bf16x8(row_dy + col);
        const detail::Bf16Vec8 g_pack  = detail::load_bf16x8(row_in + col);
        const detail::Bf16Vec8 u_pack  = detail::load_bf16x8(row_in + d_ff + col);
        detail::Bf16Vec8 dg_pack, du_pack;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 dyf = __bfloat1622float2(dy_pack.v[j]);
            const float2 gf  = __bfloat1622float2(g_pack.v[j]);
            const float2 uf  = __bfloat1622float2(u_pack.v[j]);
            float dg0, du0, dg1, du1;
            swiglu_bwd_elem(dyf.x, gf.x, uf.x, dg0, du0);
            swiglu_bwd_elem(dyf.y, gf.y, uf.y, dg1, du1);
            dg_pack.v[j] = __float22bfloat162_rn(make_float2(dg0, dg1));
            du_pack.v[j] = __float22bfloat162_rn(make_float2(du0, du1));
        }
        detail::store_bf16x8(row_out + col, dg_pack);
        detail::store_bf16x8(row_out + d_ff + col, du_pack);
    }
}

__global__ void swiglu_fused_gate_up_backward_scalar_kernel(
    const bf16* __restrict__ dout,
    const bf16* __restrict__ gate_up,
    bf16* __restrict__ dgate_up,
    int rows,
    int d_ff) {
    const int64_t total = static_cast<int64_t>(rows) * d_ff;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int row = static_cast<int>(idx / d_ff);
        const int col = static_cast<int>(idx % d_ff);
        const bf16* row_in = gate_up + static_cast<int64_t>(row) * (2 * d_ff);
        bf16* row_out      = dgate_up + static_cast<int64_t>(row) * (2 * d_ff);
        float dg, du;
        swiglu_bwd_elem(detail::bf16_to_f32(dout[idx]),
                        detail::bf16_to_f32(row_in[col]),
                        detail::bf16_to_f32(row_in[d_ff + col]),
                        dg, du);
        row_out[col]        = detail::f32_to_bf16(dg);
        row_out[d_ff + col] = detail::f32_to_bf16(du);
    }
}

} // namespace

void swiglu_forward(
    const bf16* gate,
    const bf16* up,
    bf16* out,
    int64_t n,
    cudaStream_t stream) {
    if (n <= 0) return;
    constexpr int THREADS = 256;
    const bool can_vec8 = ((n & 7LL) == 0LL) &&
                          detail::is_aligned_16_host(gate) &&
                          detail::is_aligned_16_host(up) &&
                          detail::is_aligned_16_host(out);
    if (can_vec8) {
        const int64_t n_vec8 = n >> 3;
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n_vec8, THREADS), 65535LL));
        swiglu_forward_vec8_kernel<<<blocks, THREADS, 0, stream>>>(gate, up, out, n_vec8);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n, THREADS), 65535LL));
        swiglu_forward_scalar_kernel<<<blocks, THREADS, 0, stream>>>(gate, up, out, n);
    }
}

void swiglu_backward(
    const bf16* dout,
    const bf16* gate,
    const bf16* up,
    bf16* dgate,
    bf16* dup,
    int64_t n,
    cudaStream_t stream) {
    if (n <= 0) return;
    constexpr int THREADS = 256;
    const bool can_vec8 = ((n & 7LL) == 0LL) &&
                          detail::is_aligned_16_host(dout) &&
                          detail::is_aligned_16_host(gate) &&
                          detail::is_aligned_16_host(up) &&
                          detail::is_aligned_16_host(dgate) &&
                          detail::is_aligned_16_host(dup);
    if (can_vec8) {
        const int64_t n_vec8 = n >> 3;
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n_vec8, THREADS), 65535LL));
        swiglu_backward_vec8_kernel<<<blocks, THREADS, 0, stream>>>(dout, gate, up, dgate, dup, n_vec8);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n, THREADS), 65535LL));
        swiglu_backward_scalar_kernel<<<blocks, THREADS, 0, stream>>>(dout, gate, up, dgate, dup, n);
    }
}

void swiglu_fused_gate_up_forward(
    const bf16* gate_up,
    bf16* out,
    int rows,
    int d_ff,
    cudaStream_t stream) {
    if (rows <= 0 || d_ff <= 0) return;
    constexpr int THREADS = 256;
    const bool can_vec8 = ((d_ff & 7) == 0) &&
                          detail::is_aligned_16_host(gate_up) &&
                          detail::is_aligned_16_host(out);
    if (can_vec8) {
        const int64_t total_vec8 = static_cast<int64_t>(rows) * (d_ff >> 3);
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(total_vec8, THREADS), 65535LL));
        swiglu_fused_gate_up_forward_vec8_kernel<<<blocks, THREADS, 0, stream>>>(gate_up, out, rows, d_ff);
    } else {
        const int64_t total = static_cast<int64_t>(rows) * d_ff;
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(total, THREADS), 65535LL));
        swiglu_fused_gate_up_forward_scalar_kernel<<<blocks, THREADS, 0, stream>>>(gate_up, out, rows, d_ff);
    }
}

void swiglu_fused_gate_up_backward(
    const bf16* dout,
    const bf16* gate_up,
    bf16* dgate_up,
    int rows,
    int d_ff,
    cudaStream_t stream) {
    if (rows <= 0 || d_ff <= 0) return;
    constexpr int THREADS = 256;
    const bool can_vec8 = ((d_ff & 7) == 0) &&
                          detail::is_aligned_16_host(dout) &&
                          detail::is_aligned_16_host(gate_up) &&
                          detail::is_aligned_16_host(dgate_up);
    if (can_vec8) {
        const int64_t total_vec8 = static_cast<int64_t>(rows) * (d_ff >> 3);
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(total_vec8, THREADS), 65535LL));
        swiglu_fused_gate_up_backward_vec8_kernel<<<blocks, THREADS, 0, stream>>>(dout, gate_up, dgate_up, rows, d_ff);
    } else {
        const int64_t total = static_cast<int64_t>(rows) * d_ff;
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(total, THREADS), 65535LL));
        swiglu_fused_gate_up_backward_scalar_kernel<<<blocks, THREADS, 0, stream>>>(dout, gate_up, dgate_up, rows, d_ff);
    }
}

} // namespace flint::kernels
