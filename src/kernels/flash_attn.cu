#include "cuda_utils.cuh"

#include <mma.h>

namespace flint::kernels {

namespace {

using namespace nvcuda;

// ============================================================================
// FlashAttention-2 Forward (WMMA Tensor Core + Online Softmax + GQA + Causal)
// Layout: Q/Out [B, T, n_heads, D], K/V [B, T, n_kv_heads, D], LSE [B, n_heads, T]
//
// Optimized D=64 path: Br=64, Bc=64, 4 Warps (128 threads), < 45 KiB static smem!
// - Doubles K/V tile arithmetic intensity (Bc=64 -> 2x fewer smem_O reads & rescales!)
// - Reuses smem_KV for K then V and reuses smem_S for P -> fits 2 blocks/SM (8 warps/SM)
// - Vectorized 128-bit uint4 loads for Q, K, V
// ============================================================================

__global__ void flash_attn_fwd_wmma64_bc64_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    bf16* __restrict__ Out,
    float* __restrict__ LSE,
    int T,
    int n_heads,
    int n_kv_heads,
    float softmax_scale,
    bool is_causal) {
    constexpr int HEAD_DIM = 64;
    constexpr int BR = 64;
    constexpr int BC = 64;
    constexpr int D_STRIDE_BF16 = HEAD_DIM + 8; // 72 (16B aligned)
    constexpr int D_STRIDE_F32  = HEAD_DIM + 4; // 68 (16B aligned)
    constexpr int BC_STRIDE_F32 = BC + 4;       // 68 (16B aligned)
    constexpr int BC_STRIDE_BF16 = BC + 8;      // 72 (16B aligned)
    constexpr int D_VEC8 = HEAD_DIM / 8;        // 8

    const int q_block = blockIdx.x;
    const int head    = blockIdx.y;
    const int batch   = blockIdx.z;
    const int q_start = q_block * BR;
    if (q_start >= T) return;

    const int kv_head = head / (n_heads / n_kv_heads);
    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // Total static smem: 9216 + 17408 + 17408 = 44,032 B (< 48 KiB -> 2 blocks/SM!)
    __shared__ __align__(16) bf16  smem_KV[BC][D_STRIDE_BF16];
    __shared__ __align__(16) float smem_SP[BR][BC_STRIDE_F32]; // Holds S (float) then P (bf16)
    __shared__ __align__(16) float smem_O[BR][D_STRIDE_F32];

    const int64_t q_stride_t  = static_cast<int64_t>(n_heads) * HEAD_DIM;
    const int64_t kv_stride_t = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const bf16* Q_base = Q   + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    const bf16* K_base = K   + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const bf16* V_base = V   + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    bf16* Out_base     = Out + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;

    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    // Load Q into smem_KV staging buffer -> load permanently into warp Tensor Core fragments
    for (int idx = tid; idx < BR * D_VEC8; idx += 128) {
        const int r  = idx / D_VEC8;
        const int cv = (idx % D_VEC8) << 3;
        const int gt = q_start + r;
        *reinterpret_cast<uint4*>(&smem_KV[r][cv]) =
            (gt < T) ? *reinterpret_cast<const uint4*>(Q_base + static_cast<int64_t>(gt) * q_stride_t + cv)
                     : zero_u4;
    }
    // Zero smem_O concurrently
    for (int idx = tid; idx < BR * (D_STRIDE_F32 / 4); idx += 128) {
        reinterpret_cast<float4*>(&smem_O[0][0])[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_Q[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::load_matrix_sync(frag_Q[dt], &smem_KV[wid * 16][dt * 16], D_STRIDE_BF16);
    }
    __syncthreads();

    float m_row[16];
    float l_row[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        m_row[r] = -FLT_MAX;
        l_row[r] = 0.0f;
    }

    const int max_k_pos    = is_causal ? min(T, q_start + BR) : T;
    const int num_kv_tiles = detail::ceil_div(max_k_pos, BC);

    // Each warp gets its own non-overlapping P staging slice inside smem_SP[wid*16 ..]
    bf16* warp_P = reinterpret_cast<bf16*>(&smem_SP[wid * 16][0]);

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int k_start = kt * BC;

        // 1. Vectorized 128-bit load K[64, 64] into smem_KV
        for (int idx = tid; idx < BC * D_VEC8; idx += 128) {
            const int r  = idx / D_VEC8;
            const int cv = (idx % D_VEC8) << 3;
            const int gt = k_start + r;
            *reinterpret_cast<uint4*>(&smem_KV[r][cv]) =
                (gt < T) ? *reinterpret_cast<const uint4*>(K_base + static_cast<int64_t>(gt) * kv_stride_t + cv)
                         : zero_u4;
        }
        __syncthreads();

        // 2. Tensor Core S[16, 64] = Q[16, 64] @ K^T[64, 64] (4x4 = 16 WMMA ops/warp!)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_S;
            wmma::fill_fragment(acc_S, 0.0f);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> frag_K;
                wmma::load_matrix_sync(frag_K, &smem_KV[nt * 16][dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_S, frag_Q[dt], frag_K, acc_S);
            }
            wmma::store_matrix_sync(&smem_SP[wid * 16][nt * 16],
                                    acc_S, BC_STRIDE_F32, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Load V[64, 64] into smem_KV (safe after __syncthreads)
        for (int idx = tid; idx < BC * D_VEC8; idx += 128) {
            const int r  = idx / D_VEC8;
            const int cv = (idx % D_VEC8) << 3;
            const int gt = k_start + r;
            *reinterpret_cast<uint4*>(&smem_KV[r][cv]) =
                (gt < T) ? *reinterpret_cast<const uint4*>(V_base + static_cast<int64_t>(gt) * kv_stride_t + cv)
                         : zero_u4;
        }

        // 4. Online softmax over Bc=64 columns (each lane owns 2 columns: lane & lane+32)
        //    Stage BF16 P in registers, then write back into warp_P (reusing smem_SP!)
        bf16 p_reg0[16];
        bf16 p_reg1[16];
        const int gk0 = k_start + lane;
        const int gk1 = k_start + lane + 32;

#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int local_r = wid * 16 + r;
            const int gq = q_start + local_r;
            const bool v0 = (gq < T) && (gk0 < T) && (!is_causal || gk0 <= gq);
            const bool v1 = (gq < T) && (gk1 < T) && (!is_causal || gk1 <= gq);

            const float s0 = v0 ? (smem_SP[local_r][lane]      * softmax_scale) : -FLT_MAX;
            const float s1 = v1 ? (smem_SP[local_r][lane + 32] * softmax_scale) : -FLT_MAX;
            const float tile_max = detail::warp_reduce_max(fmaxf(s0, s1));

            const float m_old = m_row[r];
            const float m_new = fmaxf(m_old, tile_max);
            const float scale_old = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float p0 = (v0 && m_new > -FLT_MAX * 0.5f) ? expf(s0 - m_new) : 0.0f;
            const float p1 = (v1 && m_new > -FLT_MAX * 0.5f) ? expf(s1 - m_new) : 0.0f;
            const float tile_sum = detail::warp_reduce_sum(p0 + p1);

            p_reg0[r] = detail::f32_to_bf16(p0);
            p_reg1[r] = detail::f32_to_bf16(p1);

            if (scale_old != 1.0f) {
                smem_O[local_r][lane]      *= scale_old;
                smem_O[local_r][lane + 32] *= scale_old;
            }
            l_row[r] = l_row[r] * scale_old + tile_sum;
            m_row[r] = m_new;
        }
        __syncwarp();

        // Store P[16, 64] into warp_P with stride BC_STRIDE_BF16=72 (fits inside 16*68*4=4352B!)
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            warp_P[r * BC_STRIDE_BF16 + lane]      = p_reg0[r];
            warp_P[r * BC_STRIDE_BF16 + lane + 32] = p_reg1[r];
        }
        __syncthreads(); // ensure V load AND warp_P stores complete

        // 5. Tensor Core O[16, 64] += P[16, 64] @ V[64, 64] (4 k-steps per smem_O load!)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_P[4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wmma::load_matrix_sync(frag_P[kk], &warp_P[kk * 16], BC_STRIDE_BF16);
        }

#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_O;
            wmma::load_matrix_sync(acc_O, &smem_O[wid * 16][dt * 16], D_STRIDE_F32, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> frag_V;
                wmma::load_matrix_sync(frag_V, &smem_KV[kk * 16][dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_O, frag_P[kk], frag_V, acc_O);
            }
            wmma::store_matrix_sync(&smem_O[wid * 16][dt * 16], acc_O, D_STRIDE_F32, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // 6. Final normalization & write Out and LSE
    float* lse_base = (LSE != nullptr) ? (LSE + (static_cast<int64_t>(batch) * n_heads + head) * T) : nullptr;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int local_r = wid * 16 + r;
        const int gq = q_start + local_r;
        if (gq < T) {
            const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            bf16* out_row = Out_base + static_cast<int64_t>(gq) * q_stride_t;
            out_row[lane]      = detail::f32_to_bf16(smem_O[local_r][lane]      * inv_l);
            out_row[lane + 32] = detail::f32_to_bf16(smem_O[local_r][lane + 32] * inv_l);
            if (lse_base != nullptr && lane == 0) {
                lse_base[gq] = (l_row[r] > 0.0f) ? (m_row[r] + logf(l_row[r])) : -FLT_MAX;
            }
        }
    }
}

// D=128 WMMA Forward kernel (Br=32, Bc=32, 2 warps, < 42 KiB static smem)
template <int HEAD_DIM, int BR, int NUM_WARPS>
__global__ void flash_attn_fwd_wmma_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    bf16* __restrict__ Out,
    float* __restrict__ LSE,
    int T,
    int n_heads,
    int n_kv_heads,
    float softmax_scale,
    bool is_causal) {
    constexpr int BC = 32;
    constexpr int D_STRIDE_BF16 = HEAD_DIM + 8;
    constexpr int D_STRIDE_F32  = HEAD_DIM + 4;
    constexpr int BC_STRIDE_F32 = BC + 4;
    constexpr int BC_STRIDE_BF16 = BC + 8;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D_TILES = HEAD_DIM / 16;
    constexpr int D_VEC8  = HEAD_DIM / 8;

    const int q_block = blockIdx.x;
    const int head    = blockIdx.y;
    const int batch   = blockIdx.z;
    const int q_start = q_block * BR;
    if (q_start >= T) return;

    const int kv_head = head / (n_heads / n_kv_heads);
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) bf16  smem_K[BC][D_STRIDE_BF16];
    __shared__ __align__(16) bf16  smem_V[BC][D_STRIDE_BF16];
    __shared__ __align__(16) float smem_S[BR][BC_STRIDE_F32];
    __shared__ __align__(16) bf16  smem_P[BR][BC_STRIDE_BF16];
    __shared__ __align__(16) float smem_O[BR][D_STRIDE_F32];

    const int64_t q_stride_t  = static_cast<int64_t>(n_heads) * HEAD_DIM;
    const int64_t kv_stride_t = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const bf16* Q_base = Q   + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    const bf16* K_base = K   + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const bf16* V_base = V   + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    bf16* Out_base     = Out + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;

    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);
    bf16* smem_Q_flat = reinterpret_cast<bf16*>(&smem_O[0][0]);
    for (int idx = tid; idx < BR * D_VEC8; idx += NUM_THREADS) {
        const int r  = idx / D_VEC8;
        const int cv = (idx % D_VEC8) << 3;
        const int gt = q_start + r;
        *reinterpret_cast<uint4*>(&smem_Q_flat[r * D_STRIDE_BF16 + cv]) =
            (gt < T) ? *reinterpret_cast<const uint4*>(Q_base + static_cast<int64_t>(gt) * q_stride_t + cv)
                     : zero_u4;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_Q[D_TILES];
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        wmma::load_matrix_sync(frag_Q[dt], &smem_Q_flat[(wid * 16) * D_STRIDE_BF16 + dt * 16], D_STRIDE_BF16);
    }
    __syncthreads();

    for (int idx = tid; idx < BR * (D_STRIDE_F32 / 4); idx += NUM_THREADS) {
        reinterpret_cast<float4*>(&smem_O[0][0])[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    float m_row[16], l_row[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) { m_row[r] = -FLT_MAX; l_row[r] = 0.0f; }

    const int max_k_pos = is_causal ? min(T, q_start + BR) : T;
    const int num_kv_tiles = detail::ceil_div(max_k_pos, BC);

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int k_start = kt * BC;
        for (int idx = tid; idx < BC * D_VEC8; idx += NUM_THREADS) {
            const int r = idx / D_VEC8;
            const int cv = (idx % D_VEC8) << 3;
            const int gt = k_start + r;
            if (gt < T) {
                *reinterpret_cast<uint4*>(&smem_K[r][cv]) =
                    *reinterpret_cast<const uint4*>(K_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
                *reinterpret_cast<uint4*>(&smem_V[r][cv]) =
                    *reinterpret_cast<const uint4*>(V_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
            } else {
                *reinterpret_cast<uint4*>(&smem_K[r][cv]) = zero_u4;
                *reinterpret_cast<uint4*>(&smem_V[r][cv]) = zero_u4;
            }
        }
        __syncthreads();

#pragma unroll
        for (int n_tile = 0; n_tile < 2; ++n_tile) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_S;
            wmma::fill_fragment(acc_S, 0.0f);
#pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> frag_K;
                wmma::load_matrix_sync(frag_K, &smem_K[n_tile * 16][dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_S, frag_Q[dt], frag_K, acc_S);
            }
            wmma::store_matrix_sync(&smem_S[wid * 16][n_tile * 16], acc_S, BC_STRIDE_F32, wmma::mem_row_major);
        }
        __syncwarp();

        const int gk = k_start + lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int local_r = wid * 16 + r;
            const int gq = q_start + local_r;
            const bool valid_col = (gq < T) && (gk < T) && (!is_causal || gk <= gq);

            const float s_val = valid_col ? (smem_S[local_r][lane] * softmax_scale) : -FLT_MAX;
            const float tile_max = detail::warp_reduce_max(s_val);
            const float m_old = m_row[r];
            const float m_new = fmaxf(m_old, tile_max);
            const float scale_old = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float p_val = (valid_col && m_new > -FLT_MAX * 0.5f) ? expf(s_val - m_new) : 0.0f;
            const float tile_sum = detail::warp_reduce_sum(p_val);

            smem_P[local_r][lane] = detail::f32_to_bf16(p_val);
            if (scale_old != 1.0f) {
#pragma unroll
                for (int d = lane; d < HEAD_DIM; d += 32) smem_O[local_r][d] *= scale_old;
            }
            l_row[r] = l_row[r] * scale_old + tile_sum;
            m_row[r] = m_new;
        }
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_P[2];
        wmma::load_matrix_sync(frag_P[0], &smem_P[wid * 16][0],  BC_STRIDE_BF16);
        wmma::load_matrix_sync(frag_P[1], &smem_P[wid * 16][16], BC_STRIDE_BF16);

#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_O;
            wmma::load_matrix_sync(acc_O, &smem_O[wid * 16][dt * 16], D_STRIDE_F32, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> frag_V;
                wmma::load_matrix_sync(frag_V, &smem_V[kk * 16][dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_O, frag_P[kk], frag_V, acc_O);
            }
            wmma::store_matrix_sync(&smem_O[wid * 16][dt * 16], acc_O, D_STRIDE_F32, wmma::mem_row_major);
        }
        __syncthreads();
    }

    float* lse_base = (LSE != nullptr) ? (LSE + (static_cast<int64_t>(batch) * n_heads + head) * T) : nullptr;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int local_r = wid * 16 + r;
        const int gq = q_start + local_r;
        if (gq < T) {
            const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            bf16* out_row = Out_base + static_cast<int64_t>(gq) * q_stride_t;
#pragma unroll
            for (int d = lane; d < HEAD_DIM; d += 32) {
                out_row[d] = detail::f32_to_bf16(smem_O[local_r][d] * inv_l);
            }
            if (lse_base != nullptr && lane == 0) {
                lse_base[gq] = (l_row[r] > 0.0f) ? (m_row[r] + logf(l_row[r])) : -FLT_MAX;
            }
        }
    }
}

// Generic FlashAttention-2 forward fallback for arbitrary head_dim
__global__ void flash_attn_fwd_generic_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    bf16* __restrict__ Out,
    float* __restrict__ LSE,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float softmax_scale,
    bool is_causal) {
    const int q_pos = blockIdx.x;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    if (q_pos >= T) return;

    const int lane      = threadIdx.x & 31;
    const int kv_head   = head / (n_heads / n_kv_heads);
    const int64_t kv_st = static_cast<int64_t>(n_kv_heads) * head_dim;

    const bf16* q_ptr  = Q   + ((static_cast<int64_t>(batch) * T + q_pos) * n_heads + head) * head_dim;
    const bf16* k_base = K   + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * head_dim;
    const bf16* v_base = V   + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * head_dim;
    bf16* o_ptr        = Out + ((static_cast<int64_t>(batch) * T + q_pos) * n_heads + head) * head_dim;

    float q_reg[8], o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? detail::bf16_to_f32(q_ptr[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m = -FLT_MAX, l = 0.0f;
    const int k_limit = is_causal ? (q_pos + 1) : T;

    for (int k = 0; k < k_limit; ++k) {
        const bf16* k_ptr = k_base + static_cast<int64_t>(k) * kv_st;
        const bf16* v_ptr = v_base + static_cast<int64_t>(k) * kv_st;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) dot += q_reg[i] * detail::bf16_to_f32(k_ptr[d]);
        }
        dot = detail::warp_reduce_sum(dot) * softmax_scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = (m > -FLT_MAX * 0.5f) ? expf(m - m_new) : 0.0f;
        const float p     = expf(dot - m_new);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) o_reg[i] = o_reg[i] * alpha + p * detail::bf16_to_f32(v_ptr[d]);
        }
        l = l * alpha + p;
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) o_ptr[d] = detail::f32_to_bf16(o_reg[i] * inv_l);
    }
    if (LSE != nullptr && lane == 0) {
        LSE[(static_cast<int64_t>(batch) * n_heads + head) * T + q_pos] =
            (l > 0.0f) ? (m + logf(l)) : -FLT_MAX;
    }
}

// ============================================================================
// FlashAttention-2 Backward (Deterministic, Zero-AtomicAdd, Register-Resident WMMA!)
//
// High-speed D=64 architecture:
// 1. dkdv: Bc=32, Br=64, 4 Warps (2x2 warp_k x warp_q), 46.5 KiB static smem!
//    - K, V, acc_dK, acc_dV are PERMANENTLY register-resident (0 smem traffic!)
//    - Computes S^T = K @ Q^T and dP^T = V @ dO^T directly -> ZERO transpose!
//    - All 4 SM Tensor Core sub-cores active; 2x more grid blocks (512-1024)
//      to eliminate wave tail effect under GQA (n_kv_heads=2)!
//    - Only 2 __syncthreads() per Br=64 Q tile!
// 2. dq: Br=64, Bc=32, 4 Warps (128 threads), 32.5 KiB static smem!
//    - Q, dO, acc_dQ are PERMANENTLY register-resident!
//    - Fits 3 blocks/SM (12 warps/SM) on Blackwell!
// ============================================================================

__global__ void flash_attn_bwd_preprocess_kernel(
    const bf16* __restrict__ Out,
    const bf16* __restrict__ dOut,
    float* __restrict__ D_buf,
    int B,
    int T,
    int n_heads,
    int head_dim) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane        = threadIdx.x & 31;
    const int total_rows  = B * n_heads * T;
    if (warp_global >= total_rows) return;

    const int t   = warp_global % T;
    const int tmp = warp_global / T;
    const int h   = tmp % n_heads;
    const int b   = tmp / n_heads;

    const int64_t base = ((static_cast<int64_t>(b) * T + t) * n_heads + h) * head_dim;
    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        sum += detail::bf16_to_f32(dOut[base + d]) * detail::bf16_to_f32(Out[base + d]);
    }
    sum = detail::warp_reduce_sum(sum);
    if (lane == 0) D_buf[warp_global] = sum;
}

__global__ void flash_attn_bwd_dkdv_wmma64_reg_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const bf16* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    bf16* __restrict__ dK,
    bf16* __restrict__ dV,
    int T,
    int n_heads,
    int n_kv_heads,
    float softmax_scale,
    bool is_causal) {
    constexpr int HEAD_DIM = 64;
    constexpr int BC = 32;
    constexpr int BR = 64;
    constexpr int D_STRIDE_BF16 = HEAD_DIM + 8; // 72
    constexpr int Q_SUB = 32;                   // each warp_q processes 32 Q rows
    constexpr int S_STRIDE_F32  = Q_SUB + 4;    // 36
    constexpr int P_STRIDE_BF16 = Q_SUB + 8;    // 40
    constexpr int D_VEC8 = HEAD_DIM / 8;        // 8

    const int k_block = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int batch   = blockIdx.z;
    const int k_start = k_block * BC;
    if (k_start >= T) return;

    const int tid    = threadIdx.x; // 0..127 (4 warps)
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int warp_k = wid >> 1; // 0..1 -> K/V rows [warp_k*16 .. warp_k*16+15]
    const int warp_q = wid & 1;  // 0..1 -> Q/dO rows [warp_q*32 .. warp_q*32+31]

    // Total static smem: 9216 + 9216 + 18432 + 5120 + 5120 + 512 = 47,616 B (< 48 KiB!)
    __shared__ __align__(16) bf16  smem_Q[BR][D_STRIDE_BF16];
    __shared__ __align__(16) bf16  smem_dO[BR][D_STRIDE_BF16];
    // Holds per-warp ST (wid*16*36) and dPT ((4+wid)*16*36) during loop,
    // and reused as float[2][32][64] (4096 floats <= 4608) for final warp_q reduction!
    __shared__ __align__(16) float smem_work[8 * 16 * S_STRIDE_F32];
    __shared__ __align__(16) bf16  smem_PT[4][16][P_STRIDE_BF16];
    __shared__ __align__(16) bf16  smem_dST[4][16][P_STRIDE_BF16];
    __shared__ __align__(16) float smem_lse[BR];
    __shared__ __align__(16) float smem_D[BR];

    const int64_t q_stride_t  = static_cast<int64_t>(n_heads) * HEAD_DIM;
    const int64_t kv_stride_t = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const bf16* K_base = K + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const bf16* V_base = V + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    // Stage K into smem_Q[0..31] and V into smem_dO[0..31], then load permanently into registers!
    for (int idx = tid; idx < BC * D_VEC8; idx += 128) {
        const int r  = idx / D_VEC8;
        const int cv = (idx % D_VEC8) << 3;
        const int gt = k_start + r;
        if (gt < T) {
            *reinterpret_cast<uint4*>(&smem_Q[r][cv]) =
                *reinterpret_cast<const uint4*>(K_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
            *reinterpret_cast<uint4*>(&smem_dO[r][cv]) =
                *reinterpret_cast<const uint4*>(V_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
        } else {
            *reinterpret_cast<uint4*>(&smem_Q[r][cv])  = zero_u4;
            *reinterpret_cast<uint4*>(&smem_dO[r][cv]) = zero_u4;
        }
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_K[4];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_V[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dK[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dV[4];

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::load_matrix_sync(frag_K[dt], &smem_Q[warp_k * 16][dt * 16],  D_STRIDE_BF16);
        wmma::load_matrix_sync(frag_V[dt], &smem_dO[warp_k * 16][dt * 16], D_STRIDE_BF16);
        wmma::fill_fragment(acc_dK[dt], 0.0f);
        wmma::fill_fragment(acc_dV[dt], 0.0f);
    }
    __syncthreads();

    float* my_ST  = smem_work + wid * (16 * S_STRIDE_F32);
    float* my_dPT = smem_work + (4 + wid) * (16 * S_STRIDE_F32);

    const int gqa_ratio    = n_heads / n_kv_heads;
    const int q_head_start = kv_head * gqa_ratio;
    const int q_tile_start = is_causal ? (k_start / BR) : 0;
    const int num_q_tiles  = detail::ceil_div(T, BR);
    const int q_sub        = warp_q * Q_SUB;

    for (int gh = 0; gh < gqa_ratio; ++gh) {
        const int h = q_head_start + gh;
        const bf16* Q_base  = Q    + (static_cast<int64_t>(batch) * T * n_heads + h) * HEAD_DIM;
        const bf16* dO_base = dOut + (static_cast<int64_t>(batch) * T * n_heads + h) * HEAD_DIM;
        const float* lse_h  = LSE   + (static_cast<int64_t>(batch) * n_heads + h) * T;
        const float* D_h    = D_buf + (static_cast<int64_t>(batch) * n_heads + h) * T;

        for (int qt = q_tile_start; qt < num_q_tiles; ++qt) {
            const int q_start = qt * BR;

            // 1. Vectorized 128-bit load of Q[64, 64] & dO[64, 64] + lse[64] + D[64]
            for (int idx = tid; idx < BR * D_VEC8; idx += 128) {
                const int r  = idx / D_VEC8;
                const int cv = (idx % D_VEC8) << 3;
                const int gt = q_start + r;
                if (gt < T) {
                    *reinterpret_cast<uint4*>(&smem_Q[r][cv]) =
                        *reinterpret_cast<const uint4*>(Q_base + static_cast<int64_t>(gt) * q_stride_t + cv);
                    *reinterpret_cast<uint4*>(&smem_dO[r][cv]) =
                        *reinterpret_cast<const uint4*>(dO_base + static_cast<int64_t>(gt) * q_stride_t + cv);
                } else {
                    *reinterpret_cast<uint4*>(&smem_Q[r][cv])  = zero_u4;
                    *reinterpret_cast<uint4*>(&smem_dO[r][cv]) = zero_u4;
                }
            }
            if (tid < BR) {
                const int gt = q_start + tid;
                smem_lse[tid] = (gt < T) ? lse_h[gt] : 0.0f;
                smem_D[tid]   = (gt < T) ? D_h[gt]   : 0.0f;
            }
            __syncthreads();

            // 2. Warp-local S^T[16, 32] = K[16, 64] @ Q^T[64, 32] and dP^T[16, 32] = V[16, 64] @ dO^T[64, 32]
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_ST, acc_dPT;
                wmma::fill_fragment(acc_ST, 0.0f);
                wmma::fill_fragment(acc_dPT, 0.0f);
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fQ_t, fdO_t;
                    wmma::load_matrix_sync(fQ_t,  &smem_Q[q_sub + nt * 16][dt * 16],  D_STRIDE_BF16);
                    wmma::load_matrix_sync(fdO_t, &smem_dO[q_sub + nt * 16][dt * 16], D_STRIDE_BF16);
                    wmma::mma_sync(acc_ST,  frag_K[dt], fQ_t,  acc_ST);
                    wmma::mma_sync(acc_dPT, frag_V[dt], fdO_t, acc_dPT);
                }
                wmma::store_matrix_sync(my_ST  + nt * 16, acc_ST,  S_STRIDE_F32, wmma::mem_row_major);
                wmma::store_matrix_sync(my_dPT + nt * 16, acc_dPT, S_STRIDE_F32, wmma::mem_row_major);
            }
            __syncwarp();

            // 3. Zero-transpose P^T & dS^T computation (lane = 0..31 matches Q_SUB = 32!)
            const int gq = q_start + q_sub + lane;
            const float lse_col = smem_lse[q_sub + lane];
            const float D_col   = smem_D[q_sub + lane];
            const bool q_ok     = (gq < T);

#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int gk = k_start + warp_k * 16 + r;
                const bool valid = q_ok && (gk < T) && (!is_causal || gk <= gq);
                float p_val = 0.0f, ds_val = 0.0f;
                if (valid) {
                    const float s  = my_ST[r * S_STRIDE_F32 + lane] * softmax_scale;
                    const float dp = my_dPT[r * S_STRIDE_F32 + lane];
                    p_val  = expf(s - lse_col);
                    ds_val = p_val * (dp - D_col);
                }
                smem_PT[wid][r][lane]  = detail::f32_to_bf16(p_val);
                smem_dST[wid][r][lane] = detail::f32_to_bf16(ds_val);
            }
            __syncwarp();

            // 4. Register-resident accumulate: acc_dV += P^T @ dO and acc_dK += dS^T @ Q
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fPT[2], fdST[2];
            wmma::load_matrix_sync(fPT[0],  &smem_PT[wid][0][0],   P_STRIDE_BF16);
            wmma::load_matrix_sync(fPT[1],  &smem_PT[wid][0][16],  P_STRIDE_BF16);
            wmma::load_matrix_sync(fdST[0], &smem_dST[wid][0][0],  P_STRIDE_BF16);
            wmma::load_matrix_sync(fdST[1], &smem_dST[wid][0][16], P_STRIDE_BF16);

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fdO_b, fQ_b;
                    wmma::load_matrix_sync(fdO_b, &smem_dO[q_sub + kk * 16][dt * 16], D_STRIDE_BF16);
                    wmma::load_matrix_sync(fQ_b,  &smem_Q[q_sub + kk * 16][dt * 16],  D_STRIDE_BF16);
                    wmma::mma_sync(acc_dV[dt], fPT[kk],  fdO_b, acc_dV[dt]);
                    wmma::mma_sync(acc_dK[dt], fdST[kk], fQ_b,  acc_dK[dt]);
                }
            }
            __syncthreads();
        }
    }

    // Final epilogue: merge warp_q=0 and warp_q=1 via smem_work (4096 floats <= 4608) & write dK, dV
    bf16* dK_base = dK + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    bf16* dV_base = dV + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;

    float* merge_buf = smem_work; // layout: [2][32][64]
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::store_matrix_sync(&merge_buf[(warp_q * 32 + warp_k * 16) * HEAD_DIM + dt * 16],
                                acc_dK[dt], HEAD_DIM, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < BC * HEAD_DIM; idx += 128) {
        const int r  = idx / HEAD_DIM;
        const int c  = idx % HEAD_DIM;
        const int gt = k_start + r;
        if (gt < T) {
            const float v = (merge_buf[r * HEAD_DIM + c] + merge_buf[(32 + r) * HEAD_DIM + c]) * softmax_scale;
            dK_base[static_cast<int64_t>(gt) * kv_stride_t + c] = detail::f32_to_bf16(v);
        }
    }
    __syncthreads();

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::store_matrix_sync(&merge_buf[(warp_q * 32 + warp_k * 16) * HEAD_DIM + dt * 16],
                                acc_dV[dt], HEAD_DIM, wmma::mem_row_major);
    }
    __syncthreads();
    for (int idx = tid; idx < BC * HEAD_DIM; idx += 128) {
        const int r  = idx / HEAD_DIM;
        const int c  = idx % HEAD_DIM;
        const int gt = k_start + r;
        if (gt < T) {
            const float v = merge_buf[r * HEAD_DIM + c] + merge_buf[(32 + r) * HEAD_DIM + c];
            dV_base[static_cast<int64_t>(gt) * kv_stride_t + c] = detail::f32_to_bf16(v);
        }
    }
}

__global__ void flash_attn_bwd_dq_wmma64_reg_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const bf16* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    bf16* __restrict__ dQ,
    int T,
    int n_heads,
    int n_kv_heads,
    float softmax_scale,
    bool is_causal) {
    constexpr int HEAD_DIM = 64;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int D_STRIDE_BF16 = HEAD_DIM + 8; // 72
    constexpr int S_STRIDE_F32  = BC + 4;       // 36
    constexpr int DS_STRIDE_BF16 = BC + 8;      // 40
    constexpr int D_VEC8 = HEAD_DIM / 8;        // 8

    const int q_block = blockIdx.x;
    const int head    = blockIdx.y;
    const int batch   = blockIdx.z;
    const int q_start = q_block * BR;
    if (q_start >= T) return;

    const int kv_head = head / (n_heads / n_kv_heads);
    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // Total static smem: 4608 + 4608 + 18432 + 5120 + 512 = 33,280 B (32.5 KiB -> 3 blocks/SM!)
    __shared__ __align__(16) bf16  smem_K[BC][D_STRIDE_BF16];
    __shared__ __align__(16) bf16  smem_V[BC][D_STRIDE_BF16];
    // Reused for initial Q/dO staging (18432B >= 2*64*72*2=18432B!), S+dP during loop, and dQ epilogue (16384B)!
    __shared__ __align__(16) float smem_work[2 * BR * S_STRIDE_F32]; // 4608 floats = 18,432 B
    __shared__ __align__(16) bf16  smem_dS[BR][DS_STRIDE_BF16];
    __shared__ __align__(16) float smem_lse[BR];
    __shared__ __align__(16) float smem_D[BR];

    const int64_t q_stride_t  = static_cast<int64_t>(n_heads) * HEAD_DIM;
    const int64_t kv_stride_t = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const bf16* Q_base  = Q    + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    const bf16* dO_base = dOut + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    const bf16* K_base  = K    + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const bf16* V_base  = V    + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const float* lse_h  = LSE   + (static_cast<int64_t>(batch) * n_heads + head) * T;
    const float* D_h    = D_buf + (static_cast<int64_t>(batch) * n_heads + head) * T;
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    // Stage Q and dO into smem_work -> load permanently into warp Tensor Core fragments!
    bf16* stage_Q  = reinterpret_cast<bf16*>(smem_work);
    bf16* stage_dO = stage_Q + BR * D_STRIDE_BF16; // exactly 9216B + 9216B = 18432B
    for (int idx = tid; idx < BR * D_VEC8; idx += 128) {
        const int r  = idx / D_VEC8;
        const int cv = (idx % D_VEC8) << 3;
        const int gt = q_start + r;
        if (gt < T) {
            *reinterpret_cast<uint4*>(&stage_Q[r * D_STRIDE_BF16 + cv]) =
                *reinterpret_cast<const uint4*>(Q_base + static_cast<int64_t>(gt) * q_stride_t + cv);
            *reinterpret_cast<uint4*>(&stage_dO[r * D_STRIDE_BF16 + cv]) =
                *reinterpret_cast<const uint4*>(dO_base + static_cast<int64_t>(gt) * q_stride_t + cv);
        } else {
            *reinterpret_cast<uint4*>(&stage_Q[r * D_STRIDE_BF16 + cv])  = zero_u4;
            *reinterpret_cast<uint4*>(&stage_dO[r * D_STRIDE_BF16 + cv]) = zero_u4;
        }
    }
    if (tid < BR) {
        const int gt = q_start + tid;
        smem_lse[tid] = (gt < T) ? lse_h[gt] : 0.0f;
        smem_D[tid]   = (gt < T) ? D_h[gt]   : 0.0f;
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_Q[4];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_dO[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dQ[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::load_matrix_sync(frag_Q[dt],  &stage_Q[(wid * 16) * D_STRIDE_BF16 + dt * 16],  D_STRIDE_BF16);
        wmma::load_matrix_sync(frag_dO[dt], &stage_dO[(wid * 16) * D_STRIDE_BF16 + dt * 16], D_STRIDE_BF16);
        wmma::fill_fragment(acc_dQ[dt], 0.0f);
    }
    __syncthreads();

    float* smem_S  = smem_work;
    float* smem_dP = smem_work + BR * S_STRIDE_F32;

    const int max_k_pos    = is_causal ? min(T, q_start + BR) : T;
    const int num_kv_tiles = detail::ceil_div(max_k_pos, BC);

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int k_start = kt * BC;
        for (int idx = tid; idx < BC * D_VEC8; idx += 128) {
            const int r  = idx / D_VEC8;
            const int cv = (idx % D_VEC8) << 3;
            const int gt = k_start + r;
            if (gt < T) {
                *reinterpret_cast<uint4*>(&smem_K[r][cv]) =
                    *reinterpret_cast<const uint4*>(K_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
                *reinterpret_cast<uint4*>(&smem_V[r][cv]) =
                    *reinterpret_cast<const uint4*>(V_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
            } else {
                *reinterpret_cast<uint4*>(&smem_K[r][cv]) = zero_u4;
                *reinterpret_cast<uint4*>(&smem_V[r][cv]) = zero_u4;
            }
        }
        __syncthreads();

        // Warp-local S[16, 32] = Q @ K^T and dP[16, 32] = dO @ V^T
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_S, acc_dP;
            wmma::fill_fragment(acc_S, 0.0f);
            wmma::fill_fragment(acc_dP, 0.0f);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fK, fV;
                wmma::load_matrix_sync(fK, &smem_K[nt * 16][dt * 16], D_STRIDE_BF16);
                wmma::load_matrix_sync(fV, &smem_V[nt * 16][dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_S,  frag_Q[dt],  fK, acc_S);
                wmma::mma_sync(acc_dP, frag_dO[dt], fV, acc_dP);
            }
            wmma::store_matrix_sync(&smem_S[(wid * 16) * S_STRIDE_F32 + nt * 16],  acc_S,  S_STRIDE_F32, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem_dP[(wid * 16) * S_STRIDE_F32 + nt * 16], acc_dP, S_STRIDE_F32, wmma::mem_row_major);
        }
        __syncwarp();

        // Warp-local dS[16, 32] (each lane = 1 of 32 columns!)
        const int gk = k_start + lane;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int local_r = wid * 16 + r;
            const int gq = q_start + local_r;
            const bool valid = (gq < T) && (gk < T) && (!is_causal || gk <= gq);
            float ds_val = 0.0f;
            if (valid) {
                const float s  = smem_S[local_r * S_STRIDE_F32 + lane] * softmax_scale;
                const float dp = smem_dP[local_r * S_STRIDE_F32 + lane];
                const float p  = expf(s - smem_lse[local_r]);
                ds_val = p * (dp - smem_D[local_r]);
            }
            smem_dS[local_r][lane] = detail::f32_to_bf16(ds_val);
        }
        __syncwarp();

        // Register-resident accumulate: acc_dQ += dS[16, 32] @ K[32, 64]
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fdS[2];
        wmma::load_matrix_sync(fdS[0], &smem_dS[wid * 16][0],  DS_STRIDE_BF16);
        wmma::load_matrix_sync(fdS[1], &smem_dS[wid * 16][16], DS_STRIDE_BF16);

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fK_b;
                wmma::load_matrix_sync(fK_b, &smem_K[kk * 16][dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_dQ[dt], fdS[kk], fK_b, acc_dQ[dt]);
            }
        }
        __syncthreads();
    }

    // Epilogue: reuse smem_work (4096 floats <= 4608) to store & write dQ
    float* out_buf = smem_work;
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        wmma::store_matrix_sync(&out_buf[(wid * 16) * HEAD_DIM + dt * 16],
                                acc_dQ[dt], HEAD_DIM, wmma::mem_row_major);
    }
    __syncthreads();

    bf16* dQ_base = dQ + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    for (int idx = tid; idx < BR * HEAD_DIM; idx += 128) {
        const int r  = idx / HEAD_DIM;
        const int c  = idx % HEAD_DIM;
        const int gt = q_start + r;
        if (gt < T) {
            dQ_base[static_cast<int64_t>(gt) * q_stride_t + c] =
                detail::f32_to_bf16(out_buf[r * HEAD_DIM + c] * softmax_scale);
        }
    }
}

// D=128 backward WMMA kernels (2 warps = 64 threads, Br=32, Bc=32)
template <int HEAD_DIM>
__global__ void flash_attn_bwd_dkdv_wmma_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const bf16* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    bf16* __restrict__ dK,
    bf16* __restrict__ dV,
    int T,
    int n_heads,
    int n_kv_heads,
    float softmax_scale,
    bool is_causal) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int D_STRIDE_BF16 = HEAD_DIM + 8;
    constexpr int D_STRIDE_F32  = HEAD_DIM + 4;
    constexpr int S_STRIDE_F32  = BC + 4;
    constexpr int P_STRIDE_BF16 = BR + 8;
    constexpr int D_TILES = HEAD_DIM / 16;
    constexpr int D_VEC8  = HEAD_DIM / 8;

    const int k_block = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int batch   = blockIdx.z;
    const int k_start = k_block * BC;
    if (k_start >= T) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    size_t off = 0;
    auto alloc_smem = [&](size_t bytes) -> void* {
        off = (off + 15ULL) & ~15ULL;
        void* p = smem_raw + off;
        off += bytes;
        return p;
    };

    bf16*  smem_K   = static_cast<bf16*>(alloc_smem(BC * D_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_V   = static_cast<bf16*>(alloc_smem(BC * D_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_Q   = static_cast<bf16*>(alloc_smem(BR * D_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_dO  = static_cast<bf16*>(alloc_smem(BR * D_STRIDE_BF16 * sizeof(bf16)));
    float* smem_dK  = static_cast<float*>(alloc_smem(BC * D_STRIDE_F32 * sizeof(float)));
    float* smem_dV  = static_cast<float*>(alloc_smem(BC * D_STRIDE_F32 * sizeof(float)));
    float* smem_S   = static_cast<float*>(alloc_smem(BR * S_STRIDE_F32 * sizeof(float)));
    float* smem_dP  = static_cast<float*>(alloc_smem(BR * S_STRIDE_F32 * sizeof(float)));
    bf16*  smem_PT  = static_cast<bf16*>(alloc_smem(BC * P_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_dST = static_cast<bf16*>(alloc_smem(BC * P_STRIDE_BF16 * sizeof(bf16)));
    float* smem_lse = static_cast<float*>(alloc_smem(BR * sizeof(float)));
    float* smem_D   = static_cast<float*>(alloc_smem(BR * sizeof(float)));

    const int64_t q_stride_t  = static_cast<int64_t>(n_heads) * HEAD_DIM;
    const int64_t kv_stride_t = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const bf16* K_base = K + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const bf16* V_base = V + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    for (int idx = tid; idx < BC * D_VEC8; idx += 64) {
        const int r = idx / D_VEC8;
        const int cv = (idx % D_VEC8) << 3;
        const int gt = k_start + r;
        if (gt < T) {
            *reinterpret_cast<uint4*>(&smem_K[r * D_STRIDE_BF16 + cv]) =
                *reinterpret_cast<const uint4*>(K_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
            *reinterpret_cast<uint4*>(&smem_V[r * D_STRIDE_BF16 + cv]) =
                *reinterpret_cast<const uint4*>(V_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
        } else {
            *reinterpret_cast<uint4*>(&smem_K[r * D_STRIDE_BF16 + cv]) = zero_u4;
            *reinterpret_cast<uint4*>(&smem_V[r * D_STRIDE_BF16 + cv]) = zero_u4;
        }
    }
    for (int idx = tid; idx < BC * (D_STRIDE_F32 / 4); idx += 64) {
        reinterpret_cast<float4*>(smem_dK)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(smem_dV)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    const int gqa_ratio    = n_heads / n_kv_heads;
    const int q_head_start = kv_head * gqa_ratio;
    const int q_tile_start = is_causal ? (k_start / BR) : 0;
    const int num_q_tiles  = detail::ceil_div(T, BR);

    for (int gh = 0; gh < gqa_ratio; ++gh) {
        const int h = q_head_start + gh;
        const bf16* Q_base  = Q    + (static_cast<int64_t>(batch) * T * n_heads + h) * HEAD_DIM;
        const bf16* dO_base = dOut + (static_cast<int64_t>(batch) * T * n_heads + h) * HEAD_DIM;
        const float* lse_h  = LSE   + (static_cast<int64_t>(batch) * n_heads + h) * T;
        const float* D_h    = D_buf + (static_cast<int64_t>(batch) * n_heads + h) * T;

        for (int qt = q_tile_start; qt < num_q_tiles; ++qt) {
            const int q_start = qt * BR;
            for (int idx = tid; idx < BR * D_VEC8; idx += 64) {
                const int r = idx / D_VEC8;
                const int cv = (idx % D_VEC8) << 3;
                const int gt = q_start + r;
                if (gt < T) {
                    *reinterpret_cast<uint4*>(&smem_Q[r * D_STRIDE_BF16 + cv]) =
                        *reinterpret_cast<const uint4*>(Q_base + static_cast<int64_t>(gt) * q_stride_t + cv);
                    *reinterpret_cast<uint4*>(&smem_dO[r * D_STRIDE_BF16 + cv]) =
                        *reinterpret_cast<const uint4*>(dO_base + static_cast<int64_t>(gt) * q_stride_t + cv);
                } else {
                    *reinterpret_cast<uint4*>(&smem_Q[r * D_STRIDE_BF16 + cv])  = zero_u4;
                    *reinterpret_cast<uint4*>(&smem_dO[r * D_STRIDE_BF16 + cv]) = zero_u4;
                }
            }
            if (tid < BR) {
                const int gt = q_start + tid;
                smem_lse[tid] = (gt < T) ? lse_h[gt] : 0.0f;
                smem_D[tid]   = (gt < T) ? D_h[gt]   : 0.0f;
            }
            __syncthreads();

#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_S, acc_dP;
                wmma::fill_fragment(acc_S, 0.0f);
                wmma::fill_fragment(acc_dP, 0.0f);
#pragma unroll
                for (int dt = 0; dt < D_TILES; ++dt) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fQ, fdO;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fK, fV;
                    wmma::load_matrix_sync(fQ,  &smem_Q[(wid * 16) * D_STRIDE_BF16 + dt * 16],  D_STRIDE_BF16);
                    wmma::load_matrix_sync(fdO, &smem_dO[(wid * 16) * D_STRIDE_BF16 + dt * 16], D_STRIDE_BF16);
                    wmma::load_matrix_sync(fK,  &smem_K[(nt * 16) * D_STRIDE_BF16 + dt * 16],   D_STRIDE_BF16);
                    wmma::load_matrix_sync(fV,  &smem_V[(nt * 16) * D_STRIDE_BF16 + dt * 16],   D_STRIDE_BF16);
                    wmma::mma_sync(acc_S,  fQ,  fK, acc_S);
                    wmma::mma_sync(acc_dP, fdO, fV, acc_dP);
                }
                wmma::store_matrix_sync(&smem_S[(wid * 16) * S_STRIDE_F32 + nt * 16],  acc_S,  S_STRIDE_F32, wmma::mem_row_major);
                wmma::store_matrix_sync(&smem_dP[(wid * 16) * S_STRIDE_F32 + nt * 16], acc_dP, S_STRIDE_F32, wmma::mem_row_major);
            }
            __syncthreads();

            for (int idx = tid; idx < BR * BC; idx += 64) {
                const int r = idx / BC;
                const int c = idx % BC;
                const int gq = q_start + r;
                const int gk = k_start + c;
                const bool valid = (gq < T) && (gk < T) && (!is_causal || gk <= gq);
                float p_val = 0.0f, ds_val = 0.0f;
                if (valid) {
                    const float s  = smem_S[r * S_STRIDE_F32 + c] * softmax_scale;
                    const float dp = smem_dP[r * S_STRIDE_F32 + c];
                    p_val  = expf(s - smem_lse[r]);
                    ds_val = p_val * (dp - smem_D[r]);
                }
                smem_PT[c * P_STRIDE_BF16 + r]  = detail::f32_to_bf16(p_val);
                smem_dST[c * P_STRIDE_BF16 + r] = detail::f32_to_bf16(ds_val);
            }
            __syncthreads();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fPT[2], fdST[2];
            wmma::load_matrix_sync(fPT[0],  &smem_PT[(wid * 16) * P_STRIDE_BF16 + 0],   P_STRIDE_BF16);
            wmma::load_matrix_sync(fPT[1],  &smem_PT[(wid * 16) * P_STRIDE_BF16 + 16],  P_STRIDE_BF16);
            wmma::load_matrix_sync(fdST[0], &smem_dST[(wid * 16) * P_STRIDE_BF16 + 0],  P_STRIDE_BF16);
            wmma::load_matrix_sync(fdST[1], &smem_dST[(wid * 16) * P_STRIDE_BF16 + 16], P_STRIDE_BF16);

#pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dV, acc_dK;
                wmma::load_matrix_sync(acc_dV, &smem_dV[(wid * 16) * D_STRIDE_F32 + dt * 16], D_STRIDE_F32, wmma::mem_row_major);
                wmma::load_matrix_sync(acc_dK, &smem_dK[(wid * 16) * D_STRIDE_F32 + dt * 16], D_STRIDE_F32, wmma::mem_row_major);
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fdO_b, fQ_b;
                    wmma::load_matrix_sync(fdO_b, &smem_dO[(kk * 16) * D_STRIDE_BF16 + dt * 16], D_STRIDE_BF16);
                    wmma::load_matrix_sync(fQ_b,  &smem_Q[(kk * 16) * D_STRIDE_BF16 + dt * 16],  D_STRIDE_BF16);
                    wmma::mma_sync(acc_dV, fPT[kk],  fdO_b, acc_dV);
                    wmma::mma_sync(acc_dK, fdST[kk], fQ_b,  acc_dK);
                }
                wmma::store_matrix_sync(&smem_dV[(wid * 16) * D_STRIDE_F32 + dt * 16], acc_dV, D_STRIDE_F32, wmma::mem_row_major);
                wmma::store_matrix_sync(&smem_dK[(wid * 16) * D_STRIDE_F32 + dt * 16], acc_dK, D_STRIDE_F32, wmma::mem_row_major);
            }
            __syncthreads();
        }
    }

    bf16* dK_base = dK + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    bf16* dV_base = dV + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    for (int idx = tid; idx < BC * HEAD_DIM; idx += 64) {
        const int r = idx / HEAD_DIM;
        const int c = idx % HEAD_DIM;
        const int gt = k_start + r;
        if (gt < T) {
            dK_base[static_cast<int64_t>(gt) * kv_stride_t + c] =
                detail::f32_to_bf16(smem_dK[r * D_STRIDE_F32 + c] * softmax_scale);
            dV_base[static_cast<int64_t>(gt) * kv_stride_t + c] =
                detail::f32_to_bf16(smem_dV[r * D_STRIDE_F32 + c]);
        }
    }
}

template <int HEAD_DIM>
__global__ void flash_attn_bwd_dq_wmma_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const bf16* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    bf16* __restrict__ dQ,
    int T,
    int n_heads,
    int n_kv_heads,
    float softmax_scale,
    bool is_causal) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int D_STRIDE_BF16 = HEAD_DIM + 8;
    constexpr int D_STRIDE_F32  = HEAD_DIM + 4;
    constexpr int S_STRIDE_F32  = BC + 4;
    constexpr int DS_STRIDE_BF16 = BC + 8;
    constexpr int D_TILES = HEAD_DIM / 16;
    constexpr int D_VEC8  = HEAD_DIM / 8;

    const int q_block = blockIdx.x;
    const int head    = blockIdx.y;
    const int batch   = blockIdx.z;
    const int q_start = q_block * BR;
    if (q_start >= T) return;

    const int kv_head = head / (n_heads / n_kv_heads);
    const int tid = threadIdx.x;
    const int wid = tid >> 5;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    size_t off = 0;
    auto alloc_smem = [&](size_t bytes) -> void* {
        off = (off + 15ULL) & ~15ULL;
        void* p = smem_raw + off;
        off += bytes;
        return p;
    };

    bf16*  smem_Q   = static_cast<bf16*>(alloc_smem(BR * D_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_dO  = static_cast<bf16*>(alloc_smem(BR * D_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_K   = static_cast<bf16*>(alloc_smem(BC * D_STRIDE_BF16 * sizeof(bf16)));
    bf16*  smem_V   = static_cast<bf16*>(alloc_smem(BC * D_STRIDE_BF16 * sizeof(bf16)));
    float* smem_dQ  = static_cast<float*>(alloc_smem(BR * D_STRIDE_F32 * sizeof(float)));
    float* smem_S   = static_cast<float*>(alloc_smem(BR * S_STRIDE_F32 * sizeof(float)));
    float* smem_dP  = static_cast<float*>(alloc_smem(BR * S_STRIDE_F32 * sizeof(float)));
    bf16*  smem_dS  = static_cast<bf16*>(alloc_smem(BR * DS_STRIDE_BF16 * sizeof(bf16)));
    float* smem_lse = static_cast<float*>(alloc_smem(BR * sizeof(float)));
    float* smem_D   = static_cast<float*>(alloc_smem(BR * sizeof(float)));

    const int64_t q_stride_t  = static_cast<int64_t>(n_heads) * HEAD_DIM;
    const int64_t kv_stride_t = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;

    const bf16* Q_base  = Q    + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    const bf16* dO_base = dOut + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    const bf16* K_base  = K    + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const bf16* V_base  = V    + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * HEAD_DIM;
    const float* lse_h  = LSE   + (static_cast<int64_t>(batch) * n_heads + head) * T;
    const float* D_h    = D_buf + (static_cast<int64_t>(batch) * n_heads + head) * T;
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    for (int idx = tid; idx < BR * D_VEC8; idx += 64) {
        const int r = idx / D_VEC8;
        const int cv = (idx % D_VEC8) << 3;
        const int gt = q_start + r;
        if (gt < T) {
            *reinterpret_cast<uint4*>(&smem_Q[r * D_STRIDE_BF16 + cv]) =
                *reinterpret_cast<const uint4*>(Q_base + static_cast<int64_t>(gt) * q_stride_t + cv);
            *reinterpret_cast<uint4*>(&smem_dO[r * D_STRIDE_BF16 + cv]) =
                *reinterpret_cast<const uint4*>(dO_base + static_cast<int64_t>(gt) * q_stride_t + cv);
        } else {
            *reinterpret_cast<uint4*>(&smem_Q[r * D_STRIDE_BF16 + cv])  = zero_u4;
            *reinterpret_cast<uint4*>(&smem_dO[r * D_STRIDE_BF16 + cv]) = zero_u4;
        }
    }
    if (tid < BR) {
        const int gt = q_start + tid;
        smem_lse[tid] = (gt < T) ? lse_h[gt] : 0.0f;
        smem_D[tid]   = (gt < T) ? D_h[gt]   : 0.0f;
    }
    for (int idx = tid; idx < BR * (D_STRIDE_F32 / 4); idx += 64) {
        reinterpret_cast<float4*>(smem_dQ)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    const int max_k_pos    = is_causal ? min(T, q_start + BR) : T;
    const int num_kv_tiles = detail::ceil_div(max_k_pos, BC);

    for (int kt = 0; kt < num_kv_tiles; ++kt) {
        const int k_start = kt * BC;
        for (int idx = tid; idx < BC * D_VEC8; idx += 64) {
            const int r = idx / D_VEC8;
            const int cv = (idx % D_VEC8) << 3;
            const int gt = k_start + r;
            if (gt < T) {
                *reinterpret_cast<uint4*>(&smem_K[r * D_STRIDE_BF16 + cv]) =
                    *reinterpret_cast<const uint4*>(K_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
                *reinterpret_cast<uint4*>(&smem_V[r * D_STRIDE_BF16 + cv]) =
                    *reinterpret_cast<const uint4*>(V_base + static_cast<int64_t>(gt) * kv_stride_t + cv);
            } else {
                *reinterpret_cast<uint4*>(&smem_K[r * D_STRIDE_BF16 + cv]) = zero_u4;
                *reinterpret_cast<uint4*>(&smem_V[r * D_STRIDE_BF16 + cv]) = zero_u4;
            }
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_S, acc_dP;
            wmma::fill_fragment(acc_S, 0.0f);
            wmma::fill_fragment(acc_dP, 0.0f);
#pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fQ, fdO;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fK, fV;
                wmma::load_matrix_sync(fQ,  &smem_Q[(wid * 16) * D_STRIDE_BF16 + dt * 16],  D_STRIDE_BF16);
                wmma::load_matrix_sync(fdO, &smem_dO[(wid * 16) * D_STRIDE_BF16 + dt * 16], D_STRIDE_BF16);
                wmma::load_matrix_sync(fK,  &smem_K[(nt * 16) * D_STRIDE_BF16 + dt * 16],   D_STRIDE_BF16);
                wmma::load_matrix_sync(fV,  &smem_V[(nt * 16) * D_STRIDE_BF16 + dt * 16],   D_STRIDE_BF16);
                wmma::mma_sync(acc_S,  fQ,  fK, acc_S);
                wmma::mma_sync(acc_dP, fdO, fV, acc_dP);
            }
            wmma::store_matrix_sync(&smem_S[(wid * 16) * S_STRIDE_F32 + nt * 16],  acc_S,  S_STRIDE_F32, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem_dP[(wid * 16) * S_STRIDE_F32 + nt * 16], acc_dP, S_STRIDE_F32, wmma::mem_row_major);
        }
        __syncthreads();

        for (int idx = tid; idx < BR * BC; idx += 64) {
            const int r = idx / BC;
            const int c = idx % BC;
            const int gq = q_start + r;
            const int gk = k_start + c;
            const bool valid = (gq < T) && (gk < T) && (!is_causal || gk <= gq);
            float ds_val = 0.0f;
            if (valid) {
                const float s  = smem_S[r * S_STRIDE_F32 + c] * softmax_scale;
                const float dp = smem_dP[r * S_STRIDE_F32 + c];
                const float p  = expf(s - smem_lse[r]);
                ds_val = p * (dp - smem_D[r]);
            }
            smem_dS[r * DS_STRIDE_BF16 + c] = detail::f32_to_bf16(ds_val);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fdS[2];
        wmma::load_matrix_sync(fdS[0], &smem_dS[(wid * 16) * DS_STRIDE_BF16 + 0],  DS_STRIDE_BF16);
        wmma::load_matrix_sync(fdS[1], &smem_dS[(wid * 16) * DS_STRIDE_BF16 + 16], DS_STRIDE_BF16);

#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dQ;
            wmma::load_matrix_sync(acc_dQ, &smem_dQ[(wid * 16) * D_STRIDE_F32 + dt * 16], D_STRIDE_F32, wmma::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fK_b;
                wmma::load_matrix_sync(fK_b, &smem_K[(kk * 16) * D_STRIDE_BF16 + dt * 16], D_STRIDE_BF16);
                wmma::mma_sync(acc_dQ, fdS[kk], fK_b, acc_dQ);
            }
            wmma::store_matrix_sync(&smem_dQ[(wid * 16) * D_STRIDE_F32 + dt * 16], acc_dQ, D_STRIDE_F32, wmma::mem_row_major);
        }
        __syncthreads();
    }

    bf16* dQ_base = dQ + (static_cast<int64_t>(batch) * T * n_heads + head) * HEAD_DIM;
    for (int idx = tid; idx < BR * HEAD_DIM; idx += 64) {
        const int r = idx / HEAD_DIM;
        const int c = idx % HEAD_DIM;
        const int gt = q_start + r;
        if (gt < T) {
            dQ_base[static_cast<int64_t>(gt) * q_stride_t + c] =
                detail::f32_to_bf16(smem_dQ[r * D_STRIDE_F32 + c] * softmax_scale);
        }
    }
}

// Generic backward fallback for arbitrary head_dim != 64, 128
__global__ void flash_attn_bwd_generic_dq_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const bf16* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    bf16* __restrict__ dQ,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float softmax_scale,
    bool is_causal) {
    const int q_pos = blockIdx.x;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    if (q_pos >= T) return;

    const int lane    = threadIdx.x & 31;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int64_t kv_st = static_cast<int64_t>(n_kv_heads) * head_dim;

    const bf16* q_ptr  = Q    + ((static_cast<int64_t>(batch) * T + q_pos) * n_heads + head) * head_dim;
    const bf16* do_ptr = dOut + ((static_cast<int64_t>(batch) * T + q_pos) * n_heads + head) * head_dim;
    const bf16* k_base = K    + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * head_dim;
    const bf16* v_base = V    + (static_cast<int64_t>(batch) * T * n_kv_heads + kv_head) * head_dim;
    bf16* dq_ptr       = dQ   + ((static_cast<int64_t>(batch) * T + q_pos) * n_heads + head) * head_dim;

    const float lse_q = LSE[(static_cast<int64_t>(batch) * n_heads + head) * T + q_pos];
    const float D_q   = D_buf[(static_cast<int64_t>(batch) * n_heads + head) * T + q_pos];

    float q_reg[8], do_reg[8], dq_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        q_reg[i]  = (d < head_dim) ? detail::bf16_to_f32(q_ptr[d]) : 0.0f;
        do_reg[i] = (d < head_dim) ? detail::bf16_to_f32(do_ptr[d]) : 0.0f;
        dq_reg[i] = 0.0f;
    }

    const int k_limit = is_causal ? (q_pos + 1) : T;
    for (int k = 0; k < k_limit; ++k) {
        const bf16* k_ptr = k_base + static_cast<int64_t>(k) * kv_st;
        const bf16* v_ptr = v_base + static_cast<int64_t>(k) * kv_st;
        float s = 0.0f, dp = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) {
                s  += q_reg[i]  * detail::bf16_to_f32(k_ptr[d]);
                dp += do_reg[i] * detail::bf16_to_f32(v_ptr[d]);
            }
        }
        s  = detail::warp_reduce_sum(s) * softmax_scale;
        dp = detail::warp_reduce_sum(dp);
        const float p  = expf(s - lse_q);
        const float ds = p * (dp - D_q) * softmax_scale;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) dq_reg[i] += ds * detail::bf16_to_f32(k_ptr[d]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) dq_ptr[d] = detail::f32_to_bf16(dq_reg[i]);
    }
}

__global__ void flash_attn_bwd_generic_dkdv_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const bf16* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    bf16* __restrict__ dK,
    bf16* __restrict__ dV,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float softmax_scale,
    bool is_causal) {
    const int k_pos   = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int batch   = blockIdx.z;
    if (k_pos >= T) return;

    const int lane    = threadIdx.x & 31;
    const int64_t q_st = static_cast<int64_t>(n_heads) * head_dim;

    const bf16* k_ptr = K  + ((static_cast<int64_t>(batch) * T + k_pos) * n_kv_heads + kv_head) * head_dim;
    const bf16* v_ptr = V  + ((static_cast<int64_t>(batch) * T + k_pos) * n_kv_heads + kv_head) * head_dim;
    bf16* dk_ptr      = dK + ((static_cast<int64_t>(batch) * T + k_pos) * n_kv_heads + kv_head) * head_dim;
    bf16* dv_ptr      = dV + ((static_cast<int64_t>(batch) * T + k_pos) * n_kv_heads + kv_head) * head_dim;

    float k_reg[8], v_reg[8], dk_reg[8], dv_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        k_reg[i]  = (d < head_dim) ? detail::bf16_to_f32(k_ptr[d]) : 0.0f;
        v_reg[i]  = (d < head_dim) ? detail::bf16_to_f32(v_ptr[d]) : 0.0f;
        dk_reg[i] = 0.0f;
        dv_reg[i] = 0.0f;
    }

    const int gqa_ratio = n_heads / n_kv_heads;
    const int q_start_t = is_causal ? k_pos : 0;

    for (int gh = 0; gh < gqa_ratio; ++gh) {
        const int h = kv_head * gqa_ratio + gh;
        const bf16* q_base  = Q    + (static_cast<int64_t>(batch) * T * n_heads + h) * head_dim;
        const bf16* do_base = dOut + (static_cast<int64_t>(batch) * T * n_heads + h) * head_dim;
        const float* lse_h  = LSE   + (static_cast<int64_t>(batch) * n_heads + h) * T;
        const float* D_h    = D_buf + (static_cast<int64_t>(batch) * n_heads + h) * T;

        for (int q = q_start_t; q < T; ++q) {
            const bf16* q_ptr  = q_base  + static_cast<int64_t>(q) * q_st;
            const bf16* do_ptr = do_base + static_cast<int64_t>(q) * q_st;
            float s = 0.0f, dp = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < head_dim) {
                    s  += detail::bf16_to_f32(q_ptr[d]) * k_reg[i];
                    dp += detail::bf16_to_f32(do_ptr[d]) * v_reg[i];
                }
            }
            s  = detail::warp_reduce_sum(s) * softmax_scale;
            dp = detail::warp_reduce_sum(dp);
            const float p  = expf(s - lse_h[q]);
            const float ds = p * (dp - D_h[q]) * softmax_scale;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane + i * 32;
                if (d < head_dim) {
                    dv_reg[i] += p  * detail::bf16_to_f32(do_ptr[d]);
                    dk_reg[i] += ds * detail::bf16_to_f32(q_ptr[d]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) {
            dk_ptr[d] = detail::f32_to_bf16(dk_reg[i]);
            dv_ptr[d] = detail::f32_to_bf16(dv_reg[i]);
        }
    }
}

// ============================================================================
// Paged KV Cache Append & Split-K FlashDecoding (CUDA Graph Compatible!)
// ============================================================================

__global__ void paged_kv_cache_append_kernel(
    const bf16* __restrict__ k_new,
    const bf16* __restrict__ v_new,
    bf16* __restrict__ k_cache,
    bf16* __restrict__ v_cache,
    const int32_t* __restrict__ slot_mapping,
    int num_tokens,
    int n_kv_heads,
    int head_dim,
    int block_size) {
    const int idx = blockIdx.x;
    const int tok = idx / n_kv_heads;
    const int kh  = idx % n_kv_heads;
    if (tok >= num_tokens) return;

    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;

    const int block_id  = slot / block_size;
    const int block_off = slot % block_size;

    const int64_t src_off = (static_cast<int64_t>(tok) * n_kv_heads + kh) * head_dim;
    const int64_t dst_off = (((static_cast<int64_t>(block_id) * n_kv_heads + kh) * block_size) + block_off) * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_cache[dst_off + d] = k_new[src_off + d];
        v_cache[dst_off + d] = v_new[src_off + d];
    }
}

__global__ void flash_decoding_splitk_stage1_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ k_cache,
    const bf16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    int num_splits,
    float softmax_scale) {
    const int split_idx = blockIdx.x;
    const int head      = blockIdx.y;
    const int batch     = blockIdx.z;

    const int seq_len    = seq_lens[batch];
    const int split_size = detail::ceil_div(seq_len, num_splits);
    const int t_start    = split_idx * split_size;
    const int t_end      = min(seq_len, t_start + split_size);

    const int64_t meta_idx = (static_cast<int64_t>(batch) * n_heads + head) * num_splits + split_idx;
    float* out_dst = partial_out + meta_idx * head_dim;

    if (t_start >= t_end) {
        if (threadIdx.x == 0) {
            partial_m[meta_idx] = -FLT_MAX;
            partial_l[meta_idx] = 0.0f;
        }
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) out_dst[d] = 0.0f;
        return;
    }

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int nwarps  = blockDim.x >> 5;
    const int kv_head = head / (n_heads / n_kv_heads);

    const bf16* q_ptr     = Q + (static_cast<int64_t>(batch) * n_heads + head) * head_dim;
    const int32_t* btable = block_table + static_cast<int64_t>(batch) * max_blocks_per_seq;

    float q_reg[8], o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? detail::bf16_to_f32(q_ptr[d]) : 0.0f;
        o_reg[i] = 0.0f;
    }

    float m_w = -FLT_MAX, l_w = 0.0f;
    for (int t = t_start + wid; t < t_end; t += nwarps) {
        const int blk_logical = t / block_size;
        const int blk_off     = t % block_size;
        const int blk_phys    = btable[blk_logical];
        const int64_t kv_off  =
            (((static_cast<int64_t>(blk_phys) * n_kv_heads + kv_head) * block_size) + blk_off) * head_dim;

        const bf16* k_ptr = k_cache + kv_off;
        const bf16* v_ptr = v_cache + kv_off;

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) dot += q_reg[i] * detail::bf16_to_f32(k_ptr[d]);
        }
        dot = detail::warp_reduce_sum(dot) * softmax_scale;

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w > -FLT_MAX * 0.5f) ? expf(m_w - m_new) : 0.0f;
        const float p     = expf(dot - m_new);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < head_dim) o_reg[i] = o_reg[i] * alpha + p * detail::bf16_to_f32(v_ptr[d]);
        }
        l_w = l_w * alpha + p;
        m_w = m_new;
    }

    extern __shared__ float smem[];
    float* smem_m = smem;
    float* smem_l = smem + nwarps;
    float* smem_o = smem + 2 * nwarps;

    if (lane == 0) { smem_m[wid] = m_w; smem_l[wid] = l_w; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < head_dim) smem_o[wid * head_dim + d] = o_reg[i];
    }
    __syncthreads();

    float m_blk = -FLT_MAX;
    for (int w = 0; w < nwarps; ++w) m_blk = fmaxf(m_blk, smem_m[w]);
    float l_blk = 0.0f;
    for (int w = 0; w < nwarps; ++w) {
        if (smem_l[w] > 0.0f) l_blk += smem_l[w] * expf(smem_m[w] - m_blk);
    }

    if (threadIdx.x == 0) {
        partial_m[meta_idx] = m_blk;
        partial_l[meta_idx] = l_blk;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (smem_l[w] > 0.0f) acc += smem_o[w * head_dim + d] * expf(smem_m[w] - m_blk);
        }
        out_dst[d] = acc;
    }
}

__global__ void flash_decoding_splitk_stage2_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    bf16* __restrict__ Out,
    int n_heads,
    int head_dim,
    int num_splits) {
    const int head  = blockIdx.x;
    const int batch = blockIdx.y;

    const int64_t meta_base = (static_cast<int64_t>(batch) * n_heads + head) * num_splits;

    float m_global = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) m_global = fmaxf(m_global, partial_m[meta_base + s]);
    float l_global = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[meta_base + s];
        if (ls > 0.0f) l_global += ls * expf(partial_m[meta_base + s] - m_global);
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    bf16* out_ptr = Out + (static_cast<int64_t>(batch) * n_heads + head) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ls = partial_l[meta_base + s];
            if (ls > 0.0f) {
                acc += partial_out[(meta_base + s) * head_dim + d] * expf(partial_m[meta_base + s] - m_global);
            }
        }
        out_ptr[d] = detail::f32_to_bf16(acc * inv_l);
    }
}

template <int HEAD_DIM>
size_t bwd_dkdv_smem_bytes() {
    constexpr int BR = 32, BC = 32;
    constexpr int D_BF = HEAD_DIM + 8;
    constexpr int D_F32 = HEAD_DIM + 4;
    size_t sz = 0;
    auto add = [&](size_t b) { sz = ((sz + 15ULL) & ~15ULL) + b; };
    add(BC * D_BF * sizeof(bf16));
    add(BC * D_BF * sizeof(bf16));
    add(BR * D_BF * sizeof(bf16));
    add(BR * D_BF * sizeof(bf16));
    add(BC * D_F32 * sizeof(float));
    add(BC * D_F32 * sizeof(float));
    add(BR * (BC + 4) * sizeof(float));
    add(BR * (BC + 4) * sizeof(float));
    add(BC * (BR + 8) * sizeof(bf16));
    add(BC * (BR + 8) * sizeof(bf16));
    add(BR * sizeof(float));
    add(BR * sizeof(float));
    return sz;
}

template <int HEAD_DIM>
size_t bwd_dq_smem_bytes() {
    constexpr int BR = 32, BC = 32;
    constexpr int D_BF = HEAD_DIM + 8;
    constexpr int D_F32 = HEAD_DIM + 4;
    size_t sz = 0;
    auto add = [&](size_t b) { sz = ((sz + 15ULL) & ~15ULL) + b; };
    add(BR * D_BF * sizeof(bf16));
    add(BR * D_BF * sizeof(bf16));
    add(BC * D_BF * sizeof(bf16));
    add(BC * D_BF * sizeof(bf16));
    add(BR * D_F32 * sizeof(float));
    add(BR * (BC + 4) * sizeof(float));
    add(BR * (BC + 4) * sizeof(float));
    add(BR * (BC + 8) * sizeof(bf16));
    add(BR * sizeof(float));
    add(BR * sizeof(float));
    return sz;
}

} // namespace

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
    cudaStream_t stream) {
    if (B <= 0 || T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;

    if (head_dim == 64) {
        const dim3 grid(detail::ceil_div(T, 64), n_heads, B);
        flash_attn_fwd_wmma64_bc64_kernel<<<grid, 128, 0, stream>>>(
            q, k, v, out, lse, T, n_heads, n_kv_heads, softmax_scale, is_causal);
    } else if (head_dim == 128) {
        const dim3 grid(detail::ceil_div(T, 32), n_heads, B);
        flash_attn_fwd_wmma_kernel<128, 32, 2><<<grid, 64, 0, stream>>>(
            q, k, v, out, lse, T, n_heads, n_kv_heads, softmax_scale, is_causal);
    } else {
        const dim3 grid(T, n_heads, B);
        flash_attn_fwd_generic_kernel<<<grid, 32, 0, stream>>>(
            q, k, v, out, lse, T, n_heads, n_kv_heads, head_dim, softmax_scale, is_causal);
    }
}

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
    cudaStream_t stream) {
    if (B <= 0 || T <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return;

    const int total_rows = B * n_heads * T;
    constexpr int PREP_THREADS = 256;
    const int prep_blocks = detail::ceil_div(total_rows, PREP_THREADS / 32);
    flash_attn_bwd_preprocess_kernel<<<prep_blocks, PREP_THREADS, 0, stream>>>(
        out, dout, d_workspace, B, T, n_heads, head_dim);

    if (head_dim == 64) {
        const dim3 grid_kv(detail::ceil_div(T, 32), n_kv_heads, B);
        flash_attn_bwd_dkdv_wmma64_reg_kernel<<<grid_kv, 128, 0, stream>>>(
            q, k, v, dout, lse, d_workspace, dk, dv, T, n_heads, n_kv_heads, softmax_scale, is_causal);

        const dim3 grid_q(detail::ceil_div(T, 64), n_heads, B);
        flash_attn_bwd_dq_wmma64_reg_kernel<<<grid_q, 128, 0, stream>>>(
            q, k, v, dout, lse, d_workspace, dq, T, n_heads, n_kv_heads, softmax_scale, is_causal);
    } else if (head_dim == 128) {
        static bool configured_128 = false;
        const size_t smem_dkdv = bwd_dkdv_smem_bytes<128>();
        const size_t smem_dq   = bwd_dq_smem_bytes<128>();
        if (!configured_128) {
            cudaFuncSetAttribute(flash_attn_bwd_dkdv_wmma_kernel<128>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_dkdv));
            cudaFuncSetAttribute(flash_attn_bwd_dq_wmma_kernel<128>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem_dq));
            configured_128 = true;
        }
        const dim3 grid_kv(detail::ceil_div(T, 32), n_kv_heads, B);
        flash_attn_bwd_dkdv_wmma_kernel<128><<<grid_kv, 64, smem_dkdv, stream>>>(
            q, k, v, dout, lse, d_workspace, dk, dv, T, n_heads, n_kv_heads, softmax_scale, is_causal);

        const dim3 grid_q(detail::ceil_div(T, 32), n_heads, B);
        flash_attn_bwd_dq_wmma_kernel<128><<<grid_q, 64, smem_dq, stream>>>(
            q, k, v, dout, lse, d_workspace, dq, T, n_heads, n_kv_heads, softmax_scale, is_causal);
    } else {
        const dim3 grid_kv(T, n_kv_heads, B);
        flash_attn_bwd_generic_dkdv_kernel<<<grid_kv, 32, 0, stream>>>(
            q, k, v, dout, lse, d_workspace, dk, dv, T, n_heads, n_kv_heads, head_dim, softmax_scale, is_causal);

        const dim3 grid_q(T, n_heads, B);
        flash_attn_bwd_generic_dq_kernel<<<grid_q, 32, 0, stream>>>(
            q, k, v, dout, lse, d_workspace, dq, T, n_heads, n_kv_heads, head_dim, softmax_scale, is_causal);
    }
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0 || block_size <= 0) return;
    const int blocks = num_tokens * n_kv_heads;
    int threads = 64;
    if (head_dim >= 128) threads = 128;
    paged_kv_cache_append_kernel<<<blocks, threads, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, slot_mapping, num_tokens, n_kv_heads, head_dim, block_size);
}

size_t flash_decoding_workspace_bytes(
    int B,
    int n_heads,
    int head_dim,
    int num_splits) {
    if (B <= 0 || n_heads <= 0 || head_dim <= 0 || num_splits <= 0) return 0;
    const size_t total_splits = static_cast<size_t>(B) * n_heads * num_splits;
    const size_t out_bytes = align_up(total_splits * static_cast<size_t>(head_dim) * sizeof(float), 256);
    const size_t m_bytes   = align_up(total_splits * sizeof(float), 256);
    const size_t l_bytes   = align_up(total_splits * sizeof(float), 256);
    return out_bytes + m_bytes + l_bytes;
}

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
    cudaStream_t stream) {
    if (B <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || num_splits <= 0) return;

    const size_t total_splits = static_cast<size_t>(B) * n_heads * num_splits;
    const size_t out_bytes = align_up(total_splits * static_cast<size_t>(head_dim) * sizeof(float), 256);
    const size_t m_bytes   = align_up(total_splits * sizeof(float), 256);

    uint8_t* ws_base   = static_cast<uint8_t*>(workspace);
    float* partial_out = reinterpret_cast<float*>(ws_base);
    float* partial_m   = reinterpret_cast<float*>(ws_base + out_bytes);
    float* partial_l   = reinterpret_cast<float*>(ws_base + out_bytes + m_bytes);

    constexpr int STAGE1_WARPS = 4;
    const dim3 grid1(num_splits, n_heads, B);
    const size_t smem1 = (2 * STAGE1_WARPS + STAGE1_WARPS * static_cast<size_t>(head_dim)) * sizeof(float);
    flash_decoding_splitk_stage1_kernel<<<grid1, STAGE1_WARPS * 32, smem1, stream>>>(
        q, k_cache, v_cache, block_table, seq_lens,
        partial_out, partial_m, partial_l,
        n_heads, n_kv_heads, head_dim, block_size, max_blocks_per_seq, num_splits, softmax_scale);

    const dim3 grid2(n_heads, B);
    const int threads2 = (head_dim <= 64) ? 64 : 128;
    flash_decoding_splitk_stage2_kernel<<<grid2, threads2, 0, stream>>>(
        partial_out, partial_m, partial_l, out, n_heads, head_dim, num_splits);
}

} // namespace flint::kernels
