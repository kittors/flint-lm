#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// Per-channel symmetric INT8 quantization:
// For each row n in [0, N):
//   max_abs = max_k |W[n, k]|
//   scale   = (max_abs > 0) ? (max_abs / 127.0f) : 1.0f
//   W_q[n, k] = clamp(round(W[n, k] / scale), -127, 127)
__global__ void quantize_bf16_to_int8_kernel(
    const bf16* __restrict__ W,
    int8_t* __restrict__ W_q,
    float* __restrict__ scales,
    int N,
    int K) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const bf16* w_row = W + static_cast<int64_t>(row) * K;
    int8_t* q_row     = W_q + static_cast<int64_t>(row) * K;

    float max_abs = 0.0f;
    for (int col = threadIdx.x; col < K; col += blockDim.x) {
        max_abs = fmaxf(max_abs, fabsf(detail::bf16_to_f32(w_row[col])));
    }

    __shared__ float smem[32];
    max_abs = detail::block_reduce_max(max_abs, smem);
    const float scale     = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    if (threadIdx.x == 0) {
        scales[row] = scale;
    }

    for (int col = threadIdx.x; col < K; col += blockDim.x) {
        const float v = detail::bf16_to_f32(w_row[col]) * inv_scale;
        int q = __float2int_rn(v);
        if (q < -127) q = -127;
        if (q > 127)  q = 127;
        q_row[col] = static_cast<int8_t>(q);
    }
}

// Group-wise W4A16 quantization:
// W [N, K] -> W_packed [N, K/8] (8x uint4 packed little-endian per uint32)
// scales [N, num_groups] (BF16), zeros [N, num_groups] (BF16, nullable -> symmetric zero=8)
// Dequant formula: w_hat = (float(q4) - zero) * scale
__global__ void quantize_bf16_to_w4a16_kernel(
    const bf16* __restrict__ W,
    uint32_t* __restrict__ W_packed,
    bf16* __restrict__ scales,
    bf16* __restrict__ zeros,
    int N,
    int K,
    int group_size) {
    const int num_groups = K / group_size;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane        = threadIdx.x & 31;
    const int total_groups = N * num_groups;
    if (warp_global >= total_groups) return;

    const int row = warp_global / num_groups;
    const int g   = warp_global % num_groups;
    const int k_start = g * group_size;
    const bf16* w_ptr = W + static_cast<int64_t>(row) * K + k_start;

    float scale_f = 1.0f;
    float zero_f  = 8.0f;

    if (zeros == nullptr) {
        // Symmetric around zero = 8 (range [-7, +7] -> [1, 15], or [-8, +7] -> [0, 15])
        float max_abs = 0.0f;
        for (int i = lane; i < group_size; i += 32) {
            max_abs = fmaxf(max_abs, fabsf(detail::bf16_to_f32(w_ptr[i])));
        }
        max_abs = detail::warp_reduce_max(max_abs);
        const float raw_scale = (max_abs > 1e-12f) ? (max_abs / 7.0f) : 1.0f;
        const bf16 s_bf = detail::f32_to_bf16(raw_scale);
        scale_f = detail::bf16_to_f32(s_bf);
        if (scale_f == 0.0f) scale_f = 1.0f;
        if (lane == 0) {
            scales[static_cast<int64_t>(row) * num_groups + g] = s_bf;
        }
        zero_f = 8.0f;
    } else {
        // Asymmetric min-max quantization
        float w_min = FLT_MAX;
        float w_max = -FLT_MAX;
        for (int i = lane; i < group_size; i += 32) {
            const float v = detail::bf16_to_f32(w_ptr[i]);
            w_min = fminf(w_min, v);
            w_max = fmaxf(w_max, v);
        }
        // Warp min & max
        w_max = detail::warp_reduce_max(w_max);
        w_min = -detail::warp_reduce_max(-w_min);

        const float span = w_max - w_min;
        const float raw_scale = (span > 1e-12f) ? (span / 15.0f) : 1.0f;
        const bf16 s_bf = detail::f32_to_bf16(raw_scale);
        scale_f = detail::bf16_to_f32(s_bf);
        if (scale_f == 0.0f) scale_f = 1.0f;

        const float raw_zero = (span > 1e-12f) ? (-w_min / scale_f) : 0.0f;
        const bf16 z_bf = detail::f32_to_bf16(raw_zero);
        zero_f = detail::bf16_to_f32(z_bf);

        if (lane == 0) {
            scales[static_cast<int64_t>(row) * num_groups + g] = s_bf;
            zeros[static_cast<int64_t>(row) * num_groups + g]  = z_bf;
        }
    }

    const float inv_scale = 1.0f / scale_f;
    const int packed_per_group = group_size >> 3;
    const int packed_stride    = K >> 3;
    uint32_t* out_ptr = W_packed + static_cast<int64_t>(row) * packed_stride + (k_start >> 3);

    for (int p = lane; p < packed_per_group; p += 32) {
        const int base = p << 3;
        uint32_t word = 0U;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float v = detail::bf16_to_f32(w_ptr[base + b]);
            int q = __float2int_rn(v * inv_scale + zero_f);
            if (q < 0)  q = 0;
            if (q > 15) q = 15;
            word |= (static_cast<uint32_t>(q) << (b * 4));
        }
        out_ptr[p] = word;
    }
}

} // namespace

void quantize_bf16_to_int8(
    const bf16* W,
    int8_t* W_q,
    float* scales,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int threads = (K >= 512) ? 256 : 128;
    quantize_bf16_to_int8_kernel<<<N, threads, 0, stream>>>(W, W_q, scales, N, K);
}

void quantize_bf16_to_w4a16(
    const bf16* W,
    uint32_t* W_packed,
    bf16* scales,
    bf16* zeros,
    int N,
    int K,
    int group_size,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || group_size <= 0 || (group_size & 7) != 0 || (K % group_size) != 0) {
        return;
    }
    const int num_groups   = K / group_size;
    const int total_groups = N * num_groups;
    constexpr int THREADS = 256; // 8 warps per block
    const int blocks = detail::ceil_div(total_groups, THREADS / 32);
    quantize_bf16_to_w4a16_kernel<<<blocks, THREADS, 0, stream>>>(
        W, W_packed, scales, zeros, N, K, group_size);
}

} // namespace flint::kernels
