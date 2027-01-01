#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// Vectorized 128-bit (8x BF16 per thread) embedding lookup when d_model % 8 == 0
__global__ void embedding_forward_vec8_kernel(
    const int32_t* __restrict__ ids,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    int num_tokens,
    int d_model_vec8,
    int vocab_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    const int32_t id = ids[tok];
    uint4* out_row = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(tok) * d_model_vec8;

    if (id < 0 || id >= vocab_size) {
        const uint4 zero = make_uint4(0, 0, 0, 0);
        for (int i = threadIdx.x; i < d_model_vec8; i += blockDim.x) {
            out_row[i] = zero;
        }
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(weight) + static_cast<int64_t>(id) * d_model_vec8;
    for (int i = threadIdx.x; i < d_model_vec8; i += blockDim.x) {
        out_row[i] = w_row[i];
    }
}

__global__ void embedding_forward_scalar_kernel(
    const int32_t* __restrict__ ids,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out,
    int num_tokens,
    int d_model,
    int vocab_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    const int32_t id = ids[tok];
    bf16* out_row = out + static_cast<int64_t>(tok) * d_model;
    if (id < 0 || id >= vocab_size) {
        const bf16 zero = detail::f32_to_bf16(0.0f);
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            out_row[i] = zero;
        }
        return;
    }

    const bf16* w_row = weight + static_cast<int64_t>(id) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        out_row[i] = w_row[i];
    }
}

// Embedding backward: accumulates BF16 dout into FP32 dweight (supports tied weights).
// Uses vectorized loads on dout and atomicAdd into FP32 dweight.
__global__ void embedding_backward_vec8_kernel(
    const int32_t* __restrict__ ids,
    const bf16* __restrict__ dout,
    float* __restrict__ dweight,
    int num_tokens,
    int d_model,
    int vocab_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    const int32_t id = ids[tok];
    if (id < 0 || id >= vocab_size) return;

    const int d_vec8 = d_model >> 3;
    const bf16* dout_row = dout + static_cast<int64_t>(tok) * d_model;
    float* dw_row = dweight + static_cast<int64_t>(id) * d_model;

    for (int v = threadIdx.x; v < d_vec8; v += blockDim.x) {
        const detail::Bf16Vec8 pack = detail::load_bf16x8(dout_row + (v << 3));
        const int base = v << 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(pack.v[j]);
            atomicAdd(&dw_row[base + j * 2], f.x);
            atomicAdd(&dw_row[base + j * 2 + 1], f.y);
        }
    }
}

__global__ void embedding_backward_scalar_kernel(
    const int32_t* __restrict__ ids,
    const bf16* __restrict__ dout,
    float* __restrict__ dweight,
    int num_tokens,
    int d_model,
    int vocab_size) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    const int32_t id = ids[tok];
    if (id < 0 || id >= vocab_size) return;

    const bf16* dout_row = dout + static_cast<int64_t>(tok) * d_model;
    float* dw_row = dweight + static_cast<int64_t>(id) * d_model;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        atomicAdd(&dw_row[i], detail::bf16_to_f32(dout_row[i]));
    }
}

} // namespace

void embedding_forward(
    const int32_t* ids,
    const bf16* weight,
    bf16* out,
    int num_tokens,
    int d_model,
    int vocab_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || d_model <= 0) return;

    const bool can_vec8 = ((d_model & 7) == 0) &&
                          detail::is_aligned_16_host(weight) &&
                          detail::is_aligned_16_host(out);
    if (can_vec8) {
        const int d_vec8 = d_model >> 3;
        int threads = 32;
        while (threads < d_vec8 && threads < 256) threads <<= 1;
        embedding_forward_vec8_kernel<<<num_tokens, threads, 0, stream>>>(
            ids, weight, out, num_tokens, d_vec8, vocab_size);
    } else {
        int threads = 128;
        if (d_model >= 512) threads = 256;
        embedding_forward_scalar_kernel<<<num_tokens, threads, 0, stream>>>(
            ids, weight, out, num_tokens, d_model, vocab_size);
    }
}

void embedding_backward(
    const int32_t* ids,
    const bf16* dout,
    float* dweight,
    int num_tokens,
    int d_model,
    int vocab_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || d_model <= 0) return;

    const bool can_vec8 = ((d_model & 7) == 0) && detail::is_aligned_16_host(dout);
    if (can_vec8) {
        const int d_vec8 = d_model >> 3;
        int threads = 32;
        while (threads < d_vec8 && threads < 256) threads <<= 1;
        embedding_backward_vec8_kernel<<<num_tokens, threads, 0, stream>>>(
            ids, dout, dweight, num_tokens, d_model, vocab_size);
    } else {
        int threads = 128;
        if (d_model >= 512) threads = 256;
        embedding_backward_scalar_kernel<<<num_tokens, threads, 0, stream>>>(
            ids, dout, dweight, num_tokens, d_model, vocab_size);
    }
}

} // namespace flint::kernels
