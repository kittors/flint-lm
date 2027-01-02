#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// Fused in-place NeoX half-split RoPE for Q [B, T, n_heads, head_dim] and K [B, T, n_kv_heads, head_dim].
// Forward uses +sin (rotate_half: [x0*cos - x1*sin, x0*sin + x1*cos]);
// Backward uses -sin (orthogonal transpose: [dx0*cos + dx1*sin, -dx0*sin + dx1*cos]).
template <bool IS_BACKWARD>
__global__ void rope_neox_kernel(
    bf16* __restrict__ q,
    bf16* __restrict__ k,
    const int32_t* __restrict__ pos_ids,
    int total_tokens,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float inv_log_theta) {
    const int half_dim = head_dim >> 1;
    const int total_heads = n_heads + n_kv_heads;
    const int64_t total_pairs = static_cast<int64_t>(total_tokens) * total_heads * half_dim;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int pair_idx = static_cast<int>(idx % half_dim);
        const int64_t tmp  = idx / half_dim;
        const int h_all    = static_cast<int>(tmp % total_heads);
        const int tok      = static_cast<int>(tmp / total_heads);

        const int pos = (pos_ids != nullptr) ? pos_ids[tok] : (tok % T);
        // inv_freq = theta_base^(-2 * pair_idx / head_dim) = expf(-2 * pair_idx / head_dim * log(theta))
        const float freq = __expf(static_cast<float>(pair_idx) * inv_log_theta);
        const float angle = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        if constexpr (IS_BACKWARD) {
            s = -s;
        }

        bf16* ptr = nullptr;
        if (h_all < n_heads) {
            if (q == nullptr) continue;
            ptr = q + (static_cast<int64_t>(tok) * n_heads + h_all) * head_dim;
        } else {
            if (k == nullptr) continue;
            const int kh = h_all - n_heads;
            ptr = k + (static_cast<int64_t>(tok) * n_kv_heads + kh) * head_dim;
        }

        const float x0 = detail::bf16_to_f32(ptr[pair_idx]);
        const float x1 = detail::bf16_to_f32(ptr[pair_idx + half_dim]);

        const float y0 = x0 * c - x1 * s;
        const float y1 = x0 * s + x1 * c;

        ptr[pair_idx]            = detail::f32_to_bf16(y0);
        ptr[pair_idx + half_dim] = detail::f32_to_bf16(y1);
    }
}

// Optimized block-per-token RoPE kernel: computes cos/sin once per (token, pair)
// and reuses across all (n_heads + n_kv_heads) heads! Huge win for GQA/MHA!
template <bool IS_BACKWARD>
__global__ void rope_neox_shared_trig_kernel(
    bf16* __restrict__ q,
    bf16* __restrict__ k,
    const int32_t* __restrict__ pos_ids,
    int total_tokens,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float inv_log_theta) {
    const int tok = blockIdx.x;
    if (tok >= total_tokens) return;

    const int half_dim = head_dim >> 1;
    const int pos = (pos_ids != nullptr) ? pos_ids[tok] : (tok % T);

    // BlockDim.x >= half_dim (typically 128 or 256); each lane in first half_dim computes trig once
    __shared__ float smem_cos[128];
    __shared__ float smem_sin[128];

    if (threadIdx.x < half_dim) {
        const float freq  = __expf(static_cast<float>(threadIdx.x) * inv_log_theta);
        const float angle = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(angle, &s, &c);
        smem_cos[threadIdx.x] = c;
        smem_sin[threadIdx.x] = IS_BACKWARD ? -s : s;
    }
    __syncthreads();

    const int total_heads = n_heads + n_kv_heads;
    const int total_pairs_tok = total_heads * half_dim;

    for (int idx = threadIdx.x; idx < total_pairs_tok; idx += blockDim.x) {
        const int pair = idx % half_dim;
        const int h_all = idx / half_dim;
        const float c = smem_cos[pair];
        const float s = smem_sin[pair];

        bf16* ptr = nullptr;
        if (h_all < n_heads) {
            if (q == nullptr) continue;
            ptr = q + (static_cast<int64_t>(tok) * n_heads + h_all) * head_dim;
        } else {
            if (k == nullptr) continue;
            ptr = k + (static_cast<int64_t>(tok) * n_kv_heads + (h_all - n_heads)) * head_dim;
        }

        const float x0 = detail::bf16_to_f32(ptr[pair]);
        const float x1 = detail::bf16_to_f32(ptr[pair + half_dim]);
        ptr[pair]            = detail::f32_to_bf16(x0 * c - x1 * s);
        ptr[pair + half_dim] = detail::f32_to_bf16(x0 * s + x1 * c);
    }
}

template <bool IS_BACKWARD>
void launch_rope(
    bf16* q,
    bf16* k,
    const int32_t* pos_ids,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float theta_base,
    cudaStream_t stream) {
    const int total_tokens = B * T;
    if (total_tokens <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return;

    const int half_dim = head_dim >> 1;
    const float inv_log_theta = -2.0f * logf(theta_base) / static_cast<float>(head_dim);

    if (half_dim <= 128) {
        int threads = 256;
        const int work = (n_heads + n_kv_heads) * half_dim;
        if (work <= 128) threads = 128;
        else if (work >= 512) threads = 256;
        rope_neox_shared_trig_kernel<IS_BACKWARD><<<total_tokens, threads, 0, stream>>>(
            q, k, pos_ids, total_tokens, T, n_heads, n_kv_heads, head_dim, inv_log_theta);
    } else {
        const int64_t total_pairs = static_cast<int64_t>(total_tokens) * (n_heads + n_kv_heads) * half_dim;
        constexpr int THREADS = 256;
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(total_pairs, THREADS), 65535LL));
        rope_neox_kernel<IS_BACKWARD><<<blocks, THREADS, 0, stream>>>(
            q, k, pos_ids, total_tokens, T, n_heads, n_kv_heads, head_dim, inv_log_theta);
    }
}

} // namespace

void rope_forward(
    bf16* q,
    bf16* k,
    const int32_t* pos_ids,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float theta_base,
    cudaStream_t stream) {
    launch_rope<false>(q, k, pos_ids, B, T, n_heads, n_kv_heads, head_dim, theta_base, stream);
}

void rope_backward(
    bf16* dq,
    bf16* dk,
    const int32_t* pos_ids,
    int B,
    int T,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float theta_base,
    cudaStream_t stream) {
    launch_rope<true>(dq, dk, pos_ids, B, T, n_heads, n_kv_heads, head_dim, theta_base, stream);
}

} // namespace flint::kernels
