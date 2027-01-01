#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// ============================================================================
// Global Gradient Norm-Squared Accumulator (FP32 & BF16 overloads)
// ============================================================================

__global__ void grad_norm_sq_fp32_kernel(
    const float* __restrict__ grad,
    int64_t n,
    float* __restrict__ d_norm_sq) {
    float acc = 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // Vectorized float4 path for bulk elements
    const int64_t n_vec4 = n >> 2;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    for (int64_t i = tid; i < n_vec4; i += stride) {
        const float4 v = g4[i];
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const int64_t tail_start = n_vec4 << 2;
    for (int64_t i = tail_start + tid; i < n; i += stride) {
        const float v = grad[i];
        acc += v * v;
    }

    __shared__ float smem[32];
    acc = detail::block_reduce_sum(acc, smem);
    if (threadIdx.x == 0 && acc != 0.0f) {
        atomicAdd(d_norm_sq, acc);
    }
}

__global__ void grad_norm_sq_fp32_unaligned_kernel(
    const float* __restrict__ grad,
    int64_t n,
    float* __restrict__ d_norm_sq) {
    float acc = 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        const float v = grad[i];
        acc += v * v;
    }
    __shared__ float smem[32];
    acc = detail::block_reduce_sum(acc, smem);
    if (threadIdx.x == 0 && acc != 0.0f) {
        atomicAdd(d_norm_sq, acc);
    }
}

__global__ void grad_norm_sq_bf16_kernel(
    const bf16* __restrict__ grad,
    int64_t n,
    float* __restrict__ d_norm_sq) {
    float acc = 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const int64_t n_vec8 = n >> 3;
    for (int64_t i = tid; i < n_vec8; i += stride) {
        const detail::Bf16Vec8 pack = detail::load_bf16x8(grad + (i << 3));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(pack.v[j]);
            acc += f.x * f.x + f.y * f.y;
        }
    }
    const int64_t tail_start = n_vec8 << 3;
    for (int64_t i = tail_start + tid; i < n; i += stride) {
        const float v = detail::bf16_to_f32(grad[i]);
        acc += v * v;
    }

    __shared__ float smem[32];
    acc = detail::block_reduce_sum(acc, smem);
    if (threadIdx.x == 0 && acc != 0.0f) {
        atomicAdd(d_norm_sq, acc);
    }
}

__global__ void grad_norm_sq_bf16_unaligned_kernel(
    const bf16* __restrict__ grad,
    int64_t n,
    float* __restrict__ d_norm_sq) {
    float acc = 0.0f;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        const float v = detail::bf16_to_f32(grad[i]);
        acc += v * v;
    }
    __shared__ float smem[32];
    acc = detail::block_reduce_sum(acc, smem);
    if (threadIdx.x == 0 && acc != 0.0f) {
        atomicAdd(d_norm_sq, acc);
    }
}

// ============================================================================
// Fused AdamW Optimizer Step (FP32 master + BF16 shadow + m/v + device-side clip)
// Zero host-device synchronization!
// ============================================================================

template <typename GradT>
__device__ __forceinline__ float load_grad_as_f32(const GradT* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_grad_as_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_grad_as_f32<bf16>(const bf16* ptr, int64_t idx) {
    return detail::bf16_to_f32(ptr[idx]);
}

template <typename GradT>
__global__ void adamw_step_fused_kernel(
    bf16* __restrict__ param_bf16,
    float* __restrict__ param_fp32,
    const GradT* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float step_size,
    float inv_sqrt_bc2,
    const float* __restrict__ d_grad_norm_sq,
    float max_grad_norm) {
    float clip_scale = 1.0f;
    if (d_grad_norm_sq != nullptr && max_grad_norm > 0.0f) {
        const float norm_sq = *d_grad_norm_sq;
        const float norm = sqrtf(fmaxf(norm_sq, 0.0f));
        if (norm > max_grad_norm) {
            clip_scale = max_grad_norm / (norm + 1e-6f);
        }
    }

    const float decay_factor = 1.0f - lr * weight_decay;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        const float g = load_grad_as_f32<GradT>(grad, i) * clip_scale;
        float p = param_fp32[i];
        float m = m_buf[i];
        float v = v_buf[i];

        // Decoupled weight decay (AdamW)
        p *= decay_factor;

        // First & second moment updates
        m = beta1 * m + one_minus_b1 * g;
        v = beta2 * v + one_minus_b2 * g * g;

        // Bias-corrected parameter update
        const float denom = sqrtf(v) * inv_sqrt_bc2 + eps;
        p -= step_size * (m / denom);

        m_buf[i]      = m;
        v_buf[i]      = v;
        param_fp32[i] = p;
        if (param_bf16 != nullptr) {
            param_bf16[i] = detail::f32_to_bf16(p);
        }
    }
}

// Vectorized 4-element-per-thread AdamW for FP32 grads (saturates GDDR7 bandwidth!)
__global__ void adamw_step_fused_fp32_vec4_kernel(
    bf16* __restrict__ param_bf16,
    float* __restrict__ param_fp32,
    const float* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int64_t n_vec4,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float step_size,
    float inv_sqrt_bc2,
    const float* __restrict__ d_grad_norm_sq,
    float max_grad_norm) {
    float clip_scale = 1.0f;
    if (d_grad_norm_sq != nullptr && max_grad_norm > 0.0f) {
        const float norm = sqrtf(fmaxf(*d_grad_norm_sq, 0.0f));
        if (norm > max_grad_norm) {
            clip_scale = max_grad_norm / (norm + 1e-6f);
        }
    }

    const float decay_factor = 1.0f - lr * weight_decay;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    float4* p4       = reinterpret_cast<float4*>(param_fp32);
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    float4* m4       = reinterpret_cast<float4*>(m_buf);
    float4* v4       = reinterpret_cast<float4*>(v_buf);

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n_vec4;
         i += stride) {
        float4 p = p4[i];
        float4 g = g4[i];
        float4 m = m4[i];
        float4 v = v4[i];

        auto update_one = [&](float& pi, float gi, float& mi, float& vi) {
            const float gc = gi * clip_scale;
            pi *= decay_factor;
            mi = beta1 * mi + one_minus_b1 * gc;
            vi = beta2 * vi + one_minus_b2 * gc * gc;
            pi -= step_size * (mi / (sqrtf(vi) * inv_sqrt_bc2 + eps));
        };

        update_one(p.x, g.x, m.x, v.x);
        update_one(p.y, g.y, m.y, v.y);
        update_one(p.z, g.z, m.z, v.z);
        update_one(p.w, g.w, m.w, v.w);

        p4[i] = p;
        m4[i] = m;
        v4[i] = v;

        if (param_bf16 != nullptr) {
            __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(p.x, p.y));
            __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(p.z, p.w));
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&b0);
            packed.y = *reinterpret_cast<const uint32_t*>(&b1);
            reinterpret_cast<uint2*>(param_bf16)[i] = packed;
        }
    }
}

} // namespace

void grad_norm_sq_accumulate(
    const float* grad,
    int64_t n,
    float* d_norm_sq,
    cudaStream_t stream) {
    if (n <= 0 || grad == nullptr || d_norm_sq == nullptr) return;
    constexpr int THREADS = 256;
    if (detail::is_aligned_16_host(grad)) {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(detail::ceil_div64(n, 4), THREADS), 1504LL));
        grad_norm_sq_fp32_kernel<<<blocks > 0 ? blocks : 1, THREADS, 0, stream>>>(grad, n, d_norm_sq);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n, THREADS), 1504LL));
        grad_norm_sq_fp32_unaligned_kernel<<<blocks > 0 ? blocks : 1, THREADS, 0, stream>>>(grad, n, d_norm_sq);
    }
}

void grad_norm_sq_accumulate(
    const bf16* grad,
    int64_t n,
    float* d_norm_sq,
    cudaStream_t stream) {
    if (n <= 0 || grad == nullptr || d_norm_sq == nullptr) return;
    constexpr int THREADS = 256;
    if (detail::is_aligned_16_host(grad)) {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(detail::ceil_div64(n, 8), THREADS), 1504LL));
        grad_norm_sq_bf16_kernel<<<blocks > 0 ? blocks : 1, THREADS, 0, stream>>>(grad, n, d_norm_sq);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n, THREADS), 1504LL));
        grad_norm_sq_bf16_unaligned_kernel<<<blocks > 0 ? blocks : 1, THREADS, 0, stream>>>(grad, n, d_norm_sq);
    }
}

void adamw_step_fused(
    bf16* param_bf16,
    float* param_fp32,
    const float* grad,
    float* m,
    float* v,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step,
    const float* d_grad_norm_sq,
    float max_grad_norm,
    cudaStream_t stream) {
    if (n <= 0) return;
    const int safe_step = (step < 1) ? 1 : step;
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), safe_step);
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), safe_step);
    const float step_size    = static_cast<float>(static_cast<double>(lr) / bc1);
    const float inv_sqrt_bc2 = static_cast<float>(1.0 / std::sqrt(bc2));

    constexpr int THREADS = 256;
    const bool can_vec4 = ((n & 3LL) == 0LL) &&
                          detail::is_aligned_16_host(param_fp32) &&
                          detail::is_aligned_16_host(grad) &&
                          detail::is_aligned_16_host(m) &&
                          detail::is_aligned_16_host(v) &&
                          (param_bf16 == nullptr || (reinterpret_cast<uintptr_t>(param_bf16) & 7ULL) == 0ULL);
    if (can_vec4) {
        const int64_t n_vec4 = n >> 2;
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n_vec4, THREADS), 65535LL));
        adamw_step_fused_fp32_vec4_kernel<<<blocks, THREADS, 0, stream>>>(
            param_bf16, param_fp32, grad, m, v, n_vec4,
            lr, beta1, beta2, eps, weight_decay, step_size, inv_sqrt_bc2,
            d_grad_norm_sq, max_grad_norm);
    } else {
        const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n, THREADS), 65535LL));
        adamw_step_fused_kernel<float><<<blocks, THREADS, 0, stream>>>(
            param_bf16, param_fp32, grad, m, v, n,
            lr, beta1, beta2, eps, weight_decay, step_size, inv_sqrt_bc2,
            d_grad_norm_sq, max_grad_norm);
    }
}

void adamw_step_fused(
    bf16* param_bf16,
    float* param_fp32,
    const bf16* grad,
    float* m,
    float* v,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step,
    const float* d_grad_norm_sq,
    float max_grad_norm,
    cudaStream_t stream) {
    if (n <= 0) return;
    const int safe_step = (step < 1) ? 1 : step;
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), safe_step);
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), safe_step);
    const float step_size    = static_cast<float>(static_cast<double>(lr) / bc1);
    const float inv_sqrt_bc2 = static_cast<float>(1.0 / std::sqrt(bc2));

    constexpr int THREADS = 256;
    const int blocks = static_cast<int>(std::min<int64_t>(detail::ceil_div64(n, THREADS), 65535LL));
    adamw_step_fused_kernel<bf16><<<blocks, THREADS, 0, stream>>>(
        param_bf16, param_fp32, grad, m, v, n,
        lr, beta1, beta2, eps, weight_decay, step_size, inv_sqrt_bc2,
        d_grad_norm_sq, max_grad_norm);
}

} // namespace flint::kernels
