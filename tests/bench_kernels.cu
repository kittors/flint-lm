// FlintLM CUDA Kernel Benchmark Suite
// Compares handcrafted optimized kernels vs naive baselines and cuBLASLt on real
// Flint-320M shapes (d_model=896, n_heads=14, n_kv_heads=2, head_dim=64, d_ff=2688, V=32768).
// Keeps total GPU memory strictly < 2 GiB (well within 8 GiB / 15 GiB safety ceiling).

#include "flint/kernels.hpp"
#include "flint/types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

using namespace flint;
using namespace flint::kernels;

namespace {

// ============================================================================
// Naive Baseline Kernels (for apples-to-apples speedup comparison in Chapter 4)
// ============================================================================

__global__ void naive_add_bf16_kernel(
    const bf16* __restrict__ a,
    const bf16* __restrict__ b,
    bf16* __restrict__ out,
    int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

__global__ void naive_rmsnorm_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ out,
    int rows,
    int dim,
    float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const bf16* xr = x + static_cast<int64_t>(row) * dim;
    bf16* yr       = out + static_cast<int64_t>(row) * dim;
    float ss = 0.0f;
    for (int c = 0; c < dim; ++c) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    const float inv = rsqrtf(ss / dim + eps);
    for (int c = 0; c < dim; ++c) {
        yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
    }
}

__global__ void naive_swiglu_kernel(
    const bf16* __restrict__ g,
    const bf16* __restrict__ u,
    bf16* __restrict__ out,
    int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = __bfloat162float(g[i]);
        const float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16_rn((gv / (1.0f + expf(-gv))) * uv);
    }
}

// Naive 1-thread-per-output SIMT GEMM baseline (for educational comparison vs WMMA & cuBLASLt)
__global__ void naive_gemm_nt_kernel(
    int M, int N, int K,
    const bf16* __restrict__ A,
    const bf16* __restrict__ B,
    bf16* __restrict__ C) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __bfloat162float(A[static_cast<int64_t>(row) * K + k]) *
               __bfloat162float(B[static_cast<int64_t>(col) * K + k]);
    }
    C[static_cast<int64_t>(row) * N + col] = __float2bfloat16_rn(acc);
}

// Naive explicit O(N^2) attention baseline (materializes score matrix S[B, H, T, T])
__global__ void naive_attn_scores_kernel(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    float* __restrict__ S,
    int T, int H, int Hkv, int D, float scale) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int bh  = blockIdx.z;
    if (row >= T || col >= T) return;
    const int b  = bh / H;
    const int h  = bh % H;
    const int kh = h / (H / Hkv);
    float val = -FLT_MAX;
    if (col <= row) {
        float acc = 0.0f;
        const bf16* qp = Q + ((static_cast<int64_t>(b) * T + row) * H + h) * D;
        const bf16* kp = K + ((static_cast<int64_t>(b) * T + col) * Hkv + kh) * D;
        for (int d = 0; d < D; ++d) acc += __bfloat162float(qp[d]) * __bfloat162float(kp[d]);
        val = acc * scale;
    }
    S[(static_cast<int64_t>(bh) * T + row) * T + col] = val;
}

__global__ void naive_attn_softmax_pv_kernel(
    float* __restrict__ S,
    const bf16* __restrict__ V,
    bf16* __restrict__ O,
    int T, int H, int Hkv, int D) {
    const int row = blockIdx.x;
    const int bh  = blockIdx.y;
    if (row >= T) return;
    const int b  = bh / H;
    const int h  = bh % H;
    const int kh = h / (H / Hkv);
    float* s_row = S + (static_cast<int64_t>(bh) * T + row) * T;

    // 1 thread per dim element (D=64)
    float m = -FLT_MAX;
    for (int j = 0; j <= row; ++j) m = fmaxf(m, s_row[j]);
    float sum = 0.0f;
    for (int j = 0; j <= row; ++j) sum += expf(s_row[j] - m);
    const float inv_s = 1.0f / sum;

    const int d = threadIdx.x;
    if (d < D) {
        float acc = 0.0f;
        for (int j = 0; j <= row; ++j) {
            const float p = expf(s_row[j] - m) * inv_s;
            acc += p * __bfloat162float(V[((static_cast<int64_t>(b) * T + j) * Hkv + kh) * D + d]);
        }
        O[((static_cast<int64_t>(b) * T + row) * H + h) * D + d] = __float2bfloat16_rn(acc);
    }
}

// Naive 2-pass explicit FP32 softmax Cross-Entropy baseline (allocates [N, V] FP32 buffer)
__global__ void naive_ce_fp32_materialize_kernel(
    const bf16* __restrict__ logits,
    const int32_t* __restrict__ targets,
    float* __restrict__ probs_fp32,
    bf16* __restrict__ dlogits,
    int N, int V) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const bf16* lg = logits + static_cast<int64_t>(row) * V;
    float* pr      = probs_fp32 + static_cast<int64_t>(row) * V;
    bf16* dl       = dlogits + static_cast<int64_t>(row) * V;
    const int tgt  = targets[row];

    __shared__ float smem[32];
    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float x = __bfloat162float(lg[i]);
        pr[i] = x;
        m = fmaxf(m, x);
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFU, m, off));
    if (lane == 0) smem[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : -FLT_MAX;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, off));
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float rmax = smem[0];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float e = expf(pr[i] - rmax);
        pr[i] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFU, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const float inv_s = 1.0f / smem[0];
    const float inv_n = 1.0f / static_cast<float>(N);
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float p = pr[i] * inv_s;
        dl[i] = __float2bfloat16_rn((p - (i == tgt ? 1.0f : 0.0f)) * inv_n);
    }
}

// Naive non-vectorized AdamW baseline
__global__ void naive_adamw_kernel(
    bf16* __restrict__ p16,
    float* __restrict__ p32,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gi = g[i];
        float pi = p32[i] * 0.9999f;
        float mi = 0.9f * m[i] + 0.1f * gi;
        float vi = 0.95f * v[i] + 0.05f * gi * gi;
        pi -= 1e-3f * mi / (sqrtf(vi) + 1e-8f);
        m[i] = mi;
        v[i] = vi;
        p32[i] = pi;
        p16[i] = __float2bfloat16_rn(pi);
    }
}

float benchmark_ms(std::function<void()> fn, int warmup = 5, int iters = 25) {
    for (int i = 0; i < warmup; ++i) fn();
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    FLINT_CUDA_CHECK(cudaEventCreate(&start));
    FLINT_CUDA_CHECK(cudaEventCreate(&stop));
    FLINT_CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) fn();
    FLINT_CUDA_CHECK(cudaEventRecord(stop));
    FLINT_CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    FLINT_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / static_cast<float>(iters);
}

template <typename T>
T* alloc_dev(size_t n) {
    T* p = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    FLINT_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

void fill_rand_bf16(bf16* d_ptr, size_t n) {
    std::vector<bf16> h(n);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (size_t i = 0; i < n; ++i) h[i] = float_to_bf16(dist(rng));
    FLINT_CUDA_CHECK(cudaMemcpy(d_ptr, h.data(), n * sizeof(bf16), cudaMemcpyHostToDevice));
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    FLINT_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("==========================================================================================\n");
    std::printf("FlintLM CUDA Kernel Benchmark Suite (Flint-320M Real Shapes)\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.0f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("==========================================================================================\n");
    std::printf("%-38s | %10s | %12s | %10s | %10s\n",
                "Kernel / Variant", "Time (ms)", "BW (GB/s)", "TFLOPS", "Speedup");
    std::printf("------------------------------------------------------------------------------------------\n");

    auto report = [](const char* name, float ms, double bytes, double flops, float base_ms = 0.0f) {
        const double bw_gbs = (bytes > 0.0) ? (bytes / (ms * 1e6)) : 0.0;
        const double tflops = (flops > 0.0) ? (flops / (ms * 1e9)) : 0.0;
        if (base_ms > 0.0f) {
            std::printf("%-38s | %10.4f | %12.1f | %10.2f | %9.2fx\n",
                        name, ms, bw_gbs, tflops, base_ms / ms);
        } else {
            std::printf("%-38s | %10.4f | %12.1f | %10.2f | %10s\n",
                        name, ms, bw_gbs, tflops, "1.00x");
        }
    };

    // ------------------------------------------------------------------------
    // 1. Fused Residual Add + RMSNorm (B=4, T=2048 -> rows=8192, dim=896)
    // ------------------------------------------------------------------------
    {
        const int rows = 8192, dim = 896;
        const size_t n = static_cast<size_t>(rows) * dim;
        bf16* r_in  = alloc_dev<bf16>(n); fill_rand_bf16(r_in, n);
        bf16* delta = alloc_dev<bf16>(n); fill_rand_bf16(delta, n);
        bf16* w     = alloc_dev<bf16>(dim); fill_rand_bf16(w, dim);
        bf16* r_out = alloc_dev<bf16>(n);
        bf16* n_out = alloc_dev<bf16>(n);
        float* rstd = alloc_dev<float>(rows);

        // Ideal logical bytes: read r_in + delta + w, write r_out + n_out + rstd
        const double ideal_bytes = static_cast<double>(4 * n + dim) * 2.0 + rows * 4.0;

        float ms_naive = benchmark_ms([&]() {
            naive_add_bf16_kernel<<<(n + 255) / 256, 256>>>(r_in, delta, r_out, n);
            naive_rmsnorm_kernel<<<(rows + 255) / 256, 256>>>(r_out, w, n_out, rows, dim, 1e-5f);
        });
        float ms_opt = benchmark_ms([&]() {
            fused_residual_rmsnorm_forward(r_in, delta, w, r_out, n_out, rstd, rows, dim, 1e-5f);
        });
        report("Residual+RMSNorm (Naive 2-kernel)", ms_naive, ideal_bytes, 0.0);
        report("Residual+RMSNorm (Fused Vec8)",     ms_opt,   ideal_bytes, 0.0, ms_naive);

        // Backward
        bf16* dnorm = alloc_dev<bf16>(n); fill_rand_bf16(dnorm, n);
        bf16* dres  = alloc_dev<bf16>(n); fill_rand_bf16(dres, n);
        bf16* dres_in = alloc_dev<bf16>(n);
        float* dw   = alloc_dev<float>(dim);
        const double bwd_bytes = static_cast<double>(4 * n + dim) * 2.0 + rows * 4.0;
        float ms_bwd = benchmark_ms([&]() {
            fused_residual_rmsnorm_backward(dnorm, dres, r_out, w, rstd, dres_in, nullptr, dw, rows, dim);
        });
        report("Residual+RMSNorm Bwd (Vec8 RegDW)", ms_bwd, bwd_bytes, 0.0);

        cudaFree(r_in); cudaFree(delta); cudaFree(w); cudaFree(r_out);
        cudaFree(n_out); cudaFree(rstd); cudaFree(dnorm); cudaFree(dres);
        cudaFree(dres_in); cudaFree(dw);
    }

    // ------------------------------------------------------------------------
    // 2. Fused RoPE (B=4, T=2048, H=14, Hkv=2, D=64)
    // ------------------------------------------------------------------------
    {
        const int B = 4, T = 2048, H = 14, Hkv = 2, D = 64;
        const size_t nq = static_cast<size_t>(B) * T * H * D;
        const size_t nk = static_cast<size_t>(B) * T * Hkv * D;
        bf16* q = alloc_dev<bf16>(nq); fill_rand_bf16(q, nq);
        bf16* k = alloc_dev<bf16>(nk); fill_rand_bf16(k, nk);
        const double bytes = static_cast<double>(nq + nk) * 2.0 * 2.0; // read + write
        float ms_rope = benchmark_ms([&]() {
            rope_forward(q, k, nullptr, B, T, H, Hkv, D, 10000.0f);
        });
        report("Fused RoPE Fwd (Shared Trig GQA)", ms_rope, bytes, 0.0);
        cudaFree(q); cudaFree(k);
    }

    // ------------------------------------------------------------------------
    // 3. Fused SwiGLU (rows=8192, d_ff=2688)
    // ------------------------------------------------------------------------
    {
        const int64_t n = 8192LL * 2688LL;
        bf16* g = alloc_dev<bf16>(n); fill_rand_bf16(g, n);
        bf16* u = alloc_dev<bf16>(n); fill_rand_bf16(u, n);
        bf16* o = alloc_dev<bf16>(n);
        const double bytes = static_cast<double>(3 * n) * 2.0;
        float ms_naive = benchmark_ms([&]() {
            naive_swiglu_kernel<<<(n + 255) / 256, 256>>>(g, u, o, n);
        });
        float ms_opt = benchmark_ms([&]() {
            swiglu_forward(g, u, o, n);
        });
        report("SwiGLU Fwd (Naive Scalar)",       ms_naive, bytes, 0.0);
        report("SwiGLU Fwd (Fused Vec8 128-bit)", ms_opt,   bytes, 0.0, ms_naive);

        bf16* dy = alloc_dev<bf16>(n); fill_rand_bf16(dy, n);
        bf16* dg = alloc_dev<bf16>(n);
        bf16* du = alloc_dev<bf16>(n);
        const double bwd_bytes = static_cast<double>(5 * n) * 2.0;
        float ms_bwd = benchmark_ms([&]() {
            swiglu_backward(dy, g, u, dg, du, n);
        });
        report("SwiGLU Bwd (Fused Vec8 128-bit)", ms_bwd, bwd_bytes, 0.0);

        cudaFree(g); cudaFree(u); cudaFree(o); cudaFree(dy); cudaFree(dg); cudaFree(du);
    }

    // ------------------------------------------------------------------------
    // 4. FlashAttention-2 vs Naive O(N^2) Attention (B=4, T=1024 & T=2048)
    // ------------------------------------------------------------------------
    {
        const int B = 4, T = 1024, H = 14, Hkv = 2, D = 64;
        const size_t nq = static_cast<size_t>(B) * T * H * D;
        const size_t nk = static_cast<size_t>(B) * T * Hkv * D;
        bf16* Q = alloc_dev<bf16>(nq); fill_rand_bf16(Q, nq);
        bf16* K = alloc_dev<bf16>(nk); fill_rand_bf16(K, nk);
        bf16* V = alloc_dev<bf16>(nk); fill_rand_bf16(V, nk);
        bf16* O = alloc_dev<bf16>(nq);
        float* LSE = alloc_dev<float>(static_cast<size_t>(B) * H * T);
        float* S_naive = alloc_dev<float>(static_cast<size_t>(B) * H * T * T); // 224 MiB for T=1024
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        // Causal attention FLOPs: 2 * B * H * T * T * D (half of 4*B*H*T^2*D)
        const double fwd_flops = 2.0 * B * H * T * T * D;

        float ms_naive = benchmark_ms([&]() {
            dim3 blk(16, 16);
            dim3 grd((T + 15) / 16, (T + 15) / 16, B * H);
            naive_attn_scores_kernel<<<grd, blk>>>(Q, K, S_naive, T, H, Hkv, D, scale);
            naive_attn_softmax_pv_kernel<<<dim3(T, B * H), D>>>(S_naive, V, O, T, H, Hkv, D);
        }, 2, 10);
        float ms_fa2 = benchmark_ms([&]() {
            flash_attn_forward(Q, K, V, O, LSE, B, T, H, Hkv, D, scale, true);
        }, 5, 25);

        report("Attention Fwd T=1024 (Naive O(N^2))", ms_naive, 0.0, fwd_flops);
        report("FlashAttn-2 Fwd T=1024 (WMMA O(N))",  ms_fa2,   0.0, fwd_flops, ms_naive);

        bf16* dO = alloc_dev<bf16>(nq); fill_rand_bf16(dO, nq);
        bf16* dQ = alloc_dev<bf16>(nq);
        bf16* dK = alloc_dev<bf16>(nk);
        bf16* dV = alloc_dev<bf16>(nk);
        float* ws = alloc_dev<float>(static_cast<size_t>(B) * H * T);
        // Causal backward FLOPs ≈ 2.5 * fwd_flops = 5 * B * H * T^2 * D
        const double bwd_flops = 5.0 * B * H * T * T * D;
        float ms_fa2_bwd = benchmark_ms([&]() {
            flash_attn_backward(Q, K, V, O, dO, LSE, dQ, dK, dV, ws, B, T, H, Hkv, D, scale, true);
        }, 3, 15);
        report("FlashAttn-2 Bwd T=1024 (WMMA 0-Atom)", ms_fa2_bwd, 0.0, bwd_flops);

        cudaFree(S_naive);
        cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(O); cudaFree(LSE);
        cudaFree(dO); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(ws);

        // Also benchmark FlashAttn-2 at full T=2048 (Naive would need 896 MiB just for S!)
        const int T2 = 2048;
        const size_t nq2 = static_cast<size_t>(B) * T2 * H * D;
        const size_t nk2 = static_cast<size_t>(B) * T2 * Hkv * D;
        Q = alloc_dev<bf16>(nq2); fill_rand_bf16(Q, nq2);
        K = alloc_dev<bf16>(nk2); fill_rand_bf16(K, nk2);
        V = alloc_dev<bf16>(nk2); fill_rand_bf16(V, nk2);
        O = alloc_dev<bf16>(nq2);
        LSE = alloc_dev<float>(static_cast<size_t>(B) * H * T2);
        dO = alloc_dev<bf16>(nq2); fill_rand_bf16(dO, nq2);
        dQ = alloc_dev<bf16>(nq2); dK = alloc_dev<bf16>(nk2); dV = alloc_dev<bf16>(nk2);
        ws = alloc_dev<float>(static_cast<size_t>(B) * H * T2);

        const double fwd2 = 2.0 * B * H * T2 * T2 * D;
        const double bwd2 = 5.0 * B * H * T2 * T2 * D;
        float ms_f2 = benchmark_ms([&]() {
            flash_attn_forward(Q, K, V, O, LSE, B, T2, H, Hkv, D, scale, true);
        }, 5, 20);
        float ms_b2 = benchmark_ms([&]() {
            flash_attn_backward(Q, K, V, O, dO, LSE, dQ, dK, dV, ws, B, T2, H, Hkv, D, scale, true);
        }, 3, 12);
        report("FlashAttn-2 Fwd T=2048 (WMMA O(N))",   ms_f2, 0.0, fwd2);
        report("FlashAttn-2 Bwd T=2048 (WMMA 0-Atom)", ms_b2, 0.0, bwd2);

        cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(O); cudaFree(LSE);
        cudaFree(dO); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(ws);
    }

    // ------------------------------------------------------------------------
    // 4b. FlashAttention-2 on Flint-125M Training Shape (B=8, T=2048, H=12, Hkv=2, D=64)
    //     Matches #26 nsys hotspot shape directly!
    // ------------------------------------------------------------------------
    {
        const int B = 8, T = 2048, H = 12, Hkv = 2, D = 64;
        const size_t nq = static_cast<size_t>(B) * T * H * D;
        const size_t nk = static_cast<size_t>(B) * T * Hkv * D;
        bf16* Q = alloc_dev<bf16>(nq); fill_rand_bf16(Q, nq);
        bf16* K = alloc_dev<bf16>(nk); fill_rand_bf16(K, nk);
        bf16* V = alloc_dev<bf16>(nk); fill_rand_bf16(V, nk);
        bf16* O = alloc_dev<bf16>(nq);
        float* LSE = alloc_dev<float>(static_cast<size_t>(B) * H * T);
        bf16* dO = alloc_dev<bf16>(nq); fill_rand_bf16(dO, nq);
        bf16* dQ = alloc_dev<bf16>(nq); bf16* dK = alloc_dev<bf16>(nk); bf16* dV = alloc_dev<bf16>(nk);
        float* ws = alloc_dev<float>(static_cast<size_t>(B) * H * T);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const double fwd_fl = 2.0 * B * H * T * T * D;
        const double bwd_fl = 5.0 * B * H * T * T * D;

        float ms_f = benchmark_ms([&]() {
            flash_attn_forward(Q, K, V, O, LSE, B, T, H, Hkv, D, scale, true);
        }, 5, 20);
        float ms_b = benchmark_ms([&]() {
            flash_attn_backward(Q, K, V, O, dO, LSE, dQ, dK, dV, ws, B, T, H, Hkv, D, scale, true);
        }, 3, 12);
        report("FlashAttn-2 125M Fwd (B=8,T=2048)", ms_f, 0.0, fwd_fl);
        report("FlashAttn-2 125M Bwd (B=8,T=2048)", ms_b, 0.0, bwd_fl);

        cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(O); cudaFree(LSE);
        cudaFree(dO); cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(ws);
    }

    // ------------------------------------------------------------------------
    // 5. Fused Cross-Entropy vs Naive FP32 Materialized Softmax (N=2048, V=32768)
    // ------------------------------------------------------------------------
    {
        const int N = 2048, V = 32768;
        const size_t nv = static_cast<size_t>(N) * V;
        bf16* logits  = alloc_dev<bf16>(nv); fill_rand_bf16(logits, nv);
        bf16* dlogits = alloc_dev<bf16>(nv);
        float* probs_tmp = alloc_dev<float>(nv); // 256 MiB temporary that Fused CE completely eliminates!
        std::vector<int32_t> h_tgt(N, 42);
        int32_t* tgt = alloc_dev<int32_t>(N);
        FLINT_CUDA_CHECK(cudaMemcpy(tgt, h_tgt.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice));
        float* lsum = alloc_dev<float>(1);
        int32_t* vcnt = alloc_dev<int32_t>(1);

        // Ideal logical bytes: read logits (BF16) + write dlogits (BF16)
        const double ideal_bytes = static_cast<double>(nv) * 2.0 * 2.0;
        float ms_naive = benchmark_ms([&]() {
            naive_ce_fp32_materialize_kernel<<<N, 256>>>(logits, tgt, probs_tmp, dlogits, N, V);
        }, 3, 15);
        float ms_fused = benchmark_ms([&]() {
            fused_cross_entropy_fwd_bwd(logits, tgt, dlogits, nullptr, lsum, vcnt,
                                        N, V, -100, 1.0f, true);
        }, 5, 25);
        report("CrossEntropy (Naive FP32 +256MB)", ms_naive, ideal_bytes, 0.0);
        report("CrossEntropy (Fused Online 0MB)",  ms_fused, ideal_bytes, 0.0, ms_naive);

        cudaFree(logits); cudaFree(dlogits); cudaFree(probs_tmp);
        cudaFree(tgt); cudaFree(lsum); cudaFree(vcnt);
    }

    // ------------------------------------------------------------------------
    // 6. GEMM: Naive SIMT vs Handcrafted WMMA vs cuBLASLt (M=4096, N=2688, K=896)
    // ------------------------------------------------------------------------
    {
        const int M = 4096, N = 2688, K = 896;
        bf16* A = alloc_dev<bf16>(static_cast<size_t>(M) * K); fill_rand_bf16(A, static_cast<size_t>(M) * K);
        bf16* B = alloc_dev<bf16>(static_cast<size_t>(N) * K); fill_rand_bf16(B, static_cast<size_t>(N) * K);
        bf16* C = alloc_dev<bf16>(static_cast<size_t>(M) * N);
        uint8_t* ws = alloc_dev<uint8_t>(32ULL * 1024 * 1024);
        GemmContext* ctx = gemm_context_create(ws, 32ULL * 1024 * 1024);
        const double flops = 2.0 * M * N * K;

        float ms_naive = benchmark_ms([&]() {
            dim3 blk(16, 16);
            dim3 grd((N + 15) / 16, (M + 15) / 16);
            naive_gemm_nt_kernel<<<grd, blk>>>(M, N, K, A, B, C);
        }, 2, 6);
        float ms_wmma = benchmark_ms([&]() {
            gemm_bf16(ctx, false, true, M, N, K, 1.0f, A, K, B, K, 0.0f, C, N,
                      nullptr, GemmBackend::HandcraftedWmma);
        }, 5, 25);
        float ms_cublas = benchmark_ms([&]() {
            gemm_bf16(ctx, false, true, M, N, K, 1.0f, A, K, B, K, 0.0f, C, N,
                      nullptr, GemmBackend::CublasLt);
        }, 5, 25);

        report("GEMM 4096x2688x896 (Naive SIMT)",   ms_naive,  0.0, flops);
        report("GEMM 4096x2688x896 (Hand WMMA TC)",  ms_wmma,   0.0, flops, ms_naive);
        report("GEMM 4096x2688x896 (cuBLASLt TC)",   ms_cublas, 0.0, flops, ms_naive);

        gemm_context_destroy(ctx);
        cudaFree(ws); cudaFree(A); cudaFree(B); cudaFree(C);
    }

    // ------------------------------------------------------------------------
    // 7. Decode GEMV: cuBLASLt vs BF16 GEMV vs INT8 GEMV vs W4A16 GEMV
    //    (LM-Head shape M=1, N=32768, K=896 — 56 MiB BF16 weight)
    // ------------------------------------------------------------------------
    {
        const int M = 1, N = 32768, K = 896, G = 128;
        bf16* x = alloc_dev<bf16>(M * K); fill_rand_bf16(x, M * K);
        bf16* W = alloc_dev<bf16>(static_cast<size_t>(N) * K); fill_rand_bf16(W, static_cast<size_t>(N) * K);
        bf16* y = alloc_dev<bf16>(M * N);
        int8_t* W8 = alloc_dev<int8_t>(static_cast<size_t>(N) * K);
        float* sc8 = alloc_dev<float>(N);
        uint32_t* W4 = alloc_dev<uint32_t>(static_cast<size_t>(N) * (K / 8));
        bf16* sc4 = alloc_dev<bf16>(static_cast<size_t>(N) * (K / G));

        quantize_bf16_to_int8(W, W8, sc8, N, K);
        quantize_bf16_to_w4a16(W, W4, sc4, nullptr, N, K, G);
        FLINT_CUDA_CHECK(cudaDeviceSynchronize());

        uint8_t* ws = alloc_dev<uint8_t>(32ULL * 1024 * 1024);
        GemmContext* ctx = gemm_context_create(ws, 32ULL * 1024 * 1024);

        const double bytes_bf16 = static_cast<double>(N) * K * 2.0 + (M * K + M * N) * 2.0;
        const double bytes_int8 = static_cast<double>(N) * K * 1.0 + N * 4.0 + (M * K + M * N) * 2.0;
        const double bytes_w4   = static_cast<double>(N) * K * 0.5 + static_cast<double>(N) * (K / G) * 2.0 + (M * K + M * N) * 2.0;

        float ms_lt = benchmark_ms([&]() {
            gemm_bf16(ctx, false, true, M, N, K, 1.0f, x, K, W, K, 0.0f, y, N,
                      nullptr, GemmBackend::CublasLt);
        }, 10, 50);
        float ms_g16 = benchmark_ms([&]() {
            gemv_bf16(x, W, y, M, N, K);
        }, 10, 50);
        float ms_g8 = benchmark_ms([&]() {
            gemv_int8_per_channel(x, W8, sc8, y, M, N, K);
        }, 10, 50);
        float ms_g4 = benchmark_ms([&]() {
            gemv_w4a16_groupwise(x, W4, sc4, nullptr, y, M, N, K, G);
        }, 10, 50);

        report("Decode LMHead M=1 (cuBLASLt BF16)", ms_lt,  bytes_bf16, 0.0);
        report("Decode LMHead M=1 (Hand GEMV BF16)", ms_g16, bytes_bf16, 0.0, ms_lt);
        report("Decode LMHead M=1 (Hand GEMV INT8)", ms_g8,  bytes_int8, 0.0, ms_lt);
        report("Decode LMHead M=1 (Hand GEMV W4A16)", ms_g4, bytes_w4,   0.0, ms_lt);

        gemm_context_destroy(ctx);
        cudaFree(ws); cudaFree(x); cudaFree(W); cudaFree(y);
        cudaFree(W8); cudaFree(sc8); cudaFree(W4); cudaFree(sc4);
    }

    // ------------------------------------------------------------------------
    // 7b. Cold-DRAM Multi-Layer Decode GEMV (64 layers x [2688, 896] = 294 MiB > 128 MiB L2)
    //     Reveals true GDDR7 DRAM bandwidth speedup of INT8 (2x) and W4A16 (~3x) vs BF16!
    // ------------------------------------------------------------------------
    {
        const int LAYERS = 64, M = 1, N = 2688, K = 896, G = 128;
        const size_t w_elems = static_cast<size_t>(N) * K;
        const size_t w4_words = static_cast<size_t>(N) * (K / 8);
        const size_t sc4_elems = static_cast<size_t>(N) * (K / G);

        bf16* x = alloc_dev<bf16>(M * K); fill_rand_bf16(x, M * K);
        bf16* y = alloc_dev<bf16>(M * N);
        bf16* W_all   = alloc_dev<bf16>(LAYERS * w_elems);   // 294 MiB > 128 MiB L2!
        int8_t* W8_all = alloc_dev<int8_t>(LAYERS * w_elems); // 147 MiB
        float* sc8_all = alloc_dev<float>(LAYERS * N);
        uint32_t* W4_all = alloc_dev<uint32_t>(LAYERS * w4_words); // 73.5 MiB (fits in 128 MiB L2!)
        bf16* sc4_all = alloc_dev<bf16>(LAYERS * sc4_elems);

        // Initialize scales non-zero
        fill_rand_bf16(sc4_all, LAYERS * sc4_elems);
        FLINT_CUDA_CHECK(cudaDeviceSynchronize());

        const double bytes_bf16 = static_cast<double>(LAYERS) * (w_elems * 2.0 + (K + N) * 2.0);
        const double bytes_int8 = static_cast<double>(LAYERS) * (w_elems * 1.0 + N * 4.0 + (K + N) * 2.0);
        const double bytes_w4   = static_cast<double>(LAYERS) * (w_elems * 0.5 + sc4_elems * 2.0 + (K + N) * 2.0);

        float ms_c16 = benchmark_ms([&]() {
            for (int l = 0; l < LAYERS; ++l)
                gemv_bf16(x, W_all + l * w_elems, y, M, N, K);
        }, 2, 10);
        float ms_c8 = benchmark_ms([&]() {
            for (int l = 0; l < LAYERS; ++l)
                gemv_int8_per_channel(x, W8_all + l * w_elems, sc8_all + l * N, y, M, N, K);
        }, 2, 10);
        float ms_c4 = benchmark_ms([&]() {
            for (int l = 0; l < LAYERS; ++l)
                gemv_w4a16_groupwise(x, W4_all + l * w4_words, sc4_all + l * sc4_elems, nullptr, y, M, N, K, G);
        }, 2, 10);

        report("Decode 64L Cold-DRAM (GEMV BF16)",  ms_c16, bytes_bf16, 0.0);
        report("Decode 64L Cold-DRAM (GEMV INT8)",  ms_c8,  bytes_int8, 0.0, ms_c16);
        report("Decode 64L Cold-DRAM (GEMV W4A16)", ms_c4,  bytes_w4,   0.0, ms_c16);

        cudaFree(x); cudaFree(y); cudaFree(W_all);
        cudaFree(W8_all); cudaFree(sc8_all); cudaFree(W4_all); cudaFree(sc4_all);
    }

    // ------------------------------------------------------------------------
    // 8. Paged FlashDecoding (B=1, seq_len=2048, H=14, Hkv=2, D=64)
    // ------------------------------------------------------------------------
    {
        const int B = 1, H = 14, Hkv = 2, D = 64, blk_sz = 16, seq_len = 2048;
        const int num_blks = seq_len / blk_sz;
        bf16* q = alloc_dev<bf16>(B * H * D); fill_rand_bf16(q, B * H * D);
        bf16* kc = alloc_dev<bf16>(static_cast<size_t>(num_blks) * Hkv * blk_sz * D);
        bf16* vc = alloc_dev<bf16>(static_cast<size_t>(num_blks) * Hkv * blk_sz * D);
        bf16* out = alloc_dev<bf16>(B * H * D);
        std::vector<int32_t> h_bt(num_blks);
        for (int i = 0; i < num_blks; ++i) h_bt[i] = i;
        int32_t* bt = alloc_dev<int32_t>(num_blks);
        FLINT_CUDA_CHECK(cudaMemcpy(bt, h_bt.data(), num_blks * sizeof(int32_t), cudaMemcpyHostToDevice));
        int32_t* sl = alloc_dev<int32_t>(1);
        FLINT_CUDA_CHECK(cudaMemcpy(sl, &seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));
        const int splits = 16;
        uint8_t* ws = alloc_dev<uint8_t>(flash_decoding_workspace_bytes(B, H, D, splits));
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const double kv_bytes = static_cast<double>(2 * seq_len * Hkv * D) * 2.0;

        float ms_s1 = benchmark_ms([&]() {
            flash_decoding_paged(q, kc, vc, bt, sl, out, ws, B, H, Hkv, D, blk_sz, num_blks, 1, scale);
        }, 10, 50);
        float ms_s16 = benchmark_ms([&]() {
            flash_decoding_paged(q, kc, vc, bt, sl, out, ws, B, H, Hkv, D, blk_sz, num_blks, splits, scale);
        }, 10, 50);

        report("FlashDecoding T=2048 (1 split)",    ms_s1,  kv_bytes, 0.0);
        report("FlashDecoding T=2048 (16 splits)",  ms_s16, kv_bytes, 0.0, ms_s1);

        cudaFree(q); cudaFree(kc); cudaFree(vc); cudaFree(out);
        cudaFree(bt); cudaFree(sl); cudaFree(ws);
    }

    // ------------------------------------------------------------------------
    // 9. Fused AdamW Optimizer (N = 16M params -> ~288 MiB)
    // ------------------------------------------------------------------------
    {
        const int64_t N = 16LL * 1024 * 1024;
        bf16*  p16 = alloc_dev<bf16>(N);
        float* p32 = alloc_dev<float>(N);
        float* g32 = alloc_dev<float>(N);
        float* m   = alloc_dev<float>(N);
        float* v   = alloc_dev<float>(N);
        float* nsq = alloc_dev<float>(1);

        // Read: p32(4), g32(4), m(4), v(4) = 16B; Write: p32(4), m(4), v(4), p16(2) = 14B -> 30B/elem
        const double bytes = static_cast<double>(N) * 30.0;
        float ms_naive = benchmark_ms([&]() {
            naive_adamw_kernel<<<(N + 255) / 256, 256>>>(p16, p32, g32, m, v, N);
        }, 5, 25);
        float ms_opt = benchmark_ms([&]() {
            adamw_step_fused(p16, p32, g32, m, v, N, 1e-3f, 0.9f, 0.95f, 1e-8f, 0.1f, 10, nsq, 1.0f);
        }, 5, 25);

        report("AdamW 16M params (Naive Scalar)",  ms_naive, bytes, 0.0);
        report("AdamW 16M params (Fused Vec4)",    ms_opt,   bytes, 0.0, ms_naive);

        cudaFree(p16); cudaFree(p32); cudaFree(g32); cudaFree(m); cudaFree(v); cudaFree(nsq);
    }

    std::printf("==========================================================================================\n");
    return 0;
}
