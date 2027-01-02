#include "cuda_utils.cuh"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <mma.h>

#include <mutex>
#include <unordered_map>

namespace flint::kernels {

// ============================================================================
// cuBLASLt Context + Heuristic Cache
// ============================================================================

namespace {

struct GemmCacheKey {
    int trans_a;
    int trans_b;
    int M;
    int N;
    int K;
    int lda;
    int ldb;
    int ldc;
    int out_fp32;

    bool operator==(const GemmCacheKey& o) const noexcept {
        return trans_a == o.trans_a && trans_b == o.trans_b &&
               M == o.M && N == o.N && K == o.K &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
               out_fp32 == o.out_fp32;
    }
};

struct GemmCacheKeyHash {
    size_t operator()(const GemmCacheKey& k) const noexcept {
        size_t h = 1469598103934665603ULL;
        auto mix = [&](int v) {
            h ^= static_cast<size_t>(v);
            h *= 1099511628211ULL;
        };
        mix(k.trans_a);
        mix(k.trans_b);
        mix(k.M);
        mix(k.N);
        mix(k.K);
        mix(k.lda);
        mix(k.ldb);
        mix(k.ldc);
        mix(k.out_fp32);
        return h;
    }
};

struct CachedHeuristic {
    bool valid = false;
    cublasLtMatmulDesc_t matmul_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

void check_cublas(cublasStatus_t st, const char* expr, int line) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[FlintLM][cuBLAS ERROR] %s:%d: status=%d in %s\n",
                     __FILE__, line, static_cast<int>(st), expr);
        std::abort();
    }
}

#define FLINT_CUBLAS_CHECK(expr) check_cublas((expr), #expr, __LINE__)

} // namespace

struct GemmContext {
    cublasLtHandle_t lt_handle = nullptr;
    cublasHandle_t cublas_handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    std::mutex cache_mu;
    std::unordered_map<GemmCacheKey, CachedHeuristic, GemmCacheKeyHash> algo_cache;
};

GemmContext* gemm_context_create(void* workspace, size_t workspace_bytes) {
    auto* ctx = new GemmContext();
    FLINT_CUBLAS_CHECK(cublasLtCreate(&ctx->lt_handle));
    FLINT_CUBLAS_CHECK(cublasCreate(&ctx->cublas_handle));
    ctx->workspace = workspace;
    ctx->workspace_bytes = workspace_bytes;
    return ctx;
}

void gemm_context_destroy(GemmContext* ctx) {
    if (ctx == nullptr) return;
    {
        std::lock_guard<std::mutex> lock(ctx->cache_mu);
        for (auto& kv : ctx->algo_cache) {
            CachedHeuristic& c = kv.second;
            if (c.c_desc != nullptr) cublasLtMatrixLayoutDestroy(c.c_desc);
            if (c.a_desc != nullptr) cublasLtMatrixLayoutDestroy(c.a_desc);
            if (c.b_desc != nullptr) cublasLtMatrixLayoutDestroy(c.b_desc);
            if (c.matmul_desc != nullptr) cublasLtMatmulDescDestroy(c.matmul_desc);
        }
        ctx->algo_cache.clear();
    }
    if (ctx->lt_handle != nullptr) cublasLtDestroy(ctx->lt_handle);
    if (ctx->cublas_handle != nullptr) cublasDestroy(ctx->cublas_handle);
    delete ctx;
}

// ============================================================================
// Handcrafted Async Double-Buffered Tiled WMMA (m16n16k16) Tensor Core GEMM
// - Fast path for Linear forward (NT, K%8==0, 16B aligned):
//   Uses sm_80+ hardware `cp.async.ca.shared.global` 16-byte async copies with
//   true software-pipelined double buffering (overlaps global->smem DMA with WMMA!)
//   and loads B as col_major directly without transposing in shared memory!
// - Generic path handles all 4 (trans_a, trans_b) layouts and arbitrary M/N/K edges.
// ============================================================================

namespace {

using namespace nvcuda;

constexpr int WMMA_BM = 128;
constexpr int WMMA_BN = 128;
constexpr int WMMA_BK = 32;
constexpr int SMEM_A_STRIDE = WMMA_BK + 8; // 40 (80B = 5*16B, bank-conflict free)
constexpr int SMEM_B_STRIDE = WMMA_BN + 8; // 136 (272B = 17*16B, bank-conflict free)

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Ultra-fast software-pipelined NT (Y = X @ W^T) WMMA Tensor Core GEMM
// Requires: !trans_a && trans_b, K % 32 == 0, lda % 8 == 0, ldb % 8 == 0, 16B aligned A & B.
template <typename OutT>
__global__ void wmma_gemm_nt_async_kernel(
    int M,
    int N,
    int K,
    float alpha,
    const bf16* __restrict__ A,
    int lda,
    const bf16* __restrict__ B,
    int ldb,
    float beta,
    OutT* __restrict__ C,
    int ldc) {
    // 8 warps = 256 threads arranged as 4x2 warp grid:
    // Each warp computes a 32x64 output sub-tile (2x4 WMMA 16x16 fragments)
    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int warp_m = wid >> 1; // 0..3 -> rows [warp_m*32 .. warp_m*32+31]
    const int warp_n = wid & 1;  // 0..1 -> cols [warp_n*64 .. warp_n*64+63]

    const int block_m = blockIdx.y * WMMA_BM;
    const int block_n = blockIdx.x * WMMA_BN;

    // Both A [BM, BK] and B [BN, BK] are contiguous along K!
    // Total smem: 2 * (128*40 + 128*40) * 2B = 40,960 B (< 48 KiB static limit!)
    __shared__ __align__(16) bf16 smem_A[2][WMMA_BM][SMEM_A_STRIDE];
    __shared__ __align__(16) bf16 smem_B[2][WMMA_BN][SMEM_A_STRIDE];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    // Each tile is 128 rows x 32 cols = 512 vectors of 8xBF16 (16B).
    // 256 threads -> each thread issues 2x 16B async copies for A and 2x for B!
    const int r0 = tid >> 2;         // 0..63
    const int c_vec = (tid & 3) << 3; // 0, 8, 16, 24

    auto issue_tile_async = [&](int stage, int k_base) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = r0 + s * 64;
            const int gm = block_m + r;
            const int gn = block_n + r;
            if (gm < M) {
                cp_async_cg_16(&smem_A[stage][r][c_vec],
                               A + static_cast<int64_t>(gm) * lda + k_base + c_vec);
            } else {
                *reinterpret_cast<uint4*>(&smem_A[stage][r][c_vec]) = make_uint4(0, 0, 0, 0);
            }
            if (gn < N) {
                cp_async_cg_16(&smem_B[stage][r][c_vec],
                               B + static_cast<int64_t>(gn) * ldb + k_base + c_vec);
            } else {
                *reinterpret_cast<uint4*>(&smem_B[stage][r][c_vec]) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    const int num_k_tiles = K / WMMA_BK;
    if (num_k_tiles == 0) return;

    // Prologue: prefetch stage 0
    issue_tile_async(0, 0);

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur  = kt & 1;
        const int next = cur ^ 1;

        if (kt + 1 < num_k_tiles) {
            // Overlap next tile's global->smem DMA with current tile's WMMA math!
            issue_tile_async(next, (kt + 1) * WMMA_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < WMMA_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> frag_b[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(frag_a[i],
                                       &smem_A[cur][warp_m * 32 + i * 16][kk],
                                       SMEM_A_STRIDE);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(frag_b[j],
                                       &smem_B[cur][warp_n * 64 + j * 16][kk],
                                       SMEM_A_STRIDE);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: reuse smem_A as per-warp 16x16 FP32 staging buffer
    float* smem_epilogue = reinterpret_cast<float*>(&smem_A[0][0][0]);
    float* warp_stage    = smem_epilogue + wid * 256;
    const int lane       = tid & 31;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int base_m = block_m + warp_m * 32 + i * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int base_n = block_n + warp_n * 64 + j * 16;
            wmma::store_matrix_sync(warp_stage, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();

#pragma unroll
            for (int elem = lane; elem < 256; elem += 32) {
                const int r = elem >> 4;
                const int c = elem & 15;
                const int gm = base_m + r;
                const int gn = base_n + c;
                if (gm < M && gn < N) {
                    float val = alpha * warp_stage[elem];
                    const int64_t out_idx = static_cast<int64_t>(gm) * ldc + gn;
                    if (beta != 0.0f) {
                        if constexpr (std::is_same_v<OutT, bf16>) {
                            val += beta * detail::bf16_to_f32(C[out_idx]);
                        } else {
                            val += beta * C[out_idx];
                        }
                    }
                    if constexpr (std::is_same_v<OutT, bf16>) {
                        C[out_idx] = detail::f32_to_bf16(val);
                    } else {
                        C[out_idx] = val;
                    }
                }
            }
            __syncwarp();
        }
    }
}

template <bool TRANS_A, bool TRANS_B, typename OutT>
__global__ void wmma_gemm_tiled_kernel(
    int M,
    int N,
    int K,
    float alpha,
    const bf16* __restrict__ A,
    int lda,
    const bf16* __restrict__ B,
    int ldb,
    float beta,
    OutT* __restrict__ C,
    int ldc) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;

    const int block_m = blockIdx.y * WMMA_BM;
    const int block_n = blockIdx.x * WMMA_BN;

    __shared__ __align__(16) bf16 smem_A[2][WMMA_BM][SMEM_A_STRIDE];
    __shared__ __align__(16) bf16 smem_B[2][WMMA_BK][SMEM_B_STRIDE];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    auto load_tile_a = [&](int stage, int k_base) {
#pragma unroll
        for (int idx = tid; idx < WMMA_BM * WMMA_BK; idx += 256) {
            const int r = idx / WMMA_BK;
            const int c = idx % WMMA_BK;
            const int gm = block_m + r;
            const int gk = k_base + c;
            bf16 val = detail::f32_to_bf16(0.0f);
            if (gm < M && gk < K) {
                if constexpr (!TRANS_A) {
                    val = A[static_cast<int64_t>(gm) * lda + gk];
                } else {
                    val = A[static_cast<int64_t>(gk) * lda + gm];
                }
            }
            smem_A[stage][r][c] = val;
        }
    };

    auto load_tile_b = [&](int stage, int k_base) {
#pragma unroll
        for (int idx = tid; idx < WMMA_BK * WMMA_BN; idx += 256) {
            const int r = idx / WMMA_BN;
            const int c = idx % WMMA_BN;
            const int gk = k_base + r;
            const int gn = block_n + c;
            bf16 val = detail::f32_to_bf16(0.0f);
            if (gk < K && gn < N) {
                if constexpr (!TRANS_B) {
                    val = B[static_cast<int64_t>(gk) * ldb + gn];
                } else {
                    val = B[static_cast<int64_t>(gn) * ldb + gk];
                }
            }
            smem_B[stage][r][c] = val;
        }
    };

    const int num_k_tiles = detail::ceil_div(K, WMMA_BK);
    if (num_k_tiles == 0) return;

    load_tile_a(0, 0);
    load_tile_b(0, 0);
    __syncthreads();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur  = kt & 1;
        const int next = cur ^ 1;

#pragma unroll
        for (int kk = 0; kk < WMMA_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> frag_a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> frag_b[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(frag_a[i],
                                       &smem_A[cur][warp_m * 32 + i * 16][kk],
                                       SMEM_A_STRIDE);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::load_matrix_sync(frag_b[j],
                                       &smem_B[cur][kk][warp_n * 64 + j * 16],
                                       SMEM_B_STRIDE);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            const int next_k = (kt + 1) * WMMA_BK;
            load_tile_a(next, next_k);
            load_tile_b(next, next_k);
        }
        __syncthreads();
    }

    float* smem_epilogue = reinterpret_cast<float*>(&smem_A[0][0][0]);
    float* warp_stage    = smem_epilogue + wid * 256;
    const int lane       = tid & 31;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int base_m = block_m + warp_m * 32 + i * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int base_n = block_n + warp_n * 64 + j * 16;
            wmma::store_matrix_sync(warp_stage, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();

#pragma unroll
            for (int elem = lane; elem < 256; elem += 32) {
                const int r = elem >> 4;
                const int c = elem & 15;
                const int gm = base_m + r;
                const int gn = base_n + c;
                if (gm < M && gn < N) {
                    float val = alpha * warp_stage[elem];
                    const int64_t out_idx = static_cast<int64_t>(gm) * ldc + gn;
                    if (beta != 0.0f) {
                        if constexpr (std::is_same_v<OutT, bf16>) {
                            val += beta * detail::bf16_to_f32(C[out_idx]);
                        } else {
                            val += beta * C[out_idx];
                        }
                    }
                    if constexpr (std::is_same_v<OutT, bf16>) {
                        C[out_idx] = detail::f32_to_bf16(val);
                    } else {
                        C[out_idx] = val;
                    }
                }
            }
            __syncwarp();
        }
    }
}

template <typename OutT>
void launch_wmma_gemm(
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const bf16* A,
    int lda,
    const bf16* B,
    int ldb,
    float beta,
    OutT* C,
    int ldc,
    cudaStream_t stream) {
    const dim3 grid(detail::ceil_div(N, WMMA_BN), detail::ceil_div(M, WMMA_BM));
    const dim3 block(256);

    if (!trans_a && trans_b &&
        (K % WMMA_BK == 0) && ((lda & 7) == 0) && ((ldb & 7) == 0) &&
        detail::is_aligned_16_host(A) && detail::is_aligned_16_host(B)) {
        wmma_gemm_nt_async_kernel<OutT><<<grid, block, 0, stream>>>(
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    if (!trans_a && !trans_b) {
        wmma_gemm_tiled_kernel<false, false, OutT><<<grid, block, 0, stream>>>(
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    } else if (!trans_a && trans_b) {
        wmma_gemm_tiled_kernel<false, true, OutT><<<grid, block, 0, stream>>>(
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    } else if (trans_a && !trans_b) {
        wmma_gemm_tiled_kernel<true, false, OutT><<<grid, block, 0, stream>>>(
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    } else {
        wmma_gemm_tiled_kernel<true, true, OutT><<<grid, block, 0, stream>>>(
            M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
}

// ============================================================================
// cuBLASLt Row-Major GEMM Dispatcher
// ============================================================================

template <typename OutT>
void launch_cublaslt_gemm(
    GemmContext* ctx,
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const bf16* A,
    int lda,
    const bf16* B,
    int ldb,
    float beta,
    OutT* C,
    int ldc,
    cudaStream_t stream) {
    if (ctx == nullptr) {
        launch_wmma_gemm<OutT>(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, stream);
        return;
    }

    constexpr bool IS_FP32_OUT = std::is_same_v<OutT, float>;
    const cudaDataType_t out_type = IS_FP32_OUT ? CUDA_R_32F : CUDA_R_16BF;

    const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    const GemmCacheKey key{
        trans_a ? 1 : 0, trans_b ? 1 : 0, M, N, K, lda, ldb, ldc, IS_FP32_OUT ? 1 : 0
    };

    CachedHeuristic cached{};
    {
        std::lock_guard<std::mutex> lock(ctx->cache_mu);
        auto it = ctx->algo_cache.find(key);
        if (it != ctx->algo_cache.end()) {
            cached = it->second;
        }
    }

    if (!cached.valid) {
        const uint64_t b_rows = trans_b ? static_cast<uint64_t>(K) : static_cast<uint64_t>(N);
        const uint64_t b_cols = trans_b ? static_cast<uint64_t>(N) : static_cast<uint64_t>(K);
        const uint64_t a_rows = trans_a ? static_cast<uint64_t>(M) : static_cast<uint64_t>(K);
        const uint64_t a_cols = trans_a ? static_cast<uint64_t>(K) : static_cast<uint64_t>(M);

        cublasLtMatmulDesc_t matmul_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;

        FLINT_CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        FLINT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)));
        FLINT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)));

        FLINT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, b_rows, b_cols, ldb));
        FLINT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, a_rows, a_cols, lda));
        FLINT_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, out_type, N, M, ldc));

        cublasLtMatmulPreference_t pref = nullptr;
        FLINT_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        FLINT_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &ctx->workspace_bytes, sizeof(ctx->workspace_bytes)));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            ctx->lt_handle, matmul_desc, b_desc, a_desc, c_desc, c_desc,
            pref, 1, &heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            std::lock_guard<std::mutex> lock(ctx->cache_mu);
            auto [it, inserted] = ctx->algo_cache.emplace(key, CachedHeuristic{});
            if (inserted) {
                it->second.valid       = true;
                it->second.matmul_desc = matmul_desc;
                it->second.b_desc      = b_desc;
                it->second.a_desc      = a_desc;
                it->second.c_desc      = c_desc;
                it->second.algo        = heur.algo;
            } else {
                cublasLtMatrixLayoutDestroy(c_desc);
                cublasLtMatrixLayoutDestroy(a_desc);
                cublasLtMatrixLayoutDestroy(b_desc);
                cublasLtMatmulDescDestroy(matmul_desc);
            }
            cached = it->second;
        } else {
            cublasLtMatrixLayoutDestroy(c_desc);
            cublasLtMatrixLayoutDestroy(a_desc);
            cublasLtMatrixLayoutDestroy(b_desc);
            cublasLtMatmulDescDestroy(matmul_desc);
        }
    }

    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (cached.valid) {
        st = cublasLtMatmul(
            ctx->lt_handle,
            cached.matmul_desc,
            &alpha,
            B, cached.b_desc,
            A, cached.a_desc,
            &beta,
            C, cached.c_desc,
            C, cached.c_desc,
            &cached.algo,
            ctx->workspace,
            ctx->workspace_bytes,
            stream);
    }

    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasSetStream(ctx->cublas_handle, stream);
        const cublasStatus_t fb = cublasGemmEx(
            ctx->cublas_handle,
            op_b, op_a,
            N, M, K,
            &alpha,
            B, CUDA_R_16BF, ldb,
            A, CUDA_R_16BF, lda,
            &beta,
            C, out_type, ldc,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (fb != CUBLAS_STATUS_SUCCESS) {
            launch_wmma_gemm<OutT>(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, stream);
        }
    }
}

} // namespace

void gemm_bf16(
    GemmContext* ctx,
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const bf16* A,
    int lda,
    const bf16* B,
    int ldb,
    float beta,
    bf16* C,
    int ldc,
    cudaStream_t stream,
    GemmBackend backend) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (backend == GemmBackend::HandcraftedWmma || ctx == nullptr) {
        launch_wmma_gemm<bf16>(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, stream);
    } else {
        launch_cublaslt_gemm<bf16>(ctx, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, stream);
    }
}

void gemm_bf16_fp32_out(
    GemmContext* ctx,
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const bf16* A,
    int lda,
    const bf16* B,
    int ldb,
    float beta,
    float* C,
    int ldc,
    cudaStream_t stream,
    GemmBackend backend) {
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (backend == GemmBackend::HandcraftedWmma || ctx == nullptr) {
        launch_wmma_gemm<float>(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, stream);
    } else {
        launch_cublaslt_gemm<float>(ctx, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, stream);
    }
}

} // namespace flint::kernels
