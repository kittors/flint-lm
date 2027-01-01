#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// Zero scalar accumulators and optionally count valid tokens (!= ignore_index)
// in a single tiny kernel (CUDA Graph safe, zero host sync).
__global__ void ce_prepare_kernel(
    const int32_t* __restrict__ targets,
    float* __restrict__ loss_sum,
    int32_t* __restrict__ valid_count,
    int num_tokens,
    int vocab_size,
    int ignore_index,
    bool do_count) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (loss_sum != nullptr) *loss_sum = 0.0f;
        if (valid_count != nullptr) *valid_count = 0;
    }
    if (!do_count || valid_count == nullptr) return;

    __syncthreads();
    int local_cnt = 0;
    for (int i = threadIdx.x; i < num_tokens; i += blockDim.x) {
        const int32_t t = targets[i];
        if (t != ignore_index && t >= 0 && t < vocab_size) {
            ++local_cnt;
        }
    }
    // Warp + block reduction for integer count
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_cnt += __shfl_xor_sync(0xFFFFFFFFU, local_cnt, off);
    }
    __shared__ int smem[32];
    if (lane == 0) smem[wid] = local_cnt;
    __syncthreads();
    if (wid == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        int sum = (lane < nwarps) ? smem[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFU, sum, off);
        }
        if (lane == 0) {
            *valid_count = sum;
        }
    }
}

// Fused Chunked Online-Softmax Cross-Entropy Forward + Backward.
// - Never materializes [N, V] FP32 logits or softmax buffers (O(1) extra memory!).
// - Supports dlogits == logits (in-place gradient overwrite, zero race because each
//   thread reads logits[row, col] only after row LSE is finalized and writes same col).
// - Supports dlogits == nullptr (eval / DPO forward-only NLL).
// - Supports ignore_index (SFT assistant-only mask) and per-token grad scales (DPO).
template <bool VEC8>
__global__ void fused_cross_entropy_kernel(
    const bf16* __restrict__ logits,
    const int32_t* __restrict__ targets,
    bf16* __restrict__ dlogits,
    float* __restrict__ token_losses,
    float* __restrict__ loss_sum,
    int32_t* __restrict__ valid_count,
    int num_tokens,
    int vocab_size,
    int ignore_index,
    float grad_scale,
    bool normalize_by_valid,
    bool valid_precounted,
    const float* __restrict__ token_grad_scales) {
    const int row = blockIdx.x;
    if (row >= num_tokens) return;

    const int32_t target = targets[row];
    const bool is_valid  = (target != ignore_index && target >= 0 && target < vocab_size);

    const bf16* row_logits = logits + static_cast<int64_t>(row) * vocab_size;
    bf16* row_dlogits      = (dlogits != nullptr)
                                 ? (dlogits + static_cast<int64_t>(row) * vocab_size)
                                 : nullptr;

    if (!is_valid) {
        if (token_losses != nullptr && threadIdx.x == 0) {
            token_losses[row] = 0.0f;
        }
        if (row_dlogits != nullptr) {
            if constexpr (VEC8) {
                const int v8 = vocab_size >> 3;
                const uint4 zero = make_uint4(0, 0, 0, 0);
                uint4* out_v = reinterpret_cast<uint4*>(row_dlogits);
                for (int i = threadIdx.x; i < v8; i += blockDim.x) {
                    out_v[i] = zero;
                }
            } else {
                const bf16 zero = detail::f32_to_bf16(0.0f);
                for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                    row_dlogits[i] = zero;
                }
            }
        }
        return;
    }

    // Pass 1: single-pass online softmax (max + sum_exp) over vocab_size
    detail::OnlineSoftmaxState st{-FLT_MAX, 0.0f};
    if constexpr (VEC8) {
        const int v8 = vocab_size >> 3;
        for (int i = threadIdx.x; i < v8; i += blockDim.x) {
            const detail::Bf16Vec8 pack = detail::load_bf16x8(row_logits + (i << 3));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(pack.v[j]);
                // Update online state with f.x then f.y
                const float m0 = fmaxf(st.max_val, f.x);
                st.sum_exp = st.sum_exp * expf(st.max_val - m0) + expf(f.x - m0);
                st.max_val = m0;

                const float m1 = fmaxf(st.max_val, f.y);
                st.sum_exp = st.sum_exp * expf(st.max_val - m1) + expf(f.y - m1);
                st.max_val = m1;
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            const float x = detail::bf16_to_f32(row_logits[i]);
            const float m = fmaxf(st.max_val, x);
            st.sum_exp = st.sum_exp * expf(st.max_val - m) + expf(x - m);
            st.max_val = m;
        }
    }

    __shared__ float smem_max[32];
    __shared__ float smem_sum[32];
    const detail::OnlineSoftmaxState row_st =
        detail::block_reduce_online_softmax(st, smem_max, smem_sum);

    const float lse = row_st.max_val + logf(row_st.sum_exp);

    // Read target logit BEFORE any potential in-place overwrite of row_logits!
    __shared__ float smem_target_logit;
    if (threadIdx.x == 0) {
        const float t_logit = detail::bf16_to_f32(row_logits[target]);
        smem_target_logit = t_logit;
        const float nll = lse - t_logit;
        if (token_losses != nullptr) {
            token_losses[row] = nll;
        }
        if (loss_sum != nullptr) {
            atomicAdd(loss_sum, nll);
        }
        if (valid_count != nullptr && !valid_precounted) {
            atomicAdd(valid_count, 1);
        }
    }

    // Determine effective gradient scale
    __shared__ float smem_eff_scale;
    if (row_dlogits != nullptr) {
        int n_valid = 1;
        if (normalize_by_valid) {
            if (valid_precounted && valid_count != nullptr) {
                if (threadIdx.x == 0) {
                    n_valid = *valid_count;
                }
            } else {
                // Fallback when valid_count == nullptr: fast L2-cached cooperative scan
                int local_v = 0;
                for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
                    const int32_t id = targets[t];
                    if (id != ignore_index && id >= 0 && id < vocab_size) {
                        ++local_v;
                    }
                }
                const float total_v = detail::block_reduce_sum(static_cast<float>(local_v), smem_max);
                if (threadIdx.x == 0) {
                    n_valid = static_cast<int>(total_v + 0.5f);
                }
            }
        }
        if (threadIdx.x == 0) {
            float s = grad_scale;
            if (normalize_by_valid) {
                s = (n_valid > 0) ? (s / static_cast<float>(n_valid)) : 0.0f;
            }
            if (token_grad_scales != nullptr) {
                s *= token_grad_scales[row];
            }
            smem_eff_scale = s;
        }
    }
    __syncthreads();
    (void)smem_target_logit;

    if (row_dlogits == nullptr) return;

    // Pass 2: stream softmax(x) - one_hot(target) directly into dlogits
    const float scale = smem_eff_scale;
    if constexpr (VEC8) {
        const int v8 = vocab_size >> 3;
        for (int i = threadIdx.x; i < v8; i += blockDim.x) {
            const int base = i << 3;
            const detail::Bf16Vec8 pack = detail::load_bf16x8(row_logits + base);
            detail::Bf16Vec8 out_pack;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(pack.v[j]);
                const int c0 = base + j * 2;
                const int c1 = c0 + 1;
                const float p0 = expf(f.x - lse) - (c0 == target ? 1.0f : 0.0f);
                const float p1 = expf(f.y - lse) - (c1 == target ? 1.0f : 0.0f);
                out_pack.v[j] = __float22bfloat162_rn(make_float2(p0 * scale, p1 * scale));
            }
            detail::store_bf16x8(row_dlogits + base, out_pack);
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            const float x = detail::bf16_to_f32(row_logits[i]);
            const float g = (expf(x - lse) - (i == target ? 1.0f : 0.0f)) * scale;
            row_dlogits[i] = detail::f32_to_bf16(g);
        }
    }
}

} // namespace

void fused_cross_entropy_fwd_bwd(
    const bf16* logits,
    const int32_t* targets,
    bf16* dlogits,
    float* token_losses,
    float* loss_sum,
    int32_t* valid_count,
    int num_tokens,
    int vocab_size,
    int ignore_index,
    float grad_scale,
    bool normalize_by_valid,
    cudaStream_t stream,
    const float* token_grad_scales) {
    if (num_tokens <= 0 || vocab_size <= 0) return;

    const bool precount = normalize_by_valid && (dlogits != nullptr) && (valid_count != nullptr);
    if (loss_sum != nullptr || valid_count != nullptr) {
        const int prep_threads = precount ? 256 : 32;
        ce_prepare_kernel<<<1, prep_threads, 0, stream>>>(
            targets, loss_sum, valid_count, num_tokens, vocab_size, ignore_index, precount);
    }

    const bool can_vec8 = ((vocab_size & 7) == 0) &&
                          detail::is_aligned_16_host(logits) &&
                          (dlogits == nullptr || detail::is_aligned_16_host(dlogits));
    const int threads = (vocab_size >= 4096) ? 512 : 256;

    if (can_vec8) {
        fused_cross_entropy_kernel<true><<<num_tokens, threads, 0, stream>>>(
            logits, targets, dlogits, token_losses, loss_sum, valid_count,
            num_tokens, vocab_size, ignore_index, grad_scale, normalize_by_valid,
            precount, token_grad_scales);
    } else {
        fused_cross_entropy_kernel<false><<<num_tokens, threads, 0, stream>>>(
            logits, targets, dlogits, token_losses, loss_sum, valid_count,
            num_tokens, vocab_size, ignore_index, grad_scale, normalize_by_valid,
            precount, token_grad_scales);
    }
}

} // namespace flint::kernels
