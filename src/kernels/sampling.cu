#include "cuda_utils.cuh"

namespace flint::kernels {

namespace {

// ============================================================================
// Race-Free Repetition Penalty Kernel
// Applies penalty ONCE per unique token present in history[0..history_len).
// If logit > 0: logit /= penalty; else: logit *= penalty.
// ============================================================================

__global__ void apply_repetition_penalty_kernel(
    bf16* __restrict__ logits,
    const int32_t* __restrict__ history,
    int history_len,
    int vocab_size,
    float penalty) {
    // Load up to 4096 history tokens into shared memory for ultra-fast deduplication
    extern __shared__ int32_t smem_hist[];
    const bool use_smem = (history_len <= 4096);
    if (use_smem) {
        for (int i = threadIdx.x; i < history_len; i += blockDim.x) {
            smem_hist[i] = history[i];
        }
        __syncthreads();
    }

    const int32_t* h_ptr = use_smem ? smem_hist : history;
    const float inv_pen = 1.0f / penalty;

    for (int i = threadIdx.x; i < history_len; i += blockDim.x) {
        const int32_t tok = h_ptr[i];
        if (tok < 0 || tok >= vocab_size) continue;

        // Only the FIRST occurrence of tok modifies logits[tok] -> 100% race-free!
        bool is_first = true;
        for (int j = 0; j < i; ++j) {
            if (h_ptr[j] == tok) {
                is_first = false;
                break;
            }
        }
        if (is_first) {
            const float v = detail::bf16_to_f32(logits[tok]);
            const float adj = (v > 0.0f) ? (v * inv_pen) : (v * penalty);
            logits[tok] = detail::f32_to_bf16(adj);
        }
    }
}

// ============================================================================
// Ordered uint16 mapping for exact 16-step binary search over all BF16 values!
// Every non-NaN BF16 maps strictly monotonically to [0, 65535].
// ============================================================================

__device__ __forceinline__ uint16_t bf16_to_ordered(bf16 v) {
    const uint16_t raw = *reinterpret_cast<const uint16_t*>(&v);
    // Treat NaN as -inf so it never wins argmax/top-k
    if ((raw & 0x7FFFU) > 0x7F80U) {
        return 0x0000U;
    }
    return (raw & 0x8000U) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw ^ 0x8000U);
}

__device__ __forceinline__ float ordered_to_f32(uint16_t ord) {
    const uint16_t raw = (ord & 0x8000U) ? static_cast<uint16_t>(ord ^ 0x8000U)
                                         : static_cast<uint16_t>(~ord);
    bf16 v;
    *reinterpret_cast<uint16_t*>(&v) = raw;
    return detail::bf16_to_f32(v);
}

// SplitMix64 PRNG step (fast, high quality, CUDA Graph compatible)
__device__ __forceinline__ float rng_uniform01(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Top 24 bits -> uniform float in [0, 1)
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

// Deterministic greedy argmax (tie-break by smallest token index)
__global__ void argmax_sample_kernel(
    const bf16* __restrict__ logits,
    int32_t* __restrict__ out_tokens,
    int batch_size,
    int vocab_size) {
    const int b = blockIdx.x;
    if (b >= batch_size) return;

    const bf16* row = logits + static_cast<int64_t>(b) * vocab_size;
    float best_val = -FLT_MAX;
    int best_idx   = 0;

    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const float v = detail::bf16_to_f32(row[i]);
        if (!isnan(v) && (v > best_val || (v == best_val && i < best_idx))) {
            best_val = v;
            best_idx = i;
        }
    }

    // Warp reduce (val, idx)
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFU, best_val, off);
        const int oi   = __shfl_xor_sync(0xFFFFFFFFU, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float smem_v[32];
    __shared__ int smem_i[32];
    if (lane == 0) {
        smem_v[wid] = best_val;
        smem_i[wid] = best_idx;
    }
    __syncthreads();

    if (wid == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float bv = (lane < nwarps) ? smem_v[lane] : -FLT_MAX;
        int bi   = (lane < nwarps) ? smem_i[lane] : vocab_size;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFU, bv, off);
            const int oi   = __shfl_xor_sync(0xFFFFFFFFU, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_tokens[b] = bi;
        }
    }
}

// Full GPU Top-K + Top-P + Min-P sampler using exact 16-step ordered-BF16 binary search.
// Zero extra global VRAM, 100% CUDA Graph compatible, supports arbitrary top_k / top_p / min_p!
__global__ void sample_top_k_top_p_min_p_kernel(
    const bf16* __restrict__ logits,
    int32_t* __restrict__ out_tokens,
    uint64_t* __restrict__ rng_states,
    int batch_size,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    float min_p) {
    const int b = blockIdx.x;
    if (b >= batch_size) return;

    const bf16* row = logits + static_cast<int64_t>(b) * vocab_size;
    const float inv_temp = 1.0f / temperature;

    __shared__ float smem_f[32];
    __shared__ int smem_i[32];
    __shared__ float smem_sum_f[32];

    // Step 1: find max_ord, min_ord, max_val and argmax fallback
    uint32_t local_max_ord = 0U;
    uint32_t local_min_ord = 65535U;
    int local_argmax       = 0;

    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const uint32_t ord = bf16_to_ordered(row[i]);
        if (ord > local_max_ord || (ord == local_max_ord && i < local_argmax)) {
            local_max_ord = ord;
            local_argmax  = i;
        }
        if (ord < local_min_ord) {
            local_min_ord = ord;
        }
    }

    // Reduce max_ord + argmax across block
    const int lane   = threadIdx.x & 31;
    const int wid    = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    {
        uint32_t mo = local_max_ord;
        int ai      = local_argmax;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t oo = __shfl_xor_sync(0xFFFFFFFFU, mo, off);
            const int oa      = __shfl_xor_sync(0xFFFFFFFFU, ai, off);
            if (oo > mo || (oo == mo && oa < ai)) {
                mo = oo;
                ai = oa;
            }
        }
        if (lane == 0) {
            smem_i[wid] = static_cast<int>(mo);
            smem_f[wid] = __int_as_float(ai);
        }
        __syncthreads();
        if (wid == 0) {
            uint32_t bmo = (lane < nwarps) ? static_cast<uint32_t>(smem_i[lane]) : 0U;
            int bai      = (lane < nwarps) ? __float_as_int(smem_f[lane]) : vocab_size;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t oo = __shfl_xor_sync(0xFFFFFFFFU, bmo, off);
                const int oa      = __shfl_xor_sync(0xFFFFFFFFU, bai, off);
                if (oo > bmo || (oo == bmo && oa < bai)) {
                    bmo = oo;
                    bai = oa;
                }
            }
            if (lane == 0) {
                smem_i[0] = static_cast<int>(bmo);
                smem_f[0] = __int_as_float(bai);
            }
        }
        __syncthreads();
    }
    const uint32_t max_ord = static_cast<uint32_t>(smem_i[0]);
    const int global_argmax = __float_as_int(smem_f[0]);
    const float max_logit = ordered_to_f32(static_cast<uint16_t>(max_ord));
    __syncthreads();

    // Reduce min_ord across block
    {
        float neg_min = -static_cast<float>(local_min_ord);
        neg_min = detail::block_reduce_max(neg_min, smem_f);
        if (threadIdx.x == 0) smem_i[0] = static_cast<int>(-neg_min);
        __syncthreads();
    }
    uint32_t low_ord = static_cast<uint32_t>(smem_i[0]);
    __syncthreads();

    // Step 2: Apply min_p floor (p_i >= min_p * p_max <=> logit_i >= max_logit + T * log(min_p))
    if (min_p > 0.0f && min_p < 1.0f) {
        const float min_p_logit = max_logit + temperature * logf(min_p);
        const bf16 mp_bf = detail::f32_to_bf16(min_p_logit);
        const uint32_t mp_ord = bf16_to_ordered(mp_bf);
        if (mp_ord > low_ord) low_ord = mp_ord;
        if (low_ord > max_ord) low_ord = max_ord;
    } else if (min_p >= 1.0f) {
        low_ord = max_ord;
    }

    // Step 3: Apply top_k via exact 16-step binary search on ordered uint16 [low_ord, max_ord]
    // Find largest threshold `cut_ord` such that count(ord >= cut_ord) >= top_k,
    // or if count(ord >= low_ord) <= top_k keep low_ord.
    int max_keep_at_cut = vocab_size;
    if (top_k > 0 && top_k < vocab_size) {
        // First check if elements >= low_ord already <= top_k
        int cnt_low = 0;
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            if (bf16_to_ordered(row[i]) >= low_ord) ++cnt_low;
        }
        const int total_low = static_cast<int>(detail::block_reduce_sum(static_cast<float>(cnt_low), smem_f) + 0.5f);

        if (total_low > top_k) {
            uint32_t lo = low_ord;
            uint32_t hi = max_ord;
            while (lo < hi) {
                const uint32_t mid = (lo + hi + 1U) >> 1;
                int cnt = 0;
                for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                    if (bf16_to_ordered(row[i]) >= mid) ++cnt;
                }
                const int tot = static_cast<int>(detail::block_reduce_sum(static_cast<float>(cnt), smem_f) + 0.5f);
                if (tot >= top_k) {
                    lo = mid;
                } else {
                    hi = mid - 1U;
                }
            }
            low_ord = lo;

            // Count strictly greater than low_ord to determine exact tie budget at low_ord
            int cnt_gt = 0;
            for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                if (bf16_to_ordered(row[i]) > low_ord) ++cnt_gt;
            }
            const int total_gt = static_cast<int>(detail::block_reduce_sum(static_cast<float>(cnt_gt), smem_f) + 0.5f);
            max_keep_at_cut = top_k - total_gt;
            if (max_keep_at_cut < 0) max_keep_at_cut = 0;
        }
    }

    // Step 4: Apply top_p (nucleus) over surviving candidates (>= low_ord)
    // Compute total unnormalized weight Z of candidates >= low_ord
    float sum_cand = 0.0f;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const uint32_t ord = bf16_to_ordered(row[i]);
        if (ord >= low_ord) {
            const float val = ordered_to_f32(static_cast<uint16_t>(ord));
            sum_cand += expf((val - max_logit) * inv_temp);
        }
    }
    const float Z_cand = detail::block_reduce_sum(sum_cand, smem_f);

    if (top_p > 0.0f && top_p < 1.0f && Z_cand > 0.0f) {
        const float target_mass = top_p * Z_cand;
        // Find largest threshold `tau` in [low_ord, max_ord] where sum(ord >= tau) >= target_mass
        uint32_t lo = low_ord;
        uint32_t hi = max_ord;
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1U) >> 1;
            float s = 0.0f;
            for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                const uint32_t ord = bf16_to_ordered(row[i]);
                if (ord >= mid) {
                    const float val = ordered_to_f32(static_cast<uint16_t>(ord));
                    s += expf((val - max_logit) * inv_temp);
                }
            }
            const float tot_s = detail::block_reduce_sum(s, smem_f);
            if (tot_s >= target_mass) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        if (lo > low_ord) {
            low_ord = lo;
            max_keep_at_cut = vocab_size; // top_p tightened threshold strictly above top_k cut
        }
    }

    // Step 5: Compute final normalizing constant Z_final and draw uniform u * Z_final
    float local_weight = 0.0f;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const uint32_t ord = bf16_to_ordered(row[i]);
        if (ord > low_ord || (ord == low_ord && max_keep_at_cut > 0)) {
            const float val = ordered_to_f32(static_cast<uint16_t>(ord));
            local_weight += expf((val - max_logit) * inv_temp);
        }
    }

    // Block exclusive prefix sum of per-thread weights so we can locate sampled token in 1 pass!
    float warp_sum = detail::warp_reduce_sum(local_weight);
    if (lane == 0) smem_sum_f[wid] = warp_sum;
    __syncthreads();

    __shared__ float smem_target_u;
    __shared__ float smem_warp_prefix[32];
    if (threadIdx.x == 0) {
        float run = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            smem_warp_prefix[w] = run;
            run += smem_sum_f[w];
        }
        uint64_t rng = (rng_states != nullptr) ? rng_states[b] : (0x123456789ABCDEF0ULL ^ static_cast<uint64_t>(b));
        const float u = rng_uniform01(rng);
        if (rng_states != nullptr) rng_states[b] = rng;
        smem_target_u = u * run;
        smem_i[0] = global_argmax; // default fallback
    }
    __syncthreads();

    // Warp-level exclusive scan of local_weight
    float lane_prefix = local_weight;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float n = __shfl_up_sync(0xFFFFFFFFU, lane_prefix, off);
        if (lane >= off) lane_prefix += n;
    }
    const float thread_start = smem_warp_prefix[wid] + (lane_prefix - local_weight);
    const float thread_end   = thread_start + local_weight;
    const float target_u     = smem_target_u;

    if (target_u >= thread_start && target_u < thread_end) {
        float cur = thread_start;
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            const uint32_t ord = bf16_to_ordered(row[i]);
            if (ord > low_ord || (ord == low_ord && max_keep_at_cut > 0)) {
                const float val = ordered_to_f32(static_cast<uint16_t>(ord));
                cur += expf((val - max_logit) * inv_temp);
                if (cur > target_u) {
                    smem_i[0] = i;
                    break;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        out_tokens[b] = smem_i[0];
    }
}

} // namespace

void apply_repetition_penalty(
    bf16* logits,
    const int32_t* history,
    int history_len,
    int vocab_size,
    float penalty,
    cudaStream_t stream) {
    if (logits == nullptr || history == nullptr || history_len <= 0 || vocab_size <= 0) return;
    if (penalty == 1.0f || penalty <= 0.0f) return;

    const int threads = 256;
    const size_t smem_bytes = (history_len <= 4096) ? (static_cast<size_t>(history_len) * sizeof(int32_t)) : 0U;
    apply_repetition_penalty_kernel<<<1, threads, smem_bytes, stream>>>(
        logits, history, history_len, vocab_size, penalty);
}

void sample_top_k_top_p_min_p(
    const bf16* logits,
    int32_t* out_tokens,
    uint64_t* rng_states,
    int batch_size,
    int vocab_size,
    float temperature,
    int top_k,
    float top_p,
    float min_p,
    cudaStream_t stream) {
    if (batch_size <= 0 || vocab_size <= 0 || logits == nullptr || out_tokens == nullptr) return;

    const int threads = 256;
    if (temperature <= 1e-6f || top_k == 1) {
        argmax_sample_kernel<<<batch_size, threads, 0, stream>>>(
            logits, out_tokens, batch_size, vocab_size);
    } else {
        sample_top_k_top_p_min_p_kernel<<<batch_size, threads, 0, stream>>>(
            logits, out_tokens, rng_states, batch_size, vocab_size,
            temperature, top_k, top_p, min_p);
    }
}

} // namespace flint::kernels
