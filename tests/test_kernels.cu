// FlintLM CUDA Kernels Verification Suite
// - CPU FP64 exact reference cross-check for every forward & backward kernel
// - Central finite-difference gradient check for all trainable operators
// - CUDA Graph capture/replay check for decode operators
// - Designed to run cleanly under `compute-sanitizer --tool memcheck` (< 256 MiB VRAM)

#include "flint/kernels.hpp"
#include "flint/types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace flint;
using namespace flint::kernels;

namespace {

int g_passed = 0;
int g_failed = 0;

template <typename T>
struct DeviceBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuf(size_t n = 0) { alloc(n); }
    ~DeviceBuf() { free(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    void alloc(size_t n) {
        free();
        count = n;
        if (n > 0) {
            FLINT_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
        }
    }
    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        count = 0;
    }
    void zero() {
        if (ptr && count > 0) {
            FLINT_CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(T)));
        }
    }
    void copy_from_host(const std::vector<T>& h) {
        if (h.size() != count) alloc(h.size());
        if (!h.empty()) {
            FLINT_CUDA_CHECK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    std::vector<T> copy_to_host() const {
        std::vector<T> h(count);
        if (count > 0) {
            FLINT_CUDA_CHECK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
        return h;
    }
};

std::vector<bf16> f64_to_bf16_vec(const std::vector<double>& v) {
    std::vector<bf16> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = float_to_bf16(static_cast<float>(v[i]));
    }
    return out;
}

std::vector<double> bf16_to_f64_vec(const std::vector<bf16>& v) {
    std::vector<double> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<double>(bf16_to_float(v[i]));
    }
    return out;
}

// Quantize f64 vector to BF16 grid so CPU FP64 reference sees identical inputs as GPU BF16 kernel
std::vector<double> round_to_bf16_f64(const std::vector<double>& v) {
    return bf16_to_f64_vec(f64_to_bf16_vec(v));
}

std::vector<double> make_rand_bf16_grid(std::mt19937& rng, size_t n, double lo = -1.0, double hi = 1.0) {
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return round_to_bf16_f64(v);
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    bool has_nan   = false;
};

ErrStats compare_vecs(const std::vector<double>& got, const std::vector<double>& ref) {
    ErrStats st;
    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.has_nan = true;
            continue;
        }
        const double d = std::abs(got[i] - ref[i]);
        if (d > st.max_abs) st.max_abs = d;
        diff_sq += d * d;
        ref_sq  += ref[i] * ref[i];
        got_sq  += got[i] * got[i];
        dot     += got[i] * ref[i];
    }
    st.rel_l2  = (ref_sq > 1e-24) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    st.cos_sim = (ref_sq > 1e-24 && got_sq > 1e-24) ? (dot / (std::sqrt(ref_sq) * std::sqrt(got_sq))) : 1.0;
    return st;
}

bool check_result(const char* name, const ErrStats& st, double max_abs_tol, double rel_l2_tol) {
    const bool ok = !st.has_nan && (st.max_abs <= max_abs_tol || st.rel_l2 <= rel_l2_tol) &&
                    (st.rel_l2 <= rel_l2_tol * 2.5);
    if (ok) {
        ++g_passed;
        std::printf("  [PASS] %-44s max_abs=%.3e  rel_l2=%.3e  cos=%.6f\n",
                    name, st.max_abs, st.rel_l2, st.cos_sim);
    } else {
        ++g_failed;
        std::printf("  [FAIL] %-44s max_abs=%.3e (tol=%.1e)  rel_l2=%.3e (tol=%.1e)  nan=%d\n",
                    name, st.max_abs, max_abs_tol, st.rel_l2, rel_l2_tol, st.has_nan ? 1 : 0);
    }
    return ok;
}

bool check_cond(const char* name, bool cond, const char* detail = "") {
    if (cond) {
        ++g_passed;
        std::printf("  [PASS] %-44s %s\n", name, detail);
    } else {
        ++g_failed;
        std::printf("  [FAIL] %-44s %s\n", name, detail);
    }
    return cond;
}

// ============================================================================
// 1. Embedding Forward & Backward (including repeated IDs & tied accumulation)
// ============================================================================
void test_embedding(std::mt19937& rng) {
    std::printf("\n[1] Embedding Forward & Backward\n");
    const int V = 257, D = 768, N = 128;
    auto W_f64 = make_rand_bf16_grid(rng, static_cast<size_t>(V) * D, -0.5, 0.5);
    auto dout_f64 = make_rand_bf16_grid(rng, static_cast<size_t>(N) * D, -0.5, 0.5);
    std::uniform_int_distribution<int32_t> id_dist(0, V - 1);
    std::vector<int32_t> ids(N);
    for (int i = 0; i < N; ++i) ids[i] = (i % 5 == 0) ? 7 : id_dist(rng); // force duplicate collisions

    DeviceBuf<int32_t> d_ids; d_ids.copy_from_host(ids);
    DeviceBuf<bf16> d_W;      d_W.copy_from_host(f64_to_bf16_vec(W_f64));
    DeviceBuf<bf16> d_out(static_cast<size_t>(N) * D);
    DeviceBuf<bf16> d_dout;   d_dout.copy_from_host(f64_to_bf16_vec(dout_f64));
    DeviceBuf<float> d_dW(static_cast<size_t>(V) * D);

    // Pre-populate dW with tied LM-head gradient to verify accumulation
    std::vector<float> init_dW(static_cast<size_t>(V) * D, 0.125f);
    d_dW.copy_from_host(init_dW);

    embedding_forward(d_ids.ptr, d_W.ptr, d_out.ptr, N, D, V);
    embedding_backward(d_ids.ptr, d_dout.ptr, d_dW.ptr, N, D, V);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ref_out(static_cast<size_t>(N) * D, 0.0);
    std::vector<double> ref_dW(static_cast<size_t>(V) * D, 0.125);
    for (int t = 0; t < N; ++t) {
        const int id = ids[t];
        for (int c = 0; c < D; ++c) {
            ref_out[static_cast<size_t>(t) * D + c] = W_f64[static_cast<size_t>(id) * D + c];
            ref_dW[static_cast<size_t>(id) * D + c] += dout_f64[static_cast<size_t>(t) * D + c];
        }
    }

    auto got_out = bf16_to_f64_vec(d_out.copy_to_host());
    auto got_dW_f32 = d_dW.copy_to_host();
    std::vector<double> got_dW(got_dW_f32.begin(), got_dW_f32.end());

    check_result("embedding_forward (D=768)", compare_vecs(got_out, ref_out), 1e-6, 1e-6);
    check_result("embedding_backward (tied accum)", compare_vecs(got_dW, ref_dW), 1e-5, 1e-5);
}

// ============================================================================
// 2. RMSNorm & Fused Residual + RMSNorm (Forward, Backward, QK-Norm, Finite-Diff)
// ============================================================================
void test_rmsnorm_case(std::mt19937& rng, int rows, int dim, const char* label) {
    const double eps = 1e-5;
    auto x_f64  = make_rand_bf16_grid(rng, static_cast<size_t>(rows) * dim, -1.5, 1.5);
    auto w_f64  = make_rand_bf16_grid(rng, static_cast<size_t>(dim), 0.5, 1.5);
    auto dy_f64 = make_rand_bf16_grid(rng, static_cast<size_t>(rows) * dim, -1.0, 1.0);

    DeviceBuf<bf16> d_x;  d_x.copy_from_host(f64_to_bf16_vec(x_f64));
    DeviceBuf<bf16> d_w;  d_w.copy_from_host(f64_to_bf16_vec(w_f64));
    DeviceBuf<bf16> d_y(static_cast<size_t>(rows) * dim);
    DeviceBuf<float> d_rstd(rows);
    DeviceBuf<bf16> d_dy; d_dy.copy_from_host(f64_to_bf16_vec(dy_f64));
    DeviceBuf<bf16> d_dx(static_cast<size_t>(rows) * dim);
    DeviceBuf<float> d_dw(dim); d_dw.zero();

    rmsnorm_forward(d_x.ptr, d_w.ptr, d_y.ptr, d_rstd.ptr, rows, dim, static_cast<float>(eps));
    rmsnorm_backward(d_dy.ptr, d_x.ptr, d_w.ptr, d_rstd.ptr, d_dx.ptr, d_dw.ptr, rows, dim);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ref_y(static_cast<size_t>(rows) * dim);
    std::vector<double> ref_rstd(rows);
    std::vector<double> ref_dx(static_cast<size_t>(rows) * dim);
    std::vector<double> ref_dw(dim, 0.0);

    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double v = x_f64[static_cast<size_t>(r) * dim + c];
            ss += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(ss / dim + eps);
        ref_rstd[r] = inv_rms;
        double dot = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double xv = x_f64[static_cast<size_t>(r) * dim + c];
            const double dy = dy_f64[static_cast<size_t>(r) * dim + c];
            ref_y[static_cast<size_t>(r) * dim + c] = xv * inv_rms * w_f64[c];
            dot += dy * w_f64[c] * xv;
        }
        const double coeff = dot * inv_rms * inv_rms / dim;
        for (int c = 0; c < dim; ++c) {
            const double xv = x_f64[static_cast<size_t>(r) * dim + c];
            const double dy = dy_f64[static_cast<size_t>(r) * dim + c];
            ref_dx[static_cast<size_t>(r) * dim + c] = inv_rms * (dy * w_f64[c] - xv * coeff);
            ref_dw[c] += dy * xv * inv_rms;
        }
    }

    auto got_y = bf16_to_f64_vec(d_y.copy_to_host());
    auto got_dx = bf16_to_f64_vec(d_dx.copy_to_host());
    auto got_dw_f32 = d_dw.copy_to_host();
    std::vector<double> got_dw(got_dw_f32.begin(), got_dw_f32.end());

    std::string n1 = std::string("rmsnorm_fwd ") + label;
    std::string n2 = std::string("rmsnorm_bwd dx ") + label;
    std::string n3 = std::string("rmsnorm_bwd dw ") + label;
    check_result(n1.c_str(), compare_vecs(got_y, ref_y), 2e-2, 5e-3);
    check_result(n2.c_str(), compare_vecs(got_dx, ref_dx), 2e-2, 5e-3);
    check_result(n3.c_str(), compare_vecs(got_dw, ref_dw), 5e-2, 2e-3);

    // Central finite-difference check on small sample of x and w
    if (rows <= 32 && dim <= 128) {
        auto eval_loss = [&](const std::vector<double>& xx, const std::vector<double>& ww) {
            double L = 0.0;
            for (int r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int c = 0; c < dim; ++c) ss += xx[r * dim + c] * xx[r * dim + c];
                const double inv = 1.0 / std::sqrt(ss / dim + eps);
                for (int c = 0; c < dim; ++c) L += dy_f64[r * dim + c] * xx[r * dim + c] * inv * ww[c];
            }
            return L;
        };
        const double h = 1e-5;
        std::vector<double> fd_dx(16), ana_dx(16), fd_dw(16), ana_dw(16);
        for (int k = 0; k < 16; ++k) {
            const int idx = (k * 37) % (rows * dim);
            auto xp = x_f64, xm = x_f64;
            xp[idx] += h; xm[idx] -= h;
            fd_dx[k] = (eval_loss(xp, w_f64) - eval_loss(xm, w_f64)) / (2.0 * h);
            ana_dx[k] = got_dx[idx];

            const int wc = (k * 7) % dim;
            auto wp = w_f64, wm = w_f64;
            wp[wc] += h; wm[wc] -= h;
            fd_dw[k] = (eval_loss(x_f64, wp) - eval_loss(x_f64, wm)) / (2.0 * h);
            ana_dw[k] = got_dw[wc];
        }
        check_result("rmsnorm finite-diff dx", compare_vecs(ana_dx, fd_dx), 2e-2, 5e-3);
        check_result("rmsnorm finite-diff dw", compare_vecs(ana_dw, fd_dw), 5e-2, 2e-3);
    }
}

void test_fused_residual_rmsnorm(std::mt19937& rng) {
    std::printf("\n[2] RMSNorm, QK-Norm & Fused Residual+RMSNorm\n");
    test_rmsnorm_case(rng, 16, 64, "(QK-Norm dim=64)");
    test_rmsnorm_case(rng, 64, 896, "(Flint-320M dim=896)");
    test_rmsnorm_case(rng, 32, 100, "(generic dim=100)");

    const int rows = 48, dim = 768;
    const double eps = 1e-5;
    auto res_f64   = make_rand_bf16_grid(rng, static_cast<size_t>(rows) * dim, -1.0, 1.0);
    auto delta_f64 = make_rand_bf16_grid(rng, static_cast<size_t>(rows) * dim, -0.5, 0.5);
    auto w_f64     = make_rand_bf16_grid(rng, dim, 0.5, 1.5);
    auto dnorm_f64 = make_rand_bf16_grid(rng, static_cast<size_t>(rows) * dim, -1.0, 1.0);
    auto dres_f64  = make_rand_bf16_grid(rng, static_cast<size_t>(rows) * dim, -0.5, 0.5);

    DeviceBuf<bf16> d_res;   d_res.copy_from_host(f64_to_bf16_vec(res_f64));
    DeviceBuf<bf16> d_delta; d_delta.copy_from_host(f64_to_bf16_vec(delta_f64));
    DeviceBuf<bf16> d_w;     d_w.copy_from_host(f64_to_bf16_vec(w_f64));
    DeviceBuf<bf16> d_res_out(static_cast<size_t>(rows) * dim);
    DeviceBuf<bf16> d_norm_out(static_cast<size_t>(rows) * dim);
    DeviceBuf<float> d_rstd(rows);

    fused_residual_rmsnorm_forward(
        d_res.ptr, d_delta.ptr, d_w.ptr, d_res_out.ptr, d_norm_out.ptr, d_rstd.ptr,
        rows, dim, static_cast<float>(eps));

    DeviceBuf<bf16> d_dnorm; d_dnorm.copy_from_host(f64_to_bf16_vec(dnorm_f64));
    DeviceBuf<bf16> d_dres;  d_dres.copy_from_host(f64_to_bf16_vec(dres_f64));
    DeviceBuf<bf16> d_dres_in(static_cast<size_t>(rows) * dim);
    DeviceBuf<bf16> d_ddelta(static_cast<size_t>(rows) * dim);
    DeviceBuf<float> d_dw(dim); d_dw.zero();

    fused_residual_rmsnorm_backward(
        d_dnorm.ptr, d_dres.ptr, d_res_out.ptr, d_w.ptr, d_rstd.ptr,
        d_dres_in.ptr, d_ddelta.ptr, d_dw.ptr, rows, dim);

    // Also test ddelta == nullptr path
    DeviceBuf<bf16> d_dres_in_single(static_cast<size_t>(rows) * dim);
    DeviceBuf<float> d_dw_single(dim); d_dw_single.zero();
    fused_residual_rmsnorm_backward(
        d_dnorm.ptr, d_dres.ptr, d_res_out.ptr, d_w.ptr, d_rstd.ptr,
        d_dres_in_single.ptr, nullptr, d_dw_single.ptr, rows, dim);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ref_res_out(static_cast<size_t>(rows) * dim);
    for (size_t i = 0; i < ref_res_out.size(); ++i) {
        ref_res_out[i] = static_cast<double>(bf16_to_float(float_to_bf16(static_cast<float>(res_f64[i] + delta_f64[i]))));
    }
    std::vector<double> ref_norm(ref_res_out.size()), ref_dx(ref_res_out.size()), ref_dw(dim, 0.0);
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < dim; ++c) ss += ref_res_out[r * dim + c] * ref_res_out[r * dim + c];
        const double inv = 1.0 / std::sqrt(ss / dim + eps);
        double dot = 0.0;
        for (int c = 0; c < dim; ++c) {
            const double xv = ref_res_out[r * dim + c];
            ref_norm[r * dim + c] = xv * inv * w_f64[c];
            dot += dnorm_f64[r * dim + c] * w_f64[c] * xv;
        }
        const double coeff = dot * inv * inv / dim;
        for (int c = 0; c < dim; ++c) {
            const double xv = ref_res_out[r * dim + c];
            const double dy = dnorm_f64[r * dim + c];
            ref_dx[r * dim + c] = inv * (dy * w_f64[c] - xv * coeff) + dres_f64[r * dim + c];
            ref_dw[c] += dy * xv * inv;
        }
    }

    auto got_dw_f32 = d_dw.copy_to_host();
    std::vector<double> got_dw(got_dw_f32.begin(), got_dw_f32.end());
    check_result("fused_res_rmsnorm_fwd res_out", compare_vecs(bf16_to_f64_vec(d_res_out.copy_to_host()), ref_res_out), 1e-6, 1e-6);
    check_result("fused_res_rmsnorm_fwd norm_out", compare_vecs(bf16_to_f64_vec(d_norm_out.copy_to_host()), ref_norm), 2e-2, 5e-3);
    check_result("fused_res_rmsnorm_bwd dres_in", compare_vecs(bf16_to_f64_vec(d_dres_in.copy_to_host()), ref_dx), 2e-2, 5e-3);
    check_result("fused_res_rmsnorm_bwd ddelta", compare_vecs(bf16_to_f64_vec(d_ddelta.copy_to_host()), ref_dx), 2e-2, 5e-3);
    check_result("fused_res_rmsnorm_bwd ddelta==null", compare_vecs(bf16_to_f64_vec(d_dres_in_single.copy_to_host()), ref_dx), 2e-2, 5e-3);
    check_result("fused_res_rmsnorm_bwd dweight", compare_vecs(got_dw, ref_dw), 5e-2, 2e-3);
}

// ============================================================================
// 3. Fused NeoX Half-Split RoPE (Forward, Backward, Custom pos_ids, Orthogonality)
// ============================================================================
void test_rope(std::mt19937& rng) {
    std::printf("\n[3] Fused RoPE (NeoX half-split + GQA + custom pos_ids)\n");
    const int B = 2, T = 35, H = 12, Hkv = 2, D = 64;
    const double theta = 10000.0;
    auto q0 = make_rand_bf16_grid(rng, static_cast<size_t>(B) * T * H * D, -1.0, 1.0);
    auto k0 = make_rand_bf16_grid(rng, static_cast<size_t>(B) * T * Hkv * D, -1.0, 1.0);

    // Custom non-sequential pos_ids (simulating packed sequences / decode offsets)
    std::vector<int32_t> pos_ids(B * T);
    for (int i = 0; i < B * T; ++i) pos_ids[i] = (i * 13) % 512;

    DeviceBuf<bf16> d_q; d_q.copy_from_host(f64_to_bf16_vec(q0));
    DeviceBuf<bf16> d_k; d_k.copy_from_host(f64_to_bf16_vec(k0));
    DeviceBuf<int32_t> d_pos; d_pos.copy_from_host(pos_ids);

    rope_forward(d_q.ptr, d_k.ptr, d_pos.ptr, B, T, H, Hkv, D, static_cast<float>(theta));
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    auto got_qf = bf16_to_f64_vec(d_q.copy_to_host());
    auto got_kf = bf16_to_f64_vec(d_k.copy_to_host());

    // Reference forward
    auto ref_q = q0, ref_k = k0;
    const int half = D / 2;
    for (int tok = 0; tok < B * T; ++tok) {
        const double pos = static_cast<double>(pos_ids[tok]);
        for (int p = 0; p < half; ++p) {
            const double angle = pos * std::pow(theta, -2.0 * p / D);
            const double c = std::cos(angle), s = std::sin(angle);
            for (int h = 0; h < H; ++h) {
                const size_t base = (static_cast<size_t>(tok) * H + h) * D;
                const double x0 = q0[base + p], x1 = q0[base + p + half];
                ref_q[base + p]        = x0 * c - x1 * s;
                ref_q[base + p + half] = x0 * s + x1 * c;
            }
            for (int h = 0; h < Hkv; ++h) {
                const size_t base = (static_cast<size_t>(tok) * Hkv + h) * D;
                const double x0 = k0[base + p], x1 = k0[base + p + half];
                ref_k[base + p]        = x0 * c - x1 * s;
                ref_k[base + p + half] = x0 * s + x1 * c;
            }
        }
    }
    check_result("rope_forward Q (GQA + pos_ids)", compare_vecs(got_qf, ref_q), 2e-2, 5e-3);
    check_result("rope_forward K (GQA + pos_ids)", compare_vecs(got_kf, ref_k), 2e-2, 5e-3);

    // Orthogonality check: rope_backward(rope_forward(x)) == x
    rope_backward(d_q.ptr, d_k.ptr, d_pos.ptr, B, T, H, Hkv, D, static_cast<float>(theta));
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    check_result("rope_backward(rope_forward(Q)) == Q", compare_vecs(bf16_to_f64_vec(d_q.copy_to_host()), q0), 2e-2, 6e-3);
    check_result("rope_backward(rope_forward(K)) == K", compare_vecs(bf16_to_f64_vec(d_k.copy_to_host()), k0), 2e-2, 6e-3);

    // Default pos_ids == nullptr check
    d_q.copy_from_host(f64_to_bf16_vec(q0));
    d_k.copy_from_host(f64_to_bf16_vec(k0));
    rope_forward(d_q.ptr, d_k.ptr, nullptr, B, T, H, Hkv, D, static_cast<float>(theta));
    rope_backward(d_q.ptr, d_k.ptr, nullptr, B, T, H, Hkv, D, static_cast<float>(theta));
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    check_result("rope default pos_ids roundtrip", compare_vecs(bf16_to_f64_vec(d_q.copy_to_host()), q0), 2e-2, 6e-3);
}

// ============================================================================
// 4. Fused SwiGLU (Split + Merged gate_up + Finite-Diff)
// ============================================================================
void test_swiglu(std::mt19937& rng) {
    std::printf("\n[4] Fused SwiGLU (split & fused gate_up + finite-diff)\n");
    const int rows = 32, d_ff = 256;
    const int64_t n = static_cast<int64_t>(rows) * d_ff;
    auto g = make_rand_bf16_grid(rng, n, -2.0, 2.0);
    auto u = make_rand_bf16_grid(rng, n, -2.0, 2.0);
    auto dy = make_rand_bf16_grid(rng, n, -1.0, 1.0);

    DeviceBuf<bf16> d_g;  d_g.copy_from_host(f64_to_bf16_vec(g));
    DeviceBuf<bf16> d_u;  d_u.copy_from_host(f64_to_bf16_vec(u));
    DeviceBuf<bf16> d_dy; d_dy.copy_from_host(f64_to_bf16_vec(dy));
    DeviceBuf<bf16> d_o(n), d_dg(n), d_du(n);

    swiglu_forward(d_g.ptr, d_u.ptr, d_o.ptr, n);
    swiglu_backward(d_dy.ptr, d_g.ptr, d_u.ptr, d_dg.ptr, d_du.ptr, n);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ref_o(n), ref_dg(n), ref_du(n);
    for (int64_t i = 0; i < n; ++i) {
        const double sig = 1.0 / (1.0 + std::exp(-g[i]));
        const double silu = g[i] * sig;
        ref_o[i]  = silu * u[i];
        ref_du[i] = dy[i] * silu;
        ref_dg[i] = dy[i] * u[i] * sig * (1.0 + g[i] * (1.0 - sig));
    }

    auto got_o  = bf16_to_f64_vec(d_o.copy_to_host());
    auto got_dg = bf16_to_f64_vec(d_dg.copy_to_host());
    auto got_du = bf16_to_f64_vec(d_du.copy_to_host());
    check_result("swiglu_forward", compare_vecs(got_o, ref_o), 2e-2, 5e-3);
    check_result("swiglu_backward dgate", compare_vecs(got_dg, ref_dg), 2e-2, 5e-3);
    check_result("swiglu_backward dup", compare_vecs(got_du, ref_du), 2e-2, 5e-3);

    // Finite-difference spot check
    const double h = 1e-5;
    std::vector<double> fd_dg(16), ana_dg(16);
    for (int k = 0; k < 16; ++k) {
        const int64_t idx = (k * 131) % n;
        auto f = [&](double gv) { return dy[idx] * (gv / (1.0 + std::exp(-gv))) * u[idx]; };
        fd_dg[k]  = (f(g[idx] + h) - f(g[idx] - h)) / (2.0 * h);
        ana_dg[k] = got_dg[idx];
    }
    check_result("swiglu finite-diff dgate", compare_vecs(ana_dg, fd_dg), 2e-2, 5e-3);

    // Merged [rows, 2*d_ff] layout
    std::vector<double> gu(static_cast<size_t>(rows) * 2 * d_ff);
    std::vector<double> ref_dgu(static_cast<size_t>(rows) * 2 * d_ff);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < d_ff; ++c) {
            gu[r * 2 * d_ff + c]        = g[r * d_ff + c];
            gu[r * 2 * d_ff + d_ff + c] = u[r * d_ff + c];
            ref_dgu[r * 2 * d_ff + c]        = ref_dg[r * d_ff + c];
            ref_dgu[r * 2 * d_ff + d_ff + c] = ref_du[r * d_ff + c];
        }
    }
    DeviceBuf<bf16> d_gu; d_gu.copy_from_host(f64_to_bf16_vec(gu));
    DeviceBuf<bf16> d_o2(n), d_dgu(gu.size());
    swiglu_fused_gate_up_forward(d_gu.ptr, d_o2.ptr, rows, d_ff);
    swiglu_fused_gate_up_backward(d_dy.ptr, d_gu.ptr, d_dgu.ptr, rows, d_ff);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    check_result("swiglu_fused_gate_up_fwd", compare_vecs(bf16_to_f64_vec(d_o2.copy_to_host()), ref_o), 2e-2, 5e-3);
    check_result("swiglu_fused_gate_up_bwd", compare_vecs(bf16_to_f64_vec(d_dgu.copy_to_host()), ref_dgu), 2e-2, 5e-3);
}

// ============================================================================
// 5. FlashAttention-2 (Forward & Backward, GQA, Causal/Non-Causal, Finite-Diff)
//    & Paged FlashDecoding (+ CUDA Graph capture & replay)
// ============================================================================
void cpu_attention_ref(
    const std::vector<double>& Q,
    const std::vector<double>& K,
    const std::vector<double>& V,
    const std::vector<double>& dO,
    std::vector<double>& O,
    std::vector<double>& LSE,
    std::vector<double>& dQ,
    std::vector<double>& dK,
    std::vector<double>& dV,
    int B, int T, int H, int Hkv, int D, double scale, bool is_causal) {
    O.assign(Q.size(), 0.0);
    LSE.assign(static_cast<size_t>(B) * H * T, 0.0);
    dQ.assign(Q.size(), 0.0);
    dK.assign(K.size(), 0.0);
    dV.assign(V.size(), 0.0);

    const int gqa = H / Hkv;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const int kh = h / gqa;
            std::vector<double> P(static_cast<size_t>(T) * T, 0.0);
            for (int i = 0; i < T; ++i) {
                const int j_end = is_causal ? (i + 1) : T;
                double m = -1e300;
                std::vector<double> s(j_end);
                for (int j = 0; j < j_end; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += Q[((b * T + i) * H + h) * D + d] * K[((b * T + j) * Hkv + kh) * D + d];
                    }
                    s[j] = dot * scale;
                    if (s[j] > m) m = s[j];
                }
                double sum = 0.0;
                for (int j = 0; j < j_end; ++j) {
                    P[i * T + j] = std::exp(s[j] - m);
                    sum += P[i * T + j];
                }
                LSE[(b * H + h) * T + i] = m + std::log(sum);
                for (int j = 0; j < j_end; ++j) P[i * T + j] /= sum;
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < j_end; ++j) {
                        acc += P[i * T + j] * V[((b * T + j) * Hkv + kh) * D + d];
                    }
                    O[((b * T + i) * H + h) * D + d] = acc;
                }
            }
            if (dO.empty()) continue;
            // Backward
            for (int i = 0; i < T; ++i) {
                const int j_end = is_causal ? (i + 1) : T;
                double Di = 0.0;
                for (int d = 0; d < D; ++d) {
                    Di += dO[((b * T + i) * H + h) * D + d] * O[((b * T + i) * H + h) * D + d];
                }
                for (int j = 0; j < j_end; ++j) {
                    double dP = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dP += dO[((b * T + i) * H + h) * D + d] * V[((b * T + j) * Hkv + kh) * D + d];
                    }
                    const double dS = P[i * T + j] * (dP - Di) * scale;
                    for (int d = 0; d < D; ++d) {
                        dV[((b * T + j) * Hkv + kh) * D + d] += P[i * T + j] * dO[((b * T + i) * H + h) * D + d];
                        dQ[((b * T + i) * H + h) * D + d]    += dS * K[((b * T + j) * Hkv + kh) * D + d];
                        dK[((b * T + j) * Hkv + kh) * D + d] += dS * Q[((b * T + i) * H + h) * D + d];
                    }
                }
            }
        }
    }
}

void test_flash_attn_case(std::mt19937& rng, int B, int T, int H, int Hkv, int D, bool is_causal, const char* tag) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    auto Q  = make_rand_bf16_grid(rng, static_cast<size_t>(B) * T * H * D, -0.5, 0.5);
    auto K  = make_rand_bf16_grid(rng, static_cast<size_t>(B) * T * Hkv * D, -0.5, 0.5);
    auto V  = make_rand_bf16_grid(rng, static_cast<size_t>(B) * T * Hkv * D, -0.5, 0.5);
    auto dO = make_rand_bf16_grid(rng, static_cast<size_t>(B) * T * H * D, -0.5, 0.5);

    DeviceBuf<bf16> d_Q;  d_Q.copy_from_host(f64_to_bf16_vec(Q));
    DeviceBuf<bf16> d_K;  d_K.copy_from_host(f64_to_bf16_vec(K));
    DeviceBuf<bf16> d_V;  d_V.copy_from_host(f64_to_bf16_vec(V));
    DeviceBuf<bf16> d_O(Q.size());
    DeviceBuf<float> d_LSE(static_cast<size_t>(B) * H * T);
    DeviceBuf<bf16> d_dO; d_dO.copy_from_host(f64_to_bf16_vec(dO));
    DeviceBuf<bf16> d_dQ(Q.size()), d_dK(K.size()), d_dV(V.size());
    DeviceBuf<float> d_ws(static_cast<size_t>(B) * H * T);

    flash_attn_forward(d_Q.ptr, d_K.ptr, d_V.ptr, d_O.ptr, d_LSE.ptr,
                       B, T, H, Hkv, D, static_cast<float>(scale), is_causal);
    flash_attn_backward(d_Q.ptr, d_K.ptr, d_V.ptr, d_O.ptr, d_dO.ptr, d_LSE.ptr,
                        d_dQ.ptr, d_dK.ptr, d_dV.ptr, d_ws.ptr,
                        B, T, H, Hkv, D, static_cast<float>(scale), is_causal);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ref_O, ref_LSE, ref_dQ, ref_dK, ref_dV;
    cpu_attention_ref(Q, K, V, dO, ref_O, ref_LSE, ref_dQ, ref_dK, ref_dV, B, T, H, Hkv, D, scale, is_causal);

    auto got_O   = bf16_to_f64_vec(d_O.copy_to_host());
    auto got_LSE_f32 = d_LSE.copy_to_host();
    std::vector<double> got_LSE(got_LSE_f32.begin(), got_LSE_f32.end());
    auto got_dQ  = bf16_to_f64_vec(d_dQ.copy_to_host());
    auto got_dK  = bf16_to_f64_vec(d_dK.copy_to_host());
    auto got_dV  = bf16_to_f64_vec(d_dV.copy_to_host());

    check_result((std::string("flash_attn_fwd O ") + tag).c_str(),   compare_vecs(got_O, ref_O),   2e-2, 1e-2);
    check_result((std::string("flash_attn_fwd LSE ") + tag).c_str(), compare_vecs(got_LSE, ref_LSE), 2e-2, 5e-3);
    check_result((std::string("flash_attn_bwd dQ ") + tag).c_str(),  compare_vecs(got_dQ, ref_dQ), 3e-2, 2e-2);
    check_result((std::string("flash_attn_bwd dK ") + tag).c_str(),  compare_vecs(got_dK, ref_dK), 3e-2, 2e-2);
    check_result((std::string("flash_attn_bwd dV ") + tag).c_str(),  compare_vecs(got_dV, ref_dV), 3e-2, 2e-2);

    // Finite-difference spot check on small case
    if (B == 1 && T <= 40 && D == 64) {
        auto eval_L = [&](const std::vector<double>& qv, const std::vector<double>& kv, const std::vector<double>& vv) {
            std::vector<double> o, l, dq, dk, dv, empty;
            cpu_attention_ref(qv, kv, vv, empty, o, l, dq, dk, dv, B, T, H, Hkv, D, scale, is_causal);
            double sum = 0.0;
            for (size_t i = 0; i < o.size(); ++i) sum += o[i] * dO[i];
            return sum;
        };
        const double h = 1e-5;
        std::vector<double> fd_q(8), ana_q(8), fd_k(8), ana_k(8), fd_v(8), ana_v(8);
        for (int s = 0; s < 8; ++s) {
            const size_t qi = (s * 997) % Q.size();
            const size_t ki = (s * 431) % K.size();
            auto qp = Q, qm = Q; qp[qi] += h; qm[qi] -= h;
            fd_q[s] = (eval_L(qp, K, V) - eval_L(qm, K, V)) / (2.0 * h);
            ana_q[s] = got_dQ[qi];

            auto kp = K, km = K; kp[ki] += h; km[ki] -= h;
            fd_k[s] = (eval_L(Q, kp, V) - eval_L(Q, km, V)) / (2.0 * h);
            ana_k[s] = got_dK[ki];

            auto vp = V, vm = V; vp[ki] += h; vm[ki] -= h;
            fd_v[s] = (eval_L(Q, K, vp) - eval_L(Q, K, vm)) / (2.0 * h);
            ana_v[s] = got_dV[ki];
        }
        check_result("flash_attn finite-diff dQ", compare_vecs(ana_q, fd_q), 3e-2, 2e-2);
        check_result("flash_attn finite-diff dK", compare_vecs(ana_k, fd_k), 3e-2, 2e-2);
        check_result("flash_attn finite-diff dV", compare_vecs(ana_v, fd_v), 3e-2, 2e-2);
    }
}

void test_flash_decoding_paged(std::mt19937& rng) {
    const int B = 4, H = 12, Hkv = 2, D = 64, block_size = 16;
    const std::vector<int32_t> seq_lens = {1, 17, 65, 113};
    const int max_blocks_per_seq = 10;
    const int num_blocks = B * max_blocks_per_seq + 8;
    const int num_splits = 4;
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));

    // Create shuffled physical block table
    std::vector<int32_t> perm(num_blocks);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    std::vector<int32_t> block_table(B * max_blocks_per_seq, 0);
    int next_blk = 0;
    for (int b = 0; b < B; ++b) {
        const int nb = (seq_lens[b] + block_size - 1) / block_size;
        for (int lb = 0; lb < nb; ++lb) {
            block_table[b * max_blocks_per_seq + lb] = perm[next_blk++];
        }
    }

    // Generate all K/V tokens and append via paged_kv_cache_append
    int total_kv_tokens = 0;
    for (int s : seq_lens) total_kv_tokens += s;

    auto K_flat = make_rand_bf16_grid(rng, static_cast<size_t>(total_kv_tokens) * Hkv * D, -0.5, 0.5);
    auto V_flat = make_rand_bf16_grid(rng, static_cast<size_t>(total_kv_tokens) * Hkv * D, -0.5, 0.5);
    auto Q_dec  = make_rand_bf16_grid(rng, static_cast<size_t>(B) * H * D, -0.5, 0.5);

    std::vector<int32_t> slot_mapping(total_kv_tokens);
    std::vector<int> seq_offsets(B);
    int cursor = 0;
    for (int b = 0; b < B; ++b) {
        seq_offsets[b] = cursor;
        for (int t = 0; t < seq_lens[b]; ++t) {
            const int lb = t / block_size;
            const int off = t % block_size;
            const int pb = block_table[b * max_blocks_per_seq + lb];
            slot_mapping[cursor++] = pb * block_size + off;
        }
    }

    const size_t cache_elems = static_cast<size_t>(num_blocks) * Hkv * block_size * D;
    DeviceBuf<bf16> d_k_cache(cache_elems); d_k_cache.zero();
    DeviceBuf<bf16> d_v_cache(cache_elems); d_v_cache.zero();
    DeviceBuf<bf16> d_k_new; d_k_new.copy_from_host(f64_to_bf16_vec(K_flat));
    DeviceBuf<bf16> d_v_new; d_v_new.copy_from_host(f64_to_bf16_vec(V_flat));
    DeviceBuf<int32_t> d_slots; d_slots.copy_from_host(slot_mapping);

    paged_kv_cache_append(d_k_new.ptr, d_v_new.ptr, d_k_cache.ptr, d_v_cache.ptr,
                          d_slots.ptr, total_kv_tokens, Hkv, D, block_size);

    DeviceBuf<bf16> d_q; d_q.copy_from_host(f64_to_bf16_vec(Q_dec));
    DeviceBuf<int32_t> d_bt; d_bt.copy_from_host(block_table);
    DeviceBuf<int32_t> d_sl; d_sl.copy_from_host(seq_lens);
    DeviceBuf<bf16> d_out(static_cast<size_t>(B) * H * D);
    const size_t ws_bytes = flash_decoding_workspace_bytes(B, H, D, num_splits);
    DeviceBuf<uint8_t> d_ws(ws_bytes);

    // Test direct execution AND CUDA Graph capture/replay!
    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    FLINT_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    flash_decoding_paged(d_q.ptr, d_k_cache.ptr, d_v_cache.ptr, d_bt.ptr, d_sl.ptr,
                         d_out.ptr, d_ws.ptr, B, H, Hkv, D, block_size, max_blocks_per_seq,
                         num_splits, static_cast<float>(scale), stream);
    FLINT_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    FLINT_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    FLINT_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));

    // CPU FP64 reference
    std::vector<double> ref_out(static_cast<size_t>(B) * H * D, 0.0);
    const int gqa = H / Hkv;
    for (int b = 0; b < B; ++b) {
        const int S = seq_lens[b];
        const int base_t = seq_offsets[b];
        for (int h = 0; h < H; ++h) {
            const int kh = h / gqa;
            std::vector<double> s(S);
            double m = -1e300;
            for (int t = 0; t < S; ++t) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += Q_dec[(b * H + h) * D + d] * K_flat[((base_t + t) * Hkv + kh) * D + d];
                }
                s[t] = dot * scale;
                if (s[t] > m) m = s[t];
            }
            double sum = 0.0;
            for (int t = 0; t < S; ++t) { s[t] = std::exp(s[t] - m); sum += s[t]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int t = 0; t < S; ++t) {
                    acc += (s[t] / sum) * V_flat[((base_t + t) * Hkv + kh) * D + d];
                }
                ref_out[(b * H + h) * D + d] = acc;
            }
        }
    }

    check_result("flash_decoding_paged (CUDA Graph)", compare_vecs(bf16_to_f64_vec(d_out.copy_to_host()), ref_out), 2e-2, 1e-2);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
}

void test_attention_suite(std::mt19937& rng) {
    std::printf("\n[5] FlashAttention-2 (WMMA Fwd/Bwd + GQA) & Paged FlashDecoding\n");
    test_flash_attn_case(rng, 1, 37, 6, 2, 64, true,  "(D=64 causal T=37)");
    test_flash_attn_case(rng, 2, 70, 12, 2, 64, false, "(D=64 non-causal T=70)");
    test_flash_attn_case(rng, 1, 40, 4, 2, 128, true, "(D=128 causal T=40)");
    test_flash_attn_case(rng, 1, 25, 4, 2, 48, true,  "(generic D=48 causal)");
    test_flash_decoding_paged(rng);
}

// ============================================================================
// 6. Fused Chunked Cross-Entropy (ignore_index, in-place, token_grad_scales, FD)
// ============================================================================
void test_cross_entropy(std::mt19937& rng) {
    std::printf("\n[6] Fused Chunked Cross-Entropy (ignore_index + in-place + DPO scales)\n");
    const int N = 16, V = 512;
    auto logits = make_rand_bf16_grid(rng, static_cast<size_t>(N) * V, -3.0, 3.0);
    std::uniform_int_distribution<int32_t> td(0, V - 1);
    std::vector<int32_t> targets(N);
    std::vector<float> tok_scales(N);
    for (int i = 0; i < N; ++i) {
        targets[i] = (i % 4 == 0) ? special_tokens::IGNORE_INDEX : td(rng);
        tok_scales[i] = (i % 2 == 0) ? 0.5f : -0.75f; // test signed per-token DPO grad scales
    }

    DeviceBuf<bf16> d_logits;  d_logits.copy_from_host(f64_to_bf16_vec(logits));
    DeviceBuf<int32_t> d_tgt;  d_tgt.copy_from_host(targets);
    DeviceBuf<bf16> d_dlogits(static_cast<size_t>(N) * V);
    DeviceBuf<float> d_tloss(N), d_lsum(1), d_tscales;
    d_tscales.copy_from_host(tok_scales);
    DeviceBuf<int32_t> d_vcnt(1);

    const float grad_scale = 2.0f;
    fused_cross_entropy_fwd_bwd(
        d_logits.ptr, d_tgt.ptr, d_dlogits.ptr, d_tloss.ptr, d_lsum.ptr, d_vcnt.ptr,
        N, V, special_tokens::IGNORE_INDEX, grad_scale, true, nullptr, d_tscales.ptr);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    // Reference FP64
    int ref_valid = 0;
    for (int i = 0; i < N; ++i) if (targets[i] != special_tokens::IGNORE_INDEX) ++ref_valid;

    std::vector<double> ref_tloss(N, 0.0);
    std::vector<double> ref_dlogits(static_cast<size_t>(N) * V, 0.0);
    double ref_lsum = 0.0;
    for (int i = 0; i < N; ++i) {
        if (targets[i] == special_tokens::IGNORE_INDEX) continue;
        double m = -1e300;
        for (int v = 0; v < V; ++v) m = std::max(m, logits[i * V + v]);
        double s = 0.0;
        for (int v = 0; v < V; ++v) s += std::exp(logits[i * V + v] - m);
        const double lse = m + std::log(s);
        const double nll = lse - logits[i * V + targets[i]];
        ref_tloss[i] = nll;
        ref_lsum += nll;
        const double eff = static_cast<double>(grad_scale) / ref_valid * tok_scales[i];
        for (int v = 0; v < V; ++v) {
            const double p = std::exp(logits[i * V + v] - lse);
            ref_dlogits[i * V + v] = (p - (v == targets[i] ? 1.0 : 0.0)) * eff;
        }
    }

    auto got_tloss_f32 = d_tloss.copy_to_host();
    std::vector<double> got_tloss(got_tloss_f32.begin(), got_tloss_f32.end());
    auto got_dlogits = bf16_to_f64_vec(d_dlogits.copy_to_host());
    const float got_lsum = d_lsum.copy_to_host()[0];
    const int32_t got_vcnt = d_vcnt.copy_to_host()[0];

    check_cond("cross_entropy valid_count", got_vcnt == ref_valid,
               (std::to_string(got_vcnt) + " == " + std::to_string(ref_valid)).c_str());
    check_result("cross_entropy loss_sum", compare_vecs({got_lsum}, {ref_lsum}), 1e-3, 1e-4);
    check_result("cross_entropy token_losses", compare_vecs(got_tloss, ref_tloss), 1e-3, 1e-4);
    check_result("cross_entropy dlogits (mask+DPO)", compare_vecs(got_dlogits, ref_dlogits), 1e-2, 5e-3);

    // Test in-place mode (dlogits == logits)
    fused_cross_entropy_fwd_bwd(
        d_logits.ptr, d_tgt.ptr, d_logits.ptr, d_tloss.ptr, d_lsum.ptr, d_vcnt.ptr,
        N, V, special_tokens::IGNORE_INDEX, grad_scale, true, nullptr, d_tscales.ptr);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    check_result("cross_entropy in-place dlogits==logits",
                 compare_vecs(bf16_to_f64_vec(d_logits.copy_to_host()), ref_dlogits), 1e-2, 5e-3);

    // Finite-difference check on logits
    auto eval_L = [&](const std::vector<double>& lg) {
        double total = 0.0;
        for (int i = 0; i < N; ++i) {
            if (targets[i] == special_tokens::IGNORE_INDEX) continue;
            double m = -1e300;
            for (int v = 0; v < V; ++v) m = std::max(m, lg[i * V + v]);
            double s = 0.0;
            for (int v = 0; v < V; ++v) s += std::exp(lg[i * V + v] - m);
            const double nll = (m + std::log(s)) - lg[i * V + targets[i]];
            total += nll * (static_cast<double>(grad_scale) / ref_valid * tok_scales[i]);
        }
        return total;
    };
    const double h = 1e-5;
    std::vector<double> fd(12), ana(12);
    for (int k = 0; k < 12; ++k) {
        const int r = (k % (N - 1)) + 1;
        const int c = (k == 0) ? targets[1] : ((k * 73) % V);
        const int idx = r * V + c;
        auto lp = logits, lm = logits; lp[idx] += h; lm[idx] -= h;
        fd[k]  = (eval_L(lp) - eval_L(lm)) / (2.0 * h);
        ana[k] = got_dlogits[idx];
    }
    check_result("cross_entropy finite-diff dlogits", compare_vecs(ana, fd), 1e-2, 5e-3);
}

// ============================================================================
// 7. GEMM (cuBLASLt vs Handcrafted WMMA, all 4 trans modes, BF16 & FP32 out)
// ============================================================================
void test_gemm_suite(std::mt19937& rng) {
    std::printf("\n[7] GEMM (cuBLASLt & Handcrafted WMMA, all layouts, BF16/FP32 out)\n");
    DeviceBuf<uint8_t> ws(32ULL * 1024 * 1024);
    GemmContext* ctx = gemm_context_create(ws.ptr, ws.count);

    // Non-multiple of 128 dimensions to exercise edge guards!
    const int M = 137, N = 195, K = 83;
    const float alpha = 1.25f, beta = 0.5f;

    const char* trans_names[4] = {"NN", "NT", "TN", "TT"};
    for (int mode = 0; mode < 4; ++mode) {
        const bool ta = (mode & 2) != 0;
        const bool tb = (mode & 1) != 0;
        const int a_rows = ta ? K : M, a_cols = ta ? M : K;
        const int b_rows = tb ? N : K, b_cols = tb ? K : N;

        auto A = make_rand_bf16_grid(rng, static_cast<size_t>(a_rows) * a_cols, -0.5, 0.5);
        auto B = make_rand_bf16_grid(rng, static_cast<size_t>(b_rows) * b_cols, -0.5, 0.5);
        auto C0 = make_rand_bf16_grid(rng, static_cast<size_t>(M) * N, -0.5, 0.5);

        std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double av = ta ? A[k * M + i] : A[i * K + k];
                    const double bv = tb ? B[j * K + k] : B[k * N + j];
                    acc += av * bv;
                }
                ref[i * N + j] = alpha * acc + beta * C0[i * N + j];
            }
        }

        DeviceBuf<bf16> d_A; d_A.copy_from_host(f64_to_bf16_vec(A));
        DeviceBuf<bf16> d_B; d_B.copy_from_host(f64_to_bf16_vec(B));
        DeviceBuf<bf16> d_C_lt;   d_C_lt.copy_from_host(f64_to_bf16_vec(C0));
        DeviceBuf<bf16> d_C_wmma; d_C_wmma.copy_from_host(f64_to_bf16_vec(C0));

        gemm_bf16(ctx, ta, tb, M, N, K, alpha, d_A.ptr, a_cols, d_B.ptr, b_cols, beta, d_C_lt.ptr, N,
                  nullptr, GemmBackend::CublasLt);
        gemm_bf16(ctx, ta, tb, M, N, K, alpha, d_A.ptr, a_cols, d_B.ptr, b_cols, beta, d_C_wmma.ptr, N,
                  nullptr, GemmBackend::HandcraftedWmma);

        std::vector<float> C0_f32(C0.begin(), C0.end());
        DeviceBuf<float> d_Cf_lt;   d_Cf_lt.copy_from_host(C0_f32);
        DeviceBuf<float> d_Cf_wmma; d_Cf_wmma.copy_from_host(C0_f32);

        gemm_bf16_fp32_out(ctx, ta, tb, M, N, K, alpha, d_A.ptr, a_cols, d_B.ptr, b_cols, beta, d_Cf_lt.ptr, N,
                           nullptr, GemmBackend::CublasLt);
        gemm_bf16_fp32_out(ctx, ta, tb, M, N, K, alpha, d_A.ptr, a_cols, d_B.ptr, b_cols, beta, d_Cf_wmma.ptr, N,
                           nullptr, GemmBackend::HandcraftedWmma);
        FLINT_CUDA_CHECK(cudaDeviceSynchronize());

        auto cf_lt = d_Cf_lt.copy_to_host();
        auto cf_wm = d_Cf_wmma.copy_to_host();
        std::vector<double> cf_lt_d(cf_lt.begin(), cf_lt.end());
        std::vector<double> cf_wm_d(cf_wm.begin(), cf_wm.end());

        check_result((std::string("gemm_bf16 CublasLt ") + trans_names[mode]).c_str(),
                     compare_vecs(bf16_to_f64_vec(d_C_lt.copy_to_host()), ref), 5e-2, 1e-2);
        check_result((std::string("gemm_bf16 WMMA ") + trans_names[mode]).c_str(),
                     compare_vecs(bf16_to_f64_vec(d_C_wmma.copy_to_host()), ref), 5e-2, 1e-2);
        check_result((std::string("gemm_fp32out CublasLt ") + trans_names[mode]).c_str(),
                     compare_vecs(cf_lt_d, ref), 1e-3, 1e-4);
        check_result((std::string("gemm_fp32out WMMA ") + trans_names[mode]).c_str(),
                     compare_vecs(cf_wm_d, ref), 1e-3, 1e-4);
    }

    // Also test aligned K%32==0 fast async-pipeline NT path (M=260, N=390, K=128)
    {
        const int Ma = 260, Na = 390, Ka = 128;
        auto A = make_rand_bf16_grid(rng, static_cast<size_t>(Ma) * Ka, -0.5, 0.5);
        auto B = make_rand_bf16_grid(rng, static_cast<size_t>(Na) * Ka, -0.5, 0.5);
        std::vector<double> ref(static_cast<size_t>(Ma) * Na, 0.0);
        for (int i = 0; i < Ma; ++i)
            for (int j = 0; j < Na; ++j) {
                double acc = 0.0;
                for (int k = 0; k < Ka; ++k) acc += A[i * Ka + k] * B[j * Ka + k];
                ref[i * Na + j] = acc;
            }
        DeviceBuf<bf16> d_A; d_A.copy_from_host(f64_to_bf16_vec(A));
        DeviceBuf<bf16> d_B; d_B.copy_from_host(f64_to_bf16_vec(B));
        DeviceBuf<bf16> d_C(static_cast<size_t>(Ma) * Na);
        DeviceBuf<float> d_Cf(static_cast<size_t>(Ma) * Na);
        gemm_bf16(ctx, false, true, Ma, Na, Ka, 1.0f, d_A.ptr, Ka, d_B.ptr, Ka, 0.0f, d_C.ptr, Na,
                  nullptr, GemmBackend::HandcraftedWmma);
        gemm_bf16_fp32_out(ctx, false, true, Ma, Na, Ka, 1.0f, d_A.ptr, Ka, d_B.ptr, Ka, 0.0f, d_Cf.ptr, Na,
                           nullptr, GemmBackend::HandcraftedWmma);
        FLINT_CUDA_CHECK(cudaDeviceSynchronize());
        auto cf = d_Cf.copy_to_host();
        check_result("gemm_bf16 WMMA NT (cp.async fast)", compare_vecs(bf16_to_f64_vec(d_C.copy_to_host()), ref), 5e-2, 1e-2);
        check_result("gemm_fp32 WMMA NT (cp.async fast)", compare_vecs(std::vector<double>(cf.begin(), cf.end()), ref), 1e-3, 1e-4);
    }
    gemm_context_destroy(ctx);
}

// ============================================================================
// 8. Decode GEMV & Quantization (BF16, INT8 Per-Channel, W4A16 Sym & Asym)
// ============================================================================
void test_gemv_and_quant(std::mt19937& rng) {
    std::printf("\n[8] Decode GEMV & Quantization (BF16 / INT8 / W4A16 Group-128)\n");
    const int N = 512, K = 896, group_size = 128;
    auto W = make_rand_bf16_grid(rng, static_cast<size_t>(N) * K, -0.5, 0.5);
    DeviceBuf<bf16> d_W; d_W.copy_from_host(f64_to_bf16_vec(W));

    // Quantize INT8
    DeviceBuf<int8_t> d_Wq(static_cast<size_t>(N) * K);
    DeviceBuf<float>  d_sc8(N);
    quantize_bf16_to_int8(d_W.ptr, d_Wq.ptr, d_sc8.ptr, N, K);

    // Quantize W4A16 symmetric & asymmetric
    const int num_groups = K / group_size;
    DeviceBuf<uint32_t> d_W4_sym(static_cast<size_t>(N) * (K / 8));
    DeviceBuf<bf16>     d_sc4_sym(static_cast<size_t>(N) * num_groups);
    quantize_bf16_to_w4a16(d_W.ptr, d_W4_sym.ptr, d_sc4_sym.ptr, nullptr, N, K, group_size);

    DeviceBuf<uint32_t> d_W4_asym(static_cast<size_t>(N) * (K / 8));
    DeviceBuf<bf16>     d_sc4_asym(static_cast<size_t>(N) * num_groups);
    DeviceBuf<bf16>     d_zp4_asym(static_cast<size_t>(N) * num_groups);
    quantize_bf16_to_w4a16(d_W.ptr, d_W4_asym.ptr, d_sc4_asym.ptr, d_zp4_asym.ptr, N, K, group_size);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    // Reconstruct quantized weights on CPU for exact GEMV verification
    auto h_Wq = d_Wq.copy_to_host();
    auto h_sc8 = d_sc8.copy_to_host();
    auto h_W4s = d_W4_sym.copy_to_host();
    auto h_sc4s = d_sc4_sym.copy_to_host();
    auto h_W4a = d_W4_asym.copy_to_host();
    auto h_sc4a = d_sc4_asym.copy_to_host();
    auto h_zp4a = d_zp4_asym.copy_to_host();

    std::vector<double> W8_deq(W.size()), W4s_deq(W.size()), W4a_deq(W.size());
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            W8_deq[n * K + k] = static_cast<double>(h_Wq[n * K + k]) * static_cast<double>(h_sc8[n]);
            const int g = k / group_size;
            const uint32_t ws = h_W4s[n * (K / 8) + (k / 8)];
            const uint32_t qs = (ws >> ((k & 7) * 4)) & 0xFU;
            W4s_deq[n * K + k] = (static_cast<double>(qs) - 8.0) * static_cast<double>(bf16_to_float(h_sc4s[n * num_groups + g]));

            const uint32_t wa = h_W4a[n * (K / 8) + (k / 8)];
            const uint32_t qa = (wa >> ((k & 7) * 4)) & 0xFU;
            W4a_deq[n * K + k] = (static_cast<double>(qa) - static_cast<double>(bf16_to_float(h_zp4a[n * num_groups + g]))) *
                                 static_cast<double>(bf16_to_float(h_sc4a[n * num_groups + g]));
        }
    }
    check_result("quantize INT8 reconstruction", compare_vecs(W8_deq, W), 1e-2, 1e-2);
    check_result("quantize W4A16-sym reconstruction", compare_vecs(W4s_deq, W), 0.12, 0.12);
    check_result("quantize W4A16-asym reconstruction", compare_vecs(W4a_deq, W), 0.10, 0.10);

    // Test M = 1 and M = 5 (multi-batch decode!)
    for (int M : {1, 5}) {
        auto x = make_rand_bf16_grid(rng, static_cast<size_t>(M) * K, -1.0, 1.0);
        DeviceBuf<bf16> d_x; d_x.copy_from_host(f64_to_bf16_vec(x));
        DeviceBuf<bf16> d_y16(M * N), d_y8(M * N), d_y4s(M * N), d_y4a(M * N);

        gemv_bf16(d_x.ptr, d_W.ptr, d_y16.ptr, M, N, K);
        gemv_int8_per_channel(d_x.ptr, d_Wq.ptr, d_sc8.ptr, d_y8.ptr, M, N, K);
        gemv_w4a16_groupwise(d_x.ptr, d_W4_sym.ptr, d_sc4_sym.ptr, nullptr, d_y4s.ptr, M, N, K, group_size);
        gemv_w4a16_groupwise(d_x.ptr, d_W4_asym.ptr, d_sc4_asym.ptr, d_zp4_asym.ptr, d_y4a.ptr, M, N, K, group_size);
        FLINT_CUDA_CHECK(cudaDeviceSynchronize());

        auto matmul_ref = [&](const std::vector<double>& Wref) {
            std::vector<double> y(M * N, 0.0);
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += x[m * K + k] * Wref[n * K + k];
                    y[m * N + n] = acc;
                }
            return y;
        };
        const std::string tag = " (M=" + std::to_string(M) + ")";
        check_result(("gemv_bf16" + tag).c_str(), compare_vecs(bf16_to_f64_vec(d_y16.copy_to_host()), matmul_ref(W)), 5e-2, 1e-2);
        check_result(("gemv_int8_per_channel" + tag).c_str(), compare_vecs(bf16_to_f64_vec(d_y8.copy_to_host()), matmul_ref(W8_deq)), 5e-2, 1e-2);
        check_result(("gemv_w4a16 sym" + tag).c_str(), compare_vecs(bf16_to_f64_vec(d_y4s.copy_to_host()), matmul_ref(W4s_deq)), 5e-2, 1e-2);
        check_result(("gemv_w4a16 asym" + tag).c_str(), compare_vecs(bf16_to_f64_vec(d_y4a.copy_to_host()), matmul_ref(W4a_deq)), 5e-2, 1e-2);
    }
}

// ============================================================================
// 9. Fused AdamW Optimizer + Global Grad Norm Clip (FP32 & BF16 grad overloads)
// ============================================================================
void test_adamw(std::mt19937& rng) {
    std::printf("\n[9] Fused AdamW + Global Grad Norm Clip\n");
    const int64_t N = 4096 + 7; // intentionally test both vec4 and tail/unaligned
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<float> p_f32(N), g_f32(N), m_buf(N, 0.0f), v_buf(N, 0.0f);
    for (int64_t i = 0; i < N; ++i) {
        p_f32[i] = static_cast<float>(dist(rng));
        g_f32[i] = static_cast<float>(dist(rng) * 3.0); // large norm to trigger clip
    }
    std::vector<double> ref_p(p_f32.begin(), p_f32.end());
    std::vector<double> ref_m(N, 0.0), ref_v(N, 0.0);

    DeviceBuf<float> d_p32; d_p32.copy_from_host(p_f32);
    DeviceBuf<bf16>  d_p16(N);
    DeviceBuf<float> d_g32; d_g32.copy_from_host(g_f32);
    DeviceBuf<float> d_m(N); d_m.zero();
    DeviceBuf<float> d_v(N); d_v.zero();
    DeviceBuf<float> d_norm_sq(1);

    const float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f, wd = 0.1f, max_norm = 1.0f;

    for (int step = 1; step <= 3; ++step) {
        d_norm_sq.zero();
        grad_norm_sq_accumulate(d_g32.ptr, N, d_norm_sq.ptr);
        adamw_step_fused(d_p16.ptr, d_p32.ptr, d_g32.ptr, d_m.ptr, d_v.ptr,
                         N, lr, beta1, beta2, eps, wd, step, d_norm_sq.ptr, max_norm);

        // CPU FP64 reference
        double nsq = 0.0;
        for (int64_t i = 0; i < N; ++i) nsq += static_cast<double>(g_f32[i]) * g_f32[i];
        const double norm = std::sqrt(nsq);
        const double clip = (norm > max_norm) ? (max_norm / (norm + 1e-6)) : 1.0;
        const double bc1 = 1.0 - std::pow(beta1, step);
        const double bc2 = 1.0 - std::pow(beta2, step);
        for (int64_t i = 0; i < N; ++i) {
            const double gc = g_f32[i] * clip;
            ref_p[i] *= (1.0 - lr * wd);
            ref_m[i] = beta1 * ref_m[i] + (1.0 - beta1) * gc;
            ref_v[i] = beta2 * ref_v[i] + (1.0 - beta2) * gc * gc;
            ref_p[i] -= (lr / bc1) * ref_m[i] / (std::sqrt(ref_v[i] / bc2) + eps);
        }
    }
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());

    auto got_p32 = d_p32.copy_to_host();
    std::vector<double> got_p32_d(got_p32.begin(), got_p32.end());
    check_result("adamw_step_fused FP32 master (3 steps)", compare_vecs(got_p32_d, ref_p), 1e-5, 1e-5);
    check_result("adamw_step_fused BF16 shadow", compare_vecs(bf16_to_f64_vec(d_p16.copy_to_host()), ref_p), 2e-2, 5e-3);

    // Also test BF16 grad overload + grad_norm_sq_accumulate(bf16)
    auto g_bf16 = f64_to_bf16_vec(std::vector<double>(g_f32.begin(), g_f32.end()));
    DeviceBuf<bf16> d_g16; d_g16.copy_from_host(g_bf16);
    d_norm_sq.zero();
    grad_norm_sq_accumulate(d_g16.ptr, N, d_norm_sq.ptr);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    double ref_nsq16 = 0.0;
    for (auto v : g_bf16) { const double f = bf16_to_float(v); ref_nsq16 += f * f; }
    check_result("grad_norm_sq_accumulate BF16", compare_vecs({d_norm_sq.copy_to_host()[0]}, {ref_nsq16}), 1.0, 1e-4);
}

// ============================================================================
// 10. Repetition Penalty & Top-K / Top-P / Min-P Sampling
// ============================================================================
void test_sampling(std::mt19937& rng) {
    std::printf("\n[10] Repetition Penalty & Top-K/Top-P/Min-P Sampling\n");
    const int V = 1024;
    std::vector<double> lg(V, -5.0);
    lg[10] = 4.0;
    lg[20] = -2.0;
    lg[30] = 6.0;
    lg[40] = 5.5;
    lg[50] = 5.0;
    lg = round_to_bf16_f64(lg);

    // History has duplicates (10 appears 3x, 20 appears 2x) -> must apply penalty ONLY ONCE!
    std::vector<int32_t> hist = {10, 20, 10, 10, 20};
    DeviceBuf<bf16> d_lg; d_lg.copy_from_host(f64_to_bf16_vec(lg));
    DeviceBuf<int32_t> d_hist; d_hist.copy_from_host(hist);

    apply_repetition_penalty(d_lg.ptr, d_hist.ptr, static_cast<int>(hist.size()), V, 2.0f);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    auto got_lg = bf16_to_f64_vec(d_lg.copy_to_host());
    const bool pen_ok = (std::abs(got_lg[10] - 2.0) < 0.05) &&
                        (std::abs(got_lg[20] - (-4.0)) < 0.05) &&
                        (std::abs(got_lg[30] - 6.0) < 0.05);
    check_cond("apply_repetition_penalty (dedup race-free)", pen_ok);

    // Greedy argmax test (batch=4)
    const int B = 4;
    std::vector<bf16> batch_lg(static_cast<size_t>(B) * V);
    std::vector<int32_t> expected_argmax = {30, 101, 512, 999};
    for (int b = 0; b < B; ++b) {
        for (int v = 0; v < V; ++v) batch_lg[b * V + v] = float_to_bf16(-3.0f);
        batch_lg[b * V + expected_argmax[b]] = float_to_bf16(8.0f);
        batch_lg[b * V + ((expected_argmax[b] + 1) % V)] = float_to_bf16(7.0f);
        batch_lg[b * V + ((expected_argmax[b] + 2) % V)] = float_to_bf16(6.5f);
    }
    DeviceBuf<bf16> d_blg; d_blg.copy_from_host(batch_lg);
    DeviceBuf<int32_t> d_out(B);
    DeviceBuf<uint64_t> d_rng; d_rng.copy_from_host({11ULL, 22ULL, 33ULL, 44ULL});

    sample_top_k_top_p_min_p(d_blg.ptr, d_out.ptr, d_rng.ptr, B, V, 0.0f, 40, 0.9f, 0.05f);
    FLINT_CUDA_CHECK(cudaDeviceSynchronize());
    auto got_argmax = d_out.copy_to_host();
    check_cond("sample_top_k_top_p_min_p greedy argmax", got_argmax == expected_argmax);

    // Stochastic sampling constraint test: only top-3 tokens can ever be sampled when top_k=3
    bool all_in_top3 = true;
    for (int iter = 0; iter < 16; ++iter) {
        sample_top_k_top_p_min_p(d_blg.ptr, d_out.ptr, d_rng.ptr, B, V, 1.0f, 3, 0.95f, 0.05f);
        FLINT_CUDA_CHECK(cudaDeviceSynchronize());
        auto tok = d_out.copy_to_host();
        for (int b = 0; b < B; ++b) {
            const int e0 = expected_argmax[b];
            const int e1 = (e0 + 1) % V;
            const int e2 = (e0 + 2) % V;
            if (tok[b] != e0 && tok[b] != e1 && tok[b] != e2) {
                all_in_top3 = false;
            }
        }
    }
    check_cond("sample_top_k_top_p_min_p top_k=3 support", all_in_top3);
    (void)rng;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    FLINT_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("====================================================================\n");
    std::printf("FlintLM CUDA Kernel Verification Suite\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("====================================================================\n");

    std::mt19937 rng(20260401);
    test_embedding(rng);
    test_fused_residual_rmsnorm(rng);
    test_rope(rng);
    test_swiglu(rng);
    test_attention_suite(rng);
    test_cross_entropy(rng);
    test_gemm_suite(rng);
    test_gemv_and_quant(rng);
    test_adamw(rng);
    test_sampling(rng);

    std::printf("\n====================================================================\n");
    std::printf("Summary: %d PASSED, %d FAILED\n", g_passed, g_failed);
    std::printf("====================================================================\n");
    return (g_failed == 0) ? 0 : 1;
}
