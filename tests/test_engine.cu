#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/types.hpp"
#include "../src/align/chat_data.hpp"
#include "../src/align/distill_utils.hpp"
#include "../src/infer/engine.hpp"
#include "../src/model/memory_arena.hpp"
#include "../src/model/transformer.hpp"
#include "../src/tokenizer/bpe.hpp"
#include "../src/train/dataloader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace flint;

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg)                                                       \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                           \
            return;                                                                 \
        }                                                                           \
    } while (0)

ModelConfig make_tiny_config() {
    ModelConfig c;
    c.name           = "flint-tiny-test";
    c.vocab_size     = 512;
    c.d_model        = 256;
    c.n_layers       = 2;
    c.n_heads        = 4;
    c.n_kv_heads     = 2;
    c.head_dim       = 64;
    c.d_ff           = 512;
    c.max_seq_len    = 128;
    c.rope_theta     = 10000.0f;
    c.rms_norm_eps   = 1e-5f;
    c.use_qk_norm    = true;
    c.tie_embeddings = true;
    return c;
}

void test_memory_arena_and_budget() {
    std::printf("[TEST 1] MemoryArena static allocation & hard VRAM budget guard...\n");
    NvmlGuard guard;
    VramGuardConfig vcfg;
    vcfg.max_vram_mb = 64; // Tiny 64 MiB cap for testing rejection
    (void)guard.init(vcfg);

    MemoryArena arena;
    Status over = arena.init(128ULL * MiB, &guard);
    CHECK_TRUE(!over.ok() && over.code == StatusCode::VRAM_BUDGET_EXCEEDED,
               "Expected VRAM_BUDGET_EXCEEDED when requesting > 64 MiB");

    Status ok = arena.init(16ULL * MiB, &guard);
    CHECK_TRUE(ok.ok(), "Expected 16 MiB arena init to succeed");

    void *p1 = nullptr, *p2 = nullptr;
    CHECK_TRUE(arena.allocate("w", VramCategory::WeightsBF16, 1000, &p1).ok(), "alloc p1");
    CHECK_TRUE((reinterpret_cast<uintptr_t>(p1) % TENSOR_ALIGNMENT) == 0, "p1 256B aligned");
    const u64 mark = arena.mark();
    CHECK_TRUE(arena.allocate("scratch", VramCategory::Workspace, 4ULL * MiB, &p2).ok(), "alloc scratch");
    arena.reset_to(mark);
    CHECK_TRUE(arena.used_bytes() == mark, "reset_to restores exact offset");

    // Exhaust arena -> must reject cleanly without cudaMalloc
    void* p3 = nullptr;
    Status ex = arena.allocate("too_big", VramCategory::Activations, 20ULL * MiB, &p3);
    CHECK_TRUE(!ex.ok() && ex.code == StatusCode::VRAM_BUDGET_EXCEEDED, "Expected arena overflow rejection");

    // Also verify Flint-320M static training plan fits well inside 14 GiB safe budget
    VramAllocationBreakdown b320{};
    const u64 bytes_320m = FlintModel::plan_vram_bytes(
        ModelConfig::flint_320m(), 4, 2048, true, true, false, 1024, 64ULL * MiB, &b320);
    std::printf("  Flint-320M planned training VRAM (B=4, T=2048): %.2f GiB (weights=%.2f, master=%.2f, grads=%.2f, opt=%.2f, act=%.2f)\n",
                static_cast<double>(bytes_320m) / static_cast<double>(GiB),
                static_cast<double>(b320.weights_bf16_bytes) / static_cast<double>(GiB),
                static_cast<double>(b320.master_fp32_bytes) / static_cast<double>(GiB),
                static_cast<double>(b320.grads_fp32_bytes) / static_cast<double>(GiB),
                static_cast<double>(b320.optimizer_mv_bytes) / static_cast<double>(GiB),
                static_cast<double>(b320.activations_bytes) / static_cast<double>(GiB));
    CHECK_TRUE(bytes_320m < DEFAULT_VRAM_BUDGET_BYTES, "Flint-320M B=4 T=2048 must fit < 14 GiB");

    arena.release();
    std::printf("[PASS 1] MemoryArena & 320M static VRAM planning verified.\n");
}

void test_model_overfit_ckpt_and_infer_parity() {
    std::printf("[TEST 2] Tiny Transformer overfit, .flint/.fckpt roundtrip, and Train vs Infer logits parity...\n");
    const ModelConfig cfg = make_tiny_config();
    NvmlGuard guard;
    VramGuardConfig vcfg;
    vcfg.max_vram_mb = 4096;
    (void)guard.init(vcfg);

    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    FlintModel model;
    Status st = model.init(cfg, 2, 64, true, true, true, &guard, 64);
    CHECK_TRUE(st.ok(), ("FlintModel::init failed: " + st.message).c_str());
    st = model.init_weights_random(12345, stream);
    CHECK_TRUE(st.ok(), "init_weights_random");

    // Create repeating synthetic token sequence to verify end-to-end training & gradient descent
    const u32 B = 2, T = 64;
    std::vector<i32> h_in(B * T), h_tg(B * T);
    for (u32 b = 0; b < B; ++b) {
        for (u32 t = 0; t < T; ++t) {
            h_in[b * T + t] = static_cast<i32>((t + b * 7) % 64 + 16);
            h_tg[b * T + t] = static_cast<i32>((t + 1 + b * 7) % 64 + 16);
        }
    }

    i32 *d_in = nullptr, *d_tg = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&d_in, B * T * sizeof(i32)));
    FLINT_CUDA_CHECK(cudaMalloc(&d_tg, B * T * sizeof(i32)));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), B * T * sizeof(i32), cudaMemcpyHostToDevice, stream));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), B * T * sizeof(i32), cudaMemcpyHostToDevice, stream));

    float initial_loss = 0.0f, final_loss = 0.0f;
    for (u32 step = 1; step <= 35; ++step) {
        model.zero_grads(stream);
        float lsum = 0.0f; i32 valid = 0;
        model.forward_backward(d_in, d_tg, B, T, 1.0f / static_cast<float>(B * T), true,
                               &lsum, &valid, nullptr, nullptr, nullptr, stream);
        const float loss = lsum / static_cast<float>(valid);
        CHECK_TRUE(std::isfinite(loss), "Training loss must be finite");
        if (step == 1) initial_loss = loss;
        final_loss = loss;
        float gnorm = 0.0f;
        model.optimizer_step(3e-3f, 0.9f, 0.95f, 1e-8f, 0.01f, 1.0f, step, &gnorm, stream);
        CHECK_TRUE(std::isfinite(gnorm) && gnorm > 0.0f, "Grad norm must be finite and positive");
    }
    std::printf("  Overfit 35 steps: loss %.4f -> %.4f\n", initial_loss, final_loss);
    CHECK_TRUE(final_loss < initial_loss * 0.25f && final_loss < 1.0f, "Model failed to converge on overfit batch");

    // Save .flint and .fckpt to scratch temp dir
    const std::string tmp_dir = "/tmp/flint_test_engine";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string flint_path = tmp_dir + "/tiny_bf16.flint";
    const std::string ckpt_path  = tmp_dir + "/tiny.fckpt";

    CheckpointMeta meta_save{35, 35ULL * B * T, 999, 12345, final_loss, final_loss};
    CHECK_TRUE(model.save_flint(flint_path, stream).ok(), "save_flint");
    CHECK_TRUE(model.save_checkpoint(ckpt_path, meta_save, stream).ok(), "save_checkpoint");

    // Compute reference logits from training model on prompt length 20 (crosses KV_BLOCK_SIZE=16!)
    const u32 P = 20;
    std::vector<u16> prompt_u16(P);
    std::vector<i32> prompt_i32(P);
    for (u32 i = 0; i < P; ++i) {
        prompt_u16[i] = static_cast<u16>(16 + (i % 64));
        prompt_i32[i] = static_cast<i32>(prompt_u16[i]);
    }
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, prompt_i32.data(), P * sizeof(i32), cudaMemcpyHostToDevice, stream));
    std::vector<f32> train_logits;
    CHECK_TRUE(model.forward_logits_host(d_in, 1, P, train_logits, false, stream).ok(), "train forward_logits_host");

    // Reload checkpoint into fresh model and verify identical logits
    FlintModel model2;
    CHECK_TRUE(model2.init(cfg, 2, 64, true, true, false, &guard, 64).ok(), "model2 init");
    CheckpointMeta meta_load{};
    CHECK_TRUE(model2.load_checkpoint(ckpt_path, meta_load, stream).ok(), "load_checkpoint");
    CHECK_TRUE(meta_load.step == 35 && meta_load.data_cursor == 999, "checkpoint metadata mismatch");
    std::vector<f32> reload_logits;
    CHECK_TRUE(model2.forward_logits_host(d_in, 1, P, reload_logits, false, stream).ok(), "reload logits");
    float ckpt_max_diff = 0.0f;
    for (std::size_t i = 0; i < train_logits.size(); ++i) {
        ckpt_max_diff = std::max(ckpt_max_diff, std::fabs(train_logits[i] - reload_logits[i]));
    }
    std::printf("  Checkpoint reload max logit diff: %.6f\n", ckpt_max_diff);
    CHECK_TRUE(ckpt_max_diff < 1e-4f, "Checkpoint reload logits mismatch");

    // Load .flint into InferenceEngine (mmap + Paged KV Cache) and verify Prefill logits match Training!
    InferConfig icfg;
    icfg.model_path     = flint_path;
    icfg.max_batch_size = 4;
    icfg.max_seq_len    = 128;
    icfg.kv_num_blocks  = 64;
    icfg.use_cuda_graph = true;

    InferenceEngine engine;
    CHECK_TRUE(engine.init(icfg, vcfg, nullptr).ok(), "InferenceEngine init");

    std::vector<f32> infer_logits;
    CHECK_TRUE(engine.forward_prompt_logits_host(prompt_u16, infer_logits).ok(), "infer forward_prompt_logits_host");
    float max_diff = 0.0f;
    int argmax_mismatch = 0;
    const u32 V = cfg.vocab_size;
    for (u32 t = 0; t < P; ++t) {
        int a1 = 0, a2 = 0;
        for (u32 v = 0; v < V; ++v) {
            const float l1 = train_logits[static_cast<std::size_t>(t) * V + v];
            const float l2 = infer_logits[static_cast<std::size_t>(t) * V + v];
            max_diff = std::max(max_diff, std::fabs(l1 - l2));
            if (l1 > train_logits[static_cast<std::size_t>(t) * V + a1]) a1 = static_cast<int>(v);
            if (l2 > infer_logits[static_cast<std::size_t>(t) * V + a2]) a2 = static_cast<int>(v);
        }
        if (a1 != a2) ++argmax_mismatch;
    }
    std::printf("  Train vs Infer Prefill max_diff=%.5f, argmax_mismatches=%d/%u\n", max_diff, argmax_mismatch, P);
    CHECK_TRUE(max_diff < 0.08f && argmax_mismatch == 0, "Train vs Infer prefill logits diverged");

    // Verify Paged KV Cache + CUDA Graph greedy decode matches sequential Prefill greedy decode!
    SamplingParams greedy;
    greedy.temperature        = 0.0f;
    greedy.top_k              = 1;
    greedy.repetition_penalty = 1.0f;
    greedy.max_new_tokens     = 20; // Crosses multiple KV blocks (16 -> 32 -> 40)
    greedy.stop_on_eot        = false;
    greedy.stop_on_im_end     = false;

    GenerationResult gen_graph = engine.generate(prompt_u16, greedy);
    CHECK_TRUE(gen_graph.status.ok() && gen_graph.output_tokens.size() == 20, "CUDA Graph decode failed");

    // Compare against step-by-step non-cached full prefill greedy tokens
    std::vector<u16> seq = prompt_u16;
    u32 decode_matches = 0;
    for (u32 s = 0; s < 20; ++s) {
        std::vector<f32> lg;
        CHECK_TRUE(engine.forward_prompt_logits_host(seq, lg).ok(), "step prefill");
        const float* last_row = lg.data() + (seq.size() - 1) * V;
        u16 best = 0;
        for (u32 v = 1; v < V; ++v) if (last_row[v] > last_row[best]) best = static_cast<u16>(v);
        if (best == gen_graph.output_tokens[s]) ++decode_matches;
        seq.push_back(gen_graph.output_tokens[s]);
    }
    std::printf("  Paged KV + CUDA Graph decode vs full-prefill greedy match: %u/20 (TTFT=%.2fms, %.1f tok/s)\n",
                decode_matches, gen_graph.stats.ttft_ms, gen_graph.stats.decode_tok_s);
    CHECK_TRUE(decode_matches >= 19, "Paged KV / CUDA Graph decode diverged from full prefill");

    // Test INT8 & W4A16 quantization export + quantized inference
    const std::string int8_path  = tmp_dir + "/tiny_int8.flint";
    const std::string w4a16_path = tmp_dir + "/tiny_w4a16.flint";
    {
        char a0[] = "--input", a1[256], a2[] = "--output", a3[256], a4[] = "--mode", a5[] = "int8";
        std::snprintf(a1, sizeof(a1), "%s", flint_path.c_str());
        std::snprintf(a3, sizeof(a3), "%s", int8_path.c_str());
        char* qargv[] = {a0, a1, a2, a3, a4, a5};
        CHECK_TRUE(cmd_quantize(6, qargv) == 0, "cmd_quantize int8");
    }
    {
        char a0[] = "--input", a1[256], a2[] = "--output", a3[256], a4[] = "--mode", a5[] = "w4a16", a6[] = "--group-size", a7[] = "128";
        std::snprintf(a1, sizeof(a1), "%s", flint_path.c_str());
        std::snprintf(a3, sizeof(a3), "%s", w4a16_path.c_str());
        char* qargv[] = {a0, a1, a2, a3, a4, a5, a6, a7};
        CHECK_TRUE(cmd_quantize(8, qargv) == 0, "cmd_quantize w4a16");
    }

    for (const auto& qpath : {int8_path, w4a16_path}) {
        InferConfig qicfg = icfg;
        qicfg.model_path = qpath;
        InferenceEngine qeng;
        CHECK_TRUE(qeng.init(qicfg, vcfg, nullptr).ok(), ("Quantized engine init failed: " + qpath).c_str());
        GenerationResult qr = qeng.generate(prompt_u16, greedy);
        CHECK_TRUE(qr.status.ok() && qr.output_tokens.size() == 20, ("Quantized generate failed: " + qpath).c_str());
        InferenceEngine::BenchMetrics bm;
        CHECK_TRUE(qeng.benchmark(2, 16, 16, true, bm).ok(), ("Quantized bench failed: " + qpath).c_str());
        std::printf("  Quantized %s B=2 graph decode: %.1f tok/s\n", dtype_name(qeng.weight_dtype()), bm.decode_tok_s);
    }

    // Test AsyncFbinDataLoader roundtrip
    const std::string fbin_path = tmp_dir + "/tiny.fbin";
    {
        FbinWriter fw;
        CHECK_TRUE(fw.open(fbin_path, cfg.vocab_size).ok(), "FbinWriter open");
        std::vector<u16> dummy_toks(2048);
        for (u32 i = 0; i < 2048; ++i) dummy_toks[i] = static_cast<u16>(i % cfg.vocab_size);
        CHECK_TRUE(fw.write_tokens(dummy_toks).ok() && fw.finalize().ok(), "FbinWriter finalize");
    }
    {
        AsyncFbinDataLoader dl;
        CHECK_TRUE(dl.init(fbin_path, B, T, 0, cfg.vocab_size).ok(), "AsyncFbinDataLoader init");
        u64 cur = 0;
        CHECK_TRUE(dl.next_batch(d_in, d_tg, &cur, stream).ok(), "next_batch");
        CHECK_TRUE(cur == B * T, "DataLoader cursor advancement");
        dl.stop();
    }

    // Clean up temp files
    std::filesystem::remove_all(tmp_dir, ec);
    cudaFree(d_in);
    cudaFree(d_tg);
    cudaStreamDestroy(stream);
    std::printf("[PASS 2] Model training, checkpointing, BF16/INT8/W4A16 inference, CUDA Graph & DataLoader verified.\n");
}

void test_json_and_chatml_masking() {
    std::printf("[TEST 3] Pure C++20 JSON parser & ChatML assistant-only loss mask...\n");
    json::Value v;
    CHECK_TRUE(json::parse("{\"name\":\"张伟\",\"score\":98.5,\"ok\":true,\"arr\":[1,2,\"\\u4e2d\\u6587\"]}", v), "JSON parse");
    CHECK_TRUE(v.get_string("name") == "张伟", "UTF-8 string");
    CHECK_TRUE(std::fabs(v.get_number("score") - 98.5) < 1e-6, "number");
    CHECK_TRUE(v.get_bool("ok"), "bool");
    CHECK_TRUE(v.get("arr")->aval[2].sval == "中文", "\\uXXXX decode");

    BPETokenizer tok; // Base byte-level tokenizer (8 specials + 256 raw bytes)
    std::vector<ChatMessage> conv = {
        {"system", "Sys"},
        {"user", "Hi"},
        {"assistant", "OK"}
    };
    std::vector<u16> toks;
    std::vector<u8> mask;
    encode_chatml_raw(tok, conv, false, toks, mask);
    EncodedTurnSequence seq = build_masked_training_sequence(toks, mask, 32);
    // Only "O", "K", and "<|im_end|>" should be unmasked (3 valid tokens!)
    CHECK_TRUE(seq.valid_tokens == 3, "Assistant-only mask must cover exact assistant bytes + <|im_end|>");
    std::printf("[PASS 3] JSON parser & ChatML assistant-only loss mask verified (valid=%u).\n", seq.valid_tokens);
}

void test_selective_ckpt_grad_parity() {
    std::printf("[TEST 4] Selective Activation Checkpointing (k=1 vs k=2 vs k=0) gradient parity & async step loss...\n");
    ModelConfig cfg = make_tiny_config();
    cfg.n_layers = 4; // Exercise both cached and recomputed layers under k=2

    NvmlGuard guard;
    VramGuardConfig vcfg;
    vcfg.max_vram_mb = 4096;
    (void)guard.init(vcfg);

    cudaStream_t stream = nullptr;
    FLINT_CUDA_CHECK(cudaStreamCreate(&stream));

    const u32 B = 2, T = 32;
    std::vector<i32> h_in(B * T), h_tg(B * T);
    for (u32 b = 0; b < B; ++b) {
        for (u32 t = 0; t < T; ++t) {
            h_in[b * T + t] = static_cast<i32>((t * 3 + b * 11) % 64 + 16);
            h_tg[b * T + t] = static_cast<i32>((t * 3 + 1 + b * 11) % 64 + 16);
        }
    }
    i32 *d_in = nullptr, *d_tg = nullptr;
    FLINT_CUDA_CHECK(cudaMalloc(&d_in, B * T * sizeof(i32)));
    FLINT_CUDA_CHECK(cudaMalloc(&d_tg, B * T * sizeof(i32)));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), B * T * sizeof(i32), cudaMemcpyHostToDevice, stream));
    FLINT_CUDA_CHECK(cudaMemcpyAsync(d_tg, h_tg.data(), B * T * sizeof(i32), cudaMemcpyHostToDevice, stream));

    auto run_one = [&](u32 ckpt_k, float& out_loss_sync, float& out_loss_async, i32& out_valid_async,
                       std::vector<float>& out_grads) {
        FlintModel m;
        Status st = m.init(cfg, B, T, true, true, false, &guard, 32, 16ULL * MiB, ckpt_k);
        CHECK_TRUE(st.ok(), ("Selective ckpt init failed for k=" + std::to_string(ckpt_k)).c_str());
        if (ckpt_k == 0) CHECK_TRUE(m.cached_layer_count() == 4, "k=0 must cache all 4 layers");
        if (ckpt_k == 1) CHECK_TRUE(m.cached_layer_count() == 0, "k=1 must cache 0 layers");
        if (ckpt_k == 2) CHECK_TRUE(m.cached_layer_count() == 2, "k=2 must cache 2/4 layers");

        CHECK_TRUE(m.init_weights_random(777, stream).ok(), "init_weights_random");
        m.zero_grads(stream);

        float ls = 0.0f; i32 vc = 0;
        const float scale = 1.0f / static_cast<float>(2 * B * T);
        // Micro-batch 1 (sync loss read) + Micro-batch 2 (async nullptr read) to verify step accumulator
        m.forward_backward(d_in, d_tg, B, T, scale, true, &ls, &vc, nullptr, nullptr, nullptr, stream);
        m.forward_backward(d_in, d_tg, B, T, scale, true, nullptr, nullptr, nullptr, nullptr, nullptr, stream);
        out_loss_sync = 2.0f * ls;

        m.fetch_step_loss(&out_loss_async, &out_valid_async, true, stream);
        out_grads.resize(static_cast<std::size_t>(m.padded_params()));
        FLINT_CUDA_CHECK(cudaMemcpyAsync(out_grads.data(), m.grads_fp32_base(),
                                         out_grads.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        FLINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    float ls_k1 = 0.0f, la_k1 = 0.0f, ls_k2 = 0.0f, la_k2 = 0.0f, ls_k0 = 0.0f, la_k0 = 0.0f;
    i32 va_k1 = 0, va_k2 = 0, va_k0 = 0;
    std::vector<float> g_k1, g_k2, g_k0;
    run_one(1, ls_k1, la_k1, va_k1, g_k1);
    run_one(2, ls_k2, la_k2, va_k2, g_k2);
    run_one(0, ls_k0, la_k0, va_k0, g_k0);
    if (g_failures > 0) { cudaFree(d_in); cudaFree(d_tg); cudaStreamDestroy(stream); return; }

    CHECK_TRUE(va_k1 == static_cast<i32>(2 * B * T) && va_k2 == va_k1 && va_k0 == va_k1, "Async valid_count mismatch");
    CHECK_TRUE(std::fabs(la_k1 - ls_k1) < 1e-4f, "Async step loss != 2x sync micro-batch loss");
    CHECK_TRUE(std::fabs(la_k2 - la_k1) < 1e-4f && std::fabs(la_k0 - la_k1) < 1e-4f, "Loss differs across ckpt_k");

    float max_diff_k2 = 0.0f, max_diff_k0 = 0.0f;
    for (std::size_t i = 0; i < g_k1.size(); ++i) {
        max_diff_k2 = std::max(max_diff_k2, std::fabs(g_k1[i] - g_k2[i]));
        max_diff_k0 = std::max(max_diff_k0, std::fabs(g_k1[i] - g_k0[i]));
    }
    std::printf("  FP32 grad max |k1 - k2|=%.2e, max |k1 - k0|=%.2e, step_loss=%.5f\n",
                max_diff_k2, max_diff_k0, la_k0 / static_cast<float>(va_k0));
    CHECK_TRUE(max_diff_k2 < 1e-4f && max_diff_k0 < 1e-4f,
               "Selective checkpointing gradients diverged from full checkpointing!");

    // Also verify Flint-320M auto-ckpt selection for B=8, T=1024 inside 13 GiB arena target
    const u32 best_k_b8 = FlintModel::choose_best_ckpt_k(ModelConfig::flint_320m(), 8, 1024, true, false, 13ULL * GiB, 1024);
    const u64 bytes_b8  = FlintModel::plan_vram_bytes(ModelConfig::flint_320m(), 8, 1024, true, true, false, 1024, 64ULL * MiB, nullptr, best_k_b8);
    std::printf("  Flint-320M auto-ckpt (B=8, T=1024, <=13 GiB): selected k=%u -> %.2f GiB\n",
                best_k_b8, static_cast<double>(bytes_b8) / static_cast<double>(GiB));
    CHECK_TRUE(best_k_b8 == 0 && bytes_b8 <= 13ULL * GiB, "Flint-320M B=8 T=1024 should fit k=0 inside 13 GiB");

    cudaFree(d_in);
    cudaFree(d_tg);
    cudaStreamDestroy(stream);
    std::printf("[PASS 4] Selective Checkpointing gradient parity & fused residual-norm backward verified.\n");
}

void test_distill_utils() {
    std::printf("[TEST 5] Pure C++20 distill_utils (<think> strip, URL parser, chunked HTTP decode)...\n");
    CHECK_TRUE(distill::strip_think_blocks("<think>let me think\nstep 1</think>\n\n最终答案。") == "最终答案。",
               "Basic <think> strip");
    CHECK_TRUE(distill::strip_think_blocks("  <THINK>abc</THINK>Hello <think>more</think>World  ") == "Hello World",
               "Case-insensitive multi-block <think> strip");
    CHECK_TRUE(distill::strip_think_blocks("pre</think>\n干净正文") == "干净正文",
               "Stray closing </think> strip");
    CHECK_TRUE(distill::strip_think_blocks("正文<think>unclosed reasoning...") == "正文",
               "Unclosed <think> strip");

    distill::ParsedHttpUrl u;
    CHECK_TRUE(distill::parse_http_url("http://127.0.0.1:5000/v1/chat/completions", u), "URL parse");
    CHECK_TRUE(u.host == "127.0.0.1" && u.port == 5000 && u.path == "/v1/chat/completions", "URL fields");
    CHECK_TRUE(!distill::parse_http_url("https://example.com/v1", u), "Reject https:// clearly");

    std::string decoded;
    CHECK_TRUE(distill::decode_http_chunked("5\r\nHello\r\n7\r\n, World\r\n0\r\n\r\n", decoded), "Chunked decode");
    CHECK_TRUE(decoded == "Hello, World", "Chunked payload exact match");
    std::printf("[PASS 5] distill_utils verified.\n");
}

} // namespace

int main() {
    std::printf("=== FlintLM Engine Core Verification Suite ===\n");
    test_json_and_chatml_masking();
    test_distill_utils();
    test_memory_arena_and_budget();
    test_selective_ckpt_grad_parity();
    test_model_overfit_ckpt_and_infer_parity();
    if (g_failures == 0) {
        std::printf("=== ALL ENGINE TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== ENGINE TESTS FAILED (%d failures) ===\n", g_failures);
    return 1;
}
