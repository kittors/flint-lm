#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/types.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifndef FLINT_VERSION_STR
  #define FLINT_VERSION_STR "0.1.0-m0"
#endif

#ifndef FLINT_CUDA_ARCH_STR
  #define FLINT_CUDA_ARCH_STR "cpu-only"
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define FLINT_WEAK __attribute__((weak))
#else
  #define FLINT_WEAK
#endif

namespace flint {

std::string probe_cuda_runtime_info(i32 device_id);

namespace {

int unlinked_stub(const char* name) {
    std::fprintf(stderr, "[flint] subcommand '%s' is not linked in this build yet.\n", name);
    return 2;
}

} // namespace

FLINT_WEAK std::string probe_cuda_runtime_info(i32) {
    return "CUDA Runtime: not compiled in this build (CPU-only)";
}

FLINT_WEAK int cmd_data(int, char**)      { return unlinked_stub("data"); }
FLINT_WEAK int cmd_tokenizer(int, char**) { return unlinked_stub("tokenizer"); }
FLINT_WEAK int cmd_train(int, char**)     { return unlinked_stub("train"); }
FLINT_WEAK int cmd_sft(int, char**)       { return unlinked_stub("sft"); }
FLINT_WEAK int cmd_dpo(int, char**)       { return unlinked_stub("dpo"); }
FLINT_WEAK int cmd_distill(int, char**)   { return unlinked_stub("distill"); }
FLINT_WEAK int cmd_quantize(int, char**)  { return unlinked_stub("quantize"); }
FLINT_WEAK int cmd_serve(int, char**)     { return unlinked_stub("serve"); }
FLINT_WEAK int cmd_chat(int, char**)      { return unlinked_stub("chat"); }
FLINT_WEAK int cmd_eval(int, char**)      { return unlinked_stub("eval"); }
FLINT_WEAK int cmd_bench(int, char**)     { return unlinked_stub("bench"); }

} // namespace flint

namespace {

void print_usage() {
    std::printf(
        "FlintLM %s (Pure C++20 / Native CUDA C++, arch=%s)\n"
        "Usage: flint <command> [options]\n\n"
        "Core & Diagnostics:\n"
        "  status [--config <file>]...        Show build info, config summary, and live NVML GPU state\n"
        "  check-config <conf1> [conf2 ...]   Validate and inspect merged model/VRAM configs\n"
        "  check-gpu [--config <vram.conf>] [--simulate-alloc-mb <N>]\n"
        "                                     Verify NVML guard, VRAM hard cap, and yield monitor\n"
        "  version                            Print version and binary format contract sizes\n\n"
        "Full-Lifecycle Pipeline Commands:\n"
        "  data        Clean, deduplicate, and mix raw corpora (24-core C++20)\n"
        "  tokenizer   Train Byte-Level BPE (.ftok) and pack .fbin shards\n"
        "  train       Pretrain Flint-125M / Flint-320M in BF16 mixed precision\n"
        "  sft         Supervised Fine-Tuning with assistant-only loss masking\n"
        "  dpo         Direct Preference Optimization alignment\n"
        "  distill     Pure-C++20 polite OpenAI-compatible teacher distillation client\n"
        "  quantize    Export .flint weights in BF16 / INT8 / W4A16\n"
        "  serve       Start pure-C++ epoll OpenAI-compatible HTTP/SSE server\n"
        "  chat        Interactive CLI chat session\n"
        "  eval        Evaluate PPL, HellaSwag, PIQA, ARC-E, and JSON schema tasks\n"
        "  bench       Run throughput, TTFT, and decode tok/s benchmarks\n",
        FLINT_VERSION_STR, FLINT_CUDA_ARCH_STR);
}

int run_version() {
    std::printf(
        "FlintLM %s | arch=%s | CUDA_TYPES=%d\n"
        "Binary Contracts: FbinHeader=%zuB, FtokHeader=%zuB, FlintHeader=%zuB, FlintTensorEntry=%zuB, FckptHeader=%zuB\n"
        "Special Tokens (%u): 0=%s 1=%s 2=%s 3=%s 4=%s 5=%s 6=%s 7=%s\n"
        "Safety Ceiling: default_budget=%llu MiB, hard_cap=%llu MiB (15 GiB)\n",
        FLINT_VERSION_STR,
        FLINT_CUDA_ARCH_STR,
        FLINT_CUDA_TYPES_AVAILABLE,
        sizeof(flint::FbinHeader),
        sizeof(flint::FtokHeader),
        sizeof(flint::FlintHeader),
        sizeof(flint::FlintTensorEntry),
        sizeof(flint::FckptHeader),
        flint::special_tokens::NUM_SPECIAL,
        flint::special_tokens::NAMES[0].data(),
        flint::special_tokens::NAMES[1].data(),
        flint::special_tokens::NAMES[2].data(),
        flint::special_tokens::NAMES[3].data(),
        flint::special_tokens::NAMES[4].data(),
        flint::special_tokens::NAMES[5].data(),
        flint::special_tokens::NAMES[6].data(),
        flint::special_tokens::NAMES[7].data(),
        static_cast<unsigned long long>(flint::DEFAULT_VRAM_BUDGET_MB),
        static_cast<unsigned long long>(flint::HARD_VRAM_LIMIT_MB));
    return 0;
}

int run_check_config(int argc, char** argv) {
    if (argc < 1) {
        std::fprintf(stderr, "Usage: flint check-config <conf1> [conf2 ...]\n");
        return 1;
    }
    std::vector<std::string> files;
    for (int i = 0; i < argc; ++i) {
        files.emplace_back(argv[i]);
    }
    flint::FlintConfig cfg;
    flint::Status st = flint::ConfigLoader::load_files(files, cfg);
    if (!st.ok()) {
        std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
        return 1;
    }
    flint::PagedKVCacheSpec kv;
    kv.n_layers   = cfg.model.n_layers;
    kv.n_kv_heads = cfg.model.n_kv_heads;
    kv.head_dim   = cfg.model.head_dim;
    kv.block_size = cfg.infer.kv_block_size;
    kv.num_blocks = cfg.infer.kv_num_blocks;

    std::printf("[OK] Config validated (%zu file(s))\n%s\n",
                files.size(), flint::ConfigLoader::summary(cfg).c_str());
    std::printf("Paged KV Cache (%u blocks x %u tok): %.2f MiB (%.2f KiB/tok)\n",
                kv.num_blocks, kv.block_size,
                static_cast<double>(kv.total_bytes()) / static_cast<double>(flint::MiB),
                static_cast<double>(kv.total_bytes()) / (static_cast<double>(kv.num_blocks) * kv.block_size * 1024.0));
    return 0;
}

int run_status_or_gpu(int argc, char** argv, bool check_gpu_mode) {
    std::vector<std::string> config_files;
    flint::u64 simulate_alloc_mb = 0;
    bool run_sim = false;

    for (int i = 0; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--config") == 0 || std::strcmp(argv[i], "-c") == 0) && i + 1 < argc) {
            config_files.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--simulate-alloc-mb") == 0 && i + 1 < argc) {
            const char* raw = argv[++i];
            if (raw[0] == '-' || raw[0] == '\0') {
                std::fprintf(stderr, "[ERROR] Invalid --simulate-alloc-mb value: %s\n", raw);
                return 1;
            }
            errno = 0;
            char* endp = nullptr;
            const unsigned long long parsed = std::strtoull(raw, &endp, 10);
            if (errno == ERANGE || endp == raw || *endp != '\0' ||
                parsed > std::numeric_limits<flint::u64>::max() / flint::MiB) {
                std::fprintf(stderr, "[ERROR] --simulate-alloc-mb out of range: %s\n", raw);
                return 1;
            }
            simulate_alloc_mb = static_cast<flint::u64>(parsed);
            run_sim = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    flint::FlintConfig cfg;
    if (!config_files.empty()) {
        flint::Status st = flint::ConfigLoader::load_files(config_files, cfg);
        if (!st.ok()) {
            std::fprintf(stderr, "[ERROR] %s\n", st.message.c_str());
            return 1;
        }
    }

    flint::NvmlGuard guard;
    flint::Status st = guard.init(cfg.vram_guard);
    if (!st.ok()) {
        std::fprintf(stderr, "[WARN] NVML guard init returned: %s\n", st.message.c_str());
    }

    const flint::GpuSnapshot snap = guard.query();
    if (!check_gpu_mode) {
        std::printf("FlintLM %s (arch=%s)\n", FLINT_VERSION_STR, FLINT_CUDA_ARCH_STR);
        if (!config_files.empty()) {
            std::printf("%s\n", flint::ConfigLoader::summary(cfg).c_str());
        }
    }
    std::printf("%s\n", flint::probe_cuda_runtime_info(cfg.vram_guard.device_id).c_str());
    std::printf("%s\n", flint::NvmlGuard::format_snapshot(snap).c_str());
    std::printf("Guard Policy: effective_cap=%llu MiB, min_free_headroom=%llu MiB, yield=%s (other_util>=%u%%)\n",
                static_cast<unsigned long long>(guard.effective_max_vram_bytes() / flint::MiB),
                static_cast<unsigned long long>(cfg.vram_guard.min_system_free_mb),
                cfg.vram_guard.enable_yield ? "enabled" : "disabled",
                cfg.vram_guard.yield_other_util_pct);

    if (check_gpu_mode) {
        if (guard.config().enforce_hard_cap) {
            const flint::u64 cap_bytes = guard.effective_max_vram_bytes();
            const flint::u64 bump = 1024ULL * flint::MiB;
            const flint::u64 over_cap_bytes =
                (cap_bytes > std::numeric_limits<flint::u64>::max() - bump)
                    ? std::numeric_limits<flint::u64>::max()
                    : (cap_bytes + bump);
            flint::Status over_st = guard.check_allocation_allowed(over_cap_bytes, 0);
            if (over_st.ok()) {
                std::fprintf(stderr, "[FAIL] Guard failed to reject over-cap allocation!\n");
                return 1;
            }
            std::printf("[PASS] Over-cap allocation rejected: %s\n", over_st.message.c_str());
        } else {
            std::printf("[WARN] Hard cap enforcement disabled (dedicated single-tenant override active).\n");
        }

        if (run_sim) {
            flint::Status sim_st = guard.check_allocation_allowed(simulate_alloc_mb * flint::MiB, 0);
            std::printf("[%s] Simulated allocation (%llu MiB): %s\n",
                        sim_st.ok() ? "ALLOW" : "DENY",
                        static_cast<unsigned long long>(simulate_alloc_mb),
                        sim_st.ok() ? "within budget & headroom" : sim_st.message.c_str());
            if (!sim_st.ok()) return 1;
        }

        flint::Status budget_st = guard.assert_within_budget();
        if (!budget_st.ok()) {
            std::fprintf(stderr, "[FAIL] %s\n", budget_st.message.c_str());
            return 1;
        }
        std::printf("[PASS] Self VRAM within budget.\n");
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
        print_usage();
        return 0;
    }

    const std::string cmd = argv[1];
    int sub_argc = argc - 2;
    char** sub_argv = argv + 2;

    if (cmd == "version" || cmd == "--version") return run_version();
    if (cmd == "status")       return run_status_or_gpu(sub_argc, sub_argv, false);
    if (cmd == "check-gpu")    return run_status_or_gpu(sub_argc, sub_argv, true);
    if (cmd == "check-config") return run_check_config(sub_argc, sub_argv);

    if (cmd == "data")         return flint::cmd_data(sub_argc, sub_argv);
    if (cmd == "tokenizer")    return flint::cmd_tokenizer(sub_argc, sub_argv);
    if (cmd == "train")        return flint::cmd_train(sub_argc, sub_argv);
    if (cmd == "sft")          return flint::cmd_sft(sub_argc, sub_argv);
    if (cmd == "dpo")          return flint::cmd_dpo(sub_argc, sub_argv);
    if (cmd == "distill")      return flint::cmd_distill(sub_argc, sub_argv);
    if (cmd == "quantize")     return flint::cmd_quantize(sub_argc, sub_argv);
    if (cmd == "serve")        return flint::cmd_serve(sub_argc, sub_argv);
    if (cmd == "chat")         return flint::cmd_chat(sub_argc, sub_argv);
    if (cmd == "eval")         return flint::cmd_eval(sub_argc, sub_argv);
    if (cmd == "bench")        return flint::cmd_bench(sub_argc, sub_argv);

    std::fprintf(stderr, "Unknown command: %s\n\n", cmd.c_str());
    print_usage();
    return 1;
}
