#pragma once

#include "flint/config.hpp"
#include "flint/types.hpp"

#include <atomic>
#include <string>
#include <vector>

namespace flint {

struct GpuProcessInfo {
    u32  pid = 0;
    u64  used_vram_bytes = 0;
    bool is_self = false;
};

struct GpuSnapshot {
    bool        nvml_available = false;
    i32         device_id = 0;
    std::string device_name;
    u64         total_vram_bytes = 0;
    u64         used_vram_bytes  = 0;
    u64         free_vram_bytes  = 0;
    u64         self_vram_bytes  = 0;
    u64         other_vram_bytes = 0;
    u32         gpu_util_pct     = 0;
    u32         mem_util_pct     = 0;
    u32         temperature_c    = 0;
    u32         power_mw         = 0;
    u32         other_process_count = 0;
    bool        per_process_util_available = false;
    u32         self_sm_util_pct  = 0;
    u32         other_sm_util_pct = 0;
    std::vector<GpuProcessInfo> processes;
};

// Runtime NVML monitor & production safety guard:
// 1. Dynamically loads libnvidia-ml.so.1 (zero hard link dependency on CPU-only hosts).
// 2. Enforces strict per-process VRAM budget (<= 15 GiB hard cap by default).
// 3. Monitors co-located production GPU processes and yields between training steps
//    when other workloads drive GPU utilization up or free VRAM approaches safety margin.
class NvmlGuard {
public:
    NvmlGuard();
    ~NvmlGuard();

    NvmlGuard(const NvmlGuard&) = delete;
    NvmlGuard& operator=(const NvmlGuard&) = delete;

    // Initialize NVML (gracefully falls back if no NVIDIA driver is present).
    // Note: cfg.max_vram_mb is strictly clamped to HARD_VRAM_LIMIT_MB (15 GiB) unless
    // FLINT_ALLOW_HIGH_VRAM=1 is explicitly exported on a dedicated single-tenant host.
    Status init(const VramGuardConfig& cfg);
    void shutdown();

    bool is_nvml_available() const noexcept { return nvml_ready_; }
    const VramGuardConfig& config() const noexcept { return cfg_; }
    u64 effective_max_vram_bytes() const noexcept { return effective_max_vram_bytes_; }

    // Query live GPU memory, utilization, temperature, power, and active compute processes.
    GpuSnapshot query() const;

    // Gate static arena or CUDA allocations before cudaMalloc.
    // Returns StatusCode::VRAM_BUDGET_EXCEEDED if budget or system free headroom would be breached.
    Status check_allocation_allowed(u64 requested_bytes, u64 current_allocated_bytes) const;

    // Verify current self GPU memory has not exceeded hard cap.
    Status assert_within_budget() const;

    // Step-level polite yield hook for training/alignment loops.
    // Returns milliseconds slept (0 if no contention detected or yield disabled).
    u32 yield_if_needed(std::string* reason = nullptr) const;

    // Human-readable one-line status report for logs and CLI.
    static std::string format_snapshot(const GpuSnapshot& snap);

    u64 total_yield_count() const noexcept { return yield_count_.load(std::memory_order_relaxed); }
    u64 total_yield_ms() const noexcept { return yield_ms_total_.load(std::memory_order_relaxed); }

private:
    struct Impl;
    Impl* impl_ = nullptr;

    VramGuardConfig cfg_{};
    u64 effective_max_vram_bytes_ = DEFAULT_VRAM_BUDGET_BYTES;
    u64 min_system_free_bytes_    = 4096ULL * MiB;
    bool nvml_ready_              = false;

    mutable std::atomic<u64> yield_count_{0};
    mutable std::atomic<u64> yield_ms_total_{0};
};

} // namespace flint
