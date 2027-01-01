#include "flint/nvml_guard.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

#if defined(__linux__)
  #include <dlfcn.h>
  #include <unistd.h>
  #if defined(__has_include)
    #if __has_include(<nvml.h>)
      #include <nvml.h>
      #define FLINT_HAS_NVML_HEADER 1
    #endif
  #endif
#elif defined(__APPLE__)
  #include <unistd.h>
#endif

#ifndef FLINT_HAS_NVML_HEADER
  #define FLINT_HAS_NVML_HEADER 0
#endif

namespace flint {

namespace {

bool allow_high_vram_override() noexcept {
    const char* env = std::getenv("FLINT_ALLOW_HIGH_VRAM");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

double bytes_to_mib(u64 bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(MiB);
}

double bytes_to_gib(u64 bytes) noexcept {
    return static_cast<double>(bytes) / static_cast<double>(GiB);
}

[[maybe_unused]] u32 current_pid() noexcept {
#if defined(__linux__) || defined(__APPLE__)
    return static_cast<u32>(::getpid());
#else
    return 0;
#endif
}

u64 saturating_add(u64 a, u64 b) noexcept {
    constexpr u64 kMax = std::numeric_limits<u64>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

u64 saturating_mib_to_bytes(u64 mb) noexcept {
    constexpr u64 kMaxMb = std::numeric_limits<u64>::max() / MiB;
    return (mb > kMaxMb) ? std::numeric_limits<u64>::max() : (mb * MiB);
}

} // namespace

struct NvmlGuard::Impl {
#if FLINT_HAS_NVML_HEADER && defined(__linux__)
    void* lib_handle = nullptr;
    nvmlDevice_t device = nullptr;

    using FnInitV2          = nvmlReturn_t (*)(void);
    using FnShutdown        = nvmlReturn_t (*)(void);
    using FnGetHandleV2     = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
    using FnGetName         = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int);
    using FnGetMemInfo      = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t*);
    using FnGetUtil         = nvmlReturn_t (*)(nvmlDevice_t, nvmlUtilization_t*);
    using FnGetTemp         = nvmlReturn_t (*)(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int*);
    using FnGetPower        = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
    using FnGetComputeProcs = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*);
    using FnGetProcUtil     = nvmlReturn_t (*)(nvmlDevice_t, nvmlProcessUtilizationSample_t*, unsigned int*, unsigned long long);
    using FnErrorString     = const char*  (*)(nvmlReturn_t);

    FnInitV2          fn_init          = nullptr;
    FnShutdown        fn_shutdown      = nullptr;
    FnGetHandleV2     fn_get_handle    = nullptr;
    FnGetName         fn_get_name      = nullptr;
    FnGetMemInfo      fn_get_mem       = nullptr;
    FnGetUtil         fn_get_util      = nullptr;
    FnGetTemp         fn_get_temp      = nullptr;
    FnGetPower        fn_get_power     = nullptr;
    FnGetComputeProcs fn_get_procs     = nullptr;
    FnGetProcUtil     fn_get_proc_util = nullptr;
    FnErrorString     fn_error_string  = nullptr;

    template <typename Fn>
    static Fn load_sym(void* handle, const char* name) noexcept {
        void* sym = ::dlsym(handle, name);
        Fn fn = nullptr;
        std::memcpy(&fn, &sym, sizeof(fn));
        return fn;
    }
#else
    int dummy = 0;
#endif
};

NvmlGuard::NvmlGuard() : impl_(new Impl()) {}

NvmlGuard::~NvmlGuard() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

Status NvmlGuard::init(const VramGuardConfig& cfg) {
    shutdown();
    cfg_ = cfg;

    // Enforce the <= 15 GiB shared-host safety ceiling unless explicitly unlocked on a dedicated host.
    const bool high_vram_unlocked = allow_high_vram_override();
    if (!high_vram_unlocked && !cfg_.enforce_hard_cap) {
        std::fprintf(stderr,
            "[FlintLM][NvmlGuard] Forcing enforce_hard_cap=true on shared host (<= %llu MiB ceiling). "
            "Set FLINT_ALLOW_HIGH_VRAM=1 only on dedicated single-tenant GPUs.\n",
            static_cast<unsigned long long>(HARD_VRAM_LIMIT_MB));
        cfg_.enforce_hard_cap = true;
    }

    u64 target_mb = cfg_.max_vram_mb;
    if (!high_vram_unlocked && target_mb > HARD_VRAM_LIMIT_MB) {
        std::fprintf(stderr,
            "[FlintLM][NvmlGuard] Clamping requested max_vram_mb=%llu MiB to shared-host hard cap %llu MiB (15 GiB). "
            "Set FLINT_ALLOW_HIGH_VRAM=1 only on dedicated single-tenant GPUs.\n",
            static_cast<unsigned long long>(target_mb),
            static_cast<unsigned long long>(HARD_VRAM_LIMIT_MB));
        target_mb = HARD_VRAM_LIMIT_MB;
    }
    if (target_mb == 0) {
        target_mb = DEFAULT_VRAM_BUDGET_MB;
    }
    effective_max_vram_bytes_ = saturating_mib_to_bytes(target_mb);
    min_system_free_bytes_    = saturating_mib_to_bytes(cfg_.min_system_free_mb);

#if FLINT_HAS_NVML_HEADER && defined(__linux__)
    impl_->lib_handle = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!impl_->lib_handle) {
        impl_->lib_handle = ::dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!impl_->lib_handle) {
        nvml_ready_ = false;
        return Status::Ok(); // Graceful fallback on CPU-only Linux hosts
    }

    impl_->fn_init         = Impl::load_sym<Impl::FnInitV2>(impl_->lib_handle, "nvmlInit_v2");
    impl_->fn_shutdown     = Impl::load_sym<Impl::FnShutdown>(impl_->lib_handle, "nvmlShutdown");
    impl_->fn_get_handle   = Impl::load_sym<Impl::FnGetHandleV2>(impl_->lib_handle, "nvmlDeviceGetHandleByIndex_v2");
    impl_->fn_get_name     = Impl::load_sym<Impl::FnGetName>(impl_->lib_handle, "nvmlDeviceGetName");
    impl_->fn_get_mem      = Impl::load_sym<Impl::FnGetMemInfo>(impl_->lib_handle, "nvmlDeviceGetMemoryInfo");
    impl_->fn_get_util     = Impl::load_sym<Impl::FnGetUtil>(impl_->lib_handle, "nvmlDeviceGetUtilizationRates");
    impl_->fn_get_temp     = Impl::load_sym<Impl::FnGetTemp>(impl_->lib_handle, "nvmlDeviceGetTemperature");
    impl_->fn_get_power    = Impl::load_sym<Impl::FnGetPower>(impl_->lib_handle, "nvmlDeviceGetPowerUsage");
    impl_->fn_get_procs    = Impl::load_sym<Impl::FnGetComputeProcs>(impl_->lib_handle, "nvmlDeviceGetComputeRunningProcesses_v3");
    if (!impl_->fn_get_procs) {
        impl_->fn_get_procs = Impl::load_sym<Impl::FnGetComputeProcs>(impl_->lib_handle, "nvmlDeviceGetComputeRunningProcesses_v2");
    }
    impl_->fn_get_proc_util = Impl::load_sym<Impl::FnGetProcUtil>(impl_->lib_handle, "nvmlDeviceGetProcessUtilization");
    impl_->fn_error_string  = Impl::load_sym<Impl::FnErrorString>(impl_->lib_handle, "nvmlErrorString");

    if (!impl_->fn_init || !impl_->fn_shutdown || !impl_->fn_get_handle || !impl_->fn_get_mem) {
        ::dlclose(impl_->lib_handle);
        impl_->lib_handle = nullptr;
        nvml_ready_ = false;
        return Status::Error(StatusCode::RUNTIME_ERROR, "NVML library missing required symbols");
    }

    nvmlReturn_t rc = impl_->fn_init();
    if (rc != NVML_SUCCESS) {
        const char* msg = impl_->fn_error_string ? impl_->fn_error_string(rc) : "nvmlInit_v2 failed";
        ::dlclose(impl_->lib_handle);
        impl_->lib_handle = nullptr;
        nvml_ready_ = false;
        return Status::Error(StatusCode::RUNTIME_ERROR, std::string("NVML init failed: ") + msg);
    }

    rc = impl_->fn_get_handle(static_cast<unsigned int>(cfg_.device_id), &impl_->device);
    if (rc != NVML_SUCCESS) {
        const char* msg = impl_->fn_error_string ? impl_->fn_error_string(rc) : "nvmlDeviceGetHandleByIndex_v2 failed";
        impl_->fn_shutdown();
        ::dlclose(impl_->lib_handle);
        impl_->lib_handle = nullptr;
        nvml_ready_ = false;
        return Status::Error(StatusCode::RUNTIME_ERROR, std::string("NVML device handle failed: ") + msg);
    }

    nvml_ready_ = true;
#else
    nvml_ready_ = false;
#endif
    return Status::Ok();
}

void NvmlGuard::shutdown() {
#if FLINT_HAS_NVML_HEADER && defined(__linux__)
    if (nvml_ready_ && impl_ && impl_->fn_shutdown) {
        impl_->fn_shutdown();
    }
    if (impl_ && impl_->lib_handle) {
        ::dlclose(impl_->lib_handle);
        impl_->lib_handle = nullptr;
    }
    if (impl_) {
        impl_->device = nullptr;
    }
#endif
    nvml_ready_ = false;
}

GpuSnapshot NvmlGuard::query() const {
    GpuSnapshot snap;
    snap.device_id = cfg_.device_id;
    snap.nvml_available = nvml_ready_;

#if FLINT_HAS_NVML_HEADER && defined(__linux__)
    if (!nvml_ready_ || !impl_ || !impl_->device) {
        return snap;
    }

    if (impl_->fn_get_name) {
        char name_buf[128]{};
        if (impl_->fn_get_name(impl_->device, name_buf, sizeof(name_buf)) == NVML_SUCCESS) {
            snap.device_name = name_buf;
        }
    }

    if (impl_->fn_get_mem) {
        nvmlMemory_t mem{};
        if (impl_->fn_get_mem(impl_->device, &mem) == NVML_SUCCESS) {
            snap.total_vram_bytes = static_cast<u64>(mem.total);
            snap.used_vram_bytes  = static_cast<u64>(mem.used);
            snap.free_vram_bytes  = static_cast<u64>(mem.free);
        }
    }

    if (impl_->fn_get_util) {
        nvmlUtilization_t util{};
        if (impl_->fn_get_util(impl_->device, &util) == NVML_SUCCESS) {
            snap.gpu_util_pct = static_cast<u32>(util.gpu);
            snap.mem_util_pct = static_cast<u32>(util.memory);
        }
    }

    if (impl_->fn_get_temp) {
        unsigned int temp = 0;
        if (impl_->fn_get_temp(impl_->device, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
            snap.temperature_c = static_cast<u32>(temp);
        }
    }

    if (impl_->fn_get_power) {
        unsigned int mw = 0;
        if (impl_->fn_get_power(impl_->device, &mw) == NVML_SUCCESS) {
            snap.power_mw = static_cast<u32>(mw);
        }
    }

    if (impl_->fn_get_procs) {
        unsigned int count = 0;
        nvmlReturn_t rc = impl_->fn_get_procs(impl_->device, &count, nullptr);
        if ((rc == NVML_ERROR_INSUFFICIENT_SIZE || rc == NVML_SUCCESS) && count > 0) {
            count += 8; // small slack for concurrent process launches
            std::vector<nvmlProcessInfo_t> raw(count);
            rc = impl_->fn_get_procs(impl_->device, &count, raw.data());
            if (rc == NVML_SUCCESS) {
                const u32 self_pid = current_pid();
                snap.processes.reserve(count);
                for (unsigned int i = 0; i < count; ++i) {
                    const u64 used = (raw[i].usedGpuMemory == static_cast<unsigned long long>(NVML_VALUE_NOT_AVAILABLE))
                                         ? 0ULL
                                         : static_cast<u64>(raw[i].usedGpuMemory);
                    const bool is_self = (raw[i].pid == self_pid);
                    snap.processes.push_back(GpuProcessInfo{raw[i].pid, used, is_self});
                    if (is_self) {
                        snap.self_vram_bytes += used;
                    } else {
                        snap.other_vram_bytes += used;
                        ++snap.other_process_count;
                    }
                }
            }
        }
    }

    if (impl_->fn_get_proc_util) {
        const auto now_us = static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        // Query recent 1.5s window so stale historical spikes never trigger false yields.
        const unsigned long long window_us = 1500000ULL;
        const unsigned long long since_us = (now_us > window_us) ? (now_us - window_us) : 0ULL;

        unsigned int sample_count = 0;
        nvmlReturn_t rc = impl_->fn_get_proc_util(impl_->device, nullptr, &sample_count, since_us);
        if (rc == NVML_ERROR_NOT_FOUND || (rc == NVML_SUCCESS && sample_count == 0)) {
            snap.per_process_util_available = true;
            snap.self_sm_util_pct = 0;
            snap.other_sm_util_pct = 0;
        } else if ((rc == NVML_ERROR_INSUFFICIENT_SIZE || rc == NVML_SUCCESS) && sample_count > 0) {
            sample_count += 16;
            std::vector<nvmlProcessUtilizationSample_t> samples(sample_count);
            rc = impl_->fn_get_proc_util(impl_->device, samples.data(), &sample_count, since_us);
            if (rc == NVML_ERROR_NOT_FOUND) {
                snap.per_process_util_available = true;
                snap.self_sm_util_pct = 0;
                snap.other_sm_util_pct = 0;
            } else if (rc == NVML_SUCCESS) {
                snap.per_process_util_available = true;
                const u32 self_pid = current_pid();
                // Keep the freshest sample per PID within the queried window.
                std::unordered_map<u32, std::pair<u64, u32>> latest_sm_by_pid;
                latest_sm_by_pid.reserve(sample_count);
                for (unsigned int i = 0; i < sample_count; ++i) {
                    const auto& s = samples[i];
                    if (s.pid == 0 || s.smUtil > 100U) continue;
                    const u64 ts = static_cast<u64>(s.timeStamp);
                    const u32 util = static_cast<u32>(s.smUtil);
                    auto it = latest_sm_by_pid.find(static_cast<u32>(s.pid));
                    if (it == latest_sm_by_pid.end() || ts >= it->second.first) {
                        latest_sm_by_pid[static_cast<u32>(s.pid)] = {ts, util};
                    }
                }
                u32 other_sum = 0;
                for (const auto& kv : latest_sm_by_pid) {
                    if (kv.first == self_pid) {
                        snap.self_sm_util_pct = std::min(100U, kv.second.second);
                    } else {
                        other_sum += kv.second.second;
                    }
                }
                snap.other_sm_util_pct = std::min(100U, other_sum);
            }
        }
    }
#endif
    return snap;
}

Status NvmlGuard::check_allocation_allowed(u64 requested_bytes, u64 current_allocated_bytes) const {
    const u64 projected_arena = saturating_add(current_allocated_bytes, requested_bytes);
    if (cfg_.enforce_hard_cap && projected_arena > effective_max_vram_bytes_) {
        std::ostringstream oss;
        oss << "VRAM budget exceeded: requested=" << bytes_to_mib(requested_bytes)
            << " MiB, current_arena=" << bytes_to_mib(current_allocated_bytes)
            << " MiB, projected=" << bytes_to_mib(projected_arena)
            << " MiB > cap=" << bytes_to_mib(effective_max_vram_bytes_) << " MiB";
        return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, oss.str());
    }

    if (nvml_ready_) {
        const GpuSnapshot snap = query();
        const u64 projected_self = saturating_add(snap.self_vram_bytes, requested_bytes);
        if (cfg_.enforce_hard_cap && projected_self > effective_max_vram_bytes_) {
            std::ostringstream oss;
            oss << "NVML self-process VRAM ceiling exceeded: self=" << bytes_to_mib(snap.self_vram_bytes)
                << " MiB + req=" << bytes_to_mib(requested_bytes)
                << " MiB > cap=" << bytes_to_mib(effective_max_vram_bytes_) << " MiB";
            return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, oss.str());
        }
        const u64 required_free = saturating_add(requested_bytes, min_system_free_bytes_);
        if (snap.free_vram_bytes < required_free) {
            std::ostringstream oss;
            oss << "Insufficient GPU headroom for co-located services: free="
                << bytes_to_mib(snap.free_vram_bytes) << " MiB, req="
                << bytes_to_mib(requested_bytes) << " MiB, reserved_headroom="
                << bytes_to_mib(min_system_free_bytes_) << " MiB";
            return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, oss.str());
        }
    }
    return Status::Ok();
}

Status NvmlGuard::assert_within_budget() const {
    if (!nvml_ready_ || !cfg_.enforce_hard_cap) {
        return Status::Ok();
    }
    const GpuSnapshot snap = query();
    if (snap.self_vram_bytes > effective_max_vram_bytes_) {
        std::ostringstream oss;
        oss << "CRITICAL: FlintLM self VRAM (" << bytes_to_mib(snap.self_vram_bytes)
            << " MiB) exceeded hard cap (" << bytes_to_mib(effective_max_vram_bytes_) << " MiB)";
        return Status::Error(StatusCode::VRAM_BUDGET_EXCEEDED, oss.str());
    }
    return Status::Ok();
}

u32 NvmlGuard::yield_if_needed(std::string* reason) const {
    if (!cfg_.enable_yield || !nvml_ready_) {
        return 0;
    }

    const GpuSnapshot snap = query();
    const u32 monitored_util = snap.per_process_util_available
                                   ? snap.other_sm_util_pct
                                   : snap.gpu_util_pct;
    const bool other_busy = snap.per_process_util_available
                                ? (monitored_util >= cfg_.yield_other_util_pct)
                                : ((snap.other_process_count > 0) && (monitored_util >= cfg_.yield_other_util_pct));
    const bool low_headroom = (snap.free_vram_bytes < min_system_free_bytes_);

    if (!other_busy && !low_headroom) {
        return 0;
    }

    u32 sleep_ms = cfg_.yield_sleep_ms;
    if (low_headroom) {
        sleep_ms = std::min(cfg_.max_yield_sleep_ms, std::max(sleep_ms * 4U, 1000U));
    } else if (monitored_util >= 85U) {
        sleep_ms = std::min(cfg_.max_yield_sleep_ms, sleep_ms * 3U);
    } else if (monitored_util >= 70U) {
        sleep_ms = std::min(cfg_.max_yield_sleep_ms, sleep_ms * 2U);
    }

    if (reason) {
        std::ostringstream oss;
        oss << "yielding " << sleep_ms << " ms ("
            << (low_headroom ? "low_free_vram" : "other_gpu_util")
            << ": other_procs=" << snap.other_process_count
            << ", other_sm_util=" << monitored_util << "%"
            << (snap.per_process_util_available ? " [per-pid]" : " [gpu-fallback]")
            << ", gpu_util=" << snap.gpu_util_pct << "%"
            << ", free=" << static_cast<u64>(bytes_to_mib(snap.free_vram_bytes)) << " MiB)";
        *reason = oss.str();
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    yield_count_.fetch_add(1, std::memory_order_relaxed);
    yield_ms_total_.fetch_add(sleep_ms, std::memory_order_relaxed);
    return sleep_ms;
}

std::string NvmlGuard::format_snapshot(const GpuSnapshot& snap) {
    if (!snap.nvml_available) {
        return "GPU[NVML unavailable: CPU-only or driver not loaded]";
    }
    char buf[512];
    if (snap.per_process_util_available) {
        std::snprintf(
            buf, sizeof(buf),
            "GPU[%d: %s] VRAM used=%.2f/%.2f GiB (free=%.2f GiB, self=%.1f MiB, other=%.2f GiB across %u procs) | "
            "util=%u%% (self_sm=%u%%, other_sm=%u%%) mem=%u%% temp=%uC power=%.1fW",
            snap.device_id,
            snap.device_name.empty() ? "Unknown" : snap.device_name.c_str(),
            bytes_to_gib(snap.used_vram_bytes),
            bytes_to_gib(snap.total_vram_bytes),
            bytes_to_gib(snap.free_vram_bytes),
            bytes_to_mib(snap.self_vram_bytes),
            bytes_to_gib(snap.other_vram_bytes),
            snap.other_process_count,
            snap.gpu_util_pct,
            snap.self_sm_util_pct,
            snap.other_sm_util_pct,
            snap.mem_util_pct,
            snap.temperature_c,
            static_cast<double>(snap.power_mw) / 1000.0);
    } else {
        std::snprintf(
            buf, sizeof(buf),
            "GPU[%d: %s] VRAM used=%.2f/%.2f GiB (free=%.2f GiB, self=%.1f MiB, other=%.2f GiB across %u procs) | "
            "util=%u%% mem=%u%% temp=%uC power=%.1fW",
            snap.device_id,
            snap.device_name.empty() ? "Unknown" : snap.device_name.c_str(),
            bytes_to_gib(snap.used_vram_bytes),
            bytes_to_gib(snap.total_vram_bytes),
            bytes_to_gib(snap.free_vram_bytes),
            bytes_to_mib(snap.self_vram_bytes),
            bytes_to_gib(snap.other_vram_bytes),
            snap.other_process_count,
            snap.gpu_util_pct,
            snap.mem_util_pct,
            snap.temperature_c,
            static_cast<double>(snap.power_mw) / 1000.0);
    }
    return std::string(buf);
}

} // namespace flint
