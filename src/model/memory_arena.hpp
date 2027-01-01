#pragma once

#include "flint/nvml_guard.hpp"
#include "flint/tensor.hpp"
#include "flint/types.hpp"

#include <string>
#include <vector>

namespace flint {

enum class VramCategory : u8 {
    WeightsBF16 = 0,
    MasterFP32  = 1,
    GradsFP32   = 2,
    OptimizerMV = 3,
    Activations = 4,
    KVCache     = 5,
    Workspace   = 6
};

struct AllocationRecord {
    std::string  name;
    VramCategory category = VramCategory::Workspace;
    u64          offset   = 0;
    u64          bytes    = 0;
};

// Static GPU memory arena with strict NVML budget enforcement (<= 15 GiB hard cap).
// Supports two-phase planning (plan_alloc) followed by a single cudaMalloc commit,
// plus scratch mark/reset for zero-fragmentation temporary workspace reuse.
class MemoryArena {
public:
    MemoryArena() = default;
    ~MemoryArena();

    MemoryArena(const MemoryArena&) = delete;
    MemoryArena& operator=(const MemoryArena&) = delete;

    // Reserve a single contiguous GPU pool after validating against NvmlGuard.
    Status init(u64 capacity_bytes, const NvmlGuard* guard = nullptr, bool zero_init = true);
    void release();

    // Allocate aligned bytes from the pre-reserved pool. Never calls cudaMalloc.
    Status allocate(const std::string& name, VramCategory category, u64 bytes, void** out_ptr);

    // Convenience TensorView allocator from the arena.
    Status alloc_tensor(const std::string& name, VramCategory category, DType dt,
                        u64 d0, u64 d1, u64 d2, u64 d3, TensorView& out_view);

    // Mark/reset high-water scratch area (top of linear arena).
    u64  mark() const noexcept { return offset_; }
    void reset_to(u64 saved_offset) noexcept;

    bool is_initialized() const noexcept { return base_ != nullptr; }
    u64  capacity_bytes() const noexcept { return capacity_bytes_; }
    u64  used_bytes() const noexcept { return offset_; }
    u64  peak_bytes() const noexcept { return peak_bytes_; }
    u64  remaining_bytes() const noexcept { return capacity_bytes_ >= offset_ ? (capacity_bytes_ - offset_) : 0; }

    const VramAllocationBreakdown& breakdown() const noexcept { return breakdown_; }
    const std::vector<AllocationRecord>& records() const noexcept { return records_; }

    std::string format_report(const std::string& title = "FlintLM Static MemoryArena") const;

private:
    void add_breakdown(VramCategory cat, u64 bytes) noexcept;

    u8* base_           = nullptr;
    u64 capacity_bytes_ = 0;
    u64 offset_         = 0;
    u64 peak_bytes_     = 0;
    VramAllocationBreakdown breakdown_{};
    std::vector<AllocationRecord> records_;
};

// Dry-run planner helper: computes exact 256B-aligned static VRAM requirements before cudaMalloc.
class ArenaPlanner {
public:
    u64 add(VramCategory category, u64 bytes) noexcept {
        const u64 aligned = align_up(bytes, TENSOR_ALIGNMENT);
        const u64 off = total_;
        total_ += aligned;
        switch (category) {
            case VramCategory::WeightsBF16: breakdown_.weights_bf16_bytes += aligned; break;
            case VramCategory::MasterFP32:  breakdown_.master_fp32_bytes  += aligned; break;
            case VramCategory::GradsFP32:   breakdown_.grads_fp32_bytes   += aligned; break;
            case VramCategory::OptimizerMV: breakdown_.optimizer_mv_bytes += aligned; break;
            case VramCategory::Activations: breakdown_.activations_bytes  += aligned; break;
            case VramCategory::KVCache:     breakdown_.kv_cache_bytes     += aligned; break;
            case VramCategory::Workspace:   breakdown_.workspace_bytes    += aligned; break;
        }
        return off;
    }

    u64 total_bytes() const noexcept { return total_; }
    const VramAllocationBreakdown& breakdown() const noexcept { return breakdown_; }

private:
    u64 total_ = 0;
    VramAllocationBreakdown breakdown_{};
};

} // namespace flint
