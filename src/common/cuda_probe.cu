#include "flint/config.hpp"
#include "flint/format.hpp"
#include "flint/kernels.hpp"
#include "flint/model.hpp"
#include "flint/nvml_guard.hpp"
#include "flint/tensor.hpp"
#include "flint/types.hpp"

#include <cstdio>
#include <string>

#include <cuda_runtime.h>

namespace flint {

// Compiled with nvcc to validate all public headers under CUDA C++20 and report
// live CUDA device capability without allocating GPU memory.
std::string probe_cuda_runtime_info(i32 device_id) {
    int driver_ver = 0;
    int runtime_ver = 0;
    int device_count = 0;
    if (cudaDriverGetVersion(&driver_ver) != cudaSuccess ||
        cudaRuntimeGetVersion(&runtime_ver) != cudaSuccess ||
        cudaGetDeviceCount(&device_count) != cudaSuccess ||
        device_count <= 0) {
        return "CUDA Runtime: unavailable";
    }
    if (device_id < 0 || device_id >= device_count) {
        return "CUDA Runtime: invalid device_id";
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return "CUDA Runtime: cudaGetDeviceProperties failed";
    }

    char buf[384];
    std::snprintf(
        buf, sizeof(buf),
        "CUDA Runtime %d.%d (Driver %d.%d) | Device %d: %s (sm_%d%d, %d SMs, L2=%.1f MiB, total=%.2f GiB)",
        runtime_ver / 1000, (runtime_ver % 1000) / 10,
        driver_ver / 1000, (driver_ver % 1000) / 10,
        device_id, prop.name, prop.major, prop.minor,
        prop.multiProcessorCount,
        static_cast<double>(prop.l2CacheSize) / static_cast<double>(MiB),
        static_cast<double>(prop.totalGlobalMem) / static_cast<double>(GiB));
    return std::string(buf);
}

} // namespace flint
