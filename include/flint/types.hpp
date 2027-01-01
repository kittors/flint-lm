#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#if defined(__CUDACC__) || defined(FLINT_HAS_CUDA)
  #if defined(__has_include)
    #if __has_include(<cuda_runtime_api.h>) && __has_include(<cuda_bf16.h>)
      #include <cuda_runtime_api.h>
      #include <cuda_bf16.h>
      #define FLINT_CUDA_TYPES_AVAILABLE 1
    #endif
  #else
    #include <cuda_runtime_api.h>
    #include <cuda_bf16.h>
    #define FLINT_CUDA_TYPES_AVAILABLE 1
  #endif
#endif

#ifndef FLINT_CUDA_TYPES_AVAILABLE
  #define FLINT_CUDA_TYPES_AVAILABLE 0
  struct CUstream_st;
  using cudaStream_t = CUstream_st*;
#endif

#if defined(__CUDACC__)
  #define FLINT_HD __host__ __device__
#else
  #define FLINT_HD
#endif

namespace flint {

using u8  = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8  = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

#if FLINT_CUDA_TYPES_AVAILABLE
using bf16 = __nv_bfloat16;
#else
struct alignas(2) bf16 {
    u16 x = 0;
};
#endif

static_assert(sizeof(bf16) == 2, "flint::bf16 must be exactly 2 bytes");

// ============================================================================
// Global Safety & Architecture Constants
// ============================================================================
inline constexpr u64 MiB = 1024ULL * 1024ULL;
inline constexpr u64 GiB = 1024ULL * 1024ULL * 1024ULL;

// Shared production host safety ceiling: strictly <= 15 GiB by default.
inline constexpr u64 HARD_VRAM_LIMIT_MB    = 15360ULL; // 15 GiB
inline constexpr u64 HARD_VRAM_LIMIT_BYTES = HARD_VRAM_LIMIT_MB * MiB;
inline constexpr u64 DEFAULT_VRAM_BUDGET_MB    = 14336ULL; // 14 GiB safe target
inline constexpr u64 DEFAULT_VRAM_BUDGET_BYTES = DEFAULT_VRAM_BUDGET_MB * MiB;

inline constexpr u32 DEFAULT_VOCAB_SIZE = 32768U;
inline constexpr u32 KV_BLOCK_SIZE      = 16U;
inline constexpr u64 TENSOR_ALIGNMENT   = 256ULL;

// ============================================================================
// Fixed Special Token IDs (Immutable Contract Across Data/Tokenizer/Engine)
// ============================================================================
namespace special_tokens {
inline constexpr u16 EOT        = 0; // <|endoftext|>
inline constexpr u16 PAD        = 1; // <|pad|>
inline constexpr u16 IM_START   = 2; // <|im_start|>
inline constexpr u16 IM_END     = 3; // <|im_end|>
inline constexpr u16 SYSTEM     = 4; // <|system|>
inline constexpr u16 USER       = 5; // <|user|>
inline constexpr u16 ASSISTANT  = 6; // <|assistant|>
inline constexpr u16 RESERVED_7 = 7; // <|reserved_7|>

inline constexpr u32 NUM_SPECIAL  = 8;
inline constexpr i32 IGNORE_INDEX = -100;

inline constexpr std::array<std::string_view, NUM_SPECIAL> NAMES = {
    "<|endoftext|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|reserved_7|>"
};
} // namespace special_tokens

// ============================================================================
// Data Types
// ============================================================================
enum class DType : u32 {
    FP32   = 0,
    BF16   = 1,
    FP16   = 2,
    INT8   = 3, // Per-channel INT8 symmetric quantization
    W4A16  = 4, // Group-wise 4-bit weight (8x uint4 packed per uint32) + BF16 scales
    UINT16 = 5, // Token IDs in .fbin shards
    INT32  = 6,
    UINT8  = 7,
    UINT32 = 8
};

inline constexpr const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:   return "fp32";
        case DType::BF16:   return "bf16";
        case DType::FP16:   return "fp16";
        case DType::INT8:   return "int8";
        case DType::W4A16:  return "w4a16";
        case DType::UINT16: return "uint16";
        case DType::INT32:  return "int32";
        case DType::UINT8:  return "uint8";
        case DType::UINT32: return "uint32";
    }
    return "unknown";
}

inline constexpr u32 dtype_bits(DType dt) noexcept {
    switch (dt) {
        case DType::FP32:   return 32;
        case DType::BF16:   return 16;
        case DType::FP16:   return 16;
        case DType::INT8:   return 8;
        case DType::W4A16:  return 4;
        case DType::UINT16: return 16;
        case DType::INT32:  return 32;
        case DType::UINT8:  return 8;
        case DType::UINT32: return 32;
    }
    return 0;
}

inline constexpr u64 dtype_bytes_for_numel(DType dt, u64 numel) noexcept {
    if (dt == DType::W4A16) {
        return (numel + 1ULL) / 2ULL;
    }
    return numel * static_cast<u64>(dtype_bits(dt) / 8U);
}

// Host-safe BF16 <-> FP32 conversion (round-to-nearest-even)
inline u16 float_to_bf16_bits(float v) noexcept {
    const u32 bits = std::bit_cast<u32>(v);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<u16>((bits >> 16) | 0x0040U); // quiet NaN
    }
    const u32 lsb = (bits >> 16) & 1U;
    const u32 rounded = bits + 0x7FFFU + lsb;
    return static_cast<u16>(rounded >> 16);
}

inline float bf16_bits_to_float(u16 bits) noexcept {
    const u32 f32_bits = static_cast<u32>(bits) << 16;
    return std::bit_cast<float>(f32_bits);
}

inline bf16 float_to_bf16(float v) noexcept {
    const u16 bits = float_to_bf16_bits(v);
#if FLINT_CUDA_TYPES_AVAILABLE
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __nv_bfloat16(raw);
#else
    return bf16{bits};
#endif
}

inline float bf16_to_float(bf16 v) noexcept {
#if FLINT_CUDA_TYPES_AVAILABLE
    const __nv_bfloat16_raw raw(v);
    return bf16_bits_to_float(raw.x);
#else
    return bf16_bits_to_float(v.x);
#endif
}

// ============================================================================
// Status & Error Handling
// ============================================================================
enum class StatusCode : i32 {
    OK = 0,
    INVALID_ARGUMENT = 1,
    IO_ERROR = 2,
    FORMAT_ERROR = 3,
    VRAM_BUDGET_EXCEEDED = 4,
    CUDA_ERROR = 5,
    NOT_IMPLEMENTED = 6,
    RUNTIME_ERROR = 7
};

struct Status {
    StatusCode code = StatusCode::OK;
    std::string message;

    bool ok() const noexcept { return code == StatusCode::OK; }
    static Status Ok() { return Status{StatusCode::OK, {}}; }
    static Status Error(StatusCode c, std::string msg) {
        return Status{c, std::move(msg)};
    }
};

inline constexpr u64 align_up(u64 value, u64 alignment = TENSOR_ALIGNMENT) noexcept {
    return (value + alignment - 1ULL) & ~(alignment - 1ULL);
}

#if FLINT_CUDA_TYPES_AVAILABLE
#define FLINT_CUDA_CHECK(expr)                                                     \
    do {                                                                           \
        cudaError_t _flint_err = (expr);                                           \
        if (_flint_err != cudaSuccess) {                                           \
            std::fprintf(stderr, "[FlintLM][CUDA ERROR] %s:%d: %s (%d) in %s\n",   \
                         __FILE__, __LINE__, cudaGetErrorString(_flint_err),       \
                         static_cast<int>(_flint_err), #expr);                     \
            std::abort();                                                          \
        }                                                                          \
    } while (0)
#endif

} // namespace flint
