#pragma once

#include "flint/config.hpp"
#include "flint/types.hpp"

#include <cstring>
#include <string>

namespace flint {

// ============================================================================
// 1. .fbin Token Shard Binary Format (64B Header + uint16_t[] tokens)
// ============================================================================
inline constexpr char FBIN_MAGIC[8]     = {'F','L','N','T','B','I','N','1'};
inline constexpr u32  FBIN_VERSION      = 1U;
inline constexpr u32  FBIN_DTYPE_UINT16 = 1U;

enum FbinFlags : u32 {
    FBIN_FLAG_NONE           = 0U,
    FBIN_FLAG_DOC_BOUNDARIES = 1U << 0,
    FBIN_FLAG_SFT_PACKED     = 1U << 1
};

#pragma pack(push, 1)
struct FbinHeader {
    char magic[8];      // "FLNTBIN1"
    u32  version;       // 1
    u32  vocab_size;    // 32768
    u64  num_tokens;    // Number of uint16_t token IDs following this header
    u32  dtype;         // 1 = uint16_t
    u32  flags;         // FbinFlags bitmask
    u8   reserved[32];  // Zero-filled
};
#pragma pack(pop)
static_assert(sizeof(FbinHeader) == 64, "FbinHeader must be exactly 64 bytes");

inline FbinHeader make_fbin_header(u64 num_tokens, u32 vocab_size = DEFAULT_VOCAB_SIZE, u32 flags = 0) noexcept {
    FbinHeader h{};
    std::memcpy(h.magic, FBIN_MAGIC, 8);
    h.version    = FBIN_VERSION;
    h.vocab_size = vocab_size;
    h.num_tokens = num_tokens;
    h.dtype      = FBIN_DTYPE_UINT16;
    h.flags      = flags;
    return h;
}

inline Status validate_fbin_header(const FbinHeader& h, u64 file_size_bytes = 0) {
    if (std::memcmp(h.magic, FBIN_MAGIC, 8) != 0) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .fbin magic (expected FLNTBIN1)");
    }
    if (h.version != FBIN_VERSION) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Unsupported .fbin version");
    }
    if (h.dtype != FBIN_DTYPE_UINT16) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Unsupported .fbin dtype (expected 1=uint16)");
    }
    if (h.vocab_size == 0 || h.vocab_size > 65536U) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .fbin vocab_size");
    }
    if (file_size_bytes != 0) {
        const u64 expected = sizeof(FbinHeader) + h.num_tokens * sizeof(u16);
        if (file_size_bytes < expected) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Truncated .fbin shard file");
        }
    }
    return Status::Ok();
}

// ============================================================================
// 2. .ftok Byte-Level BPE Tokenizer Binary Format
//
// File layout (little-endian):
//   [0..63]                                  : FtokHeader (64 bytes)
//   [64 .. +num_merges*16)                   : FtokMergeRule[num_merges]
//   [... .. +vocab_size*8)                   : FtokVocabEntry[vocab_size]
//   [... .. +vocab_table_bytes)              : uint8_t raw token byte table
// ============================================================================
inline constexpr char FTOK_MAGIC[8] = {'F','L','N','T','T','O','K','1'};
inline constexpr u32  FTOK_VERSION  = 1U;

enum FtokFlags : u32 {
    FTOK_FLAG_BYTE_LEVEL = 1U << 0
};

enum FtokEntryFlags : u16 {
    FTOK_ENTRY_NORMAL   = 0U,
    FTOK_ENTRY_SPECIAL  = 1U << 0,
    FTOK_ENTRY_RAW_BYTE = 1U << 1
};

#pragma pack(push, 1)
struct FtokHeader {
    char magic[8];          // "FLNTTOK1"
    u32  version;           // 1
    u32  vocab_size;        // e.g. 32768
    u32  num_merges;        // Number of BPE merge rules
    u32  num_special;       // 8 (IDs 0..7 reserved per special_tokens contract)
    u32  flags;             // FtokFlags bitmask
    u32  vocab_table_bytes; // Total bytes in trailing vocab byte pool
    u8   reserved[32];      // Zero-filled
};

struct FtokMergeRule {
    u32 left_id;
    u32 right_id;
    u32 merged_id;
    u32 rank; // Lower rank merges first (0 .. num_merges-1)
};

struct FtokVocabEntry {
    u32 offset; // Byte offset into trailing vocab byte table
    u16 length; // Byte length of this token
    u16 flags;  // FtokEntryFlags
};
#pragma pack(pop)

static_assert(sizeof(FtokHeader) == 64, "FtokHeader must be exactly 64 bytes");
static_assert(sizeof(FtokMergeRule) == 16, "FtokMergeRule must be exactly 16 bytes");
static_assert(sizeof(FtokVocabEntry) == 8, "FtokVocabEntry must be exactly 8 bytes");

inline Status validate_ftok_header(const FtokHeader& h, u64 file_size_bytes = 0) {
    if (std::memcmp(h.magic, FTOK_MAGIC, 8) != 0) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .ftok magic (expected FLNTTOK1)");
    }
    if (h.version != FTOK_VERSION) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Unsupported .ftok version");
    }
    if (h.num_special < special_tokens::NUM_SPECIAL || h.vocab_size < h.num_special) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .ftok vocab/special token counts");
    }
    if (file_size_bytes != 0) {
        const u64 expected = sizeof(FtokHeader)
            + static_cast<u64>(h.num_merges) * sizeof(FtokMergeRule)
            + static_cast<u64>(h.vocab_size) * sizeof(FtokVocabEntry)
            + static_cast<u64>(h.vocab_table_bytes);
        if (file_size_bytes < expected) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Truncated .ftok file");
        }
    }
    return Status::Ok();
}

// ============================================================================
// 3. .flint Unified Model Weight Format (BF16 / INT8 / W4A16, mmap zero-copy)
//
// File layout (little-endian, 256-byte aligned payloads):
//   [0..127]                                 : FlintHeader (128 bytes)
//   [128 .. 128 + num_tensors*128)           : FlintTensorEntry[num_tensors]
//   [data_offset .. total_file_bytes)        : 256B-aligned raw tensor blobs
//
// Canonical Tensor Names:
//   - "embed.weight"                         : [vocab_size, d_model] (BF16; tied lm_head)
//   - "layers.{i}.attn_norm.weight"          : [d_model] (BF16)
//   - "layers.{i}.attn.wq.weight"            : [n_heads*head_dim, d_model] (BF16/INT8/W4A16)
//   - "layers.{i}.attn.wk.weight"            : [n_kv_heads*head_dim, d_model]
//   - "layers.{i}.attn.wv.weight"            : [n_kv_heads*head_dim, d_model]
//   - "layers.{i}.attn.wo.weight"            : [d_model, n_heads*head_dim]
//   - "layers.{i}.attn.q_norm.weight"        : [head_dim] (BF16, per-head RMSNorm)
//   - "layers.{i}.attn.k_norm.weight"        : [head_dim] (BF16, per-head RMSNorm)
//   - "layers.{i}.ffn_norm.weight"           : [d_model] (BF16)
//   - "layers.{i}.ffn.w_gate.weight"         : [d_ff, d_model]
//   - "layers.{i}.ffn.w_up.weight"           : [d_ff, d_model]
//   - "layers.{i}.ffn.w_down.weight"         : [d_model, d_ff]
//   - "final_norm.weight"                    : [d_model] (BF16)
//   - Quantized linear auxiliary tensors:
//       INT8 per-channel : "<prefix>.weight" (INT8 [N, K]) + "<prefix>.scale" (FP32 [N])
//       W4A16 group-128  : "<prefix>.weight" (UINT32 [N, K/8], 8x uint4 packed)
//                          + "<prefix>.scale" (BF16 [N, K/group_size])
//                          + optional "<prefix>.zero" (BF16 [N, K/group_size], omit => symmetric zero=8)
// ============================================================================
inline constexpr char FLINT_WEIGHT_MAGIC[8] = {'F','L','I','N','T','W','0','1'};
inline constexpr u32  FLINT_WEIGHT_VERSION  = 1U;

enum FlintArchFlags : u32 {
    FLINT_ARCH_QK_NORM        = 1U << 0,
    FLINT_ARCH_TIE_EMBEDDINGS = 1U << 1
};

#pragma pack(push, 1)
struct FlintHeader {
    char magic[8];          // "FLINTW01"
    u32  version;           // 1
    u32  weight_dtype;      // DType::BF16 (1), INT8 (3), W4A16 (4), FP32 (0)
    u32  quant_group_size;  // 0 for BF16/INT8, 128 (or 64) for W4A16
    u32  num_tensors;       // Number of FlintTensorEntry descriptors
    u32  vocab_size;
    u32  d_model;
    u32  n_layers;
    u32  n_heads;
    u32  n_kv_heads;
    u32  head_dim;
    u32  d_ff;
    u32  max_seq_len;
    f32  rope_theta;
    f32  rms_norm_eps;
    u32  arch_flags;        // FlintArchFlags
    u32  reserved0;         // Alignment padding so data_offset is 8B-aligned
    u64  data_offset;       // Absolute file offset of tensor blob section (256B aligned)
    u64  total_file_bytes;  // Full file length for truncation check
    u8   reserved[40];      // Zero-filled
};

struct FlintTensorEntry {
    char name[64];          // NUL-terminated canonical tensor name
    u32  dtype;             // DType
    u32  ndim;              // 1..4
    u64  shape[4];          // Tensor dimensions (Row-Major)
    u64  byte_offset;       // Offset relative to FlintHeader::data_offset (256B aligned)
    u64  byte_size;         // Raw byte length
    u32  quant_group_size;  // 0 if unquantized or per-channel
    u32  reserved;          // 0
};
#pragma pack(pop)

static_assert(sizeof(FlintHeader) == 128, "FlintHeader must be exactly 128 bytes");
static_assert(sizeof(FlintTensorEntry) == 128, "FlintTensorEntry must be exactly 128 bytes");

inline FlintHeader make_flint_header(const ModelConfig& cfg, DType weight_dtype, u32 quant_group_size, u32 num_tensors) noexcept {
    FlintHeader h{};
    std::memcpy(h.magic, FLINT_WEIGHT_MAGIC, 8);
    h.version          = FLINT_WEIGHT_VERSION;
    h.weight_dtype     = static_cast<u32>(weight_dtype);
    h.quant_group_size = quant_group_size;
    h.num_tensors      = num_tensors;
    h.vocab_size       = cfg.vocab_size;
    h.d_model          = cfg.d_model;
    h.n_layers         = cfg.n_layers;
    h.n_heads          = cfg.n_heads;
    h.n_kv_heads       = cfg.n_kv_heads;
    h.head_dim         = cfg.head_dim;
    h.d_ff             = cfg.d_ff;
    h.max_seq_len      = cfg.max_seq_len;
    h.rope_theta       = cfg.rope_theta;
    h.rms_norm_eps     = cfg.rms_norm_eps;
    h.arch_flags       = (cfg.use_qk_norm ? FLINT_ARCH_QK_NORM : 0U)
                       | (cfg.tie_embeddings ? FLINT_ARCH_TIE_EMBEDDINGS : 0U);
    h.data_offset      = align_up(sizeof(FlintHeader) + static_cast<u64>(num_tensors) * sizeof(FlintTensorEntry),
                                  TENSOR_ALIGNMENT);
    return h;
}

inline ModelConfig model_config_from_header(const FlintHeader& h) {
    ModelConfig cfg;
    cfg.vocab_size     = h.vocab_size;
    cfg.d_model        = h.d_model;
    cfg.n_layers       = h.n_layers;
    cfg.n_heads        = h.n_heads;
    cfg.n_kv_heads     = h.n_kv_heads;
    cfg.head_dim       = h.head_dim;
    cfg.d_ff           = h.d_ff;
    cfg.max_seq_len    = h.max_seq_len;
    cfg.rope_theta     = h.rope_theta;
    cfg.rms_norm_eps   = h.rms_norm_eps;
    cfg.use_qk_norm    = (h.arch_flags & FLINT_ARCH_QK_NORM) != 0U;
    cfg.tie_embeddings = (h.arch_flags & FLINT_ARCH_TIE_EMBEDDINGS) != 0U;
    cfg.name           = (cfg.n_layers >= 32) ? "flint-320m" : "flint-125m";
    return cfg;
}

inline Status validate_flint_header(const FlintHeader& h, u64 file_size_bytes = 0) {
    if (std::memcmp(h.magic, FLINT_WEIGHT_MAGIC, 8) != 0) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid .flint magic (expected FLINTW01)");
    }
    if (h.version != FLINT_WEIGHT_VERSION) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Unsupported .flint weight version");
    }
    if ((h.data_offset % TENSOR_ALIGNMENT) != 0) {
        return Status::Error(StatusCode::FORMAT_ERROR, ".flint data_offset must be 256-byte aligned");
    }
    if (file_size_bytes != 0 && file_size_bytes < h.total_file_bytes) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Truncated .flint weight file");
    }
    return Status::Ok();
}

// ============================================================================
// 4. .fckpt Training Resume Checkpoint Header (256B Header + FP32 master/m/v)
// ============================================================================
inline constexpr char FCKPT_MAGIC[8] = {'F','L','N','T','C','K','P','1'};
inline constexpr u32  FCKPT_VERSION  = 1U;

#pragma pack(push, 1)
struct FckptHeader {
    char magic[8];          // "FLNTCKP1"
    u32  version;           // 1
    u32  step;              // Completed optimizer steps
    u64  tokens_seen;       // Cumulative training tokens processed
    u64  data_cursor;       // Token offset in training stream
    u64  rng_seed;          // Deterministic RNG state
    f32  best_val_loss;
    f32  last_train_loss;
    u64  num_params;        // Total FP32 master parameter elements
    u64  master_offset;     // 256B-aligned offset of FP32 master weights
    u64  opt_m_offset;      // 256B-aligned offset of AdamW first moment m (FP32)
    u64  opt_v_offset;      // 256B-aligned offset of AdamW second moment v (FP32)
    u32  vocab_size;
    u32  d_model;
    u32  n_layers;
    u32  n_heads;
    u32  n_kv_heads;
    u32  head_dim;
    u32  d_ff;
    u32  max_seq_len;
    u8   reserved[144];     // Pad to 256 bytes
};
#pragma pack(pop)
static_assert(sizeof(FckptHeader) == 256, "FckptHeader must be exactly 256 bytes");

} // namespace flint
