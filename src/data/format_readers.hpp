#pragma once

#include "flint/types.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace flint {

// ============================================================================
// 1. Minimal RFC8259 JSON Value & Parser (Zero External Dependencies)
// ============================================================================
struct JsonValue {
    enum class Type : u8 { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    f64  num_val  = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::vector<std::pair<std::string, JsonValue>> obj_val;

    bool is_null()   const noexcept { return type == Type::Null; }
    bool is_bool()   const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array()  const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    const JsonValue* get(std::string_view key) const noexcept {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::string get_string(std::string_view key, const std::string& def = {}) const {
        const JsonValue* v = get(key);
        return (v != nullptr && v->is_string()) ? v->str_val : def;
    }
};

Status parse_json(std::string_view input, JsonValue& out);
std::string json_escape(std::string_view s);

// Stream top-level objects from a JSON array file ("[ {...}, {...} ]") or JSONL file
Status stream_json_records(const std::string& path,
                           const std::function<bool(const JsonValue&)>& callback);

// ============================================================================
// 2. Zero-Link-Flag Decompression (Pure C++ Snappy + dlopen zlib/zstd)
// ============================================================================
Status decompress_snappy(const u8* src, size_t src_len, std::vector<u8>& dst);
Status decompress_raw_deflate(const u8* src, size_t src_len, size_t expected_uncompressed, std::vector<u8>& dst);
Status decompress_gzip(const u8* src, size_t src_len, size_t expected_uncompressed, std::vector<u8>& dst);
Status decompress_zstd(const u8* src, size_t src_len, size_t expected_uncompressed, std::vector<u8>& dst);

// Pure C++ ZIP entry extractor (supports STORE and DEFLATE via dlopen zlib)
Status extract_zip_entry(const std::string& zip_path,
                         std::string_view entry_suffix,
                         std::string& out_data);

// ============================================================================
// 3. Pure C++20 Native Apache Parquet Reader (Thrift Compact + Snappy/Gzip/Zstd)
// ============================================================================
struct ParquetCell {
    bool is_null = false;
    std::string scalar;              // For BYTE_ARRAY / INT32 / INT64 / FLOAT / DOUBLE (formatted)
    std::vector<std::string> list;   // For repeated/LIST<BYTE_ARRAY> columns
};

struct ParquetRow {
    std::unordered_map<std::string, ParquetCell> cols;

    std::string get_str(const std::string& name) const {
        const auto it = cols.find(name);
        if (it == cols.end() || it->second.is_null) return {};
        return it->second.scalar;
    }
    const std::vector<std::string>& get_list(const std::string& name) const {
        static const std::vector<std::string> empty;
        const auto it = cols.find(name);
        if (it == cols.end() || it->second.is_null) return empty;
        return it->second.list;
    }
};

struct ParquetFileSummary {
    i64 num_rows = 0;
    size_t num_row_groups = 0;
    std::string created_by;
    std::vector<std::string> leaf_columns;
    std::vector<std::string> codecs;
};

// Inspect Parquet footer metadata (schema, row count, compression codecs)
Status inspect_parquet_file(const std::string& path, ParquetFileSummary& out);

// Stream rows for selected leaf column paths (suffix match allowed, e.g. "text" or "choices.text").
// If columns_needed is empty, reads all leaf columns.
Status read_parquet_rows(const std::string& path,
                         const std::vector<std::string>& columns_needed,
                         const std::function<bool(const ParquetRow&)>& on_row);

// Fast single-text-column Parquet streamer (zero map overhead per row, ideal for FineWeb-Edu / Cosmopedia)
Status stream_parquet_text_column(const std::string& path,
                                  const std::string& column_name,
                                  const std::function<bool(std::string&&)>& on_doc);

// ============================================================================
// 4. Unified Multi-Format Corpus Streamer
//    Supports: .parquet, .jsonl, .json, .jsonl.gz, .json.gz, .jsonl.zst, .txt, .fdoc
// ============================================================================
Status stream_documents_from_file(const std::string& path,
                                  const std::string& text_field,
                                  const std::function<bool(std::string&&)>& on_doc);

} // namespace flint
