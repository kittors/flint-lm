#include "format_readers.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>

namespace flint {

namespace {

// ============================================================================
// Dynamic zlib & libzstd Loaders (Zero extra -lz / -lzstd linker flags!)
// ============================================================================
struct ZlibStream {
    const u8* next_in;
    unsigned int avail_in;
    unsigned long total_in;
    u8* next_out;
    unsigned int avail_out;
    unsigned long total_out;
    const char* msg;
    void* state;
    void* zalloc;
    void* zfree;
    void* opaque;
    int data_type;
    unsigned long adler;
    unsigned long reserved;
};

struct ZlibApi {
    using InflateInit2Fn = int (*)(ZlibStream*, int, const char*, int);
    using InflateFn      = int (*)(ZlibStream*, int);
    using InflateEndFn   = int (*)(ZlibStream*);
    using GzOpenFn       = void* (*)(const char*, const char*);
    using GzReadFn       = int (*)(void*, void*, unsigned int);
    using GzCloseFn      = int (*)(void*);

    void* handle = nullptr;
    InflateInit2Fn inflateInit2_ = nullptr;
    InflateFn      inflate       = nullptr;
    InflateEndFn   inflateEnd    = nullptr;
    GzOpenFn       gzopen        = nullptr;
    GzReadFn       gzread        = nullptr;
    GzCloseFn      gzclose       = nullptr;
    bool loaded = false;

    static const ZlibApi& get() {
        static ZlibApi api;
        static std::once_flag once;
        std::call_once(once, []() {
#if defined(__APPLE__)
            const char* names[] = {"libz.1.dylib", "libz.dylib", "/usr/lib/libz.1.dylib"};
#else
            const char* names[] = {"libz.so.1", "libz.so", "/lib/x86_64-linux-gnu/libz.so.1"};
#endif
            for (const char* n : names) {
                api.handle = ::dlopen(n, RTLD_LAZY | RTLD_LOCAL);
                if (api.handle != nullptr) break;
            }
            if (api.handle != nullptr) {
                api.inflateInit2_ = reinterpret_cast<InflateInit2Fn>(::dlsym(api.handle, "inflateInit2_"));
                api.inflate       = reinterpret_cast<InflateFn>(::dlsym(api.handle, "inflate"));
                api.inflateEnd    = reinterpret_cast<InflateEndFn>(::dlsym(api.handle, "inflateEnd"));
                api.gzopen        = reinterpret_cast<GzOpenFn>(::dlsym(api.handle, "gzopen"));
                api.gzread        = reinterpret_cast<GzReadFn>(::dlsym(api.handle, "gzread"));
                api.gzclose       = reinterpret_cast<GzCloseFn>(::dlsym(api.handle, "gzclose"));
                api.loaded = (api.inflateInit2_ && api.inflate && api.inflateEnd);
            }
        });
        return api;
    }
};

struct ZstdApi {
    using DecompressFn = size_t (*)(void*, size_t, const void*, size_t);
    using IsErrorFn    = unsigned (*)(size_t);
    using GetFrameSzFn = unsigned long long (*)(const void*, size_t);

    void* handle = nullptr;
    DecompressFn decompress = nullptr;
    IsErrorFn    is_error   = nullptr;
    GetFrameSzFn get_frame_content_size = nullptr;
    bool loaded = false;

    static const ZstdApi& get() {
        static ZstdApi api;
        static std::once_flag once;
        std::call_once(once, []() {
#if defined(__APPLE__)
            const char* names[] = {"libzstd.1.dylib", "libzstd.dylib", "/opt/homebrew/lib/libzstd.dylib"};
#else
            const char* names[] = {"libzstd.so.1", "libzstd.so", "/lib/x86_64-linux-gnu/libzstd.so.1"};
#endif
            for (const char* n : names) {
                api.handle = ::dlopen(n, RTLD_LAZY | RTLD_LOCAL);
                if (api.handle != nullptr) break;
            }
            if (api.handle != nullptr) {
                api.decompress = reinterpret_cast<DecompressFn>(::dlsym(api.handle, "ZSTD_decompress"));
                api.is_error   = reinterpret_cast<IsErrorFn>(::dlsym(api.handle, "ZSTD_isError"));
                api.get_frame_content_size = reinterpret_cast<GetFrameSzFn>(
                    ::dlsym(api.handle, "ZSTD_getFrameContentSize"));
                api.loaded = (api.decompress && api.is_error);
            }
        });
        return api;
    }
};

Status inflate_with_window(const u8* src, size_t src_len, int window_bits,
                           size_t expected_hint, std::vector<u8>& dst) {
    const ZlibApi& z = ZlibApi::get();
    if (!z.loaded) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "libz could not be loaded via dlopen");
    }
    ZlibStream zs{};
    zs.next_in = src;
    zs.avail_in = static_cast<unsigned int>(src_len);
    const int rc = z.inflateInit2_(&zs, window_bits, "1.2.11", static_cast<int>(sizeof(ZlibStream)));
    if (rc != 0) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "zlib inflateInit2 failed");
    }

    dst.clear();
    const size_t init_cap = expected_hint > 0 ? expected_hint : std::max<size_t>(src_len * 3, 4096);
    dst.resize(init_cap);

    int status = 0;
    while (true) {
        if (zs.total_out >= dst.size()) {
            dst.resize(dst.size() * 2 + 4096);
        }
        zs.next_out = dst.data() + zs.total_out;
        zs.avail_out = static_cast<unsigned int>(dst.size() - zs.total_out);
        status = z.inflate(&zs, 0);
        if (status == 1) { // Z_STREAM_END
            break;
        }
        if (status != 0) { // error (allow Z_BUF_ERROR only if avail_out==0)
            if (status == -5 && zs.avail_out == 0) {
                continue;
            }
            z.inflateEnd(&zs);
            return Status::Error(StatusCode::FORMAT_ERROR, "zlib inflate stream error");
        }
        if (zs.avail_in == 0 && zs.avail_out > 0) {
            break;
        }
    }
    dst.resize(zs.total_out);
    z.inflateEnd(&zs);
    return Status::Ok();
}

// ============================================================================
// RFC8259 JSON Recursive-Descent Parser
// ============================================================================
void append_utf8_cp(u32 cp, std::string& out) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    Status parse_value(JsonValue& out) {
        skip_ws();
        if (pos_ >= s_.size()) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Unexpected EOF in JSON");
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.bool_val = true;
            return Status::Ok();
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.bool_val = false;
            return Status::Ok();
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return Status::Ok();
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return Status::Error(StatusCode::FORMAT_ERROR, "Unexpected JSON character");
    }

    size_t pos() const noexcept { return pos_; }
    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

private:
    static bool parse_hex4(std::string_view sv, u32& out) {
        if (sv.size() < 4) return false;
        u32 v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = sv[static_cast<size_t>(i)];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<u32>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<u32>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<u32>(10 + c - 'A');
            else return false;
        }
        out = v;
        return true;
    }

    Status parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            return Status::Error(StatusCode::FORMAT_ERROR, "Expected '\"'");
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return Status::Ok();
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) {
                return Status::Error(StatusCode::FORMAT_ERROR, "Unterminated escape in JSON string");
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4 > s_.size()) {
                        return Status::Error(StatusCode::FORMAT_ERROR, "Truncated \\u escape");
                    }
                    u32 cp = 0;
                    if (!parse_hex4(s_.substr(pos_, 4), cp)) {
                        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid hex in \\u escape");
                    }
                    pos_ += 4;
                    if (cp >= 0xD800U && cp <= 0xDBFFU && pos_ + 6 <= s_.size() &&
                        s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        u32 low = 0;
                        if (parse_hex4(s_.substr(pos_ + 2, 4), low) && low >= 0xDC00U && low <= 0xDFFFU) {
                            pos_ += 6;
                            cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
                        }
                    }
                    append_utf8_cp(cp, out);
                    break;
                }
                default:
                    out.push_back(esc);
                    break;
            }
        }
        return Status::Error(StatusCode::FORMAT_ERROR, "Unterminated JSON string");
    }

    Status parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string num_str(s_.substr(start, pos_ - start));
        char* endptr = nullptr;
        out.num_val = std::strtod(num_str.c_str(), &endptr);
        out.type = JsonValue::Type::Number;
        return Status::Ok();
    }

    Status parse_array(JsonValue& out) {
        ++pos_; // '['
        out.type = JsonValue::Type::Array;
        out.arr_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return Status::Ok();
        }
        while (pos_ < s_.size()) {
            JsonValue elem;
            Status st = parse_value(elem);
            if (!st.ok()) return st;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return Status::Ok();
            }
            return Status::Error(StatusCode::FORMAT_ERROR, "Expected ',' or ']' in JSON array");
        }
        return Status::Error(StatusCode::FORMAT_ERROR, "Unterminated JSON array");
    }

    Status parse_object(JsonValue& out) {
        ++pos_; // '{'
        out.type = JsonValue::Type::Object;
        out.obj_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return Status::Ok();
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            Status st = parse_string(key);
            if (!st.ok()) return st;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                return Status::Error(StatusCode::FORMAT_ERROR, "Expected ':' in JSON object");
            }
            ++pos_;
            JsonValue val;
            st = parse_value(val);
            if (!st.ok()) return st;
            out.obj_val.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return Status::Ok();
            }
            return Status::Error(StatusCode::FORMAT_ERROR, "Expected ',' or '}' in JSON object");
        }
        return Status::Error(StatusCode::FORMAT_ERROR, "Unterminated JSON object");
    }

    std::string_view s_;
    size_t pos_ = 0;
};

// Fast single-string-field extractor for flat JSONL (avoids building full DOM for millions of docs)
bool fast_extract_jsonl_text(std::string_view line, std::string_view field, std::string& out) {
    JsonValue v;
    if (!parse_json(line, v).ok() || !v.is_object()) return false;
    const JsonValue* fv = v.get(field);
    if (fv == nullptr || !fv->is_string()) return false;
    out = std::move(fv->str_val);
    return true;
}

inline u16 read_le16(const u8* p) noexcept {
    return static_cast<u16>(p[0]) | (static_cast<u16>(p[1]) << 8);
}
inline u32 read_le32(const u8* p) noexcept {
    return static_cast<u32>(p[0])
         | (static_cast<u32>(p[1]) << 8)
         | (static_cast<u32>(p[2]) << 16)
         | (static_cast<u32>(p[3]) << 24);
}
inline u64 read_le64(const u8* p) noexcept {
    return static_cast<u64>(read_le32(p)) | (static_cast<u64>(read_le32(p + 4)) << 32);
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

// ============================================================================
// Pure C++20 Thrift Compact Protocol Reader (for Apache Parquet Metadata & Pages)
// ============================================================================
class ThriftCompactReader {
public:
    ThriftCompactReader(const u8* data, size_t len) : data_(data), len_(len) {}

    size_t pos() const noexcept { return pos_; }
    bool eof() const noexcept { return pos_ >= len_; }

    bool read_byte(u8& out) {
        if (pos_ >= len_) return false;
        out = data_[pos_++];
        return true;
    }

    bool read_uvarint(u64& out) {
        out = 0;
        u32 shift = 0;
        while (pos_ < len_ && shift < 64) {
            const u8 b = data_[pos_++];
            out |= static_cast<u64>(b & 0x7FU) << shift;
            if ((b & 0x80U) == 0) return true;
            shift += 7;
        }
        return false;
    }

    bool read_zigzag_i64(i64& out) {
        u64 u = 0;
        if (!read_uvarint(u)) return false;
        out = static_cast<i64>((u >> 1) ^ (~(u & 1ULL) + 1ULL));
        return true;
    }

    bool read_zigzag_i32(i32& out) {
        i64 v = 0;
        if (!read_zigzag_i64(v)) return false;
        out = static_cast<i32>(v);
        return true;
    }

    bool read_string(std::string& out) {
        u64 n = 0;
        if (!read_uvarint(n) || pos_ + n > len_) return false;
        out.assign(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return true;
    }

    bool read_field_header(i16& last_field_id, i16& field_id, u8& field_type) {
        u8 b = 0;
        if (!read_byte(b)) return false;
        if (b == 0) {
            field_type = 0; // STOP
            return true;
        }
        field_type = b & 0x0FU;
        const u8 delta = (b >> 4) & 0x0FU;
        if (delta == 0) {
            i64 fid = 0;
            if (!read_zigzag_i64(fid)) return false;
            field_id = static_cast<i16>(fid);
        } else {
            field_id = static_cast<i16>(last_field_id + delta);
        }
        last_field_id = field_id;
        return true;
    }

    bool read_list_header(u8& elem_type, u32& count) {
        u8 b = 0;
        if (!read_byte(b)) return false;
        elem_type = b & 0x0FU;
        const u8 sz4 = (b >> 4) & 0x0FU;
        if (sz4 == 15) {
            u64 n = 0;
            if (!read_uvarint(n)) return false;
            count = static_cast<u32>(n);
        } else {
            count = sz4;
        }
        return true;
    }

    // Skip arbitrary compact Thrift value by type tag (used for unknown/optional fields)
    bool skip_value(u8 ftype) {
        switch (ftype) {
            case 1: // BOOL_TRUE (no payload in struct)
            case 2: // BOOL_FALSE (no payload in struct)
                return true;
            case 3: { // BYTE
                u8 b = 0;
                return read_byte(b);
            }
            case 4: // I16
            case 5: // I32
            case 6: { // I64
                u64 u = 0;
                return read_uvarint(u);
            }
            case 7: { // DOUBLE (8 bytes)
                if (pos_ + 8 > len_) return false;
                pos_ += 8;
                return true;
            }
            case 8: { // BINARY / STRING
                u64 n = 0;
                if (!read_uvarint(n) || pos_ + n > len_) return false;
                pos_ += static_cast<size_t>(n);
                return true;
            }
            case 9:   // LIST
            case 10: { // SET
                u8 et = 0;
                u32 cnt = 0;
                if (!read_list_header(et, cnt)) return false;
                for (u32 i = 0; i < cnt; ++i) {
                    if (et == 1 || et == 2) {
                        u8 b = 0;
                        if (!read_byte(b)) return false;
                    } else if (!skip_value(et)) {
                        return false;
                    }
                }
                return true;
            }
            case 11: { // MAP
                u64 cnt = 0;
                if (!read_uvarint(cnt)) return false;
                if (cnt == 0) return true;
                u8 kv_types = 0;
                if (!read_byte(kv_types)) return false;
                const u8 kt = (kv_types >> 4) & 0x0FU;
                const u8 vt = kv_types & 0x0FU;
                for (u64 i = 0; i < cnt; ++i) {
                    if (kt == 1 || kt == 2) { u8 b; if (!read_byte(b)) return false; }
                    else if (!skip_value(kt)) return false;
                    if (vt == 1 || vt == 2) { u8 b; if (!read_byte(b)) return false; }
                    else if (!skip_value(vt)) return false;
                }
                return true;
            }
            case 12: { // STRUCT
                i16 last_id = 0;
                while (true) {
                    i16 fid = 0;
                    u8 ft = 0;
                    if (!read_field_header(last_id, fid, ft)) return false;
                    if (ft == 0) return true;
                    if (!skip_value(ft)) return false;
                }
            }
            case 13: { // UUID (16 bytes)
                if (pos_ + 16 > len_) return false;
                pos_ += 16;
                return true;
            }
            default:
                return false;
        }
    }

private:
    const u8* data_;
    size_t len_;
    size_t pos_ = 0;
};

// ============================================================================
// Parquet Internal Metadata Structures & Decoders
// ============================================================================
struct PqSchemaElem {
    i32 type = -1;            // -1 if group
    i32 type_length = 0;
    i32 repetition_type = -1; // 0=REQUIRED, 1=OPTIONAL, 2=REPEATED
    std::string name;
    i32 num_children = 0;
};

struct PqLeafSchema {
    std::string full_path;
    i32 physical_type = 6;
    u32 max_def_level = 0;
    u32 max_rep_level = 0;
};

struct PqColMeta {
    i32 type = 6;
    i32 codec = 0;
    i64 num_values = 0;
    i64 total_uncompressed_size = 0;
    i64 total_compressed_size = 0;
    i64 data_page_offset = 0;
    i64 dictionary_page_offset = 0;
    bool has_dict_offset = false;
    std::vector<std::string> path_in_schema;

    std::string dotted_path() const {
        std::string s;
        for (size_t i = 0; i < path_in_schema.size(); ++i) {
            if (i > 0) s.push_back('.');
            s.append(path_in_schema[i]);
        }
        return s;
    }
};

struct PqRowGroup {
    std::vector<PqColMeta> columns;
    i64 num_rows = 0;
};

struct PqFileMeta {
    i32 version = 0;
    std::vector<PqSchemaElem> schema;
    i64 num_rows = 0;
    std::vector<PqRowGroup> row_groups;
    std::string created_by;
};

bool parse_schema_elem(ThriftCompactReader& r, PqSchemaElem& e) {
    i16 last = 0;
    while (true) {
        i16 fid = 0;
        u8 ft = 0;
        if (!r.read_field_header(last, fid, ft)) return false;
        if (ft == 0) return true;
        if (fid == 1 && ft == 5) { if (!r.read_zigzag_i32(e.type)) return false; }
        else if (fid == 2 && ft == 5) { if (!r.read_zigzag_i32(e.type_length)) return false; }
        else if (fid == 3 && ft == 5) { if (!r.read_zigzag_i32(e.repetition_type)) return false; }
        else if (fid == 4 && ft == 8) { if (!r.read_string(e.name)) return false; }
        else if (fid == 5 && ft == 5) { if (!r.read_zigzag_i32(e.num_children)) return false; }
        else { if (!r.skip_value(ft)) return false; }
    }
}

bool parse_col_meta(ThriftCompactReader& r, PqColMeta& m) {
    i16 last = 0;
    while (true) {
        i16 fid = 0;
        u8 ft = 0;
        if (!r.read_field_header(last, fid, ft)) return false;
        if (ft == 0) return true;
        if (fid == 1 && ft == 5) { if (!r.read_zigzag_i32(m.type)) return false; }
        else if (fid == 3 && ft == 9) {
            u8 et = 0; u32 cnt = 0;
            if (!r.read_list_header(et, cnt)) return false;
            m.path_in_schema.resize(cnt);
            for (u32 i = 0; i < cnt; ++i) {
                if (!r.read_string(m.path_in_schema[i])) return false;
            }
        }
        else if (fid == 4 && ft == 5) { if (!r.read_zigzag_i32(m.codec)) return false; }
        else if (fid == 5 && ft == 6) { if (!r.read_zigzag_i64(m.num_values)) return false; }
        else if (fid == 6 && ft == 6) { if (!r.read_zigzag_i64(m.total_uncompressed_size)) return false; }
        else if (fid == 7 && ft == 6) { if (!r.read_zigzag_i64(m.total_compressed_size)) return false; }
        else if (fid == 9 && ft == 6) { if (!r.read_zigzag_i64(m.data_page_offset)) return false; }
        else if (fid == 11 && ft == 6) {
            if (!r.read_zigzag_i64(m.dictionary_page_offset)) return false;
            m.has_dict_offset = true;
        }
        else { if (!r.skip_value(ft)) return false; }
    }
}

bool parse_col_chunk(ThriftCompactReader& r, PqColMeta& out_meta) {
    i16 last = 0;
    while (true) {
        i16 fid = 0;
        u8 ft = 0;
        if (!r.read_field_header(last, fid, ft)) return false;
        if (ft == 0) return true;
        if (fid == 3 && ft == 12) {
            if (!parse_col_meta(r, out_meta)) return false;
        } else {
            if (!r.skip_value(ft)) return false;
        }
    }
}

bool parse_row_group(ThriftCompactReader& r, PqRowGroup& rg) {
    i16 last = 0;
    while (true) {
        i16 fid = 0;
        u8 ft = 0;
        if (!r.read_field_header(last, fid, ft)) return false;
        if (ft == 0) return true;
        if (fid == 1 && ft == 9) {
            u8 et = 0; u32 cnt = 0;
            if (!r.read_list_header(et, cnt)) return false;
            rg.columns.resize(cnt);
            for (u32 i = 0; i < cnt; ++i) {
                if (!parse_col_chunk(r, rg.columns[i])) return false;
            }
        } else if (fid == 3 && ft == 6) {
            if (!r.read_zigzag_i64(rg.num_rows)) return false;
        } else {
            if (!r.skip_value(ft)) return false;
        }
    }
}

bool parse_file_meta(ThriftCompactReader& r, PqFileMeta& fm) {
    i16 last = 0;
    while (true) {
        i16 fid = 0;
        u8 ft = 0;
        if (!r.read_field_header(last, fid, ft)) return false;
        if (ft == 0) return true;
        if (fid == 1 && ft == 5) { if (!r.read_zigzag_i32(fm.version)) return false; }
        else if (fid == 2 && ft == 9) {
            u8 et = 0; u32 cnt = 0;
            if (!r.read_list_header(et, cnt)) return false;
            fm.schema.resize(cnt);
            for (u32 i = 0; i < cnt; ++i) {
                if (!parse_schema_elem(r, fm.schema[i])) return false;
            }
        }
        else if (fid == 3 && ft == 6) { if (!r.read_zigzag_i64(fm.num_rows)) return false; }
        else if (fid == 4 && ft == 9) {
            u8 et = 0; u32 cnt = 0;
            if (!r.read_list_header(et, cnt)) return false;
            fm.row_groups.resize(cnt);
            for (u32 i = 0; i < cnt; ++i) {
                if (!parse_row_group(r, fm.row_groups[i])) return false;
            }
        }
        else if (fid == 6 && ft == 8) { if (!r.read_string(fm.created_by)) return false; }
        else { if (!r.skip_value(ft)) return false; }
    }
}

// Reconstruct leaf column max_def_level & max_rep_level from Parquet flattened schema tree
void build_leaf_schemas(const std::vector<PqSchemaElem>& elems,
                        size_t& idx,
                        const std::string& prefix,
                        u32 def_lvl,
                        u32 rep_lvl,
                        std::vector<PqLeafSchema>& out) {
    if (idx >= elems.size()) return;
    const PqSchemaElem& e = elems[idx++];
    const bool is_root = (idx == 1);
    u32 cur_def = def_lvl;
    u32 cur_rep = rep_lvl;
    if (!is_root) {
        if (e.repetition_type == 1) { // OPTIONAL
            cur_def += 1;
        } else if (e.repetition_type == 2) { // REPEATED
            cur_def += 1;
            cur_rep += 1;
        }
    }
    const std::string path = is_root ? "" : (prefix.empty() ? e.name : (prefix + "." + e.name));
    if (e.num_children > 0) {
        for (i32 c = 0; c < e.num_children; ++c) {
            build_leaf_schemas(elems, idx, path, cur_def, cur_rep, out);
        }
    } else if (!is_root) {
        out.push_back(PqLeafSchema{path, e.type, cur_def, cur_rep});
    }
}

struct PqPageHeader {
    i32 type = -1; // 0=DATA_PAGE, 1=INDEX, 2=DICTIONARY_PAGE, 3=DATA_PAGE_V2
    i32 uncompressed_size = 0;
    i32 compressed_size = 0;
    // DataPage V1 / V2 / Dict fields
    i32 num_values = 0;
    i32 num_nulls = 0;
    i32 num_rows = 0;
    i32 encoding = 0;
    i32 def_levels_byte_len = 0;
    i32 rep_levels_byte_len = 0;
    bool is_compressed = true;
};

bool parse_page_header(ThriftCompactReader& r, PqPageHeader& ph) {
    i16 last = 0;
    while (true) {
        i16 fid = 0;
        u8 ft = 0;
        if (!r.read_field_header(last, fid, ft)) return false;
        if (ft == 0) return true;
        if (fid == 1 && ft == 5) { if (!r.read_zigzag_i32(ph.type)) return false; }
        else if (fid == 2 && ft == 5) { if (!r.read_zigzag_i32(ph.uncompressed_size)) return false; }
        else if (fid == 3 && ft == 5) { if (!r.read_zigzag_i32(ph.compressed_size)) return false; }
        else if (fid == 5 && ft == 12) { // DataPageHeader (V1)
            i16 l2 = 0;
            while (true) {
                i16 f2 = 0; u8 t2 = 0;
                if (!r.read_field_header(l2, f2, t2)) return false;
                if (t2 == 0) break;
                if (f2 == 1 && t2 == 5) { if (!r.read_zigzag_i32(ph.num_values)) return false; }
                else if (f2 == 2 && t2 == 5) { if (!r.read_zigzag_i32(ph.encoding)) return false; }
                else { if (!r.skip_value(t2)) return false; }
            }
        } else if (fid == 7 && ft == 12) { // DictionaryPageHeader
            i16 l2 = 0;
            while (true) {
                i16 f2 = 0; u8 t2 = 0;
                if (!r.read_field_header(l2, f2, t2)) return false;
                if (t2 == 0) break;
                if (f2 == 1 && t2 == 5) { if (!r.read_zigzag_i32(ph.num_values)) return false; }
                else if (f2 == 2 && t2 == 5) { if (!r.read_zigzag_i32(ph.encoding)) return false; }
                else { if (!r.skip_value(t2)) return false; }
            }
        } else if (fid == 8 && ft == 12) { // DataPageHeaderV2
            i16 l2 = 0;
            ph.is_compressed = true;
            while (true) {
                i16 f2 = 0; u8 t2 = 0;
                if (!r.read_field_header(l2, f2, t2)) return false;
                if (t2 == 0) break;
                if (f2 == 1 && t2 == 5) { if (!r.read_zigzag_i32(ph.num_values)) return false; }
                else if (f2 == 2 && t2 == 5) { if (!r.read_zigzag_i32(ph.num_nulls)) return false; }
                else if (f2 == 3 && t2 == 5) { if (!r.read_zigzag_i32(ph.num_rows)) return false; }
                else if (f2 == 4 && t2 == 5) { if (!r.read_zigzag_i32(ph.encoding)) return false; }
                else if (f2 == 5 && t2 == 5) { if (!r.read_zigzag_i32(ph.def_levels_byte_len)) return false; }
                else if (f2 == 6 && t2 == 5) { if (!r.read_zigzag_i32(ph.rep_levels_byte_len)) return false; }
                else if (f2 == 7 && (t2 == 1 || t2 == 2)) { ph.is_compressed = (t2 == 1); }
                else { if (!r.skip_value(t2)) return false; }
            }
        } else {
            if (!r.skip_value(ft)) return false;
        }
    }
}

u32 bit_width_for_max(u32 max_val) {
    u32 w = 0;
    while ((1U << w) <= max_val) ++w;
    return w;
}

// Decode Parquet RLE / Bit-Packed Hybrid stream into `count` uint32 values
bool decode_rle_hybrid(const u8* data, size_t len, u32 bit_width, size_t count,
                       std::vector<u32>& out, size_t* bytes_consumed = nullptr) {
    out.clear();
    out.reserve(count);
    if (bit_width == 0) {
        out.assign(count, 0U);
        if (bytes_consumed) *bytes_consumed = 0;
        return true;
    }

    size_t pos = 0;
    const u32 mask = (bit_width == 32) ? 0xFFFFFFFFU : ((1U << bit_width) - 1U);
    const u32 byte_width = (bit_width + 7U) / 8U;

    while (out.size() < count && pos < len) {
        // Read unsigned varint header
        u64 header = 0;
        u32 shift = 0;
        bool ok = false;
        while (pos < len && shift < 64) {
            const u8 b = data[pos++];
            header |= static_cast<u64>(b & 0x7FU) << shift;
            if ((b & 0x80U) == 0) { ok = true; break; }
            shift += 7;
        }
        if (!ok) return false;

        if ((header & 1ULL) == 0) {
            // RLE run
            const u64 run_len = header >> 1;
            if (pos + byte_width > len) return false;
            u32 val = 0;
            for (u32 b = 0; b < byte_width; ++b) {
                val |= static_cast<u32>(data[pos++]) << (b * 8U);
            }
            const size_t take = static_cast<size_t>(
                std::min<u64>(run_len, static_cast<u64>(count - out.size())));
            for (size_t k = 0; k < take; ++k) out.push_back(val);
        } else {
            // Bit-packed run: (header >> 1) * 8 values packed in little-endian bit order
            const u64 num_groups = header >> 1;
            const u64 total_vals = num_groups * 8ULL;
            const u64 total_bytes = num_groups * static_cast<u64>(bit_width);
            if (pos + total_bytes > len) return false;

            u64 bit_buf = 0;
            u32 bits_in_buf = 0;
            size_t bpos = pos;
            const size_t bend = pos + static_cast<size_t>(total_bytes);
            for (u64 k = 0; k < total_vals; ++k) {
                while (bits_in_buf < bit_width && bpos < bend) {
                    bit_buf |= static_cast<u64>(data[bpos++]) << bits_in_buf;
                    bits_in_buf += 8;
                }
                const u32 val = static_cast<u32>(bit_buf & mask);
                bit_buf >>= bit_width;
                bits_in_buf -= bit_width;
                if (out.size() < count) {
                    out.push_back(val);
                }
            }
            pos = bend;
        }
    }
    if (bytes_consumed) *bytes_consumed = pos;
    return out.size() == count;
}

Status decompress_parquet_page(i32 codec, const u8* src, size_t src_len,
                               size_t uncompressed_size, std::vector<u8>& dst) {
    if (codec == 0) { // UNCOMPRESSED
        dst.assign(src, src + src_len);
        return Status::Ok();
    }
    if (codec == 1) { // SNAPPY
        return decompress_snappy(src, src_len, dst);
    }
    if (codec == 2) { // GZIP
        return decompress_gzip(src, src_len, uncompressed_size, dst);
    }
    if (codec == 6) { // ZSTD
        return decompress_zstd(src, src_len, uncompressed_size, dst);
    }
    return Status::Error(StatusCode::NOT_IMPLEMENTED,
                         "Unsupported Parquet compression codec: " + std::to_string(codec));
}

const char* parquet_codec_name(i32 codec) {
    switch (codec) {
        case 0: return "UNCOMPRESSED";
        case 1: return "SNAPPY";
        case 2: return "GZIP";
        case 3: return "LZO";
        case 4: return "BROTLI";
        case 5: return "LZ4";
        case 6: return "ZSTD";
        case 7: return "LZ4_RAW";
        default: return "UNKNOWN";
    }
}

// Decode `count` PLAIN values from buffer into string representations
bool decode_plain_values(i32 physical_type, const u8* buf, size_t len, size_t count,
                         std::vector<std::string>& out, size_t& pos) {
    out.clear();
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (physical_type == 6) { // BYTE_ARRAY
            if (pos + 4 > len) return false;
            const u32 slen = read_le32(buf + pos);
            pos += 4;
            if (pos + slen > len) return false;
            out.emplace_back(reinterpret_cast<const char*>(buf + pos), slen);
            pos += slen;
        } else if (physical_type == 1) { // INT32
            if (pos + 4 > len) return false;
            const i32 v = static_cast<i32>(read_le32(buf + pos));
            pos += 4;
            out.push_back(std::to_string(v));
        } else if (physical_type == 2) { // INT64
            if (pos + 8 > len) return false;
            const i64 v = static_cast<i64>(read_le64(buf + pos));
            pos += 8;
            out.push_back(std::to_string(v));
        } else if (physical_type == 4) { // FLOAT
            if (pos + 4 > len) return false;
            float v = 0.0f;
            std::memcpy(&v, buf + pos, 4);
            pos += 4;
            out.push_back(std::to_string(v));
        } else if (physical_type == 5) { // DOUBLE
            if (pos + 8 > len) return false;
            double v = 0.0;
            std::memcpy(&v, buf + pos, 8);
            pos += 8;
            out.push_back(std::to_string(v));
        } else if (physical_type == 0) { // BOOLEAN (bit-packed)
            const size_t byte_idx = pos + (i / 8);
            if (byte_idx >= len) return false;
            const bool b = ((buf[byte_idx] >> (i % 8)) & 1U) != 0U;
            out.push_back(b ? "true" : "false");
        } else {
            return false;
        }
    }
    if (physical_type == 0) {
        pos += (count + 7) / 8;
    }
    return true;
}

// Decode Parquet DELTA_BINARY_PACKED integers (needed for DELTA_LENGTH_BYTE_ARRAY / DELTA_BYTE_ARRAY)
bool decode_delta_binary_packed(const u8* data, size_t len, size_t& pos, std::vector<i64>& out) {
    auto read_uv = [&](u64& v) -> bool {
        v = 0; u32 s = 0;
        while (pos < len && s < 64) {
            const u8 b = data[pos++];
            v |= static_cast<u64>(b & 0x7FU) << s;
            if ((b & 0x80U) == 0) return true;
            s += 7;
        }
        return false;
    };
    auto read_zz = [&](i64& v) -> bool {
        u64 u = 0;
        if (!read_uv(u)) return false;
        v = static_cast<i64>((u >> 1) ^ (~(u & 1ULL) + 1ULL));
        return true;
    };

    u64 block_size = 0, miniblocks_per_block = 0, total_values = 0;
    i64 first_val = 0;
    if (!read_uv(block_size) || !read_uv(miniblocks_per_block) ||
        !read_uv(total_values) || !read_zz(first_val)) {
        return false;
    }
    out.clear();
    out.reserve(static_cast<size_t>(total_values));
    if (total_values == 0) return true;
    out.push_back(first_val);

    const u64 vals_per_mini = (miniblocks_per_block > 0) ? (block_size / miniblocks_per_block) : 0;
    i64 cur = first_val;

    while (out.size() < total_values) {
        i64 min_delta = 0;
        if (!read_zz(min_delta)) return false;
        if (pos + miniblocks_per_block > len) return false;
        std::vector<u8> bit_widths(data + pos, data + pos + miniblocks_per_block);
        pos += static_cast<size_t>(miniblocks_per_block);

        for (u64 mb = 0; mb < miniblocks_per_block && out.size() < total_values; ++mb) {
            const u32 bw = bit_widths[static_cast<size_t>(mb)];
            const u64 bytes_needed = (vals_per_mini * bw) / 8ULL;
            if (pos + bytes_needed > len) return false;
            u64 bit_buf = 0;
            u32 bits_in_buf = 0;
            size_t bpos = pos;
            const size_t bend = pos + static_cast<size_t>(bytes_needed);
            const u64 mask = (bw == 64) ? ~0ULL : ((1ULL << bw) - 1ULL);
            for (u64 k = 0; k < vals_per_mini; ++k) {
                u64 delta_u = 0;
                if (bw > 0) {
                    while (bits_in_buf < bw && bpos < bend) {
                        bit_buf |= static_cast<u64>(data[bpos++]) << bits_in_buf;
                        bits_in_buf += 8;
                    }
                    delta_u = bit_buf & mask;
                    bit_buf >>= bw;
                    bits_in_buf -= bw;
                }
                if (out.size() < total_values) {
                    cur += min_delta + static_cast<i64>(delta_u);
                    out.push_back(cur);
                }
            }
            pos = bend;
        }
    }
    return true;
}

// Read one column chunk from a Parquet file into per-row ParquetCells (len == num_rows)
Status read_parquet_column_chunk(std::FILE* fp,
                                 const PqColMeta& col,
                                 const PqLeafSchema& schema,
                                 i64 num_rows,
                                 std::vector<ParquetCell>& out_rows) {
    out_rows.clear();
    out_rows.resize(static_cast<size_t>(num_rows));

    i64 start_off = col.data_page_offset;
    if (col.has_dict_offset && col.dictionary_page_offset > 0 &&
        col.dictionary_page_offset < start_off) {
        start_off = col.dictionary_page_offset;
    }

    const size_t chunk_bytes = static_cast<size_t>(col.total_compressed_size);
    std::vector<u8> raw_chunk(chunk_bytes);
    if (std::fseek(fp, static_cast<long>(start_off), SEEK_SET) != 0 ||
        std::fread(raw_chunk.data(), 1, chunk_bytes, fp) != chunk_bytes) {
        return Status::Error(StatusCode::IO_ERROR,
                             "Failed reading Parquet column chunk: " + col.dotted_path());
    }

    std::vector<std::string> dict;
    std::vector<u8> uncomp;
    size_t off = 0;
    i64 values_decoded_total = 0;
    size_t cur_row = 0;
    bool have_started_row = false;

    const bool is_list = (schema.max_rep_level > 0);
    const u32 def_bw = bit_width_for_max(schema.max_def_level);
    const u32 rep_bw = bit_width_for_max(schema.max_rep_level);

    while (off < chunk_bytes && values_decoded_total < col.num_values) {
        ThriftCompactReader hr(raw_chunk.data() + off, chunk_bytes - off);
        PqPageHeader ph{};
        if (!parse_page_header(hr, ph)) {
            return Status::Error(StatusCode::FORMAT_ERROR,
                                 "Failed parsing Parquet PageHeader in " + col.dotted_path());
        }
        off += hr.pos();
        if (ph.compressed_size < 0 || off + static_cast<size_t>(ph.compressed_size) > chunk_bytes) {
            return Status::Error(StatusCode::FORMAT_ERROR,
                                 "Parquet page size exceeds column chunk bounds");
        }
        const u8* page_ptr = raw_chunk.data() + off;
        const size_t page_comp_len = static_cast<size_t>(ph.compressed_size);
        off += page_comp_len;

        if (ph.type == 2) { // DICTIONARY_PAGE
            Status dst = decompress_parquet_page(col.codec, page_ptr, page_comp_len,
                                                 static_cast<size_t>(ph.uncompressed_size), uncomp);
            if (!dst.ok()) return dst;
            size_t p = 0;
            if (!decode_plain_values(col.type, uncomp.data(), uncomp.size(),
                                     static_cast<size_t>(ph.num_values), dict, p)) {
                return Status::Error(StatusCode::FORMAT_ERROR,
                                     "Failed decoding Parquet dictionary page");
            }
            continue;
        }

        if (ph.type != 0 && ph.type != 3) {
            continue; // Skip INDEX_PAGE or unknown
        }

        const size_t nv = static_cast<size_t>(ph.num_values);
        std::vector<u32> rep_levels;
        std::vector<u32> def_levels;
        const u8* val_ptr = nullptr;
        size_t val_len = 0;

        if (ph.type == 0) { // DATA_PAGE (V1)
            Status dst = decompress_parquet_page(col.codec, page_ptr, page_comp_len,
                                                 static_cast<size_t>(ph.uncompressed_size), uncomp);
            if (!dst.ok()) return dst;
            size_t p = 0;
            if (schema.max_rep_level > 0) {
                if (p + 4 > uncomp.size()) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated V1 rep len");
                const u32 rlen = read_le32(uncomp.data() + p);
                p += 4;
                if (p + rlen > uncomp.size()) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated V1 rep data");
                if (!decode_rle_hybrid(uncomp.data() + p, rlen, rep_bw, nv, rep_levels)) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed decoding V1 rep levels");
                }
                p += rlen;
            }
            if (schema.max_def_level > 0) {
                if (p + 4 > uncomp.size()) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated V1 def len");
                const u32 dlen = read_le32(uncomp.data() + p);
                p += 4;
                if (p + dlen > uncomp.size()) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated V1 def data");
                if (!decode_rle_hybrid(uncomp.data() + p, dlen, def_bw, nv, def_levels)) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed decoding V1 def levels");
                }
                p += dlen;
            }
            val_ptr = uncomp.data() + p;
            val_len = uncomp.size() - p;
        } else { // DATA_PAGE_V2
            size_t p = 0;
            const size_t rlen = static_cast<size_t>(ph.rep_levels_byte_len);
            const size_t dlen = static_cast<size_t>(ph.def_levels_byte_len);
            if (rlen + dlen > page_comp_len) {
                return Status::Error(StatusCode::FORMAT_ERROR, "Invalid V2 level lengths");
            }
            if (schema.max_rep_level > 0) {
                if (!decode_rle_hybrid(page_ptr + p, rlen, rep_bw, nv, rep_levels)) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed decoding V2 rep levels");
                }
            }
            p += rlen;
            if (schema.max_def_level > 0) {
                if (!decode_rle_hybrid(page_ptr + p, dlen, def_bw, nv, def_levels)) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed decoding V2 def levels");
                }
            }
            p += dlen;

            const size_t comp_vals = page_comp_len - p;
            const size_t uncomp_vals = static_cast<size_t>(ph.uncompressed_size) - p;
            if (ph.is_compressed && col.codec != 0) {
                Status dst = decompress_parquet_page(col.codec, page_ptr + p, comp_vals, uncomp_vals, uncomp);
                if (!dst.ok()) return dst;
                val_ptr = uncomp.data();
                val_len = uncomp.size();
            } else {
                val_ptr = page_ptr + p;
                val_len = comp_vals;
            }
        }

        // Count non-null values in this page
        size_t non_null = nv;
        if (schema.max_def_level > 0) {
            non_null = 0;
            for (u32 d : def_levels) {
                if (d == schema.max_def_level) ++non_null;
            }
        }

        // Decode non-null values according to page encoding
        std::vector<std::string> page_vals;
        if (non_null > 0) {
            if (ph.encoding == 0) { // PLAIN
                size_t vp = 0;
                if (!decode_plain_values(col.type, val_ptr, val_len, non_null, page_vals, vp)) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed decoding PLAIN values");
                }
            } else if (ph.encoding == 2 || ph.encoding == 8) { // PLAIN_DICTIONARY / RLE_DICTIONARY
                if (val_len < 1) return Status::Error(StatusCode::FORMAT_ERROR, "Empty dict index stream");
                const u32 idx_bw = val_ptr[0];
                std::vector<u32> indices;
                if (!decode_rle_hybrid(val_ptr + 1, val_len - 1, idx_bw, non_null, indices)) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed decoding RLE_DICTIONARY indices");
                }
                page_vals.reserve(non_null);
                for (u32 idx : indices) {
                    if (idx >= dict.size()) {
                        return Status::Error(StatusCode::FORMAT_ERROR, "Parquet dictionary index OOB");
                    }
                    page_vals.push_back(dict[idx]);
                }
            } else if (ph.encoding == 6) { // DELTA_LENGTH_BYTE_ARRAY
                size_t vp = 0;
                std::vector<i64> lengths;
                if (!decode_delta_binary_packed(val_ptr, val_len, vp, lengths) ||
                    lengths.size() < non_null) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed DELTA_LENGTH_BYTE_ARRAY lengths");
                }
                page_vals.reserve(non_null);
                for (size_t k = 0; k < non_null; ++k) {
                    const size_t slen = static_cast<size_t>(lengths[k]);
                    if (vp + slen > val_len) {
                        return Status::Error(StatusCode::FORMAT_ERROR, "Truncated DELTA_LENGTH_BYTE_ARRAY");
                    }
                    page_vals.emplace_back(reinterpret_cast<const char*>(val_ptr + vp), slen);
                    vp += slen;
                }
            } else if (ph.encoding == 7) { // DELTA_BYTE_ARRAY (prefix + suffix)
                size_t vp = 0;
                std::vector<i64> prefix_lens;
                std::vector<i64> suffix_lens;
                if (!decode_delta_binary_packed(val_ptr, val_len, vp, prefix_lens) ||
                    !decode_delta_binary_packed(val_ptr, val_len, vp, suffix_lens) ||
                    prefix_lens.size() < non_null || suffix_lens.size() < non_null) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Failed DELTA_BYTE_ARRAY");
                }
                page_vals.reserve(non_null);
                std::string prev;
                for (size_t k = 0; k < non_null; ++k) {
                    const size_t plen = static_cast<size_t>(prefix_lens[k]);
                    const size_t slen = static_cast<size_t>(suffix_lens[k]);
                    if (plen > prev.size() || vp + slen > val_len) {
                        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid DELTA_BYTE_ARRAY lengths");
                    }
                    std::string s;
                    s.reserve(plen + slen);
                    s.append(prev.data(), plen);
                    s.append(reinterpret_cast<const char*>(val_ptr + vp), slen);
                    vp += slen;
                    prev = s;
                    page_vals.push_back(std::move(s));
                }
            } else {
                return Status::Error(StatusCode::NOT_IMPLEMENTED,
                                     "Unsupported Parquet page encoding: " + std::to_string(ph.encoding));
            }
        }

        // Assemble into per-row ParquetCells
        size_t val_cursor = 0;
        for (size_t i = 0; i < nv; ++i) {
            const u32 d = (schema.max_def_level > 0) ? def_levels[i] : 0U;
            const u32 r = is_list ? rep_levels[i] : 0U;
            const bool present = (d == schema.max_def_level);

            if (!is_list) {
                if (cur_row < out_rows.size()) {
                    if (present) {
                        out_rows[cur_row].is_null = false;
                        out_rows[cur_row].scalar = std::move(page_vals[val_cursor++]);
                    } else {
                        out_rows[cur_row].is_null = true;
                    }
                    ++cur_row;
                }
            } else {
                if (r == 0) {
                    if (have_started_row) {
                        ++cur_row;
                    } else {
                        have_started_row = true;
                    }
                }
                if (cur_row < out_rows.size() && present) {
                    out_rows[cur_row].is_null = false;
                    out_rows[cur_row].list.push_back(std::move(page_vals[val_cursor++]));
                }
            }
        }

        values_decoded_total += static_cast<i64>(nv);
    }

    return Status::Ok();
}

Status load_parquet_meta(const std::string& path, std::FILE*& fp_out,
                         PqFileMeta& meta_out, std::vector<PqLeafSchema>& leaves_out) {
    fp_out = std::fopen(path.c_str(), "rb");
    if (fp_out == nullptr) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open Parquet file: " + path);
    }
    std::fseek(fp_out, 0, SEEK_END);
    const long fsize = std::ftell(fp_out);
    if (fsize < 12) {
        std::fclose(fp_out);
        fp_out = nullptr;
        return Status::Error(StatusCode::FORMAT_ERROR, "File too small for Parquet: " + path);
    }

    u8 tail[8];
    std::fseek(fp_out, fsize - 8, SEEK_SET);
    if (std::fread(tail, 1, 8, fp_out) != 8 || std::memcmp(tail + 4, "PAR1", 4) != 0) {
        std::fclose(fp_out);
        fp_out = nullptr;
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid Parquet footer magic: " + path);
    }
    const u32 footer_len = read_le32(tail);
    if (footer_len == 0 || static_cast<long>(footer_len) + 12 > fsize) {
        std::fclose(fp_out);
        fp_out = nullptr;
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid Parquet footer length");
    }

    std::vector<u8> footer(footer_len);
    std::fseek(fp_out, fsize - 8 - static_cast<long>(footer_len), SEEK_SET);
    if (std::fread(footer.data(), 1, footer_len, fp_out) != footer_len) {
        std::fclose(fp_out);
        fp_out = nullptr;
        return Status::Error(StatusCode::IO_ERROR, "Failed reading Parquet footer");
    }

    ThriftCompactReader tr(footer.data(), footer.size());
    if (!parse_file_meta(tr, meta_out)) {
        std::fclose(fp_out);
        fp_out = nullptr;
        return Status::Error(StatusCode::FORMAT_ERROR, "Failed parsing Parquet FileMetaData");
    }

    leaves_out.clear();
    size_t idx = 0;
    build_leaf_schemas(meta_out.schema, idx, "", 0, 0, leaves_out);
    return Status::Ok();
}

// Match requested column name against Parquet dotted leaf path (exact or clean suffix/prefix)
bool match_column_name(const std::string& leaf_path, const std::string& req) {
    if (leaf_path == req) return true;
    // Handle Arrow LIST paths like "endings.list.element" matching "endings"
    // or "choices.text.list.element" matching "choices.text"
    if (leaf_path.size() > req.size() &&
        leaf_path.compare(0, req.size(), req) == 0 &&
        leaf_path[req.size()] == '.') {
        return true;
    }
    return false;
}

} // namespace

// ============================================================================
// Public JSON Helpers
// ============================================================================
Status parse_json(std::string_view input, JsonValue& out) {
    JsonParser p(input);
    return p.parse_value(out);
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b");  break;
            case '\f': out.append("\\f");  break;
            case '\n': out.append("\\n");  break;
            case '\r': out.append("\\r");  break;
            case '\t': out.append("\\t");  break;
            default:
                if (c < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

Status stream_json_records(const std::string& path,
                           const std::function<bool(const JsonValue&)>& callback) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open JSON file: " + path);
    }

    // Peek first non-whitespace char to detect JSON array vs JSONL
    char first = 0;
    while (ifs.get(first)) {
        if (first != ' ' && first != '\t' && first != '\r' && first != '\n') break;
    }
    ifs.clear();
    ifs.seekg(0, std::ios::beg);

    if (first == '[') {
        // Read full JSON array file and parse element-by-element cleanly
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonParser p(content);
        p.skip_ws();
        JsonValue root;
        Status st = p.parse_value(root);
        if (!st.ok() || !root.is_array()) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Failed parsing JSON array: " + path);
        }
        for (const auto& elem : root.arr_val) {
            if (!callback(elem)) break;
        }
        return Status::Ok();
    }

    // JSONL line-by-line streaming
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        JsonValue rec;
        if (parse_json(line, rec).ok()) {
            if (!callback(rec)) break;
        }
    }
    return Status::Ok();
}

// ============================================================================
// Public Decompressors (Snappy / Raw Deflate / GZIP / ZSTD / ZIP)
// ============================================================================
Status decompress_snappy(const u8* src, size_t src_len, std::vector<u8>& dst) {
    size_t pos = 0;
    u64 uncomp_len = 0;
    u32 shift = 0;
    bool ok = false;
    while (pos < src_len && shift < 64) {
        const u8 b = src[pos++];
        uncomp_len |= static_cast<u64>(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0) { ok = true; break; }
        shift += 7;
    }
    if (!ok || uncomp_len > (512ULL * 1024ULL * 1024ULL)) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Invalid Snappy uncompressed length");
    }

    dst.clear();
    dst.reserve(static_cast<size_t>(uncomp_len));

    while (pos < src_len) {
        const u8 tag = src[pos++];
        const u8 kind = tag & 0x03U;
        if (kind == 0) {
            // Literal
            u32 len = (tag >> 2);
            if (len < 60) {
                len += 1;
            } else {
                const u32 extra_bytes = len - 59; // 1..4
                if (pos + extra_bytes > src_len) {
                    return Status::Error(StatusCode::FORMAT_ERROR, "Truncated Snappy literal len");
                }
                len = 0;
                for (u32 i = 0; i < extra_bytes; ++i) {
                    len |= static_cast<u32>(src[pos++]) << (i * 8U);
                }
                len += 1;
            }
            if (pos + len > src_len) {
                return Status::Error(StatusCode::FORMAT_ERROR, "Truncated Snappy literal bytes");
            }
            dst.insert(dst.end(), src + pos, src + pos + len);
            pos += len;
        } else {
            // Copy with 1, 2, or 4 byte offset
            u32 len = 0;
            u32 offset = 0;
            if (kind == 1) {
                if (pos >= src_len) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated Snappy copy1");
                len = ((tag >> 2) & 0x07U) + 4U;
                offset = (static_cast<u32>(tag & 0xE0U) << 3) | static_cast<u32>(src[pos++]);
            } else if (kind == 2) {
                if (pos + 2 > src_len) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated Snappy copy2");
                len = (tag >> 2) + 1U;
                offset = read_le16(src + pos);
                pos += 2;
            } else {
                if (pos + 4 > src_len) return Status::Error(StatusCode::FORMAT_ERROR, "Truncated Snappy copy4");
                len = (tag >> 2) + 1U;
                offset = read_le32(src + pos);
                pos += 4;
            }
            if (offset == 0 || offset > dst.size()) {
                return Status::Error(StatusCode::FORMAT_ERROR, "Invalid Snappy copy offset");
            }
            const size_t start = dst.size() - offset;
            // Byte-by-byte copy handles overlapping RLE-style matches correctly
            for (u32 k = 0; k < len; ++k) {
                dst.push_back(dst[start + k]);
            }
        }
    }

    if (dst.size() != uncomp_len) {
        return Status::Error(StatusCode::FORMAT_ERROR, "Snappy decoded size mismatch");
    }
    return Status::Ok();
}

Status decompress_raw_deflate(const u8* src, size_t src_len, size_t expected_uncompressed, std::vector<u8>& dst) {
    return inflate_with_window(src, src_len, -15, expected_uncompressed, dst);
}

Status decompress_gzip(const u8* src, size_t src_len, size_t expected_uncompressed, std::vector<u8>& dst) {
    return inflate_with_window(src, src_len, 16 + 15, expected_uncompressed, dst);
}

Status decompress_zstd(const u8* src, size_t src_len, size_t expected_uncompressed, std::vector<u8>& dst) {
    const ZstdApi& z = ZstdApi::get();
    if (!z.loaded) {
        return Status::Error(StatusCode::RUNTIME_ERROR, "libzstd could not be loaded via dlopen");
    }
    size_t out_sz = expected_uncompressed;
    if (out_sz == 0 && z.get_frame_content_size != nullptr) {
        const unsigned long long fsz = z.get_frame_content_size(src, src_len);
        if (fsz != ~0ULL && fsz != ~0ULL - 1ULL) {
            out_sz = static_cast<size_t>(fsz);
        }
    }
    if (out_sz == 0) out_sz = src_len * 4 + 4096;

    dst.resize(out_sz);
    const size_t rc = z.decompress(dst.data(), dst.size(), src, src_len);
    if (z.is_error(rc)) {
        return Status::Error(StatusCode::FORMAT_ERROR, "ZSTD_decompress failed");
    }
    dst.resize(rc);
    return Status::Ok();
}

// Pure C++ ZIP reader via End-of-Central-Directory (handles data descriptors safely!)
Status extract_zip_entry(const std::string& zip_path,
                         std::string_view entry_suffix,
                         std::string& out_data) {
    std::ifstream ifs(zip_path, std::ios::binary);
    if (!ifs) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open ZIP: " + zip_path);
    }
    std::vector<u8> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (buf.size() < 22) {
        return Status::Error(StatusCode::FORMAT_ERROR, "ZIP file too small: " + zip_path);
    }

    // Locate EOCD signature 0x06054b50 near end
    size_t eocd = std::string::npos;
    const size_t search_start = (buf.size() > 65557) ? (buf.size() - 65557) : 0;
    for (size_t i = buf.size() - 22; i >= search_start; --i) {
        if (read_le32(buf.data() + i) == 0x06054b50U) {
            eocd = i;
            break;
        }
        if (i == 0) break;
    }
    if (eocd == std::string::npos) {
        return Status::Error(StatusCode::FORMAT_ERROR, "ZIP EOCD not found: " + zip_path);
    }

    const u16 total_entries = read_le16(buf.data() + eocd + 10);
    const u32 cd_offset = read_le32(buf.data() + eocd + 16);
    size_t p = cd_offset;

    for (u16 idx = 0; idx < total_entries && p + 46 <= buf.size(); ++idx) {
        if (read_le32(buf.data() + p) != 0x02014b50U) break;
        const u16 method     = read_le16(buf.data() + p + 10);
        const u32 comp_sz    = read_le32(buf.data() + p + 20);
        const u32 uncomp_sz  = read_le32(buf.data() + p + 24);
        const u16 name_len   = read_le16(buf.data() + p + 28);
        const u16 extra_len  = read_le16(buf.data() + p + 30);
        const u16 cmt_len    = read_le16(buf.data() + p + 32);
        const u32 local_off  = read_le32(buf.data() + p + 42);

        if (p + 46 + name_len > buf.size()) break;
        const std::string_view name(reinterpret_cast<const char*>(buf.data() + p + 46), name_len);
        p += 46 + name_len + extra_len + cmt_len;

        if (!ends_with(name, entry_suffix)) continue;

        if (local_off + 30 > buf.size() || read_le32(buf.data() + local_off) != 0x04034b50U) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Invalid ZIP local file header");
        }
        const u16 l_name  = read_le16(buf.data() + local_off + 26);
        const u16 l_extra = read_le16(buf.data() + local_off + 28);
        const size_t data_off = static_cast<size_t>(local_off) + 30 + l_name + l_extra;
        if (data_off + comp_sz > buf.size()) {
            return Status::Error(StatusCode::FORMAT_ERROR, "Truncated ZIP entry payload");
        }

        if (method == 0) { // STORE
            out_data.assign(reinterpret_cast<const char*>(buf.data() + data_off), comp_sz);
            return Status::Ok();
        }
        if (method == 8) { // DEFLATE
            std::vector<u8> raw;
            Status st = decompress_raw_deflate(buf.data() + data_off, comp_sz, uncomp_sz, raw);
            if (!st.ok()) return st;
            out_data.assign(reinterpret_cast<const char*>(raw.data()), raw.size());
            return Status::Ok();
        }
        return Status::Error(StatusCode::NOT_IMPLEMENTED,
                             "Unsupported ZIP compression method: " + std::to_string(method));
    }

    return Status::Error(StatusCode::IO_ERROR,
                         "Entry not found in ZIP (" + zip_path + "): " + std::string(entry_suffix));
}

// ============================================================================
// Public Native Parquet Readers
// ============================================================================
Status inspect_parquet_file(const std::string& path, ParquetFileSummary& out) {
    std::FILE* fp = nullptr;
    PqFileMeta meta;
    std::vector<PqLeafSchema> leaves;
    Status st = load_parquet_meta(path, fp, meta, leaves);
    if (!st.ok()) return st;
    std::fclose(fp);

    out.num_rows = meta.num_rows;
    out.num_row_groups = meta.row_groups.size();
    out.created_by = meta.created_by;
    out.leaf_columns.clear();
    out.codecs.clear();
    for (const auto& l : leaves) out.leaf_columns.push_back(l.full_path);
    if (!meta.row_groups.empty()) {
        for (const auto& c : meta.row_groups[0].columns) {
            out.codecs.emplace_back(parquet_codec_name(c.codec));
        }
    }
    return Status::Ok();
}

Status read_parquet_rows(const std::string& path,
                         const std::vector<std::string>& columns_needed,
                         const std::function<bool(const ParquetRow&)>& on_row) {
    std::FILE* fp = nullptr;
    PqFileMeta meta;
    std::vector<PqLeafSchema> leaves;
    Status st = load_parquet_meta(path, fp, meta, leaves);
    if (!st.ok()) return st;

    // Map leaf column index -> output key name
    struct SelectedCol {
        size_t leaf_idx;
        std::string key_name;
    };
    std::vector<SelectedCol> selected;
    if (columns_needed.empty()) {
        for (size_t i = 0; i < leaves.size(); ++i) {
            selected.push_back(SelectedCol{i, leaves[i].full_path});
        }
    } else {
        for (const auto& req : columns_needed) {
            for (size_t i = 0; i < leaves.size(); ++i) {
                if (match_column_name(leaves[i].full_path, req)) {
                    selected.push_back(SelectedCol{i, req});
                    break;
                }
            }
        }
    }

    for (const auto& rg : meta.row_groups) {
        if (rg.num_rows <= 0) continue;
        std::vector<std::vector<ParquetCell>> col_data(selected.size());
        for (size_t si = 0; si < selected.size(); ++si) {
            const size_t ci = selected[si].leaf_idx;
            if (ci >= rg.columns.size()) continue;
            st = read_parquet_column_chunk(fp, rg.columns[ci], leaves[ci], rg.num_rows, col_data[si]);
            if (!st.ok()) {
                std::fclose(fp);
                return st;
            }
        }

        for (i64 r = 0; r < rg.num_rows; ++r) {
            ParquetRow row;
            for (size_t si = 0; si < selected.size(); ++si) {
                if (static_cast<size_t>(r) < col_data[si].size()) {
                    row.cols.emplace(selected[si].key_name, std::move(col_data[si][static_cast<size_t>(r)]));
                }
            }
            if (!on_row(row)) {
                std::fclose(fp);
                return Status::Ok();
            }
        }
    }

    std::fclose(fp);
    return Status::Ok();
}

Status stream_parquet_text_column(const std::string& path,
                                  const std::string& column_name,
                                  const std::function<bool(std::string&&)>& on_doc) {
    std::FILE* fp = nullptr;
    PqFileMeta meta;
    std::vector<PqLeafSchema> leaves;
    Status st = load_parquet_meta(path, fp, meta, leaves);
    if (!st.ok()) return st;

    // Resolve requested text column; fallback to common names (text / content / response)
    size_t target_idx = leaves.size();
    const std::vector<std::string> candidates = {column_name, "text", "content", "response", "code"};
    for (const auto& cand : candidates) {
        for (size_t i = 0; i < leaves.size(); ++i) {
            if (match_column_name(leaves[i].full_path, cand)) {
                target_idx = i;
                break;
            }
        }
        if (target_idx < leaves.size()) break;
    }

    // Special case for tiny-codes: concatenate prompt + response when both exist and column_name=="auto_code"
    size_t prompt_idx = leaves.size();
    size_t response_idx = leaves.size();
    if (column_name == "prompt+response") {
        for (size_t i = 0; i < leaves.size(); ++i) {
            if (leaves[i].full_path == "prompt") prompt_idx = i;
            if (leaves[i].full_path == "response") response_idx = i;
        }
    }

    if (prompt_idx < leaves.size() && response_idx < leaves.size()) {
        for (const auto& rg : meta.row_groups) {
            if (rg.num_rows <= 0) continue;
            std::vector<ParquetCell> prompts, responses;
            st = read_parquet_column_chunk(fp, rg.columns[prompt_idx], leaves[prompt_idx], rg.num_rows, prompts);
            if (!st.ok()) { std::fclose(fp); return st; }
            st = read_parquet_column_chunk(fp, rg.columns[response_idx], leaves[response_idx], rg.num_rows, responses);
            if (!st.ok()) { std::fclose(fp); return st; }
            for (i64 r = 0; r < rg.num_rows; ++r) {
                std::string doc;
                const auto& pr = prompts[static_cast<size_t>(r)];
                const auto& rs = responses[static_cast<size_t>(r)];
                if (!pr.is_null && !pr.scalar.empty()) {
                    doc.append("# Task:\n");
                    doc.append(pr.scalar);
                    doc.append("\n\n# Solution:\n");
                }
                if (!rs.is_null) doc.append(rs.scalar);
                if (!doc.empty() && !on_doc(std::move(doc))) {
                    std::fclose(fp);
                    return Status::Ok();
                }
            }
        }
        std::fclose(fp);
        return Status::Ok();
    }

    if (target_idx >= leaves.size()) {
        std::fclose(fp);
        return Status::Error(StatusCode::FORMAT_ERROR,
                             "Column '" + column_name + "' not found in Parquet: " + path);
    }

    std::vector<ParquetCell> cells;
    for (const auto& rg : meta.row_groups) {
        if (rg.num_rows <= 0 || target_idx >= rg.columns.size()) continue;
        st = read_parquet_column_chunk(fp, rg.columns[target_idx], leaves[target_idx], rg.num_rows, cells);
        if (!st.ok()) {
            std::fclose(fp);
            return st;
        }
        for (auto& c : cells) {
            if (!c.is_null && !c.scalar.empty()) {
                if (!on_doc(std::move(c.scalar))) {
                    std::fclose(fp);
                    return Status::Ok();
                }
            }
        }
    }

    std::fclose(fp);
    return Status::Ok();
}

// ============================================================================
// Unified Multi-Format Document Streamer
// ============================================================================
Status stream_documents_from_file(const std::string& path,
                                  const std::string& text_field,
                                  const std::function<bool(std::string&&)>& on_doc) {
    if (ends_with(path, ".parquet")) {
        return stream_parquet_text_column(path, text_field, on_doc);
    }

    if (ends_with(path, ".fdoc")) {
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (fp == nullptr) return Status::Error(StatusCode::IO_ERROR, "Failed to open .fdoc: " + path);
        std::vector<char> buf(4 * 1024 * 1024);
        std::string cur;
        while (true) {
            const size_t nr = std::fread(buf.data(), 1, buf.size(), fp);
            if (nr == 0) break;
            size_t start = 0;
            for (size_t i = 0; i < nr; ++i) {
                if (buf[i] == '\0') {
                    cur.append(buf.data() + start, i - start);
                    if (!cur.empty()) {
                        if (!on_doc(std::move(cur))) {
                            std::fclose(fp);
                            return Status::Ok();
                        }
                        cur.clear();
                    }
                    start = i + 1;
                }
            }
            if (start < nr) cur.append(buf.data() + start, nr - start);
        }
        if (!cur.empty()) (void)on_doc(std::move(cur));
        std::fclose(fp);
        return Status::Ok();
    }

    if (ends_with(path, ".gz")) {
        const ZlibApi& z = ZlibApi::get();
        if (z.loaded && z.gzopen && z.gzread && z.gzclose) {
            void* gz = z.gzopen(path.c_str(), "rb");
            if (gz == nullptr) {
                return Status::Error(StatusCode::IO_ERROR, "gzopen failed: " + path);
            }
            std::vector<char> buf(1024 * 1024);
            std::string line;
            const bool is_json = ends_with(path, ".json.gz") || ends_with(path, ".jsonl.gz");
            bool keep_going = true;
            while (keep_going) {
                const int nr = z.gzread(gz, buf.data(), static_cast<unsigned int>(buf.size()));
                if (nr <= 0) break;
                size_t start = 0;
                for (int i = 0; i < nr; ++i) {
                    if (buf[static_cast<size_t>(i)] == '\n') {
                        line.append(buf.data() + start, static_cast<size_t>(i) - start);
                        if (!line.empty()) {
                            if (is_json) {
                                std::string txt;
                                if (fast_extract_jsonl_text(line, text_field, txt) ||
                                    fast_extract_jsonl_text(line, "content", txt) ||
                                    fast_extract_jsonl_text(line, "text", txt)) {
                                    if (!on_doc(std::move(txt))) { keep_going = false; break; }
                                }
                            } else {
                                if (!on_doc(std::move(line))) { keep_going = false; break; }
                            }
                            line.clear();
                        }
                        start = static_cast<size_t>(i) + 1;
                    }
                }
                if (keep_going && start < static_cast<size_t>(nr)) {
                    line.append(buf.data() + start, static_cast<size_t>(nr) - start);
                }
            }
            if (keep_going && !line.empty()) {
                if (is_json) {
                    std::string txt;
                    if (fast_extract_jsonl_text(line, text_field, txt) ||
                        fast_extract_jsonl_text(line, "content", txt) ||
                        fast_extract_jsonl_text(line, "text", txt)) {
                        (void)on_doc(std::move(txt));
                    }
                } else {
                    (void)on_doc(std::move(line));
                }
            }
            z.gzclose(gz);
            return Status::Ok();
        }
        return Status::Error(StatusCode::RUNTIME_ERROR, "zlib gzopen unavailable for: " + path);
    }

    if (ends_with(path, ".zst")) {
        // Stream via system zstd binary for large .jsonl.zst archives
        std::string cmd = "zstd -dc -- \"" + path + "\"";
        std::FILE* pipe = ::popen(cmd.c_str(), "r");
        if (pipe == nullptr) {
            return Status::Error(StatusCode::IO_ERROR, "popen zstd failed for: " + path);
        }
        std::vector<char> buf(1024 * 1024);
        std::string line;
        bool keep_going = true;
        while (keep_going) {
            const size_t nr = std::fread(buf.data(), 1, buf.size(), pipe);
            if (nr == 0) break;
            size_t start = 0;
            for (size_t i = 0; i < nr; ++i) {
                if (buf[i] == '\n') {
                    line.append(buf.data() + start, i - start);
                    if (!line.empty()) {
                        std::string txt;
                        if (fast_extract_jsonl_text(line, text_field, txt) ||
                            fast_extract_jsonl_text(line, "text", txt) ||
                            fast_extract_jsonl_text(line, "content", txt)) {
                            if (!on_doc(std::move(txt))) { keep_going = false; break; }
                        }
                        line.clear();
                    }
                    start = i + 1;
                }
            }
            if (keep_going && start < nr) line.append(buf.data() + start, nr - start);
        }
        ::pclose(pipe);
        return Status::Ok();
    }

    if (ends_with(path, ".jsonl") || ends_with(path, ".json")) {
        return stream_json_records(path, [&](const JsonValue& rec) {
            if (!rec.is_object()) return true;
            std::string txt = rec.get_string(text_field);
            if (txt.empty()) txt = rec.get_string("text");
            if (txt.empty()) txt = rec.get_string("content");
            if (!txt.empty()) return on_doc(std::move(txt));
            return true;
        });
    }

    // Plain text (.txt): split by <|endoftext|> or double-blank-line paragraphs/documents
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::Error(StatusCode::IO_ERROR, "Failed to open text file: " + path);
    }
    std::string line;
    std::string doc;
    int blank_run = 0;
    while (std::getline(ifs, line)) {
        if (line.find("<|endoftext|>") != std::string::npos) {
            if (!doc.empty()) {
                if (!on_doc(std::move(doc))) return Status::Ok();
                doc.clear();
            }
            blank_run = 0;
            continue;
        }
        if (line.empty() || line == "\r") {
            ++blank_run;
            if (blank_run >= 2 && doc.size() >= 256) {
                if (!on_doc(std::move(doc))) return Status::Ok();
                doc.clear();
                blank_run = 0;
            } else {
                doc.push_back('\n');
            }
        } else {
            blank_run = 0;
            doc.append(line);
            doc.push_back('\n');
        }
    }
    if (!doc.empty()) (void)on_doc(std::move(doc));
    return Status::Ok();
}

} // namespace flint
