#pragma once

#include "flint/types.hpp"
#include "../tokenizer/bpe.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace flint {

// ============================================================================
// Pure C++20 Zero-Dependency RFC-8259 JSON Parser & Serializer
// Shared across SFT/DPO loaders, OpenAI HTTP Server, and JSON Schema Evaluator.
// ============================================================================
namespace json {

enum class Type : u8 {
    Null,
    Bool,
    Number,
    String,
    Array,
    Object
};

struct Value {
    Type type = Type::Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<Value> aval;
    std::map<std::string, Value> oval;

    bool is_null()   const noexcept { return type == Type::Null; }
    bool is_bool()   const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array()  const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    bool has(const std::string& key) const {
        return type == Type::Object && oval.find(key) != oval.end();
    }

    const Value* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = oval.find(key);
        return it == oval.end() ? nullptr : &it->second;
    }

    std::string get_string(const std::string& key, const std::string& def = "") const {
        const Value* v = get(key);
        return (v && v->is_string()) ? v->sval : def;
    }

    double get_number(const std::string& key, double def = 0.0) const {
        const Value* v = get(key);
        return (v && v->is_number()) ? v->nval : def;
    }

    i64 get_int(const std::string& key, i64 def = 0) const {
        const Value* v = get(key);
        return (v && v->is_number()) ? static_cast<i64>(std::llround(v->nval)) : def;
    }

    bool get_bool(const std::string& key, bool def = false) const {
        const Value* v = get(key);
        return (v && v->is_bool()) ? v->bval : def;
    }
};

inline std::string escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

class Parser {
public:
    explicit Parser(std::string_view src) : src_(src) {}

    bool parse(Value& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == src_.size();
    }

private:
    static constexpr int MAX_DEPTH = 64;

    void skip_ws() {
        while (pos_ < src_.size()) {
            unsigned char c = static_cast<unsigned char>(src_[pos_]);
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    static void append_utf8(std::string& out, u32 cp) {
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

    bool parse_hex4(u32& out) {
        if (pos_ + 4 > src_.size()) return false;
        u32 v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9')      v |= static_cast<u32>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<u32>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<u32>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return false;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= src_.size()) return false;
            char esc = src_[pos_++];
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
                    u32 cp = 0;
                    if (!parse_hex4(cp)) return false;
                    // UTF-16 surrogate pair handling
                    if (cp >= 0xD800U && cp <= 0xDBFFU) {
                        if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            u32 lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00U && lo <= 0xDFFFU) {
                                cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
                            }
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        const std::size_t start = pos_;
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return false;
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        std::string tmp(src_.substr(start, pos_ - start));
        char* endp = nullptr;
        out = std::strtod(tmp.c_str(), &endp);
        return endp != nullptr && *endp == '\0';
    }

    bool parse_value(Value& out, int depth) {
        if (depth > MAX_DEPTH) return false;
        skip_ws();
        if (pos_ >= src_.size()) return false;
        char c = src_[pos_];
        if (c == '"') {
            out.type = Type::String;
            return parse_string(out.sval);
        }
        if (c == '{') {
            ++pos_;
            out.type = Type::Object;
            out.oval.clear();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') return false;
                ++pos_;
                Value val;
                if (!parse_value(val, depth + 1)) return false;
                out.oval[std::move(key)] = std::move(val);
                skip_ws();
                if (pos_ >= src_.size()) return false;
                if (src_[pos_] == '}') { ++pos_; return true; }
                if (src_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            out.type = Type::Array;
            out.aval.clear();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                Value elem;
                if (!parse_value(elem, depth + 1)) return false;
                out.aval.push_back(std::move(elem));
                skip_ws();
                if (pos_ >= src_.size()) return false;
                if (src_[pos_] == ']') { ++pos_; return true; }
                if (src_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.type = Type::Bool;
            out.bval = true;
            return true;
        }
        if (c == 'f' && src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.type = Type::Bool;
            out.bval = false;
            return true;
        }
        if (c == 'n' && src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.type = Type::Null;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = Type::Number;
            return parse_number(out.nval);
        }
        return false;
    }

    std::string_view src_;
    std::size_t pos_ = 0;
};

inline bool parse(std::string_view src, Value& out) {
    Parser p(src);
    return p.parse(out);
}

// Extract the first JSON object substring from a generated response (handles optional ```json fences).
inline bool parse_first_json_object(std::string_view text, Value& out) {
    std::size_t start = text.find('{');
    if (start == std::string_view::npos) return false;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (std::size_t i = start; i < text.size(); ++i) {
        char c = text[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) {
                    return parse(text.substr(start, i - start + 1), out);
                }
            }
        }
    }
    return false;
}

} // namespace json

// ============================================================================
// ChatML Conversation Formatting & Assistant-Only Loss Masking
// Template: <|im_start|><|role|>content<|im_end|>\n
// ============================================================================
struct ChatMessage {
    std::string role;    // "system" | "user" | "assistant"
    std::string content;
};

struct EncodedTurnSequence {
    std::vector<i32> input_ids;   // length == seq_len (right-padded with PAD)
    std::vector<i32> target_ids;  // length == seq_len (non-assistant & pad == IGNORE_INDEX)
    u32              valid_tokens = 0;
};

inline u16 role_to_special_id(const std::string& role) {
    if (role == "system")    return special_tokens::SYSTEM;
    if (role == "assistant") return special_tokens::ASSISTANT;
    return special_tokens::USER;
}

// Encode messages into raw token stream and per-token assistant mask (1 = compute loss).
inline void encode_chatml_raw(const BPETokenizer& tok,
                              const std::vector<ChatMessage>& messages,
                              bool append_generation_prompt,
                              std::vector<u16>& out_tokens,
                              std::vector<u8>& out_asst_mask) {
    out_tokens.clear();
    out_asst_mask.clear();
    const std::vector<u16> nl_toks = tok.encode("\n", false);

    for (const auto& m : messages) {
        const bool is_asst = (m.role == "assistant");
        out_tokens.push_back(special_tokens::IM_START);
        out_asst_mask.push_back(0);
        out_tokens.push_back(role_to_special_id(m.role));
        out_asst_mask.push_back(0);

        std::vector<u16> body = tok.encode(m.content, false);
        for (u16 id : body) {
            out_tokens.push_back(id);
            out_asst_mask.push_back(is_asst ? 1 : 0);
        }

        out_tokens.push_back(special_tokens::IM_END);
        out_asst_mask.push_back(is_asst ? 1 : 0);

        for (u16 id : nl_toks) {
            out_tokens.push_back(id);
            out_asst_mask.push_back(0);
        }
    }

    if (append_generation_prompt) {
        out_tokens.push_back(special_tokens::IM_START);
        out_asst_mask.push_back(0);
        out_tokens.push_back(special_tokens::ASSISTANT);
        out_asst_mask.push_back(0);
    }
}

// Convert raw token+mask stream into fixed-length (input_ids, target_ids) with shifted assistant-only mask.
inline EncodedTurnSequence build_masked_training_sequence(const std::vector<u16>& tokens,
                                                          const std::vector<u8>& asst_mask,
                                                          u32 seq_len) {
    EncodedTurnSequence seq;
    seq.input_ids.assign(seq_len, static_cast<i32>(special_tokens::PAD));
    seq.target_ids.assign(seq_len, special_tokens::IGNORE_INDEX);
    seq.valid_tokens = 0;

    if (tokens.size() < 2) return seq;
    const std::size_t usable = std::min<std::size_t>(seq_len, tokens.size() - 1);
    for (std::size_t i = 0; i < usable; ++i) {
        seq.input_ids[i] = static_cast<i32>(tokens[i]);
        if (asst_mask[i + 1] != 0) {
            seq.target_ids[i] = static_cast<i32>(tokens[i + 1]);
            ++seq.valid_tokens;
        }
    }
    return seq;
}

// Load SFT JSONL: {"messages":[{"role":"...","content":"..."}]}
// Packs multiple short conversations into seq_len blocks (separated by <|endoftext|>) if pack=true.
inline Status load_sft_jsonl(const std::string& path,
                             const BPETokenizer& tok,
                             u32 seq_len,
                             bool pack_sequences,
                             std::vector<EncodedTurnSequence>& out_seqs,
                             u64* out_raw_conversations = nullptr) {
    std::ifstream ifs(path);
    if (!ifs) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open SFT JSONL: " + path);
    }

    out_seqs.clear();
    std::vector<u16> cur_toks;
    std::vector<u8>  cur_mask;
    std::vector<u16> doc_toks;
    std::vector<u8>  doc_mask;

    auto flush_current = [&]() {
        if (cur_toks.size() >= 2) {
            EncodedTurnSequence seq = build_masked_training_sequence(cur_toks, cur_mask, seq_len);
            if (seq.valid_tokens > 0) {
                out_seqs.push_back(std::move(seq));
            }
        }
        cur_toks.clear();
        cur_mask.clear();
    };

    std::string line;
    u64 conv_count = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        json::Value root;
        if (!json::parse(line, root) || !root.is_object()) continue;
        const json::Value* msgs = root.get("messages");
        if (!msgs || !msgs->is_array()) continue;

        std::vector<ChatMessage> conv;
        for (const auto& mv : msgs->aval) {
            if (!mv.is_object()) continue;
            ChatMessage cm;
            cm.role    = mv.get_string("role");
            cm.content = mv.get_string("content");
            if (!cm.role.empty()) {
                conv.push_back(std::move(cm));
            }
        }
        if (conv.empty()) continue;
        ++conv_count;

        encode_chatml_raw(tok, conv, false, doc_toks, doc_mask);
        if (doc_toks.size() < 2) continue;
        // Append <|endoftext|> separator (unmasked)
        doc_toks.push_back(special_tokens::EOT);
        doc_mask.push_back(0);

        if (!pack_sequences) {
            EncodedTurnSequence seq = build_masked_training_sequence(doc_toks, doc_mask, seq_len);
            if (seq.valid_tokens > 0) {
                out_seqs.push_back(std::move(seq));
            }
        } else {
            // If adding this conversation overflows seq_len + 1, flush current packed sequence first
            if (!cur_toks.empty() && cur_toks.size() + doc_toks.size() > static_cast<std::size_t>(seq_len) + 1) {
                flush_current();
            }
            const std::size_t room = static_cast<std::size_t>(seq_len) + 1 - cur_toks.size();
            const std::size_t take = std::min(room, doc_toks.size());
            cur_toks.insert(cur_toks.end(), doc_toks.begin(), doc_toks.begin() + static_cast<std::ptrdiff_t>(take));
            cur_mask.insert(cur_mask.end(), doc_mask.begin(), doc_mask.begin() + static_cast<std::ptrdiff_t>(take));
            if (cur_toks.size() >= static_cast<std::size_t>(seq_len) + 1) {
                flush_current();
            }
        }
    }
    if (pack_sequences) {
        flush_current();
    }

    if (out_raw_conversations) *out_raw_conversations = conv_count;
    if (out_seqs.empty()) {
        return Status::Error(StatusCode::FORMAT_ERROR, "No valid SFT examples loaded from " + path);
    }
    return Status::Ok();
}

struct EncodedDpoPair {
    EncodedTurnSequence chosen;
    EncodedTurnSequence rejected;
};

// Load DPO JSONL: {"system":"...","prompt":"...","chosen":"...","rejected":"..."}
inline Status load_dpo_jsonl(const std::string& path,
                             const BPETokenizer& tok,
                             u32 seq_len,
                             std::vector<EncodedDpoPair>& out_pairs) {
    std::ifstream ifs(path);
    if (!ifs) {
        return Status::Error(StatusCode::IO_ERROR, "Cannot open DPO JSONL: " + path);
    }
    out_pairs.clear();
    std::vector<u16> toks;
    std::vector<u8>  mask;

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        json::Value root;
        if (!json::parse(line, root) || !root.is_object()) continue;

        const std::string sys      = root.get_string("system");
        const std::string prompt   = root.get_string("prompt");
        const std::string chosen   = root.get_string("chosen");
        const std::string rejected = root.get_string("rejected");
        if (prompt.empty() || chosen.empty() || rejected.empty()) continue;

        std::vector<ChatMessage> msgs_w, msgs_l;
        if (!sys.empty()) {
            msgs_w.push_back({"system", sys});
            msgs_l.push_back({"system", sys});
        }
        msgs_w.push_back({"user", prompt});
        msgs_w.push_back({"assistant", chosen});
        msgs_l.push_back({"user", prompt});
        msgs_l.push_back({"assistant", rejected});

        EncodedDpoPair pair;
        encode_chatml_raw(tok, msgs_w, false, toks, mask);
        pair.chosen = build_masked_training_sequence(toks, mask, seq_len);

        encode_chatml_raw(tok, msgs_l, false, toks, mask);
        pair.rejected = build_masked_training_sequence(toks, mask, seq_len);

        if (pair.chosen.valid_tokens > 0 && pair.rejected.valid_tokens > 0) {
            out_pairs.push_back(std::move(pair));
        }
    }

    if (out_pairs.empty()) {
        return Status::Error(StatusCode::FORMAT_ERROR, "No valid DPO preference pairs loaded from " + path);
    }
    return Status::Ok();
}

} // namespace flint
