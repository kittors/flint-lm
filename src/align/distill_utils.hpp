#pragma once

#include "flint/types.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <string_view>

namespace flint::distill {

struct ParsedHttpUrl {
    std::string host;
    u16         port = 80;
    std::string path = "/";
};

inline std::string trim_whitespace(std::string_view sv) {
    std::size_t a = 0;
    while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    std::size_t b = sv.size();
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

inline std::string to_ascii_lower(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

// Parse plain HTTP URL: http://host[:port][/path]
inline bool parse_http_url(std::string_view url, ParsedHttpUrl& out, std::string* err = nullptr) {
    out = ParsedHttpUrl{};
    constexpr std::string_view kHttpPrefix = "http://";
    if (url.size() < kHttpPrefix.size() ||
        to_ascii_lower(url.substr(0, kHttpPrefix.size())) != kHttpPrefix) {
        if (err) *err = "Only plain http:// endpoints are supported (use a local reverse proxy for HTTPS)";
        return false;
    }

    std::string_view rest = url.substr(kHttpPrefix.size());
    std::size_t slash = rest.find('/');
    std::string_view hostport = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
    out.path = (slash == std::string_view::npos) ? "/" : std::string(rest.substr(slash));
    if (hostport.empty()) {
        if (err) *err = "Empty host in URL";
        return false;
    }

    // Handle optional IPv6 literal [::1]:port
    if (hostport.front() == '[') {
        std::size_t rb = hostport.find(']');
        if (rb == std::string_view::npos) {
            if (err) *err = "Malformed IPv6 host literal";
            return false;
        }
        out.host = std::string(hostport.substr(1, rb - 1));
        if (rb + 1 < hostport.size()) {
            if (hostport[rb + 1] != ':') {
                if (err) *err = "Unexpected characters after IPv6 host literal";
                return false;
            }
            std::string port_str(hostport.substr(rb + 2));
            long p = std::strtol(port_str.c_str(), nullptr, 10);
            if (p <= 0 || p > 65535) {
                if (err) *err = "Invalid port in URL";
                return false;
            }
            out.port = static_cast<u16>(p);
        }
    } else {
        std::size_t colon = hostport.rfind(':');
        if (colon != std::string_view::npos) {
            out.host = std::string(hostport.substr(0, colon));
            std::string port_str(hostport.substr(colon + 1));
            char* endp = nullptr;
            long p = std::strtol(port_str.c_str(), &endp, 10);
            if (port_str.empty() || endp == nullptr || *endp != '\0' || p <= 0 || p > 65535) {
                if (err) *err = "Invalid port in URL";
                return false;
            }
            out.port = static_cast<u16>(p);
        } else {
            out.host = std::string(hostport);
            out.port = 80;
        }
    }

    if (out.host.empty()) {
        if (err) *err = "Empty host in URL";
        return false;
    }
    return true;
}

// Decode RFC-7230 Transfer-Encoding: chunked body into plain payload.
inline bool decode_http_chunked(std::string_view raw, std::string& out) {
    out.clear();
    std::size_t pos = 0;
    while (pos < raw.size()) {
        std::size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string_view::npos) return false;
        std::string_view len_line = raw.substr(pos, crlf - pos);
        std::size_t semi = len_line.find(';');
        if (semi != std::string_view::npos) len_line = len_line.substr(0, semi);
        std::string hex_str = trim_whitespace(len_line);
        if (hex_str.empty()) return false;

        char* endp = nullptr;
        unsigned long long chunk_len = std::strtoull(hex_str.c_str(), &endp, 16);
        if (endp == nullptr || *endp != '\0') return false;

        pos = crlf + 2;
        if (chunk_len == 0) {
            return true;
        }
        if (pos + chunk_len > raw.size()) return false;
        out.append(raw.data() + pos, static_cast<std::size_t>(chunk_len));
        pos += static_cast<std::size_t>(chunk_len);
        if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') {
            pos += 2;
        } else {
            return false;
        }
    }
    return false;
}

// Strip all <think>...</think> reasoning blocks (case-insensitive), plus stray unclosed <think>
// or leading </think> prefixes, and trim surrounding whitespace.
inline std::string strip_think_blocks(std::string_view input) {
    std::string text(input);
    constexpr std::string_view kOpen  = "<think>";
    constexpr std::string_view kClose = "</think>";

    while (true) {
        std::string lower = to_ascii_lower(text);
        std::size_t open_pos = lower.find(kOpen);
        if (open_pos != std::string::npos) {
            std::size_t close_pos = lower.find(kClose, open_pos + kOpen.size());
            if (close_pos != std::string::npos) {
                text.erase(open_pos, (close_pos + kClose.size()) - open_pos);
                continue;
            }
            // Unclosed <think> block: discard from <think> to end
            text.erase(open_pos);
            break;
        }
        // Handle occasional model outputs that omit opening <think> and emit "...reasoning...</think>\nanswer"
        std::size_t stray_close = lower.find(kClose);
        if (stray_close != std::string::npos) {
            text.erase(0, stray_close + kClose.size());
            continue;
        }
        break;
    }
    return trim_whitespace(text);
}

} // namespace flint::distill
