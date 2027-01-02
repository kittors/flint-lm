#include "chat_data.hpp"
#include "distill_utils.hpp"
#include "flint/config.hpp"
#include "flint/model.hpp"
#include "flint/types.hpp"

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace flint {

namespace {

std::atomic<bool> g_distill_stop{false};

void handle_distill_signal(int) {
    g_distill_stop.store(true);
}

struct SeedRecord {
    std::string id;
    std::string task;
    std::string system;
    std::string prompt;
    std::string student; // Used by dpo_refine mode
};

struct HttpResponse {
    bool        transport_ok = false;
    int         status_code  = 0;
    std::string body;
    std::string error;
    double      latency_ms   = 0.0;
};

bool send_all_sock(int fd, const char* data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

HttpResponse http_post_json(const distill::ParsedHttpUrl& url,
                            const std::string& bearer_key,
                            const std::string& json_payload,
                            u32 timeout_sec) {
    HttpResponse resp;
    const auto t0 = std::chrono::steady_clock::now();

    addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_str = std::to_string(url.port);
    addrinfo* res = nullptr;
    int gai = ::getaddrinfo(url.host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || res == nullptr) {
        resp.error = std::string("getaddrinfo failed: ") + ::gai_strerror(gai);
        return resp;
    }

    int fd = -1;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;

        struct timeval tv{};
        tv.tv_sec  = static_cast<decltype(tv.tv_sec)>(std::max<u32>(5, timeout_sec));
        tv.tv_usec = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);

    if (fd < 0) {
        resp.error = "connect() failed to " + url.host + ":" + port_str;
        return resp;
    }

    std::string req;
    req.reserve(json_payload.size() + 512);
    req += "POST " + url.path + " HTTP/1.1\r\n";
    req += "Host: " + url.host + ":" + port_str + "\r\n";
    req += "Content-Type: application/json\r\n";
    req += "Accept: application/json\r\n";
    if (!bearer_key.empty()) {
        req += "Authorization: Bearer " + bearer_key + "\r\n";
    }
    req += "Content-Length: " + std::to_string(json_payload.size()) + "\r\n";
    req += "Connection: close\r\n\r\n";
    req += json_payload;

    if (!send_all_sock(fd, req.data(), req.size())) {
        resp.error = "send() failed";
        ::close(fd);
        return resp;
    }

    std::string raw;
    raw.reserve(8192);
    char buf[8192];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            resp.error = std::string("recv() failed: ") + std::strerror(errno);
            ::close(fd);
            return resp;
        }
        if (n == 0) break;
        raw.append(buf, static_cast<std::size_t>(n));
        if (raw.size() > 16ULL * MiB) {
            resp.error = "HTTP response exceeded 16 MiB limit";
            ::close(fd);
            return resp;
        }
    }
    ::close(fd);

    resp.latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const std::size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        resp.error = "Malformed HTTP response (missing header terminator)";
        return resp;
    }
    const std::string headers = raw.substr(0, hdr_end);
    const std::size_t line_end = headers.find("\r\n");
    const std::string status_line = (line_end == std::string::npos) ? headers : headers.substr(0, line_end);
    const std::size_t sp1 = status_line.find(' ');
    if (sp1 == std::string::npos) {
        resp.error = "Malformed HTTP status line";
        return resp;
    }
    resp.status_code = std::atoi(status_line.c_str() + sp1 + 1);
    resp.transport_ok = true;

    const std::string body_raw = raw.substr(hdr_end + 4);
    const std::string headers_lower = distill::to_ascii_lower(headers);
    if (headers_lower.find("transfer-encoding:") != std::string::npos &&
        headers_lower.find("chunked") != std::string::npos) {
        if (!distill::decode_http_chunked(body_raw, resp.body)) {
            resp.transport_ok = false;
            resp.error = "Failed to decode chunked HTTP response";
            return resp;
        }
    } else {
        resp.body = body_raw;
    }
    return resp;
}

std::string load_api_key(const std::string& key_file) {
    if (!key_file.empty()) {
        std::ifstream ifs(key_file);
        if (ifs) {
            std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            return distill::trim_whitespace(content);
        }
    }
    if (const char* env1 = std::getenv("FLINT_API_KEY")) {
        if (env1[0] != '\0') return distill::trim_whitespace(env1);
    }
    if (const char* env2 = std::getenv("OPENAI_API_KEY")) {
        if (env2[0] != '\0') return distill::trim_whitespace(env2);
    }
    return "";
}

std::string build_teacher_request_json(const DistillConfig& cfg, const SeedRecord& rec) {
    std::string sys_prompt = rec.system;
    std::string user_prompt = rec.prompt;

    if (cfg.mode == "textbook") {
        if (sys_prompt.empty()) {
            sys_prompt =
                "你是一位严谨、博学的双语技术与百科教材作者。请针对给定主题撰写结构清晰、概念准确、"
                "配有简明例子的高质量教科书级正文。直接输出正文，不要寒暄、不要自我介绍、不要输出思考过程。";
        }
    } else if (cfg.mode == "dpo_refine") {
        sys_prompt =
            "你是一位严格而精准的大模型数据质检与答案修订专家。"
            "你会收到用户的原始提问以及一个小模型的草稿回答。"
            "请修正草稿中的事实错误、概念混淆、实体张冠李戴、格式违背（例如普通问答误输出JSON，或JSON字段错位）与冗余复读，"
            "直接给出最终最准确、清晰、自然且严格遵从用户要求的高质量标准回答。"
            "重要：只输出最终修订后的标准回答正文，绝不要输出点评、分析或“修改后的回答：”等前缀。";

        std::string composed;
        if (!rec.system.empty()) {
            composed += "【原对话系统要求】\n" + rec.system + "\n\n";
        }
        composed += "【用户原始提问】\n" + rec.prompt + "\n\n";
        composed += "【小模型草稿回答（可能存在事实、逻辑、格式或复读缺陷）】\n" + rec.student + "\n\n";
        composed += "【请直接输出修正后的最终标准回答】";
        user_prompt = std::move(composed);
    } else {
        // Default "sft" mode: strictly preserve caller's system prompt when provided
        if (sys_prompt.empty() && cfg.terse) {
            sys_prompt = "请直接给出准确、清晰、简洁的高质量回答，不要寒暄或输出多余套话。";
        }
    }

    std::string payload;
    payload.reserve(sys_prompt.size() + user_prompt.size() + 512);
    payload += "{\"model\":\"" + json::escape(cfg.model) + "\",\"messages\":[";
    bool need_comma = false;
    if (!sys_prompt.empty()) {
        payload += "{\"role\":\"system\",\"content\":\"" + json::escape(sys_prompt) + "\"}";
        need_comma = true;
    }
    if (need_comma) payload += ",";
    payload += "{\"role\":\"user\",\"content\":\"" + json::escape(user_prompt) + "\"}],";

    char num_buf[256];
    std::snprintf(num_buf, sizeof(num_buf),
                  "\"max_tokens\":%u,\"temperature\":%.4f,\"top_p\":%.4f,\"stream\":false",
                  cfg.max_tokens, cfg.temperature, cfg.top_p);
    payload += num_buf;

    if (!cfg.reasoning_effort.empty() && cfg.reasoning_effort != "off") {
        payload += ",\"reasoning_effort\":\"" + json::escape(cfg.reasoning_effort) + "\"";
    }
    payload += "}";
    return payload;
}

bool extract_assistant_content(const std::string& resp_body, std::string& out_content, std::string& out_err) {
    json::Value root;
    if (!json::parse(resp_body, root) || !root.is_object()) {
        out_err = "Invalid JSON in teacher response";
        return false;
    }
    if (const json::Value* err_v = root.get("error")) {
        if (err_v->is_object()) {
            out_err = "API error: " + err_v->get_string("message", "unknown");
        } else if (err_v->is_string()) {
            out_err = "API error: " + err_v->sval;
        } else {
            out_err = "API returned error field";
        }
        return false;
    }
    const json::Value* choices = root.get("choices");
    if (!choices || !choices->is_array() || choices->aval.empty()) {
        out_err = "Missing choices array in teacher response";
        return false;
    }
    const json::Value& c0 = choices->aval[0];
    const json::Value* msg = c0.get("message");
    if (!msg || !msg->is_object()) {
        out_err = "Missing choices[0].message";
        return false;
    }
    const json::Value* content_v = msg->get("content");
    if (!content_v || !content_v->is_string()) {
        out_err = "Missing or null choices[0].message.content";
        return false;
    }
    out_content = content_v->sval;
    return true;
}

std::string serialize_distilled_line(const DistillConfig& cfg,
                                     const SeedRecord& rec,
                                     const std::string& answer) {
    const std::string task = rec.task.empty() ? cfg.mode : rec.task;
    std::string line;
    line.reserve(rec.system.size() + rec.prompt.size() + answer.size() + rec.student.size() + 256);

    if (cfg.mode == "dpo_refine") {
        line += "{\"id\":\"" + json::escape(rec.id) + "\"";
        line += ",\"task\":\"" + json::escape(task) + "\"";
        line += ",\"system\":\"" + json::escape(rec.system) + "\"";
        line += ",\"prompt\":\"" + json::escape(rec.prompt) + "\"";
        line += ",\"chosen\":\"" + json::escape(answer) + "\"";
        line += ",\"rejected\":\"" + json::escape(rec.student) + "\"";
        line += ",\"teacher\":\"" + json::escape(cfg.model) + "\"}";
        return line;
    }

    if (cfg.mode == "textbook") {
        line += "{\"id\":\"" + json::escape(rec.id) + "\"";
        line += ",\"task\":\"" + json::escape(task) + "\"";
        line += ",\"system\":\"" + json::escape(rec.system) + "\"";
        line += ",\"prompt\":\"" + json::escape(rec.prompt) + "\"";
        line += ",\"response\":\"" + json::escape(answer) + "\"";
        line += ",\"text\":\"" + json::escape(answer) + "\"";
        line += ",\"teacher\":\"" + json::escape(cfg.model) + "\"}";
        return line;
    }

    // Default "sft" mode: emits both flat fields (for data-tok QC/mixing) AND ChatML messages[] (for direct `flint sft`)
    line += "{\"id\":\"" + json::escape(rec.id) + "\"";
    line += ",\"task\":\"" + json::escape(task) + "\"";
    line += ",\"system\":\"" + json::escape(rec.system) + "\"";
    line += ",\"prompt\":\"" + json::escape(rec.prompt) + "\"";
    line += ",\"response\":\"" + json::escape(answer) + "\"";
    line += ",\"messages\":[";
    bool first = true;
    if (!rec.system.empty()) {
        line += "{\"role\":\"system\",\"content\":\"" + json::escape(rec.system) + "\"}";
        first = false;
    }
    if (!first) line += ",";
    line += "{\"role\":\"user\",\"content\":\"" + json::escape(rec.prompt) + "\"},";
    line += "{\"role\":\"assistant\",\"content\":\"" + json::escape(answer) + "\"}";
    line += "],\"teacher\":\"" + json::escape(cfg.model) + "\"}";
    return line;
}

void print_distill_usage() {
    std::printf(
        "Usage: flint distill --input <seeds.jsonl> --output <out.jsonl> [options]\n"
        "Pure C++20 zero-Python polite OpenAI-compatible teacher distillation engine.\n\n"
        "Options:\n"
        "  --config <path>            Load INI config (repeatable)\n"
        "  --endpoint <url>           OpenAI-compatible http:// URL (default http://127.0.0.1:5000/v1/chat/completions)\n"
        "  --model <name>             Teacher model name (default qwen4)\n"
        "  --api-key-file <path>      File containing Bearer API key (or set FLINT_API_KEY env var)\n"
        "  --input <path>             Input seed JSONL (required)\n"
        "  --output <path>            Output distilled JSONL (required, append/resume safe)\n"
        "  --mode <sft|textbook|dpo_refine>  Distillation mode (default sft)\n"
        "  --concurrency <N>          Parallel worker threads (default 4, polite cap <= 8)\n"
        "  --max-tokens <N>           Max teacher output tokens (default 1024)\n"
        "  --temperature <float>      Sampling temperature (default 0.7)\n"
        "  --top-p <float>            Nucleus top_p (default 0.9)\n"
        "  --reasoning-effort <str>   Payload reasoning_effort (default none; use 'off' to omit)\n"
        "  --terse / --no-terse       Enable/disable concise fallback system instruction (default terse)\n"
        "  --strip-think / --no-strip-think  Strip <think>...</think> blocks (default on)\n"
        "  --timeout-sec <N>          Per-request socket timeout seconds (default 120)\n"
        "  --max-retries <N>          Max retries per record on 409/429/5xx/network errors (default 6)\n"
        "  --backoff-base-ms <N>      Exponential backoff base in ms (default 1000)\n"
        "  --slow-response-ms <N>     Latency threshold for shared-host polite slowdown (default 15000)\n"
        "  --min-chars <N>            Reject outputs shorter than N bytes (default 4)\n"
        "  --limit <N>                Stop after dispatching N pending items (0 = all)\n"
        "  --resume / --no-resume     Skip IDs already present in --output (default resume)\n");
}

} // namespace

int cmd_distill(int argc, char** argv) {
    FlintConfig fcfg;
    std::vector<std::string> config_files;

    // CLI overrides applied after config files
    bool has_endpoint = false, has_model = false, has_key = false;
    bool has_input = false, has_output = false, has_mode = false;
    bool has_conc = false, has_maxtok = false, has_temp = false, has_topp = false;
    bool has_reason = false, has_terse = false, has_strip = false;
    bool has_timeout = false, has_retries = false, has_backoff = false, has_slow = false;
    bool has_resume = false;
    DistillConfig ov;
    u32 min_chars = 4;
    u64 limit_n = 0;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[distill] Missing value for %s\n", f);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_distill_usage(); return 0; }
        else if (a == "--config" || a == "-c") { if (auto* v = need(a.c_str())) config_files.emplace_back(v); else return 1; }
        else if (a == "--endpoint")         { if (auto* v = need(a.c_str())) { ov.endpoint_url = v; has_endpoint = true; } else return 1; }
        else if (a == "--model" || a == "-m") { if (auto* v = need(a.c_str())) { ov.model = v; has_model = true; } else return 1; }
        else if (a == "--api-key-file")     { if (auto* v = need(a.c_str())) { ov.api_key_file = v; has_key = true; } else return 1; }
        else if (a == "--input" || a == "-i")  { if (auto* v = need(a.c_str())) { ov.input_path = v; has_input = true; } else return 1; }
        else if (a == "--output" || a == "-o") { if (auto* v = need(a.c_str())) { ov.output_path = v; has_output = true; } else return 1; }
        else if (a == "--mode")             { if (auto* v = need(a.c_str())) { ov.mode = v; has_mode = true; } else return 1; }
        else if (a == "--concurrency")      { if (auto* v = need(a.c_str())) { ov.concurrency = static_cast<u32>(std::atoi(v)); has_conc = true; } else return 1; }
        else if (a == "--max-tokens")       { if (auto* v = need(a.c_str())) { ov.max_tokens = static_cast<u32>(std::atoi(v)); has_maxtok = true; } else return 1; }
        else if (a == "--temperature")      { if (auto* v = need(a.c_str())) { ov.temperature = static_cast<f32>(std::atof(v)); has_temp = true; } else return 1; }
        else if (a == "--top-p")            { if (auto* v = need(a.c_str())) { ov.top_p = static_cast<f32>(std::atof(v)); has_topp = true; } else return 1; }
        else if (a == "--reasoning-effort") { if (auto* v = need(a.c_str())) { ov.reasoning_effort = v; has_reason = true; } else return 1; }
        else if (a == "--terse")            { ov.terse = true; has_terse = true; }
        else if (a == "--no-terse")         { ov.terse = false; has_terse = true; }
        else if (a == "--strip-think")      { ov.strip_think_tags = true; has_strip = true; }
        else if (a == "--no-strip-think")   { ov.strip_think_tags = false; has_strip = true; }
        else if (a == "--timeout-sec")      { if (auto* v = need(a.c_str())) { ov.timeout_sec = static_cast<u32>(std::atoi(v)); has_timeout = true; } else return 1; }
        else if (a == "--max-retries")      { if (auto* v = need(a.c_str())) { ov.max_retries = static_cast<u32>(std::atoi(v)); has_retries = true; } else return 1; }
        else if (a == "--backoff-base-ms")  { if (auto* v = need(a.c_str())) { ov.backoff_base_ms = static_cast<u32>(std::atoi(v)); has_backoff = true; } else return 1; }
        else if (a == "--slow-response-ms") { if (auto* v = need(a.c_str())) { ov.slow_response_ms = static_cast<u32>(std::atoi(v)); has_slow = true; } else return 1; }
        else if (a == "--min-chars")        { if (auto* v = need(a.c_str())) min_chars = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--limit")            { if (auto* v = need(a.c_str())) limit_n = std::strtoull(v, nullptr, 10); else return 1; }
        else if (a == "--resume")           { ov.resume = true; has_resume = true; }
        else if (a == "--no-resume")        { ov.resume = false; has_resume = true; }
        else {
            std::fprintf(stderr, "[distill] Unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (!config_files.empty()) {
        Status st = ConfigLoader::load_files(config_files, fcfg);
        if (!st.ok()) {
            std::fprintf(stderr, "[distill][ERROR] %s\n", st.message.c_str());
            return 1;
        }
    }

    DistillConfig cfg = fcfg.distill;
    if (has_endpoint) cfg.endpoint_url     = ov.endpoint_url;
    if (has_model)    cfg.model            = ov.model;
    if (has_key)      cfg.api_key_file     = ov.api_key_file;
    if (has_input)    cfg.input_path       = ov.input_path;
    if (has_output)   cfg.output_path      = ov.output_path;
    if (has_mode)     cfg.mode             = ov.mode;
    if (has_conc)     cfg.concurrency      = ov.concurrency;
    if (has_maxtok)   cfg.max_tokens       = ov.max_tokens;
    if (has_temp)     cfg.temperature      = ov.temperature;
    if (has_topp)     cfg.top_p            = ov.top_p;
    if (has_reason)   cfg.reasoning_effort = ov.reasoning_effort;
    if (has_terse)    cfg.terse            = ov.terse;
    if (has_strip)    cfg.strip_think_tags = ov.strip_think_tags;
    if (has_timeout)  cfg.timeout_sec      = ov.timeout_sec;
    if (has_retries)  cfg.max_retries      = ov.max_retries;
    if (has_backoff)  cfg.backoff_base_ms  = ov.backoff_base_ms;
    if (has_slow)     cfg.slow_response_ms = ov.slow_response_ms;
    if (has_resume)   cfg.resume           = ov.resume;

    if (cfg.input_path.empty() || cfg.output_path.empty()) {
        std::fprintf(stderr, "[distill][ERROR] --input and --output are required.\n");
        return 1;
    }
    if (cfg.mode != "sft" && cfg.mode != "textbook" && cfg.mode != "dpo_refine") {
        std::fprintf(stderr, "[distill][ERROR] Invalid --mode '%s' (expected sft | textbook | dpo_refine)\n",
                     cfg.mode.c_str());
        return 1;
    }
    if (cfg.concurrency == 0) cfg.concurrency = 1;
    if (cfg.concurrency > 8) {
        std::fprintf(stderr, "[distill][WARN] Clamping concurrency from %u to 8 for host politeness.\n", cfg.concurrency);
        cfg.concurrency = 8;
    }

    distill::ParsedHttpUrl parsed_url;
    std::string url_err;
    if (!distill::parse_http_url(cfg.endpoint_url, parsed_url, &url_err)) {
        std::fprintf(stderr, "[distill][ERROR] Invalid endpoint URL '%s': %s\n",
                     cfg.endpoint_url.c_str(), url_err.c_str());
        return 1;
    }

    const std::string api_key = load_api_key(cfg.api_key_file);
    if (!cfg.api_key_file.empty() && api_key.empty()) {
        std::fprintf(stderr, "[distill][ERROR] Failed to read non-empty API key from %s\n",
                     cfg.api_key_file.c_str());
        return 1;
    }

    // 1. Scan existing output for resume IDs
    std::unordered_set<std::string> done_ids;
    if (cfg.resume && std::filesystem::exists(cfg.output_path)) {
        std::ifstream existing(cfg.output_path);
        std::string line;
        while (std::getline(existing, line)) {
            if (line.empty()) continue;
            json::Value obj;
            if (json::parse(line, obj) && obj.is_object()) {
                std::string id = obj.get_string("id");
                if (!id.empty()) done_ids.insert(std::move(id));
            }
        }
    }

    // 2. Load pending input seeds
    std::ifstream ifs(cfg.input_path);
    if (!ifs) {
        std::fprintf(stderr, "[distill][ERROR] Cannot open input JSONL: %s\n", cfg.input_path.c_str());
        return 1;
    }

    std::vector<SeedRecord> pending;
    u64 total_input = 0;
    u64 resumed_skipped = 0;
    u64 malformed_skipped = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        ++total_input;
        json::Value obj;
        if (!json::parse(line, obj) || !obj.is_object()) {
            ++malformed_skipped;
            continue;
        }
        SeedRecord rec;
        rec.id      = obj.get_string("id");
        if (rec.id.empty()) rec.id = "row_" + std::to_string(total_input);
        rec.task    = obj.get_string("task");
        rec.system  = obj.get_string("system");
        rec.prompt  = obj.get_string("prompt");
        if (rec.prompt.empty()) rec.prompt = obj.get_string("topic");
        rec.student = obj.get_string("student");
        if (rec.student.empty()) rec.student = obj.get_string("rejected");

        // Fallback for ChatML {"messages":[...]} input rows
        if (rec.prompt.empty()) {
            if (const json::Value* msgs = obj.get("messages"); msgs && msgs->is_array()) {
                for (const auto& m : msgs->aval) {
                    if (!m.is_object()) continue;
                    const std::string role = m.get_string("role");
                    const std::string content = m.get_string("content");
                    if (role == "system" && rec.system.empty()) rec.system = content;
                    else if (role == "user") rec.prompt = content;
                    else if (role == "assistant" && rec.student.empty()) rec.student = content;
                }
            }
        }

        if (rec.prompt.empty() || (cfg.mode == "dpo_refine" && rec.student.empty())) {
            ++malformed_skipped;
            continue;
        }
        if (cfg.resume && done_ids.find(rec.id) != done_ids.end()) {
            ++resumed_skipped;
            continue;
        }
        pending.push_back(std::move(rec));
        if (limit_n > 0 && pending.size() >= limit_n) {
            break;
        }
    }

    std::printf("[distill] endpoint=%s | model=%s | mode=%s | concurrency=%u | reasoning_effort=%s\n",
                cfg.endpoint_url.c_str(), cfg.model.c_str(), cfg.mode.c_str(),
                cfg.concurrency, cfg.reasoning_effort.empty() ? "(omit)" : cfg.reasoning_effort.c_str());
    std::printf("[distill] input=%llu rows | resumed_skip=%llu | malformed_skip=%llu | pending=%zu\n",
                static_cast<unsigned long long>(total_input),
                static_cast<unsigned long long>(resumed_skipped),
                static_cast<unsigned long long>(malformed_skipped),
                pending.size());
    std::fflush(stdout);

    if (pending.empty()) {
        std::printf("[distill][DONE] Nothing pending to distill.\n");
        return 0;
    }

    // Ensure output parent directory exists
    std::error_code ec;
    const std::filesystem::path out_p(cfg.output_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path(), ec);
    }
    std::ofstream ofs(cfg.output_path, cfg.resume ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
    if (!ofs) {
        std::fprintf(stderr, "[distill][ERROR] Cannot open output JSONL for writing: %s\n", cfg.output_path.c_str());
        return 1;
    }

    g_distill_stop.store(false);
    std::signal(SIGINT, handle_distill_signal);
    std::signal(SIGTERM, handle_distill_signal);
    std::signal(SIGPIPE, SIG_IGN);

    // Shared work queue, output mutex, and polite global backoff gate
    std::atomic<std::size_t> next_idx{0};
    std::atomic<u64> ok_count{0};
    std::atomic<u64> skip_count{0};
    std::atomic<u64> fail_count{0};
    std::atomic<u64> retry_count{0};
    std::atomic<u64> backoff_events{0};
    std::atomic<u64> total_lat_ms_x10{0};

    std::mutex out_mu;
    std::mutex cooldown_mu;
    auto cooldown_until = std::chrono::steady_clock::now();

    auto wait_cooldown = [&]() {
        while (!g_distill_stop.load()) {
            std::chrono::steady_clock::time_point target;
            {
                std::lock_guard<std::mutex> lk(cooldown_mu);
                target = cooldown_until;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= target) break;
            const auto rem = std::min(target - now, std::chrono::steady_clock::duration(std::chrono::milliseconds(250)));
            std::this_thread::sleep_for(rem);
        }
    };

    auto push_cooldown = [&](u64 ms) {
        std::lock_guard<std::mutex> lk(cooldown_mu);
        const auto candidate = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        if (candidate > cooldown_until) cooldown_until = candidate;
    };

    const auto t_start = std::chrono::steady_clock::now();
    std::atomic<u64> last_report_done{0};

    auto worker_fn = [&](u32 wid) {
        while (!g_distill_stop.load()) {
            const std::size_t idx = next_idx.fetch_add(1);
            if (idx >= pending.size()) break;

            const SeedRecord& rec = pending[idx];
            const std::string payload = build_teacher_request_json(cfg, rec);

            bool succeeded = false;
            std::string clean_answer;
            std::string last_err;

            for (u32 attempt = 0; attempt <= cfg.max_retries && !g_distill_stop.load(); ++attempt) {
                wait_cooldown();
                if (g_distill_stop.load()) break;

                HttpResponse resp = http_post_json(parsed_url, api_key, payload, cfg.timeout_sec);

                // Shared-host latency guard: gently pace down if teacher is serving heavy live traffic
                if (resp.transport_ok && resp.latency_ms >= static_cast<double>(cfg.slow_response_ms)) {
                    backoff_events.fetch_add(1);
                    push_cooldown(cfg.backoff_base_ms);
                }

                const bool retryable_http =
                    resp.transport_ok &&
                    (resp.status_code == 408 || resp.status_code == 409 ||
                     resp.status_code == 429 || resp.status_code >= 500);

                if (!resp.transport_ok || retryable_http) {
                    last_err = resp.transport_ok
                             ? ("HTTP " + std::to_string(resp.status_code))
                             : resp.error;
                    if (attempt < cfg.max_retries) {
                        retry_count.fetch_add(1);
                        backoff_events.fetch_add(1);
                        const u64 shift = std::min<u64>(attempt, 5);
                        const u64 delay_ms = std::min<u64>(
                            30000ULL,
                            static_cast<u64>(cfg.backoff_base_ms) * (1ULL << shift) + static_cast<u64>((wid * 137U) % 400U));
                        push_cooldown(delay_ms);
                        continue;
                    }
                    break;
                }

                if (resp.status_code != 200) {
                    last_err = "Non-retryable HTTP " + std::to_string(resp.status_code) + ": " +
                               resp.body.substr(0, 180);
                    break;
                }

                std::string raw_content;
                if (!extract_assistant_content(resp.body, raw_content, last_err)) {
                    if (attempt < cfg.max_retries) {
                        retry_count.fetch_add(1);
                        push_cooldown(cfg.backoff_base_ms);
                        continue;
                    }
                    break;
                }

                clean_answer = cfg.strip_think_tags
                             ? distill::strip_think_blocks(raw_content)
                             : distill::trim_whitespace(raw_content);
                total_lat_ms_x10.fetch_add(static_cast<u64>(resp.latency_ms * 10.0));
                succeeded = true;
                break;
            }

            if (g_distill_stop.load() && !succeeded) {
                break;
            }

            if (!succeeded) {
                fail_count.fetch_add(1);
                std::lock_guard<std::mutex> lk(out_mu);
                std::fprintf(stderr, "[distill][WARN] id=%s failed after retries: %s\n",
                             rec.id.c_str(), last_err.c_str());
            } else if (clean_answer.size() < min_chars) {
                skip_count.fetch_add(1);
            } else if (cfg.mode == "dpo_refine" && clean_answer == distill::trim_whitespace(rec.student)) {
                // Skip identical chosen/rejected pairs
                skip_count.fetch_add(1);
            } else {
                const std::string json_line = serialize_distilled_line(cfg, rec, clean_answer);
                std::lock_guard<std::mutex> lk(out_mu);
                ofs << json_line << "\n";
                ofs.flush();
                ok_count.fetch_add(1);
            }

            const u64 done_now = ok_count.load() + skip_count.load() + fail_count.load();
            u64 prev_rep = last_report_done.load();
            const u64 step_rep = pending.size() >= 100 ? 20ULL : std::max<u64>(1ULL, pending.size() / 5ULL);
            if ((done_now >= prev_rep + step_rep || done_now == pending.size()) &&
                last_report_done.compare_exchange_strong(prev_rep, done_now)) {
                const double elapsed = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
                const u64 ok_v = ok_count.load();
                const double avg_lat = ok_v > 0 ? (static_cast<double>(total_lat_ms_x10.load()) / 10.0 / static_cast<double>(ok_v)) : 0.0;
                std::lock_guard<std::mutex> lk(out_mu);
                std::printf("[distill] %llu/%zu (ok=%llu skip=%llu fail=%llu) | %.2f req/s | avg_lat=%.0fms | retries=%llu backoffs=%llu | elapsed=%.1fs\n",
                            static_cast<unsigned long long>(done_now), pending.size(),
                            static_cast<unsigned long long>(ok_v),
                            static_cast<unsigned long long>(skip_count.load()),
                            static_cast<unsigned long long>(fail_count.load()),
                            static_cast<double>(done_now) / elapsed,
                            avg_lat,
                            static_cast<unsigned long long>(retry_count.load()),
                            static_cast<unsigned long long>(backoff_events.load()),
                            elapsed);
                std::fflush(stdout);
            }
        }
    };

    const u32 n_threads = static_cast<u32>(std::min<std::size_t>(cfg.concurrency, pending.size()));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (u32 w = 0; w < n_threads; ++w) {
        workers.emplace_back(worker_fn, w);
    }
    for (auto& th : workers) {
        th.join();
    }

    const double total_s = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    std::printf("[distill][%s] ok=%llu skip=%llu fail=%llu retries=%llu backoffs=%llu elapsed=%.1fs -> %s\n",
                g_distill_stop.load() ? "STOPPED" : "DONE",
                static_cast<unsigned long long>(ok_count.load()),
                static_cast<unsigned long long>(skip_count.load()),
                static_cast<unsigned long long>(fail_count.load()),
                static_cast<unsigned long long>(retry_count.load()),
                static_cast<unsigned long long>(backoff_events.load()),
                total_s,
                cfg.output_path.c_str());

    return (fail_count.load() > 0 && ok_count.load() == 0) ? 2 : 0;
}

} // namespace flint
