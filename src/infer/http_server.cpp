#include "flint/config.hpp"
#include "flint/model.hpp"
#include "flint/types.hpp"
#include "../align/chat_data.hpp"
#include "../tokenizer/bpe.hpp"

#if FLINT_CUDA_TYPES_AVAILABLE
#include "engine.hpp"
#endif

#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifdef __linux__
#include <sys/epoll.h>
#else
#include <poll.h>
#endif

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace flint {

#if FLINT_CUDA_TYPES_AVAILABLE

namespace {

std::atomic<bool> g_server_stop{false};

void handle_sigint(int) {
    g_server_stop.store(true);
}

bool send_all(int fd, const char* data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(int fd, int status_code, const char* status_text, const std::string& body) {
    char hdr[512];
    std::snprintf(hdr, sizeof(hdr),
                  "HTTP/1.1 %d %s\r\n"
                  "Content-Type: application/json; charset=utf-8\r\n"
                  "Content-Length: %zu\r\n"
                  "Access-Control-Allow-Origin: *\r\n"
                  "Connection: close\r\n\r\n",
                  status_code, status_text, body.size());
    (void)send_all(fd, hdr, std::strlen(hdr));
    (void)send_str(fd, body);
}

struct ParsedHttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, ParsedHttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    std::size_t header_end = std::string::npos;
    std::size_t content_len = 0;

    // Set 10s read timeout on client socket
    struct timeval tv{};
    tv.tv_sec  = 10;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    while (true) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) break;
        buf.append(tmp, static_cast<std::size_t>(n));
        if (header_end == std::string::npos) {
            header_end = buf.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string headers = buf.substr(0, header_end);
                // Case-insensitive search for Content-Length
                std::string lower = headers;
                for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                std::size_t cl = lower.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = std::strtoull(headers.c_str() + cl + 15, nullptr, 10);
                }
            }
        }
        if (header_end != std::string::npos && buf.size() >= header_end + 4 + content_len) {
            break;
        }
        if (buf.size() > 4ULL * MiB) return false;
    }

    if (header_end == std::string::npos) return false;
    const std::size_t line_end = buf.find("\r\n");
    if (line_end == std::string::npos) return false;
    const std::string req_line = buf.substr(0, line_end);
    const std::size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    const std::size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;

    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);
    if (header_end + 4 <= buf.size()) {
        req.body = buf.substr(header_end + 4, content_len);
    }
    return true;
}

void handle_client(int client_fd,
                   InferenceEngine& engine,
                   const BPETokenizer& tok,
                   const std::string& model_name,
                   const InferConfig& default_cfg) {
    int one = 1;
    ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    ParsedHttpRequest req;
    if (!read_http_request(client_fd, req)) {
        ::close(client_fd);
        return;
    }

    if (req.method == "OPTIONS") {
        const char* cors =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        (void)send_all(client_fd, cors, std::strlen(cors));
        ::close(client_fd);
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        char body[512];
        std::snprintf(body, sizeof(body),
                      "{\"status\":\"ok\",\"model\":\"%s\",\"dtype\":\"%s\","
                      "\"kv_free_blocks\":%u,\"kv_total_blocks\":%u,\"arena_mb\":%.2f}",
                      json::escape(model_name).c_str(),
                      dtype_name(engine.weight_dtype()),
                      engine.free_kv_blocks(),
                      engine.total_kv_blocks(),
                      static_cast<double>(engine.arena().peak_bytes()) / static_cast<double>(MiB));
        send_json_response(client_fd, 200, "OK", body);
        ::close(client_fd);
        return;
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        char body[512];
        std::snprintf(body, sizeof(body),
                      "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                      "\"owned_by\":\"flint-lm\"}]}",
                      json::escape(model_name).c_str());
        send_json_response(client_fd, 200, "OK", body);
        ::close(client_fd);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        json::Value body;
        if (!json::parse(req.body, body) || !body.is_object()) {
            send_json_response(client_fd, 400, "Bad Request", "{\"error\":\"Invalid JSON payload\"}");
            ::close(client_fd);
            return;
        }
        const json::Value* msgs_v = body.get("messages");
        if (!msgs_v || !msgs_v->is_array() || msgs_v->aval.empty()) {
            send_json_response(client_fd, 400, "Bad Request", "{\"error\":\"Missing messages array\"}");
            ::close(client_fd);
            return;
        }

        std::vector<ChatMessage> msgs;
        for (const auto& mv : msgs_v->aval) {
            if (!mv.is_object()) continue;
            msgs.push_back(ChatMessage{mv.get_string("role", "user"), mv.get_string("content", "")});
        }

        std::vector<u16> prompt_toks;
        std::vector<u8> dummy_mask;
        encode_chatml_raw(tok, msgs, true, prompt_toks, dummy_mask);

        const bool stream_sse = body.get_bool("stream", false);
        SamplingParams sp;
        sp.temperature        = static_cast<f32>(body.get_number("temperature", default_cfg.temperature));
        sp.top_k              = static_cast<i32>(body.get_int("top_k", default_cfg.top_k));
        sp.top_p              = static_cast<f32>(body.get_number("top_p", default_cfg.top_p));
        sp.min_p              = static_cast<f32>(body.get_number("min_p", default_cfg.min_p));
        sp.repetition_penalty = static_cast<f32>(body.get_number("repetition_penalty", default_cfg.repetition_penalty));
        sp.max_new_tokens     = static_cast<u32>(std::max<i64>(1, body.get_int("max_tokens", default_cfg.max_new_tokens)));
        sp.seed               = static_cast<u64>(body.get_int("seed", static_cast<i64>(std::time(nullptr))));

        const std::time_t now_ts = std::time(nullptr);
        char req_id[64];
        std::snprintf(req_id, sizeof(req_id), "chatcmpl-flint-%lld", static_cast<long long>(now_ts));

        GenerationRequest greq;
        greq.prompt_tokens = std::move(prompt_toks);
        greq.sampling      = sp;

        if (stream_sse) {
            const char* sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(client_fd, sse_hdr, std::strlen(sse_hdr))) {
                ::close(client_fd);
                return;
            }
            // Initial role delta
            {
                std::string chunk = "data: {\"id\":\"" + std::string(req_id) +
                    "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(now_ts) +
                    ",\"model\":\"" + json::escape(model_name) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                (void)send_str(client_fd, chunk);
            }
            greq.on_token = [&](u16, const std::string& piece) -> bool {
                std::string chunk = "data: {\"id\":\"" + std::string(req_id) +
                    "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(now_ts) +
                    ",\"model\":\"" + json::escape(model_name) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json::escape(piece) +
                    "\"},\"finish_reason\":null}]}\n\n";
                return send_str(client_fd, chunk);
            };

            GenerationResult gres = engine.submit_and_wait(greq);
            std::string end_chunk = "data: {\"id\":\"" + std::string(req_id) +
                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(now_ts) +
                ",\"model\":\"" + json::escape(model_name) +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                json::escape(gres.stats.finish_reason) + "\"}]}\n\ndata: [DONE]\n\n";
            (void)send_str(client_fd, end_chunk);
        } else {
            GenerationResult gres = engine.submit_and_wait(greq);
            if (!gres.status.ok()) {
                send_json_response(client_fd, 500, "Internal Server Error",
                                   "{\"error\":\"" + json::escape(gres.status.message) + "\"}");
            } else {
                char stats_buf[256];
                std::snprintf(stats_buf, sizeof(stats_buf),
                              "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
                              "\"timings\":{\"ttft_ms\":%.2f,\"total_ms\":%.2f,\"decode_tok_s\":%.2f}",
                              gres.stats.prompt_tokens, gres.stats.generated_tokens,
                              gres.stats.prompt_tokens + gres.stats.generated_tokens,
                              gres.stats.ttft_ms, gres.stats.total_ms, gres.stats.decode_tok_s);
                std::string resp = "{\"id\":\"" + std::string(req_id) +
                    "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(now_ts) +
                    ",\"model\":\"" + json::escape(model_name) +
                    "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                    json::escape(gres.text) + "\"},\"finish_reason\":\"" +
                    json::escape(gres.stats.finish_reason) + "\"}]," + std::string(stats_buf) + "}";
                send_json_response(client_fd, 200, "OK", resp);
            }
        }
        ::close(client_fd);
        return;
    }

    send_json_response(client_fd, 404, "Not Found", "{\"error\":\"Route not found\"}");
    ::close(client_fd);
}

void print_serve_usage() {
    std::printf(
        "Usage: flint serve --model <model.flint> --tokenizer <tok.ftok> [options]\n"
        "  --config <path>          Config file (repeatable)\n"
        "  --model <path>           Path to .flint weights (BF16/INT8/W4A16)\n"
        "  --tokenizer <path>       Path to .ftok tokenizer\n"
        "  --host <ip>              Bind host (default 127.0.0.1)\n"
        "  --port <port>            Bind port (default 8080)\n"
        "  --max-batch <N>          Max continuous batching concurrency (default 8)\n"
        "  --kv-blocks <N>          Total Paged KV physical blocks (default 1024)\n"
        "  --no-cuda-graph          Disable CUDA Graph decode capture\n"
        "  --max-vram-mb <N>        VRAM budget in MiB (<= 15360)\n");
}

void print_chat_usage() {
    std::printf(
        "Usage: flint chat --model <model.flint> --tokenizer <tok.ftok> [options]\n"
        "  --config <path>          Config file (repeatable)\n"
        "  --model <path>           Path to .flint weights (BF16/INT8/W4A16)\n"
        "  --tokenizer <path>       Path to .ftok tokenizer\n"
        "  --system <text>          System prompt\n"
        "  --prompt <text>          Single-shot prompt (non-interactive) and exit\n"
        "  --batch-jsonl <path>     Batch inference input JSONL ({id,task,system,prompt}) for on-policy generation\n"
        "  --out-jsonl <path>       Batch inference output JSONL ({id,task,system,prompt,student,...})\n"
        "  --resume                 Skip already-generated IDs in --out-jsonl\n"
        "  --limit <N>              Max records to process in --batch-jsonl mode\n"
        "  --temperature <float>    Sampling temperature (0 = greedy, default 0.7)\n"
        "  --top-k <int>            Top-K cutoff (default 40)\n"
        "  --top-p <float>          Top-P nucleus (default 0.9)\n"
        "  --min-p <float>          Min-P filter (default 0.05)\n"
        "  --repetition-penalty <f> Repetition penalty (alias --rep-penalty, default 1.12)\n"
        "  --max-tokens <N>         Max generated tokens per turn (default 256)\n"
        "  --seed <N>               Sampling RNG seed (default 42)\n"
        "  --no-cuda-graph          Disable CUDA Graph decode capture\n"
        "  --raw                    Skip ChatML wrapping (raw text completion mode)\n");
}

} // namespace

int cmd_serve(int argc, char** argv) {
    FlintConfig cfg;
    std::vector<std::string> config_files;
    std::string model_path, tok_path, host_ov;
    i32 port_ov = -1, batch_ov = -1, kv_ov = -1;
    i64 max_vram_ov = -1;
    bool no_graph = false;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[serve] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_serve_usage(); return 0; }
        else if (a == "--config" || a == "-c") { if (auto* v = need(a.c_str())) config_files.emplace_back(v); else return 1; }
        else if (a == "--model" || a == "-m")  { if (auto* v = need(a.c_str())) model_path = v; else return 1; }
        else if (a == "--tokenizer" || a == "-t") { if (auto* v = need(a.c_str())) tok_path = v; else return 1; }
        else if (a == "--host")        { if (auto* v = need(a.c_str())) host_ov = v; else return 1; }
        else if (a == "--port")        { if (auto* v = need(a.c_str())) port_ov = std::atoi(v); else return 1; }
        else if (a == "--max-batch")   { if (auto* v = need(a.c_str())) batch_ov = std::atoi(v); else return 1; }
        else if (a == "--kv-blocks")   { if (auto* v = need(a.c_str())) kv_ov = std::atoi(v); else return 1; }
        else if (a == "--max-vram-mb") { if (auto* v = need(a.c_str())) max_vram_ov = std::atoll(v); else return 1; }
        else if (a == "--no-cuda-graph") { no_graph = true; }
        else { std::fprintf(stderr, "[serve] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (!config_files.empty()) {
        Status st = ConfigLoader::load_files(config_files, cfg);
        if (!st.ok()) { std::fprintf(stderr, "[serve][ERROR] %s\n", st.message.c_str()); return 1; }
    }
    if (!model_path.empty()) cfg.infer.model_path = model_path;
    if (!tok_path.empty())   cfg.infer.tokenizer_path = tok_path;
    if (!host_ov.empty())    cfg.infer.http_host = host_ov;
    if (port_ov > 0)         cfg.infer.http_port = static_cast<u16>(port_ov);
    if (batch_ov > 0)        cfg.infer.max_batch_size = static_cast<u32>(batch_ov);
    if (kv_ov > 0)           cfg.infer.kv_num_blocks = static_cast<u32>(kv_ov);
    if (max_vram_ov > 0)     cfg.vram_guard.max_vram_mb = static_cast<u64>(max_vram_ov);
    if (no_graph)            cfg.infer.use_cuda_graph = false;

    if (cfg.infer.model_path.empty() || cfg.infer.tokenizer_path.empty()) {
        std::fprintf(stderr, "[serve][ERROR] --model and --tokenizer are required.\n");
        return 1;
    }

    BPETokenizer tok;
    Status st = tok.load(cfg.infer.tokenizer_path);
    if (!st.ok()) { std::fprintf(stderr, "[serve][ERROR] Tokenizer: %s\n", st.message.c_str()); return 1; }

    InferenceEngine engine;
    st = engine.init(cfg.infer, cfg.vram_guard, &tok);
    if (!st.ok()) { std::fprintf(stderr, "[serve][ERROR] Engine init: %s\n", st.message.c_str()); return 1; }
    std::printf("%s\n", engine.arena().format_report("FlintLM Inference Arena").c_str());

    engine.start_scheduler();

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::fprintf(stderr, "[serve][ERROR] socket() failed\n");
        engine.stop_scheduler();
        return 1;
    }
    int reuse = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    int flags = ::fcntl(listen_fd, F_GETFL, 0);
    ::fcntl(listen_fd, F_SETFL, flags | O_NONBLOCK);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg.infer.http_port);
    if (::inet_pton(AF_INET, cfg.infer.http_host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(listen_fd, 128) < 0) {
        std::fprintf(stderr, "[serve][ERROR] bind/listen failed on %s:%u (%s)\n",
                     cfg.infer.http_host.c_str(), cfg.infer.http_port, std::strerror(errno));
        ::close(listen_fd);
        engine.stop_scheduler();
        return 1;
    }

    g_server_stop.store(false);
    std::signal(SIGINT, handle_sigint);
    std::signal(SIGTERM, handle_sigint);
    std::signal(SIGPIPE, SIG_IGN);

    const std::string model_name = engine.model_config().name + "-" + dtype_name(engine.weight_dtype());
    std::printf("[serve] Pure C++20 epoll OpenAI HTTP/SSE Server listening on http://%s:%u\n"
                "[serve] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions (model=%s, batch=%u, graph=%s)\n",
                cfg.infer.http_host.c_str(), cfg.infer.http_port, model_name.c_str(),
                cfg.infer.max_batch_size, cfg.infer.use_cuda_graph ? "on" : "off");
    std::fflush(stdout);

    std::mutex client_mu;
    std::condition_variable client_cv;
    u64 active_clients = 0;
    auto spawn_client = [&](int cfd) {
        {
            std::lock_guard<std::mutex> lk(client_mu);
            ++active_clients;
        }
        std::thread([cfd, &engine, &tok, model_name, icfg = cfg.infer,
                     &client_mu, &client_cv, &active_clients]() {
            handle_client(cfd, engine, tok, model_name, icfg);
            {
                std::lock_guard<std::mutex> lk(client_mu);
                --active_clients;
            }
            client_cv.notify_all();
        }).detach();
    };

#ifdef __linux__
    int epfd = ::epoll_create1(0);
    epoll_event ev{};
    ev.events  = EPOLLIN;
    ev.data.fd = listen_fd;
    ::epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd, &ev);

    epoll_event events[32];
    while (!g_server_stop.load()) {
        int nfds = ::epoll_wait(epfd, events, 32, 200);
        if (nfds < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < nfds; ++i) {
            if (events[i].data.fd == listen_fd) {
                while (true) {
                    sockaddr_in cli{};
                    socklen_t clilen = sizeof(cli);
                    int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clilen);
                    if (cfd < 0) {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        break;
                    }
                    spawn_client(cfd);
                }
            }
        }
    }
    ::close(epfd);
#else
    pollfd pfd{};
    pfd.fd     = listen_fd;
    pfd.events = POLLIN;
    while (!g_server_stop.load()) {
        int r = ::poll(&pfd, 1, 200);
        if (r > 0 && (pfd.revents & POLLIN)) {
            sockaddr_in cli{};
            socklen_t clilen = sizeof(cli);
            int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clilen);
            if (cfd >= 0) {
                spawn_client(cfd);
            }
        }
    }
#endif

    std::printf("\n[serve] Shutting down cleanly (draining in-flight requests)...\n");
    ::close(listen_fd);
    {
        std::unique_lock<std::mutex> lk(client_mu);
        client_cv.wait(lk, [&]() { return active_clients == 0; });
    }
    engine.stop_scheduler();
    return 0;
}

int cmd_chat(int argc, char** argv) {
    FlintConfig cfg;
    std::vector<std::string> config_files;
    std::string model_path, tok_path;
    std::string system_prompt = "You are FlintLM, a helpful, concise bilingual assistant.";
    std::string single_prompt;
    std::string batch_jsonl_in;
    std::string batch_jsonl_out;
    bool batch_resume = false;
    u64 batch_limit   = 0;
    SamplingParams sp;
    bool no_graph = false;
    bool raw_mode = false;
    i64 max_vram_ov = -1;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "[chat] Missing value for %s\n", f); return nullptr; }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_chat_usage(); return 0; }
        else if (a == "--config" || a == "-c")    { if (auto* v = need(a.c_str())) config_files.emplace_back(v); else return 1; }
        else if (a == "--model" || a == "-m")     { if (auto* v = need(a.c_str())) model_path = v; else return 1; }
        else if (a == "--tokenizer" || a == "-t") { if (auto* v = need(a.c_str())) tok_path = v; else return 1; }
        else if (a == "--system")                 { if (auto* v = need(a.c_str())) system_prompt = v; else return 1; }
        else if (a == "--prompt" || a == "-p")    { if (auto* v = need(a.c_str())) single_prompt = v; else return 1; }
        else if (a == "--batch-jsonl")            { if (auto* v = need(a.c_str())) batch_jsonl_in = v; else return 1; }
        else if (a == "--out-jsonl")              { if (auto* v = need(a.c_str())) batch_jsonl_out = v; else return 1; }
        else if (a == "--resume")                 { batch_resume = true; }
        else if (a == "--limit")                  { if (auto* v = need(a.c_str())) batch_limit = std::strtoull(v, nullptr, 10); else return 1; }
        else if (a == "--temperature")            { if (auto* v = need(a.c_str())) sp.temperature = static_cast<f32>(std::atof(v)); else return 1; }
        else if (a == "--top-k")                  { if (auto* v = need(a.c_str())) sp.top_k = std::atoi(v); else return 1; }
        else if (a == "--top-p")                  { if (auto* v = need(a.c_str())) sp.top_p = static_cast<f32>(std::atof(v)); else return 1; }
        else if (a == "--min-p")                  { if (auto* v = need(a.c_str())) sp.min_p = static_cast<f32>(std::atof(v)); else return 1; }
        else if (a == "--repetition-penalty" || a == "--rep-penalty") {
            if (auto* v = need(a.c_str())) sp.repetition_penalty = static_cast<f32>(std::atof(v)); else return 1;
        }
        else if (a == "--max-tokens")             { if (auto* v = need(a.c_str())) sp.max_new_tokens = static_cast<u32>(std::atoi(v)); else return 1; }
        else if (a == "--seed")                   { if (auto* v = need(a.c_str())) sp.seed = std::strtoull(v, nullptr, 10); else return 1; }
        else if (a == "--max-vram-mb")            { if (auto* v = need(a.c_str())) max_vram_ov = std::atoll(v); else return 1; }
        else if (a == "--no-cuda-graph")          { no_graph = true; }
        else if (a == "--raw")                    { raw_mode = true; }
        else { std::fprintf(stderr, "[chat] Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (!config_files.empty()) {
        Status st = ConfigLoader::load_files(config_files, cfg);
        if (!st.ok()) { std::fprintf(stderr, "[chat][ERROR] %s\n", st.message.c_str()); return 1; }
    }
    if (!model_path.empty()) cfg.infer.model_path = model_path;
    if (!tok_path.empty())   cfg.infer.tokenizer_path = tok_path;
    if (no_graph)            cfg.infer.use_cuda_graph = false;
    if (max_vram_ov > 0)     cfg.vram_guard.max_vram_mb = static_cast<u64>(max_vram_ov);
    cfg.infer.max_batch_size = 1;

    if (cfg.infer.model_path.empty() || cfg.infer.tokenizer_path.empty()) {
        std::fprintf(stderr, "[chat][ERROR] --model and --tokenizer are required.\n");
        return 1;
    }

    BPETokenizer tok;
    Status st = tok.load(cfg.infer.tokenizer_path);
    if (!st.ok()) { std::fprintf(stderr, "[chat][ERROR] Tokenizer: %s\n", st.message.c_str()); return 1; }

    InferenceEngine engine;
    st = engine.init(cfg.infer, cfg.vram_guard, &tok);
    if (!st.ok()) { std::fprintf(stderr, "[chat][ERROR] Engine init: %s\n", st.message.c_str()); return 1; }

    auto run_turn = [&](const std::vector<ChatMessage>& history, const std::string& raw_text) -> GenerationResult {
        std::vector<u16> prompt_toks;
        if (raw_mode) {
            prompt_toks = tok.encode(raw_text, false);
        } else {
            std::vector<u8> dummy_mask;
            encode_chatml_raw(tok, history, true, prompt_toks, dummy_mask);
        }
        return engine.generate(prompt_toks, sp, [](u16, const std::string& piece) -> bool {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
        });
    };

    if (!batch_jsonl_in.empty()) {
        if (batch_jsonl_out.empty()) {
            std::fprintf(stderr, "[chat][ERROR] --out-jsonl is required with --batch-jsonl.\n");
            return 1;
        }
        std::unordered_set<std::string> done_ids;
        if (batch_resume && std::filesystem::exists(batch_jsonl_out)) {
            std::ifstream ex(batch_jsonl_out);
            std::string ln;
            while (std::getline(ex, ln)) {
                json::Value obj;
                if (json::parse(ln, obj) && obj.is_object()) {
                    std::string id = obj.get_string("id");
                    if (!id.empty()) done_ids.insert(std::move(id));
                }
            }
        }
        std::ifstream ifs(batch_jsonl_in);
        if (!ifs) {
            std::fprintf(stderr, "[chat][ERROR] Cannot open --batch-jsonl: %s\n", batch_jsonl_in.c_str());
            return 1;
        }
        std::error_code ec;
        const std::filesystem::path op(batch_jsonl_out);
        if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path(), ec);
        std::ofstream ofs(batch_jsonl_out, batch_resume ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
        if (!ofs) {
            std::fprintf(stderr, "[chat][ERROR] Cannot open --out-jsonl: %s\n", batch_jsonl_out.c_str());
            return 1;
        }

        const auto bt0 = std::chrono::steady_clock::now();
        std::string ln;
        u64 row_no = 0, generated = 0, skipped = 0, total_gen_toks = 0;
        while (std::getline(ifs, ln)) {
            if (ln.empty()) continue;
            ++row_no;
            json::Value obj;
            if (!json::parse(ln, obj) || !obj.is_object()) continue;
            std::string id     = obj.get_string("id");
            if (id.empty()) id = "row_" + std::to_string(row_no);
            if (batch_resume && done_ids.find(id) != done_ids.end()) {
                ++skipped;
                continue;
            }
            const std::string task   = obj.get_string("task");
            const std::string sys    = obj.has("system") ? obj.get_string("system") : system_prompt;
            const std::string prompt = obj.get_string("prompt");
            if (prompt.empty()) continue;

            std::vector<ChatMessage> msgs;
            if (!sys.empty()) msgs.push_back({"system", sys});
            msgs.push_back({"user", prompt});

            std::vector<u16> ptoks;
            if (raw_mode) {
                ptoks = tok.encode(prompt, false);
            } else {
                std::vector<u8> dummy_mask;
                encode_chatml_raw(tok, msgs, true, ptoks, dummy_mask);
            }
            GenerationResult r = engine.generate(ptoks, sp, nullptr);
            ++sp.seed;
            if (!r.status.ok()) {
                std::fprintf(stderr, "[chat][WARN] id=%s failed: %s\n", id.c_str(), r.status.message.c_str());
                continue;
            }

            ofs << "{\"id\":\"" << json::escape(id)
                << "\",\"task\":\"" << json::escape(task)
                << "\",\"system\":\"" << json::escape(sys)
                << "\",\"prompt\":\"" << json::escape(prompt)
                << "\",\"student\":\"" << json::escape(r.text)
                << "\",\"gen_tokens\":" << r.stats.generated_tokens
                << ",\"finish_reason\":\"" << json::escape(r.stats.finish_reason) << "\"}\n";
            ofs.flush();
            ++generated;
            total_gen_toks += r.stats.generated_tokens;
            if ((generated % 50) == 0) {
                const double el = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count());
                std::printf("[chat-batch] gen=%llu (skip=%llu) | %.1f tok/s | %.2f req/s | elapsed=%.1fs\n",
                            static_cast<unsigned long long>(generated),
                            static_cast<unsigned long long>(skipped),
                            static_cast<double>(total_gen_toks) / el,
                            static_cast<double>(generated) / el, el);
                std::fflush(stdout);
            }
            if (batch_limit > 0 && generated >= batch_limit) break;
        }
        const double el = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - bt0).count());
        std::printf("[chat-batch][DONE] generated=%llu skipped=%llu tokens=%llu (%.1f tok/s) elapsed=%.1fs -> %s\n",
                    static_cast<unsigned long long>(generated),
                    static_cast<unsigned long long>(skipped),
                    static_cast<unsigned long long>(total_gen_toks),
                    static_cast<double>(total_gen_toks) / el,
                    el, batch_jsonl_out.c_str());
        return 0;
    }

    if (!single_prompt.empty()) {
        std::vector<ChatMessage> msgs;
        if (!system_prompt.empty()) msgs.push_back({"system", system_prompt});
        msgs.push_back({"user", single_prompt});
        GenerationResult r = run_turn(msgs, single_prompt);
        std::printf("\n\n[stats] prompt=%u tok | gen=%u tok | TTFT=%.2f ms | decode=%.1f tok/s | finish=%s\n",
                    r.stats.prompt_tokens, r.stats.generated_tokens,
                    r.stats.ttft_ms, r.stats.decode_tok_s, r.stats.finish_reason.c_str());
        return r.status.ok() ? 0 : 1;
    }

    std::printf("FlintLM Interactive CLI (%s, %s, graph=%s). Commands: /reset, /quit\n",
                engine.model_config().name.c_str(), dtype_name(engine.weight_dtype()),
                cfg.infer.use_cuda_graph ? "on" : "off");
    std::vector<ChatMessage> history;
    if (!system_prompt.empty()) history.push_back({"system", system_prompt});

    std::string line;
    while (true) {
        std::printf("\nUser> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/reset") {
            history.clear();
            if (!system_prompt.empty()) history.push_back({"system", system_prompt});
            std::printf("[Conversation reset]\n");
            continue;
        }
        if (line.empty()) continue;

        history.push_back({"user", line});
        std::printf("FlintLM> ");
        std::fflush(stdout);
        GenerationResult r = run_turn(history, line);
        std::printf("\n[TTFT: %.2f ms | Decode: %.1f tok/s | %u tok]\n",
                    r.stats.ttft_ms, r.stats.decode_tok_s, r.stats.generated_tokens);
        if (r.status.ok()) {
            history.push_back({"assistant", r.text});
        }
        ++sp.seed;
    }
    return 0;
}

#else

int cmd_serve(int, char**) {
    std::fprintf(stderr, "[serve] CUDA build is required to run FlintLM inference server.\n");
    return 2;
}

int cmd_chat(int, char**) {
    std::fprintf(stderr, "[chat] CUDA build is required to run FlintLM CLI chat.\n");
    return 2;
}

#endif

} // namespace flint
