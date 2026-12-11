// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — SSE/HTTP server implementation (Phase 4, zero dependencies).
//
// Deliberately small: one listening socket, one connection at a time, and only
// the endpoints the engine needs. This matches the charter's "no frameworks"
// rule and keeps the surface auditable.
#define _POSIX_C_SOURCE 200809L // strtok_r / strcasecmp
#define _DEFAULT_SOURCE        // memmem (glibc)
#include "touka/sse_server.h"

#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>

#define TOUKA_SSE_BACKLOG 8
#define TOUKA_SSE_MAX_REQ (1024u * 1024u)

// ---------------------------------------------------------------- parsing ----

static char *dup_range(const char *buf, size_t a, size_t b) {
    if (b < a || b - a > 4096u) {
        return nullptr;
    }
    char *p = (char *)malloc(b - a + 1);
    if (p == nullptr) {
        return nullptr;
    }
    memcpy(p, buf + a, b - a);
    p[b - a] = 0;
    return p;
}

int touka_http_parse(const char *buf, size_t len, touka_http_req_t *req) {
    if (buf == nullptr || len == 0) {
        return -1;
    }
    memset(req, 0, sizeof(*req));
    // request line
    size_t line_end = 0;
    while (line_end < len && buf[line_end] != '\r' && buf[line_end] != '\n') line_end++;
    if (line_end >= len) {
        return -1;
    }
    char first[1024];
    if (line_end >= sizeof(first)) {
        return -1;
    }
    memcpy(first, buf, line_end);
    first[line_end] = 0;
    {
        char *save = nullptr;
        char *method = strtok_r(first, " ", &save);
        char *target = method ? strtok_r(nullptr, " ", &save) : nullptr;
        if (method == nullptr || target == nullptr) {
            return -1;
        }
        snprintf(req->method, sizeof(req->method), "%s", method);
        const char *q = strchr(target, '?');
        if (q != nullptr) {
            snprintf(req->path, sizeof(req->path), "%.*s", (int)(q - target), target);
            snprintf(req->query, sizeof(req->query), "%s", q + 1);
        } else {
            snprintf(req->path, sizeof(req->path), "%s", target);
        }
    }
    // headers + body
    size_t pos = line_end;
    while (pos < len && (buf[pos] == '\r' || buf[pos] == '\n')) pos++;
    size_t clen = 0;
    int have_clen = 0;
    // HTTP framing: <request line> CRLF (<header line> CRLF)* CRLF <body>. The
    // body begins right after the empty line, so the loop must break on the
    // first blank line instead of skipping every consecutive CRLF (doing the
    // latter swallows the body and makes every Content-Length check fail).
    for (;;) {
        if (pos >= len) {
            break;
        }
        if (buf[pos] == '\r' || buf[pos] == '\n') {
            // terminating blank line: consume exactly one CRLF pair
            if (buf[pos] == '\r') pos++;
            if (pos < len && buf[pos] == '\n') pos++;
            break;
        }
        size_t e = pos;
        while (e < len && buf[e] != '\r' && buf[e] != '\n') {
            e++;
        }
        if (e == pos) { // safety: no progress possible
            break;
        }
        const char *line = buf + pos;
        const size_t ll = e - pos;
        const char *colon = (const char *)memchr(line, ':', ll);
        if (colon != nullptr) {
            const size_t nlen = (size_t)(colon - line);
            size_t vs = nlen + 1;
            while (vs < ll && (line[vs] == ' ' || line[vs] == '\t')) {
                vs++;
            }
            size_t ve = ll;
            while (ve > vs && (line[ve - 1] == ' ' || line[ve - 1] == '\t')) {
                ve--;
            }
            if (req->header_count < TOUKA_SSE_MAX_HEADERS && nlen < 512u && ve > vs) {
                req->headers[req->header_count][0] = dup_range(line, 0, nlen);
                req->headers[req->header_count][1] = dup_range(line, vs, ve);
                if (req->headers[req->header_count][0] != nullptr &&
                    req->headers[req->header_count][1] != nullptr) {
                    if (strcasecmp(req->headers[req->header_count][0], "content-length") == 0) {
                        clen = (size_t)strtoul(req->headers[req->header_count][1], nullptr, 10);
                        have_clen = 1;
                    }
                    req->header_count++;
                } else {
                    free(req->headers[req->header_count][0]);
                    free(req->headers[req->header_count][1]);
                    req->headers[req->header_count][0] = nullptr;
                    req->headers[req->header_count][1] = nullptr;
                }
            }
        }
        // advance past this header line and its own terminator
        pos = e;
        if (pos < len && buf[pos] == '\r') pos++;
        if (pos < len && buf[pos] == '\n') pos++;
    }
    if (getenv("TOUKA_SSE_DEBUG") != nullptr) {
        fprintf(stderr, "[parse] len=%zu pos=%zu clen=%zu have=%d\n", len, pos, clen,
                have_clen);
    }
    if (have_clen && clen > 0) {
        if (clen > TOUKA_SSE_MAX_BODY || pos + clen > len) {
            return -1;
        }
        req->body = (char *)malloc(clen + 1);
        if (req->body == nullptr) {
            return -1;
        }
        memcpy(req->body, buf + pos, clen);
        req->body[clen] = 0;
        req->body_len = clen;
    }
    return 0;
}

void touka_http_req_free(touka_http_req_t *req) {
    for (size_t i = 0; i < req->header_count; i++) {
        free(req->headers[i][0]);
        free(req->headers[i][1]);
    }
    free(req->body);
    memset(req, 0, sizeof(*req));
}

// ------------------------------------------------------------------- SSE -----

size_t touka_sse_event(char *out, size_t cap, const char *json) {
    if (out == nullptr || cap == 0) {
        return 0;
    }
    const int n = snprintf(out, cap, "data: %s\n\n", json != nullptr ? json : "");
    return n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

size_t touka_sse_chunk(char *out, size_t cap, const char *id, const char *model,
                       const char *delta_text) {
    if (out == nullptr || cap == 0) {
        return 0;
    }
    const char *i = id != nullptr ? id : "chatcmpl-0";
    const char *m = model != nullptr ? model : "touka";
    const char *d = delta_text != nullptr ? delta_text : "";
    const int n =
        snprintf(out, cap,
                 "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
                 "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},\"finish_reason\":null}]}"
                 "\n\n",
                 i, m, d);
    return n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

// --------------------------------------------------------------- transport ---

// Portable substring search (memmem is a GNU extension; keep C23-clean).
static const char *find_bytes(const char *hay, size_t haylen, const char *needle,
                              size_t needlelen) {
    if (needlelen == 0 || haylen < needlelen) {
        return nullptr;
    }
    for (size_t i = 0; i + needlelen <= haylen; i++) {
        if (memcmp(hay + i, needle, needlelen) == 0) {
            return hay + i;
        }
    }
    return nullptr;
}

static int write_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int send_response(int fd, int status, const char *ctype, const char *body,
                         size_t body_len) {
    char head[512];
    const char *reason = status == 200 ? "OK"
                           : status == 400 ? "Bad Request"
                           : status == 404 ? "Not Found"
                           : status == 405 ? "Method Not Allowed"
                                           : "Internal Server Error";
    const int hl = snprintf(head, sizeof(head),
                            "HTTP/1.1 %d %s\r\n"
                            "Content-Type: %s\r\n"
                            "Content-Length: %zu\r\n"
                            "Connection: close\r\n"
                            "\r\n",
                            status, reason, ctype != nullptr ? ctype : "text/plain", body_len);
    if (hl <= 0 || (size_t)hl >= sizeof(head)) {
        return -1;
    }
    (void)0;
    if (write_all(fd, head, (size_t)hl) != 0) {
        return -1;
    }
    if (body != nullptr && body_len > 0) {
        return write_all(fd, body, body_len);
    }
    return 0;
}

static int send_json(int fd, int status, const char *body) {
    return send_response(fd, status, "application/json", body, strlen(body));
}

static int begin_sse(int fd) {
    static const char head[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: keep-alive\r\n"
        "\r\n";
    return write_all(fd, head, sizeof(head) - 1);
}

// Extract a string field from a flat JSON body. Not a general parser: enough
// for {"model":..,"messages":[..],"stream":true,"max_tokens":N,"prompt":..}
static int json_get_str(const char *body, const char *key, char *dst, size_t cap) {
    if (body == nullptr || key == nullptr) {
        return 0;
    }
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (p == nullptr) {
        return 0;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == nullptr) {
        return 0;
    }
    while (*p == ' ' || *p == ':') p++;
    if (*p != '"') {
        return 0;
    }
    p++;
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
        }
        dst[n++] = *p++;
    }
    dst[n] = 0;
    return 1;
}

static int json_get_bool(const char *body, const char *key, int def) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (p == nullptr) {
        return def;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == nullptr) {
        return def;
    }
    while (*p == ' ' || *p == ':') p++;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def;
}

static long json_get_int(const char *body, const char *key, long def) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (p == nullptr) {
        return def;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == nullptr) {
        return def;
    }
    while (*p == ' ' || *p == ':') p++;
    return strtol(p, nullptr, 10);
}

static int handle_chat(const touka_sse_config_t *cfg, int fd, const touka_http_req_t *req) {
    const int stream = json_get_bool(req->body, "stream", 0);
    const long max_tokens = json_get_int(req->body, "max_tokens", 64);
    char model[128];
    if (!json_get_str(req->body, "model", model, sizeof(model))) {
        snprintf(model, sizeof(model), "%s", cfg->model_name);
    }
    char ev[4096];
    if (stream) {
        if (begin_sse(fd) != 0) {
            return -1;
        }
        // role announcement, then deltas, then the terminating chunk
        const int n = snprintf(
            ev, sizeof(ev),
            "data: {\"id\":\"chatcmpl-touka\",\"object\":\"chat.completion.chunk\","
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},"
            "\"finish_reason\":null}]}\n\n",
            model);
        if (n <= 0 || write_all(fd, ev, (size_t)n) != 0) {
            return -1;
        }
        long produced = 0;
        while (cfg->next_token != nullptr && produced < max_tokens) {
            char piece[1024];
            const size_t pl = cfg->next_token(cfg->gen_ctx, piece, sizeof(piece));
            if (pl == 0) {
                break;
            }
            piece[pl < sizeof(piece) ? pl : sizeof(piece) - 1] = 0;
            const size_t w = touka_sse_chunk(ev, sizeof(ev), "chatcmpl-touka", model, piece);
            if (w == 0 || write_all(fd, ev, w) != 0) {
                return -1;
            }
            produced++;
        }
        const int t = snprintf(
            ev, sizeof(ev),
            "data: {\"id\":\"chatcmpl-touka\",\"object\":\"chat.completion.chunk\","
            "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}"
            "\n\n",
            model);
        if (t <= 0 || write_all(fd, ev, (size_t)t) != 0 ||
            write_all(fd, "data: [DONE]\n\n", 14) != 0) {
            return -1;
        }
        if (cfg->on_generation_done != nullptr) {
            cfg->on_generation_done(cfg->gen_ctx);
        }
        return 0;
    }
    // non-streaming: accumulate the whole reply, then answer once
    char *acc = (char *)malloc(1u << 20);
    if (acc == nullptr) {
        return send_json(fd, 500, "{\"error\":\"oom\"}");
    }
    size_t used = 0;
    long produced = 0;
    while (cfg->next_token != nullptr && produced < max_tokens && used + 1024 < (1u << 20)) {
        const size_t pl = cfg->next_token(cfg->gen_ctx, acc + used, 1024);
        if (pl == 0) {
            break;
        }
        used += pl;
        produced++;
    }
    acc[used] = 0;
    if (cfg->on_generation_done != nullptr) {
        cfg->on_generation_done(cfg->gen_ctx);
    }
    (void)snprintf(ev, sizeof(ev),
                           "{\"id\":\"chatcmpl-touka\",\"object\":\"chat.completion\","
                           "\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":"
                           "{\"role\":\"assistant\",\"content\":\"%.*s\"},\"finish_reason\":"
                           "\"stop\"}]}",
                           model, (int)(used < 4000 ? used : 4000), acc);
    free(acc);
    return send_json(fd, 200, ev);
}

static int handle_completions(const touka_sse_config_t *cfg, int fd,
                              const touka_http_req_t *req) {
    return handle_chat(cfg, fd, req); // same generation path; body field is "prompt"
}

int touka_sse_serve(const touka_sse_config_t *cfg) {
    if (cfg == nullptr) {
        return -1;
    }
    const int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("socket");
        return -1;
    }
    int one = 1;
    (void)setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(cfg->port);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd);
        return -1;
    }
    if (listen(sfd, TOUKA_SSE_BACKLOG) != 0) {
        perror("listen");
        close(sfd);
        return -1;
    }
    fprintf(stderr, "touka sse: listening on :%u (model=%s)\n", cfg->port, cfg->model_name);
    for (;;) {
        const int cfd = accept(sfd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("accept");
            break;
        }
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        char *buf = (char *)malloc(TOUKA_SSE_MAX_REQ);
        if (buf == nullptr) {
            close(cfd);
            continue;
        }
        size_t got = 0;
        for (;;) {
            const ssize_t r = recv(cfd, buf + got, TOUKA_SSE_MAX_REQ - got, 0);
            if (r <= 0) {
                break;
            }
            got += (size_t)r;
            if (got >= 4 && find_bytes(buf, got, "\r\n\r\n", 4) != nullptr) {
                // crude but sufficient: if a body was announced, wait for it too
                const char *cl = (const char *)find_bytes(buf, got, "Content-Length:", 15);
                if (cl == nullptr) {
                    break;
                }
                const size_t want = (size_t)strtoul(cl + 15, nullptr, 10);
                const char *body = (const char *)find_bytes(buf, got, "\r\n\r\n", 4);
                if (body != nullptr && got >= (size_t)(body - buf) + 4 + want) {
                    break;
                }
            }
            if (got == TOUKA_SSE_MAX_REQ) {
                break;
            }
        }
        int rc = 0;
        touka_http_req_t req;
        if (touka_http_parse(buf, got, &req) == 0) {
            if (strcmp(req.path, "/healthz") == 0) {
                rc = send_json(cfd, 200, "{\"status\":\"ok\"}");
            } else if (strcmp(req.path, "/v1/models") == 0) {
                char out[256];
                const int n = snprintf(out, sizeof(out),
                                       "{\"object\":\"list\",\"data\":[{\"id\":\"%s\","
                                       "\"object\":\"model\"}]}",
                                       cfg->model_name);
                rc = (n > 0) ? send_json(cfd, 200, out) : -1;
            } else if (strcmp(req.path, "/v1/metrics") == 0) {
                char mout[1024];
                size_t mn = 0;
                if (cfg->on_metrics != nullptr) {
                    mn = cfg->on_metrics(cfg->gen_ctx, mout, sizeof(mout));
                }
                rc = (mn > 0) ? send_json(cfd, 200, mout)
                              : send_json(cfd, 200, "{\"tokens_generated\":0}");
            } else if (strcmp(req.path, "/v1/debug") == 0) {
                char mout[512];
                size_t mn = 0;
                if (cfg->on_debug != nullptr) {
                    mn = cfg->on_debug(cfg->gen_ctx, mout, sizeof(mout));
                }
                rc = (mn > 0) ? send_json(cfd, 200, mout)
                              : send_json(cfd, 200, "{}");
            } else if (strcmp(req.path, "/v1/chat/completions") == 0 &&
                       strcmp(req.method, "POST") == 0) {
                rc = handle_chat(cfg, cfd, &req);
            } else if (strcmp(req.path, "/v1/completions") == 0 &&
                       strcmp(req.method, "POST") == 0) {
                rc = handle_completions(cfg, cfd, &req);
            } else {
                rc = send_json(cfd, 404, "{\"error\":\"not found\"}");
            }
            touka_http_req_free(&req);
        } else {
            rc = send_json(cfd, 400, "{\"error\":\"bad request\"}");
        }
        free(buf);
        (void)rc;
        close(cfd);
    }
    close(sfd);
    return 0;
}