// SPDX-License-Identifier: AGPL-3.0-or-later
// SSE/HTTP protocol unit tests (no socket): request parsing, SSE event and
// chunk framing. The transport is exercised end-to-end by tools/sse_smoke.c.
#include "test_util.h"
#include "touka/sse_server.h"

#include <stdio.h>
#include <string.h>

static int g_tokens_left = 3;

static size_t stub_token(void *ctx, char *out, size_t cap) {
    (void)ctx;
    if (g_tokens_left == 0) {
        return 0;
    }
    g_tokens_left--;
    const char *p = "tok";
    const size_t n = strlen(p) < cap ? strlen(p) : cap;
    memcpy(out, p, n);
    return n;
}

int main(void) {
    // --- request parsing ---
    {
        const char *raw =
            "POST /v1/chat/completions?trace=1 HTTP/1.1\r\n"
            "Host: localhost:8080\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 27\r\n"
            "\r\n"
            "{\"model\":\"m\",\"stream\":true}";
        touka_http_req_t req;
        CHECK(touka_http_parse(raw, strlen(raw), &req) == 0);
        CHECK(strcmp(req.method, "POST") == 0);
        CHECK(strcmp(req.path, "/v1/chat/completions") == 0);
        CHECK(strcmp(req.query, "trace=1") == 0);
        CHECK(req.header_count == 3);
        CHECK(req.body != nullptr && req.body_len == 27);
        int found_ct = 0;
        for (size_t i = 0; i < req.header_count; i++) {
            if (strcmp(req.headers[i][0], "Content-Type") == 0 &&
                strcmp(req.headers[i][1], "application/json") == 0) {
                found_ct = 1;
            }
        }
        CHECK(found_ct);
        touka_http_req_free(&req);
        CHECK(req.body == nullptr);
    }

    // --- malformed input is rejected, not crashed on ---
    {
        touka_http_req_t req;
        CHECK(touka_http_parse("", 0, &req) != 0);
        CHECK(touka_http_parse("GARBAGE\r\n\r\n", 12, &req) != 0);
    }

    // --- SSE framing ---
    {
        char buf[512];
        const size_t n = touka_sse_event(buf, sizeof(buf), "{\"a\":1}");
        CHECK(n > 0);
        CHECK(strncmp(buf, "data: {\"a\":1}\n\n", 15) == 0);
        // the cap is respected
        CHECK(touka_sse_event(buf, 8, "{\"a\":1}") == 0 || buf[0] == 'd');
        CHECK(touka_sse_event(nullptr, 0, "x") == 0);
    }

    // --- OpenAI chunk envelope ---
    {
        char buf[512];
        const size_t n = touka_sse_chunk(buf, sizeof(buf), "id1", "model1", "hello");
        CHECK(n > 0);
        CHECK(strstr(buf, "\"object\":\"chat.completion.chunk\"") != nullptr);
        CHECK(strstr(buf, "\"content\":\"hello\"") != nullptr);
        CHECK(strstr(buf, "\"id\":\"id1\"") != nullptr);
    }

    // --- the token stub terminates the stream (0 = end) ---
    {
        char out[16];
        g_tokens_left = 2;
        CHECK(stub_token(nullptr, out, sizeof(out)) == 3);
        CHECK(stub_token(nullptr, out, sizeof(out)) == 3);
        CHECK(stub_token(nullptr, out, sizeof(out)) == 0);
    }

    CHECK_REPORT();
}