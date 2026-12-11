// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — SSE/HTTP API (Phase 4).
//
// Zero-dependency HTTP/1.1 server with Server-Sent Events token streaming, in
// the spirit of the charter (no frameworks): one listening socket, one
// connection at a time is enough for the local use case, and SSE needs nothing
// but a long-lived response with `Content-Type: text/event-stream`.
//
// The endpoints mirror the OpenAI chat-completions surface that clients expect:
//   GET  /v1/models                     -> {"object":"list","data":[...]}
//   POST /v1/chat/completions           -> {...,"object":"chat.completion"} (SSE if stream=true)
//   POST /v1/completions                -> legacy completion
//   GET  /healthz                       -> {"status":"ok"}
//   GET  /v1/metrics                   -> Prometheus-style text
//
// Token generation is driven by a caller-supplied callback so the engine wiring
// (weights -> prefill -> decode loop) can land incrementally; the streaming and
// protocol layers are complete and testable on their own.
#ifndef TOUKA_SSE_SERVER_H
#define TOUKA_SSE_SERVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TOUKA_SSE_MAX_HEADERS 32
#define TOUKA_SSE_MAX_BODY (16u * 1024u * 1024u)

typedef struct touka_http_req {
    char method[16];
    char path[512];
    char query[512];
    char *body;
    size_t body_len;
    char *headers[TOUKA_SSE_MAX_HEADERS][2];
    size_t header_count;
} touka_http_req_t;

typedef struct touka_http_resp {
    int status;
    char content_type[128];
    char *body;
    size_t body_len;
} touka_http_resp_t;

// Token source: fills `out` with the next piece of text and returns its length,
// or 0 at end of stream. `ctx` is the server's generation context.
typedef size_t (*touka_token_fn)(void *ctx, char *out, size_t cap);

// Called when a generation stream finishes (llama.cpp-style stats print).
typedef void (*touka_gen_done_fn)(void *ctx);
// Fills out with a JSON telemetry body; returns bytes written (0 = skip).
typedef size_t (*touka_metrics_fn)(void *ctx, char *out, size_t cap);

typedef struct {
    uint16_t port;
    const char *model_name;
    void *gen_ctx;
    touka_token_fn next_token;
    touka_gen_done_fn on_generation_done; // optional, called at stream end
    touka_metrics_fn on_metrics;          // optional, serves /v1/metrics
    touka_metrics_fn on_debug;            // optional, serves /v1/debug
} touka_sse_config_t;

// Blocking serve loop; returns when the socket cannot be bound or on
// TOUKA_SSE_STOP. Not thread-safe: one connection at a time.
int touka_sse_serve(const touka_sse_config_t *cfg);

// Exposed for tests: parse a request buffer into a request struct (allocates
// body). Returns 0 on success.
int touka_http_parse(const char *buf, size_t len, touka_http_req_t *req);
void touka_http_req_free(touka_http_req_t *req);

// Serialize an SSE event: "data: <json>\n\n". Returns bytes written.
size_t touka_sse_event(char *out, size_t cap, const char *json);

// Build the OpenAI-shaped chunk envelope for one delta.
size_t touka_sse_chunk(char *out, size_t cap, const char *id, const char *model,
                       const char *delta_text);

#ifdef __cplusplus
}
#endif

#endif // TOUKA_SSE_SERVER_H