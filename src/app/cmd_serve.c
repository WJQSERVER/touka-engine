// SPDX-License-Identifier: AGPL-3.0-or-later
// `touka serve` — HTTP/1.1 + SSE server subcommand (Phase 4).
//
// The generation callback is a stub until the weight path is wired end-to-end;
// everything else (routing, framing, streaming protocol) is the real thing.
#include "touka/log.h"
#include "touka/sse_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Placeholder generator: emits a fixed marker token until the engine's decode
// loop is connected. Returning 0 ends the stream (SSE "data: [DONE]").
static size_t stub_next_token(void *ctx, char *out, size_t cap) {
    (void)ctx;
    const char *s = "touka";
    const size_t n = strlen(s) < cap ? strlen(s) : cap;
    memcpy(out, s, n);
    return n;
}

int touka_cmd_serve(int argc, char **argv) {
    touka_sse_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 8080;
    cfg.model_name = "touka-local";
    cfg.gen_ctx = nullptr;
    cfg.next_token = stub_next_token;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            cfg.port = (uint16_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            cfg.model_name = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: touka serve [--port N] [--model NAME]\n");
            return 0;
        }
    }
    TOUKA_LOGI("serve: HTTP/1.1 + SSE on port %u", cfg.port);
    return touka_sse_serve(&cfg);
}
