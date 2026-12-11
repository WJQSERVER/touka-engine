// SPDX-License-Identifier: AGPL-3.0-or-later
// `touka serve` — HTTP/1.1 + SSE server subcommand (Phase 4).
//
// The generation callback is a stub until the weight path is wired end-to-end;
// everything else (routing, framing, streaming protocol) is the real thing.
#include "touka/log.h"
#include "touka/status.h"
#include <stdlib.h>
#include "touka/sse_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Fallback generator when no model is configured: emits a fixed marker.
static size_t stub_next_token(void *ctx, char *out, size_t cap) {
    (void)ctx;
    const char *s = "touka";
    const size_t n = strlen(s) < cap ? strlen(s) : cap;
    memcpy(out, s, n);
    return n;
}

// Real generator: runs one forward step per token and greedy-samples the next.
// `ctx` is a touka_forward_t created at startup from the converted repo.
#include "touka/backend_loader.h"
#include "touka/forward.h"
#include "touka/tokenizer_bpe.h"

typedef struct {
    touka_forward_t *fw;
    int32_t last_token;
    size_t vocab;
    touka_tok_bpe_t *tk; // null -> emit [id]
    touka_forward_stats_t stats; // last snapshot for /v1/metrics
    uint64_t requests;
} gen_ctx_t;

// llama.cpp-style timing block after each generation ends.
static void gen_on_done(void *ctx) {
    gen_ctx_t *g = (gen_ctx_t *)ctx;
    if (g->fw != nullptr) {
        touka_forward_get_stats(g->fw, &g->stats);
        touka_forward_print_stats(g->fw);
    }
}

// /v1/metrics body: JSON snapshot of the counters.
static size_t gen_on_metrics(void *ctx, char *out, size_t cap) {
    gen_ctx_t *g = (gen_ctx_t *)ctx;
    touka_forward_stats_t st;
    memset(&st, 0, sizeof(st));
    if (g->fw != nullptr) {
        touka_forward_get_stats(g->fw, &st);
    }
    const double eval_tps = st.eval_ms > 0
        ? (double)st.eval_tokens / (st.eval_ms / 1e3) : 0.0;
    const double pre_tps = st.prefill_ms > 0
        ? (double)st.prefill_tokens / (st.prefill_ms / 1e3) : 0.0;
    const int n = snprintf(out, cap,
        "{\"tokens_generated\":%llu,\"eval_ms\":%.2f,"
        "\"eval_tok_per_sec\":%.2f,\"prefill_tokens\":%llu,"
        "\"prefill_ms\":%.2f,\"prefill_tok_per_sec\":%.2f,"
        "\"load_ms\":%.2f,\"requests\":%llu}",
        (unsigned long long)st.eval_tokens, st.eval_ms, eval_tps,
        (unsigned long long)st.prefill_tokens, st.prefill_ms, pre_tps,
        st.load_ms, (unsigned long long)g->requests);
    return n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

// /v1/debug body: last forward_step statistics (logits extrema + hidden RMS).
static size_t gen_on_debug(void *ctx, char *out, size_t cap) {
    gen_ctx_t *g = (gen_ctx_t *)ctx;
    touka_forward_debug_t dbg;
    memset(&dbg, 0, sizeof(dbg));
    if (g->fw != nullptr) {
        touka_forward_get_debug(g->fw, &dbg);
    }
    const int n = snprintf(out, cap,
        "{\"logits_min\":%.4f,\"logits_max\":%.4f,"
        "\"logits_absmax\":%.4f,\"hidden_rms\":%.4f,\"step\":%llu}",
        dbg.logits_min, dbg.logits_max, dbg.logits_absmax, dbg.hidden_rms,
        (unsigned long long)dbg.step);
    return n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

static size_t real_next_token(void *ctx, char *out, size_t cap) {
    gen_ctx_t *g = (gen_ctx_t *)ctx;
    if (g->fw == nullptr || g->vocab == 0) {
        return 0;
    }
    float *logits = (float *)malloc(g->vocab * sizeof(float));
    if (logits == nullptr) {
        return 0;
    }
    const touka_status_t st =
        touka_forward_step(g->fw, g->last_token, logits, g->vocab);
    if (st != TOUKA_OK) {
        TOUKA_LOGE("generate: forward_step failed: %s (%s)", touka_status_str(st),
                   touka_forward_last_error(g->fw));
        free(logits);
        return 0;
    }
    const int32_t next = touka_forward_argmax(logits, g->vocab);
    free(logits);
    if (next < 0) {
        TOUKA_LOGE("generate: argmax returned %d", (int)next);
        return 0;
    }
    g->last_token = next;
    // token -> text via the byte-level vocab (exact for a valid vocab)
    if (g->tk != nullptr) {
        char piece[64];
        const size_t pl = touka_tok_bpe_decode(g->tk, next, piece, sizeof(piece));
        if (pl > 0 && pl < cap) {
            memcpy(out, piece, pl);
            return pl;
        }
    }
    const int n = snprintf(out, cap, "[%d]", next);
    return n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

int touka_cmd_serve(int argc, char **argv) {
    touka_sse_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.port = 8080;
    cfg.model_name = "touka-local";
    // Wire the real generator once a converted repo is provided via
    // TOUKA_MODEL_DIR. Without it the server still starts (protocol smoke).
    static gen_ctx_t gctx;
    static touka_forward_t *fw = nullptr;
    const char *model_dir = getenv("TOUKA_MODEL_DIR");
    const char *plugin_path = getenv("TOUKA_PLUGIN");
    const touka_tensor_ops_t *ops = nullptr;
    if (plugin_path != nullptr) {
        const touka_status_t lst = touka_backend_load(plugin_path, &ops);
        if (lst != TOUKA_OK) {
            TOUKA_LOGW("serve: plugin load failed: %s", touka_status_str(lst));
            ops = nullptr;
        } else if (ops->init(0, 0) != TOUKA_OK) {
            // every other consumer (tests, benches) calls init explicitly; the
            // server must too, or every buf_alloc fails with "backend not
            // initialized".
            TOUKA_LOGW("serve: plugin init failed: %s", ops->last_error());
            ops = nullptr;
        }
    }
    if (model_dir != nullptr && ops != nullptr) {
        char tkpath[512];
        snprintf(tkpath, sizeof(tkpath), "%s/tokenizer.json", model_dir);
        touka_tok_bpe_t *tk = nullptr;
        if (touka_tok_bpe_load(tkpath, &tk) == TOUKA_OK) {
            gctx.tk = tk;
            TOUKA_LOGI("serve: tokenizer loaded (%u entries)", touka_tok_bpe_vocab_size(tk));
        }
        touka_forward_config_t fcfg;
        memset(&fcfg, 0, sizeof(fcfg));
        fcfg.repo_dir = model_dir;
        fcfg.backend = ops;
        fcfg.n_layers = 24;
        fcfg.hidden = 2304;
        fcfg.kv_heads = 8;
        fcfg.head_dim = 128;
        fcfg.n_experts = 128;
        fcfg.top_k = 8;
        fcfg.intermediate = 1152;
        fcfg.core_start = 6;
        fcfg.core_end = 18;
        fcfg.core_passes = 3;
        const touka_status_t fst = touka_forward_init(&fcfg, &fw);
        TOUKA_LOGI("serve: forward_init -> %s", touka_status_str(fst));
        if (fst == TOUKA_OK) {
            gctx.fw = fw;
            gctx.vocab = 200058;
            gctx.last_token = 1;
            cfg.gen_ctx = &gctx;
            cfg.next_token = real_next_token;
            cfg.on_generation_done = gen_on_done;
            cfg.on_metrics = gen_on_metrics;
            cfg.on_debug = gen_on_debug;
            TOUKA_LOGI("serve: real generator wired (repo=%s)", model_dir);
        } else {
            TOUKA_LOGW("serve: forward init failed, falling back to stub");
        }
    }
    if (cfg.next_token == nullptr) {
        cfg.gen_ctx = nullptr;
        cfg.next_token = stub_next_token;
    }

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
