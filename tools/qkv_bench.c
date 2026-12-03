// SPDX-License-Identifier: AGPL-3.0-or-later
// Fused QKV projection bench: one launch (Q/K/V) vs three separate GEMV launches.
// Uses the plugin's frozen vtable only for buffers/transfers; the projection
// itself is a plugin-private _dev export (ABI v1 stays frozen).
#define _POSIX_C_SOURCE 200809L
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int (*qkv_fn)(const float *, const float *, const float *, const float *, float *, float *,
                      float *, uint32_t, uint32_t, uint32_t, int);
typedef void *(*payload_fn)(void *);
typedef const touka_tensor_ops_t *(*plugin_entry_fn)(void);

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        fprintf(stderr, "oom\n");
        exit(2);
    }
    return p;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Serial oracle: each output is a fp32 dot over H in ascending order.
static void ref_project(const float *w, const float *hidden, float *out, uint32_t rows,
                        uint32_t H) {
    for (uint32_t r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (uint32_t j = 0; j < H; j++) {
            acc += w[(size_t)r * H + j] * hidden[j];
        }
        out[r] = acc;
    }
}

static void fill(float *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        p[i] = (float)((int)(i * 7u % 17u) - 8);
    }
}

static touka_buf_t stage(const touka_tensor_ops_t *ops, const void *src, size_t bytes,
                         void **pinned_out) {
    void *p = ops->pinned_alloc(bytes);
    touka_buf_t b = ops->buf_alloc(bytes, 0);
    if (p == nullptr || b == nullptr) {
        fprintf(stderr, "stage OOM\n");
        exit(2);
    }
    memcpy(p, src, bytes);
    if (ops->h2d_async(b, 0, p, bytes, 0) != 0) {
        fprintf(stderr, "h2d failed: %s\n", ops->last_error());
        exit(2);
    }
    *pinned_out = p;
    return b;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [H] [kv_heads] [D] [iters]\n", argv[0]);
        return 2;
    }
    const uint32_t H = argc > 2 ? (uint32_t)atoi(argv[2]) : 512u;
    const uint32_t KV = argc > 3 ? (uint32_t)atoi(argv[3]) : 8u;
    const uint32_t D = argc > 4 ? (uint32_t)atoi(argv[4]) : 128u;
    const uint32_t iters = argc > 5 ? (uint32_t)atoi(argv[5]) : 100u;
    const uint32_t QN = KV * 3u * D;
    const uint32_t KN = KV * D;

    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    void *qkv_sym = dlsym(h, "touka_tensor_qkv_fused_dev");
    void *payload_sym = dlsym(h, "touka_tensor_buf_payload");
    if (entry_sym == nullptr || qkv_sym == nullptr || payload_sym == nullptr) {
        fprintf(stderr, "missing symbols (rebuild plugin)\n");
        return 2;
    }
    plugin_entry_fn entry = nullptr;
    qkv_fn qkv = nullptr;
    payload_fn payload_of = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    memcpy(&qkv, &qkv_sym, sizeof(qkv));
    memcpy(&payload_of, &payload_sym, sizeof(payload_of));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops) || ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init/ABI failed\n");
        return 2;
    }

    float *hidden = xmalloc((size_t)H * 4);
    float *wq = xmalloc((size_t)QN * H * 4);
    float *wk = xmalloc((size_t)KN * H * 4);
    float *wv = xmalloc((size_t)KN * H * 4);
    float *rq = xmalloc((size_t)QN * 4);
    float *rk = xmalloc((size_t)KN * 4);
    float *rv = xmalloc((size_t)KN * 4);
    float *gq = xmalloc((size_t)QN * 4);
    float *gk = xmalloc((size_t)KN * 4);
    float *gv = xmalloc((size_t)KN * 4);
    fill(hidden, H);
    fill(wq, (size_t)QN * H);
    fill(wk, (size_t)KN * H);
    fill(wv, (size_t)KN * H);
    ref_project(wq, hidden, rq, QN, H);
    ref_project(wk, hidden, rk, KN, H);
    ref_project(wv, hidden, rv, KN, H);

    void *ph = nullptr, *pwq = nullptr, *pwk = nullptr, *pwv = nullptr;
    touka_buf_t dh = stage(ops, hidden, (size_t)H * 4, &ph);
    touka_buf_t dWq = stage(ops, wq, (size_t)QN * H * 4, &pwq);
    touka_buf_t dWk = stage(ops, wk, (size_t)KN * H * 4, &pwk);
    touka_buf_t dWv = stage(ops, wv, (size_t)KN * H * 4, &pwv);
    touka_buf_t dQ = ops->buf_alloc((size_t)QN * 4, 0);
    touka_buf_t dK = ops->buf_alloc((size_t)KN * 4, 0);
    touka_buf_t dV = ops->buf_alloc((size_t)KN * 4, 0);
    float *dq = (float *)payload_of(dQ), *dk = (float *)payload_of(dK),
          *dv = (float *)payload_of(dV);
    if (dq == nullptr || dk == nullptr || dv == nullptr) {
        fprintf(stderr, "payload lookup failed\n");
        return 2;
    }
    ops->sync_stream(0);

    for (int fused = 1; fused >= 0; fused--) {
        for (uint32_t i = 0; i < 3; i++) {
            if (qkv((const float *)payload_of(dWq), (const float *)payload_of(dWk),
                    (const float *)payload_of(dWv), (const float *)payload_of(dh), dq, dk, dv,
                    H, D, KV, fused) != 0) {
                fprintf(stderr, "qkv launch failed (fused=%d)\n", fused);
                return 2;
            }
        }
        ops->sync_stream(0);
        const double t0 = now_s();
        for (uint32_t i = 0; i < iters; i++) {
            if (qkv((const float *)payload_of(dWq), (const float *)payload_of(dWk),
                    (const float *)payload_of(dWv), (const float *)payload_of(dh), dq, dk, dv,
                    H, D, KV, fused) != 0) {
                fprintf(stderr, "qkv launch failed at iter %u\n", i);
                return 2;
            }
        }
        ops->sync_stream(0);
        const double us = (now_s() - t0) * 1e6 / (double)iters;
        const double flops = 2.0 * (double)(QN + 2u * KN) * H;

        void *pq = ops->pinned_alloc((size_t)QN * 4);
        void *pk = ops->pinned_alloc((size_t)KN * 4);
        void *pv = ops->pinned_alloc((size_t)KN * 4);
        ops->d2h_async(pq, dQ, 0, (size_t)QN * 4, 0);
        ops->d2h_async(pk, dK, 0, (size_t)KN * 4, 0);
        ops->d2h_async(pv, dV, 0, (size_t)KN * 4, 0);
        ops->sync_stream(0);
        memcpy(gq, pq, (size_t)QN * 4);
        memcpy(gk, pk, (size_t)KN * 4);
        memcpy(gv, pv, (size_t)KN * 4);
        uint32_t bad = 0;
        for (uint32_t i = 0; i < QN; i++) bad += gq[i] != rq[i];
        for (uint32_t i = 0; i < KN; i++) bad += gk[i] != rk[i];
        for (uint32_t i = 0; i < KN; i++) bad += gv[i] != rv[i];
        printf("QKV %-5s H=%u KV=%u D=%u: %8.1f us  %7.1f GFLOP/s  mismatches=%u %s\n",
               fused != 0 ? "fused" : "split", H, KV, D, us, flops / us / 1e3, bad,
               bad == 0 ? "PASS" : "FAIL");
        ops->pinned_free(pq);
        ops->pinned_free(pk);
        ops->pinned_free(pv);
        if (bad != 0) {
            return 1;
        }
    }

    ops->shutdown();
    dlclose(h);
    free(hidden); free(wq); free(wk); free(wv);
    free(rq); free(rk); free(rv); free(gq); free(gk); free(gv);
    return 0;
}
