// SPDX-License-Identifier: AGPL-3.0-or-later
// 128K paged GQA-3 attention bench + known-answer oracle.
// K/V are stored in physical pages; a per-kv-head block table maps logical
// pages to physical ones. The plugin-private _dev export keeps ABI v1 frozen.
#define _POSIX_C_SOURCE 200809L
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_D 256

typedef int (*attn_paged_fn)(const float *, const float *, const float *, const int32_t *, float *,
                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void *(*payload_fn)(void *);
typedef const touka_tensor_ops_t *(*plugin_entry_fn)(void);

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        fprintf(stderr, "oom (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float pattern(uint64_t i) {
    return (float)((int)((i * 1103515245ull + 12345ull) >> 33) % 201 - 100);
}

// Chunked H2D: pinned buffers stay small (1 GiB K/V pools cannot be pinned
// in one shot on every Colab host).
static touka_buf_t stage_chunks(const touka_tensor_ops_t *ops, const void *src, size_t bytes,
                                size_t chunk) {
    touka_buf_t b = ops->buf_alloc(bytes, 0);
    void *p = ops->pinned_alloc(chunk);
    if (b == nullptr || p == nullptr) {
        fprintf(stderr, "stage OOM (%zu bytes)\n", bytes);
        exit(2);
    }
    for (size_t off = 0; off < bytes;) {
        const size_t n = off + chunk <= bytes ? chunk : bytes - off;
        memcpy(p, (const char *)src + off, n);
        if (ops->h2d_async(b, off, p, n, 0) != 0 || ops->sync_stream(0) != 0) {
            fprintf(stderr, "chunked h2d failed: %s\n", ops->last_error());
            exit(2);
        }
        off += n;
    }
    ops->pinned_free(p);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [S=131072] [KV=8] [D=128] [P=16] [iters=3]\n",
                            argv[0]);
        return 2;
    }
    const uint32_t S = argc > 2 ? (uint32_t)atoi(argv[2]) : 131072u;
    const uint32_t KV = argc > 3 ? (uint32_t)atoi(argv[3]) : 8u;
    const uint32_t D = argc > 4 ? (uint32_t)atoi(argv[4]) : 128u;
    const uint32_t P = argc > 5 ? (uint32_t)atoi(argv[5]) : 16u;
    const uint32_t iters = argc > 6 ? (uint32_t)atoi(argv[6]) : 3u;
    if (D == 0 || D > MAX_D || KV == 0 || P == 0) {
        fprintf(stderr, "invalid geometry\n");
        return 2;
    }
    const uint32_t HQ = KV * 3u;
    const uint32_t pages = (S + P - 1u) / P;
    const size_t pool_floats = (size_t)KV * pages * P * D;

    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    void *attn_sym = dlsym(h, "touka_tensor_attn_paged_dev");
    void *payload_sym = dlsym(h, "touka_tensor_buf_payload");
    if (entry_sym == nullptr || attn_sym == nullptr || payload_sym == nullptr) {
        fprintf(stderr, "missing symbols (rebuild plugin)\n");
        return 2;
    }
    plugin_entry_fn entry = nullptr;
    attn_paged_fn attn = nullptr;
    payload_fn payload_of = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    memcpy(&attn, &attn_sym, sizeof(attn));
    memcpy(&payload_of, &payload_sym, sizeof(payload_of));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops) || ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init/ABI failed\n");
        return 2;
    }

    float *q = xmalloc((size_t)HQ * D * 4);
    float *kp = xmalloc(pool_floats * 4);
    float *vp = xmalloc(pool_floats * 4);
    float *got = xmalloc((size_t)HQ * D * 4);
    float *want = xmalloc((size_t)HQ * D * 4);
    int32_t *bt = xmalloc((size_t)KV * pages * 4);
    for (size_t i = 0; i < (size_t)HQ * D; i++) q[i] = pattern(i);
    for (size_t i = 0; i < pool_floats; i++) {
        kp[i] = pattern(i + 1u);
        vp[i] = pattern(i + 1000003u);
    }
    // non-identity permutation: logical page p -> physical page p + pages/2
    for (uint32_t kvh = 0; kvh < KV; kvh++) {
        for (uint32_t pg = 0; pg < pages; pg++) {
            bt[(size_t)kvh * pages + pg] = (int32_t)((pg + pages / 2u) % pages);
        }
    }

    // CPU oracle: same token order, same online-softmax algebra.
    const float scale = 1.0f / sqrtf((float)D);
    for (uint32_t h = 0; h < HQ; h++) {
        const uint32_t kvh = h / 3u;
        float acc[MAX_D];
        for (uint32_t j = 0; j < D; j++) acc[j] = 0.0f;
        float m = -INFINITY, l = 0.0f;
        for (uint32_t t = 0; t < S; t++) {
            const uint32_t pg = t / P, off = t - pg * P;
            const size_t base = ((size_t)kvh * pages +
                                 (size_t)bt[(size_t)kvh * pages + pg]) * P * D +
                                (size_t)off * D;
            float s = 0.0f;
            for (uint32_t j = 0; j < D; j++) {
                s += q[(size_t)h * D + j] * kp[base + j];
            }
            s *= scale;
            if (s > m) {
                const float r = expf(m - s);
                l *= r;
                for (uint32_t j = 0; j < D; j++) acc[j] *= r;
                m = s;
            }
            const float p = expf(s - m);
            l += p;
            for (uint32_t j = 0; j < D; j++) acc[j] += p * vp[base + j];
        }
        const float inv = 1.0f / l;
        for (uint32_t j = 0; j < D; j++) want[(size_t)h * D + j] = acc[j] * inv;
    }

    const size_t chunk = 64u * 1024u * 1024u;
    touka_buf_t dq = stage_chunks(ops, q, (size_t)HQ * D * 4, chunk);
    touka_buf_t dkp = stage_chunks(ops, kp, pool_floats * 4, chunk);
    touka_buf_t dvp = stage_chunks(ops, vp, pool_floats * 4, chunk);
    touka_buf_t dbt = stage_chunks(ops, bt, (size_t)KV * pages * 4, chunk);
    touka_buf_t dout = ops->buf_alloc((size_t)HQ * D * 4, 0);
    float *pout = (float *)payload_of(dout);
    if (pout == nullptr) {
        fprintf(stderr, "payload lookup failed\n");
        return 2;
    }
    for (uint32_t i = 0; i < 2; i++) {
        if (attn((const float *)payload_of(dq), (const float *)payload_of(dkp),
                 (const float *)payload_of(dvp), (const int32_t *)payload_of(dbt), pout,
                 KV, D, S, P, pages, 0) != 0) {
            fprintf(stderr, "paged attn launch failed\n");
            return 2;
        }
    }
    ops->sync_stream(0);
    const double t0 = now_s();
    for (uint32_t i = 0; i < iters; i++) {
        if (attn((const float *)payload_of(dq), (const float *)payload_of(dkp),
                 (const float *)payload_of(dvp), (const int32_t *)payload_of(dbt), pout,
                 KV, D, S, P, pages, 0) != 0) {
            fprintf(stderr, "paged attn launch failed at iter %u\n", i);
            return 2;
        }
    }
    ops->sync_stream(0);
    const double us = (now_s() - t0) * 1e6 / (double)iters;
    void *pr = ops->pinned_alloc((size_t)HQ * D * 4);
    ops->d2h_async(pr, dout, 0, (size_t)HQ * D * 4, 0);
    ops->sync_stream(0);
    memcpy(got, pr, (size_t)HQ * D * 4);

    double max_abs = 0.0, scale_ref = 1.0;
    for (size_t i = 0; i < (size_t)HQ * D; i++) {
        const double a = fabs((double)got[i] - (double)want[i]);
        if (a > max_abs) max_abs = a;
        if (fabs((double)want[i]) > scale_ref) scale_ref = fabs((double)want[i]);
    }
    const double bw = (double)pool_floats * 8.0 / (us * 1e-6) / 1e9;
    printf("PAGED ATTN S=%u KV=%u D=%u P=%u: %9.1f us  %7.1f GB/s  "
           "max_abs=%.3g (tol=%.3g) %s\n",
           S, KV, D, P, us, bw, max_abs, 2e-3 * scale_ref,
           max_abs <= 2e-3 * scale_ref ? "PASS" : "FAIL");

    ops->pinned_free(pr);
    ops->shutdown();
    dlclose(h);
    free(q); free(kp); free(vp); free(got); free(want); free(bt);
    return max_abs <= 2e-3 * scale_ref ? 0 : 1;
}
