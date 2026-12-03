// SPDX-License-Identifier: AGPL-3.0-or-later
// K8V4 paged attention validation + capacity/throughput bench.
//
// Reference: quantize the same fp32 K/V that the fp32 paged path uses, run the
// fp32 known-answer oracle on the *dequantized* values, and compare. That tests
// the packing/unpacking and the attention algebra separately from the
// quantization error (which is reported as its own number).
//
// Usage: touka-k8v4-test <plugin.so> [S] [KV] [D] [P] [iters]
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

typedef int (*k8v4_fn)(const float *, const signed char *, const unsigned char *, const float *,
                       const int32_t *, float *, uint32_t, uint32_t, uint32_t, uint32_t,
                       uint32_t, uint32_t);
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
    return (float)((int)((i * 1103515245ull + 12345ull) >> 33) % 201 - 100) / 100.0f;
}

static touka_buf_t stage(const touka_tensor_ops_t *ops, const void *src, size_t bytes,
                         size_t chunk) {
    touka_buf_t b = ops->buf_alloc(bytes, 0);
    void *p = ops->pinned_alloc(chunk < bytes ? chunk : bytes);
    if (b == nullptr || p == nullptr) {
        fprintf(stderr, "stage failed: %s\n", ops->last_error());
        exit(2);
    }
    for (size_t off = 0; off < bytes;) {
        const size_t n = off + chunk <= bytes ? chunk : bytes - off;
        memcpy(p, (const char *)src + off, n);
        if (ops->h2d_async(b, off, p, n, 0) != 0 || ops->sync_stream(0) != 0) {
            fprintf(stderr, "h2d failed: %s\n", ops->last_error());
            exit(2);
        }
        off += n;
    }
    ops->pinned_free(p);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [S] [KV] [D] [P] [iters]\n", argv[0]);
        return 2;
    }
    const uint32_t S = argc > 2 ? (uint32_t)atoi(argv[2]) : 4096u;
    const uint32_t KV = argc > 3 ? (uint32_t)atoi(argv[3]) : 8u;
    const uint32_t D = argc > 4 ? (uint32_t)atoi(argv[4]) : 128u;
    const uint32_t P = argc > 5 ? (uint32_t)atoi(argv[5]) : 16u;
    const uint32_t iters = argc > 6 ? (uint32_t)atoi(argv[6]) : 5u;

    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    void *k8v4_sym = dlsym(h, "touka_tensor_attn_k8v4_dev");
    void *payload_sym = dlsym(h, "touka_tensor_buf_payload");
    if (entry_sym == nullptr || k8v4_sym == nullptr || payload_sym == nullptr) {
        fprintf(stderr, "missing symbols (rebuild plugin)\n");
        return 2;
    }
    plugin_entry_fn entry = nullptr;
    k8v4_fn attn = nullptr;
    payload_fn payload_of = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    memcpy(&attn, &k8v4_sym, sizeof(attn));
    memcpy(&payload_of, &payload_sym, sizeof(payload_of));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops) || ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init/ABI failed\n");
        return 2;
    }

    const uint32_t HQ = KV * 3u;
    const uint32_t pages = (S + P - 1u) / P;
    const uint32_t half_d = D / 2u;
    float *q = xmalloc((size_t)HQ * D * 4);
    for (size_t i = 0; i < (size_t)HQ * D; i++) {
        q[i] = pattern(i);
    }

    // fp32 K/V in logical order, then quantize per (kv head, page)
    const size_t kv_elems = (size_t)KV * S * D;
    float *kf = xmalloc(kv_elems * 4);
    float *vf = xmalloc(kv_elems * 4);
    for (size_t i = 0; i < kv_elems; i++) {
        kf[i] = pattern(i + 1u);
        vf[i] = pattern(i + 7777u);
    }
    signed char *k8 = xmalloc((size_t)KV * pages * P * D);
    unsigned char *v4 = xmalloc((size_t)KV * pages * P * half_d);
    float *ps = xmalloc((size_t)KV * pages * 2u * 4);
    int32_t *bt = xmalloc((size_t)KV * pages * 4);
    // dequantized copies for the reference
    float *kdeq = xmalloc(kv_elems * 4);
    float *vdeq = xmalloc(kv_elems * 4);
    memset(k8, 0, (size_t)KV * pages * P * D);
    memset(v4, 0, (size_t)KV * pages * P * half_d);
    for (uint32_t kvh = 0; kvh < KV; kvh++) {
        for (uint32_t pg = 0; pg < pages; pg++) {
            bt[(size_t)kvh * pages + pg] = (int32_t)((pg + pages / 2u) % pages);
        }
    }
    for (uint32_t kvh = 0; kvh < KV; kvh++) {
        for (uint32_t pg = 0; pg < pages; pg++) {
            float kamax = 0.0f;
            float vamax = 0.0f;
            for (uint32_t off = 0; off < P; off++) {
                const uint32_t tok = pg * P + off;
                if (tok >= S) {
                    continue;
                }
                for (uint32_t d = 0; d < D; d++) {
                    const float a = fabsf(kf[((size_t)kvh * S + tok) * D + d]);
                    const float b = fabsf(vf[((size_t)kvh * S + tok) * D + d]);
                    if (a > kamax) kamax = a;
                    if (b > vamax) vamax = b;
                }
            }
            const float ks = kamax > 0.0f ? kamax / 127.0f : 1.0f;
            const float vs = vamax > 0.0f ? vamax / 7.0f : 1.0f;
            const uint32_t phys = (uint32_t)bt[(size_t)kvh * pages + pg];
            ps[((size_t)kvh * pages + phys) * 2u] = ks;
            ps[((size_t)kvh * pages + phys) * 2u + 1u] = vs;
            for (uint32_t off = 0; off < P; off++) {
                const uint32_t tok = pg * P + off;
                if (tok >= S) {
                    continue;
                }
                const size_t dst = ((size_t)kvh * pages + phys) * P;
                for (uint32_t d = 0; d < D; d++) {
                    const float a = kf[((size_t)kvh * S + tok) * D + d];
                    const float b = vf[((size_t)kvh * S + tok) * D + d];
                    const int kq = (int)fminf(127.0f, fmaxf(-127.0f, rintf(a / ks)));
                    k8[(dst + off) * D + d] = (signed char)kq;
                    kdeq[((size_t)kvh * S + tok) * D + d] = (float)kq * ks;
                    const int vq = (int)fminf(7.0f, fmaxf(-8.0f, rintf(b / vs)));
                    const unsigned nib = (unsigned)(vq & 0x0F);
                    const size_t vb = (dst + off) * half_d + (d >> 1);
                    if ((d & 1u) == 0u) {
                        v4[vb] = (unsigned char)((v4[vb] & 0xF0u) | nib);
                    } else {
                        v4[vb] = (unsigned char)((v4[vb] & 0x0Fu) | (nib << 4));
                    }
                    vdeq[((size_t)kvh * S + tok) * D + d] = (float)(vq) * vs;
                }
            }
        }
    }

    // Reference: full-precision online softmax over the *dequantized* K/V in
    // logical token order (this isolates packing from quantization error).
    float *want = xmalloc((size_t)HQ * D * 4);
    // Also compute the fp32 (unquantized) result to report the quantization delta.
    float *want_f32 = xmalloc((size_t)HQ * D * 4);
    for (int pass = 0; pass < 2; pass++) {
        const float *kk = pass == 0 ? kdeq : kf;
        const float *vv = pass == 0 ? vdeq : vf;
        float *dst = pass == 0 ? want : want_f32;
        const float scale = 1.0f / sqrtf((float)D);
        for (uint32_t hh = 0; hh < HQ; hh++) {
            const uint32_t kvh = hh / 3u;
            float acc[MAX_D];
            for (uint32_t d = 0; d < D; d++) acc[d] = 0.0f;
            float mm = -INFINITY;
            float ll = 0.0f;
            for (uint32_t t = 0; t < S; t++) {
                float s = 0.0f;
                for (uint32_t d = 0; d < D; d++) {
                    s += q[(size_t)hh * D + d] * kk[((size_t)kvh * S + t) * D + d];
                }
                s *= scale;
                if (s > mm) {
                    const float r = expf(mm - s);
                    ll *= r;
                    for (uint32_t d = 0; d < D; d++) acc[d] *= r;
                    mm = s;
                }
                const float pp = expf(s - mm);
                ll += pp;
                for (uint32_t d = 0; d < D; d++) {
                    acc[d] += pp * vv[((size_t)kvh * S + t) * D + d];
                }
            }
            for (uint32_t d = 0; d < D; d++) dst[(size_t)hh * D + d] = acc[d] / ll;
        }
    }

    const size_t chunk = 64u * 1024u * 1024u;
    touka_buf_t dq = stage(ops, q, (size_t)HQ * D * 4, chunk);
    touka_buf_t dk8 = stage(ops, k8, (size_t)KV * pages * P * D, chunk);
    touka_buf_t dv4 = stage(ops, v4, (size_t)KV * pages * P * half_d, chunk);
    touka_buf_t dps = stage(ops, ps, (size_t)KV * pages * 2u * 4, chunk);
    touka_buf_t dbt = stage(ops, bt, (size_t)KV * pages * 4, chunk);
    touka_buf_t dout = ops->buf_alloc((size_t)HQ * D * 4, 0);
    float *pout = (float *)payload_of(dout);
    if (pout == nullptr) {
        fprintf(stderr, "payload lookup failed\n");
        return 2;
    }
    for (uint32_t i = 0; i < 2; i++) {
        if (attn((const float *)payload_of(dq), (const signed char *)payload_of(dk8),
                 (const unsigned char *)payload_of(dv4), (const float *)payload_of(dps),
                 (const int32_t *)payload_of(dbt), pout, KV, D, S, P, pages, 0) != 0) {
            fprintf(stderr, "k8v4 launch failed\n");
            return 2;
        }
    }
    (void)ops->sync_stream(0);
    const double t0 = now_s();
    for (uint32_t i = 0; i < iters; i++) {
        if (attn((const float *)payload_of(dq), (const signed char *)payload_of(dk8),
                 (const unsigned char *)payload_of(dv4), (const float *)payload_of(dps),
                 (const int32_t *)payload_of(dbt), pout, KV, D, S, P, pages, 0) != 0) {
            fprintf(stderr, "k8v4 launch failed at iter %u\n", i);
            return 2;
        }
    }
    (void)ops->sync_stream(0);
    const double us = (now_s() - t0) * 1e6 / (double)iters;

    void *pr = ops->pinned_alloc((size_t)HQ * D * 4);
    if (ops->d2h_async(pr, dout, 0, (size_t)HQ * D * 4, 0) != 0 || ops->sync_stream(0) != 0) {
        fprintf(stderr, "d2h failed: %s\n", ops->last_error());
        return 2;
    }
    float *got = xmalloc((size_t)HQ * D * 4);
    memcpy(got, pr, (size_t)HQ * D * 4);

    double max_pack = 0.0, max_quant = 0.0, scale_ref = 1.0;
    for (size_t i = 0; i < (size_t)HQ * D; i++) {
        const double dp = fabs((double)got[i] - (double)want[i]);
        const double dq2 = fabs((double)got[i] - (double)want_f32[i]);
        if (dp > max_pack) max_pack = dp;
        if (dq2 > max_quant) max_quant = dq2;
        if (fabs((double)want[i]) > scale_ref) scale_ref = fabs((double)want[i]);
    }
    // bytes actually streamed: int8 K + packed int4 V
    const double moved = (double)((size_t)KV * pages * P * D) * 1.5;
    const double gbs = moved / (us * 1e-6) / 1e9;
    printf("K8V4 ATTN S=%u KV=%u D=%u P=%u: %8.1f us  %6.1f GB/s  "
           "pack_err=%.3g (tol=%.3g) quant_delta=%.3g %s\n",
           S, KV, D, P, us, gbs, max_pack, 2e-3 * scale_ref, max_quant,
           max_pack <= 2e-3 * scale_ref ? "PASS" : "FAIL");
    // capacity report for the charter 128K target
    const double fp32_gib = (double)S * KV * D * 4.0 * 2.0 / 1073741824.0;
    const double k8v4_gib = (double)S * KV * D * 1.5 / 1073741824.0;
    printf("K8V4 capacity per layer: fp32=%.3f GiB  k8v4=%.3f GiB  (x%.1f smaller)\n",
           fp32_gib, k8v4_gib, fp32_gib / k8v4_gib);

    ops->pinned_free(pr);
    ops->shutdown();
    dlclose(h);
    const int rc = max_pack <= 2e-3 * scale_ref ? 0 : 1;
    free(q); free(kf); free(vf); free(kdeq); free(vdeq); free(k8); free(v4); free(ps); free(bt);
    free(want); free(want_f32); free(got);
    return rc;
}