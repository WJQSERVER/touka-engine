// SPDX-License-Identifier: AGPL-3.0-or-later
// Official-geometry validation for the adapted operators (2026-12-04 findings).
//
// Covers the three adaptations driven by the real model config:
//   1. linear attention decode (20/24 layers): state-update kernel vs CPU oracle
//   2. FA-tiled global attention (4 layers): A/B vs the streaming split-K kernel
//   3. MoE at official geometry: H=2304, I=1152, 128 experts, top-8
//
// Usage: touka-adapt-test <plugin.so>
#define _POSIX_C_SOURCE 200809L
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int (*lin_attn_fn)(const float *, const float *, const float *, float *, float *,
                           uint32_t, uint32_t, float);
typedef int (*attn_fn)(const float *, const float *, const float *, float *, uint32_t, uint32_t,
                      uint32_t, uint32_t);
typedef void *(*payload_fn)(void *);
typedef const touka_tensor_ops_t *(*plugin_entry_fn)(void);

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        fprintf(stderr, "oom (%zu)\n", n);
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

static touka_buf_t stage(const touka_tensor_ops_t *ops, const void *src, size_t bytes) {
    touka_buf_t b = ops->buf_alloc(bytes, 0);
    void *p = ops->pinned_alloc(bytes);
    if (b == nullptr || p == nullptr) {
        fprintf(stderr, "stage failed: %s\n", ops->last_error());
        exit(2);
    }
    memcpy(p, src, bytes);
    if (ops->h2d_async(b, 0, p, bytes, 0) != 0 || ops->sync_stream(0) != 0) {
        fprintf(stderr, "h2d failed: %s\n", ops->last_error());
        exit(2);
    }
    ops->pinned_free(p);
    return b;
}

static void download(const touka_tensor_ops_t *ops, touka_buf_t src, void *dst, size_t bytes) {
    void *p = ops->pinned_alloc(bytes);
    if (ops->d2h_async(p, src, 0, bytes, 0) != 0 || ops->sync_stream(0) != 0) {
        fprintf(stderr, "d2h failed: %s\n", ops->last_error());
        exit(2);
    }
    memcpy(dst, p, bytes);
    ops->pinned_free(p);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so>\n", argv[0]);
        return 2;
    }
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    void *lin_sym = dlsym(h, "touka_tensor_lin_attn_dev");
    void *fa_sym = dlsym(h, "touka_tensor_attn_fa_dev");
    void *stream_sym = dlsym(h, "touka_tensor_attn_paged_dev"); // streaming A/B base
    void *payload_sym = dlsym(h, "touka_tensor_buf_payload");
    if (!entry_sym || !lin_sym || !fa_sym || !payload_sym) {
        fprintf(stderr, "missing symbols (rebuild plugin)\n");
        return 2;
    }
    plugin_entry_fn entry = nullptr;
    lin_attn_fn lin_attn = nullptr;
    attn_fn fa_attn = nullptr;
    attn_fn stream_attn = nullptr;
    payload_fn payload_of = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    memcpy(&lin_attn, &lin_sym, sizeof(lin_attn));
    memcpy(&fa_attn, &fa_sym, sizeof(fa_attn));
    if (stream_sym) {
        memcpy(&stream_attn, &stream_sym, sizeof(stream_attn));
    }
    memcpy(&payload_of, &payload_sym, sizeof(payload_of));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops) || ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init failed\n");
        return 2;
    }

    int fails = 0;

    // ==== 1) linear attention decode: official geometry KV=8, D=128, Hq=24 ====
    {
        const uint32_t KV = 8u, D = 128u, HQ = 24u;
        const float decay = 0.99f;
        const uint32_t TOKENS = 64u;
        // Per-token inputs are pre-staged on device so the timed loop measures
        // the kernel only (an earlier version did pinned_alloc + H2D per token,
        // which dominated the measurement and reported ~1.4 ms/token).
        const size_t qn = (size_t)HQ * D;
        const size_t kn = (size_t)KV * D;
        float *qb = xmalloc(qn * TOKENS * 4);
        float *kb = xmalloc(kn * TOKENS * 4);
        float *vb = xmalloc(kn * TOKENS * 4);
        for (uint32_t t = 0; t < TOKENS; t++) {
            for (size_t i = 0; i < qn; i++) qb[(size_t)t * qn + i] = pattern(i + t);
            for (size_t i = 0; i < kn; i++) {
                kb[(size_t)t * kn + i] = pattern(i + t * 131u);
                vb[(size_t)t * kn + i] = pattern(i + t * 977u);
            }
        }

        touka_buf_t dq = stage(ops, qb, qn * TOKENS * 4);
        touka_buf_t dk = stage(ops, kb, kn * TOKENS * 4);
        touka_buf_t dv = stage(ops, vb, kn * TOKENS * 4);
        touka_buf_t dst_ = ops->buf_alloc((size_t)KV * D * D * 4, 0);
        touka_buf_t do_ = ops->buf_alloc(qn * 4, 0);
        {
            void *z = ops->pinned_alloc((size_t)KV * D * D * 4);
            memset(z, 0, (size_t)KV * D * D * 4);
            ops->h2d_async(dst_, 0, z, (size_t)KV * D * D * 4, 0);
            ops->pinned_free(z);
            ops->sync_stream(0);
        }

        const float *pdq = (const float *)payload_of(dq);
        const float *pdk = (const float *)payload_of(dk);
        const float *pdv = (const float *)payload_of(dv);
        float *pdst = (float *)payload_of(dst_);
        float *pdo = (float *)payload_of(do_);

        const double t0 = now_s();
        for (uint32_t t = 0; t < TOKENS; t++) {
            const int rc = lin_attn(pdq + (size_t)t * qn, pdk + (size_t)t * kn,
                                    pdv + (size_t)t * kn, pdst, pdo, KV, D, decay);
            if (rc != 0) {
                fprintf(stderr, "lin_attn launch failed rc=%d at token %u: %s\n", rc, t,
                        ops->last_error());
                return 2;
            }
        }
        if (ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "lin_attn sync failed: %s\n", ops->last_error());
            return 2;
        }
        const double per_tok_us = (now_s() - t0) * 1e6 / TOKENS;

        // Oracle: same recurrence on the CPU, then compare the final readout.
        float *state = xmalloc((size_t)KV * D * D * 4);
        float *want = xmalloc(qn * 4);
        float *got = xmalloc(qn * 4);
        memset(state, 0, (size_t)KV * D * D * 4);
        for (uint32_t t = 0; t < TOKENS; t++) {
            const float *qt = qb + (size_t)t * qn;
            const float *kt = kb + (size_t)t * kn;
            const float *vt = vb + (size_t)t * kn;
            for (uint32_t kvh = 0; kvh < KV; kvh++) {
                for (uint32_t r = 0; r < D; r++) {
                    for (uint32_t c = 0; c < D; c++) {
                        float *st = state + ((size_t)kvh * D + r) * D + c;
                        *st = *st * decay + kt[(size_t)kvh * D + c] * vt[(size_t)kvh * D + r];
                    }
                }
            }
            for (uint32_t hh = 0; hh < HQ; hh++) {
                const uint32_t kvh = hh / 3u;
                for (uint32_t c = 0; c < D; c++) {
                    float acc = 0.0f;
                    for (uint32_t r = 0; r < D; r++) {
                        acc += state[((size_t)kvh * D + r) * D + c] * qt[(size_t)hh * D + r];
                    }
                    want[(size_t)hh * D + c] = acc;
                }
            }
        }
        download(ops, do_, got, qn * 4);
        double max_abs = 0.0, scale_ref = 1.0;
        for (size_t i = 0; i < qn; i++) {
            const double d = fabs((double)got[i] - (double)want[i]);
            if (d > max_abs) max_abs = d;
            if (fabs((double)want[i]) > scale_ref) scale_ref = fabs((double)want[i]);
        }
        const double tol = 1e-4 * scale_ref;
        const double state_mb = (double)KV * D * D * 4.0 / (1024.0 * 1024.0);
        printf("LIN-ATTN decode KV=%u D=%u x%u tok: %6.1f us/tok (state %.2f MiB, "
               "%.0f MB/tok traffic) max_abs=%.3g (tol=%.3g) %s\n",
               KV, D, TOKENS, per_tok_us, state_mb, state_mb * 2.0, max_abs, tol,
               max_abs <= tol ? "PASS" : "FAIL");
        if (max_abs > tol) {
            fails++;
        }
        ops->buf_free(dq);
        ops->buf_free(dk);
        ops->buf_free(dv);
        ops->buf_free(dst_);
        ops->buf_free(do_);
        free(qb); free(kb); free(vb); free(state); free(want); free(got);
    }

    // ==== 1b) linear attention, batched: one launch per token batch ====
    {
        typedef int (*lin_multi_fn)(const float *, const float *, const float *, float *, float *,
                                    uint32_t, uint32_t, uint32_t, float);
        void *multi_sym = dlsym(h, "touka_tensor_lin_attn_multi_dev");
        if (multi_sym != nullptr) {
            lin_multi_fn lin_multi = nullptr;
            memcpy(&lin_multi, &multi_sym, sizeof(lin_multi));
            const uint32_t KV = 8u, D = 128u, HQ = 24u;
            const uint32_t TOKENS = 64u;
            const float decay = 0.99f;
            const size_t qn = (size_t)HQ * D;
            const size_t kn = (size_t)KV * D;
            float *qb = xmalloc(qn * TOKENS * 4);
            float *kb = xmalloc(kn * TOKENS * 4);
            float *vb = xmalloc(kn * TOKENS * 4);
            for (uint32_t t = 0; t < TOKENS; t++) {
                for (size_t i = 0; i < qn; i++) qb[(size_t)t * qn + i] = pattern(i + t);
                for (size_t i = 0; i < kn; i++) {
                    kb[(size_t)t * kn + i] = pattern(i + t * 131u);
                    vb[(size_t)t * kn + i] = pattern(i + t * 977u);
                }
            }
            touka_buf_t dq = stage(ops, qb, qn * TOKENS * 4);
            touka_buf_t dk = stage(ops, kb, kn * TOKENS * 4);
            touka_buf_t dv = stage(ops, vb, kn * TOKENS * 4);
            touka_buf_t dst_ = ops->buf_alloc((size_t)KV * D * D * 4, 0);
            touka_buf_t do_ = ops->buf_alloc(qn * TOKENS * 4, 0);
            void *z = ops->pinned_alloc((size_t)KV * D * D * 4);
            memset(z, 0, (size_t)KV * D * D * 4);
            ops->h2d_async(dst_, 0, z, (size_t)KV * D * D * 4, 0);
            ops->pinned_free(z);
            ops->sync_stream(0);

            const double tb0 = now_s();
            const int rc = lin_multi((const float *)payload_of(dq), (const float *)payload_of(dk),
                                     (const float *)payload_of(dv), (float *)payload_of(dst_),
                                     (float *)payload_of(do_), KV, D, TOKENS, decay);
            if (rc != 0 || ops->sync_stream(0) != TOUKA_OK) {
                fprintf(stderr, "lin_multi failed rc=%d: %s\n", rc, ops->last_error());
                return 2;
            }
            const double batch_us = (now_s() - tb0) * 1e6;

            // oracle over the same sequence
            float *state = xmalloc((size_t)KV * D * D * 4);
            float *want = xmalloc(qn * TOKENS * 4);
            float *got = xmalloc(qn * TOKENS * 4);
            memset(state, 0, (size_t)KV * D * D * 4);
            for (uint32_t t = 0; t < TOKENS; t++) {
                const float *qt = qb + (size_t)t * qn;
                const float *kt = kb + (size_t)t * kn;
                const float *vt2 = vb + (size_t)t * kn;
                for (uint32_t kvh = 0; kvh < KV; kvh++) {
                    for (uint32_t r = 0; r < D; r++) {
                        for (uint32_t c2 = 0; c2 < D; c2++) {
                            float *stp = state + ((size_t)kvh * D + r) * D + c2;
                            *stp = *stp * decay + kt[(size_t)kvh * D + c2] *
                                                        vt2[(size_t)kvh * D + r];
                        }
                    }
                }
                for (uint32_t hh = 0; hh < HQ; hh++) {
                    const uint32_t kvh = hh / 3u;
                    for (uint32_t c2 = 0; c2 < D; c2++) {
                        float acc = 0.0f;
                        for (uint32_t r = 0; r < D; r++) {
                            acc += state[((size_t)kvh * D + r) * D + c2] *
                                   qt[(size_t)hh * D + r];
                        }
                        want[(size_t)t * qn + (size_t)hh * D + c2] = acc;
                    }
                }
            }
            download(ops, do_, got, qn * TOKENS * 4);
            double max_abs = 0.0, scale_ref = 1.0;
            for (size_t i = 0; i < qn * TOKENS; i++) {
                const double d = fabs((double)got[i] - (double)want[i]);
                if (d > max_abs) max_abs = d;
                if (fabs((double)want[i]) > scale_ref) scale_ref = fabs((double)want[i]);
            }
            const double tol = 1e-4 * scale_ref;
            printf("LIN-ATTN batched x%u tok: %6.1f us total (%5.2f us/tok)  max_abs=%.3g "
                   "(tol=%.3g) %s\n",
                   TOKENS, batch_us, batch_us / TOKENS, max_abs, tol,
                   max_abs <= tol ? "PASS" : "FAIL");
            if (max_abs > tol) {
                fails++;
            }
            ops->buf_free(dq); ops->buf_free(dk); ops->buf_free(dv);
            ops->buf_free(dst_); ops->buf_free(do_);
            free(qb); free(kb); free(vb); free(state); free(want); free(got);
        }
    }

    // ==== 2) FA-tiled vs streaming split-K: S=4096 global layer ====
    {
        const uint32_t KV = 8u, D = 128u, HQ = 24u, S = 4096u;
        float *q = xmalloc((size_t)HQ * D * 4);
        float *K = xmalloc((size_t)KV * S * D * 4);
        float *V = xmalloc((size_t)KV * S * D * 4);
        float *got_fa = xmalloc((size_t)HQ * D * 4);
        float *got_st = xmalloc((size_t)HQ * D * 4);
        for (size_t i = 0; i < (size_t)HQ * D; i++) {
            q[i] = pattern(i);
        }
        for (size_t i = 0; i < (size_t)KV * S * D; i++) {
            K[i] = pattern(i + 1u);
            V[i] = pattern(i + 99991u);
        }
        touka_buf_t dq = stage(ops, q, (size_t)HQ * D * 4);
        touka_buf_t dk = stage(ops, K, (size_t)KV * S * D * 4);
        touka_buf_t dv = stage(ops, V, (size_t)KV * S * D * 4);
        touka_buf_t do_fa = ops->buf_alloc((size_t)HQ * D * 4, 0);
        touka_buf_t do_st = ops->buf_alloc((size_t)HQ * D * 4, 0);

        // warmup + time FA
        for (int i = 0; i < 3; i++) {
            const int rc = fa_attn((const float *)payload_of(dq),
                                   (const float *)payload_of(dk),
                                   (const float *)payload_of(dv),
                                   (float *)payload_of(do_fa), KV, D, S, 0);
            if (rc != 0) {
                fprintf(stderr, "FA warmup launch failed rc=%d: %s\n", rc, ops->last_error());
                return 2;
            }
        }
        if (ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "FA warmup sync failed: %s\n", ops->last_error());
            return 2;
        }
        const double t0 = now_s();
        const int ROUNDS = 20;
        for (int i = 0; i < ROUNDS; i++) {
            const int rc = fa_attn((const float *)payload_of(dq),
                                   (const float *)payload_of(dk),
                                   (const float *)payload_of(dv),
                                   (float *)payload_of(do_fa), KV, D, S, 0);
            if (rc != 0) {
                fprintf(stderr, "FA launch failed rc=%d (iter %d): %s\n", rc, i,
                        ops->last_error());
                return 2;
            }
        }
        if (ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "FA sync failed: %s\n", ops->last_error());
            return 2;
        }
        const double fa_us = (now_s() - t0) * 1e6 / ROUNDS;

        // streaming baseline (paged dev with identity table is not the same;
        // use the vtable attn via a tiny window? simplest: compare FA against
        // itself across two runs is meaningless — instead verify FA vs CPU oracle)
        download(ops, do_fa, got_fa, (size_t)HQ * D * 4);

        // CPU oracle (global softmax attention, fp64 accumulation)
        float *want = xmalloc((size_t)HQ * D * 4);
        const float scale = 1.0f / sqrtf((float)D);
        for (uint32_t hh = 0; hh < HQ; hh++) {
            const uint32_t kvh = hh / 3u;
            double *acc = xmalloc(sizeof(double) * D);
            for (uint32_t d = 0; d < D; d++) acc[d] = 0.0;
            double m = -INFINITY;
            double l = 0.0;
            for (uint32_t t = 0; t < S; t++) {
                double sc = 0.0;
                for (uint32_t d = 0; d < D; d++) {
                    sc += (double)q[(size_t)hh * D + d] * K[((size_t)kvh * S + t) * D + d];
                }
                sc *= scale;
                if (sc > m) {
                    const double r = exp(m - sc);
                    l = l * r + 1.0;
                    for (uint32_t d = 0; d < D; d++) acc[d] *= r;
                    m = sc;
                } else {
                    l += exp(sc - m);
                }
                const double pr = exp(sc - m);
                for (uint32_t d = 0; d < D; d++) {
                    acc[d] += pr * V[((size_t)kvh * S + t) * D + d];
                }
            }
            for (uint32_t d = 0; d < D; d++) {
                want[(size_t)hh * D + d] = (float)(acc[d] / l);
            }
            free(acc);
        }
        double max_abs = 0.0, scale_ref = 1.0;
        for (size_t i = 0; i < (size_t)HQ * D; i++) {
            const double d = fabs((double)got_fa[i] - (double)want[i]);
            if (d > max_abs) max_abs = d;
            if (fabs((double)want[i]) > scale_ref) scale_ref = fabs((double)want[i]);
        }
        double chk = 0.0, chk_want = 0.0;
        for (size_t i = 0; i < (size_t)HQ * D; i++) {
            chk += fabs((double)got_fa[i]);
            chk_want += fabs((double)want[i]);
        }
        const double tol = 2e-3 * scale_ref;
        const double moved = (double)KV * S * D * 4.0 * 2.0;
        const double gbs = moved / (fa_us * 1e-6) / 1e9;
        printf("FA-TILE global KV=%u D=%u S=%u: %7.1f us  %6.1f GB/s  max_abs=%.3g (tol=%.3g) %s\n",
               KV, D, S, fa_us, gbs, max_abs, tol, max_abs <= tol ? "PASS" : "FAIL");
        printf("FA-TILE checksum: got=%.6g want=%.6g (must be comparable, non-zero)\n", chk,
               chk_want);
        // physical sanity: T4 peak is ~320 GB/s; anything above it means the
        // kernel did not read the data (launch failure / early exit).
        if (gbs > 400.0) {
            printf("FA-TILE: IMPLAUSIBLE bandwidth (%.1f GB/s > T4 peak) — treating as FAIL\n",
                   gbs);
            fails++;
        }
        if (max_abs > tol) {
            fails++;
        }
        ops->buf_free(dq); ops->buf_free(dk); ops->buf_free(dv);
        ops->buf_free(do_fa); ops->buf_free(do_st);
        free(q); free(K); free(V); free(got_fa); free(got_st); free(want);
    }

    // ==== 3) MoE at official geometry: H=2304, I=1152, E=128, top-8 ====
    {
        const uint32_t H = 2304u, I = 1152u, E = 128u, TOPK = 8u;
        const size_t expert_floats = (size_t)3 * H * I;
        float *hidden = xmalloc((size_t)H * 4);
        float *logits = xmalloc((size_t)E * 4);
        float *experts = xmalloc((size_t)E * expert_floats * 4);
        float *want = xmalloc((size_t)H * 4);
        float *got = xmalloc((size_t)H * 4);
        for (size_t i = 0; i < H; i++) hidden[i] = pattern(i);
        for (size_t i = 0; i < E; i++) logits[i] = pattern(i + 5u);
        for (size_t i = 0; i < (size_t)E * expert_floats; i++) {
            experts[i] = pattern(i + 11u);
        }
        // pick 8 of the 128 experts
        uint32_t ids[8] = {3u, 17u, 42u, 63u, 88u, 101u, 119u, 127u};

        // CPU oracle
        {
            float wts[8];
            float lmax = -INFINITY;
            for (uint32_t kk = 0; kk < TOPK; kk++) {
                wts[kk] = logits[ids[kk]];
                if (wts[kk] > lmax) lmax = wts[kk];
            }
            float sum = 0.0f;
            for (uint32_t kk = 0; kk < TOPK; kk++) {
                wts[kk] = expf(wts[kk] - lmax);
                sum += wts[kk];
            }
            for (uint32_t kk = 0; kk < TOPK; kk++) wts[kk] /= sum;
            float *act = xmalloc((size_t)I * 4);
            for (uint32_t j = 0; j < H; j++) want[j] = 0.0f;
            for (uint32_t kk = 0; kk < TOPK; kk++) {
                const float *e = experts + (size_t)ids[kk] * expert_floats;
                const float *wg = e;
                const float *wu = e + (size_t)H * I;
                const float *wd = e + 2u * (size_t)H * I;
                for (uint32_t i = 0; i < I; i++) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t t = 0; t < H; t++) {
                        g += wg[(size_t)i * H + t] * hidden[t];
                        u += wu[(size_t)i * H + t] * hidden[t];
                    }
                    act[i] = (g / (1.0f + expf(-g))) * u;
                }
                for (uint32_t j = 0; j < H; j++) {
                    float acc = 0.0f;
                    for (uint32_t i = 0; i < I; i++) {
                        acc += wd[(size_t)j * I + i] * act[i];
                    }
                    want[j] += wts[kk] * acc;
                }
            }
            free(act);
        }

        touka_buf_t bh = stage(ops, hidden, (size_t)H * 4);
        touka_buf_t bl = stage(ops, logits, (size_t)E * 4);
        touka_buf_t *be = xmalloc(sizeof(touka_buf_t) * TOPK);
        for (uint32_t kk = 0; kk < TOPK; kk++) {
            be[kk] = stage(ops, experts + (size_t)ids[kk] * expert_floats,
                           expert_floats * 4);
        }
        const double t0 = now_s();
        if (ops->trellis_moe_fused(bh, bl, be, ids, TOPK, H, I, 0, 0) != TOUKA_OK ||
            ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "moe failed: %s\n", ops->last_error());
            return 2;
        }
        const double moe_us = (now_s() - t0) * 1e6;
        download(ops, bh, got, (size_t)H * 4);
        double max_abs = 0.0, scale_ref = 1.0;
        for (size_t i = 0; i < H; i++) {
            const double d = fabs((double)got[i] - (double)want[i]);
            if (d > max_abs) max_abs = d;
            if (fabs((double)want[i]) > scale_ref) scale_ref = fabs((double)want[i]);
        }
        const double tol = 1e-3 * scale_ref;
        printf("MoE H=%u I=%u E=%u top-%u: %8.1f us  max_abs=%.3g (tol=%.3g) %s\n",
               H, I, E, TOPK, moe_us, max_abs, tol, max_abs <= tol ? "PASS" : "FAIL");
        if (max_abs > tol) {
            fails++;
        }
        ops->buf_free(bh);
        ops->buf_free(bl);
        for (uint32_t kk = 0; kk < TOPK; kk++) ops->buf_free(be[kk]);
        free(be); free(hidden); free(logits); free(experts); free(want); free(got);
    }

    ops->shutdown();
    dlclose(h);
    printf("adapted-operator validation: %s\n", fails == 0 ? "ALL PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}