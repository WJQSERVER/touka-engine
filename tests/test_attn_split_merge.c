// SPDX-License-Identifier: AGPL-3.0-or-later
// Guards the split-K / merge algebra and the paged block-table indexing used
// by the CUDA paged-attention path (plugin-private export). The CUDA kernels
// cannot run in CI, so this test pins the *specification* of both steps:
//   1. merging per-split partial online-softmax states must reproduce the
//      single-pass result,
//   2. resolving tokens through a logical->physical page table must reproduce
//      the contiguous logical order.
#include "test_util.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 32
#define S 257
#define P 8
#define KV 2
#define HQ (KV * 3)
#define SPLITS 5

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static float next_f(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (float)((int)(g_rng >> 40) % 2001 - 1000) / 1000.0f;
}

typedef struct {
    float m;
    float l;
    float acc[D];
} partial_t;

// Online-softmax state over tokens [begin, end) of one query head.
static partial_t run_partial(const float *q, const float *K, const float *V, unsigned begin,
                              unsigned end) {
    const float scale = 1.0f / sqrtf((float)D);
    partial_t p;
    p.m = -INFINITY;
    p.l = 0.0f;
    for (unsigned i = 0; i < D; i++) {
        p.acc[i] = 0.0f;
    }
    for (unsigned t = begin; t < end; t++) {
        float s = 0.0f;
        for (unsigned j = 0; j < D; j++) {
            s += q[j] * K[(size_t)t * D + j];
        }
        s *= scale;
        if (s > p.m) {
            const float r = (p.m == -INFINITY) ? 0.0f : expf(p.m - s);
            p.l *= r;
            for (unsigned i = 0; i < D; i++) {
                p.acc[i] *= r;
            }
            p.m = s;
        }
        const float pr = expf(s - p.m);
        p.l += pr;
        for (unsigned i = 0; i < D; i++) {
            p.acc[i] += pr * V[(size_t)t * D + i];
        }
    }
    return p;
}

// Mirrors k_attn_paged_merge: fold partial states in split order.
static void merge_partials(const partial_t *parts, unsigned n, float *out) {
    float m = -INFINITY;
    float l = 0.0f;
    float acc[D];
    for (unsigned i = 0; i < D; i++) {
        acc[i] = 0.0f;
    }
    for (unsigned sp = 0; sp < n; sp++) {
        const partial_t *p = &parts[sp];
        if (p->l <= 0.0f) {
            continue;
        }
        const float new_m = fmaxf(m, p->m);
        const float s_old = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float s_new = (p->m == -INFINITY) ? 0.0f : expf(p->m - new_m);
        l = l * s_old + p->l * s_new;
        for (unsigned i = 0; i < D; i++) {
            acc[i] = acc[i] * s_old + p->acc[i] * s_new;
        }
        m = new_m;
    }
    for (unsigned i = 0; i < D; i++) {
        out[i] = acc[i] / l;
    }
}

int main(void) {
    float *q = malloc(sizeof(float) * D);
    float *K = malloc(sizeof(float) * (size_t)S * D);
    float *V = malloc(sizeof(float) * (size_t)S * D);
    if (q == nullptr || K == nullptr || V == nullptr) {
        fprintf(stderr, "oom\n");
        return 2;
    }
    for (unsigned i = 0; i < D; i++) {
        q[i] = next_f();
    }
    for (size_t i = 0; i < (size_t)S * D; i++) {
        K[i] = next_f();
        V[i] = next_f();
    }

    // 1) split-K merge == single pass
    {
        const partial_t single = run_partial(q, K, V, 0, S);
        float want[D];
        for (unsigned i = 0; i < D; i++) {
            want[i] = single.acc[i] / single.l;
        }
        partial_t parts[SPLITS];
        const unsigned chunk = (S + SPLITS - 1u) / SPLITS;
        for (unsigned sp = 0; sp < SPLITS; sp++) {
            const unsigned begin = sp * chunk;
            const unsigned end = (begin + chunk < S) ? begin + chunk : S;
            parts[sp] = run_partial(q, K, V, begin, end);
        }
        float got[D];
        merge_partials(parts, SPLITS, got);
        for (unsigned i = 0; i < D; i++) {
            CHECK(fabsf(got[i] - want[i]) < 1e-5f);
        }
    }

    // 2) paged indexing: logical page -> physical page permutation must not
    //    change the result when the page pool is filled accordingly.
    {
        const unsigned pages = (S + P - 1u) / P;
        float *Kp = malloc(sizeof(float) * (size_t)pages * P * D);
        float *Vp = malloc(sizeof(float) * (size_t)pages * P * D);
        int32_t *bt = malloc(sizeof(int32_t) * pages);
        if (Kp == nullptr || Vp == nullptr || bt == nullptr) {
            fprintf(stderr, "oom (paged)\n");
            return 2;
        }
        for (unsigned pg = 0; pg < pages; pg++) {
            bt[pg] = (int32_t)((pg + pages / 2u) % pages);
        }
        for (unsigned pg = 0; pg < pages; pg++) {
            const uint32_t phys = (uint32_t)bt[pg];
            for (unsigned off = 0; off < P; off++) {
                const unsigned tok = pg * P + off;
                const size_t dst = ((size_t)phys * P + off) * D;
                for (unsigned j = 0; j < D; j++) {
                    Kp[dst + j] = (tok < S) ? K[(size_t)tok * D + j] : 0.0f;
                    Vp[dst + j] = (tok < S) ? V[(size_t)tok * D + j] : 0.0f;
                }
            }
        }
        // read through the page table in logical order
        float *Klog = malloc(sizeof(float) * (size_t)S * D);
        float *Vlog = malloc(sizeof(float) * (size_t)S * D);
        if (Klog == nullptr || Vlog == nullptr) {
            fprintf(stderr, "oom (logical)\n");
            return 2;
        }
        for (unsigned tok = 0; tok < S; tok++) {
            const unsigned pg = tok / P, off = tok - pg * P;
            const size_t src = ((size_t)bt[pg] * P + off) * D;
            memcpy(Klog + (size_t)tok * D, Kp + src, D * sizeof(float));
            memcpy(Vlog + (size_t)tok * D, Vp + src, D * sizeof(float));
        }
        const partial_t pg_single = run_partial(q, Klog, Vlog, 0, S);
        const partial_t flat_single = run_partial(q, K, V, 0, S);
        for (unsigned i = 0; i < D; i++) {
            CHECK(fabsf(pg_single.acc[i] / pg_single.l - flat_single.acc[i] / flat_single.l) <
                  1e-6f);
        }
        free(Kp);
        free(Vp);
        free(bt);
        free(Klog);
        free(Vlog);
    }

    free(q);
    free(K);
    free(V);
    CHECK_REPORT();
}
