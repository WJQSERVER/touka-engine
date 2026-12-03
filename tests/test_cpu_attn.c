// SPDX-License-Identifier: AGPL-3.0-or-later
// Known-answer tests for the CPU REFERENCE attention oracle (GQA-3).
// Expected values come from an independent double-precision reference
// implemented here with identical semantics (A1 ladder seed).
#include "test_util.h"
#include "touka/backends/cpu.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const touka_tensor_ops_t *g_ops = nullptr;

static touka_buf_t make_buf(const float *init, size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    touka_buf_t b = g_ops->buf_alloc(bytes, TOUKA_BUF_USAGE_STORAGE);
    if (b == nullptr) {
        TOUKA_LOGE("make_buf: buf_alloc failed for %zu floats: %s", n_floats, g_ops->last_error());
        return nullptr;
    }
    void *pin = g_ops->pinned_alloc(bytes);
    if (pin == nullptr) {
        TOUKA_LOGE("make_buf: pinned_alloc failed for %zu floats: %s", n_floats,
                   g_ops->last_error());
        g_ops->buf_free(b);
        return nullptr;
    }
    if (init != nullptr) {
        memcpy(pin, init, bytes);
    } else {
        memset(pin, 0, bytes);
    }
    const touka_status_t st = g_ops->h2d_async(b, 0, pin, bytes, 0);
    g_ops->pinned_free(pin);
    if (st != TOUKA_OK) {
        g_ops->buf_free(b);
        return nullptr;
    }
    return b;
}

static int read_buf(touka_buf_t b, size_t n_floats, float *out) {
    const size_t bytes = n_floats * sizeof(float);
    void *pin = g_ops->pinned_alloc(bytes);
    if (pin == nullptr) {
        return -1;
    }
    const touka_status_t st = g_ops->d2h_async(pin, b, 0, bytes, 0);
    if (st == TOUKA_OK) {
        memcpy(out, pin, bytes);
    }
    g_ops->pinned_free(pin);
    return st == TOUKA_OK ? 0 : -1;
}

// Independent double reference: Hq = 3*Hkv, sliding window unless global.
static void ref_attn(const float *q, const float *K, const float *V, uint32_t hkv, uint32_t D,
                     uint32_t S, uint32_t window, bool global, float *out) {
    const uint32_t hq = 3u * hkv;
    const uint32_t start = global ? 0u : (S > window ? S - window : 0u);
    const double scale = 1.0 / sqrt((double)D);
    for (uint32_t h = 0; h < hq; h++) {
        const uint32_t kvh = h / 3u;
        const float *qh = q + (size_t)h * D;
        const float *kb = K + (size_t)kvh * S * D;
        const float *vb = V + (size_t)kvh * S * D;
        double scores[512];
        double smax = -HUGE_VAL;
        for (uint32_t t = start; t < S; t++) {
            double acc = 0.0;
            for (uint32_t j = 0; j < D; j++) {
                acc += (double)qh[j] * (double)kb[(size_t)t * D + j];
            }
            scores[t - start] = acc * scale;
            if (scores[t - start] > smax) {
                smax = scores[t - start];
            }
        }
        const size_t n = S - start;
        double sum = 0.0;
        for (size_t t = 0; t < n; t++) {
            sum += exp(scores[t] - smax);
        }
        for (uint32_t j = 0; j < D; j++) {
            double acc = 0.0;
            for (size_t t = 0; t < n; t++) {
                acc += exp(scores[t] - smax) / sum * (double)vb[(size_t)(start + t) * D + j];
            }
            out[(size_t)h * D + j] = (float)acc;
        }
    }
}

static void run_case(uint32_t hkv, uint32_t D, uint32_t S, uint32_t window, bool global) {
    const uint32_t hq = 3u * hkv;
    static float qb[3 * 8 * 16];
    static float kb[8 * 128 * 16];
    static float vb[8 * 128 * 16];
    for (uint32_t i = 0; i < hq * D; i++) {
        qb[i] = -1.0f + 0.25f * (float)(i % 9); // deterministic pattern
    }
    for (uint32_t i = 0; i < hkv * S * D; i++) {
        kb[i] = 0.5f - 0.125f * (float)(i % 11);
        vb[i] = -2.0f + 0.5f * (float)(i % 7);
    }

    float want[3 * 8 * 16];
    ref_attn(qb, kb, vb, hkv, D, S, window, global, want);

    touka_buf_t bq = make_buf(qb, (size_t)hq * D);
    touka_buf_t bk = make_buf(kb, (size_t)hkv * S * D);
    touka_buf_t bv = make_buf(vb, (size_t)hkv * S * D);
    touka_buf_t bo = make_buf(nullptr, (size_t)hq * D);
    CHECK(bq != nullptr && bk != nullptr && bv != nullptr && bo != nullptr);
    if (bq == nullptr || bk == nullptr || bv == nullptr || bo == nullptr) {
        return;
    }

    const touka_status_t st =
        g_ops->attn_k8v4_gqa3(bo, bq, bk, bv, hkv, D, S, window, global, 0);
    CHECK(st == TOUKA_OK);
    if (st == TOUKA_OK) {
        float got[3 * 8 * 16];
        CHECK(read_buf(bo, (size_t)hq * D, got) == 0);
        for (uint32_t i = 0; i < hq * D; i++) {
            const double diff = fabs((double)got[i] - (double)want[i]);
            CHECK(diff < 1e-4);
        }
    }

    g_ops->buf_free(bq);
    g_ops->buf_free(bk);
    g_ops->buf_free(bv);
    g_ops->buf_free(bo);
}

int main(void) {
    g_ops = touka_cpu_backend();
    CHECK(g_ops != nullptr && touka_tensor_ops_valid(g_ops));
    CHECK(g_ops->init(0, 0) == TOUKA_OK);

    // tiny case: 1 kv head, D=2, S=3 — window vs global coverage
    run_case(1, 2, 3, 2, false);
    run_case(1, 2, 3, 2, true);
    // window >= seq_len behaves like global
    run_case(2, 4, 5, 5, false);
    // multi kv head GQA routing (h/3 mapping)
    run_case(2, 4, 16, 4, false);
    run_case(2, 4, 16, 4, true);

    // error paths
    touka_buf_t bq = make_buf(nullptr, 6);
    touka_buf_t bk = make_buf(nullptr, 6);
    CHECK(bq != nullptr && bk != nullptr);
    if (bq != nullptr && bk != nullptr) {
        CHECK(g_ops->attn_k8v4_gqa3(bq, bq, bk, bk, 0, 2, 3, 2, false, 0) ==
              TOUKA_ERR_INVALID_ARG);
        CHECK(g_ops->attn_k8v4_gqa3(bq, bq, bk, bk, 1, 0, 3, 2, false, 0) ==
              TOUKA_ERR_INVALID_ARG);
        CHECK(g_ops->attn_k8v4_gqa3(bq, bq, bk, bk, 1, 2, 0, 2, false, 0) ==
              TOUKA_ERR_INVALID_ARG);
        CHECK(g_ops->attn_k8v4_gqa3(bq, bq, bk, bk, 1, 2, 3, 0, false, 0) ==
              TOUKA_ERR_INVALID_ARG);
        CHECK(g_ops->attn_k8v4_gqa3(bq, bq, bk, bk, 1, 2, 3, 2, false, 4) ==
              TOUKA_ERR_INVALID_ARG);
        CHECK(g_ops->attn_k8v4_gqa3(bq, bq, bk, bk, 2, 2, 16, 4, false, 0) ==
              TOUKA_ERR_RANGE); // undersized caches (declared kv=2 needs 2*16*2)
    }

    g_ops->shutdown();
    CHECK_REPORT();
}
