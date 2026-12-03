// SPDX-License-Identifier: AGPL-3.0-or-later
// Known-answer tests for the CPU REFERENCE fused-MoE oracle. Expected values
// come from an independent double-precision reference with identical
// semantics (A1 ladder seed).
#include "test_util.h"
#include "touka/backends/cpu.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const touka_tensor_ops_t *g_ops = nullptr;

static touka_buf_t make_buf_f(const float *init, size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    touka_buf_t b = g_ops->buf_alloc(bytes, TOUKA_BUF_USAGE_STORAGE);
    if (b == nullptr) {
        return nullptr;
    }
    void *pin = g_ops->pinned_alloc(bytes);
    if (pin == nullptr) {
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

static int read_buf_f(touka_buf_t b, size_t n_floats, float *out) {
    void *pin = g_ops->pinned_alloc(n_floats * sizeof(float));
    if (pin == nullptr) {
        return -1;
    }
    const touka_status_t st = g_ops->d2h_async(pin, b, 0, n_floats * sizeof(float), 0);
    if (st == TOUKA_OK) {
        memcpy(out, pin, n_floats * sizeof(float));
    }
    g_ops->pinned_free(pin);
    return st == TOUKA_OK ? 0 : -1;
}

// Independent double reference for the fused MoE (replacement semantics).
static void ref_moe(const float *hidden_in, const float *logits, const float *experts,
                    const uint32_t *ids, uint32_t top_k, uint32_t H, uint32_t I, float *out) {
    double w[8];
    double lmax = -HUGE_VAL;
    for (uint32_t k = 0; k < top_k; k++) {
        w[k] = (double)logits[ids[k]];
        if (w[k] > lmax) {
            lmax = w[k];
        }
    }
    double sum = 0.0;
    for (uint32_t k = 0; k < top_k; k++) {
        w[k] = exp(w[k] - lmax);
        sum += w[k];
    }
    for (uint32_t j = 0; j < H; j++) {
        out[j] = 0.0f;
    }
    for (uint32_t k = 0; k < top_k; k++) {
        const float *e = experts + (size_t)ids[k] * 3 * H * I;
        const float *wg = e;
        const float *wu = e + (size_t)H * I;
        const float *wd = e + 2 * (size_t)H * I;
        for (uint32_t j = 0; j < H; j++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < I; i++) {
                double g = 0.0;
                double u = 0.0;
                for (uint32_t t = 0; t < H; t++) {
                    g += (double)wg[(size_t)i * H + t] * (double)hidden_in[t];
                    u += (double)wu[(size_t)i * H + t] * (double)hidden_in[t];
                }
                const double silu = g / (1.0 + exp(-g));
                acc += (double)wd[(size_t)j * I + i] * silu * u;
            }
            out[j] += (float)(w[k] / sum * acc);
        }
    }
}

int main(void) {
    g_ops = touka_cpu_backend();
    CHECK(g_ops != nullptr && touka_tensor_ops_valid(g_ops));
    CHECK(g_ops->init(0, 0) == TOUKA_OK);

    // H=2, I=3, E=4 logits, top_k=2, experts {0, 2}
    const uint32_t H = 2;
    const uint32_t I = 3;
    const uint32_t E = 4;
    float hidden[2] = {0.5f, -1.25f};
    float logits[4] = {0.3f, -0.7f, 1.1f, 0.9f};
    const uint32_t ids[2] = {0, 2};
    float experts[3 * 4 * 2 * 3]; // 3 matrices × E(4) × H(2) × I(3)
    for (size_t i = 0; i < sizeof(experts) / sizeof(experts[0]); i++) {
        experts[i] = -0.75f + 0.125f * (float)(i % 13);
    }

    float want[2];
    ref_moe(hidden, logits, experts, ids, 2, H, I, want);

    touka_buf_t bh = make_buf_f(hidden, H);
    touka_buf_t bl = make_buf_f(logits, E);
    touka_buf_t be[2];
    be[0] = make_buf_f(experts, 3 * H * I);
    be[1] = make_buf_f(experts + (size_t)2 * 3 * H * I, 3 * H * I); // expert 2 slice
    CHECK(bh != nullptr && bl != nullptr && be[0] != nullptr && be[1] != nullptr);
    if (bh == nullptr || bl == nullptr || be[0] == nullptr || be[1] == nullptr) {
        return 1;
    }
    touka_buf_t eptrs[2] = {be[0], be[1]};

    const touka_status_t st =
        g_ops->trellis_moe_fused(bh, bl, eptrs, ids, 2, H, I, 7, 0);
    CHECK(st == TOUKA_OK);
    if (st == TOUKA_OK) {
        float got[2];
        CHECK(read_buf_f(bh, H, got) == 0);
        for (uint32_t j = 0; j < H; j++) {
            CHECK(fabs((double)got[j] - (double)want[j]) < 1e-4);
        }
    }

    // error matrix
    const uint32_t bad_ids[2] = {0, 99}; // 99 out of the 4-logit buffer
    CHECK(g_ops->trellis_moe_fused(bh, bl, eptrs, ids, 0, H, I, 0, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(g_ops->trellis_moe_fused(bh, bl, eptrs, ids, 2, 0, I, 0, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(g_ops->trellis_moe_fused(bh, bl, eptrs, nullptr, 2, H, I, 0, 0) ==
          TOUKA_ERR_INVALID_ARG);
    CHECK(g_ops->trellis_moe_fused(bh, bl, eptrs, bad_ids, 2, H, I, 0, 0) == TOUKA_ERR_RANGE);
    CHECK(g_ops->trellis_moe_fused(bh, bl, eptrs, ids, 2, H, I, 0, 3) == TOUKA_ERR_INVALID_ARG);
    // undersized hidden (1 float vs H=2)
    touka_buf_t bsmall = make_buf_f(nullptr, 1);
    CHECK(bsmall != nullptr);
    if (bsmall != nullptr) {
        CHECK(g_ops->trellis_moe_fused(bsmall, bl, eptrs, ids, 2, H, I, 0, 0) == TOUKA_ERR_RANGE);
        g_ops->buf_free(bsmall);
    }

    g_ops->buf_free(bh);
    g_ops->buf_free(bl);
    g_ops->buf_free(be[0]);
    g_ops->buf_free(be[1]);
    g_ops->shutdown();
    CHECK_REPORT();
}
