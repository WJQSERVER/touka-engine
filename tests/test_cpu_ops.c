// SPDX-License-Identifier: AGPL-3.0-or-later
// Known-answer tests for the CPU backend REFERENCE operators (A1 ladder seed).
// All arithmetic uses analytically verifiable values; the oracle's sequential
// fp32 accumulation makes small-integer cases bit-exact.
#include "test_util.h"
#include "touka/backends/cpu.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdio.h>
#include <string.h>

static const touka_tensor_ops_t *g_ops = nullptr;

static touka_buf_t make_buf(const float *init, size_t n_floats) {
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
    if (init != nullptr && n_floats > 0) {
        memcpy(pin, init, bytes);
    } else if (n_floats > 0) {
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

static void test_gemv(void) {
    // W = [[1,2],[3,4]], x = [1,1]  ->  out = [3,7] (bit-exact in fp32)
    const float W[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float x[2] = {1.0f, 1.0f};
    touka_buf_t bw = make_buf(W, 4);
    touka_buf_t bx = make_buf(x, 2);
    touka_buf_t bo = make_buf(nullptr, 2);
    CHECK(bw != nullptr && bx != nullptr && bo != nullptr);
    if (bw == nullptr || bx == nullptr || bo == nullptr) {
        return;
    }

    CHECK(g_ops->trellis_gemv(bo, bw, bx, 2, 2, 0) == TOUKA_OK);
    float out[2] = {0.0f, 0.0f};
    CHECK(read_buf(bo, 2, out) == 0);
    CHECK(out[0] == 3.0f && out[1] == 7.0f);

    // degenerate dims + stream discipline
    CHECK(g_ops->trellis_gemv(bo, bw, bx, 0, 2, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(g_ops->trellis_gemv(bo, bw, bx, 2, 0, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(g_ops->trellis_gemv(bo, bw, bx, 2, 2, 5) == TOUKA_ERR_INVALID_ARG);

    g_ops->buf_free(bw);
    g_ops->buf_free(bx);
    g_ops->buf_free(bo);
}

static void test_gemv_fractional(void) {
    // 0.1-grid values: compare against a double reference within fp32 noise.
    enum { K = 16 };
    float w[2 * K];
    float x[K];
    for (int j = 0; j < K; j++) {
        w[j] = 0.1f + 0.05f * (float)j;
        w[K + j] = -0.2f + 0.1f * (float)j;
        x[j] = 0.25f + 0.01f * (float)j;
    }
    double want[2] = {0.0, 0.0};
    for (int j = 0; j < K; j++) {
        want[0] += (double)w[j] * (double)x[j];
        want[1] += (double)w[K + j] * (double)x[j];
    }

    touka_buf_t bw = make_buf(w, 2 * K);
    touka_buf_t bx = make_buf(x, K);
    touka_buf_t bo = make_buf(nullptr, 2);
    CHECK(bw != nullptr && bx != nullptr && bo != nullptr);
    if (bw == nullptr || bx == nullptr || bo == nullptr) {
        return;
    }
    CHECK(g_ops->trellis_gemv(bo, bw, bx, 2, K, 0) == TOUKA_OK);
    float out[2] = {0.0f, 0.0f};
    CHECK(read_buf(bo, 2, out) == 0);
    const double e0 = out[0] > want[0] ? out[0] - want[0] : want[0] - out[0];
    const double e1 = out[1] > want[1] ? out[1] - want[1] : want[1] - out[1];
    CHECK(e0 < 1e-4);
    CHECK(e1 < 1e-4);

    g_ops->buf_free(bw);
    g_ops->buf_free(bx);
    g_ops->buf_free(bo);
}

static void test_gemm(void) {
    // W = [[1,2],[3,4]] (M=2,K=2), x = I (N=2)  ->  out[N×M] = [[1,3],[2,4]]
    const float W[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float I[4] = {1.0f, 0.0f, 0.0f, 1.0f};
    touka_buf_t bw = make_buf(W, 4);
    touka_buf_t bx = make_buf(I, 4);
    touka_buf_t bo = make_buf(nullptr, 4);
    CHECK(bw != nullptr && bx != nullptr && bo != nullptr);
    if (bw == nullptr || bx == nullptr || bo == nullptr) {
        return;
    }

    CHECK(g_ops->prefill_gemm_idot(bo, bw, bx, 2, 2, 2, 0) == TOUKA_OK);
    float out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(read_buf(bo, 4, out) == 0);
    // out[n][m] = dot(x[n], W[m]) = W[n][m] for the identity input
    CHECK(out[0] == 1.0f && out[1] == 3.0f && out[2] == 2.0f && out[3] == 4.0f);

    // degenerate dims
    CHECK(g_ops->prefill_gemm_idot(bo, bw, bx, 0, 2, 2, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(g_ops->prefill_gemm_idot(bo, bw, bx, 2, 2, 2, 3) == TOUKA_ERR_INVALID_ARG);

    g_ops->buf_free(bw);
    g_ops->buf_free(bx);
    g_ops->buf_free(bo);
}

static void test_bounds(void) {
    // Undersized out buffer must be rejected by the RANGE contract.
    const float W[2] = {1.0f, 2.0f};
    const float x[2] = {1.0f, 1.0f};
    touka_buf_t bw = make_buf(W, 2);       // M=1, K=2 weights
    touka_buf_t bx = make_buf(x, 2);
    touka_buf_t bo_small = make_buf(nullptr, 1); // holds only 1 float
    CHECK(bw != nullptr && bx != nullptr && bo_small != nullptr);
    if (bw == nullptr || bx == nullptr || bo_small == nullptr) {
        return;
    }
    CHECK(g_ops->trellis_gemv(bo_small, bw, bx, 2, 2, 0) == TOUKA_ERR_RANGE);
    CHECK(g_ops->last_error()[0] != '\0');

    g_ops->buf_free(bw);
    g_ops->buf_free(bx);
    g_ops->buf_free(bo_small);
}

int main(void) {
    g_ops = touka_cpu_backend();
    CHECK(g_ops != nullptr && touka_tensor_ops_valid(g_ops));
    CHECK(g_ops->init(0, 0) == TOUKA_OK);
    CHECK(touka_cpu_backend_set_mode(TOUKA_CPU_MODE_REFERENCE) == TOUKA_OK);

    test_gemv();
    test_gemv_fractional();
    test_gemm();
    test_bounds();

    g_ops->shutdown();
    CHECK_REPORT();
}
