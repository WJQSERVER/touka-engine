// SPDX-License-Identifier: AGPL-3.0-or-later
// Prefill GEMM bench at real decode/prefill geometry.
// The A3 ladder uses M=512, N=16, K=4096 — that is a GEMV-shaped problem
// (16 columns => a single N tile), so its GFLOP/s says nothing about prefill.
// This tool measures the prefill-shaped case (N = 512/1024 tokens) through the
// frozen vtable (prefill_gemm_idot), which is the path the runtime uses.
// Usage: touka-gemm-bench <plugin.so> [M] [N] [K] [iters]
#define _POSIX_C_SOURCE 200809L
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static float pattern(size_t i) {
    return (float)((int)((i * 1103515245ull + 12345ull) >> 33) % 201 - 100) / 100.0f;
}

// out[n*M + m] = sum_k W[m][k] * x[n][k]  (vtable layout, fp32)
static void ref_gemm(const float *w, const float *x, float *out, uint32_t M, uint32_t N,
                     uint32_t K) {
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t m = 0; m < M; m++) {
            float acc = 0.0f;
            const float *row = w + (size_t)m * K;
            const float *xr = x + (size_t)n * K;
            for (uint32_t k = 0; k < K; k++) {
                acc += row[k] * xr[k];
            }
            out[(size_t)n * M + m] = acc;
        }
    }
}

// Build a packed int8 weight matrix: [64B hdr][M*K codes][M scales].
// Header layout must match touka_pack_hdr in plugins/cuda/touka_cuda.cu.
static unsigned char *make_packed_i8(const float *w, uint32_t M, uint32_t K, size_t *out_bytes) {
    const size_t codes = (size_t)M * K;
    const size_t total = 64u + codes + (size_t)M * 4u;
    unsigned char *buf = xmalloc(total);
    memset(buf, 0, total);
    uint32_t *h = (uint32_t *)buf;
    h[0] = 0x51385154u; // magic
    h[1] = 1u;          // version
    h[2] = 1u;          // dtype int8
    h[3] = M;
    h[4] = K;
    h[5] = 64u;         // data_off
    h[6] = (uint32_t)(64u + codes); // scale_off
    h[7] = 0u;          // flags
    int8_t *q = (int8_t *)(buf + 64);
    float *sc = (float *)(buf + 64 + codes);
    for (uint32_t m = 0; m < M; m++) {
        float amax = 0.0f;
        const float *row = w + (size_t)m * K;
        for (uint32_t k = 0; k < K; k++) {
            const float v = fabsf(row[k]);
            if (v > amax) amax = v;
        }
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        sc[m] = s;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            float v = row[k] * inv;
            v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
            q[(size_t)m * K + k] = (int8_t)v;
        }
    }
    *out_bytes = total;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [M] [N] [K] [iters]\n", argv[0]);
        return 2;
    }
    const uint32_t M = argc > 2 ? (uint32_t)atoi(argv[2]) : 4096u;
    const uint32_t N = argc > 3 ? (uint32_t)atoi(argv[3]) : 512u;
    const uint32_t K = argc > 4 ? (uint32_t)atoi(argv[4]) : 4096u;
    const uint32_t iters = argc > 5 ? (uint32_t)atoi(argv[5]) : 20u;
    const int want_i8 = argc > 6 ? atoi(argv[6]) : 0;

    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    if (entry_sym == nullptr) {
        fprintf(stderr, "missing touka_tensor_plugin\n");
        return 2;
    }
    plugin_entry_fn entry = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops) || ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init/ABI failed\n");
        return 2;
    }

    const size_t w_elems = (size_t)M * K;
    const size_t x_elems = (size_t)N * K;
    const size_t o_elems = (size_t)N * M;
    float *w = xmalloc(w_elems * 4);
    float *x = xmalloc(x_elems * 4);
    float *got = xmalloc(o_elems * 4);
    float *want = xmalloc(o_elems * 4);
    for (size_t i = 0; i < w_elems; i++) {
        w[i] = pattern(i);
    }
    for (size_t i = 0; i < x_elems; i++) {
        x[i] = pattern(i + 7919u);
    }

    // int8 weights: same M/N/K, staged through the packed header
    size_t packed_bytes = 0;
    unsigned char *packed = make_packed_i8(w, M, K, &packed_bytes);
    touka_buf_t bw_i8 = ops->buf_alloc(packed_bytes, 0);
    {
        void *pp = ops->pinned_alloc(packed_bytes);
        if (pp == nullptr || bw_i8 == nullptr) {
            fprintf(stderr, "int8 staging failed\n");
            return 2;
        }
        memcpy(pp, packed, packed_bytes);
        if (ops->h2d_async(bw_i8, 0, pp, packed_bytes, 0) != 0 || ops->sync_stream(0) != 0) {
            fprintf(stderr, "int8 h2d failed: %s\n", ops->last_error());
            return 2;
        }
        ops->pinned_free(pp);
    }
    touka_buf_t bw = want_i8 ? bw_i8 : ops->buf_alloc(w_elems * 4, 0);
    touka_buf_t bx = ops->buf_alloc(x_elems * 4, 0);
    touka_buf_t bo = ops->buf_alloc(o_elems * 4, 0);
    void *pw = want_i8 ? nullptr : ops->pinned_alloc(w_elems * 4);
    void *px = ops->pinned_alloc(x_elems * 4);
    if (bw == nullptr || bx == nullptr || bo == nullptr || px == nullptr ||
        (!want_i8 && pw == nullptr)) {
        fprintf(stderr, "allocation failed: %s\n", ops->last_error());
        return 2;
    }
    if (!want_i8) {
        memcpy(pw, w, w_elems * 4);
    }
    memcpy(px, x, x_elems * 4);
    if ((!want_i8 && ops->h2d_async(bw, 0, pw, w_elems * 4, 0) != 0) ||
        ops->h2d_async(bx, 0, px, x_elems * 4, 0) != 0 || ops->sync_stream(0) != 0) {
        fprintf(stderr, "h2d failed: %s\n", ops->last_error());
        return 2;
    }

    fprintf(stderr, "[stage] calling prefill_gemm_idot (want_i8=%d)\n", want_i8);
    for (uint32_t i = 0; i < 2; i++) { // warmup
        const touka_status_t wst = ops->prefill_gemm_idot(bo, bw, bx, M, N, K, 0);
        if (wst != TOUKA_OK) {
            fprintf(stderr, "prefill_gemm_idot warmup failed: %s\n", ops->last_error());
            return 2;
        }
    }
    fprintf(stderr, "[stage] sync\n");
    (void)ops->sync_stream(0);
    fprintf(stderr, "[stage] timed loop\n");

    const double t0 = now_s();
    for (uint32_t i = 0; i < iters; i++) {
        const touka_status_t st = ops->prefill_gemm_idot(bo, bw, bx, M, N, K, 0);
        if (st != TOUKA_OK) {
            fprintf(stderr, "prefill_gemm_idot iter %u failed: %s\n", i, ops->last_error());
            return 2;
        }
    }
    (void)ops->sync_stream(0);
    const double us = (now_s() - t0) * 1e6 / (double)iters;

    if (ops->d2h_async(px, bo, 0, o_elems * 4, 0) != 0 || ops->sync_stream(0) != 0) {
        fprintf(stderr, "d2h failed: %s\n", ops->last_error());
        return 2;
    }
    memcpy(got, px, o_elems * 4);

    double max_abs = 0.0;
    double scale_ref = 1.0;
    // sample the oracle: full N*M*K is 8.4 GFLOP of scalar work at N=512
    const uint32_t sample_n = N < 4u ? N : 4u;
    for (uint32_t n = 0; n < sample_n; n++) {
        ref_gemm(w, x + (size_t)n * K, want, 1, 1, K); // warm the pattern cache
        for (uint32_t m = 0; m < M; m += 97u) {
            float acc = 0.0f;
            const float *row = w + (size_t)m * K;
            const float *xr = x + (size_t)n * K;
            for (uint32_t k = 0; k < K; k++) {
                acc += row[k] * xr[k];
            }
            const double d = fabs((double)got[(size_t)n * M + m] - (double)acc);
            if (d > max_abs) {
                max_abs = d;
            }
            if (fabs((double)acc) > scale_ref) {
                scale_ref = fabs((double)acc);
            }
        }
    }

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    const double gflops = flops / (us * 1e-6) / 1e9;
    // T4 fp16 tensor-core peak is ~65 TFLOPS; report the achieved fraction.
    const double peak_frac = gflops / 65000.0 * 100.0;
    printf("PREFILL GEMM%s M=%u N=%u K=%u: %9.1f us  %8.2f GFLOP/s  (%.2f%% of T4 fp16 peak)  "
           "max_abs=%.3g (tol=%.3g) %s\n",
           want_i8 ? " [int8]" : " [fp32]", M, N, K, us, gflops, peak_frac, max_abs,
           2e-2 * scale_ref,
           max_abs <= 2e-2 * scale_ref ? "PASS" : "FAIL");

    free(packed);
    ops->buf_free(bw_i8);
    if (pw != nullptr) {
        ops->pinned_free(pw);
    }
    ops->pinned_free(px);
    ops->buf_free(bw);
    ops->buf_free(bx);
    ops->buf_free(bo);
    ops->shutdown();
    dlclose(h);
    free(w);
    free(x);
    free(got);
    free(want);
    return max_abs <= 2e-2 * scale_ref ? 0 : 1;
}