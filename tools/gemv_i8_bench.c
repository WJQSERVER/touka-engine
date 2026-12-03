// SPDX-License-Identifier: AGPL-3.0-or-later
// GEMV bench: int8 dp4a via the plugin (mirrors llama.cpp's decode path).
// Compare against the fp32 ladder numbers (touka ladder <plugin> gemv).
// Usage: touka-gemv-bench <plugin.so> [M] [K] [iters]
#define _POSIX_C_SOURCE 200809L // clock_gettime(CLOCK_MONOTONIC)
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int (*gemv_i8_fn)(const int8_t *, const int8_t *, float *, uint32_t, uint32_t);
typedef void *(*payload_fn)(void *);
typedef const touka_tensor_ops_t *(*plugin_entry_fn)(void);

static uint64_t rng = 0x243f6a8885a308d3ull;
static int8_t rnd8(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (int8_t)((rng >> 32) & 0xFF);
}
// Weight-like nibble values keep |dot| < 2^23 at K=4096, so fp32 output is
// exactly representable and a bit-exact oracle check is meaningful.
static int8_t rnd4(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (int8_t)(((rng >> 32) & 0xF) - 8);
}
// Monotonic double seconds: float + Unix epoch seconds loses all sub-second
// resolution (ULP at 1.7e9 is 128s), which previously produced "0.0 us/inf".
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [M] [K] [iters]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    const uint32_t M = argc > 2 ? (uint32_t)atoi(argv[2]) : 4096;
    const uint32_t K = argc > 3 ? (uint32_t)atoi(argv[3]) : 4096;
    const uint32_t iters = argc > 4 ? (uint32_t)atoi(argv[4]) : 100;

    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    void *gemv_sym = dlsym(h, "touka_tensor_gemv_int8_dev");
    void *payload_sym = dlsym(h, "touka_tensor_buf_payload");
    if (!entry_sym || !gemv_sym || !payload_sym) {
        fprintf(stderr, "missing symbols (rebuild plugin)\n");
        return 2;
    }
    // dlsym() yields a *function address*: call it, never dereference it as a
    // vtable pointer. memcpy is the portable C23 way to materialize fn ptrs.
    plugin_entry_fn entry = nullptr;
    gemv_i8_fn gemv_i8 = nullptr;
    payload_fn payload_of = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    memcpy(&gemv_i8, &gemv_sym, sizeof(gemv_i8));
    memcpy(&payload_of, &payload_sym, sizeof(payload_of));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops)) {
        fprintf(stderr, "plugin ABI mismatch (abi=%u size=%u)\n",
                ops->abi_version, ops->struct_size);
        return 2;
    }
    if (ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init failed: %s\n", ops->last_error());
        return 2;
    }

    const size_t bytes_w8 = (size_t)M * K;
    int8_t *a8 = malloc(bytes_w8);
    int8_t *x8 = malloc(K);
    for (size_t i = 0; i < bytes_w8; i++) a8[i] = rnd4();
    for (uint32_t i = 0; i < K; i++) x8[i] = rnd8();

    void *dW8 = ops->buf_alloc(bytes_w8, 0);
    void *dX8 = ops->buf_alloc(K, 0);
    void *dO8 = ops->buf_alloc((size_t)M * 4, 0);
    void *pw = ops->pinned_alloc(bytes_w8);
    void *px = ops->pinned_alloc(K);
    memcpy(pw, a8, bytes_w8);
    memcpy(px, x8, K);
    ops->h2d_async(dW8, 0, pw, bytes_w8, 0);
    ops->h2d_async(dX8, 0, px, K, 0);
    ops->sync_stream(0);

    // staging sanity: read the device buffers back and compare byte-for-byte
    {
        void *rw = ops->pinned_alloc(bytes_w8);
        void *rx = ops->pinned_alloc(K);
        if (!rw || !rx) {
            fprintf(stderr, "OOM (staging check)\n");
            return 2;
        }
        ops->d2h_async(rw, dW8, 0, bytes_w8, 0);
        ops->d2h_async(rx, dX8, 0, K, 0);
        ops->sync_stream(0);
        size_t wbad = 0, xbad = 0;
        for (size_t i = 0; i < bytes_w8; i++) {
            if (((int8_t *)rw)[i] != a8[i]) wbad++;
        }
        for (uint32_t i = 0; i < K; i++) {
            if (((int8_t *)rx)[i] != x8[i]) xbad++;
        }
        printf("staging check: w_bad=%zu/%zu x_bad=%zu/%u\n", wbad, bytes_w8, xbad, K);
        ops->pinned_free(rw);
        ops->pinned_free(rx);
    }

    int8_t *dA8 = (int8_t *)payload_of(dW8);
    int8_t *dX8p = (int8_t *)payload_of(dX8);
    float *pO8 = (float *)payload_of(dO8);
    if (!dA8 || !dX8p || !dO8) {
        fprintf(stderr, "payload lookup failed\n");
        return 2;
    }

    for (uint32_t i = 0; i < 3; i++) {  // warmup
        const int rc = gemv_i8(dA8, dX8p, pO8, M, K);
        if (rc != 0) {
            fprintf(stderr, "gemv_i8 launch failed: rc=%d %s\n", rc, ops->last_error());
            return 2;
        }
    }
    ops->sync_stream(0);

    const double t0 = now_s();
    for (uint32_t i = 0; i < iters; i++) {
        const int rc = gemv_i8(dA8, dX8p, pO8, M, K);
        if (rc != 0) {
            fprintf(stderr, "gemv_i8 launch failed at iter %u: rc=%d\n", i, rc);
            return 2;
        }
    }
    ops->sync_stream(0);
    const double t1 = now_s();
    const double per = (double)(t1 - t0) / iters;
    const double bw = (double)(bytes_w8 + K) / per / 1e9;
    printf("INT8 dp4a gemv  M=%u K=%u: %8.1f us  %6.1f GB/s\n", M, K, per * 1e6, bw);

    // bit-exact check against the host int oracle (the CPU REFERENCE contract)
    {
        const size_t obytes = (size_t)M * 4;
        void *pinned_out = ops->pinned_alloc(obytes);
        float *host_out = (float *)malloc(obytes);
        if (!pinned_out || !host_out) {
            fprintf(stderr, "OOM (verification buffers)\n");
            return 2;
        }
        if (ops->d2h_async(pinned_out, dO8, 0, obytes, 0) != 0 ||
            ops->sync_stream(0) != 0) {
            fprintf(stderr, "d2h verification failed: %s\n", ops->last_error());
            return 2;
        }
        memcpy(host_out, pinned_out, obytes);
        uint32_t bad = 0;
        for (uint32_t m = 0; m < M; m++) {
            int acc = 0;
            for (uint32_t k = 0; k < K; k++) {
                acc += (int)a8[(size_t)m * K + k] * (int)x8[k];
            }
            if (host_out[m] != (float)acc) {
                if (bad < 3) {
                    fprintf(stderr, "mismatch m=%u got=%.1f want=%d\n", m, host_out[m], acc);
                }
                bad++;
            }
        }
        printf("INT8 dp4a verify M=%u K=%u: mismatches=%u %s\n", M, K, bad,
               bad == 0 ? "PASS" : "FAIL");
        ops->pinned_free(pinned_out);
        free(host_out);
        if (bad != 0) {
            return 1;
        }
    }

    ops->shutdown();
    ops->pinned_free(pw);
    ops->pinned_free(px);
    ops->buf_free(dW8);
    ops->buf_free(dX8);
    ops->buf_free(dO8);
    dlclose(h);
    free(a8);
    free(x8);
    return 0;
}
