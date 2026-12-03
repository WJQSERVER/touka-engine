// SPDX-License-Identifier: AGPL-3.0-or-later
// A3 consistency ladder + baseline benchmark: runs the same deterministic
// GEMV through a loaded backend plugin (CUDA on a T4) and the CPU REFERENCE
// oracle, compares results, and reports throughput. Designed to run inside
// the Colab validation wrapper (colab/t4_validate.py).
#include "touka/backend_loader.h"
#include "touka/backends/cpu.h"
#include "touka/log.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Deterministic xorshift64* — identical stream on every platform.
static uint64_t g_seed = 0x9E3779B97F4A7C15ull;

static float ladder_next_f32(void) {
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (float)((double)(g_seed >> 40) / 16777216.0) - 0.5f; // [-0.5, 0.5)
}

static double now_seconds(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

typedef touka_buf_t (*make_fn)(const touka_tensor_ops_t *ops, const float *init, size_t n);

static touka_buf_t make_buf(const touka_tensor_ops_t *ops, const float *init, size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    touka_buf_t b = ops->buf_alloc(bytes, TOUKA_BUF_USAGE_STORAGE);
    if (b == nullptr) {
        return nullptr;
    }
    void *pin = ops->pinned_alloc(bytes);
    if (pin == nullptr) {
        ops->buf_free(b);
        return nullptr;
    }
    if (init != nullptr) {
        memcpy(pin, init, bytes);
    } else {
        memset(pin, 0, bytes);
    }
    const touka_status_t st = ops->h2d_async(b, 0, pin, bytes, 0);
    ops->pinned_free(pin);
    if (st != TOUKA_OK) {
        ops->buf_free(b);
        return nullptr;
    }
    return b;
}

static int read_buf(const touka_tensor_ops_t *ops, touka_buf_t b, size_t n_floats, float *out) {
    void *pin = ops->pinned_alloc(n_floats * sizeof(float));
    if (pin == nullptr) {
        return -1;
    }
    const touka_status_t st = ops->d2h_async(pin, b, 0, n_floats * sizeof(float), 0);
    if (st == TOUKA_OK) {
        // Async D2H must complete before the host-side copy (the CPU backend is
        // synchronous by construction; real async backends REQUIRE this sync —
        // first proven necessary on the T4, max_abs_diff=18.8 without it).
        if (ops->sync_stream(0) != TOUKA_OK) {
            ops->pinned_free(pin);
            return -1;
        }
        memcpy(out, pin, n_floats * sizeof(float));
    }
    ops->pinned_free(pin);
    return st == TOUKA_OK ? 0 : -1;
}

static int ladder_run(const touka_tensor_ops_t *cuda_ops, uint32_t M, uint32_t K,
                      uint32_t rounds) {
    if (cuda_ops->init(0, 0) != TOUKA_OK) {
        TOUKA_LOGE("cuda plugin init failed: %s", cuda_ops->last_error());
        return 1;
    }
    touka_caps_t caps;
    cuda_ops->get_caps(&caps);
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;
    if (cuda_ops->vram_query(&vram_total, &vram_free) == TOUKA_OK) {
        printf("device: %s (arch=%s, streams=%u, vram total=%.1f GiB free=%.1f GiB)\n",
               caps.backend_name, caps.arch_name, (unsigned)caps.max_streams,
               (double)vram_total / 1073741824.0, (double)vram_free / 1073741824.0);
    }

    const touka_tensor_ops_t *ref = touka_cpu_backend();
    if (ref->init(0, 0) != TOUKA_OK) {
        TOUKA_LOGE("cpu oracle init failed");
        return 1;
    }

    // deterministic inputs
    float *w = (float *)malloc((size_t)M * K * sizeof(float));
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *got_cuda = (float *)malloc((size_t)M * sizeof(float));
    float *want = (float *)malloc((size_t)M * sizeof(float));
    if (w == nullptr || x == nullptr || got_cuda == nullptr || want == nullptr) {
        TOUKA_LOGE("ladder: host allocation failed");
        return 1;
    }
    for (size_t i = 0; i < (size_t)M * K; i++) {
        w[i] = ladder_next_f32();
    }
    for (uint32_t j = 0; j < K; j++) {
        x[j] = ladder_next_f32();
    }

    // CPU REFERENCE oracle
    touka_buf_t bw_r = make_buf(ref, w, (size_t)M * K);
    touka_buf_t bx_r = make_buf(ref, x, K);
    touka_buf_t bo_r = make_buf(ref, nullptr, M);
    if (bw_r == nullptr || bx_r == nullptr || bo_r == nullptr) {
        TOUKA_LOGE("ladder: cpu buffer setup failed");
        return 1;
    }
    const double t0 = now_seconds();
    if (ref->trellis_gemv(bo_r, bw_r, bx_r, M, K, 0) != TOUKA_OK ||
        read_buf(ref, bo_r, M, want) != 0) {
        TOUKA_LOGE("ladder: cpu oracle run failed: %s", ref->last_error());
        return 1;
    }
    const double cpu_seconds = now_seconds() - t0;

    // backend under test
    touka_buf_t bw = make_buf(cuda_ops, w, (size_t)M * K);
    touka_buf_t bx = make_buf(cuda_ops, x, K);
    touka_buf_t bo = make_buf(cuda_ops, nullptr, M);
    if (bw == nullptr || bx == nullptr || bo == nullptr) {
        TOUKA_LOGE("ladder: cuda buffer setup failed: %s", cuda_ops->last_error());
        return 1;
    }
    if (cuda_ops->trellis_gemv(bo, bw, bx, M, K, 0) != TOUKA_OK ||
        cuda_ops->sync_stream(0) != TOUKA_OK || read_buf(cuda_ops, bo, M, got_cuda) != 0) {
        TOUKA_LOGE("ladder: cuda gemv failed: %s", cuda_ops->last_error());
        return 1;
    }

    // A3 comparison
    double max_abs = 0.0;
    uint32_t worst = 0;
    for (uint32_t i = 0; i < M; i++) {
        const double d = (double)got_cuda[i] - (double)want[i];
        const double a = d < 0 ? -d : d;
        if (a > max_abs) {
            max_abs = a;
            worst = i;
        }
    }
    const bool pass = max_abs < 1e-2; // K=4096 fp32 accumulation noise headroom
    printf("A3 gemv: M=%u K=%u max_abs_diff=%.6g @row %u -> %s\n", M, K, max_abs, worst,
           pass ? "PASS" : "FAIL");

    // throughput: rounds × GEMV with per-round sync (decode-style latency bound)
    const double t1 = now_seconds();
    for (uint32_t r = 0; r < rounds; r++) {
        if (cuda_ops->trellis_gemv(bo, bw, bx, M, K, 0) != TOUKA_OK) {
            TOUKA_LOGE("ladder: bench round %u failed", r);
            return 1;
        }
        cuda_ops->sync_stream(0);
    }
    const double bench_seconds = now_seconds() - t1;
    const double gflops = (2.0 * M * K * rounds) / bench_seconds / 1e9;
    const double us_per_call = bench_seconds * 1e6 / rounds;
    printf("bench: %u rounds, %.1f us/call, %.1f GFLOP/s (fp32 gemv)\n", rounds, us_per_call,
           gflops);
    printf("cpu oracle reference: %.1f us/call (single run)\n", cpu_seconds * 1e6);

    printf("LADDER_RESULT {\"backend\":\"%s\",\"M\":%u,\"K\":%u,\"max_abs_diff\":%.6g,"
           "\"pass\":%s,\"us_per_call\":%.1f,\"gflops\":%.1f}\n",
           caps.backend_name, M, K, max_abs, pass ? "true" : "false", us_per_call, gflops);

    cuda_ops->buf_free(bw);
    cuda_ops->buf_free(bx);
    cuda_ops->buf_free(bo);
    ref->buf_free(bw_r);
    ref->buf_free(bx_r);
    ref->buf_free(bo_r);
    free(w);
    free(x);
    free(got_cuda);
    free(want);
    return pass ? 0 : 2;
}

int touka_cmd_ladder(int argc, char **argv) {
    // usage: touka ladder <plugin-path> [M] [K] [rounds]
    if (argc < 3) {
        fprintf(stderr, "usage: %s ladder <plugin-path> [M=1024] [K=4096] [rounds=50]\n", argv[0]);
        return 2;
    }
    uint32_t M = 1024;
    uint32_t K = 4096;
    uint32_t rounds = 50;
    if (argc > 3) {
        M = (uint32_t)strtoul(argv[3], nullptr, 10);
    }
    if (argc > 4) {
        K = (uint32_t)strtoul(argv[4], nullptr, 10);
    }
    if (argc > 5) {
        rounds = (uint32_t)strtoul(argv[5], nullptr, 10);
    }

    const touka_tensor_ops_t *ops = nullptr;
    const touka_status_t st = touka_backend_load(argv[2], &ops);
    if (st != TOUKA_OK) {
        TOUKA_LOGE("plugin load failed: %s (%s)", argv[2], touka_status_str(st));
        return 1;
    }
    printf("ladder: plugin=%s M=%u K=%u rounds=%u\n", argv[2], M, K, rounds);
    return ladder_run(ops, M, K, rounds);
}
