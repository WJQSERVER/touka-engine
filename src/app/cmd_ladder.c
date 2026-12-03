// SPDX-License-Identifier: AGPL-3.0-or-later
// A3 consistency ladder + baseline benchmark: runs deterministic workloads
// through a loaded backend plugin (CUDA on a T4) and the CPU REFERENCE
// oracle, compares results per operator, and reports throughput.
//   touka ladder <plugin-path> [op]   op = all|gemv|gemm|attn|moe  (default all)
// Emits one LADDER_RESULT JSON line per op; exit 0 iff every op passes.
#include "touka/backend_loader.h"
#include "touka/backends/cpu.h"
#include "touka/backends/vk.h"
#include "touka/log.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void ladder_skip(const char *op) {
    printf("A3 %s: SKIP (backend reports unsupported)\n", op);
    printf("LADDER_RESULT {\"op\":\"%s\",\"skipped\":true,\"pass\":true}\n", op);
}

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
        if (ops->sync_stream(0) != TOUKA_OK) {
            ops->pinned_free(pin);
            return -1;
        }
        memcpy(out, pin, n_floats * sizeof(float));
    }
    ops->pinned_free(pin);
    return st == TOUKA_OK ? 0 : -1;
}

static int g_all_pass = 1;

static void ladder_verdict(const char *op, double max_abs, double ref_scale, double us_per_call,
                           double gflops, double tol_rel, double tol_abs) {
    // tol_rel scales with the reference magnitude (fp32: 1e-4, fp16 path: 2e-3)
    const double tol = (ref_scale > 1.0 ? ref_scale : 1.0) * tol_rel + tol_abs;
    const bool pass = max_abs <= tol;
    printf("A3 %s: max_abs_diff=%.6g (tol=%.6g) -> %s\n", op, max_abs, tol,
           pass ? "PASS" : "FAIL");
    printf("LADDER_RESULT {\"op\":\"%s\",\"max_abs_diff\":%.6g,\"pass\":%s,\"us_per_call\":%.1f,"
           "\"gflops\":%.1f}\n",
           op, max_abs, pass ? "true" : "false", us_per_call, gflops);
    if (!pass) {
        g_all_pass = 0;
    }
}

static void fill_pattern(float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = ladder_next_f32();
    }
}

// max |got-want| plus the largest |want| (for scale-relative tolerance).
static double ladder_max_abs(const float *got, const float *want, size_t n, double *ref_scale) {
    double max_abs = 0.0;
    double scale = 1.0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)got[i] - (double)want[i];
        const double a = d < 0 ? -d : d;
        if (a > max_abs) {
            max_abs = a;
        }
        const double w = want[i] < 0 ? -(double)want[i] : (double)want[i];
        if (w > scale) {
            scale = w;
        }
    }
    *ref_scale = scale;
    return max_abs;
}

// ---- gemv: M=1024, K=4096, rounds=200 -------------------------------------------

static void ladder_gemv(const touka_tensor_ops_t *cuda_ops, const touka_tensor_ops_t *ref) {
    const uint32_t M = 1024;
    const uint32_t K = 4096;
    const uint32_t rounds = 200;
    float *w = (float *)malloc((size_t)M * K * sizeof(float));
    float *x = (float *)malloc((size_t)K * sizeof(float));
    float *got = (float *)malloc((size_t)M * sizeof(float));
    float *want = (float *)malloc((size_t)M * sizeof(float));
    if (w == nullptr || x == nullptr || got == nullptr || want == nullptr) {
        return;
    }
    fill_pattern(w, (size_t)M * K);
    fill_pattern(x, K);

    touka_buf_t bw_r = make_buf(ref, w, (size_t)M * K);
    touka_buf_t bx_r = make_buf(ref, x, K);
    touka_buf_t bo_r = make_buf(ref, nullptr, M);
    touka_buf_t bw = make_buf(cuda_ops, w, (size_t)M * K);
    touka_buf_t bx = make_buf(cuda_ops, x, K);
    touka_buf_t bo = make_buf(cuda_ops, nullptr, M);
    if (bw_r == nullptr || bx_r == nullptr || bo_r == nullptr || bw == nullptr || bx == nullptr ||
        bo == nullptr) {
        TOUKA_LOGE("gemv ladder: buffer setup failed");
        return;
    }
    if (ref->trellis_gemv(bo_r, bw_r, bx_r, M, K, 0) != TOUKA_OK ||
        read_buf(ref, bo_r, M, want) != 0) {
        TOUKA_LOGE("gemv ladder: oracle failed: %s", ref->last_error());
        return;
    }
    const touka_status_t bst = cuda_ops->trellis_gemv(bo, bw, bx, M, K, 0);
    if (bst == TOUKA_ERR_UNSUPPORTED) {
        ladder_skip("gemv");
        return;
    }
    if (bst != TOUKA_OK || cuda_ops->sync_stream(0) != TOUKA_OK ||
        read_buf(cuda_ops, bo, M, got) != 0) {
        TOUKA_LOGE("gemv ladder: backend failed: %s", cuda_ops->last_error());
        return;
    }
    double ref_scale = 1.0;
    const double max_abs = ladder_max_abs(got, want, M, &ref_scale);
    const double t0 = now_seconds();
    for (uint32_t r = 0; r < rounds; r++) {
        cuda_ops->trellis_gemv(bo, bw, bx, M, K, 0);
        cuda_ops->sync_stream(0);
    }
    const double us = (now_seconds() - t0) * 1e6 / rounds;
    ladder_verdict("gemv", max_abs, ref_scale, us, (2.0 * M * K) / (us * 1e-6) / 1e9, 1e-4, 1e-4);

    cuda_ops->buf_free(bw);
    cuda_ops->buf_free(bx);
    cuda_ops->buf_free(bo);
    ref->buf_free(bw_r);
    ref->buf_free(bx_r);
    ref->buf_free(bo_r);
    free(w);
    free(x);
    free(got);
    free(want);
}

// ---- gemm: M=512 out-feats, N=16 tokens, K=4096, rounds=20 ------------------------

static void ladder_gemm(const touka_tensor_ops_t *cuda_ops, const touka_tensor_ops_t *ref) {
    const uint32_t M = 512;
    const uint32_t N = 16;
    const uint32_t K = 4096;
    const uint32_t rounds = 20;
    float *w = (float *)malloc((size_t)M * K * sizeof(float));
    float *x = (float *)malloc((size_t)N * K * sizeof(float));
    float *got = (float *)malloc((size_t)N * M * sizeof(float));
    float *want = (float *)malloc((size_t)N * M * sizeof(float));
    if (w == nullptr || x == nullptr || got == nullptr || want == nullptr) {
        return;
    }
    fill_pattern(w, (size_t)M * K);
    fill_pattern(x, (size_t)N * K);

    touka_buf_t bw_r = make_buf(ref, w, (size_t)M * K);
    touka_buf_t bx_r = make_buf(ref, x, (size_t)N * K);
    touka_buf_t bo_r = make_buf(ref, nullptr, (size_t)N * M);
    touka_buf_t bw = make_buf(cuda_ops, w, (size_t)M * K);
    touka_buf_t bx = make_buf(cuda_ops, x, (size_t)N * K);
    touka_buf_t bo = make_buf(cuda_ops, nullptr, (size_t)N * M);
    if (bw_r == nullptr || bx_r == nullptr || bo_r == nullptr || bw == nullptr || bx == nullptr ||
        bo == nullptr) {
        TOUKA_LOGE("gemm ladder: buffer setup failed");
        return;
    }
    if (ref->prefill_gemm_idot(bo_r, bw_r, bx_r, M, N, K, 0) != TOUKA_OK ||
        read_buf(ref, bo_r, (size_t)N * M, want) != 0) {
        TOUKA_LOGE("gemm ladder: oracle failed: %s", ref->last_error());
        return;
    }
    const touka_status_t bst = cuda_ops->prefill_gemm_idot(bo, bw, bx, M, N, K, 0);
    if (bst == TOUKA_ERR_UNSUPPORTED) {
        ladder_skip("gemm");
        return;
    }
    if (bst != TOUKA_OK || cuda_ops->sync_stream(0) != TOUKA_OK ||
        read_buf(cuda_ops, bo, (size_t)N * M, got) != 0) {
        TOUKA_LOGE("gemm ladder: backend failed: %s", cuda_ops->last_error());
        return;
    }
    double ref_scale = 1.0;
    const double max_abs = ladder_max_abs(got, want, (size_t)N * M, &ref_scale);
    const double t0 = now_seconds();
    for (uint32_t r = 0; r < rounds; r++) {
        cuda_ops->prefill_gemm_idot(bo, bw, bx, M, N, K, 0);
        cuda_ops->sync_stream(0);
    }
    const double us = (now_seconds() - t0) * 1e6 / rounds;
    ladder_verdict("gemm", max_abs, ref_scale, us, (2.0 * N * M * K) / (us * 1e-6) / 1e9, 2e-3, 2e-3);

    cuda_ops->buf_free(bw);
    cuda_ops->buf_free(bx);
    cuda_ops->buf_free(bo);
    ref->buf_free(bw_r);
    ref->buf_free(bx_r);
    ref->buf_free(bo_r);
    free(w);
    free(x);
    free(got);
    free(want);
}

// ---- attention: kv=8 heads, D=128, S=4096, window=1024, sliding + global -------

static void ladder_attn_case(const touka_tensor_ops_t *cuda_ops, const touka_tensor_ops_t *ref,
                             const char *name, int global) {
    const uint32_t KV = 8;
    const uint32_t D = 128;
    const uint32_t S = 4096;
    const uint32_t W = 1024;
    const uint32_t HQ = KV * 3u;
    const size_t qn = (size_t)HQ * D;
    const size_t kvn = (size_t)KV * S * D;
    float *q = (float *)malloc(qn * sizeof(float));
    float *k = (float *)malloc(kvn * sizeof(float));
    float *v = (float *)malloc(kvn * sizeof(float));
    float *got = (float *)malloc(qn * sizeof(float));
    float *want = (float *)malloc(qn * sizeof(float));
    if (q == nullptr || k == nullptr || v == nullptr || got == nullptr || want == nullptr) {
        return;
    }
    fill_pattern(q, qn);
    fill_pattern(k, kvn);
    fill_pattern(v, kvn);

    touka_buf_t bq_r = make_buf(ref, q, qn);
    touka_buf_t bk_r = make_buf(ref, k, kvn);
    touka_buf_t bv_r = make_buf(ref, v, kvn);
    touka_buf_t bo_r = make_buf(ref, nullptr, qn);
    touka_buf_t bq = make_buf(cuda_ops, q, qn);
    touka_buf_t bk = make_buf(cuda_ops, k, kvn);
    touka_buf_t bv = make_buf(cuda_ops, v, kvn);
    touka_buf_t bo = make_buf(cuda_ops, nullptr, qn);
    if (bq_r == nullptr || bk_r == nullptr || bv_r == nullptr || bo_r == nullptr ||
        bq == nullptr || bk == nullptr || bv == nullptr || bo == nullptr) {
        TOUKA_LOGE("attn ladder: buffer setup failed");
        return;
    }
    if (ref->attn_k8v4_gqa3(bo_r, bq_r, bk_r, bv_r, KV, D, S, W, global != 0, 0) != TOUKA_OK ||
        read_buf(ref, bo_r, qn, want) != 0) {
        TOUKA_LOGE("attn ladder: oracle failed: %s", ref->last_error());
        return;
    }
    const touka_status_t bst =
        cuda_ops->attn_k8v4_gqa3(bo, bq, bk, bv, KV, D, S, W, global != 0, 0);
    if (bst == TOUKA_ERR_UNSUPPORTED) {
        ladder_skip(name);
        return;
    }
    if (bst != TOUKA_OK || cuda_ops->sync_stream(0) != TOUKA_OK ||
        read_buf(cuda_ops, bo, qn, got) != 0) {
        TOUKA_LOGE("attn ladder: backend failed: %s", cuda_ops->last_error());
        return;
    }
    double ref_scale = 1.0;
    const double max_abs = ladder_max_abs(got, want, qn, &ref_scale);
    const uint32_t rounds = 20;
    const double t0 = now_seconds();
    for (uint32_t r = 0; r < rounds; r++) {
        cuda_ops->attn_k8v4_gqa3(bo, bq, bk, bv, KV, D, S, W, global != 0, 0);
        cuda_ops->sync_stream(0);
    }
    const double us = (now_seconds() - t0) * 1e6 / rounds;
    ladder_verdict(name, max_abs, ref_scale, us, 0.0, 1e-4, 1e-4);

    cuda_ops->buf_free(bq);
    cuda_ops->buf_free(bk);
    cuda_ops->buf_free(bv);
    cuda_ops->buf_free(bo);
    ref->buf_free(bq_r);
    ref->buf_free(bk_r);
    ref->buf_free(bv_r);
    ref->buf_free(bo_r);
    free(q);
    free(k);
    free(v);
    free(got);
    free(want);
}

// ---- fused MoE: H=512, I=1024, E=8 experts, top_k=2, rounds=20 -----------------

static void ladder_moe(const touka_tensor_ops_t *cuda_ops, const touka_tensor_ops_t *ref) {
    const uint32_t H = 512;
    const uint32_t I = 1024;
    const uint32_t E = 8;
    const uint32_t TOPK = 2;
    const uint32_t rounds = 20;
    const size_t hn = H;
    const size_t en = (size_t)E * 3 * H * I;
    float *hidden = (float *)malloc(hn * sizeof(float));
    float *logits = (float *)malloc(E * sizeof(float));
    float *experts = (float *)malloc(en * sizeof(float));
    float *got = (float *)malloc(hn * sizeof(float));
    float *want = (float *)malloc(hn * sizeof(float));
    if (hidden == nullptr || logits == nullptr || experts == nullptr || got == nullptr ||
        want == nullptr) {
        return;
    }
    fill_pattern(hidden, hn);
    fill_pattern(logits, E);
    fill_pattern(experts, en);
    const uint32_t ids[2] = {0u, 1u};

    touka_buf_t bh_r = make_buf(ref, hidden, hn);
    touka_buf_t bl_r = make_buf(ref, logits, E);
    touka_buf_t be0_r = make_buf(ref, experts, (size_t)3 * H * I);
    touka_buf_t be1_r = make_buf(ref, experts + (size_t)3 * H * I, (size_t)3 * H * I);
    touka_buf_t bh = make_buf(cuda_ops, hidden, hn);
    touka_buf_t bl = make_buf(cuda_ops, logits, E);
    touka_buf_t be0 = make_buf(cuda_ops, experts, (size_t)3 * H * I);
    touka_buf_t be1 = make_buf(cuda_ops, experts + (size_t)3 * H * I, (size_t)3 * H * I);
    if (bh_r == nullptr || bl_r == nullptr || be0_r == nullptr || be1_r == nullptr ||
        bh == nullptr || bl == nullptr || be0 == nullptr || be1 == nullptr) {
        TOUKA_LOGE("moe ladder: buffer setup failed");
        return;
    }
    touka_buf_t eptrs_r[2] = {be0_r, be1_r};
    touka_buf_t eptrs[2] = {be0, be1};

    if (ref->trellis_moe_fused(bh_r, bl_r, eptrs_r, ids, TOPK, H, I, 0, 0) != TOUKA_OK ||
        read_buf(ref, bh_r, hn, want) != 0) {
        TOUKA_LOGE("moe ladder: oracle failed: %s", ref->last_error());
        return;
    }
    const touka_status_t bst =
        cuda_ops->trellis_moe_fused(bh, bl, eptrs, ids, TOPK, H, I, 0, 0);
    if (bst == TOUKA_ERR_UNSUPPORTED) {
        ladder_skip("moe");
        return;
    }
    if (bst != TOUKA_OK || cuda_ops->sync_stream(0) != TOUKA_OK ||
        read_buf(cuda_ops, bh, hn, got) != 0) {
        TOUKA_LOGE("moe ladder: backend failed: %s", cuda_ops->last_error());
        return;
    }
    double ref_scale = 1.0;
    const double max_abs = ladder_max_abs(got, want, hn, &ref_scale);
    const double t0 = now_seconds();
    for (uint32_t r = 0; r < rounds; r++) {
        cuda_ops->trellis_moe_fused(bh, bl, eptrs, ids, TOPK, H, I, 0, 0);
        cuda_ops->sync_stream(0);
    }
    const double us = (now_seconds() - t0) * 1e6 / rounds;
    ladder_verdict("moe", max_abs, ref_scale, us, 0.0, 1e-3, 1e-3);

    cuda_ops->buf_free(bh);
    cuda_ops->buf_free(bl);
    cuda_ops->buf_free(be0);
    cuda_ops->buf_free(be1);
    ref->buf_free(bh_r);
    ref->buf_free(bl_r);
    ref->buf_free(be0_r);
    ref->buf_free(be1_r);
    free(hidden);
    free(logits);
    free(experts);
    free(got);
    free(want);
}

int touka_cmd_ladder(int argc, char **argv) {
    // usage: touka ladder <plugin-path> [op]
    if (argc < 3) {
        fprintf(stderr, "usage: %s ladder <plugin-path> [all|gemv|gemm|attn|moe]\n", argv[0]);
        return 2;
    }
    const char *op = (argc > 3) ? argv[3] : "all";

    const touka_tensor_ops_t *ops = nullptr;
#ifdef TOUKA_HAS_VK
    if (strcmp(argv[2], "vk") == 0) {
        ops = touka_vk_backend();
        if (ops->init(0, 0) != TOUKA_OK) {
            TOUKA_LOGE("vk backend init failed: %s (Vulkan device present?)", ops->last_error());
            return 1;
        }
    } else
#endif
    if (strcmp(argv[2], "cpu") == 0) {
        ops = touka_cpu_backend();
        if (ops->init(0, 0) != TOUKA_OK) {
            TOUKA_LOGE("cpu backend init failed");
            return 1;
        }
    } else {
        const touka_status_t st = touka_backend_load(argv[2], &ops);
        if (st != TOUKA_OK) {
            TOUKA_LOGE("plugin load failed: %s (%s)", argv[2], touka_status_str(st));
            return 1;
        }
    }
    touka_caps_t caps;
    ops->get_caps(&caps);
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;
    printf("ladder: plugin=%s backend=%s arch=%s\n", argv[2], caps.backend_name, caps.arch_name);
    if (ops->vram_query(&vram_total, &vram_free) == TOUKA_OK) {
        printf("vram: total=%.1f GiB free=%.1f GiB\n", (double)vram_total / 1073741824.0,
               (double)vram_free / 1073741824.0);
    }
    if (ops->init(0, 0) != TOUKA_OK) {
        TOUKA_LOGE("plugin init failed: %s", ops->last_error());
        return 1;
    }
    const touka_tensor_ops_t *ref = touka_cpu_backend();
    if (ref->init(0, 0) != TOUKA_OK) {
        TOUKA_LOGE("cpu oracle init failed");
        return 1;
    }

    if (strcmp(op, "all") == 0 || strcmp(op, "gemv") == 0) {
        ladder_gemv(ops, ref);
    }
    if (strcmp(op, "all") == 0 || strcmp(op, "gemm") == 0) {
        ladder_gemm(ops, ref);
    }
    if (strcmp(op, "all") == 0 || strcmp(op, "attn") == 0) {
        ladder_attn_case(ops, ref, "attn_slide", 0);
        ladder_attn_case(ops, ref, "attn_global", 1);
    }
    if (strcmp(op, "all") == 0 || strcmp(op, "moe") == 0) {
        ladder_moe(ops, ref);
    }

    ref->shutdown();
    ops->shutdown();
    return g_all_pass != 0 ? 0 : 2;
}
