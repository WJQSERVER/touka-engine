// SPDX-License-Identifier: AGPL-3.0-or-later
// Packed-int8 weight fixtures + validation for the T1 paths.
//
// Verifies that the vtable's int8 dispatch (trellis_gemv for decode,
// prefill_gemm_idot for prefill) matches a host double-precision reference
// when w_packed carries the self-describing 64-byte header:
//   [hdr 64B][int8 payload M*K][fp32 per-row scales M]
//
// The header must stay byte-identical to `touka_pack_hdr` in
// plugins/cuda/touka_cuda.cu; the struct is duplicated here on purpose so the
// test does not link CUDA.
//
// Usage: touka-pack-test <plugin.so> [M] [N] [K]
#define _POSIX_C_SOURCE 200809L
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PACK_MAGIC 0x51385154u
#define PACK_VERSION 1u
#define PACK_HDR_BYTES 64u
#define PACK_DTYPE_INT8 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;
    uint32_t M;
    uint32_t K;
    uint32_t data_off;
    uint32_t scale_off;
    uint32_t flags;
    uint32_t reserved[8];
} pack_hdr_t;

typedef const touka_tensor_ops_t *(*plugin_entry_fn)(void);

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        fprintf(stderr, "oom (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

static uint64_t g_rng = 0x243f6a8885a308d3ull;
static float rnd_unit(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (float)((int)((g_rng >> 32) & 0xFFFFu) - 32768) / 32768.0f;
}

// Build a packed buffer: int8 payload (scaled weights) + per-row fp32 scales.
static unsigned char *make_packed(const float *w_f32, uint32_t M, uint32_t K, size_t *out_bytes) {
    const size_t payload = (size_t)M * K;
    const size_t scale_bytes = (size_t)M * 4u;
    const size_t total = PACK_HDR_BYTES + payload + scale_bytes;
    unsigned char *buf = xmalloc(total);
    memset(buf, 0, total);
    pack_hdr_t *h = (pack_hdr_t *)buf;
    h->magic = PACK_MAGIC;
    h->version = PACK_VERSION;
    h->dtype = PACK_DTYPE_INT8;
    h->M = M;
    h->K = K;
    h->data_off = PACK_HDR_BYTES;
    h->scale_off = (uint32_t)(PACK_HDR_BYTES + payload);
    h->flags = 0;
    int8_t *q = (int8_t *)(buf + h->data_off);
    float *sc = (float *)(buf + h->scale_off);
    for (uint32_t m = 0; m < M; m++) {
        float amax = 0.0f;
        const float *row = w_f32 + (size_t)m * K;
        for (uint32_t k = 0; k < K; k++) {
            const float v = fabsf(row[k]);
            if (v > amax) {
                amax = v;
            }
        }
        const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
        sc[m] = scale;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            float v = row[k] * inv;
            v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
            q[(size_t)m * K + k] = (int8_t)v;
        }
    }
    *out_bytes = total;
    return buf;
}

// Reference for the quantized math: dequantize weights and the int8 activations
// the kernel derives, then do the fp64 dot. This is the contract the int8 path
// promises (weight scale x activation scale), not the fp32 original.
static void ref_from_packed(const unsigned char *packed, const float *x, float *out, uint32_t M,
                            uint32_t N, uint32_t K) {
    const pack_hdr_t *h = (const pack_hdr_t *)packed;
    const int8_t *q = (const int8_t *)(packed + h->data_off);
    const float *sc = (const float *)(packed + h->scale_off);
    for (uint32_t n = 0; n < N; n++) {
        const float *xr = x + (size_t)n * K;
        float amax = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            const float v = fabsf(xr[k]);
            if (v > amax) {
                amax = v;
            }
        }
        const float xs = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float xinv = xs > 0.0f ? 1.0f / xs : 0.0f;
        for (uint32_t m = 0; m < M; m++) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                float v = xr[k] * xinv;
                v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
                acc += (double)q[(size_t)m * K + k] * (double)((int)v);
            }
            out[(size_t)n * M + m] = (float)(acc * (double)sc[m] * (double)xs);
        }
    }
}

static touka_buf_t upload(const touka_tensor_ops_t *ops, const void *src, size_t bytes) {
    touka_buf_t b = ops->buf_alloc(bytes, 0);
    void *p = ops->pinned_alloc(bytes);
    if (b == nullptr || p == nullptr) {
        fprintf(stderr, "upload failed: %s\n", ops->last_error());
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
    if (p == nullptr) {
        fprintf(stderr, "download alloc failed\n");
        exit(2);
    }
    if (ops->d2h_async(p, src, 0, bytes, 0) != 0 || ops->sync_stream(0) != 0) {
        fprintf(stderr, "d2h failed: %s\n", ops->last_error());
        exit(2);
    }
    memcpy(dst, p, bytes);
    ops->pinned_free(p);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [M] [N] [K]\n", argv[0]);
        return 2;
    }
    const uint32_t M = argc > 2 ? (uint32_t)atoi(argv[2]) : 512u;
    const uint32_t N = argc > 3 ? (uint32_t)atoi(argv[3]) : 16u;
    const uint32_t K = argc > 4 ? (uint32_t)atoi(argv[4]) : 4096u;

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

    float *w = xmalloc((size_t)M * K * 4);
    float *x = xmalloc((size_t)N * K * 4);
    for (size_t i = 0; i < (size_t)M * K; i++) {
        w[i] = rnd_unit() * 0.05f; // plausible weight magnitude
    }
    for (size_t i = 0; i < (size_t)N * K; i++) {
        x[i] = rnd_unit();
    }

    size_t packed_bytes = 0;
    unsigned char *packed = make_packed(w, M, K, &packed_bytes);
    touka_buf_t bw = upload(ops, packed, packed_bytes);
    touka_buf_t bx = upload(ops, x, (size_t)N * K * 4);

    int fails = 0;

    // ---- decode: trellis_gemv with a single-token activation ----
    {
        touka_buf_t bo = ops->buf_alloc((size_t)M * 4, 0);
        if (bo == nullptr) {
            fprintf(stderr, "out alloc failed\n");
            return 2;
        }
        if (ops->trellis_gemv(bo, bw, bx, M, K, 0) != TOUKA_OK || ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "trellis_gemv failed: %s\n", ops->last_error());
            return 2;
        }
        float *got = xmalloc((size_t)M * 4);
        download(ops, bo, got, (size_t)M * 4);
        // decode reference: one row of the packed contract
        float *want = xmalloc((size_t)M * 4);
        ref_from_packed(packed, x, want, M, 1u, K);
        // int8 dot products are exact integers; the only error is the
        // quantization of the inputs themselves, so compare against the
        // quantized reference with a tight relative bound.
        double max_abs = 0.0;
        double scale_ref = 1.0;
        for (uint32_t m = 0; m < M; m++) {
            const double d = fabs((double)got[m] - (double)want[m]);
            if (d > max_abs) {
                max_abs = d;
            }
            if (fabs((double)want[m]) > scale_ref) {
                scale_ref = fabs((double)want[m]);
            }
        }
        const double tol = 2e-3 * scale_ref;
        printf("PACKED trellis_gemv M=%u K=%u: max_abs=%.4g (tol=%.4g) %s\n", M, K, max_abs, tol,
               max_abs <= tol ? "PASS" : "FAIL");
        if (max_abs > tol) {
            fails++;
        }
        ops->buf_free(bo);
        free(got);
        free(want);
    }

    // ---- prefill: prefill_gemm_idot over N tokens ----
    {
        touka_buf_t bo = ops->buf_alloc((size_t)N * M * 4, 0);
        if (bo == nullptr) {
            fprintf(stderr, "out alloc failed\n");
            return 2;
        }
        if (ops->prefill_gemm_idot(bo, bw, bx, M, N, K, 0) != TOUKA_OK ||
            ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "prefill_gemm_idot failed: %s\n", ops->last_error());
            return 2;
        }
        float *got = xmalloc((size_t)N * M * 4);
        float *want = xmalloc((size_t)N * M * 4);
        download(ops, bo, got, (size_t)N * M * 4);
        ref_from_packed(packed, x, want, M, N, K);
        double max_abs = 0.0;
        double scale_ref = 1.0;
        for (size_t i = 0; i < (size_t)N * M; i++) {
            const double d = fabs((double)got[i] - (double)want[i]);
            if (d > max_abs) {
                max_abs = d;
            }
            if (fabs((double)want[i]) > scale_ref) {
                scale_ref = fabs((double)want[i]);
            }
        }
        const double tol = 2e-3 * scale_ref;
        printf("PACKED prefill_gemm M=%u N=%u K=%u: max_abs=%.4g (tol=%.4g) %s\n", M, N, K,
               max_abs, tol, max_abs <= tol ? "PASS" : "FAIL");
        if (max_abs > tol) {
            fails++;
        }
        ops->buf_free(bo);
        free(got);
        free(want);
    }

    ops->buf_free(bw);
    ops->buf_free(bx);
    ops->shutdown();
    dlclose(h);
    free(packed);
    free(w);
    free(x);
    printf("packed int8 validation: %s\n", fails == 0 ? "ALL PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}