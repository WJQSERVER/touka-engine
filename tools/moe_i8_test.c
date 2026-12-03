// SPDX-License-Identifier: AGPL-3.0-or-later
// MoE with packed int8 weights: validation + weight-traffic comparison.
//
// Builds the same experts twice (fp32 for the ABI baseline, packed int8 for the
// quantized path), runs the vtable's trellis_moe_fused on both, and compares
// each against a CPU oracle of the matching semantics:
//   fp32 path   -> exact fp32 oracle
//   int8 path   -> quantized-semantics oracle (code * per-row scale)
// Then reports the weight bytes each path moved, which is the whole point of
// the int8 path on the bandwidth-bound decode side.
//
// Usage: touka-moe-i8-test <plugin.so> [H] [I] [top_k] [E]
#define _POSIX_C_SOURCE 200809L
#include "touka/tensor_ops.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds_impl(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#define PACK_MOE_MAGIC 0x514D3854u // "TQ8M" — must match the plugin header
#define PACK_MOE_HDR_BYTES 64u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t H;
    uint32_t I;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_scale;
    uint32_t up_scale;
    uint32_t down_scale;
    uint32_t reserved[6];
} pack_moe_hdr_t;

typedef const touka_tensor_ops_t *(*plugin_entry_fn)(void);

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        fprintf(stderr, "oom (%zu)\n", n);
        exit(2);
    }
    return p;
}

static uint64_t g_rng = 0x13198a2e03707344ull;
static float rnd_unit(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (float)((int)((g_rng >> 32) & 0xFFFFu) - 32768) / 32768.0f;
}

// Build a packed int8 expert buffer; returns byte count.
static unsigned char *make_packed_expert(const float *e_f32, uint32_t H, uint32_t I,
                                        size_t *out_bytes) {
    const size_t codes = (size_t)I * H;
    const size_t scales = (size_t)I * 4u;
    const size_t hdr = PACK_MOE_HDR_BYTES;
    const size_t up_off = hdr + codes;
    const size_t dn_off = up_off + codes;
    const size_t gs_off = dn_off + codes;
    const size_t us_off = gs_off + scales;
    const size_t ds_off = us_off + scales;
    const size_t total = ds_off + (size_t)H * 4u;
    unsigned char *buf = xmalloc(total);
    memset(buf, 0, total);
    pack_moe_hdr_t *h = (pack_moe_hdr_t *)buf;
    h->magic = PACK_MOE_MAGIC;
    h->version = 1;
    h->H = H;
    h->I = I;
    h->gate_off = (uint32_t)(hdr);
    h->up_off = (uint32_t)up_off;
    h->down_off = (uint32_t)dn_off;
    h->gate_scale = (uint32_t)gs_off;
    h->up_scale = (uint32_t)us_off;
    h->down_scale = (uint32_t)ds_off;
    (void)hdr;

    int8_t *qg = (int8_t *)(buf + h->gate_off);
    int8_t *qu = (int8_t *)(buf + h->up_off);
    int8_t *qd = (int8_t *)(buf + h->down_off);
    float *sg = (float *)(buf + h->gate_scale);
    float *su = (float *)(buf + h->up_scale);
    float *sd = (float *)(buf + h->down_scale);

    // gate/up are I x H: one row per intermediate unit, so scales index 0..I-1
    // while the flat code payload runs 0..I*H-1 (using the flat index for the
    // scales array wrote 2304x past its end).
    for (uint32_t r = 0; r < I; r++) {
        float amax = 0.0f;
        for (uint32_t c = 0; c < H; c++) {
            const float a = fabsf(e_f32[(size_t)r * H + c]);
            const float b = fabsf(e_f32[codes + (size_t)r * H + c]);
            if (a > amax) amax = a;
            if (b > amax) amax = b;
        }
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        sg[r] = s;
        su[r] = s;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        for (uint32_t c = 0; c < H; c++) {
            float a = e_f32[(size_t)r * H + c] * inv;
            float b = e_f32[codes + (size_t)r * H + c] * inv;
            qg[(size_t)r * H + c] = (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(a)));
            qu[(size_t)r * H + c] = (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(b)));
        }
    }
    for (uint32_t j = 0; j < H; j++) {
        float amax = 0.0f;
        const float *w = e_f32 + 2u * codes + (size_t)j * I;
        for (uint32_t i = 0; i < I; i++) {
            const float v = fabsf(w[i]);
            if (v > amax) amax = v;
        }
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        sd[j] = s;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        for (uint32_t i = 0; i < I; i++) {
            float v = w[i] * inv;
            qd[(size_t)j * I + i] = (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(v)));
        }
    }
    *out_bytes = total;
    return buf;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [H] [I] [top_k] [E]\n", argv[0]);
        return 2;
    }
    const uint32_t H = argc > 2 ? (uint32_t)atoi(argv[2]) : 2304u;
    const uint32_t I = argc > 3 ? (uint32_t)atoi(argv[3]) : 1152u;
    const uint32_t TOPK = argc > 4 ? (uint32_t)atoi(argv[4]) : 8u;
    const uint32_t E = argc > 5 ? (uint32_t)atoi(argv[5]) : 128u;

    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 2;
    }
    void *entry_sym = dlsym(h, "touka_tensor_plugin");
    if (entry_sym == nullptr) {
        fprintf(stderr, "missing entry\n");
        return 2;
    }
    plugin_entry_fn entry = nullptr;
    memcpy(&entry, &entry_sym, sizeof(entry));
    const touka_tensor_ops_t *ops = entry();
    if (!touka_tensor_ops_valid(ops) || ops->init(0, 0) != 0) {
        fprintf(stderr, "plugin init failed\n");
        return 2;
    }

    const size_t expert_floats = (size_t)3 * H * I;
    float *hidden = xmalloc((size_t)H * 4);
    float *logits = xmalloc((size_t)E * 4);
    float *experts = xmalloc((size_t)E * expert_floats * 4);
    for (size_t i = 0; i < H; i++) hidden[i] = rnd_unit();
    for (uint32_t e = 0; e < E; e++) {
        logits[e] = rnd_unit();
        for (size_t i = 0; i < expert_floats; i++) {
            experts[(size_t)e * expert_floats + i] = rnd_unit() * 0.02f;
        }
    }
    // Expert ids must stay inside the expert count the caller asked for.
    uint32_t ids[8];
    for (uint32_t k = 0; k < TOPK; k++) {
        ids[k] = (E <= 8u) ? k : (uint32_t)((k * (E - 1u)) / (TOPK - 1u));
    }

    // ---- oracle (fp32) and oracle (quantized semantics) ----
    float *want_f32 = xmalloc((size_t)H * 4);
    float *want_i8 = xmalloc((size_t)H * 4);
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
        for (int pass = 0; pass < 2; pass++) {
            float *dst = pass == 0 ? want_f32 : want_i8;
            for (uint32_t j = 0; j < H; j++) dst[j] = 0.0f;
            for (uint32_t kk = 0; kk < TOPK; kk++) {
                const float *e = experts + (size_t)ids[kk] * expert_floats;
                const float *wg = e;
                const float *wu = e + (size_t)H * I;
                const float *wd = e + 2u * (size_t)H * I;
                float *sg = xmalloc((size_t)I * 4);
                float *su = xmalloc((size_t)I * 4);
                float *sd = xmalloc((size_t)H * 4);
                // int8 codes: symmetric per-row quantization, same as the
                // builder and the kernel (fp32 weights -> code, scale = amax/127)
                int8_t *qg = xmalloc((size_t)I * H);
                int8_t *qu = xmalloc((size_t)I * H);
                int8_t *qd = xmalloc((size_t)H * I);
                for (uint32_t row = 0; row < I; row++) {
                    float amax = 0.0f;
                    for (uint32_t t = 0; t < H; t++) {
                        const float a = fabsf(wg[(size_t)row * H + t]);
                        const float b = fabsf(wu[(size_t)row * H + t]);
                        if (a > amax) amax = a;
                        if (b > amax) amax = b;
                    }
                    sg[row] = amax > 0.0f ? amax / 127.0f : 0.0f;
                    su[row] = sg[row];
                    const float inv = sg[row] > 0.0f ? 1.0f / sg[row] : 0.0f;
                    for (uint32_t t = 0; t < H; t++) {
                        float a = wg[(size_t)row * H + t] * inv;
                        float b = wu[(size_t)row * H + t] * inv;
                        qg[(size_t)row * H + t] =
                            (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(a)));
                        qu[(size_t)row * H + t] =
                            (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(b)));
                    }
                }
                for (uint32_t j = 0; j < H; j++) {
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < I; i++) {
                        const float v = fabsf(wd[(size_t)j * I + i]);
                        if (v > amax) amax = v;
                    }
                    sd[j] = amax > 0.0f ? amax / 127.0f : 0.0f;
                    const float inv = sd[j] > 0.0f ? 1.0f / sd[j] : 0.0f;
                    for (uint32_t i = 0; i < I; i++) {
                        float v = wd[(size_t)j * I + i] * inv;
                        qd[(size_t)j * I + i] =
                            (int8_t)fminf(127.0f, fmaxf(-127.0f, rintf(v)));
                    }
                }
                for (uint32_t i = 0; i < I; i++) {
                    // int8 semantics: dot on the QUANTIZED weights, then scale
                    float g = 0.0f, u = 0.0f;
                    if (pass == 0) {
                        for (uint32_t t = 0; t < H; t++) {
                            g += wg[(size_t)i * H + t] * hidden[t];
                            u += wu[(size_t)i * H + t] * hidden[t];
                        }
                    } else {
                        for (uint32_t t = 0; t < H; t++) {
                            g += (float)qg[(size_t)i * H + t] * hidden[t];
                            u += (float)qu[(size_t)i * H + t] * hidden[t];
                        }
                        g *= sg[i];
                        u *= su[i];
                    }
                    act[i] = (g / (1.0f + expf(-g))) * u;
                }
                for (uint32_t j = 0; j < H; j++) {
                    float acc = 0.0f;
                    if (pass == 0) {
                        for (uint32_t i = 0; i < I; i++) {
                            acc += wd[(size_t)j * I + i] * act[i];
                        }
                    } else {
                        for (uint32_t i = 0; i < I; i++) {
                            acc += (float)qd[(size_t)j * I + i] * act[i];
                        }
                        acc *= sd[j];
                    }
                    dst[j] += wts[kk] * acc;
                }
                free(sg); free(su); free(sd);
                free(qg); free(qu); free(qd);
            }
        }
        free(act);
    }

    // ---- stage: fp32 experts, packed int8 experts, inputs ----
    touka_buf_t bh = ops->buf_alloc((size_t)H * 4, 0);
    touka_buf_t bl = ops->buf_alloc((size_t)E * 4, 0);
    void *pin;
    pin = ops->pinned_alloc((size_t)H * 4);
    memcpy(pin, hidden, (size_t)H * 4);
    ops->h2d_async(bh, 0, pin, (size_t)H * 4, 0);
    ops->pinned_free(pin);
    pin = ops->pinned_alloc((size_t)E * 4);
    memcpy(pin, logits, (size_t)E * 4);
    ops->h2d_async(bl, 0, pin, (size_t)E * 4, 0);
    ops->pinned_free(pin);
    ops->sync_stream(0);

    touka_buf_t *be32 = xmalloc(sizeof(touka_buf_t) * TOPK);
    touka_buf_t *be8 = xmalloc(sizeof(touka_buf_t) * TOPK);
    size_t packed_bytes_total = 0;
    for (uint32_t kk = 0; kk < TOPK; kk++) {
        be32[kk] = ops->buf_alloc(expert_floats * 4, 0);
        pin = ops->pinned_alloc(expert_floats * 4);
        memcpy(pin, experts + (size_t)ids[kk] * expert_floats, expert_floats * 4);
        ops->h2d_async(be32[kk], 0, pin, expert_floats * 4, 0);
        ops->pinned_free(pin);

        size_t pb = 0;
        unsigned char *packed =
            make_packed_expert(experts + (size_t)ids[kk] * expert_floats, H, I, &pb);
        be8[kk] = ops->buf_alloc(pb, 0);
        pin = ops->pinned_alloc(pb);
        memcpy(pin, packed, pb);
        ops->h2d_async(be8[kk], 0, pin, pb, 0);
        ops->pinned_free(pin);
        packed_bytes_total += pb;
        free(packed);
    }
    ops->sync_stream(0);

    int fails = 0;

    // ---- fp32 path ----
    double us32 = 1e30;
    for (int round = 0; round < 2; round++) {
        // reset hidden each round so both paths see the same input
        pin = ops->pinned_alloc((size_t)H * 4);
        memcpy(pin, hidden, (size_t)H * 4);
        ops->h2d_async(bh, 0, pin, (size_t)H * 4, 0);
        ops->pinned_free(pin);
        ops->sync_stream(0);
        const double t0 = now_seconds_impl();
        if (ops->trellis_moe_fused(bh, bl, be32, ids, TOPK, H, I, 0, 0) != TOUKA_OK ||
            ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "moe fp32 failed: %s\n", ops->last_error());
            return 2;
        }
        if (round == 1) {
            us32 = (now_seconds_impl() - t0) * 1e6;
            float *got = xmalloc((size_t)H * 4);
            void *pg = ops->pinned_alloc((size_t)H * 4);
            ops->d2h_async(pg, bh, 0, (size_t)H * 4, 0);
            ops->sync_stream(0);
            memcpy(got, pg, (size_t)H * 4);
            ops->pinned_free(pg);
            double max_abs = 0.0;
            for (uint32_t j = 0; j < H; j++) {
                const double d = fabs((double)got[j] - (double)want_f32[j]);
                if (d > max_abs) max_abs = d;
            }
            printf("MoE fp32   H=%u I=%u E=%u top-%u: %8.1f us  max_abs=%.3g %s\n", H, I, E,
                   TOPK, us32, max_abs, max_abs < 1e-3 ? "PASS" : "FAIL");
            if (max_abs >= 1e-3) fails++;
            free(got);
        }
    }

    // ---- int8 path ----
    {
        void *pin2 = ops->pinned_alloc((size_t)H * 4);
        memcpy(pin2, hidden, (size_t)H * 4);
        ops->h2d_async(bh, 0, pin2, (size_t)H * 4, 0);
        ops->pinned_free(pin2);
        ops->sync_stream(0);
        const double t0 = now_seconds_impl();
        if (ops->trellis_moe_fused(bh, bl, be8, ids, TOPK, H, I, 0, 0) != TOUKA_OK ||
            ops->sync_stream(0) != TOUKA_OK) {
            fprintf(stderr, "moe int8 failed: %s\n", ops->last_error());
            return 2;
        }
        const double us = (now_seconds_impl() - t0) * 1e6;
        float *got = xmalloc((size_t)H * 4);
        void *pg = ops->pinned_alloc((size_t)H * 4);
        ops->d2h_async(pg, bh, 0, (size_t)H * 4, 0);
        ops->sync_stream(0);
        memcpy(got, pg, (size_t)H * 4);
        ops->pinned_free(pg);
        double max_abs = 0.0, scale_ref = 1.0;
        for (uint32_t j = 0; j < H; j++) {
            const double d = fabs((double)got[j] - (double)want_i8[j]);
            if (d > max_abs) max_abs = d;
            if (fabs((double)want_i8[j]) > scale_ref) scale_ref = fabs((double)want_i8[j]);
        }
        const double tol = 2e-3 * scale_ref;
        printf("MoE int8   H=%u I=%u E=%u top-%u: %8.1f us  max_abs=%.3g (tol=%.3g) %s\n",
               H, I, E, TOPK, us, max_abs, tol, max_abs <= tol ? "PASS" : "FAIL");
        if (max_abs > tol) fails++;
        free(got);
    }

    // ---- traffic accounting ----
    const double fp32_bytes = (double)TOPK * expert_floats * 4.0;
    const double i8_bytes = (double)packed_bytes_total;
    printf("weight traffic per token: fp32=%.1f MB  int8=%.1f MB  (%.2fx smaller)\n",
           fp32_bytes / 1e6, i8_bytes / 1e6, fp32_bytes / i8_bytes);
    printf("implied decode ceiling (T4 ~320 GB/s): fp32=%.0f tok/s  int8=%.0f tok/s\n",
           320e9 / fp32_bytes, 320e9 / i8_bytes);

    ops->shutdown();
    dlclose(h);
    printf("MoE int8 validation: %s\n", fails == 0 ? "ALL PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}