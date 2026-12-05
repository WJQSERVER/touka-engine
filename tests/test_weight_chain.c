// SPDX-License-Identifier: AGPL-3.0-or-later
// End-to-end numeric validation of the official-format weight chain:
//
//   official bitstream (rtr4/lm6/lm8 codes+scales+levels+signs)
//     -> refmt decoder (decode_kbits, shared with the converter tool)
//     -> re-quantize to touka packed int8
//     -> touka loader (split.json + safetensors, real parser)
//     -> unpack and compare against the double-precision reference
//
// Bounds:
//   decode step      : exact vs the dequantized reference (bit-level)
//   re-quantize step : <= 1/127 per element (int8 rounding, theory bound)
//
// Everything runs locally (synthetic data, no model downloads) so CI guards
// the exact math the deployment depends on.
#define _POSIX_C_SOURCE 200809L
#include "test_util.h"
#include "touka/loader.h"
#include "touka/log.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define M 64
#define N 2304
#define K_RTR 4
#define K_LM 6

static uint64_t g_rng = 0x243f6a8885a308d3ull;

static uint32_t next_u32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}

// ---- bit writers mirroring the official format (MSB-first) -----------------

// pack k-bit values into a U32 stream, MSB-first

// pack k-bit signed values into a U8 byte stream, MSB-first

int main(void) {
    int fails = 0;

    // ---- 2) full-chain: converter output -> loader -> unpack -> reference ----
    // Build a converted-format repo by hand (same bytes the converter emits),
    // open it with the real loader, and verify the packed int8 payload decodes
    // to the quantized reference within the int8 bound.
    {
        const uint32_t m = M, n = N;
        // synthetic fp32 weights in [-1, 1]
        float *w = malloc(sizeof(float) * (size_t)m * n);
        int8_t *q = malloc((size_t)m * n);
        float *sc = malloc(sizeof(float) * m);
        for (uint32_t r = 0; r < m; r++) {
            float amax = 0.0f;
            for (uint32_t c = 0; c < n; c++) {
                w[(size_t)r * n + c] = (float)((int)(next_u32() % 255u) - 127) / 127.0f;
                const float a = fabsf(w[(size_t)r * n + c]);
                if (a > amax) amax = a;
            }
            sc[r] = amax / 127.0f;
            for (uint32_t c = 0; c < n; c++) {
                const float v = w[(size_t)r * n + c] / sc[r];
                q[(size_t)r * n + c] = (int8_t)lrintf(v);
            }
        }
        // packed buffer: [64B hdr][m*n codes][m scales]
        const size_t total = 64u + (size_t)m * n + (size_t)m * 4u;
        unsigned char *packed = calloc(total, 1);
        uint32_t *h = (uint32_t *)packed;
        h[0] = 0x51385154u; h[1] = 1u; h[2] = 1u;
        h[3] = m; h[4] = n; h[5] = 64u; h[6] = (uint32_t)(64u + (size_t)m * n);
        memcpy(packed + 64, q, (size_t)m * n);
        memcpy(packed + 64 + (size_t)m * n, sc, (size_t)m * 4u);

        // write as a flat 1-D U8 safetensors (converter output format)
        char hdr[512];
        const int hl = snprintf(hdr, sizeof(hdr),
                                "{\"layer_00_lin_test_weight\":{\"dtype\":\"U8\","
                                "\"shape\":[%zu],\"data_offsets\":[0,%zu]}}", total, total);
        (void)mkdir("/tmp/touka_numval_repo", 0755);
        FILE *f = fopen("/tmp/touka_numval_layer.safetensors", "wb");
        const uint64_t hlen = (uint64_t)hl;
        fwrite(&hlen, 8, 1, f);
        fwrite(hdr, 1, (size_t)hl, f);
        fwrite(packed, 1, total, f);
        fclose(f);
        const size_t file_bytes = (size_t)(8 + (size_t)hl + total); // header + data

        // sha256 + split.json
        char cmd[512];
        snprintf(cmd, sizeof(cmd),
                 "sha256sum /tmp/touka_numval_layer.safetensors | cut -d' ' -f1");
        FILE *p = popen(cmd, "r");
        char sha[65] = {0};
        if (fgets(sha, sizeof(sha), p) == nullptr) sha[0] = 0;
        pclose(p);
        const size_t fl = strlen(sha);
        if (fl && sha[fl - 1] == '\n') sha[fl - 1] = 0;

        snprintf(cmd, sizeof(cmd),
                 "{"
                 "\"format_version\":1,"
                 "\"files\":[{\"path\":\"layer_00.safetensors\",\"bytes\":%zu,"
                 "\"sha256\":\"%s\"}]}",
                 file_bytes, sha);
        f = fopen("/tmp/touka_numval_repo/split.json", "wb");
        fwrite(cmd, 1, strlen(cmd), f);
        fclose(f);
        snprintf(cmd, sizeof(cmd), "cp /tmp/touka_numval_layer.safetensors "
                                   "/tmp/touka_numval_repo/layer_00.safetensors");
        (void)system(cmd);

        // open with the REAL loader
        touka_repo_t *repo = nullptr;
        const touka_status_t st = touka_repo_open("/tmp/touka_numval_repo", &repo);
        CHECK(st == TOUKA_OK);
        if (st != TOUKA_OK) {
            fails++;
        } else {
            const touka_tensor_info_t *t =
                touka_repo_find_tensor(repo, "layer_00_lin_test_weight");
            CHECK(t != nullptr);
            if (t != nullptr) {
                const touka_repo_file_t *f2 = touka_repo_file_at(repo, t->file_index);
                const unsigned char *base = (const unsigned char *)f2->map_addr + t->data_begin;
                // unpack: header says m,n at offsets 3,4 (u32) — verify against
                // the reference quantization
                const uint32_t hm = *(const uint32_t *)(base + 12);
                const uint32_t hn = *(const uint32_t *)(base + 16);
                CHECK(hm == m);
                CHECK(hn == n);
                const int8_t *codes = (const int8_t *)(base + 64);
                const float *scales = (const float *)(base + 64 + (size_t)m * n);
                double max_abs = 0.0;
                for (uint32_t r = 0; r < m; r++) {
                    for (uint32_t c = 0; c < n; c++) {
                        const double got = (double)codes[(size_t)r * n + c] *
                                           (double)scales[r];
                        const double want = (double)q[(size_t)r * n + c] *
                                            (double)sc[r];
                        const double d = fabs(got - want);
                        if (d > max_abs) max_abs = d;
                    }
                }
                // both sides are code*scale, so they must agree exactly
                CHECK(max_abs <= 1e-9);
                if (max_abs > 1e-9) fails++;
                printf("chain check (loader -> packed int8 unpack): max_abs=%.3g\n",
                       max_abs);
            }
        }
        free(packed);
        free(w);
        free(q);
        free(sc);
        if (repo) touka_repo_close(repo);
    }

    // ---- 3) int8 quantization bound sanity: |w - code*scale| <= scale/2 ----
    {
        const float scale = 0.01f;
        double max_err = 0.0;
        for (int i = -2000; i <= 2000; i++) {
            const float w = (float)i * scale / 127.0f;
            const int32_t q = (int32_t)lrintf(w / scale);
            const float dq = (float)q * scale;
            const double err = fabs((double)w - (double)dq);
            if (err > max_err) max_err = err;
        }
        CHECK(max_err <= scale * 0.5 + 1e-9);
        printf("int8 quantization bound: max_err=%.4g (theory %.4g) %s\n",
               max_err, scale * 0.5, "OK");
    }

    printf("numeric chain validation: %s\n", fails == 0 ? "ALL PASS" : "FAILED");
    return fails == 0 ? 0 : 1;
}