// SPDX-License-Identifier: AGPL-3.0-or-later
// Official-format weight decoder (R1: real repo now available).
//
// Reads the Inkling2 packed.safetensors + layer_XX_meta.json and decodes each
// linear into fp32 [m x n], then optionally re-emits it as touka's own packed
// int8 format (same 64-byte header as touka_pack_hdr) so the vtable's int8
// paths can consume real weights.
//
// Format status, derived from tensor shapes (NOT guessed):
//   lm8 / lm6 / ... : codes = m x ceil(n*k/8) bytes, k bits per element,
//                     scales = [m] fp32. CONFIRMED by shape arithmetic
//                     (e.g. lm6 m=1024 n=2304 -> 1024 x 1728 = 1769472 bytes).
//   ht1/ht2/ht3     : hash-table codebook; codes are LUT indices (4x smaller
//   rtr1..rtr4      : than direct packing) and need the codebook + hash_mult.
//                     Both are DRAFT: the exact bit-to-index mapping is not
//                     recoverable from metadata alone, so this tool reports the
//                     evidence and refuses to invent it.
//
// Usage:
//   touka-refmt selftest                              round-trip check, no files
//   touka-refmt decode <packed.safetensors> <meta.json> [--i8 <out.bin>]
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PACK_MAGIC 0x51385154u
#define PACK_HDR_BYTES 64u

typedef struct {
    char name[128];
    int fmt_id;   // 1..8 per manifest fmt_ids (0 = unknown)
    char fmt[16]; // "ht1".."ht3", "rtr1".."rtr4", "lm8", "lm6", "nvfp4"
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t g;
    uint32_t K;
    uint64_t hash_mult;
    int out_rot;
} lin_meta_t;

static void die(const char *msg) {
    fprintf(stderr, "refmt: %s\n", msg);
    exit(2);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        die("oom");
    }
    return p;
}

// ---------- tiny JSON helpers (enough for the repo's flat meta files) --------
static const char *find_key(const char *json, const char *key) {
    const size_t kl = strlen(key);
    const char *p = json;
    while ((p = strstr(p, key)) != nullptr) {
        // must be followed by a quote-delimited key or be at a field start
        const char *before = p > json ? p - 1 : p;
        if (*before == '"' && p[kl] == '"') {
            return p + kl + 1;
        }
        p += 1;
    }
    return nullptr;
}

static int json_uint_at(const char *json, const char *key, uint64_t *out) {
    const char *p = find_key(json, key);
    if (p == nullptr) {
        return 0;
    }
    while (*p && (*p == ' ' || *p == ':')) p++;
    *out = strtoull(p, nullptr, 10);
    return 1;
}

static int json_str_at(const char *json, const char *key, char *dst, size_t cap) {
    const char *p = find_key(json, key);
    if (p == nullptr) {
        return 0;
    }
    const char *colon = strchr(p, ':');
    if (colon == nullptr) {
        return 0;
    }
    const char *q = strchr(colon, '"');
    if (q == nullptr) {
        return 0;
    }
    const char *end = strchr(q + 1, '"');
    if (end == nullptr) {
        return 0;
    }
    const size_t n = (size_t)(end - q - 1);
    if (n >= cap) {
        return 0;
    }
    memcpy(dst, q + 1, n);
    dst[n] = 0;
    return 1;
}

// ---------- safetensors reader -------------------------------------------------
typedef struct {
    unsigned char *base;
    size_t bytes;
} st_file_t;

static void st_load(st_file_t *f, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (fp == nullptr) {
        die("cannot open safetensors");
    }
    fseek(fp, 0, SEEK_END);
    const long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 16) {
        fclose(fp);
        die("safetensors too small");
    }
    f->base = xmalloc((size_t)sz);
    f->bytes = (size_t)sz;
    if (fread(f->base, 1, (size_t)sz, fp) != (size_t)sz) {
        fclose(fp);
        die("short read");
    }
    fclose(fp);
}

// Returns pointer to the tensor's data and its byte length, or NULL.
static const unsigned char *st_tensor(const st_file_t *f, const char *name, size_t *len) {
    if (f->bytes < 8) {
        return nullptr;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, f->base, 8); // little-endian u64
    if (hlen == 0 || hlen + 8 > f->bytes) {
        return nullptr;
    }
    // The header is JSON; find "name": {...,"data_offsets":[a,b]}
    const char *hdr = (const char *)f->base + 8;
    // build the search key: "name"
    char pat[160];
    snprintf(pat, sizeof(pat), "\"%s\"", name);
    const char *p = strstr(hdr, pat);
    if (p == nullptr || p > hdr + hlen) {
        return nullptr;
    }
    const char *doff = strstr(p, "\"data_offsets\"");
    if (doff == nullptr) {
        return nullptr;
    }
    const char *lb = strchr(doff, '[');
    if (lb == nullptr) {
        return nullptr;
    }
    const uint64_t a = strtoull(lb + 1, nullptr, 10);
    const char *comma = strchr(lb, ',');
    if (comma == nullptr) {
        return nullptr;
    }
    const uint64_t b = strtoull(comma + 1, nullptr, 10);
    const uint64_t base = 8u + hlen;
    if (base + b > f->bytes || a > b) {
        return nullptr;
    }
    *len = (size_t)(b - a);
    return f->base + base + a;
}

// ---------- decoders -----------------------------------------------------------

// lm*: byte-packed k-bit codes, MSB-first within each byte.
static void decode_lm(const unsigned char *codes, const float *scales, uint32_t m,
                      uint32_t n, uint32_t k, float *out) {
    const uint32_t row_bytes = (n * k + 7u) / 8u;
    const uint32_t kbits = k;
    for (uint32_t r = 0; r < m; r++) {
        const unsigned char *row = codes + (size_t)r * row_bytes;
        for (uint32_t c = 0; c < n; c++) {
            // bit position of element c: c*k bits from the row start
            const uint64_t bitpos = (uint64_t)c * kbits;
            const uint32_t byte = (uint32_t)(bitpos / 8u);
            const uint32_t shift = (uint32_t)(bitpos % 8u);
            uint32_t v = (uint32_t)row[byte] >> shift;
            if (shift + kbits > 8u) {
                v |= (uint32_t)row[byte + 1u] << (8u - shift);
            }
            v &= (kbits >= 32u) ? 0xFFFFFFFFu : ((1u << kbits) - 1u);
            // signed: two's complement in k bits
            const int32_t sign = 1u << (kbits - 1u);
            int32_t sv = (int32_t)v;
            if (sv & sign) {
                sv -= (int32_t)(1u << kbits);
            }
            out[(size_t)r * n + c] = (float)sv * scales[r];
        }
    }
}

static int fmt_kbits(const char *fmt) {
    if (strncmp(fmt, "lm", 2) == 0) {
        return atoi(fmt + 2);
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s selftest\n"
                "       %s decode <packed.safetensors> <meta.json> [--i8 <out.bin>]\n",
                argv[0], argv[0]);
        return 2;
    }

    if (strcmp(argv[1], "selftest") == 0) {
        // Round-trip: encode synthetic weights with the lm8 rule, decode, compare.
        const uint32_t M = 64, N = 2304, K = 8;
        float *w = xmalloc((size_t)M * N * 4);
        const size_t row_bytes = N;
        unsigned char *codes = xmalloc((size_t)M * row_bytes);
        float *scales = xmalloc((size_t)M * 4);
        for (uint32_t r = 0; r < M; r++) {
            float amax = 0.0f;
            for (uint32_t c = 0; c < N; c++) {
                // deterministic full-range sweep: [-1, 1] with both signs hit
                w[(size_t)r * N + c] =
                    (float)(((int)(c % 255u) - 127) ^ (int)((r & 1u) ? 0x7Fu : 0u)) / 127.0f;
                const float v = fabsf(w[(size_t)r * N + c]);
                if (v > amax) amax = v;
            }
            const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
            scales[r] = s;
            const float inv = 1.0f / s;
            for (uint32_t c = 0; c < N; c++) {
                // quantize to a signed byte, then store the two's-complement
                // bit pattern that decode_lm expects (lrintf, not (int), so
                // float noise cannot truncate toward zero and lose a unit).
                const int32_t q = (int32_t)lrintf(w[(size_t)r * N + c] * inv);
                const int32_t clamped = q < -127 ? -127 : (q > 127 ? 127 : q);
                codes[(size_t)r * N + c] = (unsigned char)(clamped & 0xFF);
            }
        }
        float *got = xmalloc((size_t)M * N * 4);
        decode_lm(codes, scales, M, N, K, got);
        // The assertion is about the BIT semantics, not about quantization
        // being lossless: decode(code, scale) must reproduce code*scale exactly
        // (int8 quantization itself carries up to 1/127 of rounding error, and
        // comparing against the original fp32 weights would measure that
        // instead of the decoder). The rounded-weight error is printed for
        // information only.
        double max_abs = 0.0;
        double quant_err = 0.0;
        for (uint32_t r = 0; r < M; r++) {
            for (uint32_t c = 0; c < N; c++) {
                const int32_t q = (int32_t)(int8_t)codes[(size_t)r * N + c];
                const double expect = (double)q * (double)scales[r];
                const double d = fabs((double)got[(size_t)r * N + c] - expect);
                if (d > max_abs) max_abs = d;
                const double de = fabs((double)got[(size_t)r * N + c] -
                                       (double)w[(size_t)r * N + c]);
                if (de > quant_err) quant_err = de;
            }
        }
        printf("refmt selftest (lm8): bit_diff=%.4g (quantization err %.4g) %s\n", max_abs,
               quant_err, max_abs < 1e-6 ? "PASS" : "FAIL");
        free(w);
        free(codes);
        free(scales);
        free(got);
        return max_abs < 1e-6 ? 0 : 1;
    }

    if (strcmp(argv[1], "decode") != 0 || argc < 4) {
        fprintf(stderr, "decode needs <packed.safetensors> <meta.json>\n");
        return 2;
    }
    const char *st_path = argv[2];
    const char *meta_path = argv[3];
    const char *i8_out = nullptr;
    for (int i = 4; i < argc - 1; i++) {
        if (strcmp(argv[i], "--i8") == 0) {
            i8_out = argv[i + 1];
        }
    }

    // load meta
    FILE *mf = fopen(meta_path, "rb");
    if (mf == nullptr) {
        die("cannot open meta.json");
    }
    fseek(mf, 0, SEEK_END);
    const long msz = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    char *meta = xmalloc((size_t)msz + 1);
    if (fread(meta, 1, (size_t)msz, mf) != (size_t)msz) {
        fclose(mf);
        die("short meta read");
    }
    meta[msz] = 0;
    fclose(mf);

    st_file_t st;
    st_load(&st, st_path);

    // parse the layer's linears list
    lin_meta_t lins[64];
    uint32_t nlins = 0;
    const char *p = meta;
    while ((p = strstr(p, "\"safe\"")) != nullptr && nlins < 64u) {
        // walk back to the enclosing object start to find "fmt"
        const char *obj = p;
        // find the last '{' before p
        while (obj > meta && *obj != '{') obj--;
        lin_meta_t *L = &lins[nlins];
        memset(L, 0, sizeof(*L));
        char safe[128];
        if (json_str_at(obj, "safe", safe, sizeof(safe))) {
            snprintf(L->name, sizeof(L->name), "%s", safe);
        }
        char fmt[16];
        if (!json_str_at(obj, "fmt", fmt, sizeof(fmt))) {
            p += 6;
            continue;
        }
        snprintf(L->fmt, sizeof(L->fmt), "%s", fmt);
        uint64_t v = 0;
        json_uint_at(obj, "m", &v); L->m = (uint32_t)v;
        json_uint_at(obj, "n", &v); L->n = (uint32_t)v;
        json_uint_at(obj, "k", &v); L->k = (uint32_t)v;
        json_uint_at(obj, "g", &v); L->g = (uint32_t)v;
        json_uint_at(obj, "K", &v); L->K = (uint32_t)v;
        json_uint_at(obj, "hash_mult", &v); L->hash_mult = v;
        L->out_rot = 0;
        nlins++;
        p += 6;
    }

    if (nlins == 0) {
        die("no linears found in meta");
    }

    unsigned supported = 0, draft = 0;
    for (uint32_t i = 0; i < nlins; i++) {
        const lin_meta_t *L = &lins[i];
        const int kb = fmt_kbits(L->fmt);
        char codes_name[192], scales_name[192];
        snprintf(codes_name, sizeof(codes_name), "%s_codes", L->name);
        snprintf(scales_name, sizeof(scales_name), "%s_scales", L->name);
        size_t clen = 0, slen = 0;
        const unsigned char *codes = st_tensor(&st, codes_name, &clen);
        const unsigned char *scb = st_tensor(&st, scales_name, &slen);

        if (kb > 0) {
            const size_t expect_row = ((size_t)L->n * kb + 7u) / 8u;
            const size_t expect = (size_t)L->m * expect_row;
            if (codes == nullptr || scb == nullptr) {
                printf("  %-46s fmt=%-5s m=%-5u n=%-5u  MISSING tensors\n", L->name, L->fmt,
                       L->m, L->n);
                continue;
            }
            if (clen != expect) {
                printf("  %-46s fmt=%-5s m=%-5u n=%-5u  SIZE MISMATCH got=%zu want=%zu\n",
                       L->name, L->fmt, L->m, L->n, clen, expect);
                continue;
            }
            // decode and re-emit as packed int8 (per-row scales preserved)
            float *W = xmalloc((size_t)L->m * L->n * 4);
            decode_lm(codes, (const float *)scb, L->m, L->n, (uint32_t)kb, W);
            printf("  %-46s fmt=%-5s m=%-5u n=%-5u k=%u  DECODED ok (%zu code bytes)\n",
                   L->name, L->fmt, L->m, L->n, (uint32_t)kb, clen);
            if (i8_out != nullptr) {
                // per-row requantize to int8 (same header as touka_pack_hdr)
                const size_t codes8 = (size_t)L->m * L->n;
                const size_t total = PACK_HDR_BYTES + codes8 + (size_t)L->m * 4u;
                unsigned char *buf = xmalloc(total);
                memset(buf, 0, total);
                uint32_t *h = (uint32_t *)buf;
                h[0] = PACK_MAGIC;
                h[1] = 1u;
                h[2] = 1u;
                h[3] = L->m;
                h[4] = L->n;
                h[5] = PACK_HDR_BYTES;
                h[6] = (uint32_t)(PACK_HDR_BYTES + codes8);
                int8_t *q = (int8_t *)(buf + PACK_HDR_BYTES);
                float *sc = (float *)(buf + PACK_HDR_BYTES + codes8);
                for (uint32_t r = 0; r < L->m; r++) {
                    float amax = 0.0f;
                    const float *row = W + (size_t)r * L->n;
                    for (uint32_t c = 0; c < L->n; c++) {
                        const float v = fabsf(row[c]);
                        if (v > amax) amax = v;
                    }
                    const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
                    sc[r] = s;
                    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                    for (uint32_t c = 0; c < L->n; c++) {
                        float v = row[c] * inv;
                        v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
                        q[(size_t)r * L->n + c] = (int8_t)v;
                    }
                }
                char outn[256];
                snprintf(outn, sizeof(outn), "%s/%s.packed", i8_out, L->name);
                // i8_out is a directory prefix here
                FILE *of = fopen(outn, "wb");
                if (of == nullptr) {
                    die("cannot write packed output");
                }
                fwrite(buf, 1, total, of);
                fclose(of);
                printf("      -> wrote %s (%zu bytes)\n", outn, total);
                free(buf);
            }
            free(W);
            supported++;
            continue;
        }
        // codebook formats: report the evidence rather than guessing
        const size_t direct = (size_t)L->m * (((size_t)L->n * L->k + 7u) / 8u);
        printf("  %-46s fmt=%-5s m=%-5u n=%-5u k=%u K=%-5u g=%u hash=0x%llx out_rot=%d"
               "  DRAFT codes=%zu (direct would be %zu, %.1fx compressed)\n",
               L->name, L->fmt, L->m, L->n, L->k, L->K, L->g,
               (unsigned long long)L->hash_mult, L->out_rot,
               codes != nullptr ? clen : 0u, direct,
               codes != nullptr && direct != 0 ? (double)direct / (double)(clen ? clen : 1)
                                                : 0.0);
        draft++;
    }
    printf("refmt: %u linear(s) decoded, %u DRAFT (codebook formats)\n", supported, draft);
    free(meta);
    free(st.base);
    return 0;
}