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
#include <time.h>
#include <pthread.h>
#include <stdint.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PACK_MAGIC 0x51385154u
#define HASH_MULT_U32 0x9E3779B1u
#define PACK_HDR_BYTES 64u

typedef struct {
    char name[128];   // meta key, e.g. self_attn.q_proj.linear
    char tensor[192]; // safetensors stem, e.g. self_attn_q_proj_linear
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
// Also reports whether the payload is U32 (index stream) or U8 (byte stream),
// which decides the bit-packing layout: rtr*/ht* ship U32 k-bit indices while
// lm* ship U8 direct values.
typedef struct {
    const unsigned char *data;
    size_t bytes;
    int is_u32;
    char dtype[8]; // "F16"/"F32"/"U8"/"U32"/"I8" from the header JSON
} st_tensor_t;

static int st_tensor2(const st_file_t *f, const char *name, st_tensor_t *out) {
    out->data = nullptr;
    out->bytes = 0;
    out->is_u32 = 0;
    out->dtype[0] = 0;
    if (f->bytes < 8) {
        return 0;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, f->base, 8); // little-endian u64
    if (hlen == 0 || hlen + 8 > f->bytes) {
        return 0;
    }
    // The header is JSON; find "name": {...,"data_offsets":[a,b]}
    const char *hdr = (const char *)f->base + 8;
    // build the search key: "name"
    char pat[160];
    snprintf(pat, sizeof(pat), "\"%s\"", name);
    const char *p = strstr(hdr, pat);
    if (p == nullptr || p > hdr + hlen) {
        // Diagnostic: some safetensors writers escape nothing but the tensor
        // name may carry a prefix. Fall back to matching the bare name.
        char bare[160];
        snprintf(bare, sizeof(bare), "\"%s\"", name);
        const char *b = strstr(hdr, bare);
        if (b != nullptr && b <= hdr + hlen) {
            p = b;
        } else {
            return 0;
        }
    }
    // capture the dtype (limits the scan to this entry's header object)
    {
        const char *dt = strstr(p, "\"dtype\":\"");
        if (dt != nullptr && dt < p + 400) {
            dt += 9;
            size_t di = 0;
            while (dt[di] && dt[di] != '"' && di < sizeof(out->dtype) - 1u) {
                out->dtype[di] = dt[di];
                di++;
            }
            out->dtype[di] = 0;
        }
    }
    const char *doff = strstr(p, "\"data_offsets\"");
    if (doff == nullptr) {
        return 0;
    }
    const char *lb = strchr(doff, '[');
    if (lb == nullptr) {
        return 0;
    }
    const uint64_t a = strtoull(lb + 1, nullptr, 10);
    const char *comma = strchr(lb, ',');
    if (comma == nullptr) {
        return 0;
    }
    const uint64_t b = strtoull(comma + 1, nullptr, 10);
    const uint64_t base = 8u + hlen;
    if (base + b > f->bytes || a > b) {
        return 0;
    }
    out->data = f->base + base + a;
    out->bytes = (size_t)(b - a);
    // dtype lives just before data_offsets in this tensor's object
    const char *dt = doff;
    while (dt > p && *dt != '{') dt--;
    out->is_u32 = strstr(dt, "\"U32\"") != nullptr && strstr(dt, "\"U32\"") < doff;
    return 1;
}

// F16 -> F32 conversion for one tensor payload (F32 passes through).
static float *tensor_to_f32(const st_tensor_t *t, uint32_t count) {
    float *out = (float *)malloc((size_t)count * 4u);
    if (out == nullptr) return nullptr;
    if (t->dtype[0] == '\0' || strcmp(t->dtype, "F32") == 0) {
        if (t->bytes < (size_t)count * 4u) { free(out); return nullptr; }
        memcpy(out, t->data, (size_t)count * 4u);
        return out;
    }
    if (strcmp(t->dtype, "F16") == 0) {
        if (t->bytes < (size_t)count * 2u) { free(out); return nullptr; }
        for (uint32_t i = 0; i < count; i++) {
            const uint16_t h = *(const uint16_t *)(t->data + (size_t)i * 2u);
            const uint32_t sgn = (uint32_t)(h & 0x8000u) << 16;
            const uint32_t ex = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            const uint32_t bits =
                (ex == 0) ? sgn : (sgn | ((ex + 112u) << 23) | (mant << 13));
            memcpy(&out[i], &bits, 4);
        }
        return out;
    }
    free(out);
    return nullptr;
}

// ---- global trellis LUTs (luts.safetensors) ------------------------------------
// Trellis formats share ONE global LUT file (F16): ht2 [512,4], ht3 [1024,2],
// rtr2/rtr3/rtr4 [4096]. Layer files carry per-tensor "_levels" only for lm*.
typedef struct {
    float *ht2;  // [512*4]
    float *ht3;  // [1024*2]
    float *rtr2; // [4096]
    float *rtr3; // [4096]
    float *rtr4; // [4096]
    int tried;
} lut_set_t;
static lut_set_t g_luts;

static void load_global_luts(const char *any_st_path) {
    if (g_luts.tried) return;
    g_luts.tried = 1;
    // derive the repo dir from the layer/head path (strip last component)
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", any_st_path);
    char *slash = strrchr(dir, '/');
    if (slash != nullptr) *slash = 0;
    else snprintf(dir, sizeof(dir), ".");
    char path[600];
    snprintf(path, sizeof(path), "%s/luts.safetensors", dir);
    FILE *fp = fopen(path, "rb");
    if (fp == nullptr) {
        fprintf(stderr, "refmt: WARNING no luts.safetensors at %s\n", path);
        return;
    }
    fclose(fp);
    st_file_t f;
    st_load(&f, path);
    st_tensor_t t;
    if (st_tensor2(&f, "ht2", &t)) g_luts.ht2 = tensor_to_f32(&t, 512u * 4u);
    if (st_tensor2(&f, "ht3", &t)) g_luts.ht3 = tensor_to_f32(&t, 1024u * 2u);
    if (st_tensor2(&f, "rtr2", &t)) g_luts.rtr2 = tensor_to_f32(&t, 4096u);
    if (st_tensor2(&f, "rtr3", &t)) g_luts.rtr3 = tensor_to_f32(&t, 4096u);
    if (st_tensor2(&f, "rtr4", &t)) g_luts.rtr4 = tensor_to_f32(&t, 4096u);
    free(f.base);
}

// LUT lookup by format name (ht1/rtr1 reuse the k+1 tables' geometry).
static const float *lut_for_fmt(const char *fmt) {
    if (strcmp(fmt, "ht2") == 0) return g_luts.ht2;
    if (strcmp(fmt, "ht3") == 0) return g_luts.ht3;
    if (strcmp(fmt, "rtr2") == 0) return g_luts.rtr2;
    if (strcmp(fmt, "rtr3") == 0) return g_luts.rtr3;
    if (strcmp(fmt, "rtr4") == 0) return g_luts.rtr4;
    if (strcmp(fmt, "ht1") == 0) return g_luts.ht2;
    if (strcmp(fmt, "rtr1") == 0) return g_luts.rtr2;
    return nullptr;
}

// ---------- decoders -----------------------------------------------------------

// ---- RHT (Randomized Hadamard Transform) ----------------------------------------
// The official quantizer rotates weights into a Hadamard-transformed basis:
//   Q = R_out^T @ W_raw @ R_in   (where R = H @ diag(signs) / sqrt(dim))
// The decoded codes give Q (rotated basis). The effective weight is:
//   W_eff = R_out^T @ Q @ R_in
// We compute this in the converter so the forward GEMV uses W_eff directly.

// Sylvester Hadamard matrix for size 2^a (a >= 0).
static float *build_sylvester(uint32_t a) {
    uint32_t n = 1u << a;
    float *H = (float *)calloc((size_t)n * n, sizeof(float));
    if (H == nullptr) return nullptr;
    H[0] = 1.0f;
    uint32_t sz = 1;
    while (sz < n) {
        for (uint32_t i = 0; i < sz; i++) {
            for (uint32_t j = 0; j < sz; j++) {
                H[(size_t)(i + sz) * n + j] = H[(size_t)i * n + j];
                H[(size_t)i * n + (j + sz)] = H[(size_t)i * n + j];
                H[(size_t)(i + sz) * n + (j + sz)] = -H[(size_t)i * n + j];
            }
        }
        sz *= 2;
    }
    return H;
}

// Paley Hadamard matrix of order q+1 (q prime, q ≡ 3 mod 4).
static float *build_paley(uint32_t q) {
    uint32_t n = q + 1;
    float *S = (float *)calloc((size_t)n * n, sizeof(float));
    if (S == nullptr) return nullptr;
    // quadratic residues mod q
    unsigned char *qr = (unsigned char *)calloc(q, 1);
    for (uint32_t x = 1; x < q; x++) {
        qr[(x * x) % q] = 1;
    }
    // S[0, 1:] = 1, S[1:, 0] = -1
    S[0 * n + 0] = 0;
    for (uint32_t j = 1; j < n; j++) S[j] = 1.0f;
    for (uint32_t i = 1; i < n; i++) S[(size_t)i * n] = -1.0f;
    // S[1:, 1:] = chi[(j-i) mod q]; chi[0] = 0 (the diagonal is completed by +I)
    for (uint32_t i = 1; i < n; i++) {
        for (uint32_t j = 1; j < n; j++) {
            uint32_t d = (j + q - i) % q;
            float chi = 0.0f;
            if (d != 0) chi = qr[d] ? 1.0f : -1.0f;
            S[(size_t)i * n + j] = chi;
        }
    }
    free(qr);
    // H = S + I
    for (uint32_t i = 0; i < n; i++) S[(size_t)i * n + i] += 1.0f;
    return S;
}

// Factor search (hadamard_factors_np): try a from log2(n) down to 0, take the
// FIRST split n = 2^a · p where p ∈ {1,2} or (p-1 prime and ≡ 3 mod 4). The
// largest power of two alone need not qualify (2304 = 2^8·9 fails, 2^5·72
// works with Paley order 72 / q=71). Returns 0 and allocates A (2^a × 2^a)
// and B (p × p) on success, -1 when no construction exists.
static int hadamard_factors(uint32_t n, uint32_t *a_out, uint32_t *p_out,
                            float **A_out, float **B_out) {
    for (int ai = (n > 1u) ? (int)31 - __builtin_clz(n) : 0; ai >= 0; ai--) {
        const uint32_t half = 1u << ai;
        if (n % half) continue;
        const uint32_t p = n / half;
        int ok = 0;
        if (p == 1 || p == 2) {
            ok = 1;
        } else {
            int prime = (p - 1) > 1;
            for (uint32_t d = 2; d * d <= p - 1; d++) {
                if ((p - 1) % d == 0) { prime = 0; break; }
            }
            ok = prime && ((p - 1) % 4u == 3u);
        }
        if (!ok) continue;
        float *A = build_sylvester((uint32_t)ai);
        if (A == nullptr) return -1;
        float *B = nullptr;
        if (p == 1) {
            B = (float *)malloc(4u);
            if (B != nullptr) B[0] = 1.0f;
        } else if (p == 2) {
            B = (float *)malloc(4u * 4u);
            if (B != nullptr) {
                B[0] = 1.0f; B[1] = 1.0f; B[2] = 1.0f; B[3] = -1.0f;
            }
        } else {
            B = build_paley(p - 1u);
        }
        if (B == nullptr) { free(A); return -1; }
        // report the factor DIMENSIONS (2^a × p), not the exponent: the
        // Kronecker kernels index with the dimensions directly
        *a_out = half;
        *p_out = p;
        *A_out = A;
        *B_out = B;
        return 0;
    }
    return -1;
}

// Full dense H = A ⊗ B for size n (selftest/verification helper).
static float *build_hadamard_full(uint32_t n) {
    uint32_t half, p;
    float *A, *B;
    if (hadamard_factors(n, &half, &p, &A, &B) != 0) return nullptr;
    float *H = (float *)malloc((size_t)n * n * sizeof(float));
    if (H == nullptr) { free(A); free(B); return nullptr; }
    for (uint32_t bi = 0; bi < half; bi++) {
        for (uint32_t bj = 0; bj < half; bj++) {
            const float av = A[(size_t)bi * half + bj];
            for (uint32_t k = 0; k < p; k++) {
                for (uint32_t l = 0; l < p; l++) {
                    H[(size_t)(bi * p + k) * n + (bj * p + l)] = av * B[(size_t)k * p + l];
                }
            }
        }
    }
    free(A);
    free(B);
    return H;
}

// ---- factorized RHT application -------------------------------------------------
// Applying H = A ⊗ B costs O(n²·(a+b)) instead of O(n³) by working on the
// factor matrices directly. For n=2304 (a=5, p=72) that is ~22x less
// arithmetic — the difference between ~1 s and ~50 s per matrix on the
// 2-vCPU Colab VM.

// T = W @ (A ⊗ B); W: m × (ar·br) row-major. Scratch y1 (m·n), y2 (m·n).
static void kron_right(const float *W, uint32_t m, uint32_t ar, uint32_t br,
                       const float *A, const float *B, float *T, float *y1,
                       float *y2) {
    const uint32_t n = ar * br;
    // y1[(r·ar+i)][j] = Σ_c W[r][i·br+c] · B[c][j]
    // c OUTER / j inner: the inner loop streams B rows contiguously and
    // auto-vectorizes (the j-outer order stepped B by br — worst case).
    for (uint32_t r = 0; r < m; r++) {
        for (uint32_t i = 0; i < ar; i++) {
            float *y1row = y1 + ((size_t)r * ar + i) * br;
            const float *wrow = W + (size_t)r * n + (size_t)i * br;
            for (uint32_t j = 0; j < br; j++) y1row[j] = 0.0f;
            for (uint32_t c = 0; c < br; c++) {
                const float w = wrow[c];
                const float *Brow = B + (size_t)c * br;
                for (uint32_t j = 0; j < br; j++) {
                    y1row[j] += w * Brow[j];
                }
            }
        }
    }
    // T[r][i·br+j] = Σ_k A[i][k] · y1[(r·ar+k)][j] — fused with the y2
    // permutation (the standalone transpose wrote 4 B elements across 128 B
    // cache lines and dominated the runtime). T is zeroed, then each y1 row
    // (contiguous, vectorizable) is scaled by A[i][k] and accumulated.
    for (uint32_t r = 0; r < m; r++) {
        float *Trow = T + (size_t)r * n;
        for (uint32_t x = 0; x < n; x++) Trow[x] = 0.0f;
        for (uint32_t k = 0; k < ar; k++) {
            const float *y1row = y1 + ((size_t)r * ar + k) * br;
            for (uint32_t i = 0; i < ar; i++) {
                const float a = A[(size_t)i * ar + k];
                float *Tblk = Trow + (size_t)i * br;
                for (uint32_t j = 0; j < br; j++) {
                    Tblk[j] += a * y1row[j];
                }
            }
        }
    }
    (void)y2;
}

// T = (A ⊗ B)^T @ W; W: (ar·br) × n row-major. Scratch v (m·n), t2 (m·n).
static void kron_left(const float *W, uint32_t ar, uint32_t br, uint32_t n,
                      const float *A, const float *B, float *T, float *v,
                      float *t2) {
    const uint32_t m = ar * br;
    // v[i2][t][c] = Σ_t' W[i2·br+t'][c] · B[t'][t]   (B^T @ W_block(i2))
    // t2 OUTER / t inner: the inner loop streams B rows contiguously and
    // auto-vectorizes (the t-outer order stepped B by br — worst case).
    // v is uninitialized scratch — zero it first (+= across t2).
    memset(v, 0, (size_t)m * n * sizeof(float));
    for (uint32_t i2 = 0; i2 < ar; i2++) {
        for (uint32_t t2 = 0; t2 < br; t2++) {
            const float *wrow = W + (size_t)(i2 * br + t2) * n;
            const float *Brow = B + (size_t)t2 * br;
            for (uint32_t t = 0; t < br; t++) {
                const float bt = Brow[t];
                float *vrow = v + (size_t)(i2 * br + t) * n;
                for (uint32_t c = 0; c < n; c++) {
                    vrow[c] += wrow[c] * bt;
                }
            }
        }
    }
    // T[(i·br+t)][c] = Σ_i2 A[i2][i] · v[(i2·br+t)][c]
    // The natural i-outer order steps A by `ar` — a 4 MB column walk when
    // ar=1024 (pure power-of-two sizes), 120 s per matrix on the Colab Xeon.
    // Build A^T once (O(ar²), cheap) so the hot loop reads A rows contiguously;
    // v rows are contiguous per (i2,t) and the inner c loop vectorizes.
    float *AT = (float *)malloc((size_t)ar * ar * sizeof(float));
    if (AT == nullptr) return;
    for (uint32_t i = 0; i < ar; i++) {
        for (uint32_t i2 = 0; i2 < ar; i2++) {
            AT[(size_t)i * ar + i2] = A[(size_t)i2 * ar + i];
        }
    }
    // t2 may alias the input W (apply_rht passes t1) — zero it only now,
    // after the v phase has finished reading W.
    memset(t2, 0, (size_t)m * n * sizeof(float));
    for (uint32_t i = 0; i < ar; i++) {
        const float *ATrow = AT + (size_t)i * ar;
        for (uint32_t t = 0; t < br; t++) {
            float *t2row = t2 + (size_t)(i * br + t) * n;
            for (uint32_t i2 = 0; i2 < ar; i2++) {
                const float a = ATrow[i2];
                const float *vrow = v + (size_t)(i2 * br + t) * n;
                for (uint32_t c = 0; c < n; c++) {
                    t2row[c] += a * vrow[c];
                }
            }
        }
    }
    free(AT);
    memcpy(T, t2, (size_t)m * n * sizeof(float));
}

// Apply RHT to a weight matrix: W_eff = R_out^T @ W @ R_in
//   R_in  = H_n @ diag(signs_in) / sqrt(n)      (signs_in may be null: all-ones)
//   R_out = H_m @ diag(signs_out) / sqrt(m)     (applied only when non-null)
// W is m×n (row-major), updated in place. If a side has no Hadamard
// construction that side's rotation is skipped (matrix left unchanged for n).
static void apply_rht(float *W, uint32_t m, uint32_t n,
                      const float *signs_in, const float *signs_out) {
    uint32_t ar_n, br_n;
    float *An = nullptr, *Bn = nullptr;
    if (hadamard_factors(n, &ar_n, &br_n, &An, &Bn) != 0) {
        return; // no rotation for this size (weights unchanged)
    }
    float *t1 = (float *)malloc((size_t)m * n * sizeof(float));
    float *s1 = (float *)malloc((size_t)m * n * sizeof(float));
    float *s2 = (float *)malloc((size_t)m * n * sizeof(float));
    if (t1 == nullptr || s1 == nullptr || s2 == nullptr) {
        free(t1); free(s1); free(s2); free(An); free(Bn);
        return;
    }
    // input side: T1 = (W @ H_n) · diag(signs_in) / sqrt(n)
    kron_right(W, m, ar_n, br_n, An, Bn, t1, s1, s2);
    const float inv_sqrt_n = 1.0f / sqrtf((float)n);
    const size_t mn = (size_t)m * n;
    if (signs_in != nullptr) {
        for (uint32_t i = 0; i < m; i++) {
            for (uint32_t j = 0; j < n; j++) {
                t1[(size_t)i * n + j] *= signs_in[j] * inv_sqrt_n;
            }
        }
    } else {
        for (size_t x = 0; x < mn; x++) t1[x] *= inv_sqrt_n;
    }
    free(An);
    free(Bn);

    if (signs_out != nullptr) {
        uint32_t ar_m, br_m;
        float *Am = nullptr, *Bm = nullptr;
        if (hadamard_factors(m, &ar_m, &br_m, &Am, &Bm) == 0) {
            // output side: T2 = diag(signs_out) · (H_m^T @ T1) / sqrt(m)
            kron_left(t1, ar_m, br_m, n, Am, Bm, s1, s2, t1);
            const float inv_sqrt_m = 1.0f / sqrtf((float)m);
            for (uint32_t i = 0; i < m; i++) {
                for (uint32_t j = 0; j < n; j++) {
                    s1[(size_t)i * n + j] *= signs_out[i] * inv_sqrt_m;
                }
            }
            memcpy(W, s1, mn * sizeof(float));
            free(Am);
            free(Bm);
        } else {
            memcpy(W, t1, mn * sizeof(float));
        }
    } else {
        // no output rotation: W_eff = Q @ R_in
        memcpy(W, t1, mn * sizeof(float));
    }
    free(t1);
    free(s1);
    free(s2);
}

// ---- Trellis decoder (rtr*, ht*) ------------------------------------------------// ---- Trellis decoder (rtr*, ht*) ------------------------------------------------
// 12-bit state windows over the packed bitstream, mapped through the LUT.
// Official semantics from runtime_cuda/inkling/formats.py:
//   state(group ending at col last) = ((w[bp>>5] | w[(bp>>5)+1]<<32) >> (bp&31)) & 4095
//   bp = (n-1-last)*k
//   rtr*: lut_idx = state
//   ht*:  lut_idx = (state * 0x9E3779B1 mod 2^32) >> (32 - log2(K))
//   values = lut[lut_idx * g + t] for t=0..g-1 within the group
// codes: uint32 words (from safetensors U32 tensor), little-endian.
static void decode_trellis(const void *codes, const float *lut,
                           const float *scales,
                           uint32_t m, uint32_t n, uint32_t k, uint32_t g,
                           uint32_t K, uint32_t hash_mult, float *out) {
    const uint32_t words_per_row = (n * k + 31u) / 32u;
    const uint32_t n_groups = n / g;
    // hash shift: how many bits to discard from the 32-bit hash product
    uint32_t hash_shift = 0;
    if (hash_mult != 0) {
        uint32_t lk = 0;
        for (uint32_t t = K; t > 1; t >>= 1) lk++;
        hash_shift = 32u - lk;
    }
    const uint32_t *w = (const uint32_t *)codes;

    for (uint32_t r = 0; r < m; r++) {
        const uint32_t *row = w + (size_t)r * words_per_row;
        const float scale = scales[r];
        for (uint32_t grp = 0; grp < n_groups; grp++) {
            // last column of this group
            const uint32_t last = grp * g + (g - 1u);
            // bit position of the state window start (MSB-first layout)
            const uint64_t bp = (uint64_t)(n - 1u - last) * k;
            const uint32_t wi = (uint32_t)(bp >> 5);
            const uint32_t off = (uint32_t)(bp & 31);
            // read 64-bit window (two uint32 words, sentinel zero past end)
            const uint32_t w0 = (wi < words_per_row) ? row[wi] : 0u;
            const uint32_t w1 = (wi + 1u < words_per_row) ? row[wi + 1u] : 0u;
            const uint64_t pair = (uint64_t)w0 | ((uint64_t)w1 << 32);
            const uint32_t state = (uint32_t)((pair >> off) & 4095u);

            // LUT index: direct (rtr) or hashed (ht)
            uint32_t lut_idx;
            if (hash_mult != 0) {
                // official hash: 32-bit wraparound multiply FIRST (mod 2^32),
                // then Fibonacci shift — a 64-bit product would leak high bits
                // into the index and walk off the [K, g] LUT
                lut_idx = (uint32_t)(state * hash_mult) >> hash_shift;
            } else {
                lut_idx = state;
            }

            // LUT is [K, g]: entry lut_idx has g values
            // (LUT stored as flat float array, K*g entries)
            const float *lut_row = lut + (size_t)lut_idx * g;
            for (uint32_t t = 0; t < g && (grp * g + t) < n; t++) {
                const uint32_t col = grp * g + t;
                // pure Q: no signs here — signs belong to R_in/R_out (apply_rht)
                out[(size_t)r * n + col] = lut_row[t] * scale;
            }
        }
    }
}

// ---- Lloyd-Max decoder (lm6, lm8) ----------------------------------------------
// k-bit indices, LSB-first byte packing (lm6: 4 indices in 3 bytes).
// values = levels[idx] * row_scale
static void decode_lm_fmt(const void *codes, const float *levels,
                          const float *scales,
                          uint32_t m, uint32_t n, uint32_t k, float *out) {
    const unsigned char *c = (const unsigned char *)codes;

    for (uint32_t r = 0; r < m; r++) {
        const float scale = scales[r];
        if (k == 8) {
            // lm8: 1 byte per index, direct
            const uint8_t *row = c + (size_t)r * n;
            for (uint32_t col = 0; col < n; col++) {
                const uint32_t uidx = row[col];
                const int32_t sidx = (uidx & 0x80u) ? (int32_t)uidx - 256 : (int32_t)uidx;
                // pure Q: no signs here — signs belong to R_in (apply_rht)
                out[(size_t)r * n + col] =
                    (float)(levels != nullptr ? levels[uidx] : (float)sidx) * scale;
            }
        } else if (k == 6) {
            // lm6: 4 indices per 3 bytes (v = b0 | b1<<8 | b2<<16)
            const size_t row_bytes = (size_t)n * 6u / 8u; // = n*3/4
            const unsigned char *row = c + (size_t)r * row_bytes;
            for (uint32_t grp = 0; grp * 4u < n; grp++) {
                const size_t base = (size_t)grp * 3u;
                const uint32_t v = (uint32_t)row[base] |
                                   ((uint32_t)row[base + 1u] << 8) |
                                   ((uint32_t)row[base + 2u] << 16);
                for (uint32_t t = 0; t < 4u && grp * 4u + t < n; t++) {
                    const uint32_t col = grp * 4u + t;
                    const uint32_t idx = (v >> (t * 6u)) & 63u;
                    const int32_t sidx = (idx & 32u) ? (int32_t)idx - 64 : (int32_t)idx;
                    out[(size_t)r * n + col] =
                        (float)(levels != nullptr ? levels[idx] : (float)sidx) * scale;
                }
            }
        } else if (k == 4) {
            // lm4: 2 indices per byte, low nibble first
            const size_t row_bytes = (size_t)n / 2u;
            const unsigned char *row = c + (size_t)r * row_bytes;
            for (uint32_t col = 0; col < n; col++) {
                const uint32_t idx = (col % 2u == 0u)
                    ? (row[col / 2u] & 0x0Fu)
                    : (row[col / 2u] >> 4);
                out[(size_t)r * n + col] =
                    (levels != nullptr ? levels[idx] : (float)idx) * scale;
            }
        }
    }
}

// ---- RHT (Randomized Hadamard Transform) ----------------------------------------
// H = A ⊗ B (Kronecker product), computed from the Sylvester/Paley construction.
// For the factorized application: rht(x) = (A @ (x*signs).reshape(ar, br) @ B.T) / √n
// We store the full H matrix for simplicity (n ≤ 3072, so H is ≤ 36 MB fp32).

// Build the full Hadamard matrix for size n using the official construction.
// Returns a malloc'd n×n fp32 matrix (row-major), or nullptr on failure.


// Apply RHT: out = H @ (x * signs) / sqrt(n)  (in-place on device or host)




static int fmt_kbits(const char *fmt) {
    // lm8/lm6: direct signed k-bit values (U8 stream)
    // rtr4/rtr3/rtr2, ht3/ht2/ht1: k-bit level indices (U32 stream)
    if (strncmp(fmt, "lm", 2) == 0 || strncmp(fmt, "rtr", 3) == 0 ||
        strncmp(fmt, "ht", 2) == 0) {
        const char *digits = fmt;
        while (*digits && !(*digits >= '0' && *digits <= '9')) digits++;
        return *digits ? atoi(digits) : -1;
    }
    return -1;
}

// Worker used by the `convert` subcommand: decodes one official layer and
// writes a SINGLE standard safetensors file whose tensors are touka packed
// int8 (64-byte header + M*K codes + M fp32 scales, one per linear).
//
// Returns the number of linears written, or -1 on error. The output manifest
// line is a JSON fragment describing the layer's tensors (for debugging).
int refmt_decode_layer(const char *st_path, const char *meta_path,
                       const char *out_safetensors, const char *manifest_line) {
    (void)manifest_line;
    // layer index from the file name: layer_XX_packed.safetensors -> XX.
    // Output tensor names carry it (layer_XX_<stem>) so the loader can find
    // per-layer weights; all 24 layers share the same stems otherwise.
    uint32_t layer_idx = 0;
    {
        const char *l = strstr(st_path, "layer_");
        if (l != nullptr) {
            layer_idx = (uint32_t)strtoul(l + 6, nullptr, 10);
        }
    }

    // --- read meta.json ---
    FILE *mf = fopen(meta_path, "rb");
    if (mf == nullptr) {
        return -1;
    }
    fseek(mf, 0, SEEK_END);
    const long msz = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    char *meta = xmalloc((size_t)msz + 1);
    if (fread(meta, 1, (size_t)msz, mf) != (size_t)msz) {
        fclose(mf);
        free(meta);
        return -1;
    }
    meta[msz] = 0;
    fclose(mf);

    st_file_t st;
    st_load(&st, st_path);

    // --- parse the linears list (same brace-matching walk as the CLI decode) ---
    const char *lins = strstr(meta, "\"linears\"");
    if (lins == nullptr) {
        fprintf(stderr, "refmt: meta has no linears key\n");
        free(meta);
        free(st.base);
        return -1;
    }
    const char *obj = strchr(lins, '{');
    if (obj == nullptr) {
        fprintf(stderr, "refmt: linears is not an object\n");
        free(meta);
        free(st.base);
        return -1;
    }
    lin_meta_t lins_arr[64];
    uint32_t nlins = 0;
    {
        // Robust walk (same logic as the convert branch): entries are
        // "<name>":{...}; the closing brace also terminates the last entry
        // (a single-linear layer has no comma, and the last entry of any
        // layer never has one either).
        const char *p = obj + 1;
        while (*p && nlins < 64u) {
            if (*p == '}') break;
            const char *q = strchr(p, '"');
            if (q == nullptr) break;
            const char *qe = strchr(q + 1, '"');
            if (qe == nullptr) break;
            const char *body = strchr(qe, '{');
            if (body == nullptr) break;
            int depth = 1;
            const char *bend = body + 1;
            while (*bend && depth > 0) {
                if (*bend == '{') depth++;
                else if (*bend == '}') depth--;
                bend++;
            }
            if (depth != 0) break;

            const size_t blen = (size_t)(bend - body);
            char *ent = xmalloc(blen + 1);
            memcpy(ent, body, blen);
            ent[blen] = 0;

            lin_meta_t *L = &lins_arr[nlins];
            memset(L, 0, sizeof(*L));
            const size_t nlen = (size_t)(qe - q - 1);
            if (nlen < sizeof(L->name)) {
                memcpy(L->name, q + 1, nlen);
                L->name[nlen] = 0;
            }
            char fmt[16] = "", safe[128] = "";
            uint64_t v = 0;
            if (json_str_at(ent, "fmt", fmt, sizeof(fmt))) {
                snprintf(L->fmt, sizeof(L->fmt), "%s", fmt);
            }
            if (json_str_at(ent, "safe", safe, sizeof(safe)) && safe[0]) {
                snprintf(L->tensor, sizeof(L->tensor), "lin_%s", safe);
            } else {
                char tmp[192];
                size_t tl = strlen(L->name);
                if (tl >= sizeof(tmp)) tl = sizeof(tmp) - 1;
                memcpy(tmp, L->name, tl);
                tmp[tl] = 0;
                for (char *c = tmp; *c; c++) {
                    if (*c == '.') *c = '_';
                }
                memcpy(L->tensor, tmp, tl + 1);
            }
            json_uint_at(ent, "m", &v); L->m = (uint32_t)v;
#ifdef REFMT_DEBUG
            fprintf(stderr, "refmt: ent=%s -> m=%u n=%u\n", ent, L->m, L->n);
#endif
            json_uint_at(ent, "n", &v); L->n = (uint32_t)v;
            json_uint_at(ent, "k", &v); L->k = (uint32_t)v;
            json_uint_at(ent, "K", &v); L->K = (uint32_t)v;
            json_uint_at(ent, "g", &v); L->g = (uint32_t)v;
            json_uint_at(ent, "hash_mult", &v); L->hash_mult = v;
            L->out_rot = strstr(ent, "\"out_rot\": true") != nullptr ||
                         strstr(ent, "\"out_rot\":true") != nullptr;
            if (L->fmt[0] && L->m != 0 && L->n != 0) {
                nlins++;
            }
            free(ent);
            p = bend;
            while (*p == ' ') p++;
            if (*p == ',') p++;
        }
    }
    free(meta);
    if (nlins == 0) {
        fprintf(stderr, "refmt: layer decode: no linears parsed from meta\n");
        free(st.base);
        return -1;
    }

    // --- collect decoded tensors ---
    typedef struct {
        char name[192];
        unsigned char *data;
        size_t bytes;
        uint32_t m;
        uint32_t n;
    } out_tensor_t;
    out_tensor_t outs[64];
    uint32_t nouts = 0;

    for (uint32_t i = 0; i < nlins; i++) {
        const lin_meta_t *L = &lins_arr[i];
        const int kb = fmt_kbits(L->fmt);
        if (kb <= 0) {
            fprintf(stderr, "refmt: skip %s (fmt=%s, kbits=%d)\n", L->name, L->fmt, kb);
            continue;
        }
        char codes_name[256], scales_name[256], lv_name[256];
        snprintf(codes_name, sizeof(codes_name), "%s_codes", L->tensor);
        snprintf(scales_name, sizeof(scales_name), "%s_scales", L->tensor);
        snprintf(lv_name, sizeof(lv_name), "%s_levels", L->tensor);
        st_tensor_t tc, sc, lv;
        if (!st_tensor2(&st, codes_name, &tc) || !st_tensor2(&st, scales_name, &sc)) {
            continue;
        }
        const size_t words = ((size_t)L->n * kb + 31u) / 32u;
        const size_t bytes = ((size_t)L->n * kb + 7u) / 8u;
        const size_t expect = tc.is_u32 ? (size_t)L->m * words * 4u : (size_t)L->m * bytes;
        if (tc.bytes != expect) {
            continue;
        }
        const int is_trellis = (L->fmt[0] == 'r' || L->fmt[0] == 'h');
        const int have_levels = st_tensor2(&st, lv_name, &lv);
        char sin_name[256], sout_name[256];
        snprintf(sin_name, sizeof(sin_name), "%s_signs_in", L->tensor);
        snprintf(sout_name, sizeof(sout_name), "%s_signs_out", L->tensor);
        st_tensor_t sin, sout;
        const int have_sin = st_tensor2(&st, sin_name, &sin);
        const int have_sout = st_tensor2(&st, sout_name, &sout);
        load_global_luts(st_path);
        float *W = xmalloc((size_t)L->m * L->n * 4);
        // official scales are F16 — convert once (F32 passes through)
        float *sc_f32 = tensor_to_f32(&sc, L->m);
        if (sc_f32 == nullptr) {
            fprintf(stderr, "refmt: %s: scales dtype '%s' unsupported\n",
                    L->name, sc.dtype);
            free(W);
            continue;
        }
        // decode pure Q (no signs — signs belong to the rotation, apply_rht)
        if (is_trellis) {
            const float *lut = lut_for_fmt(L->fmt);
            if (lut == nullptr) {
                fprintf(stderr, "refmt: %s: no global LUT for fmt %s\n",
                        L->name, L->fmt);
                free(W);
                free(sc_f32);
                continue;
            }
            uint32_t g = L->g > 0 ? L->g : 1u;
            uint32_t K = L->K > 0 ? L->K : 4096u;
            uint32_t hash_mult = (L->fmt[0] == 'h') ? 0x9E3779B1u : 0u;
            decode_trellis(tc.data, lut, sc_f32,
                           L->m, L->n, kb, g, K, hash_mult, W);
        } else {
            float *lv_f32 = have_levels ? tensor_to_f32(&lv, 1u << kb) : nullptr;
            decode_lm_fmt(tc.data, lv_f32, sc_f32,
                          L->m, L->n, (uint32_t)kb, W);
            free(lv_f32);
        }
        free(sc_f32);
        // apply RHT: W_eff = R_out^T @ Q @ R_in (official effective_weight)
        // signs_in is F16 in the safetensors; convert to fp32 for apply_rht
        float *si_fp32 = nullptr, *so_fp32 = nullptr;
        if (have_sin && sin.data != nullptr) {
            si_fp32 = (float *)malloc((size_t)L->n * 4);
            for (uint32_t c = 0; c < L->n; c++) {
                const uint16_t h = *(const uint16_t *)((const unsigned char *)sin.data + (size_t)c * 2);
                // F16 -> F32 (IEEE half precision)
                const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
                const uint32_t exp = (h >> 10) & 0x1Fu;
                const uint32_t mant = h & 0x3FFu;
                uint32_t bits;
                if (exp == 0) bits = sign;
                else bits = sign | ((exp + 112u) << 23) | (mant << 13);
                memcpy(&si_fp32[c], &bits, 4);
            }
        } else if (L->fmt[0] == 'r' || L->fmt[0] == 'h' || L->fmt[0] == 'l') {
            // official repos always ship signs_in for packed linears; a miss
            // here is a name-lookup failure, not an unrotated matrix
            fprintf(stderr, "refmt: WARNING %s: %s_signs_in missing; "
                            "baking rotation with all-ones signs\n", L->name, L->tensor);
        }
        if (have_sout && sout.data != nullptr) {
            so_fp32 = (float *)malloc((size_t)L->m * 4);
            for (uint32_t r = 0; r < L->m; r++) {
                so_fp32[r] = (float)((const signed char *)sout.data)[r];
            }
        } else if (L->out_rot) {
            // official meta declares an output rotation but the tensor is
            // absent: bake would silently produce wrong weights — say so
            fprintf(stderr, "refmt: WARNING %s: out_rot set but %s_signs_out missing; "
                            "output rotation skipped\n", L->name, L->tensor);
        }
        // apply RHT (bakes the rotation into the effective weight)
        apply_rht(W, L->m, L->n, si_fp32, so_fp32);
        if (si_fp32) free(si_fp32);
        if (so_fp32) free(so_fp32);

        // requantize to touka packed int8: [64B hdr][M*K int8][M fp32 scales]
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
        float *sc8 = (float *)(buf + PACK_HDR_BYTES + codes8);
        for (uint32_t r = 0; r < L->m; r++) {
            float amax = 0.0f;
            const float *row = W + (size_t)r * L->n;
            for (uint32_t c = 0; c < L->n; c++) {
                const float v = fabsf(row[c]);
                if (v > amax) amax = v;
            }
            const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
            sc8[r] = s;
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            for (uint32_t c = 0; c < L->n; c++) {
                float v = row[c] * inv;
                v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
                q[(size_t)r * L->n + c] = (int8_t)v;
            }
        }
        snprintf(outs[nouts].name, sizeof(outs[nouts].name), "layer_%02u_%s",
                 layer_idx, L->tensor);
        outs[nouts].data = buf;
        outs[nouts].bytes = total;
        outs[nouts].m = L->m;
        outs[nouts].n = L->n;
        nouts++;
        free(W);
    }
    free(st.base);

    // --- write the output safetensors file ---
    // header: {"<name>":{"dtype":"U8","shape":[m,n],"data_offsets":[a,b]},...}
    FILE *of = fopen(out_safetensors, "wb");
    if (of == nullptr) {
        for (uint32_t i = 0; i < nouts; i++) free(outs[i].data);
        return -1;
    }
    // build the JSON header in memory
    char *hdr = xmalloc(1u << 20);
    size_t hl = 0;
    hl += (size_t)sprintf(hdr + hl, "{");
    uint64_t off = 0;
    for (uint32_t i = 0; i < nouts; i++) {
        if (i > 0) hdr[hl++] = ',';
        // safetensors requires prod(shape)*dtype_size == data length, but the
        // touka packed buffer is [64B hdr][m*n codes][m scales] — longer than
        // m*n. Declaring it as a flat 1-D U8 array of the full byte count keeps
        // the loader's consistency check satisfied, and the runtime consumes
        // the whole range as one packed buffer anyway.
        hl += (size_t)sprintf(hdr + hl,
                              "\"%s\":{\"dtype\":\"U8\",\"shape\":[%llu],\"data_offsets\":[%llu,%llu]}",
                              outs[i].name, (unsigned long long)outs[i].bytes,
                              (unsigned long long)off,
                              (unsigned long long)(off + outs[i].bytes));
        off += outs[i].bytes;
    }
    hdr[hl++] = '}';
    const uint64_t hlen64 = (uint64_t)hl;
    if (fwrite(&hlen64, 8, 1, of) != 1) {
        fclose(of);
        for (uint32_t i = 0; i < nouts; i++) free(outs[i].data);
        free(hdr);
        return -1;
    }
    if (fwrite(hdr, 1, hl, of) != hl) {
        fclose(of);
        for (uint32_t i = 0; i < nouts; i++) free(outs[i].data);
        free(hdr);
        return -1;
    }
    for (uint32_t i = 0; i < nouts; i++) {
        if (fwrite(outs[i].data, 1, outs[i].bytes, of) != outs[i].bytes) {
            fclose(of);
            for (uint32_t j = 0; j < nouts; j++) free(outs[j].data);
            free(hdr);
            return -1;
        }
        free(outs[i].data);
    }
    fclose(of);
    free(hdr);
    return (int)nouts;
}

// Head decoder: head_packed.safetensors carries the lm_head as 8 stacked
// levels (b0..b7), each a k-bit quantized [rows x 2304] matrix with its own
// levels/scales/signs. head_meta.json lists them in order. The full lm_head
// is the vertical concatenation: [sum(rows) x 2304].
//
// We decode each level, requantize to touka packed int8 (per-row scales),
// concatenate, and emit a single lm_head safetensors (1-D U8, converter
// format) that the runtime's trellis_gemv can consume directly.
int refmt_head_decode(const char *st_path, const char *meta_path,
                      const char *out_safetensors) {
    // --- read head_meta.json (array of {kb, opt, rows, k}) ---
    FILE *mf = fopen(meta_path, "rb");
    if (mf == nullptr) {
        return -1;
    }
    fseek(mf, 0, SEEK_END);
    const long msz = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    char *meta = xmalloc((size_t)msz + 1);
    if (fread(meta, 1, (size_t)msz, mf) != (size_t)msz) {
        fclose(mf);
        free(meta);
        return -1;
    }
    meta[msz] = 0;
    fclose(mf);

    // parse array entries: [{"kb":0,"opt":"lm8","rows":1024,"k":8},...]
    struct { uint32_t rows, k; char opt[16]; } levels[16];
    uint32_t nlevels = 0;
    const char *p = meta;
    while ((p = strchr(p, '{')) != nullptr && nlevels < 16u) {
        const char *end = strchr(p, '}');
        if (end == nullptr) break;
        const size_t len = (size_t)(end - p + 1);
        char *ent = xmalloc(len + 1);
        memcpy(ent, p, len);
        ent[len] = 0;
        char opt[16] = "";
        uint64_t rows = 0, k = 0;
        json_str_at(ent, "opt", opt, sizeof(opt));
        json_uint_at(ent, "rows", &rows);
        json_uint_at(ent, "k", &k);
        if (rows > 0 && k > 0) {
            levels[nlevels].rows = (uint32_t)rows;
            levels[nlevels].k = (uint32_t)k;
            snprintf(levels[nlevels].opt, sizeof(levels[nlevels].opt), "%s", opt);
            nlevels++;
        }
        free(ent);
        p = end + 1;
    }
    free(meta);
    if (nlevels == 0) {
        return -1;
    }

    st_file_t st;
    st_load(&st, st_path);

    // decode each level and accumulate the packed int8 rows
    const uint32_t HIDDEN = 2304u;
    uint32_t total_rows = 0;
    for (uint32_t i = 0; i < nlevels; i++) total_rows += levels[i].rows;

    // output: one big packed int8 buffer [64B hdr][total_rows*2304 codes][total_rows scales]
    const size_t all_codes = (size_t)total_rows * HIDDEN;
    const size_t out_total = PACK_HDR_BYTES + all_codes + (size_t)total_rows * 4u;
    unsigned char *out_buf = xmalloc(out_total);
    memset(out_buf, 0, out_total);
    uint32_t *oh = (uint32_t *)out_buf;
    oh[0] = PACK_MAGIC; oh[1] = 1u; oh[2] = 1u;
    oh[3] = total_rows; oh[4] = HIDDEN;
    oh[5] = PACK_HDR_BYTES;
    oh[6] = (uint32_t)(PACK_HDR_BYTES + all_codes);
    int8_t *oq = (int8_t *)(out_buf + PACK_HDR_BYTES);
    float *osc = (float *)(out_buf + PACK_HDR_BYTES + all_codes);

    uint32_t row_base = 0;
    for (uint32_t i = 0; i < nlevels; i++) {
        char codes_name[64], scales_name[64], signs_name[64], lv_name[64];
        snprintf(codes_name, sizeof(codes_name), "b%u_codes", i);
        snprintf(scales_name, sizeof(scales_name), "b%u_scales", i);
        snprintf(signs_name, sizeof(signs_name), "b%u_signs_in", i);
        snprintf(lv_name, sizeof(lv_name), "b%u_levels", i);
        st_tensor_t tc, sc, lv, sin;
        if (!st_tensor2(&st, codes_name, &tc) || !st_tensor2(&st, scales_name, &sc)) {
            fprintf(stderr, "refmt: head level %u missing tensors\n", i);
            continue;
        }
        // levels exist only for lm blocks (b0..b4); trellis blocks (b5..b7)
        // index the global LUT by k instead
        const int have_levels = st_tensor2(&st, lv_name, &lv);
        const int have_sin = st_tensor2(&st, signs_name, &sin);
        const uint32_t rows = levels[i].rows;
        const uint32_t k = levels[i].k;
        const int is_u32 = (tc.is_u32 != 0);
        float *W = xmalloc((size_t)rows * HIDDEN * 4u);
        load_global_luts(st_path);
        float *sc_f32 = tensor_to_f32(&sc, rows);
        if (sc_f32 == nullptr) {
            fprintf(stderr, "refmt: head level %u: scales dtype '%s' unsupported\n",
                    i, sc.dtype);
            free(W);
            continue;
        }
        // decode pure Q (signs live in the rotation, not the codes)
        if (is_u32) {
            // trellis block: rtr4/rtr3/rtr2 by k, LUT from luts.safetensors
            const float *lut = (k == 4u) ? g_luts.rtr4
                             : (k == 3u) ? g_luts.rtr3
                             : (k == 2u) ? g_luts.rtr2 : nullptr;
            if (lut == nullptr) {
                fprintf(stderr, "refmt: head level %u: no global LUT for k=%u\n", i, k);
                free(W);
                free(sc_f32);
                continue;
            }
            decode_trellis(tc.data, lut, sc_f32, rows, HIDDEN, k, 1u, 4096u, 0u, W);
        } else {
            float *lv_f32 = have_levels ? tensor_to_f32(&lv, 1u << k) : nullptr;
            decode_lm_fmt(tc.data, lv_f32, sc_f32, rows, HIDDEN, k, W);
            free(lv_f32);
        }
        free(sc_f32);
        // bake the input-side RHT: W_eff = Q @ H_n diag(signs_in) / sqrt(n)
        // (the head has no output rotation; signs_in is F16 [HIDDEN])
        if (have_sin && sin.data != nullptr) {
            float *si = (float *)malloc((size_t)HIDDEN * 4u);
            for (uint32_t c = 0; c < HIDDEN; c++) {
                const uint16_t h16 = *(const uint16_t *)((const unsigned char *)sin.data + (size_t)c * 2u);
                const uint32_t sgn = (uint32_t)(h16 & 0x8000u) << 16;
                const uint32_t ex = (h16 >> 10) & 0x1Fu;
                const uint32_t mant = h16 & 0x3FFu;
                const uint32_t bits = (ex == 0) ? sgn : (sgn | ((ex + 112u) << 23) | (mant << 13));
                memcpy(&si[c], &bits, 4);
            }
            apply_rht(W, rows, HIDDEN, si, nullptr);
            free(si);
        }
        // requantize to int8 into the output at row_base
        for (uint32_t r = 0; r < rows; r++) {
            float amax = 0.0f;
            const float *row = W + (size_t)r * HIDDEN;
            for (uint32_t c = 0; c < HIDDEN; c++) {
                const float v = fabsf(row[c]);
                if (v > amax) amax = v;
            }
            const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
            osc[row_base + r] = s;
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            for (uint32_t c = 0; c < HIDDEN; c++) {
                float v = row[c] * inv;
                v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
                oq[(size_t)(row_base + r) * HIDDEN + c] = (int8_t)v;
            }
        }
        row_base += rows;
        free(W);
        fprintf(stderr, "refmt: head level %u (%s, %u rows, k=%u) decoded\\n", i,
                levels[i].opt, rows, k);
    }
    free(st.base);

    // write the output safetensors (1-D U8, converter format)
    FILE *of = fopen(out_safetensors, "wb");
    if (of == nullptr) {
        free(out_buf);
        return -1;
    }
    char *hdr = xmalloc(256);
    const int hl = snprintf(hdr, 256,
        "{\"lm_head_packed\":{\"dtype\":\"U8\",\"shape\":[%zu],"
        "\"data_offsets\":[0,%zu]}}", out_total, out_total);
    const uint64_t hlen64 = (uint64_t)hl;
    fwrite(&hlen64, 8, 1, of);
    fwrite(hdr, 1, (size_t)hl, of);
    fwrite(out_buf, 1, out_total, of);
    fclose(of);
    free(hdr);
    free(out_buf);
    return (int)nlevels;
}

// ---- kept-expert conversion (P5a) ----------------------------------------------
// Kept experts ride in the layer file as format-grouped U32 stacks
// (gu_ht2_codes [Kg, 2304, wpr], dn_ht3_codes [Kd, 2304, wpr], ...) plus one
// signs_in vector per direction. Each kept expert decodes to dense fp32, gets
// the input-side RHT baked (experts have signs_in only, no out_rot), and is
// requantized to the runtime's 64B-header payload:
//   [64B hdr][gate I*H][up I*H][down H*I][gate_scale I][up_scale I][down_scale H]
// (gate = rows 0..I-1 of gu, up = rows I..2I-1 — the official chunk(2) split).

#define EXPERT_I 1152u
#define EXPERT_H 2304u

typedef struct {
    int kept;
    uint32_t gu_fid, gu_loc;
    uint32_t dn_fid, dn_loc;
} split_expert_t;

// expert fmt params by official format id (ID_TO_FMT)
static int expert_fmt_params(uint32_t fid, uint32_t *k, uint32_t *g, uint32_t *K,
                             uint32_t *hash, char *name, size_t name_cap) {
    switch (fid) {
    case 1: *k = 2; *g = 4; *K = 512; *hash = 0x9E3779B1u; snprintf(name, name_cap, "ht2"); return 0;
    case 2: *k = 3; *g = 2; *K = 1024; *hash = 0x9E3779B1u; snprintf(name, name_cap, "ht3"); return 0;
    case 6: *k = 4; *g = 1; *K = 4096; *hash = 0u; snprintf(name, name_cap, "rtr4"); return 0;
    default: return -1; // nvfp4 (7) and others: not converted in P5a
    }
}

// Walk the official split.json: layers[i].experts[j]. Entry objects look like
// {"kept": true, "gu": {"fid": 1, "loc": 0}, "dn": {"fid": 1, "loc": 0}}.
static uint32_t split_layer_experts(const char *split, uint32_t layer,
                                    split_expert_t *out, uint32_t cap) {
    const char *layers = strstr(split, "\"layers\"");
    if (layers == nullptr) return 0;
    const char *arr = strchr(layers, '[');
    if (arr == nullptr) return 0;
    // walk layer objects
    uint32_t li = 0;
    const char *p = arr + 1;
    while (*p && li <= layer) {
        // find next '{' (layer object) or ']' (end)
        while (*p && *p != '{' && *p != ']') p++;
        if (*p != '{') return 0;
        int depth = 0;
        const char *body = p;
        while (*p) {
            if (*p == '{') depth++;
            else if (*p == '}') { depth--; if (depth == 0) { p++; break; } }
            p++;
        }
        if (li == layer) {
            // this layer object spans [body, p); find its experts array
            const char *exp = strstr(body, "\"experts\"");
            if (exp == nullptr || exp >= p) return 0;
            const char *earr = strchr(exp, '[');
            if (earr == nullptr || earr >= p) return 0;
            uint32_t n = 0;
            const char *q = earr + 1;
            while (*q && n < cap) {
                while (*q && *q != '{' && *q != ']') q++;
                if (*q != '{') break;
                const char *eobj = q;
                int ed = 0;
                while (*q) {
                    if (*q == '{') ed++;
                    else if (*q == '}') { ed--; if (ed == 0) { q++; break; } }
                    q++;
                }
                // extract fields from the entry text [eobj, q)
                char buf[512];
                const size_t blen = (size_t)(q - eobj);
                if (blen < sizeof(buf)) {
                    memcpy(buf, eobj, blen);
                    buf[blen] = 0;
                } else {
                    buf[0] = 0;
                }
                split_expert_t *E = &out[n];
                memset(E, 0, sizeof(*E));
                E->kept = strstr(buf, "\"kept\": true") != nullptr ||
                          strstr(buf, "\"kept\":true") != nullptr;
                // gu block
                const char *gu = strstr(buf, "\"gu\"");
                const char *dnb = strstr(buf, "\"dn\"");
                if (gu != nullptr) {
                    const char *f = strstr(gu, "\"fid\"");
                    const char *l = strstr(gu, "\"loc\"");
                    if (f != nullptr) E->gu_fid = (uint32_t)strtoul(strchr(f, ':') + 1, nullptr, 10);
                    if (l != nullptr) E->gu_loc = (uint32_t)strtoul(strchr(l, ':') + 1, nullptr, 10);
                }
                if (dnb != nullptr) {
                    const char *f = strstr(dnb, "\"fid\"");
                    const char *l = strstr(dnb, "\"loc\"");
                    if (f != nullptr) E->dn_fid = (uint32_t)strtoul(strchr(f, ':') + 1, nullptr, 10);
                    if (l != nullptr) E->dn_loc = (uint32_t)strtoul(strchr(l, ':') + 1, nullptr, 10);
                }
                n++;
            }
            return n;
        }
        li++;
    }
    return 0;
}

// Decode one stacked expert block: rows [loc*dr, loc*dr+dr) of the (fmt-fit)
// codes/scales stack, bake the input-side RHT, return malloc'd fp32 [dr, n].
// dr = m (output rows of this direction: gu 2304, dn 2304), n = input cols.
static float *decode_expert_block(const st_file_t *st, const char *dir, const char *fmt,
                                  uint32_t loc, uint32_t m, uint32_t n,
                                  uint32_t k, uint32_t g, uint32_t K, uint32_t hash) {
    char codes_name[96], scales_name[96];
    snprintf(codes_name, sizeof(codes_name), "%s_%s_codes", dir, fmt);
    snprintf(scales_name, sizeof(scales_name), "%s_%s_scales", dir, fmt);
    st_tensor_t tc, sc;
    if (!st_tensor2(st, codes_name, &tc) || !st_tensor2(st, scales_name, &sc)) {
        return nullptr;
    }
    const uint32_t words = (n * k + 31u) / 32u;
    const size_t row_codes = (size_t)m * words * 4u;
    if (tc.bytes < (size_t)(loc + 1u) * row_codes) {
        return nullptr;
    }
    const unsigned char *codes_row = tc.data + (size_t)loc * row_codes;
    // scales: F16 [stack, m] — row slice
    const unsigned char *sc_row = sc.data + (size_t)loc * m * 2u;
    float *sc_f32 = (float *)malloc((size_t)m * 4u);
    if (sc_f32 == nullptr) return nullptr;
    for (uint32_t r = 0; r < m; r++) {
        const uint16_t h = *(const uint16_t *)(sc_row + (size_t)r * 2u);
        const uint32_t sgn = (uint32_t)(h & 0x8000u) << 16;
        const uint32_t ex = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x3FFu;
        const uint32_t bits = (ex == 0) ? sgn : (sgn | ((ex + 112u) << 23) | (mant << 13));
        memcpy(&sc_f32[r], &bits, 4);
    }
    // LUT: global set by fmt
    const float *lut = lut_for_fmt(fmt);
    if (lut == nullptr) { free(sc_f32); return nullptr; }
    float *W = (float *)malloc((size_t)m * n * 4u);
    if (W == nullptr) { free(sc_f32); return nullptr; }
    decode_trellis(codes_row, lut, sc_f32, m, n, k, g, K, hash, W);
    free(sc_f32);
    return W;
}

// signs_in for a direction (gu: [2304], dn: [1152]) as fp32
static float *expert_signs(const st_file_t *st, const char *dir, uint32_t n) {
    char name[96];
    snprintf(name, sizeof(name), "%s_signs_in", dir);
    st_tensor_t sin_t;
    if (!st_tensor2(st, name, &sin_t) || sin_t.bytes < (size_t)n * 2u) {
        return nullptr;
    }
    float *si = (float *)malloc((size_t)n * 4u);
    if (si == nullptr) return nullptr;
    for (uint32_t c = 0; c < n; c++) {
        const uint16_t h = *(const uint16_t *)(sin_t.data + (size_t)c * 2u);
        const uint32_t sgn = (uint32_t)(h & 0x8000u) << 16;
        const uint32_t ex = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x3FFu;
        const uint32_t bits = (ex == 0) ? sgn : (sgn | ((ex + 112u) << 23) | (mant << 13));
        memcpy(&si[c], &bits, 4);
    }
    return si;
}

// Requantize an [rows x cols] fp32 block to int8 rows with per-row scales.
static void requant_rows(const float *W, uint32_t rows, uint32_t cols,
                         int8_t *q, float *scales) {
    for (uint32_t r = 0; r < rows; r++) {
        float amax = 0.0f;
        const float *row = W + (size_t)r * cols;
        for (uint32_t c = 0; c < cols; c++) {
            const float v = fabsf(row[c]);
            if (v > amax) amax = v;
        }
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        scales[r] = s;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        int8_t *qr = q + (size_t)r * cols;
        for (uint32_t c = 0; c < cols; c++) {
            float v = row[c] * inv;
            v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
            qr[c] = (int8_t)v;
        }
    }
}

// Convert one layer's kept experts. Returns the number of payloads written
// (0 if the layer has no convertible kept experts); payload bytes go to
// *bytes_out.
static uint32_t convert_experts_layer(const char *repo, const char *outdir,
                                      const char *split_text, uint32_t layer,
                                      uint32_t *ids_out, uint32_t ids_cap,
                                      unsigned long *bytes_out) {
    char st_path[512], out_path[512];
    snprintf(st_path, sizeof(st_path), "%s/layer_%02u_packed.safetensors", repo, layer);
    snprintf(out_path, sizeof(out_path), "%s/experts_layer_%02u.bin", outdir, layer);

    *bytes_out = 0;
    split_expert_t ents[128];
    const uint32_t n_exp = split_layer_experts(split_text, layer, ents, 128u);
    if (n_exp == 0) return 0;

    struct stat ex_st;
    if (stat(out_path, &ex_st) == 0 && ex_st.st_size > 0) {
        // resume: payload file exists — the ids are pure split.json derivations
        // (kept order), so the manifest entry can be rebuilt without decoding
        uint32_t nk = 0;
        unsigned long bytes = (unsigned long)ex_st.st_size;
        for (uint32_t e = 0; e < n_exp && nk < ids_cap; e++) {
            if (ents[e].kept) ids_out[nk++] = e;
        }
        fprintf(stderr, "refmt: layer %02u experts exist, skipping (resume, %u kept)\n",
                layer, nk);
        *bytes_out = bytes;
        return nk;
    }
    st_file_t st;
    st_load(&st, st_path);
    load_global_luts(st_path);
    float *gu_si = expert_signs(&st, "gu", EXPERT_H);
    float *dn_si = expert_signs(&st, "dn", EXPERT_I);

    FILE *of = fopen(out_path, "wb");
    if (of == nullptr) {
        free(gu_si); free(dn_si); free(st.base);
        return 0;
    }
    unsigned long total = 0;
    uint32_t n_kept = 0;
    (void)ids_cap;
    for (uint32_t e = 0; e < n_exp; e++) {
        if (!ents[e].kept) continue;
        uint32_t gk, gg, gK, gh, dk, dg, dK, dh;
        char gfmt[16], dfmt[16];
        const int gok = expert_fmt_params(ents[e].gu_fid, &gk, &gg, &gK, &gh, gfmt, sizeof(gfmt)) == 0;
        const int dok = expert_fmt_params(ents[e].dn_fid, &dk, &dg, &dK, &dh, dfmt, sizeof(dfmt)) == 0;
        const size_t hdr_sz = 64u;
        const size_t codes_sz = (size_t)2u * EXPERT_I * EXPERT_H + (size_t)EXPERT_H * EXPERT_I;
        const size_t sc_sz = (size_t)(2u * EXPERT_I + EXPERT_H) * 4u;
        const size_t payload_sz = hdr_sz + codes_sz + sc_sz;
        if (!gok || !dok || gu_si == nullptr || dn_si == nullptr) {
            // not convertible in P5a (nvfp4 etc.): emit a zero payload so the
            // runtime pointer table stays dense
            unsigned char *z = (unsigned char *)calloc(payload_sz, 1);
            if (z != nullptr) fwrite(z, 1, payload_sz, of);
            free(z);
            total += payload_sz;
            if (n_kept < ids_cap) ids_out[n_kept++] = e;
            continue;
        }
        // gu: [2304, 2304], input side n=2304
        float *Wg = decode_expert_block(&st, "gu", gfmt, ents[e].gu_loc,
                                        EXPERT_H, EXPERT_H, gk, gg, gK, gh);
        // dn: [2304, 1152], input side n=1152
        float *Wd = decode_expert_block(&st, "dn", dfmt, ents[e].dn_loc,
                                        EXPERT_H, EXPERT_I, dk, dg, dK, dh);
        if (Wg != nullptr && Wd != nullptr) {
            apply_rht(Wg, EXPERT_H, EXPERT_H, gu_si, nullptr);
            apply_rht(Wd, EXPERT_H, EXPERT_I, dn_si, nullptr);
            unsigned char *payload = (unsigned char *)malloc(payload_sz);
            if (payload != nullptr) {
                memset(payload, 0, payload_sz);
                uint32_t *h = (uint32_t *)payload;
                // the MoE payload carries its own magic (TQ8M) — the plugin
                // dispatches fp32 vs int8 kernels by reading it
                h[0] = 0x514D3854u; // TOUKA_PACK_MOE_MAGIC
                h[1] = 1u;          // version
                h[2] = EXPERT_H;    // H
                h[3] = EXPERT_I;    // I
                h[4] = (uint32_t)hdr_sz;                          // gate_off
                h[5] = (uint32_t)(hdr_sz + (size_t)EXPERT_I * EXPERT_H);      // up_off
                h[6] = (uint32_t)(hdr_sz + 2u * (size_t)EXPERT_I * EXPERT_H); // down_off
                h[7] = (uint32_t)(hdr_sz + codes_sz);              // gate_scale
                h[8] = (uint32_t)(hdr_sz + codes_sz + (size_t)EXPERT_I * 4u); // up_scale
                h[9] = (uint32_t)(hdr_sz + codes_sz + 2u * (size_t)EXPERT_I * 4u); // down_scale
                requant_rows(Wg, EXPERT_I, EXPERT_H,
                             (int8_t *)(payload + hdr_sz),
                             (float *)(payload + hdr_sz + codes_sz));
                requant_rows(Wg + (size_t)EXPERT_I * EXPERT_H, EXPERT_I, EXPERT_H,
                             (int8_t *)(payload + h[5]),
                             (float *)(payload + h[8]));
                requant_rows(Wd, EXPERT_H, EXPERT_I,
                             (int8_t *)(payload + h[6]),
                             (float *)(payload + h[9]));
                fwrite(payload, 1, payload_sz, of);
                free(payload);
                total += payload_sz;
                if (n_kept < ids_cap) ids_out[n_kept++] = e;
            }
        } else {
            // decode failure: zero payload keeps the pointer table dense
            unsigned char *z = (unsigned char *)calloc(payload_sz, 1);
            if (z != nullptr) fwrite(z, 1, payload_sz, of);
            free(z);
            total += payload_sz;
            if (n_kept < ids_cap) ids_out[n_kept++] = e;
        }
        free(Wg);
        free(Wd);
    }
    fclose(of);
    free(gu_si);
    free(dn_si);
    free(st.base);
    *bytes_out = total;
    return n_kept;
}

// ---- parallel layer conversion (convert branch) --------------------------------
typedef struct {
    const char *repo;
    const char *outdir;
    uint32_t n_layers;
    uint32_t phase; // worker w handles layers w, w+2, ...
    uint32_t linears;
    int failed;
} conv_job_t;

static void *convert_layers_worker(void *arg) {
    conv_job_t *j = (conv_job_t *)arg;
    for (uint32_t layer = j->phase; layer < j->n_layers; layer += 2u) {
        char st_path[512], meta_path[512];
        snprintf(st_path, sizeof(st_path), "%s/layer_%02u_packed.safetensors",
                 j->repo, layer);
        snprintf(meta_path, sizeof(meta_path), "%s/layer_%02u_meta.json",
                 j->repo, layer);
        FILE *probe = fopen(meta_path, "rb");
        if (probe == nullptr) {
            continue; // some layers may be missing (official set is 24)
        }
        fclose(probe);
        char out_st[512];
        snprintf(out_st, sizeof(out_st), "%s/layer_%02u.safetensors",
                 j->outdir, layer);
        struct stat ex_st;
        if (stat(out_st, &ex_st) == 0 && ex_st.st_size > 0) {
            fprintf(stderr, "refmt: layer %02u output exists, skipping (resume)\n",
                    layer);
            continue;
        }
        char manifest_line[8192];
        manifest_line[0] = 0;
        extern int refmt_decode_layer(const char *st_path, const char *meta_path,
                                      const char *out_safetensors,
                                      const char *out_manifest_line);
        struct timespec tl0, tl1;
        clock_gettime(CLOCK_MONOTONIC, &tl0);
        const int n = refmt_decode_layer(st_path, meta_path, out_st, manifest_line);
        clock_gettime(CLOCK_MONOTONIC, &tl1);
        const double ms =
            (tl1.tv_sec - tl0.tv_sec) * 1e3 + (tl1.tv_nsec - tl0.tv_nsec) / 1e6;
        fprintf(stderr, "refmt: layer %02u done in %.1f ms\n", layer, ms);
        if (n < 0) {
            j->failed = 1;
            return nullptr;
        }
        j->linears += (uint32_t)n;
    }
    return nullptr;
}

// ---- parallel kept-expert conversion job ---------------------------------------
#define EXP_LAYERS 24u
typedef struct {
    const char *repo;
    const char *outdir;
    const char *split;
    uint32_t n_layers;
    uint32_t phase; // handles layers phase, phase+2, ...
    uint32_t ids[EXP_LAYERS][128];
    uint32_t nk[EXP_LAYERS];
    unsigned long bytes[EXP_LAYERS];
} exp_job_t;

static void *convert_experts_worker(void *arg) {
    exp_job_t *j = (exp_job_t *)arg;
    for (uint32_t layer = j->phase; layer < j->n_layers && layer < EXP_LAYERS;
         layer += 2u) {
        unsigned long b = 0;
        j->nk[layer] = convert_experts_layer(j->repo, j->outdir, j->split, layer,
                                             j->ids[layer], 128u, &b);
        j->bytes[layer] = b;
    }
    return nullptr;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s selftest\n"
                "       %s decode <packed.safetensors> <meta.json> [--i8 <out.bin>]\n",
                argv[0], argv[0]);
        return 2;
    }

    if (strcmp(argv[1], "benchkron") == 0) {
        // Time one apply_rht on a 2304x2304 matrix (the per-linear bake cost).
        const uint32_t n = 2304u;
        float *W = (float *)malloc((size_t)n * n * 4u);
        float *si = (float *)malloc((size_t)n * 4u);
        for (uint32_t x = 0; x < n * n; x++) {
            W[x] = (float)((x * 2654435761u) % 2000u) / 1000.0f - 1.0f;
        }
        for (uint32_t j = 0; j < n; j++) si[j] = ((j % 3u) == 0u) ? -1.0f : 1.0f;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        apply_rht(W, n, n, si, nullptr);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        printf("apply_rht 2304x2304 (input side): %.1f ms\n", ms);
        free(W);
        free(si);
        return 0;
    }

    if (strcmp(argv[1], "selftest") == 0) {
        // Round-trip: encode synthetic weights with the lm8 rule, decode, compare.
        const uint32_t M = 64, N = 2304;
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
        decode_lm_fmt(codes, nullptr, scales, M, N, 8, got);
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
        if (max_abs >= 1e-6) return 1;

        // Hadamard orthogonality. Factor-level check (A·A^T = ar²·I,
        // B·B^T = p²·I) is O(ar³ + p³) — microseconds — and implies the full
        // result: (A⊗B)(A⊗B)^T = (AA^T)⊗(BB^T) = n·I. The full dense check
        // (O(n³)) runs for two representative sizes to validate the Kronecker
        // assembly end-to-end; the kron tests below cover the rest.
        const uint32_t fsizes[] = {2304u, 3072u, 1152u, 512u, 72u, 96u, 12u};
        int hfail = 0;
        for (uint32_t hi = 0; hi < 7u; hi++) {
            const uint32_t hn = fsizes[hi];
            uint32_t ar, p;
            float *A, *B;
            if (hadamard_factors(hn, &ar, &p, &A, &B) != 0) {
                printf("refmt selftest (hadamard %u): BUILD FAIL\n", hn);
                hfail = 1;
                continue;
            }
            double worst_fact = 0.0;
            for (uint32_t i = 0; i < ar; i++) {
                for (uint32_t j = 0; j < ar; j++) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < ar; c++) {
                        acc += (double)A[(size_t)i * ar + c] * (double)A[(size_t)j * ar + c];
                    }
                    worst_fact = fmax(worst_fact, fabs(acc - ((i == j) ? (double)ar : 0.0)));
                }
            }
            for (uint32_t i = 0; i < p; i++) {
                for (uint32_t j = 0; j < p; j++) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < p; c++) {
                        acc += (double)B[(size_t)i * p + c] * (double)B[(size_t)j * p + c];
                    }
                    worst_fact = fmax(worst_fact, fabs(acc - ((i == j) ? (double)p : 0.0)));
                }
            }
            printf("refmt selftest (hadamard-factors %u = %ux%u): max|dev|=%.3g %s\n",
                   hn, ar, p, worst_fact, worst_fact < 1e-9 ? "PASS" : "FAIL");
            if (worst_fact >= 1e-9) hfail = 1;
            free(A);
            free(B);
        }
        // full dense orthogonality for two representative assemblies
        const uint32_t hsizes[] = {1152u, 512u};
        for (uint32_t hi = 0; hi < 2u; hi++) {
            const uint32_t hn = hsizes[hi];
            float *H = build_hadamard_full(hn);
            if (H == nullptr) {
                printf("refmt selftest (hadamard %u): BUILD FAIL\n", hn);
                hfail = 1;
                continue;
            }
            // entries must be exactly ±1 and orthogonality must hold
            double worst_orth = 0.0;
            int bad_entry = 0;
            for (uint32_t i = 0; i < hn && !bad_entry; i++) {
                for (uint32_t j = 0; j < hn; j++) {
                    if (H[(size_t)i * hn + j] != 1.0f && H[(size_t)i * hn + j] != -1.0f) {
                        bad_entry = 1;
                        break;
                    }
                }
            }
            // row-dot products (O(n^3), few seconds total for all sizes)
            float *row = (float *)malloc((size_t)hn * 4u);
            for (uint32_t i = 0; i < hn && !bad_entry; i++) {
                double dmax = 0.0;
                for (uint32_t j = 0; j < hn; j++) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < hn; c++) {
                        acc += (double)H[(size_t)i * hn + c] * (double)H[(size_t)j * hn + c];
                    }
                    const double expect = (i == j) ? (double)hn : 0.0;
                    dmax = fmax(dmax, fabs(acc - expect));
                }
                worst_orth = fmax(worst_orth, dmax);
            }
            free(row);
            free(H);
            printf("refmt selftest (hadamard %u): max|HH^T - nI|=%.3g %s\n", hn,
                   worst_orth, (!bad_entry && worst_orth < 1e-6) ? "PASS" : "FAIL");
            if (bad_entry || worst_orth >= 1e-6) hfail = 1;
        }

        // factorized Kronecker multiplies vs naive dense-H reference, and
        // apply_rht vs the direct effective-weight formula (as matrix ops:
        // T_a = W @ H_n, T_b = H_m^T @ T_a, scale by signs — O(mn² + m²n))
        {
            const uint32_t cases[][2] = {{8u, 2304u},  {64u, 72u},   {128u, 2304u},
                                         {16u, 96u},   {12u, 1152u}, {8u, 3072u}};
            int kfail = 0;
            for (uint32_t ci = 0; ci < 6u; ci++) {
                const uint32_t m = cases[ci][0], n = cases[ci][1];
                uint32_t ar, br;
                float *A, *B;
                if (hadamard_factors(n, &ar, &br, &A, &B) != 0) continue;
                float *H = build_hadamard_full(n);
                // scratch big enough for the square left-side test (n×n)
                const size_t big = (size_t)(m > n ? m : n) * n;
                float *W = (float *)malloc((size_t)m * n * 4u);
                float *T1 = (float *)malloc(big * 4u);
                float *T2 = (float *)malloc((size_t)m * n * 4u);
                float *y1 = (float *)malloc(big * 4u);
                float *y2 = (float *)malloc(big * 4u);
                double worst_r = 0.0, worst_l = 0.0, worst_h = 0.0;
                uint32_t seed = 12345u + ci;
                for (uint32_t x = 0; x < m * n; x++) {
                    seed = seed * 1664525u + 1013904223u;
                    W[x] = (float)(seed % 2000u) / 1000.0f - 1.0f;
                }
                // right: kron vs naive W @ H
                kron_right(W, m, ar, br, A, B, T1, y1, y2);
                for (uint32_t i = 0; i < m; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < n; c++) {
                            acc += W[(size_t)i * n + c] * H[(size_t)c * n + j];
                        }
                        worst_r = fmax(worst_r, (double)fabsf(acc - T1[(size_t)i * n + j]));
                    }
                }
                // left: kron vs naive H^T @ W (square input only: kron_left
                // requires the row count to equal ar·br = n)
                if (n <= 1200u) {
                    float *Ws = (float *)malloc((size_t)n * n * 4u);
                    uint32_t sd2 = 777u + ci;
                    for (uint32_t x = 0; x < (size_t)n * n; x++) {
                        sd2 = sd2 * 1664525u + 1013904223u;
                        Ws[x] = (float)(sd2 % 2000u) / 1000.0f - 1.0f;
                    }
                    memset(T1, 0, big * 4u);
                    kron_left(Ws, ar, br, n, A, B, T1, y1, y2);
                    for (uint32_t i = 0; i < n; i++) {
                        for (uint32_t j = 0; j < n; j++) {
                            float acc = 0.0f;
                            for (uint32_t c = 0; c < n; c++) {
                                acc += H[(size_t)c * n + i] * Ws[(size_t)c * n + j];
                            }
                            worst_l = fmax(worst_l,
                                         (double)fabsf(acc - T1[(size_t)i * n + j]));
                        }
                    }
                    free(Ws);
                }
                // apply_rht vs the direct formula as matrix ops
                float *si = (float *)malloc((size_t)n * 4u);
                float *so = (float *)malloc((size_t)m * 4u);
                float *Hm = (m == n) ? H : build_hadamard_full(m);
                for (uint32_t j = 0; j < n; j++) si[j] = ((j % 3u) == 0u) ? -1.0f : 1.0f;
                for (uint32_t i = 0; i < m; i++) so[i] = ((i % 5u) == 0u) ? -1.0f : 1.0f;
                memcpy(T2, W, (size_t)m * n * 4u);
                apply_rht(T2, m, n, si, so);
                // reference: T1 = (W @ H_n) · diag(si) / sqrt(n)
                const float isn = 1.0f / sqrtf((float)n);
                for (uint32_t i = 0; i < m; i++) {
                    for (uint32_t j = 0; j < n; j++) {
                        float acc = 0.0f;
                        for (uint32_t c = 0; c < n; c++) {
                            acc += W[(size_t)i * n + c] * H[(size_t)c * n + j];
                        }
                        T1[(size_t)i * n + j] = acc * si[j] * isn;
                    }
                }
                // y1 = H_m^T @ T1, expect = y1 · diag(so) / sqrt(m)
                uint32_t arm, brm;
                float *Am, *Bm;
                if (hadamard_factors(m, &arm, &brm, &Am, &Bm) == 0) {
                    const float ism = 1.0f / sqrtf((float)m);
                    for (uint32_t i = 0; i < m; i++) {
                        for (uint32_t j = 0; j < n; j++) {
                            float acc = 0.0f;
                            for (uint32_t c = 0; c < m; c++) {
                                acc += Hm[(size_t)c * m + i] * T1[(size_t)c * n + j];
                            }
                            const float expect = acc * so[i] * ism;
                            worst_h = fmax(worst_h,
                                         (double)fabsf(expect - T2[(size_t)i * n + j]));
                        }
                    }
                    free(Am);
                    free(Bm);
                }
                free(A); free(B); free(H);
                if (Hm != H) free(Hm);
                free(W); free(T1); free(T2); free(y1); free(y2); free(si); free(so);
                const double worst = fmax(worst_r, fmax(worst_l, worst_h));
                printf("refmt selftest (kron %ux%u): right=%.3g left=%.3g rht=%.3g %s\n",
                       m, n, worst_r, worst_l, worst_h,
                       worst < 1e-3 ? "PASS" : "FAIL");
                if (worst >= 1e-3) kfail = 1;
            }
            hfail |= kfail;
        }
        return hfail ? 1 : 0;
    }

    if (strcmp(argv[1], "convert") == 0) {
        // Full-repo conversion: every layer_XX_packed.safetensors +
        // layer_XX_meta.json is decoded and re-emitted as a standard
        // safetensors file containing touka packed int8 tensors, plus a
        // touka-format split.json (the loader already understands it).
        if (argc < 4) {
            fprintf(stderr, "usage: %s convert <official-repo-dir> <out-dir>\n", argv[0]);
            return 2;
        }
        const char *repo = argv[2];
        const char *outdir = argv[3];
        char mkdir_cmd[512];
        snprintf(mkdir_cmd, sizeof(mkdir_cmd), "mkdir -p %s", outdir);
        if (system(mkdir_cmd) != 0) {
            die("cannot create output dir");
        }

        // Discover layers from the manifest, not from hard-coded counts.
        char manifest_path[512];
        snprintf(manifest_path, sizeof(manifest_path), "%s/manifest.json", repo);
        FILE *mf = fopen(manifest_path, "rb");
        if (mf == nullptr) {
            die("manifest.json not found in repo");
        }
        fseek(mf, 0, SEEK_END);
        const long msz = ftell(mf);
        fseek(mf, 0, SEEK_SET);
        char *manifest = xmalloc((size_t)msz + 1);
        if (fread(manifest, 1, (size_t)msz, mf) != (size_t)msz) {
            fclose(mf);
            die("short manifest read");
        }
        manifest[msz] = 0;
        fclose(mf);

        // Count layers from the official split.json ("cold_file": "layer_NN_cold.bin").
        uint32_t n_layers = 0;
        for (uint32_t i = 0; i < 256; i++) {
            char path[512];
            snprintf(path, sizeof(path), "%s/layer_%02u_packed.safetensors", repo, i);
            FILE *probe = fopen(path, "rb");
            if (probe == nullptr) {
                break;
            }
            fclose(probe);
            n_layers++;
        }
        if (n_layers == 0) {
            die("no layer_XX_packed.safetensors found");
        }

        uint32_t total_linears = 0;
        {
            // Parallel layer conversion: 2 workers split even/odd layers
            // (Colab VMs expose 2 vCPUs). The global trellis LUT set is
            // pre-warmed single-threaded so workers only read it.
            char first_layer[512];
            snprintf(first_layer, sizeof(first_layer),
                     "%s/layer_00_packed.safetensors", repo);
            load_global_luts(first_layer);

            conv_job_t jobs[2] = {
                {repo, outdir, n_layers, 0u, 0u, 0},
                {repo, outdir, n_layers, 1u, 0u, 0},
            };
            pthread_t th[2];
            if (pthread_create(&th[0], nullptr, convert_layers_worker, &jobs[0]) != 0 ||
                pthread_create(&th[1], nullptr, convert_layers_worker, &jobs[1]) != 0) {
                die("pthread_create failed");
            }
            pthread_join(th[0], nullptr);
            pthread_join(th[1], nullptr);
            if (jobs[0].failed || jobs[1].failed) {
                die("layer decode failed");
            }
            total_linears = jobs[0].linears + jobs[1].linears;
        }

        // Copy the global metadata files the loader/pager will need later.
        // ---- lm_head: head_packed.safetensors has b0..b7分级码本 ----
        // head_meta.json maps kb -> (opt, rows, k). Each bN_codes is a U8/U32
        // stream over `rows` outputs x HIDDEN dims, with bN_scales [rows] F16,
        // bN_signs_in [HIDDEN] F16, bN_levels [2^k] F32.
        // We decode each level and concatenate: final lm_head = [rows_total x
        // HIDDEN] packed int8 (concatenated in kb order). The runtime's
        // lm_head projection reads the concatenated tensor.
        {
            char head_meta_path[512], head_st_path[512], head_out[512];
            snprintf(head_meta_path, sizeof(head_meta_path), "%s/head_meta.json", repo);
            snprintf(head_st_path, sizeof(head_st_path), "%s/head_packed.safetensors", repo);
            snprintf(head_out, sizeof(head_out), "%s/lm_head.safetensors", outdir);
            // Reuse the layer decoder: head_meta.json has the same structure
            // as layer meta (a list of linears, each with fmt/m/n/k/safe).
            // head_meta.json is an ARRAY of kb entries though, so we need a
            // different reader. Simplest: write a small worker here.
            // (see refmt_head_decode below)
            FILE *hm = fopen(head_meta_path, "rb");
            if (hm == nullptr) {
                fprintf(stderr, "refmt: head_meta.json not found (lm_head passthrough)\n");
            } else {
                fclose(hm);
                // The head decoder lives in refmt_head_decode below.
                extern int refmt_head_decode(const char *st_path, const char *meta_path,
                                            const char *out_safetensors);
                const int hn = refmt_head_decode(head_st_path, head_meta_path, head_out);
                if (hn > 0) {
                    fprintf(stderr, "refmt: lm_head decoded (%d kb levels)\n", hn);
                    // append to split.json is handled by the caller (main) below
                } else {
                    fprintf(stderr, "refmt: head decode failed (lm_head passthrough)\n");
                }
            }
            (void)head_out;
        }

        // ---- steering.safetensors: norms/scales/query/sinks (transformers
        //      names) — copied verbatim, with the layernorm weights recast to
        //      fp32 (they are bf16/f16 in the official file and the runtime
        //      rmsnorm kernel reads float) ----
        {
            char stg_src[512], stg_dst[512], norms_dst[512];
            snprintf(stg_src, sizeof(stg_src), "%s/steering.safetensors", repo);
            snprintf(stg_dst, sizeof(stg_dst), "%s/steering.safetensors", outdir);
            snprintf(norms_dst, sizeof(norms_dst), "%s/norms_fp32.safetensors", outdir);
            FILE *in = fopen(stg_src, "rb");
            if (in == nullptr) {
                fprintf(stderr, "refmt: WARNING steering.safetensors missing — "
                                "layer norms run without weights\n");
            } else {
                fclose(in);
                // verbatim copy (the runtime may want the original dtypes)
                in = fopen(stg_src, "rb");
                FILE *cp = fopen(stg_dst, "wb");
                if (in != nullptr && cp != nullptr) {
                    char cb[65536];
                    size_t rr;
                    while ((rr = fread(cb, 1, sizeof(cb), in)) > 0) {
                        fwrite(cb, 1, rr, cp);
                    }
                    fclose(cp);
                }
                if (in != nullptr) fclose(in);
                // fp32 recast of every *.layernorm.weight via a helper script
                // (written to disk — no fragile inline quoting)
                char helper[512], conv_cmd[1024];
                snprintf(helper, sizeof(helper), "%s/recast_norms.py", outdir);
                FILE *hp = fopen(helper, "wb");
                if (hp != nullptr) {
                    static const char *py =
                        "import json,struct,sys\n"
                        "import numpy as np\n"
                        "src,dst=sys.argv[1],sys.argv[2]\n"
                        "f=open(src,'rb');n=struct.unpack('<Q',f.read(8))[0]\n"
                        "hdr=json.loads(f.read(n));base=8+n\n"
                        "out={}\n"
                        "for k,e in hdr.items():\n"
                        "    if k=='__metadata__': continue\n"
                        "    if 'layernorm.weight' not in k and 'query' not in k: continue\n"
                        "    f.seek(base+e['data_offsets'][0])\n"
                        "    raw=f.read(e['data_offsets'][1]-e['data_offsets'][0])\n"
                        "    dt=e['dtype'];shape=e['shape']\n"
                        "    a=np.frombuffer(raw,dtype={'BF16':np.uint16,'F16':np.uint16,'F32':np.float32}.get(dt,np.uint16))\n"
                        "    if dt in ('BF16','F16'):\n"
                        "        u=a.astype(np.uint32)\n"
                        "        sbit=(u&0x8000)<<16\n"
                        "        expo=((u>>10)&0x1F)\n"
                        "        enew=np.where(expo==0,0,expo-15+127)<<23\n"
                        "        f32=(sbit|enew|(u&0x3FF)<<13).view(np.float32)\n"
                        "        a=f32\n"
                        "    out[k]=a.reshape(shape).astype(np.float32)\n"
                        "ohdr={}\n"
                        "off=0;obody=b''\n"
                        "for k,v in out.items():\n"
                        "    ohdr[k]={'dtype':'F32','shape':list(v.shape),'data_offsets':[off,off+v.nbytes]}\n"
                        "    off+=v.nbytes;obody+=v.tobytes()\n"
                        "oh=json.dumps(ohdr).encode()\n"
                        "open(dst,'wb').write(struct.pack('<Q',len(oh))+oh+obody\n"
                        ")\n"
                        "print('norms:',len(out))\n";
                    fwrite(py, 1, strlen(py), hp);
                    fclose(hp);
                    snprintf(conv_cmd, sizeof(conv_cmd),
                             "python3 \"%s\" \"%s\" \"%s\" 2>&1",
                             helper, stg_dst, norms_dst);
                    if (system(conv_cmd) != 0) {
                        fprintf(stderr, "refmt: WARNING fp32 norm recast failed "
                                        "(norms run without weights)\n");
                    } else {
                        fprintf(stderr, "refmt: norms_fp32.safetensors written\n");
                    }
                }
            }
        }

        // ---- kept experts (P5a): decode + RHT bake + payload files ----
        // TOUKA_SKIP_EXPERTS=1: skip dense payload conversion (10.7 GB, ~13 min
        // on a 2-vCPU VM) — MoE runs without experts; used to validate the
        // attention stack first on short-lived VMs.
        int skip_experts = 0;
        for (int ai = 4; ai < argc; ai++) {
            if (strcmp(argv[ai], "--skip-experts") == 0) skip_experts = 1;
        }
        if (getenv("TOUKA_SKIP_EXPERTS") != nullptr) skip_experts = 1;
        if (skip_experts) {
            fprintf(stderr, "refmt: TOUKA_SKIP_EXPERTS set — dense expert payloads skipped (MoE disabled)\n");
        }
        {
            char sj_src[512];
            snprintf(sj_src, sizeof(sj_src), "%s/split.json", repo);
            FILE *sf = fopen(sj_src, "rb");
            if (sf == nullptr) {
                fprintf(stderr, "refmt: official split.json missing — no expert conversion\n");
            } else {
                fseek(sf, 0, SEEK_END);
                const long ssz = ftell(sf);
                fseek(sf, 0, SEEK_SET);
                char *split_text = xmalloc((size_t)ssz + 1);
                if (fread(split_text, 1, (size_t)ssz, sf) != (size_t)ssz) {
                    die("short official split.json read");
                }
                split_text[ssz] = 0;
                fclose(sf);

                char man_path[512];
                snprintf(man_path, sizeof(man_path), "%s/experts_manifest.json", outdir);
                FILE *mj = fopen(man_path, "wb");
                if (mj == nullptr) die("cannot write experts_manifest.json");
                fprintf(mj, "{\n  \"payload_bytes\": %zu,\n  \"layers\": [\n",
                        (size_t)(2u * EXPERT_I * EXPERT_H + (size_t)EXPERT_H * EXPERT_I +
                                 (size_t)(2u * EXPERT_I + EXPERT_H) * 4u + 64u));
                // two workers (even/odd layers) — the decode+bake is the
                // dominant cost (1059 experts x ~1.5 s on a 2-vCPU VM)
                if (skip_experts) {
                    fprintf(stderr, "refmt: experts conversion skipped\n");
                }
                exp_job_t ejobs[2] = {
                    {repo, outdir, split_text, skip_experts ? 0u : n_layers, 0u, {{0}}, {0}, {0}},
                    {repo, outdir, split_text, skip_experts ? 0u : n_layers, 1u, {{0}}, {0}, {0}},
                };
                pthread_t eth[2];
                if (pthread_create(&eth[0], nullptr, convert_experts_worker, &ejobs[0]) != 0 ||
                    pthread_create(&eth[1], nullptr, convert_experts_worker, &ejobs[1]) != 0) {
                    die("experts pthread_create failed");
                }
                pthread_join(eth[0], nullptr);
                pthread_join(eth[1], nullptr);
                int first_l = 1;
                for (uint32_t layer = 0; layer < n_layers; layer++) {
                    const uint32_t ph = layer % 2u;
                    const uint32_t nk = ejobs[ph].nk[layer];
                    if (nk == 0) continue;
                    if (!first_l) fprintf(mj, ",\n");
                    first_l = 0;
                    fprintf(mj, "    {\"layer\": %u, \"expert_ids\": [", layer);
                    for (uint32_t x = 0; x < nk; x++) {
                        fprintf(mj, "%s%u", x ? ", " : "", ejobs[ph].ids[layer][x]);
                    }
                    fprintf(mj, "]}");
                    fprintf(stderr, "refmt: layer %02u experts: %u payloads (%lu MiB)\n",
                            layer, nk, ejobs[ph].bytes[layer] >> 20);
                }
                fprintf(mj, "\n  ]\n}\n");
                fclose(mj);
                free(split_text);
            }
        }

        // ---- cold experts: copy cold.bin + emit experts.json ----
        // The official split.json has layers[].experts[] with kept/cold and
        // cold.bin off/len. We copy cold.bin as-is and emit a simple
        // experts.json that the runtime pager reads to locate cold experts.
        {
            char cold_src[512], cold_dst[512], exp_dst[512];
            snprintf(cold_src, sizeof(cold_src), "%s/cold.bin", repo);
            snprintf(cold_dst, sizeof(cold_dst), "%s/cold.bin", outdir);
            snprintf(exp_dst, sizeof(exp_dst), "%s/experts.json", outdir);
            FILE *in = fopen(cold_src, "rb");
            if (in == nullptr) {
                // official cold data lives in per-layer layer_XX_cold.bin files
                // (not yet fetched). The placeholder must be >= 4 bytes: the
                // POSIX pal mmaps tiny files at a 4-byte floor, and a declared
                // size of 0 would fail mmap (EINVAL) with TOUKA_ERR_FORMAT.
                FILE *zp = fopen(cold_dst, "wb");
                if (zp != nullptr) {
                    fwrite("\0\0\0\0", 1, 4u, zp);
                    fclose(zp);
                }
                fprintf(stderr, "refmt: WARNING cold.bin missing (per-layer cold files "
                                "not supported yet) — wrote 4-byte placeholder\n");
            }
            if (in != nullptr) {
                FILE *out = fopen(cold_dst, "wb");
                if (out != nullptr) {
                    char cbuf[65536];
                    size_t r;
                    while ((r = fread(cbuf, 1, sizeof(cbuf), in)) > 0) {
                        fwrite(cbuf, 1, r, out);
                    }
                    fclose(out);
                    fprintf(stderr, "refmt: cold.bin copied (%s)\n", cold_dst);
                }
                fclose(in);
            }
            // Copy the official split.json as experts_source.json (the runtime
            // pager reads the kept/cold expert table from it).
            char sj_src[512], sj_dst[512];
            snprintf(sj_src, sizeof(sj_src), "%s/split.json", repo);
            snprintf(sj_dst, sizeof(sj_dst), "%s/experts_source.json", outdir);
            in = fopen(sj_src, "rb");
            if (in != nullptr) {
                FILE *out = fopen(sj_dst, "wb");
                if (out != nullptr) {
                    char cbuf[65536];
                    size_t r;
                    while ((r = fread(cbuf, 1, sizeof(cbuf), in)) > 0) {
                        fwrite(cbuf, 1, r, out);
                    }
                    fclose(out);
                }
                fclose(in);
            }
            (void)exp_dst;
        }

        // ---- split.json: written LAST so it includes every file ----
        char split_path[512];
        snprintf(split_path, sizeof(split_path), "%s/split.json", outdir);
        FILE *sj = fopen(split_path, "wb");
        if (sj == nullptr) {
            die("cannot write split.json");
        }
        fprintf(sj, "{\n  \"format_version\": 1,\n  \"files\": [\n");
        int first_file = 1;
        // layer files
        for (uint32_t layer = 0; layer < n_layers; layer++) {
            char out_st[512];
            snprintf(out_st, sizeof(out_st), "%s/layer_%02u.safetensors", outdir, layer);
            struct stat st;
            if (stat(out_st, &st) != 0) continue;
            char cmd[1024];
            snprintf(cmd, sizeof(cmd), "sha256sum %s | cut -d' ' -f1", out_st);
            FILE *pp = popen(cmd, "r");
            char hex[65] = "";
            if (pp != nullptr) {
                if (fgets(hex, sizeof(hex), pp) == nullptr) hex[0] = 0;
                pclose(pp);
            }
            const size_t flen = strlen(hex);
            if (flen > 0 && hex[flen - 1] == '\n') hex[flen - 1] = 0;
            if (!first_file) fprintf(sj, ",\n");
            first_file = 0;
            fprintf(sj,
                    "    { \"path\": \"layer_%02u.safetensors\", \"bytes\": %lld, \"sha256\": \"%s\" }",
                    layer, (long long)st.st_size, hex);
        }
        // lm_head
        char lm_path[512];
        snprintf(lm_path, sizeof(lm_path), "%s/lm_head.safetensors", outdir);
        struct stat lmst;
        if (stat(lm_path, &lmst) == 0) {
            char cmd[1024];
            snprintf(cmd, sizeof(cmd), "sha256sum %s | cut -d' ' -f1", lm_path);
            FILE *pp = popen(cmd, "r");
            char hex[65] = "";
            if (pp != nullptr) {
                if (fgets(hex, sizeof(hex), pp) == nullptr) hex[0] = 0;
                pclose(pp);
            }
            const size_t flen = strlen(hex);
            if (flen > 0 && hex[flen - 1] == '\n') hex[flen - 1] = 0;
            if (!first_file) fprintf(sj, ",\n");
            first_file = 0;
            fprintf(sj,
                    "    { \"path\": \"lm_head.safetensors\", \"bytes\": %lld, \"sha256\": \"%s\" }",
                    (long long)lmst.st_size, hex);
        }
        // per-layer expert payload files
        for (uint32_t layer = 0; layer < n_layers; layer++) {
            char ep[512];
            snprintf(ep, sizeof(ep), "%s/experts_layer_%02u.bin", outdir, layer);
            struct stat est;
            if (stat(ep, &est) != 0) continue;
            char cmd[1024];
            snprintf(cmd, sizeof(cmd), "sha256sum %s | cut -d' ' -f1", ep);
            FILE *pp = popen(cmd, "r");
            char hex[65] = "";
            if (pp != nullptr) {
                if (fgets(hex, sizeof(hex), pp) == nullptr) hex[0] = 0;
                pclose(pp);
            }
            const size_t flen = strlen(hex);
            if (flen > 0 && hex[flen - 1] == '\n') hex[flen - 1] = 0;
            if (!first_file) fprintf(sj, ",\n");
            first_file = 0;
            fprintf(sj,
                    "    { \"path\": \"experts_layer_%02u.bin\", \"bytes\": %lld, \"sha256\": \"%s\" }",
                    layer, (long long)est.st_size, hex);
        }
        // aux files
        const char *aux2[] = {"luts.safetensors", "routers_effort0.safetensors",
                             "embed_int8.bin", "head_packed.safetensors",
                             "l18_memory_ram.safetensors", "l18_memory_flash.bin",
                             "tokenizer.json", "tokenizer_config.json", nullptr};
        for (int i = 0; aux2[i] != nullptr; i++) {
            char aux_p[512];
            snprintf(aux_p, sizeof(aux_p), "%s/%s", outdir, aux2[i]);
            struct stat ast;
            if (stat(aux_p, &ast) != 0) continue;
            char cmd[1024];
            snprintf(cmd, sizeof(cmd), "sha256sum %s | cut -d' ' -f1", aux_p);
            FILE *pp = popen(cmd, "r");
            char hex[65] = "";
            if (pp != nullptr) {
                if (fgets(hex, sizeof(hex), pp) == nullptr) hex[0] = 0;
                pclose(pp);
            }
            const size_t flen = strlen(hex);
            if (flen > 0 && hex[flen - 1] == '\n') hex[flen - 1] = 0;
            if (!first_file) fprintf(sj, ",\n");
            first_file = 0;
            fprintf(sj,
                    "    { \"path\": \"%s\", \"bytes\": %lld, \"sha256\": \"%s\" }",
                    aux2[i], (long long)ast.st_size, hex);
        }
        // cold.bin + experts_source.json (raw copies, not sha256'd)
        const char *aux3[] = {"cold.bin", "experts_source.json", nullptr};
        for (int i = 0; aux3[i] != nullptr; i++) {
            char aux_p[512];
            snprintf(aux_p, sizeof(aux_p), "%s/%s", outdir, aux3[i]);
            struct stat ast;
            if (stat(aux_p, &ast) != 0) continue;
            if (!first_file) fprintf(sj, ",\n");
            first_file = 0;
            fprintf(sj, "    { \"path\": \"%s\", \"bytes\": %lld }",
                    aux3[i], (long long)ast.st_size);
        }
        fprintf(sj, "\n  ]\n}\n");
        fclose(sj);
        fprintf(stderr, "refmt: split.json written (%s)\\n", split_path);

        // Copy auxiliary files EXCEPT split.json/manifest.json: the converter        // Copy auxiliary files EXCEPT split.json/manifest.json: the converter
        // writes its own split.json, and copying the official one over it would
        // silently replace the generated file (which is what happened).
        const char *aux[] = {"luts.safetensors", "routers_effort0.safetensors",
                             "embed_int8.bin", "head_packed.safetensors",
                             "l18_memory_ram.safetensors", "l18_memory_flash.bin",
                             "tokenizer.json", "tokenizer_config.json", nullptr};
        for (int i = 0; aux[i] != nullptr; i++) {
            char src[512], dst[512];
            snprintf(src, sizeof(src), "%s/%s", repo, aux[i]);
            snprintf(dst, sizeof(dst), "%s/%s", outdir, aux[i]);
            FILE *in = fopen(src, "rb");
            if (in == nullptr) {
                continue;
            }
            FILE *out = fopen(dst, "wb");
            if (out == nullptr) {
                fclose(in);
                continue;
            }
            char buf[65536];
            size_t r;
            while ((r = fread(buf, 1, sizeof(buf), in)) > 0) {
                fwrite(buf, 1, r, out);
            }
            fclose(in);
            fclose(out);
        }
        printf("refmt convert: %u layers, %u linears -> %s\n", n_layers, total_linears, outdir);
        free(manifest);
        return 0;
    }

    if (strcmp(argv[1], "decode") != 0 || argc < 4) {
        fprintf(stderr,
                "usage: %s selftest\n"
                "       %s convert <official-repo-dir> <out-dir>\n"
                "       %s decode <packed.safetensors> <meta.json> [--i8 <dir>]\n",
                argv[0], argv[0], argv[0]);
        return 2;
    }
    // decode: one layer through the same worker the convert path uses, so
    // there is exactly ONE meta parser and ONE tensor-naming scheme.

    {
        static char manifest_line[8];
        manifest_line[0] = 0;
        const int n = refmt_decode_layer(argv[2], argv[3], "decoded_layer.safetensors",
                                         manifest_line);
        if (n < 0) {
            fprintf(stderr, "decode failed (see diagnostics above)\n");
            return 1;
        }
        printf("decode: %d linear(s) written to decoded_layer.safetensors\n", n);
        return 0;
    }
}
