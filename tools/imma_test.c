// SPDX-License-Identifier: AGPL-3.0-or-later
// Standalone INT8 IMMA GEMM validator for the touka_cuda plugin.
// Loads the plugin .so, calls touka_tensor_gemm_int8_imma, checks vs an exact
// integer CPU reference (inputs kept small enough for exact fp32 comparison).
// Usage: touka-imma-test <plugin-path> [M N K]
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*imma_fn)(const int8_t *, const int8_t *, float *, uint32_t, uint32_t, uint32_t);

static uint64_t s = 0x243f6a8885a308d3ull;
static int8_t next_i8(void) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (int8_t)((s >> 32) % 31 - 15); // [-15, 15] keeps int32 exact in fp32
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (p == nullptr) {
        fprintf(stderr, "oom\n");
        exit(2);
    }
    return p;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <plugin.so> [M N K]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    uint32_t M = argc > 2 ? (uint32_t)atoi(argv[2]) : 128;
    uint32_t N = argc > 3 ? (uint32_t)atoi(argv[3]) : 32;
    uint32_t K = argc > 4 ? (uint32_t)atoi(argv[4]) : 1024;

    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    imma_fn imma = (imma_fn)dlsym(h, "touka_tensor_gemm_int8_imma");
    if (imma == nullptr) {
        fprintf(stderr, "symbol touka_tensor_gemm_int8_imma not found in %s\n", path);
        return 2;
    }

    int8_t *a = xmalloc((size_t)M * K);
    int8_t *b = xmalloc((size_t)N * K);
    float *out = xmalloc((size_t)M * N * sizeof(float));
    for (size_t i = 0; i < (size_t)M * K; i++) a[i] = next_i8();
    for (size_t i = 0; i < (size_t)N * K; i++) b[i] = next_i8();

    int rc = imma(a, b, out, M, N, K);
    if (rc != 0) {
        fprintf(stderr, "plugin returned %d\n", rc);
        return 2;
    }

    // exact integer reference: |a|,|b| <= 15, K <= 4096 → |sum| <= 15*15*4096 = 921600 << 2^24
    uint64_t max_abs_err = 0;
    uint32_t bad = 0;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t n = 0; n < N; n++) {
            int32_t ref = 0;
            for (uint32_t k = 0; k < K; k++) {
                ref += (int32_t)a[(size_t)m * K + k] * (int32_t)b[(size_t)n * K + k];
            }
            const float got = out[(size_t)n * M + m];
            const double diff = (double)got - (double)ref;
            const double ad = diff < 0 ? -diff : diff;
            if (ad > (double)max_abs_err) {
                max_abs_err = (uint64_t)ad;
            }
            if (ad > 0.0) {
                bad++;
            }
        }
    }
    printf("INT8 IMMA gemm: M=%u N=%u K=%u max_abs_err=%llu mismatch=%u\n", M, N, K,
           (unsigned long long)max_abs_err, bad);
    free(a);
    free(b);
    free(out);
    dlclose(h);
    return max_abs_err == 0 ? 0 : 1;
}
