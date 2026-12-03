// SPDX-License-Identifier: AGPL-3.0-or-later
// Full-pipeline smoke (A2 seed): fake model on disk → loader → REFERENCE ops
// (gemv → GQA-3 attention → fused MoE) → final hidden state.
// Golden values were produced by the deterministic REFERENCE path itself and
// are compared with a small tolerance (expf/sqrtf may differ by ulp across
// platform libm implementations).
#include "test_util.h"
#include "touka/backends/cpu.h"
#include "touka/fake_model.h"
#include "touka/loader.h"
#include "touka/status.h"
#include "touka/tmpdir.h"
#include "touka/tensor_ops.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 4u   // attention head dim
#define S 3u   // kv cache tokens
#define H 4u   // MoE hidden size
#define I 4u   // MoE intermediate size
#define HQ 3u  // query heads (GQA-3 over 1 kv head)

static const touka_tensor_ops_t *g_ops = nullptr;

static touka_buf_t make_buf_f(const float *init, size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    touka_buf_t b = g_ops->buf_alloc(bytes, TOUKA_BUF_USAGE_STORAGE);
    if (b == nullptr) {
        return nullptr;
    }
    void *pin = g_ops->pinned_alloc(bytes);
    if (pin == nullptr) {
        g_ops->buf_free(b);
        return nullptr;
    }
    if (init != nullptr) {
        memcpy(pin, init, bytes);
    }
    const touka_status_t st = g_ops->h2d_async(b, 0, pin, bytes, 0);
    g_ops->pinned_free(pin);
    if (st != TOUKA_OK) {
        g_ops->buf_free(b);
        return nullptr;
    }
    return b;
}

static int read_buf_f(touka_buf_t b, size_t n_floats, float *out) {
    void *pin = g_ops->pinned_alloc(n_floats * sizeof(float));
    if (pin == nullptr) {
        return -1;
    }
    const touka_status_t st = g_ops->d2h_async(pin, b, 0, n_floats * sizeof(float), 0);
    if (st == TOUKA_OK) {
        memcpy(out, pin, n_floats * sizeof(float));
    }
    g_ops->pinned_free(pin);
    return st == TOUKA_OK ? 0 : -1;
}

static int remove_in_dir(const char *dir) {
    char p[512];
    snprintf(p, sizeof(p), "%s/split.json", dir);
    if (remove(p) != 0) {
        return -1;
    }
    snprintf(p, sizeof(p), "%s/weights.safetensors", dir);
    if (remove(p) != 0) {
        return -1;
    }
    return touka_testutil_remove_dir(dir) == TOUKA_OK ? 0 : -1;
}

// IEEE-754 binary16 → float (covers normals/subnormals used by the fixtures).
static float fp16_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t man = (uint32_t)h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = ldexpf((float)man, -24);
    } else if (exp == 31) {
        v = man != 0 ? NAN : INFINITY;
    } else {
        v = ldexpf((float)man + 1024.0f, (int)exp - 25);
    }
    return sign != 0u ? -v : v;
}

static const float k_golden[4] = {
    // Deterministic REFERENCE pipeline output (loader → gemv → GQA-3 attn →
    // fused MoE); regenerate with TOUKA_GOLDEN_PRINT=1 when the fixture changes.
    1275.0376f, 1469.46643f, 1663.89539f, 1858.32446f,
};

int main(void) {
    g_ops = touka_cpu_backend();
    CHECK(g_ops != nullptr && touka_tensor_ops_valid(g_ops));
    CHECK(g_ops->init(0, 0) == TOUKA_OK);
    CHECK(touka_cpu_backend_set_mode(TOUKA_CPU_MODE_REFERENCE) == TOUKA_OK);

    // 1) model on disk → loader
    char dir[256];
    CHECK(touka_testutil_unique_dir("mini", dir, sizeof(dir)) == TOUKA_OK);
    CHECK(touka_fake_model_write(dir) == TOUKA_OK);
    touka_repo_t *repo = nullptr;
    const touka_status_t ost = touka_repo_open(dir, &repo);
    if (ost != TOUKA_OK || repo == nullptr) {
        TOUKA_LOGE("repo_open failed (%s) — aborting", touka_status_str(ost));
        return 1;
    }

    const touka_tensor_info_t *tq = touka_repo_find_tensor(repo, "blk.0.attn.q");
    const touka_tensor_info_t *tk = touka_repo_find_tensor(repo, "blk.0.attn.k");
    const touka_tensor_info_t *ti = touka_repo_find_tensor(repo, "output.norm");
    const touka_tensor_info_t *te0 = touka_repo_find_tensor(repo, "blk.0.expert0");
    const touka_tensor_info_t *te1 = touka_repo_find_tensor(repo, "blk.0.expert1");
    const touka_tensor_info_t *tr = touka_repo_find_tensor(repo, "blk0.router");
    CHECK(tq != nullptr && tk != nullptr && ti != nullptr && te0 != nullptr && te1 != nullptr &&
          tr != nullptr);
    if (tq == nullptr || tk == nullptr || ti == nullptr || te0 == nullptr || te1 == nullptr ||
        tr == nullptr) {
        return 1;
    }
    const unsigned char *base = (const unsigned char *)touka_repo_file_at(repo, 0)->map_addr;
    const float *wq = (const float *)(base + tq->data_begin);
    const uint16_t *wk16 = (const uint16_t *)(base + tk->data_begin);
    const float *init = (const float *)(base + ti->data_begin);
    const float *e0 = (const float *)(base + te0->data_begin);
    const float *e1 = (const float *)(base + te1->data_begin);
    const float *router = (const float *)(base + tr->data_begin);

    // 2) dequantize the F16 K-matrix into fp32 (runtime-side dequant contract)
    float wk[16];
    for (size_t i = 0; i < 16; i++) {
        wk[i] = fp16_to_float(wk16[i]);
    }

    // 3) gemv: query projection  qv = Wq · hidden0
    touka_buf_t bwq = make_buf_f(wq, 16);
    touka_buf_t bh = make_buf_f(init, H);
    touka_buf_t bq = make_buf_f(nullptr, D);
    CHECK(bwq != nullptr && bh != nullptr && bq != nullptr);
    CHECK(g_ops->trellis_gemv(bq, bwq, bh, D, D, 0) == TOUKA_OK);
    float qv[D];
    CHECK(read_buf_f(bq, D, qv) == 0);

    // 4) GQA-3 attention over the 3-token cache (K from Wk, V from Wq rows)
    float q3[HQ * D];
    float kc[HQ / 3u * S * D];
    float vc[HQ / 3u * S * D];
    for (uint32_t h = 0; h < HQ; h++) {
        memcpy(q3 + (size_t)h * D, qv, D * sizeof(float));
    }
    for (uint32_t t = 0; t < S; t++) {
        memcpy(kc + (size_t)t * D, wk + (size_t)t * D, D * sizeof(float));
        memcpy(vc + (size_t)t * D, wq + (size_t)t * D, D * sizeof(float));
    }
    touka_buf_t bq3 = make_buf_f(q3, HQ * D);
    touka_buf_t bkc = make_buf_f(kc, S * D);
    touka_buf_t bvc = make_buf_f(vc, S * D);
    touka_buf_t bao = make_buf_f(nullptr, HQ * D);
    CHECK(bq3 != nullptr && bkc != nullptr && bvc != nullptr && bao != nullptr);
    CHECK(g_ops->attn_k8v4_gqa3(bao, bq3, bkc, bvc, 1u, D, S, 2u, false, 0) == TOUKA_OK);
    float ao[HQ * D];
    CHECK(read_buf_f(bao, HQ * D, ao) == 0);

    // 5) head mean-pool → MoE (both experts, top_k=2)
    float pooled[H];
    for (uint32_t j = 0; j < D; j++) {
        pooled[j] = (ao[j] + ao[D + j] + ao[2 * D + j]) / 3.0f;
    }
    touka_buf_t bp = make_buf_f(pooled, H);
    touka_buf_t br = make_buf_f(router, 2u);
    touka_buf_t be0 = make_buf_f(e0, 3 * H * I);
    touka_buf_t be1 = make_buf_f(e1, 3 * H * I);
    CHECK(bp != nullptr && br != nullptr && be0 != nullptr && be1 != nullptr);
    touka_buf_t eptrs[2] = {be0, be1};
    const uint32_t ids[2] = {0u, 1u};
    CHECK(g_ops->trellis_moe_fused(bp, br, eptrs, ids, 2u, H, I, 0u, 0) == TOUKA_OK);
    float final_h[H];
    CHECK(read_buf_f(bp, H, final_h) == 0);

    // 6) golden comparison (or print for regeneration)
    if (getenv("TOUKA_GOLDEN_PRINT") != nullptr) {
        printf("golden: %.9g, %.9g, %.9g, %.9g\n", (double)final_h[0], (double)final_h[1],
               (double)final_h[2], (double)final_h[3]);
    }
    for (uint32_t j = 0; j < H; j++) {
        CHECK(fabs((double)final_h[j] - (double)k_golden[j]) < 1e-4);
    }

    g_ops->buf_free(bwq);
    g_ops->buf_free(bh);
    g_ops->buf_free(bq);
    g_ops->buf_free(bq3);
    g_ops->buf_free(bkc);
    g_ops->buf_free(bvc);
    g_ops->buf_free(bao);
    g_ops->buf_free(bp);
    g_ops->buf_free(br);
    g_ops->buf_free(be0);
    g_ops->buf_free(be1);
    CHECK(touka_repo_close(repo) == TOUKA_OK);
    CHECK(remove_in_dir(dir) == 0);

    g_ops->shutdown();
    CHECK_REPORT();
}
