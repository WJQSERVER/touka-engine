// SPDX-License-Identifier: AGPL-3.0-or-later
// CPU tensor backend — first complete implementer of the frozen tensor ABI v1.
// Doubles as the REFERENCE oracle for the A1/A2/A3 consistency ladder
// (plan v1.1 §1). Operators land in Phase 1 W2; infrastructure is complete.
#include "touka/backends/cpu.h"
#include "touka/constants.h"
#include "touka/log.h"
#include "touka/metrics.h"
#include "touka/pal.h"
#include <math.h>
#include <stdarg.h>
#include <stdckdint.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TOUKA_CPU_BUF_MAGIC 0x544F554Bu // 'T' 'O' 'U' 'K'
#define TOUKA_CPU_HDR_BYTES 64u

struct touka_buf_s {
    uint32_t magic;
    uint32_t usage;
    size_t size;
    void *raw; // allocation base; payload starts at raw + TOUKA_CPU_HDR_BYTES
};
static_assert(sizeof(struct touka_buf_s) <= TOUKA_CPU_HDR_BYTES,
              "cpu buffer header must fit in the reserved 64 bytes");

static bool g_inited = false;
static touka_cpu_mode_t g_mode = TOUKA_CPU_MODE_REFERENCE;
static size_t g_live_bufs = 0;
static thread_local char g_last_err[192] = "";

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
}

// ---- lifetime -----------------------------------------------------------------------

static touka_status_t cpu_init(int device_idx, uint64_t vram_budget_bytes) {
    (void)vram_budget_bytes;
    if (device_idx != 0) {
        set_err("cpu backend supports exactly one device (got device_idx=%d)", device_idx);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (!g_inited) {
        g_live_bufs = 0;
        g_inited = true;
    }
    TOUKA_LOGI("cpu backend initialized (mode=%s)",
               g_mode == TOUKA_CPU_MODE_REFERENCE ? "reference" : "native");
    return TOUKA_OK;
}

static void cpu_shutdown(void) {
    if (g_live_bufs != 0) {
        TOUKA_LOGW("cpu backend shutdown with %zu live buffer(s) (leak)", g_live_bufs);
    }
    g_inited = false;
}

// ---- introspection -------------------------------------------------------------------

static touka_status_t cpu_get_caps(touka_caps_t *out_caps) {
    if (out_caps == nullptr) {
        set_err("get_caps: null output");
        return TOUKA_ERR_INVALID_ARG;
    }
    out_caps->backend_name = "cpu";
    out_caps->max_streams = 1;
    out_caps->supports_bda = false;
    out_caps->supports_coopmat = false;
    out_caps->supports_imma = false;
    out_caps->arch_id = 0;
    out_caps->arch_name = "cpu";
    return TOUKA_OK;
}

static touka_status_t cpu_vram_query(uint64_t *out_total, uint64_t *out_free) {
    (void)out_total;
    (void)out_free;
    set_err("cpu backend has no VRAM to query");
    return TOUKA_ERR_UNSUPPORTED;
}

// ---- pinned host memory ----------------------------------------------------------------

static void *cpu_pinned_alloc(size_t bytes) {
    if (bytes == 0) {
        set_err("pinned_alloc: zero bytes");
        return nullptr;
    }
    void *p = touka_pal_aligned_alloc(TOUKA_BUF_ALIGN, bytes);
    if (p == nullptr) {
        set_err("pinned_alloc: out of memory (%zu bytes)", bytes);
        return nullptr;
    }
    touka_metrics_add_pinned_allocs(1);
    return p;
}

static void cpu_pinned_free(void *ptr) {
    if (ptr == nullptr) {
        return; // tolerated no-op
    }
    touka_pal_aligned_free(ptr);
}

// ---- buffers & transfers -----------------------------------------------------------------

static touka_buf_t cpu_buf_alloc(size_t bytes, uint32_t usage_flags) {
    if (!g_inited) {
        set_err("buf_alloc: backend not initialized");
        return nullptr;
    }
    if (bytes == 0) {
        set_err("buf_alloc: zero-byte buffers are not allowed");
        return nullptr;
    }
    unsigned char *raw = touka_pal_aligned_alloc(TOUKA_BUF_ALIGN, TOUKA_CPU_HDR_BYTES + bytes);
    if (raw == nullptr) {
        set_err("buf_alloc: out of memory (%zu bytes)", bytes);
        return nullptr;
    }
    struct touka_buf_s *b = (struct touka_buf_s *)raw;
    b->magic = TOUKA_CPU_BUF_MAGIC;
    b->usage = usage_flags;
    b->size = bytes;
    b->raw = raw;
    g_live_bufs++;
    return (touka_buf_t)raw;
}

static void cpu_buf_free(touka_buf_t buf) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    if (b == nullptr) {
        return; // tolerated no-op
    }
    if (b->magic != TOUKA_CPU_BUF_MAGIC) {
        set_err("buf_free: not a cpu-backend buffer");
        return;
    }
    b->magic = 0;
    g_live_bufs--;
    touka_pal_aligned_free(b->raw);
}

static touka_status_t buf_check(touka_buf_t buf, size_t off, size_t bytes) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    if (b == nullptr || b->magic != TOUKA_CPU_BUF_MAGIC) {
        set_err("invalid buffer handle");
        return TOUKA_ERR_INVALID_ARG;
    }
    size_t end = 0;
    if (ckd_add(&end, off, bytes) || end > b->size) {
        set_err("buffer range out of bounds (off=%zu bytes=%zu size=%zu)", off, bytes, b->size);
        return TOUKA_ERR_RANGE;
    }
    return TOUKA_OK;
}

static touka_status_t cpu_h2d(touka_buf_t dst, size_t dst_off, const void *pinned_src,
                              size_t bytes, uint32_t stream_id) {
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (pinned_src == nullptr && bytes != 0) {
        set_err("h2d: null source with %zu bytes", bytes);
        return TOUKA_ERR_INVALID_ARG;
    }
    const touka_status_t st = buf_check(dst, dst_off, bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    if (bytes != 0) {
        struct touka_buf_s *b = (struct touka_buf_s *)dst;
        unsigned char *payload = (unsigned char *)b->raw + TOUKA_CPU_HDR_BYTES;
        memcpy(payload + dst_off, pinned_src, bytes);
    }
    touka_metrics_add_h2d_bytes(bytes);
    return TOUKA_OK;
}

static touka_status_t cpu_d2h(void *pinned_dst, touka_buf_t src, size_t src_off, size_t bytes,
                              uint32_t stream_id) {
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (pinned_dst == nullptr && bytes != 0) {
        set_err("d2h: null destination with %zu bytes", bytes);
        return TOUKA_ERR_INVALID_ARG;
    }
    const touka_status_t st = buf_check(src, src_off, bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    if (bytes != 0) {
        struct touka_buf_s *b = (struct touka_buf_s *)src;
        const unsigned char *payload = (const unsigned char *)b->raw + TOUKA_CPU_HDR_BYTES;
        memcpy(pinned_dst, payload + src_off, bytes);
    }
    touka_metrics_add_d2h_bytes(bytes);
    return TOUKA_OK;
}

static touka_status_t cpu_sync_stream(uint32_t stream_id) {
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    return TOUKA_OK; // CPU ops complete synchronously by construction
}

static const char *cpu_last_error(void) {
    return g_last_err[0] != '\0' ? g_last_err : "no error";
}

// ---- operators (Phase 1 W2) ----------------------------------------------------------------

#define TOUKA_CPU_NOT_IMPL(op_name)                                                                \
    do {                                                                                           \
        set_err("%s: not implemented yet (cpu backend, Phase 1 W2, mode=%s)", op_name,             \
                g_mode == TOUKA_CPU_MODE_REFERENCE ? "reference" : "native");                      \
        return TOUKA_ERR_UNSUPPORTED;                                                              \
    } while (0)

// Returns the payload pointer of a CPU buffer (payload starts at raw + HDR).
static unsigned char *cpu_buf_payload(touka_buf_t buf) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    return (unsigned char *)b->raw + TOUKA_CPU_HDR_BYTES;
}

// REFERENCE GEMV oracle: out[i] = sum_j W[i][j] * x[j], sequential fp32
// accumulation in index order (fixed summation semantics for the A1 ladder).
// Buffer contract: include/touka/backends/cpu.h (out[M] fp32, W = M×K fp32
// row-major, x[K] fp32).
static touka_status_t cpu_trellis_gemv(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x,
                                       uint32_t M, uint32_t K, uint32_t stream_id) {
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (M == 0 || K == 0) {
        set_err("trellis_gemv: degenerate dims (M=%u K=%u)", M, K);
        return TOUKA_ERR_INVALID_ARG;
    }
    size_t w_bytes = 0;
    if (ckd_mul(&w_bytes, (size_t)M, (size_t)K) || ckd_mul(&w_bytes, w_bytes, sizeof(float))) {
        set_err("trellis_gemv: M*K overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(out, 0, (size_t)M * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(w_packed, 0, w_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x, 0, (size_t)K * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }

    const float *w = (const float *)cpu_buf_payload(w_packed);
    const float *xv = (const float *)cpu_buf_payload(x);
    float *o = (float *)cpu_buf_payload(out);
    for (uint32_t i = 0; i < M; i++) {
        float acc = 0.0f;
        const float *row = w + (size_t)i * K;
        for (uint32_t j = 0; j < K; j++) {
            acc += row[j] * xv[j];
        }
        o[i] = acc;
    }
    return TOUKA_OK;
}

static touka_status_t cpu_trellis_moe_fused(touka_buf_t hidden, touka_buf_t router_logits,
                                            const touka_buf_t *expert_ptrs,
                                            const uint32_t *active_ids, uint32_t top_k,
                                            uint32_t hidden_size, uint32_t intermediate_size,
                                            uint32_t layer_idx, uint32_t stream_id) {
    (void)layer_idx;
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (top_k == 0 || hidden_size == 0 || intermediate_size == 0) {
        set_err("trellis_moe_fused: degenerate geometry (top_k=%u H=%u I=%u)", top_k, hidden_size,
                intermediate_size);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (active_ids == nullptr || expert_ptrs == nullptr) {
        set_err("trellis_moe_fused: null routing inputs");
        return TOUKA_ERR_INVALID_ARG;
    }
    const size_t H = hidden_size;
    const size_t I = intermediate_size;
    size_t h_bytes = 0;
    size_t e_bytes = 0;
    if (ckd_mul(&h_bytes, H, sizeof(float)) || ckd_mul(&e_bytes, H, I) ||
        ckd_mul(&e_bytes, e_bytes, 3u * sizeof(float))) {
        set_err("trellis_moe_fused: geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(hidden, 0, h_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    for (uint32_t k = 0; k < top_k; k++) {
        const uint32_t e = active_ids[k];
        st = buf_check(router_logits, (size_t)e * sizeof(float), sizeof(float));
        if (st != TOUKA_OK) {
            return st; // router index out of range
        }
        st = buf_check(expert_ptrs[k], 0, e_bytes);
        if (st != TOUKA_OK) {
            return st;
        }
    }

    // Router softmax over the selected logits only (max-subtract, sequential).
    float *wts = (float *)malloc((size_t)top_k * sizeof(float));
    float *act = (float *)malloc(I * sizeof(float));
    float *out = (float *)malloc(H * sizeof(float));
    if (wts == nullptr || act == nullptr || out == nullptr) {
        free(wts);
        free(act);
        free(out);
        set_err("trellis_moe_fused: out of memory");
        return TOUKA_ERR_NOMEM;
    }
    const float *logits = (const float *)cpu_buf_payload(router_logits);
    float lmax = -INFINITY;
    for (uint32_t k = 0; k < top_k; k++) {
        const float l = logits[active_ids[k]];
        wts[k] = l;
        if (l > lmax) {
            lmax = l;
        }
    }
    float sum = 0.0f;
    for (uint32_t k = 0; k < top_k; k++) {
        wts[k] = expf(wts[k] - lmax);
        sum += wts[k];
    }
    const float inv = 1.0f / sum;
    for (uint32_t k = 0; k < top_k; k++) {
        wts[k] *= inv;
    }

    // Fused expert FFN with SwiGLU, weighted accumulation into scratch.
    const float *hp = (const float *)cpu_buf_payload(hidden);
    memset(out, 0, H * sizeof(float));
    for (uint32_t k = 0; k < top_k; k++) {
        const unsigned char *ep = cpu_buf_payload(expert_ptrs[k]);
        const float *wg = (const float *)ep;                // I×H
        const float *wu = (const float *)(ep + I * H * 4);  // I×H
        const float *wd = (const float *)(ep + 2 * I * H * 4); // H×I
        for (size_t i = 0; i < I; i++) {
            float g = 0.0f;
            float u = 0.0f;
            const float *grow = wg + i * H;
            const float *urow = wu + i * H;
            for (size_t j = 0; j < H; j++) {
                g += grow[j] * hp[j];
                u += urow[j] * hp[j];
            }
            act[i] = (g / (1.0f + expf(-g))) * u; // silu(g) * u
        }
        for (size_t j = 0; j < H; j++) {
            float acc = 0.0f;
            const float *drow = wd + j * I;
            for (size_t i = 0; i < I; i++) {
                acc += drow[i] * act[i];
            }
            out[j] += wts[k] * acc;
        }
    }
    memcpy(cpu_buf_payload(hidden), out, H * sizeof(float));
    free(wts);
    free(act);
    free(out);
    return TOUKA_OK;
}

// REFERENCE GEMM oracle: out[n][m] = sum_k x[n][k] * W[m][k], sequential fp32
// accumulation in index order. Buffer contract: include/touka/backends/cpu.h
// (out = N×M fp32, W = M×K fp32 row-major, x_q8 = N×K fp32 in REFERENCE mode).
static touka_status_t cpu_prefill_gemm_idot(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x_q8,
                                            uint32_t M, uint32_t N, uint32_t K,
                                            uint32_t stream_id) {
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (M == 0 || N == 0 || K == 0) {
        set_err("prefill_gemm_idot: degenerate dims (M=%u N=%u K=%u)", M, N, K);
        return TOUKA_ERR_INVALID_ARG;
    }
    size_t w_bytes = 0;
    if (ckd_mul(&w_bytes, (size_t)M, (size_t)K) || ckd_mul(&w_bytes, w_bytes, sizeof(float))) {
        set_err("prefill_gemm_idot: M*K overflows");
        return TOUKA_ERR_RANGE;
    }
    size_t x_bytes = 0;
    if (ckd_mul(&x_bytes, (size_t)N, (size_t)K) || ckd_mul(&x_bytes, x_bytes, sizeof(float))) {
        set_err("prefill_gemm_idot: N*K overflows");
        return TOUKA_ERR_RANGE;
    }
    size_t o_bytes = 0;
    if (ckd_mul(&o_bytes, (size_t)N, (size_t)M) || ckd_mul(&o_bytes, o_bytes, sizeof(float))) {
        set_err("prefill_gemm_idot: N*M overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(out, 0, o_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(w_packed, 0, w_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x_q8, 0, x_bytes);
    if (st != TOUKA_OK) {
        return st;
    }

    const float *w = (const float *)cpu_buf_payload(w_packed);
    const float *xv = (const float *)cpu_buf_payload(x_q8);
    float *o = (float *)cpu_buf_payload(out);
    for (uint32_t n = 0; n < N; n++) {
        const float *xrow = xv + (size_t)n * K;
        float *orow = o + (size_t)n * M;
        for (uint32_t m = 0; m < M; m++) {
            float acc = 0.0f;
            const float *wrow = w + (size_t)m * K;
            for (uint32_t k = 0; k < K; k++) {
                acc += xrow[k] * wrow[k];
            }
            orow[m] = acc;
        }
    }
    return TOUKA_OK;
}

// REFERENCE attention oracle (GQA-3, single decode step): for each query head
// h, kv-head = h/3; scores s_t = dot(q[h], K[kv][t]) / sqrt(D) over the
// attended token range (sliding window unless is_global); stable softmax
// (max-subtraction); out[h] = Σ p_t * V[kv][t] in index order. All fp32,
// sequential accumulation (A1 oracle semantics). Buffer contract: cpu.h.
static touka_status_t cpu_attn_k8v4_gqa3(touka_buf_t out, touka_buf_t q, touka_buf_t k_cache,
                                         touka_buf_t v_cache, uint32_t num_kv_heads,
                                         uint32_t head_dim, uint32_t seq_len, uint32_t window_size,
                                         bool is_global, uint32_t stream_id) {
    if (stream_id != 0) {
        set_err("cpu backend has a single stream (got stream %u)", stream_id);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (num_kv_heads == 0 || head_dim == 0 || seq_len == 0) {
        set_err("attn_k8v4_gqa3: degenerate geometry (kv=%u D=%u S=%u)", num_kv_heads, head_dim,
                seq_len);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (!is_global && window_size == 0) {
        set_err("attn_k8v4_gqa3: sliding layer requires window_size > 0");
        return TOUKA_ERR_INVALID_ARG;
    }
    uint32_t hq = 0;
    if (ckd_mul(&hq, num_kv_heads, 3u)) {
        set_err("attn_k8v4_gqa3: head count overflows");
        return TOUKA_ERR_RANGE;
    }
    size_t q_bytes = 0;
    size_t kv_bytes = 0;
    if (ckd_mul(&q_bytes, (size_t)hq, (size_t)head_dim) ||
        ckd_mul(&q_bytes, q_bytes, sizeof(float)) ||
        ckd_mul(&kv_bytes, (size_t)num_kv_heads * (size_t)seq_len, (size_t)head_dim) ||
        ckd_mul(&kv_bytes, kv_bytes, sizeof(float))) {
        set_err("attn_k8v4_gqa3: geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(out, 0, q_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(q, 0, q_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(k_cache, 0, kv_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(v_cache, 0, kv_bytes);
    if (st != TOUKA_OK) {
        return st;
    }

    const uint32_t start = is_global ? 0u : (seq_len > window_size ? seq_len - window_size : 0u);
    const size_t attended = (size_t)seq_len - start;
    float *scores = (float *)malloc(attended * sizeof(float));
    if (scores == nullptr) {
        set_err("attn_k8v4_gqa3: out of memory (%zu score slots)", attended);
        return TOUKA_ERR_NOMEM;
    }

    const float *qp = (const float *)cpu_buf_payload(q);
    const float *kp = (const float *)cpu_buf_payload(k_cache);
    const float *vp = (const float *)cpu_buf_payload(v_cache);
    float *op = (float *)cpu_buf_payload(out);
    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t d = head_dim;

    for (uint32_t h = 0; h < hq; h++) {
        const uint32_t kvh = h / 3u;
        const float *qh = qp + (size_t)h * d;
        const float *kbase = kp + (size_t)kvh * (size_t)seq_len * d;
        const float *vbase = vp + (size_t)kvh * (size_t)seq_len * d;

        // pass 1: scores + max (sequential)
        float smax = -INFINITY;
        for (size_t t = 0; t < attended; t++) {
            const float *kt = kbase + (size_t)(start + t) * d;
            float acc = 0.0f;
            for (size_t j = 0; j < d; j++) {
                acc += qh[j] * kt[j];
            }
            acc *= scale;
            scores[t] = acc;
            if (acc > smax) {
                smax = acc;
            }
        }
        // pass 2: softmax denominator (sequential)
        float sum = 0.0f;
        for (size_t t = 0; t < attended; t++) {
            sum += expf(scores[t] - smax);
        }
        const float inv = 1.0f / sum;
        // pass 3: weighted value accumulation (index order)
        float *oh = op + (size_t)h * d;
        for (size_t j = 0; j < d; j++) {
            float acc = 0.0f;
            for (size_t t = 0; t < attended; t++) {
                const float p = expf(scores[t] - smax) * inv;
                acc += p * vbase[(size_t)(start + t) * d + j];
            }
            oh[j] = acc;
        }
    }
    free(scores);
    return TOUKA_OK;
}

static touka_status_t cpu_l18_hybrid_memory(touka_buf_t residual, touka_buf_t pkm_flash,
                                            touka_buf_t tree_flash, uint32_t token_pos,
                                            uint32_t stream_id) {
    (void)residual;
    (void)pkm_flash;
    (void)tree_flash;
    (void)token_pos;
    (void)stream_id;
    TOUKA_CPU_NOT_IMPL("l18_hybrid_memory");
}

// ---- vtable ---------------------------------------------------------------------------------

static const touka_tensor_ops_t g_cpu_ops = {
    .abi_version = TOUKA_TENSOR_ABI_VERSION,
    .struct_size = sizeof(touka_tensor_ops_t),
    .name = "cpu",
    .init = cpu_init,
    .shutdown = cpu_shutdown,
    .get_caps = cpu_get_caps,
    .vram_query = cpu_vram_query,
    .pinned_alloc = cpu_pinned_alloc,
    .pinned_free = cpu_pinned_free,
    .buf_alloc = cpu_buf_alloc,
    .buf_free = cpu_buf_free,
    .h2d_async = cpu_h2d,
    .d2h_async = cpu_d2h,
    .sync_stream = cpu_sync_stream,
    .last_error = cpu_last_error,
    .trellis_gemv = cpu_trellis_gemv,
    .trellis_moe_fused = cpu_trellis_moe_fused,
    .prefill_gemm_idot = cpu_prefill_gemm_idot,
    .attn_k8v4_gqa3 = cpu_attn_k8v4_gqa3,
    .l18_hybrid_memory = cpu_l18_hybrid_memory,
};

const touka_tensor_ops_t *touka_cpu_backend(void) {
    return &g_cpu_ops;
}

touka_status_t touka_cpu_backend_set_mode(touka_cpu_mode_t mode) {
    if (mode != TOUKA_CPU_MODE_REFERENCE && mode != TOUKA_CPU_MODE_NATIVE) {
        set_err("invalid cpu backend mode %d", (int)mode);
        return TOUKA_ERR_INVALID_ARG;
    }
    g_mode = mode;
    return TOUKA_OK;
}
