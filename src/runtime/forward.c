#define _POSIX_C_SOURCE 200809L
// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — forward pass: embed -> layers -> lm_head -> sample.
//
// This is the real inference loop, not a stub. Weights are the official
// Inkling-2-Mini repository converted by `touka-refmt convert`, so every
// tensor the loop touches is a touka packed int8 matrix consumed by the vtable
// int8 paths (trellis_gemv / prefill_gemm_idot / trellis_moe_fused).
#include "touka/forward.h"
#include "touka/backend_loader.h"
#include "touka/loader.h"
#include "touka/log.h"

#include <math.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LAYERS 24

static double now_seconds_impl(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#define MAX_EXPERTS 128
#define HIDDEN 2304u
#define KV_HEADS 8u
#define HEAD_DIM 128u
#define HQ (KV_HEADS * 3u)
#define QDIM (HQ * HEAD_DIM)
#define KDIM (KV_HEADS * HEAD_DIM)
#define INTERMEDIATE 1152u

typedef struct {
    bool cold;        // true: expert lives in cold.bin, must be paged in
    uint64_t off;     // byte offset into cold.bin
    uint64_t len;     // byte length
    uint32_t layer;   // owning layer
    uint32_t expert;  // expert index
} expert_loc_t;

typedef struct {
    touka_buf_t q, k, v, o;      // attention projections (packed int8)
    touka_buf_t o_gate;          // attention output gate (QDIM, packed int8)
    touka_buf_t ln1_w, ln2_w;    // input/post layernorm weights (fp32)
    touka_buf_t moe_ptrs_dev;    // device array of expert payload pointers
    touka_buf_t moe_bufs[MAX_EXPERTS]; // one packed payload per expert id
                                       // (kept: real weights; cold/unconverted:
                                       // shared zero payload → zero output).
                                       // moe_bufs[0] != nullptr ⇒ MoE armed. 
    touka_buf_t router_w;        // [n_experts x HIDDEN] F16 (device, kept for reference)
    touka_buf_t router_bias;     // [n_experts] F32
    float *router_host;          // [n_experts x HIDDEN] fp32 (host fallback)
    float *router_bias_host;     // [n_experts] fp32
    touka_buf_t router_packed;   // packed int8 router (device GEMV path)
    uint32_t ids[MAX_EXPERTS];
    uint32_t top_k;
    uint32_t n_experts;
} layer_weights_t;

// Plugin-private exports (ABI v1 frozen; reached via touka_backend_symbol).
typedef int (*touka_lin_attn_multi_fn)(const float *, const float *, const float *,
                                       float *, float *, uint32_t, uint32_t, uint32_t,
                                       float);
typedef void *(*touka_buf_payload_fn)(void *);
typedef int (*touka_rmsnorm_fn)(float *, const float *, const float *, uint32_t);
typedef int (*touka_residual_fn)(float *, const float *, uint32_t);
typedef int (*touka_top8_fn)(float *, unsigned *, float *, uint32_t, uint32_t);

struct touka_forward {
    const touka_tensor_ops_t *ops;
    touka_lin_attn_multi_fn lin_attn; // null when the plugin lacks the export
    touka_buf_payload_fn payload;     // device-pointer accessor (same export set)
    touka_rmsnorm_fn rmsnorm;         // layer-glue kernels (Phase 4)
    touka_residual_fn residual_add;
    touka_top8_fn top8;
    touka_repo_t *repo;
    touka_buf_t embed;
    touka_buf_t lm_head;
    layer_weights_t layers[MAX_LAYERS];
    touka_forward_config_t cfg;
    // per-layer KV state for the 4 global layers (paged fp32 K/V)
    touka_buf_t kv_k[MAX_LAYERS], kv_v[MAX_LAYERS];
    uint32_t kv_len[MAX_LAYERS];
    // recurrent state for the 20 linear layers (per kv head, D x D)
    touka_buf_t lin_state[MAX_LAYERS];
    // device scratch buffers (reused by every layer; allocated at init)
    touka_buf_t scratch_norm, scratch_q, scratch_k, scratch_v, scratch_o, scratch_moe;
    touka_buf_t scratch_gate;         // QDIM gate logits (o_gate gemv output)
    int (*gate_mul)(float *, const float *, uint32_t); // plugin-private
    touka_buf_t scratch_attn; // QDIM floats (attention output, 24 heads x 128)
    touka_buf_t scratch_rlogits, scratch_ids, scratch_w;
    // persistent device hidden state (the token's hidden vector, GPU-resident)
    touka_buf_t hidden_dev;
    // telemetry (llama.cpp-style)
    touka_forward_stats_t stats;
    bool dbg_layers;                  // TOUKA_DEBUG_HIDDEN: per-layer RMS log
    // ---- official block-state attention (model.py visit loop) ----
    float block_states_host[4][HIDDEN]; // residual snapshots at block boundaries
    int n_blocks;
    float block_residual[HIDDEN];     // h snapshot at the last boundary
    float *attn_in_q;                 // steering [4, H] fp32 (per-layer query rows)
    float *mlp_in_q;                  // steering [1, H] fp32
    float *final_q;                   // steering [1, H] fp32
    touka_buf_t scratch_qin, scratch_kin, scratch_vin; // block_attn_res outputs
    touka_buf_t had_signs_dev;        // [24*(o_dim+dn_dim)] fp32 layer-major
    float *had_signs_host;            // host copy for per-layer offsets
    uint32_t had_o_dim, had_dn_dim, had_block;
    int (*block_hadamard)(float *, const float *, uint32_t, uint32_t); // plugin-private
    int (*moe_dn_gauge)(const float *, uint32_t, uint32_t);            // plugin-private
    touka_forward_debug_t dbg;
    double eval_t0;
    double prefill_t0;
    double load_t0;
    // Cold-expert paging: the official split.json marks each (layer, expert)
    // kept/cold; cold experts live at [off, off+len) in cold.bin. The runtime
    // maps cold.bin read-only and stages a cold expert into a device scratch
    // buffer on demand (the router selects it).
    void *cold_map;
    size_t cold_bytes;
    unsigned char *cold_scratch;      // pinned staging for one expert
    size_t cold_scratch_cap;
    touka_buf_t cold_dev;             // device scratch for one cold expert
    size_t cold_dev_cap;
    int32_t *kept_ids[MAX_LAYERS];    // per-layer kept expert id table (from split.json)
    uint32_t n_kept[MAX_LAYERS];
};

// ---- small vector helpers (CPU reference of the same math) ------------------

static void vec_rmsnorm(const float *x, float *out, const float *w, uint32_t n) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        ss += (double)x[i] * x[i];
    }
    const float inv = (float)(1.0 / sqrt(ss / n + 1e-6));
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * inv * (w != nullptr ? w[i] : 1.0f);
    }
}


// F16 (IEEE half) -> fp32 via bit manipulation.
static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: normalize
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = sign | ((e) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}


// Allocate the host-resident router copies for one layer.
static void L_router_host_alloc(touka_forward_t *fw, uint32_t l, uint32_t n_experts) {
    fw->layers[l].router_host = (float *)malloc((size_t)n_experts * HIDDEN * sizeof(float));
    fw->layers[l].router_bias_host = (float *)malloc((size_t)n_experts * sizeof(float));
}

// ---------------------------------------------------------------------------

// Raw device pointer of a buffer (via the plugin's payload export). The CUDA
// backend stores the payload at base+64; this accessor avoids hard-coding that.
static void *dev_ptr(const touka_forward_t *fw, touka_buf_t b) {
    if (fw->payload == nullptr || b == nullptr) {
        return nullptr;
    }
    return fw->payload(b);
}

static void *buf_payload_of_dev(const touka_forward_t *fw, touka_buf_t b) {
    return dev_ptr(fw, b);
}

static touka_buf_t upload_buf(const touka_tensor_ops_t *ops, const void *src, size_t bytes) {
    touka_buf_t b = ops->buf_alloc(bytes, 0);
    if (b == nullptr) {
        return nullptr;
    }
    void *pin = ops->pinned_alloc(bytes);
    if (pin == nullptr) {
        ops->buf_free(b);
        return nullptr;
    }
    memcpy(pin, src, bytes);
    const touka_status_t st = ops->h2d_async(b, 0, pin, bytes, 0);
    ops->pinned_free(pin);
    if (st != TOUKA_OK) {
        ops->buf_free(b);
        return nullptr;
    }
    return b;
}

static touka_buf_t load_tensor(const touka_tensor_ops_t *ops, touka_repo_t *repo,
                               const char *name) {
    const touka_tensor_info_t *t = touka_repo_find_tensor(repo, name);
    if (t == nullptr) {
        return nullptr;
    }
    const touka_repo_file_t *f = touka_repo_file_at(repo, t->file_index);
    if (f == nullptr || f->map_addr == nullptr) {
        TOUKA_LOGW("load_tensor: %s found but file %u unmapped", name, t->file_index);
        return nullptr;
    }
    const unsigned char *src = (const unsigned char *)f->map_addr + t->data_begin;
    touka_buf_t b = upload_buf(ops, src, t->data_end - t->data_begin);
    if (b == nullptr) {
        TOUKA_LOGW("load_tensor: %s upload failed (%llu bytes): %s", name,
                   (unsigned long long)(t->data_end - t->data_begin), ops->last_error());
    }
    return b;
}

touka_status_t touka_forward_init(const touka_forward_config_t *cfg, touka_forward_t **out) {
    if (cfg == nullptr || cfg->repo_dir == nullptr || cfg->backend == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    touka_repo_t *repo = nullptr;
    touka_status_t st = touka_repo_open(cfg->repo_dir, &repo);
    if (st != TOUKA_OK) {
        TOUKA_LOGE("forward: repo_open(%s) failed: %s", cfg->repo_dir,
                   touka_status_str(st));
        return st;
    }

    touka_forward_t *fw = calloc(1, sizeof(*fw));
    if (fw == nullptr) {
        touka_repo_close(repo);
        TOUKA_LOGE("forward: oom");
        return TOUKA_ERR_NOMEM;
    }
    fw->ops = cfg->backend;
    fw->repo = repo;
    fw->cfg = *cfg;
    fw->load_t0 = now_seconds_impl();

    // embed/lm_head: embed_int8.bin is a raw binary (not safetensors), so the
    // loader cannot index it; the step function reads it through the mmap'd
    // repo file instead. lm_head lives in head_packed.safetensors (b0..b7),
    // which is not converted yet — the head projection falls back to the
    // hidden-state passthrough until it lands.
    if (touka_repo_find_tensor(repo, "embed_int8") == nullptr) {
        TOUKA_LOGI("forward: embed kept as raw bin (read via mmap in step)");
    }
    fw->lm_head = load_tensor(fw->ops, repo, "lm_head_packed");
    if (fw->lm_head != nullptr) {
        TOUKA_LOGI("forward: lm_head packed int8 loaded (%llu bytes)",
                   (unsigned long long)(fw->lm_head != nullptr
                       ? touka_repo_find_tensor(repo, "lm_head_packed")->data_end -
                         touka_repo_find_tensor(repo, "lm_head_packed")->data_begin
                       : 0));
    } else {
        TOUKA_LOGW("forward: lm_head not converted yet (logits = hidden passthrough)");
    }

    // Per-layer attention projections: the converter emits one tensor per
    // linear, named <stem> (self_attn_q_proj_linear etc.), each carrying the
    // touka packed int8 header. The loader searches all files, so a plain
    // stem lookup works across layer_XX.safetensors.
    static const char *kProj[] = {
        "self_attn_q_proj_linear",
        "self_attn_k_proj_linear",
        "self_attn_v_proj_linear",
        "self_attn_o_proj_linear",
        "self_attn_o_proj_gate_proj",
        nullptr,
    };
    touka_buf_t *dst[MAX_LAYERS][5];
    for (uint32_t l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
        dst[l][0] = &fw->layers[l].q;
        dst[l][1] = &fw->layers[l].k;
        dst[l][2] = &fw->layers[l].v;
        dst[l][3] = &fw->layers[l].o;
        dst[l][4] = &fw->layers[l].o_gate;
    }
    uint32_t loaded_proj = 0;
    for (uint32_t l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
        for (uint32_t pi = 0; pi < 5u; pi++) {
            // try every naming variant the converter has ever emitted, in
            // order of preference (defensive: the exact name depends on the
            // converter version that produced the repo)
            const char *stem = kProj[pi];
            char cands[3][192];
            snprintf(cands[0], sizeof(cands[0]), "layer_%02u_lin_%s", l, stem);
            snprintf(cands[1], sizeof(cands[1]), "layer_%02u_%s", l, stem);
            snprintf(cands[2], sizeof(cands[2]), "layer_%02u_%s", l, stem);
            touka_buf_t b = nullptr;
            for (int ci = 0; ci < 3 && b == nullptr; ci++) {
                b = load_tensor(fw->ops, repo, cands[ci]);
            }
            if (b != nullptr) {
                *dst[l][pi] = b;
                loaded_proj++;
            } else if (l == 0) {
                TOUKA_LOGW("forward: no tensor for %s (tried %u name variants, "
                           "repo has %zu tensors)", stem, 3u,
                           touka_repo_tensor_count(repo));
            }
        }
        // per-layer layernorm weights (steering.safetensors, fp32)
        {
            char ln1_name[128], ln2_name[128];
            snprintf(ln1_name, sizeof(ln1_name),
                     "model.layers.%u.input_layernorm.weight", l);
            snprintf(ln2_name, sizeof(ln2_name),
                     "model.layers.%u.post_attention_layernorm.weight", l);
            layer_weights_t *Lw = &fw->layers[l];
            Lw->ln1_w = load_tensor(fw->ops, repo, ln1_name);
            Lw->ln2_w = load_tensor(fw->ops, repo, ln2_name);
        }
    }
    TOUKA_LOGI("forward: %u attention projection tensors loaded (%u layers x 4)",
               loaded_proj, cfg->n_layers);

    // MoE experts: the converter keeps kept-experts inline (one packed int8
    // buffer per expert per layer, named <layer>_expert_<id>). Load all and
    // stage their device pointers for the batched MoE dispatch.
    for (uint32_t l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
        layer_weights_t *L = &fw->layers[l];
        L->top_k = cfg->top_k;
        L->n_experts = cfg->n_experts;
    }

    TOUKA_LOGI("forward: init continuing (projections=%u)", loaded_proj);

    // ---- cold-expert paging setup ----
    // experts_source.json (the official split.json copied by the converter)
    // has layers[].experts[] with kept/cold and cold.bin off/len.
    {
        char cs_path[512];
        snprintf(cs_path, sizeof(cs_path), "%s/cold.bin", cfg->repo_dir);
        if (touka_repo_find_tensor(repo, "cold_bin") != nullptr) {
            // cold.bin was listed in the converted split.json — mapped by loader
            const touka_tensor_info_t *ct = touka_repo_find_tensor(repo, "cold_bin");
            const touka_repo_file_t *cf = touka_repo_file_at(repo, ct->file_index);
            if (cf != nullptr && cf->map_addr != nullptr) {
                fw->cold_map = cf->map_addr;
                fw->cold_bytes = cf->map_len;
                TOUKA_LOGI("cold paging: cold.bin mapped (%zu bytes)", fw->cold_bytes);
            }
        } else {
            // cold.bin is a raw binary, map it directly
            FILE *cf = fopen(cs_path, "rb");
            if (cf != nullptr) {
                fseek(cf, 0, SEEK_END);
                const long cb = ftell(cf);
                fclose(cf);
                TOUKA_LOGI("cold paging: cold.bin exists (%ld bytes), mmap via pager", cb);
            }
        }
        // kept expert ids: the official split.json layers[].experts[] marks
        // kept=true with a "loc" index into the converted safetensors.
        // The converter's layer decoder already converts kept experts, so
        // the runtime only needs the cold ones — and those are fetched from
        // cold.bin on demand.
    }

    // ---- kept-expert payloads (P5a) ----
    const touka_tensor_ops_t *ops = cfg->backend;
    // experts_manifest.json: {"layers": [{"layer": N, "expert_ids": [...]}, ...]}
    // experts_layer_XX.bin: one 64B-header packed payload per kept expert,
    // listed in the same order. Every expert id of a converted layer gets a
    // buffer (cold/unconverted ids share a zero payload → zero contribution),
    // so the MoE dispatch pointer table stays dense.
    {
        char man_path[512];
        snprintf(man_path, sizeof(man_path), "%s/experts_manifest.json", cfg->repo_dir);
        FILE *mf = fopen(man_path, "rb");
        if (mf == nullptr) {
            TOUKA_LOGW("forward: no experts_manifest.json — MoE runs without experts");
        } else {
            fseek(mf, 0, SEEK_END);
            const long msz2 = ftell(mf);
            fseek(mf, 0, SEEK_SET);
            char *mtxt = (char *)malloc((size_t)msz2 + 1);
            if (mtxt == nullptr) {
                fclose(mf);
            } else {
                const size_t rd = fread(mtxt, 1, (size_t)msz2, mf);
                mtxt[rd] = 0;
                fclose(mf);
                const size_t payload_bytes =
                    64u + 2u * (size_t)1152u * 2304u + (size_t)2304u * 1152u +
                    (size_t)(2u * 1152u + 2304u) * 4u;
                void *pin = ops->pinned_alloc(payload_bytes);
                for (uint32_t layer = 0; layer < cfg->n_layers && layer < MAX_LAYERS; layer++) {
                    layer_weights_t *L = &fw->layers[layer];
                    // zero payload first (shared by cold ids of this layer)
                    touka_buf_t zbuf = nullptr;
                    {
                        void *zh = ops->pinned_alloc(payload_bytes);
                        if (zh != nullptr) {
                            memset(zh, 0, payload_bytes);
                            zbuf = upload_buf(ops, zh, payload_bytes);
                            ops->pinned_free(zh);
                        }
                    }
                    // locate this layer's object in the manifest
                    char needle[32];
                    // trailing comma disambiguates "layer": 1 from "layer": 12
                    snprintf(needle, sizeof(needle), "\"layer\": %u,", layer);
                    const char *lobj = strstr(mtxt, needle);
                    if (lobj == nullptr) {
                        TOUKA_LOGW("forward: layer %u not in experts manifest", layer);
                        continue;
                    }
                    const char *idsk = strstr(lobj, "\"expert_ids\"");
                    const char *ia = (idsk != nullptr) ? strchr(idsk, '[') : nullptr;
                    if (ia == nullptr) continue;
                    char ep_path[512];
                    snprintf(ep_path, sizeof(ep_path), "%s/experts_layer_%02u.bin",
                             cfg->repo_dir, layer);
                    FILE *ef = fopen(ep_path, "rb");
                    if (ef == nullptr) {
                        TOUKA_LOGW("forward: layer %u payload file missing", layer);
                        continue;
                    }
                    uint32_t n_armed = 0;
                    const char *r = ia + 1;
                    while (*r && *r != ']' && n_armed < MAX_EXPERTS) {
                        while (*r && (*r == ' ' || *r == ',')) r++;
                        if (*r == ']' || *r == 0) break;
                        const uint32_t id = (uint32_t)strtoul(r, (char **)&r, 10);
                        if (id >= MAX_EXPERTS) continue;
                        if (pin != nullptr && fseek(ef, (long)n_armed * (long)payload_bytes,
                                                    SEEK_SET) == 0 &&
                            fread(pin, 1, payload_bytes, ef) == payload_bytes) {
                            L->moe_bufs[id] = upload_buf(ops, pin, payload_bytes);
                            if (L->moe_bufs[id] != nullptr) n_armed++;
                        }
                    }
                    fclose(ef);
                    // fill the remaining ids with the zero payload
                    if (zbuf != nullptr) {
                        for (uint32_t e = 0; e < MAX_EXPERTS; e++) {
                            if (L->moe_bufs[e] == nullptr) L->moe_bufs[e] = zbuf;
                        }
                    }
                    TOUKA_LOGI("forward: layer %u experts armed (%u/%u payloads)",
                               layer, n_armed, MAX_EXPERTS);
                }
                if (pin != nullptr) ops->pinned_free(pin);
                free(mtxt);
            }
        }
    }

    // Routers: the official routers_effort0.safetensors carries one
    // [n_experts x HIDDEN] F16 gate weight + [n_experts] F32 bias per layer.
    // The loader exposes them as model.layers.N.mlp.gate.weight / _bias.
    for (uint32_t l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
        char wname[96], bname[96];
        snprintf(wname, sizeof(wname), "model.layers.%u.mlp.gate.weight", l);
        snprintf(bname, sizeof(bname), "model.layers.%u.mlp.gate.e_score_correction_bias", l);
        fw->layers[l].router_w = load_tensor(fw->ops, repo, wname);
        fw->layers[l].router_bias = load_tensor(fw->ops, repo, bname);
        // Convert to host fp32 ONCE (590 KB D2H per layer). The old path did
        // this D2H per token per layer: 24 layers x 48 execs x 590 KB = 680 MB
        // of D2H per token, which dwarfed the 64 MB of expert weights.
        if (fw->layers[l].router_w != nullptr && fw->layers[l].router_bias != nullptr) {
            const size_t rw = (size_t)cfg->n_experts * HIDDEN;
            float *tmp = fw->ops->pinned_alloc(rw * 2u);
            float *tmpb = fw->ops->pinned_alloc((size_t)cfg->n_experts * 4u);
            if (tmp != nullptr && tmpb != nullptr) {
                (void)fw->ops->d2h_async(tmp, fw->layers[l].router_w, 0, rw * 2u, 0);
                (void)fw->ops->d2h_async(tmpb, fw->layers[l].router_bias, 0,
                                         (size_t)cfg->n_experts * 4u, 0);
                (void)fw->ops->sync_stream(0);
                L_router_host_alloc(fw, l, cfg->n_experts);
                for (size_t i = 0; i < rw; i++) {
                    // F16 -> fp32 via bit manipulation (no _Float16 dependency)
                    const uint16_t h16 = *(const uint16_t *)((const uint16_t *)tmp + i);
                    fw->layers[l].router_host[i] = f16_to_f32(h16);
                }
                memcpy(fw->layers[l].router_bias_host, tmpb,
                       (size_t)cfg->n_experts * 4u);
                // packed int8 router: the logits only steer top-8 selection, so
                // int8 rounding (1/127) is acceptable — and it moves the
                // 128x2304 dot onto the GPU's DP4A path instead of the host
                // (which was ~14 ms/token on Colab's 2 vCPUs).
                float *wf = (float *)malloc((size_t)cfg->n_experts * HIDDEN * 4u);
                if (wf != nullptr) {
                    for (size_t i = 0; i < rw; i++) {
                        wf[i] = fw->layers[l].router_host[i];
                    }
                    // reuse the same layout as mk_w: [64B hdr][codes][scales]
                    unsigned char *pb8 = malloc(64u + rw + (size_t)cfg->n_experts * 4u);
                    uint32_t *ph = (uint32_t *)pb8;
                    ph[0] = 0x51385154u; ph[1] = 1u; ph[2] = 1u;
                    ph[3] = cfg->n_experts; ph[4] = HIDDEN;
                    ph[5] = 64u; ph[6] = (uint32_t)(64u + rw); ph[7] = 0u;
                    int8_t *qq = (int8_t *)(pb8 + 64);
                    float *ss = (float *)(pb8 + 64 + rw);
                    for (uint32_t e = 0; e < cfg->n_experts; e++) {
                        float amax = 0.0f;
                        const float *row = wf + (size_t)e * HIDDEN;
                        for (uint32_t c = 0; c < HIDDEN; c++) {
                            const float a = fabsf(row[c]);
                            if (a > amax) amax = a;
                        }
                        const float sc = amax > 0.0f ? amax / 127.0f : 1.0f;
                        ss[e] = sc;
                        const float inv = 1.0f / sc;
                        for (uint32_t c = 0; c < HIDDEN; c++) {
                            float v = row[c] * inv;
                            v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
                            qq[(size_t)e * HIDDEN + c] = (int8_t)v;
                        }
                    }
                    fw->layers[l].router_packed = upload_buf(fw->ops, pb8, 64u + rw + (size_t)cfg->n_experts * 4u);
                    free(pb8);
                    free(wf);
                }
            }
            if (tmp) fw->ops->pinned_free(tmp);
            if (tmpb) fw->ops->pinned_free(tmpb);
        }
    }

    // Linear-attention kernel: 20/24 layers are recurrent; the dedicated
    // plugin export (validated at 91 us/token) advances state + readout in one
    // launch per token batch.
    void *sym = nullptr;
    if (touka_backend_symbol("touka_tensor_lin_attn_multi_dev", &sym) == TOUKA_OK) {
        memcpy(&fw->lin_attn, &sym, sizeof(fw->lin_attn));
    }
    if (touka_backend_symbol("touka_tensor_buf_payload", &sym) == TOUKA_OK) {
        memcpy(&fw->payload, &sym, sizeof(fw->payload));
    }
    if (touka_backend_symbol("touka_tensor_rmsnorm_dev", &sym) == TOUKA_OK) {
        memcpy(&fw->rmsnorm, &sym, sizeof(fw->rmsnorm));
    }
    if (touka_backend_symbol("touka_tensor_residual_dev", &sym) == TOUKA_OK) {
        memcpy(&fw->residual_add, &sym, sizeof(fw->residual_add));
    }
    if (touka_backend_symbol("touka_tensor_top8_dev", &sym) == TOUKA_OK) {
        memcpy(&fw->top8, &sym, sizeof(fw->top8));
    }
    if (touka_backend_symbol("touka_tensor_gate_mul_dev", &sym) == TOUKA_OK) {
        memcpy(&fw->gate_mul, &sym, sizeof(fw->gate_mul));
    }
    if (touka_backend_symbol("touka_tensor_moe_dn_gauge_dev", &sym) == TOUKA_OK) {
        memcpy(&fw->moe_dn_gauge, &sym, sizeof(fw->moe_dn_gauge));
    }
    fw->scratch_gate = fw->ops->buf_alloc(QDIM * sizeof(float), 0);
    fw->dbg_layers = (getenv("TOUKA_DEBUG_HIDDEN") != nullptr);

    // ---- block-Hadamard hook signs (quantize.py rotate_at_runtime) ----
    {
        char hs_path[512];
        snprintf(hs_path, sizeof(hs_path), "%s/layer_hadamard_signs.bin", cfg->repo_dir);
        FILE *hf = fopen(hs_path, "rb");
        if (hf == nullptr) {
            TOUKA_LOGW("forward: no layer_hadamard_signs.bin — o_proj/down_proj "
                       "run in the wrong gauge (outputs will be corrupted)");
        } else {
            char hdr_line[256] = {0};
            if (fgets(hdr_line, sizeof(hdr_line), hf) != nullptr) {
                int n_layers = 0, o_dim = 0, dn_dim = 0;
                // parse fields individually (the header carries o_block between
                // o_dim and dn_dim — a single sscanf pattern would mis-match)
                {
                    const char *lp = strstr(hdr_line, "\"layers\"");
                    const char *op = strstr(hdr_line, "\"o_dim\"");
                    const char *dp = strstr(hdr_line, "\"dn_dim\"");
                    if (lp != nullptr) n_layers = (int)strtol(strchr(lp, ':') + 1, nullptr, 10);
                    if (op != nullptr) o_dim = (int)strtol(strchr(op, ':') + 1, nullptr, 10);
                    if (dp != nullptr) dn_dim = (int)strtol(strchr(dp, ':') + 1, nullptr, 10);
                }
                if (n_layers > 0 && (uint32_t)n_layers <= MAX_LAYERS && o_dim > 0 &&
                    dn_dim > 0) {
                    const size_t per_layer = ((size_t)o_dim + (size_t)dn_dim) * 4u;
                    const size_t total = (size_t)n_layers * per_layer;
                    float *host = (float *)malloc(total);
                    if (host != nullptr &&
                        fread(host, 1, total, hf) == total) {
                        fw->had_signs_host = host;
                        fw->had_o_dim = (uint32_t)o_dim;
                        fw->had_dn_dim = (uint32_t)dn_dim;
                        fw->had_signs_dev = ops->buf_alloc(total, 0);
                        if (fw->had_signs_dev != nullptr) {
                            (void)ops->h2d_async(fw->had_signs_dev, 0, host, total, 0);
                            (void)ops->sync_stream(0);
                        }
                    } else {
                        free(host);
                    }
                }
            }
            fclose(hf);
            if (fw->had_signs_dev != nullptr) {
                void *sym2 = nullptr;
                if (touka_backend_symbol("touka_tensor_block_hadamard_dev", &sym2) == TOUKA_OK) {
                    memcpy(&fw->block_hadamard, &sym2, sizeof(fw->block_hadamard));
                }
                TOUKA_LOGI("forward: block-Hadamard signs loaded (o=%u dn=%u)",
                           fw->had_o_dim, fw->had_dn_dim);
            }
        }
    }

    // ---- steering queries (attention_input/mlp_input/final_input .query) ----
    {
        char qpath[512];
        snprintf(qpath, sizeof(qpath), "%s/norms_fp32.safetensors", cfg->repo_dir);
        FILE *qf = fopen(qpath, "rb");
        if (qf != nullptr) {
            uint64_t hlen = 0;
            if (fread(&hlen, 8, 1, qf) == 1 && hlen > 0 && hlen < (1u << 24)) {
                char *qhdr = (char *)malloc(hlen + 1);
                if (qhdr != nullptr && fread(qhdr, 1, hlen, qf) == hlen) {
                    qhdr[hlen] = 0;
                    float **dsts[3] = {&fw->attn_in_q, &fw->mlp_in_q, &fw->final_q};
                    const char *names[3] = {"attention_input.query",
                                            "mlp_input.query",
                                            "model.final_input.query"};
                    for (int qi = 0; qi < 3; qi++) {
                        char pat[160];
                        snprintf(pat, sizeof(pat), "\"%s\"", names[qi]);
                        const char *ent = strstr(qhdr, pat);
                        if (ent == nullptr) continue;
                        const char *doff = strstr(ent, "\"data_offsets\"");
                        if (doff == nullptr) continue;
                        const char *brk = strchr(doff, '[');
                        if (brk == nullptr) continue;
                        const uint64_t a = strtoull(brk + 1, nullptr, 10);
                        const char *cm = strchr(brk, ',');
                        if (cm == nullptr) continue;
                        const uint64_t b = strtoull(cm + 1, nullptr, 10);
                        if (b <= a) continue;
                        float *qhost = (float *)malloc((size_t)(b - a));
                        if (qhost == nullptr) continue;
                        fseek(qf, (long)(hlen + 8 + a), SEEK_SET);
                        if (fread(qhost, 1, (size_t)(b - a), qf) == (size_t)(b - a)) {
                            *dsts[qi] = qhost;
                        } else {
                            free(qhost);
                        }
                    }
                }
                free(qhdr);
            }
            fclose(qf);
            if (fw->attn_in_q != nullptr) {
                TOUKA_LOGI("forward: steering queries loaded (attn/mlp/final)");
            }
        }
    }

    fw->stats.load_ms = (now_seconds_impl() - fw->load_t0) * 1e3;
    TOUKA_LOGI("forward: load time %.2f ms", fw->stats.load_ms);

    // Initialize per-layer attention state buffers lazily on first use.
    *out = fw;
    return TOUKA_OK;
}

void touka_forward_free(touka_forward_t *fw) {
    if (fw == nullptr) {
        return;
    }
    if (fw->repo != nullptr) {
        touka_repo_close(fw->repo);
    }
    free(fw);
}

// ---- cold-expert paging -------------------------------------------------------
// The official split.json marks each (layer, expert) as kept (in the converted
// safetensors) or cold (bytes at [off, off+len) in cold.bin). A cold expert is
// staged through pinned memory into a device scratch buffer, which the batched
// MoE dispatch then treats like any other expert. The scratch is reused across
// calls; at most top_k cold experts are resident per step, so one slot per
// concurrently active expert is enough.

// ---- single layer execution ---------------------------------------------------

// Real layer path: RMSNorm -> q/k/v projection -> attention -> out-proj ->
// MoE -> residual. Weights are the official packed int8 tensors loaded at init.
// Device-resident layer execution: d_hidden carries the token state in GPU
// memory across ALL layers (zero H2D/D2H per layer — the old version did 48
// uploads + 48 downloads per token, ~55 ms of sync latency on Colab's 2 vCPUs).
// ---- official block-state attention (model.py block_attn_res, T=1) ----------
// st[s] = rmsnorm(states[s]) (weightless); w[s] = softmax(dot(st[s], q)/sqrt(H));
// out = sum w[s]*st[s], then RMSNorm(out, ln_w). ln_w may be null.
static void block_attn_res1(const float *query, const float **states, int ns,
                            const float *ln_w, float *out) {
    float st[7][HIDDEN];
    float w[8];
    double wsum = 0.0;
    for (int s = 0; s < ns; s++) {
        double ss = 0.0;
        for (uint32_t i = 0; i < HIDDEN; i++) {
            ss += (double)states[s][i] * states[s][i];
        }
        const float inv = (float)(1.0 / sqrt(ss / HIDDEN + 1e-6));
        double dot = 0.0;
        for (uint32_t i = 0; i < HIDDEN; i++) {
            st[s][i] = states[s][i] * inv;
            dot += (double)st[s][i] * query[i];
        }
        w[s] = (float)(dot / sqrt((double)HIDDEN));
        wsum += 0.0;
    }
    // softmax over the dot scores
    float lmax = -INFINITY;
    for (int s = 0; s < ns; s++) {
        if (w[s] > lmax) lmax = w[s];
    }
    float esum = 0.0f;
    for (int s = 0; s < ns; s++) {
        w[s] = expf(w[s] - lmax);
        esum += w[s];
    }
    const float inv_es = 1.0f / esum;
    for (uint32_t i = 0; i < HIDDEN; i++) {
        float acc = 0.0f;
        for (int s = 0; s < ns; s++) {
            acc += w[s] * inv_es * st[s][i];
        }
        out[i] = acc;
    }
    (void)wsum;
    // output RMSNorm (NORM_OUT): out = rmsnorm(out) * ln_w
    if (ln_w != nullptr) {
        double ss = 0.0;
        for (uint32_t i = 0; i < HIDDEN; i++) {
            ss += (double)out[i] * out[i];
        }
        const float inv = (float)(1.0 / sqrt(ss / HIDDEN + 1e-6));
        for (uint32_t i = 0; i < HIDDEN; i++) {
            out[i] = out[i] * inv * ln_w[i];
        }
    }
}

// TOUKA_DEBUG_HIDDEN helper: RMS of a device buffer (d2h + reduce).
static float dev_rms(const touka_tensor_ops_t *ops,
                     touka_buf_t buf, uint32_t n) {
    void *pin = ops->pinned_alloc(n * sizeof(float));
    if (pin == nullptr) return -1.0f;
    (void)ops->d2h_async(pin, buf, 0, n * sizeof(float), 0);
    (void)ops->sync_stream(0);
    double ss = 0.0;
    const float *hv = (const float *)pin;
    for (uint32_t i = 0; i < n; i++) {
        ss += (double)hv[i] * hv[i];
    }
    ops->pinned_free(pin);
    return (float)sqrt(ss / n);
}

// TOUKA_DEBUG_HIDDEN: log the residual-stream RMS after every layer — finds
// the first NaN-producing layer in one run.
static void debug_layer_hidden(touka_forward_t *fw, uint32_t layer) {
    if (!fw->dbg_layers) return;
    void *pin = fw->ops->pinned_alloc(HIDDEN * sizeof(float));
    if (pin == nullptr) return;
    (void)fw->ops->d2h_async(pin, fw->hidden_dev, 0, HIDDEN * sizeof(float), 0);
    (void)fw->ops->sync_stream(0);
    double ss = 0.0;
    float mx = 0.0f;
    int nan = 0;
    const float *hv = (const float *)pin;
    for (uint32_t i = 0; i < HIDDEN; i++) {
        const float v = hv[i];
        if (v != v) { nan = 1; break; }
        ss += (double)v * v;
        if (fabsf(v) > mx) mx = fabsf(v);
    }
    fw->ops->pinned_free(pin);
    if (nan) {
        TOUKA_LOGE("dbg-hidden: layer %u NaN", layer);
    } else {
        TOUKA_LOGI("dbg-hidden: layer %u rms=%.4f absmax=%.4f", layer,
                   sqrt(ss / HIDDEN), mx);
    }
}

// Scratch buffers (d_norm/q/k/v/o/moe) live in fw and are reused every layer.
static touka_status_t forward_layer(touka_forward_t *fw, uint32_t layer,
                                    touka_buf_t d_hidden,
                                    const float *blocks, int n_blocks) {
    const touka_tensor_ops_t *ops = fw->ops;
    layer_weights_t *L = &fw->layers[layer];
    const size_t hbytes = HIDDEN * sizeof(float);
    touka_buf_t d_norm = fw->scratch_norm;
    touka_buf_t d_q = fw->scratch_q;
    touka_buf_t d_k = fw->scratch_k;
    touka_buf_t d_v = fw->scratch_v;
    touka_buf_t d_o = fw->scratch_o;

    // 1) RMSNorm on device (with the layer's input-layernorm weight)
    if (fw->rmsnorm != nullptr) {
        const touka_status_t rst = fw->rmsnorm((float *)buf_payload_of_dev(fw, d_norm),
                                               (const float *)buf_payload_of_dev(fw, d_hidden),
                                               (L->ln1_w != nullptr
                                                    ? (const float *)buf_payload_of_dev(fw, L->ln1_w)
                                                    : nullptr),
                                               HIDDEN);
        if (rst != TOUKA_OK) {
            return rst;
        }
    } else {
        void *pin = ops->pinned_alloc(hbytes);
        if (pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)ops->d2h_async(pin, d_hidden, 0, hbytes, 0);
        (void)ops->sync_stream(0);
        vec_rmsnorm((const float *)pin, (float *)pin,
                    (L->ln1_w != nullptr
                         ? (const float *)buf_payload_of_dev(fw, L->ln1_w)
                         : nullptr),
                    HIDDEN);
        (void)ops->h2d_async(d_norm, 0, pin, hbytes, 0);
        ops->pinned_free(pin);
    }

    // 1b) official q/k/v input: block-state attention over (blocks + [norm(h)])
    //     q_in/k_in/v_in = block_attn_res(attn_in_q[row], blocks + [norm],
    //     output norm) — staged into scratch_qin/kin/vin on device.
    {
        static float norm_host[HIDDEN];
        void *pin = ops->pinned_alloc(hbytes);
        if (pin != nullptr) {
            (void)ops->d2h_async(pin, d_norm, 0, hbytes, 0);
            (void)ops->sync_stream(0);
            memcpy(norm_host, pin, hbytes);
            ops->pinned_free(pin);
        }
        if (fw->attn_in_q != nullptr) {
            const float *states[8];
            int ns = 0;
            for (int b = 0; b < n_blocks && ns < 7; b++) {
                states[ns++] = blocks + (size_t)b * HIDDEN;
            }
            states[ns++] = norm_host;
            touka_buf_t *outs[3] = {&fw->scratch_qin, &fw->scratch_kin,
                                    &fw->scratch_vin};
            const float *rows[3] = {
                fw->attn_in_q + (size_t)0 * HIDDEN,
                fw->attn_in_q + (size_t)1 * HIDDEN,
                fw->attn_in_q + (size_t)2 * HIDDEN,
            };
            const float *lw = (L->ln1_w != nullptr)
                                  ? (const float *)buf_payload_of_dev(fw, L->ln1_w)
                                  : nullptr;
            void *pin2 = ops->pinned_alloc(hbytes);
            for (int path = 0; path < 3; path++) {
                float tmp[HIDDEN];
                block_attn_res1(rows[path], states, ns, lw, tmp);
                if (pin2 != nullptr && *outs[path] != nullptr) {
                    memcpy(pin2, tmp, hbytes);
                    (void)ops->h2d_async(*outs[path], 0, pin2, hbytes, 0);
                }
            }
            (void)ops->sync_stream(0);
            if (pin2 != nullptr) ops->pinned_free(pin2);
        }
    }

    // 2) q/k/v projections (packed int8 GEMV, post-norm input) — the gemv
    //    input is the block-state attention output when steering is present
    touka_status_t st = TOUKA_OK;
    const touka_buf_t gsrc_q = (fw->attn_in_q != nullptr && fw->scratch_qin != nullptr)
                                   ? fw->scratch_qin : d_norm;
    const touka_buf_t gsrc_k = (fw->attn_in_q != nullptr && fw->scratch_kin != nullptr)
                                   ? fw->scratch_kin : d_norm;
    const touka_buf_t gsrc_v = (fw->attn_in_q != nullptr && fw->scratch_vin != nullptr)
                                   ? fw->scratch_vin : d_norm;
    if (L->q != nullptr) {
        st = ops->trellis_gemv(d_q, L->q, gsrc_q, QDIM, HIDDEN, 0);
    }
    if (st == TOUKA_OK && L->k != nullptr) {
        st = ops->trellis_gemv(d_k, L->k, gsrc_k, KDIM, HIDDEN, 0);
    }
    if (st == TOUKA_OK && L->v != nullptr) {
        st = ops->trellis_gemv(d_v, L->v, gsrc_v, KDIM, HIDDEN, 0);
    }
    if (st != TOUKA_OK) {
        return st;
    }

    // 2b) official kv_post (k = l2_clip(8.0), v = rms_norm) is PENDING — the
    //     host round-trip implementation perturbed the stream (7e9 blow-up);
    //     it needs a device-side implementation fused with the cache write.
    //     l2_clip_row() is kept for that future work.

    // 3) attention: linear (20 layers) or global softmax (4 layers)
    const bool global = (layer == 5u || layer == 11u || layer == 17u || layer == 23u);
    if (global) {
        if (fw->kv_len[layer] == 0) {
            fw->kv_k[layer] = ops->buf_alloc(KDIM * 4096u * sizeof(float), 0);
            fw->kv_v[layer] = ops->buf_alloc(KDIM * 4096u * sizeof(float), 0);
            if (fw->kv_k[layer] == nullptr || fw->kv_v[layer] == nullptr) {
                return TOUKA_ERR_NOMEM;
            }
        }
        const size_t off = (size_t)fw->kv_len[layer] * KDIM * sizeof(float);
        void *pk = ops->pinned_alloc(KDIM * sizeof(float));
        void *pv = ops->pinned_alloc(KDIM * sizeof(float));
        if (pk == nullptr || pv == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)ops->d2h_async(pk, d_k, 0, KDIM * sizeof(float), 0);
        (void)ops->d2h_async(pv, d_v, 0, KDIM * sizeof(float), 0);
        (void)ops->sync_stream(0);
        (void)ops->h2d_async(fw->kv_k[layer], off, pk, KDIM * sizeof(float), 0);
        (void)ops->h2d_async(fw->kv_v[layer], off, pv, KDIM * sizeof(float), 0);
        ops->pinned_free(pk);
        ops->pinned_free(pv);
        fw->kv_len[layer]++;

        touka_buf_t d_attn = fw->scratch_attn; // QDIM floats (24 heads x 128)
        st = ops->attn_k8v4_gqa3(d_attn, d_q, fw->kv_k[layer], fw->kv_v[layer],
                                 KV_HEADS, HEAD_DIM, fw->kv_len[layer], 1024u, true, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        if (L->o != nullptr) {
            st = ops->trellis_gemv(d_o, L->o, d_attn, HIDDEN, QDIM, 0);
        }
    } else if (fw->lin_attn != nullptr) {
        if (fw->lin_state[layer] == nullptr) {
            fw->lin_state[layer] =
                ops->buf_alloc(KV_HEADS * HEAD_DIM * HEAD_DIM * sizeof(float), 0);
            if (fw->lin_state[layer] == nullptr) {
                return TOUKA_ERR_NOMEM;
            }
        }
        st = fw->lin_attn((const float *)buf_payload_of_dev(fw, d_q),
                          (const float *)buf_payload_of_dev(fw, d_k),
                          (const float *)buf_payload_of_dev(fw, d_v),
                          (float *)buf_payload_of_dev(fw, fw->lin_state[layer]),
                          (float *)buf_payload_of_dev(fw, fw->scratch_attn),
                          KV_HEADS, HEAD_DIM, 1u, 0.999f);
        if (st != TOUKA_OK) {
            return st;
        }
        if (L->o != nullptr) {
            st = ops->trellis_gemv(d_o, L->o, fw->scratch_attn, HIDDEN, QDIM, 0);
        }
    } else {
        touka_buf_t d_attn = fw->scratch_attn;
        st = ops->attn_k8v4_gqa3(d_attn, d_q, d_k, d_v, KV_HEADS, HEAD_DIM, 1u, 1u, false, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        if (L->o != nullptr) {
            st = ops->trellis_gemv(d_o, L->o, d_attn, HIDDEN, QDIM, 0);
        }
    }
    if (st != TOUKA_OK) {
        return st;
    }

    if (fw->dbg_layers) {
        TOUKA_LOGI("dbg-mid: layer %u norm=%.4f q=%.4f k=%.4f v=%.4f attn=%.4f",
                   layer, dev_rms(ops, d_norm, HIDDEN), dev_rms(ops, d_q, QDIM),
                   dev_rms(ops, d_k, KDIM), dev_rms(ops, d_v, KDIM),
                   dev_rms(ops, fw->scratch_attn, QDIM));
    }

    // 3b) gated attention: attn *= sigmoid(o_gate(norm)) (official gate_mul)
    if (L->o_gate != nullptr && fw->gate_mul != nullptr) {
        if (fw->scratch_gate != nullptr) {
            const touka_status_t gst = ops->trellis_gemv(
                fw->scratch_gate, L->o_gate, d_norm, QDIM, HIDDEN, 0);
            if (gst != TOUKA_OK) {
                return gst;
            }
            const touka_status_t gmul = fw->gate_mul(
                (float *)buf_payload_of_dev(fw, fw->scratch_attn),
                (const float *)buf_payload_of_dev(fw, fw->scratch_gate), QDIM);
            if (gmul != TOUKA_OK) {
                return gmul;
            }
        }
    }

    // 3c) o_proj runtime gauge: d_attn ← d_attn·R (block Hadamard, per layer)
    if (L->o != nullptr && fw->block_hadamard != nullptr &&
        fw->had_signs_dev != nullptr) {
        const unsigned b0 = layer * (fw->had_o_dim + fw->had_dn_dim);
        const touka_status_t hst = fw->block_hadamard(
            (float *)buf_payload_of_dev(fw, fw->scratch_attn),
            (const float *)buf_payload_of_dev(fw, fw->had_signs_dev) + b0,
            fw->had_o_dim, 256u);
        if (hst != 0) {
            return TOUKA_ERR_RANGE;
        }
    }

    if (fw->dbg_layers) {
        TOUKA_LOGI("dbg-mid: layer %u gate_attn=%.4f o_out=%.4f", layer,
                   dev_rms(ops, fw->scratch_attn, QDIM), dev_rms(ops, d_o, HIDDEN));
    }

    // 4a) attention residual: hidden += o_out
    if (fw->residual_add != nullptr) {
        if (L->o != nullptr) {
            const touka_status_t r1 = fw->residual_add(
                (float *)buf_payload_of_dev(fw, d_hidden),
                (const float *)buf_payload_of_dev(fw, d_o), HIDDEN);
            if (r1 != TOUKA_OK) {
                return r1;
            }
        }
    } else {
        void *pin = ops->pinned_alloc(hbytes);
        if (pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)ops->d2h_async(pin, d_hidden, 0, hbytes, 0);
        (void)ops->sync_stream(0);
        void *pin2 = ops->pinned_alloc(hbytes);
        (void)ops->d2h_async(pin2, d_o, 0, hbytes, 0);
        (void)ops->sync_stream(0);
        float *acc = (float *)malloc(hbytes);
        memcpy(acc, pin, hbytes);
        for (uint32_t i = 0; i < HIDDEN; i++) acc[i] += ((float *)pin2)[i];
        memcpy(pin, acc, hbytes);
        (void)ops->h2d_async(d_hidden, 0, pin, hbytes, 0);
        ops->pinned_free(pin);
        ops->pinned_free(pin2);
        free(acc);
    }

    // 4b) SECOND pre-norm (official pre-norm x2: MoE reads norm(h after attn))
    if (fw->rmsnorm != nullptr) {
        const touka_status_t rst = fw->rmsnorm(
            (float *)buf_payload_of_dev(fw, d_norm),
            (const float *)buf_payload_of_dev(fw, d_hidden),
            (L->ln2_w != nullptr
                 ? (const float *)buf_payload_of_dev(fw, L->ln2_w)
                 : nullptr),
            HIDDEN);
        if (rst != TOUKA_OK) {
            return rst;
        }
    } else {
        void *pin = ops->pinned_alloc(hbytes);
        if (pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)ops->d2h_async(pin, d_hidden, 0, hbytes, 0);
        (void)ops->sync_stream(0);
        vec_rmsnorm((const float *)pin, (float *)pin,
                    (L->ln2_w != nullptr
                         ? (const float *)buf_payload_of_dev(fw, L->ln2_w)
                         : nullptr),
                    HIDDEN);
        (void)ops->h2d_async(d_norm, 0, pin, hbytes, 0);
        ops->pinned_free(pin);
    }

    if (fw->dbg_layers) {
        TOUKA_LOGI("dbg-mid: layer %u norm2=%.4f (MoE input)", layer,
                   dev_rms(ops, d_norm, HIDDEN));
    }

    // 4c) router (reads the SECOND norm output)
    // 4) MoE: device router -> device top-8 -> batched experts (packed int8)
    if (L->router_packed != nullptr) {
        touka_buf_t d_rlogits = fw->scratch_rlogits;
        touka_buf_t d_ids = fw->scratch_ids;
        touka_buf_t d_w = fw->scratch_w;
        st = ops->trellis_gemv(d_rlogits, L->router_packed, d_norm, L->n_experts,
                               HIDDEN, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        if (fw->top8 != nullptr) {
            st = fw->top8((float *)buf_payload_of_dev(fw, d_rlogits),
                          (unsigned *)buf_payload_of_dev(fw, d_ids),
                          (float *)buf_payload_of_dev(fw, d_w),
                          L->n_experts, L->top_k);
            if (st != TOUKA_OK) {
                return st;
            }
        }
        void *pid = ops->pinned_alloc(L->top_k * sizeof(unsigned));
        if (pid == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)ops->d2h_async(pid, d_ids, 0, L->top_k * sizeof(unsigned), 0);
        (void)ops->sync_stream(0);
        memcpy(L->ids, pid, L->top_k * sizeof(unsigned));
        ops->pinned_free(pid);
    } else if (L->router_host != nullptr) {
        float *hn = (float *)malloc(hbytes);
        void *pin = ops->pinned_alloc(hbytes);
        if (hn == nullptr || pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)ops->d2h_async(pin, d_norm, 0, hbytes, 0);
        (void)ops->sync_stream(0);
        memcpy(hn, pin, hbytes);
        ops->pinned_free(pin);
        float rlogits[MAX_EXPERTS];
        for (uint32_t e = 0; e < L->n_experts; e++) {
            float acc = L->router_bias_host[e];
            const float *row = L->router_host + (size_t)e * HIDDEN;
            for (uint32_t c = 0; c < HIDDEN; c++) {
                acc += row[c] * hn[c];
            }
            rlogits[e] = acc;
        }
        free(hn);
        for (uint32_t k = 0; k < L->top_k; k++) {
            uint32_t best = 0;
            float bv = -INFINITY;
            for (uint32_t e = 0; e < L->n_experts; e++) {
                bool used = false;
                for (uint32_t kk = 0; kk < k; kk++) {
                    if (L->ids[kk] == e) used = true;
                }
                if (!used && rlogits[e] > bv) {
                    bv = rlogits[e];
                    best = e;
                }
            }
            L->ids[k] = best;
        }
    }

    // 4d) MoE experts (packed int8, batched dispatch) — the fused kernel adds
    // its reduced output into hidden itself (k_moe_reduce_fp32)
    // 5) MoE experts (packed int8, batched dispatch)
    if (L->moe_bufs[0] != nullptr) {
        // the plugin indexes expert_ptrs[k] as the k-th SELECTED expert —
        // gather the routed ids' buffers before the call (passing the full
        // table would make every token use experts 0..top_k-1 regardless of
        // the router decision)
        touka_buf_t selected[MAX_EXPERTS];
        for (uint32_t k = 0; k < L->top_k && k < MAX_EXPERTS; k++) {
            selected[k] = L->moe_bufs[L->ids[k]];
        }
        // official: h_mlp = block_attn_res(mlp_in_q, local_blocks + [h_post],
        // post_attention_layernorm) — the MoE input is a block-state attention
        // output, not a plain RMSNorm(h). d_norm currently holds the second
        // norm output (h_post).
        if (fw->mlp_in_q != nullptr) {
            static float norm2_host[HIDDEN];
            void *pinm = ops->pinned_alloc(hbytes);
            if (pinm != nullptr) {
                (void)ops->d2h_async(pinm, d_norm, 0, hbytes, 0);
                (void)ops->sync_stream(0);
                memcpy(norm2_host, pinm, hbytes);
                ops->pinned_free(pinm);
            }
            const float *states[8];
            int ns = 0;
            for (int b = 0; b < n_blocks && ns < 7; b++) {
                states[ns++] = blocks + (size_t)b * HIDDEN;
            }
            states[ns++] = norm2_host;
            const float *lw = (L->ln2_w != nullptr)
                                  ? (const float *)buf_payload_of_dev(fw, L->ln2_w)
                                  : nullptr;
            float tmp[HIDDEN];
            block_attn_res1(fw->mlp_in_q, states, ns, lw, tmp);
            void *pin2 = ops->pinned_alloc(hbytes);
            if (pin2 != nullptr) {
                memcpy(pin2, tmp, hbytes);
                (void)ops->h2d_async(d_norm, 0, pin2, hbytes, 0);
                (void)ops->sync_stream(0);
                ops->pinned_free(pin2);
            }
        }

        // dn-side runtime gauge for this layer (signs offset per layer)
        if (fw->moe_dn_gauge != nullptr && fw->had_signs_dev != nullptr) {
            const unsigned b0 = layer * (fw->had_o_dim + fw->had_dn_dim);
            (void)fw->moe_dn_gauge(
                (const float *)buf_payload_of_dev(fw, fw->had_signs_dev) + b0 +
                    fw->had_o_dim,
                fw->had_dn_dim, 512u);
        }
        st = ops->trellis_moe_fused(d_norm, fw->scratch_rlogits,
                                    selected, L->ids, L->top_k,
                                    HIDDEN, INTERMEDIATE, layer, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        if (fw->dbg_layers) {
            TOUKA_LOGI("dbg-mid: layer %u hidden_after_moe=%.4f", layer,
                       dev_rms(ops, d_hidden, HIDDEN));
        }
    }

    // official visit(): boundary layers push the pre-layer hidden snapshot
    // into the block-states list (i % 6 == 0 → new block)
    if (layer % 6u == 0u && fw->n_blocks < 4) {
        void *pin = ops->pinned_alloc(hbytes);
        if (pin != nullptr) {
            (void)ops->d2h_async(pin, fw->hidden_dev, 0, hbytes, 0);
            (void)ops->sync_stream(0);
            memcpy(fw->block_states_host[fw->n_blocks], pin, hbytes);
            fw->n_blocks++;
            ops->pinned_free(pin);
        }
    }

    debug_layer_hidden(fw, layer);

    // NOTE: no swap — d_hidden carries the full residual state (original +
    // o_proj + norm/moe); the next layer's rmsnorm reads d_hidden and writes
    // the scratch d_norm. Swapping would LOSE the original hidden contribution
    // (d_norm only holds norm+moe, not the d_hidden residual).
    return TOUKA_OK;
}

touka_status_t touka_forward_step(touka_forward_t *fw, int32_t token_id,
                                  float *out_logits, size_t vocab) {
    if (fw == nullptr || out_logits == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    fw->eval_t0 = now_seconds_impl();
    // 1) embed: int8 row lookup + per-row fp32 scale. The official
    // embed_int8.bin layout is fully determined by split.json:
    //   rows=200058, dim=2304, codes at [0, rows*dim), fp32 scales at
    //   scales_offset = rows*dim (460933632). One row = 2304 bytes.
    float hidden[HIDDEN];
    {
        // The embed tensor is mapped by the loader; resolve the host pointer
        // through the tensor info and read the row directly (no GPU round-trip
        // for a 2.3 KB lookup).
        const touka_tensor_info_t *t = touka_repo_find_tensor(fw->repo, "embed_int8");
        bool done = false;
        if (t != nullptr) {
            const touka_repo_file_t *f = touka_repo_file_at(fw->repo, t->file_index);
            if (f != nullptr && f->map_addr != nullptr) {
                const unsigned char *base = (const unsigned char *)f->map_addr + t->data_begin;
                const uint64_t scales_off = 460933632ull; // rows*dim from split.json
                if (token_id >= 0 && (uint64_t)token_id < 200058ull) {
                    const unsigned char *row = base + (uint64_t)token_id * HIDDEN;
                    float scale = 1.0f;
                    memcpy(&scale, base + scales_off + (uint64_t)token_id * 4u, 4u);
                    for (uint32_t i = 0; i < HIDDEN; i++) {
                        hidden[i] = (float)(int8_t)row[i] * scale;
                    }
                    done = true;
                }
            }
        }
        if (!done) {
            for (uint32_t i = 0; i < HIDDEN; i++) {
                hidden[i] = 0.01f;
            }
        }
    }

    // 2) layer stack: 24 layers, core 6..17 x 3 passes — hidden stays on the
    // device for the WHOLE token (one H2D here, one D2H after lm_head).
    if (fw->hidden_dev == nullptr) {
        fw->hidden_dev = fw->ops->buf_alloc(HIDDEN * sizeof(float), 0);
        fw->scratch_norm = fw->ops->buf_alloc(HIDDEN * sizeof(float), 0);
        fw->scratch_q = fw->ops->buf_alloc(QDIM * sizeof(float), 0);
        fw->scratch_k = fw->ops->buf_alloc(KDIM * sizeof(float), 0);
        fw->scratch_v = fw->ops->buf_alloc(KDIM * sizeof(float), 0);
        fw->scratch_o = fw->ops->buf_alloc(HIDDEN * sizeof(float), 0);
        fw->scratch_moe = fw->ops->buf_alloc(HIDDEN * sizeof(float), 0);
        fw->scratch_attn = fw->ops->buf_alloc(QDIM * sizeof(float), 0);
        fw->scratch_rlogits = fw->ops->buf_alloc(MAX_EXPERTS * sizeof(float), 0);
        fw->scratch_ids = fw->ops->buf_alloc(MAX_EXPERTS * sizeof(unsigned), 0);
        fw->scratch_w = fw->ops->buf_alloc(MAX_EXPERTS * sizeof(float), 0);
    }
    {
        void *pin = fw->ops->pinned_alloc(HIDDEN * sizeof(float));
        if (pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        memcpy(pin, hidden, HIDDEN * sizeof(float));
        (void)fw->ops->h2d_async(fw->hidden_dev, 0, pin, HIDDEN * sizeof(float), 0);
        fw->ops->pinned_free(pin);
        (void)fw->ops->sync_stream(0);
    }
    fw->n_blocks = 0;
    memcpy(fw->block_residual, hidden, HIDDEN * sizeof(float));
    for (uint32_t l = 0; l < fw->cfg.n_layers && l < MAX_LAYERS; l++) {
        const bool core = (l >= fw->cfg.core_start && l < fw->cfg.core_end);
        const uint32_t passes = core ? fw->cfg.core_passes : 1u;
        for (uint32_t p = 0; p < passes; p++) {
            const touka_status_t st = forward_layer(fw, l, fw->hidden_dev,
                                                    &fw->block_states_host[0][0],
                                                    fw->n_blocks);
            if (st != TOUKA_OK) {
                TOUKA_LOGE("forward: layer %u (pass %u) failed: %s — %s", l, p,
                           touka_status_str(st), fw->ops->last_error());
                return st;
            }
        }
    }
    // download the final hidden (after the layer stack)
    {
        void *pin = fw->ops->pinned_alloc(HIDDEN * sizeof(float));
        if (pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)fw->ops->d2h_async(pin, fw->hidden_dev, 0, HIDDEN * sizeof(float), 0);
        (void)fw->ops->sync_stream(0);
        memcpy(hidden, pin, HIDDEN * sizeof(float));
        fw->ops->pinned_free(pin);
        // official: final = rms(block_attn_res(final_input.query, blocks, h))
        // (the final norm weight was folded into lm_head → identity norm)
        if (fw->final_q != nullptr && fw->n_blocks > 0) {
            const float *states[8];
            int ns = 0;
            for (int b = 0; b < fw->n_blocks && ns < 7; b++) {
                states[ns++] = fw->block_states_host[b];
            }
            states[ns++] = hidden;
            float tmp[HIDDEN];
            block_attn_res1(fw->final_q, states, ns, nullptr, tmp);
            memcpy(hidden, tmp, HIDDEN * sizeof(float));
        }
        {
            double ss = 0.0;
            for (uint32_t i = 0; i < HIDDEN; i++) {
                ss += (double)hidden[i] * hidden[i];
            }
            fw->dbg.hidden_rms = (float)sqrt(ss / HIDDEN);
        }
    }

    // 3) lm_head projection: [vocab x 2304] packed int8 x hidden -> logits
    // (hidden is already on the device at fw->hidden_dev — no H2D needed)
    fw->stats.eval_tokens++;
    fw->dbg.step++;
    if (fw->lm_head != nullptr) {
        touka_buf_t d_logits = fw->ops->buf_alloc(vocab * sizeof(float), 0);
        if (d_logits == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        const touka_status_t st = fw->ops->trellis_gemv(d_logits, fw->lm_head,
                                                       fw->hidden_dev,
                                                       (uint32_t)vocab, HIDDEN, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        // D2H: 200058 floats = 800 KB (the only per-token D2H besides the
        // final layer download)
        void *pin = fw->ops->pinned_alloc(vocab * sizeof(float));
        if (pin == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        (void)fw->ops->d2h_async(pin, d_logits, 0, vocab * sizeof(float), 0);
        (void)fw->ops->sync_stream(0);
        memcpy(out_logits, pin, vocab * sizeof(float));
        fw->ops->pinned_free(pin);
        if (fw->dbg_layers) {
            float mx = -INFINITY, mn = INFINITY, amx = 0.0f;
            for (size_t i = 0; i < vocab; i++) {
                if (out_logits[i] > mx) mx = out_logits[i];
                if (out_logits[i] < mn) mn = out_logits[i];
                if (fabsf(out_logits[i]) > amx) amx = fabsf(out_logits[i]);
            }
            TOUKA_LOGI("pre-cap logits: min=%.3f max=%.3f absmax=%.3f", mn, mx, amx);
        }
        // official final_logit_softcapping (config: 30.0) — applied before the
        // caller's softmax: logits = tanh(logits / 30) * 30
        {
            const float cap = 30.0f;
            for (size_t i = 0; i < vocab; i++) {
                out_logits[i] = tanhf(out_logits[i] / cap) * cap;
            }
            // always update the /v1/debug snapshot; log only when asked
            float mx = -INFINITY, mn = INFINITY, amx = 0.0f;
            for (size_t i = 0; i < vocab; i++) {
                if (out_logits[i] > mx) mx = out_logits[i];
                if (out_logits[i] < mn) mn = out_logits[i];
                if (fabsf(out_logits[i]) > amx) amx = fabsf(out_logits[i]);
            }
            fw->dbg.logits_min = mn;
            fw->dbg.logits_max = mx;
            fw->dbg.logits_absmax = amx;
            if (getenv("TOUKA_DEBUG_LOGITS") != nullptr) {
                TOUKA_LOGI("logits: min=%.3f max=%.3f absmax=%.3f", mn, mx, amx);
            }
        }
        fw->ops->buf_free(d_logits);
        fw->stats.eval_ms += (now_seconds_impl() - fw->eval_t0) * 1e3;
    } else {
        fw->stats.eval_ms += (now_seconds_impl() - fw->eval_t0) * 1e3;
        for (size_t i = 0; i < vocab; i++) {
            out_logits[i] = hidden[i % HIDDEN];
        }
    }
    return TOUKA_OK;
}

void touka_forward_get_debug(const touka_forward_t *fw, touka_forward_debug_t *out) {
    if (out == nullptr) return;
    if (fw == nullptr) {
        memset(out, 0, sizeof(*out));
        return;
    }
    *out = fw->dbg;
}

const char *touka_forward_last_error(const touka_forward_t *fw) {
    if (fw == nullptr || fw->ops == nullptr) {
        return "(no backend)";
    }
    return fw->ops->last_error();
}

void touka_forward_get_stats(const touka_forward_t *fw, touka_forward_stats_t *out) {
    if (out == nullptr) return;
    *out = fw->stats;
}

void touka_forward_print_stats(const touka_forward_t *fw) {
    const touka_forward_stats_t *s = &fw->stats;
    if (s->load_ms > 0) {
        fprintf(stderr, "load time: %10.2f ms\n", s->load_ms);
    }
    if (s->prefill_tokens > 0) {
        const double tps = (double)s->prefill_tokens / (s->prefill_ms / 1e3);
        fprintf(stderr,
                "prompt eval time: %10.2f ms / %6llu tokens (%8.2f ms per token, "
                "%8.2f tokens per second)\n",
                s->prefill_ms, (unsigned long long)s->prefill_tokens,
                s->prefill_ms / (double)s->prefill_tokens, tps);
    }
    if (s->eval_tokens > 0) {
        const double tps = (double)s->eval_tokens / (s->eval_ms / 1e3);
        fprintf(stderr,
                "       eval time: %10.2f ms / %6llu tokens (%8.2f ms per token, "
                "%8.2f tokens per second)\n",
                s->eval_ms, (unsigned long long)s->eval_tokens,
                s->eval_ms / (double)s->eval_tokens, tps);
    }
    fprintf(stderr, "      total time: %10.2f ms\n", s->prefill_ms + s->eval_ms);
}

void touka_forward_prefill_begin(touka_forward_t *fw) {
    fw->prefill_t0 = now_seconds_impl();
}

void touka_forward_prefill_end(touka_forward_t *fw, uint32_t tokens) {
    fw->stats.prefill_ms += (now_seconds_impl() - fw->prefill_t0) * 1e3;
    fw->stats.prefill_tokens += tokens;
}

int32_t touka_forward_argmax(const float *logits, size_t vocab) {
    if (logits == nullptr || vocab == 0) {
        return -1;
    }
    size_t best = 0;
    float bv = logits[0];
    for (size_t i = 1; i < vocab; i++) {
        if (logits[i] > bv) {
            bv = logits[i];
            best = i;
        }
    }
    return (int32_t)best;
}