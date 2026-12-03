// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — frozen tensor backend ABI, version 1 (plan v1.1 §2).
//
// This is the unified pure-C vtable contract between the C23 host runtime and
// every compute backend: touka_cuda (dynamic plugin, sm_75+), touka_vk
// (Vulkan 1.3/1.4 compute, built-in) and touka_cpu (built-in reference).
// The ABI is frozen in Phase 1; any change requires bumping
// TOUKA_TENSOR_ABI_VERSION and an explicit migration note in docs/.
//
// Error model: operators enqueue work asynchronously; errors surface at
// sync_stream() (or immediately for argument validation). last_error() gives
// a thread-local diagnostic string for the most recent failure.
#ifndef TOUKA_TENSOR_OPS_H
#define TOUKA_TENSOR_OPS_H

#include "touka/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TOUKA_TENSOR_ABI_VERSION 1u

// Opaque device buffer handle. Backends may point it at any control structure
// (CUdeviceptr wrapper, VkBuffer+allocation, or a plain host block for CPU).
typedef struct touka_buf_s *touka_buf_t;

// Backend-agnostic usage flags (map 1:1 to VkBufferUsageFlags / CUDA semantics).
static constexpr uint32_t TOUKA_BUF_USAGE_STORAGE = 1u << 0;
static constexpr uint32_t TOUKA_BUF_USAGE_TRANSFER_SRC = 1u << 1;
static constexpr uint32_t TOUKA_BUF_USAGE_TRANSFER_DST = 1u << 2;
static constexpr uint32_t TOUKA_BUF_USAGE_HOST_VISIBLE = 1u << 3;

typedef struct touka_caps {
    const char *backend_name; // "cuda" | "vulkan" | "cpu"
    uint32_t max_streams;
    bool supports_bda;     // buffer-device-address style raw pointer graphs
    bool supports_coopmat; // cooperative matrix (RDNA2 / Turing-VK: must be false)
    bool supports_imma;    // int8 matrix-multiply acceleration (sm_75 IMMA)
    uint32_t arch_id;      // e.g. 75 for sm_75, 0 when not applicable
    const char *arch_name; // "sm_75" | "rdna2" | "cpu" | ...
} touka_caps_t;

typedef struct touka_tensor_ops {
    // ---- plugin identity & lifetime ------------------------------------------------
    uint32_t abi_version; // must equal TOUKA_TENSOR_ABI_VERSION
    uint32_t struct_size; // must equal sizeof(touka_tensor_ops_t)
    const char *name;

    touka_status_t (*init)(int device_idx, uint64_t vram_budget_bytes);
    void (*shutdown)(void);

    // ---- capability & resource introspection ----------------------------------------
    touka_status_t (*get_caps)(touka_caps_t *out_caps);
    // Live VRAM headroom of the selected device; feeds budget-planner policy and
    // the Windows DWM 0.75 GB desktop-composition reserve (charter §4).
    touka_status_t (*vram_query)(uint64_t *out_total, uint64_t *out_free);

    // ---- pinned host memory for async transfers ---------------------------------------
    void *(*pinned_alloc)(size_t bytes);
    void (*pinned_free)(void *ptr);

    // ---- device buffers & async copy ----------------------------------------------------
    touka_buf_t (*buf_alloc)(size_t bytes, uint32_t usage_flags);
    void (*buf_free)(touka_buf_t buf);
    touka_status_t (*h2d_async)(touka_buf_t dst, size_t dst_off, const void *pinned_src,
                                size_t bytes, uint32_t stream_id);
    touka_status_t (*d2h_async)(void *pinned_dst, touka_buf_t src, size_t src_off, size_t bytes,
                                uint32_t stream_id);
    touka_status_t (*sync_stream)(uint32_t stream_id);
    const char *(*last_error)(void);

    // ---- core tensor operators (charter §6) -----------------------------------------------
    // Decode GEMV for Trellis-packed weights (4 KB codebook in shared memory).
    touka_status_t (*trellis_gemv)(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x,
                                   uint32_t M, uint32_t K, uint32_t stream_id);
    // Fused MoE (decode): routing + Trellis decode + SwiGLU + weighted
    // reduction. REFERENCE contract: hidden = Σ_k w_k · FFN_{e_k}(hidden),
    // w = softmax over the top_k selected logits; FFN_e(x) = W_down_e ·
    // (silu(W_gate_e·x) ⊙ W_up_e·x). Each expert buffer packs
    // [W_gate I×H | W_up I×H | W_down H×I] fp32 row-major (H = hidden_size,
    // I = intermediate_size). expert_ptrs/active_ids are host arrays.
    touka_status_t (*trellis_moe_fused)(touka_buf_t hidden, touka_buf_t router_logits,
                                        const touka_buf_t *expert_ptrs,
                                        const uint32_t *active_ids, uint32_t top_k,
                                        uint32_t hidden_size, uint32_t intermediate_size,
                                        uint32_t layer_idx, uint32_t stream_id);
    // Chunked prefill GEMM: online int8 activation quantization + OpSDot / IMMA.
    touka_status_t (*prefill_gemm_idot)(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x_q8,
                                        uint32_t M, uint32_t N, uint32_t K, uint32_t stream_id);
    // 16-row paired head-major K8V4 attention (GQA-3), single-pass paged
    // flash-decoding above TOUKA_K8V4_SWITCH_TOKENS. Geometry is explicit:
    // Hq = 3 * num_kv_heads, q/out = [Hq×head_dim], caches = [Hkv×seq_len×head_dim]
    // head-major (token-minor). Sliding layers (!is_global) attend tokens
    // [seq_len - window_size, seq_len).
    touka_status_t (*attn_k8v4_gqa3)(touka_buf_t out, touka_buf_t q, touka_buf_t k_cache,
                                     touka_buf_t v_cache, uint32_t num_kv_heads,
                                     uint32_t head_dim, uint32_t seq_len, uint32_t window_size,
                                     bool is_global, uint32_t stream_id);
    // Layer-18 hybrid memory: 1M-slot product-key lookup + rank-16 oblique-tree
    // local LoRA, executed device-side.
    touka_status_t (*l18_hybrid_memory)(touka_buf_t residual, touka_buf_t pkm_flash,
                                        touka_buf_t tree_flash, uint32_t token_pos,
                                        uint32_t stream_id);
} touka_tensor_ops_t;

static inline bool touka_tensor_ops_valid(const touka_tensor_ops_t *ops) {
    return ops != nullptr && ops->abi_version == TOUKA_TENSOR_ABI_VERSION &&
           ops->struct_size == sizeof(touka_tensor_ops_t) && ops->name != nullptr &&
           ops->init != nullptr && ops->shutdown != nullptr && ops->get_caps != nullptr &&
           ops->vram_query != nullptr && ops->pinned_alloc != nullptr &&
           ops->pinned_free != nullptr && ops->buf_alloc != nullptr && ops->buf_free != nullptr &&
           ops->h2d_async != nullptr && ops->d2h_async != nullptr &&
           ops->sync_stream != nullptr && ops->last_error != nullptr &&
           ops->trellis_gemv != nullptr && ops->trellis_moe_fused != nullptr &&
           ops->prefill_gemm_idot != nullptr && ops->attn_k8v4_gqa3 != nullptr &&
           ops->l18_hybrid_memory != nullptr;
}

// ---- plugin entry contract (charter §3.3) ---------------------------------------
// Every backend plugin (.so / .dll) must export exactly this symbol:
//     const touka_tensor_ops_t *touka_tensor_plugin(void);
// The host validates the returned vtable (abi_version + struct_size + all
// members) before routing any operator through it.
#if defined(_WIN32)
#define TOUKA_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TOUKA_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

typedef const touka_tensor_ops_t *(*touka_plugin_entry_fn)(void);

#ifdef __cplusplus
}
#endif
#endif
