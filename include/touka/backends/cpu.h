// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — built-in CPU tensor backend.
// First complete implementer of the frozen tensor ABI v1 and the REFERENCE
// precision oracle for the A1/A2/A3 consistency ladder (plan v1.1 §1).
#ifndef TOUKA_BACKENDS_CPU_H
#define TOUKA_BACKENDS_CPU_H

#include "touka/status.h"
#include "touka/tensor_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum touka_cpu_mode {
    TOUKA_CPU_MODE_REFERENCE = 0, // fp32 scalar, fixed accumulation order — consistency oracle
    TOUKA_CPU_MODE_NATIVE = 1,    // AVX2/F16C fast path
} touka_cpu_mode_t;

// Buffer-content contract for CPU-backend operators (the runtime must lay out
// host-visible buffers accordingly; GPU backends define their own device-side
// layouts coordinated through the same vtable):
//
//   trellis_gemv      out[M] fp32 | w_packed = M×K fp32 row-major | x[K] fp32
//   prefill_gemm_idot out[N×M] fp32 | w_packed = M×K fp32 row-major |
//                     x_q8 = N×K (fp32 in REFERENCE mode; int8+NATIVE later)
//   attn_k8v4_gqa3    geometry passed explicitly: num_kv_heads (Hq = 3×Hkv),
//                     head_dim; out/q = Hq×D fp32, caches = Hkv×S×D fp32
//                     head-major (S = seq_len); sliding layers (!is_global)
//                     attend tokens [S - window_size, S), global layers [0, S)
//   trellis_moe_fused geometry explicit: hidden_size (H), intermediate_size
//                     (I); hidden = Σ_k w_k·FFN_{e_k}(hidden), w = softmax over
//                     top_k selected logits; expert buffer = [W_gate I×H |
//                     W_up I×H | W_down H×I] fp32 row-major (SwiGLU FFN);
//                     expert_ptrs/active_ids are host arrays
//
// "trellis"/"q8" in the names reflect the eventual packed-compute ABI; in
// REFERENCE mode the oracle consumes plain fp32 (the A1 consistency ladder
// compares oracle results against NATIVE/quantized backends).

const touka_tensor_ops_t *touka_cpu_backend(void);
touka_status_t touka_cpu_backend_set_mode(touka_cpu_mode_t mode);

#ifdef __cplusplus
}
#endif
#endif
