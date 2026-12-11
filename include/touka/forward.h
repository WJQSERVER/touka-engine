// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — forward pass (Phase 4: real-weight inference).
//
// Minimal but real end-to-end decode: embed -> per-layer (norm, qkv, attention,
// out-proj, MoE, residual) -> lm_head -> sample. Weights come from the official
// repo converted by `touka-refmt convert` (touka packed int8 tensors).
//
// The loop config from the official config.json is respected: 24 layers, of
// which layers 6..17 are core and run 3 passes each (48 effective executions).
#ifndef TOUKA_FORWARD_H
#define TOUKA_FORWARD_H

#include "touka/status.h"
#include "touka/tensor_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_forward touka_forward_t;

typedef struct {
    const char *repo_dir; // converted repo (touka safetensors + split.json)
    const touka_tensor_ops_t *backend; // CUDA plugin or CPU
    uint32_t n_layers;    // from config.json (24)
    uint32_t hidden;      // 2304
    uint32_t kv_heads;    // 8
    uint32_t head_dim;    // 128
    uint32_t n_experts;   // 128
    uint32_t top_k;       // 8
    uint32_t intermediate;// 1152
    uint32_t core_start;  // 6
    uint32_t core_end;    // 18 (exclusive)
    uint32_t core_passes; // 3
} touka_forward_config_t;

touka_status_t touka_forward_init(const touka_forward_config_t *cfg,
                                  touka_forward_t **out);
void touka_forward_free(touka_forward_t *fw);

// Run one decode step for token_id. Writes logits[vocab] into out_logits
// (caller-allocated, size = vocab). Returns 0 on success.
touka_status_t touka_forward_step(touka_forward_t *fw, int32_t token_id,
                                 float *out_logits, size_t vocab);

// Greedy argmax over logits; returns the token id.
int32_t touka_forward_argmax(const float *logits, size_t vocab);

// ---- telemetry (llama.cpp-style timing) -------------------------------------
typedef struct {
    double load_ms;          // weight load time
    uint64_t eval_tokens;    // decode tokens generated
    double eval_ms;          // total decode time
    uint64_t prefill_tokens; // prefill tokens processed
    double prefill_ms;       // total prefill time
} touka_forward_stats_t;

// Snapshot of the current counters (llama.cpp-style:
// "eval time: X ms / N tokens (Y ms per token, Z tokens per second)").
void touka_forward_get_stats(const touka_forward_t *fw, touka_forward_stats_t *out);

// Print a llama.cpp-style timing block to stderr.
void touka_forward_print_stats(const touka_forward_t *fw);

// Returns the backend's last error string (for diagnostics on step failure).
const char *touka_forward_last_error(const touka_forward_t *fw);

// ---- diagnostics (served via /v1/debug) -------------------------------------
typedef struct {
    float logits_min;
    float logits_max;
    float logits_absmax;
    float hidden_rms;   // RMS of the residual stream after the layer stack
    uint64_t step;      // decode step counter
} touka_forward_debug_t;

// Snapshot of the last forward_step's statistics.
void touka_forward_get_debug(const touka_forward_t *fw, touka_forward_debug_t *out);

// Mark the start of a prefill batch / reset prefill timers.
void touka_forward_prefill_begin(touka_forward_t *fw);
void touka_forward_prefill_end(touka_forward_t *fw, uint32_t tokens);

#ifdef __cplusplus
}
#endif

#endif // TOUKA_FORWARD_H