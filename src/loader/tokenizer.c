// SPDX-License-Identifier: AGPL-3.0-or-later
// Phase 1 skeleton: byte-level identity codec. Real BPE lands in Phase 1 W2
// behind the same interface (see include/touka/tokenizer.h).
#include "touka/tokenizer.h"

touka_status_t touka_tok_encode_bytes(const uint8_t *src, size_t n, uint32_t *out, size_t out_cap,
                                      size_t *out_len) {
    if (out_len == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (n > 0 && (src == nullptr || out == nullptr)) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (n > out_cap) {
        return TOUKA_ERR_RANGE;
    }
    for (size_t i = 0; i < n; i++) {
        out[i] = (uint32_t)src[i];
    }
    *out_len = n;
    return TOUKA_OK;
}

touka_status_t touka_tok_decode_bytes(const uint32_t *toks, size_t n, uint8_t *out, size_t out_cap,
                                      size_t *out_len) {
    if (out_len == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (n > 0 && (toks == nullptr || out == nullptr)) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (n > out_cap) {
        return TOUKA_ERR_RANGE;
    }
    for (size_t i = 0; i < n; i++) {
        if (toks[i] >= 256u) {
            return TOUKA_ERR_RANGE; // special tokens need the real vocab registry
        }
        out[i] = (uint8_t)toks[i];
    }
    *out_len = n;
    return TOUKA_OK;
}
