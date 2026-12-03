// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — tokenizer (plan v1.1 P0-2).
//
// Phase 1 skeleton: byte-level identity codec (id < 256 == byte value).
// The real BPE/vocab from the LAMQ repo (0.46 GB vocab table) plugs in behind
// this interface in Phase 1 W2 once the format spec is pinned. Special token
// ids 256+ are reserved (BOS/EOS/thinking-effort markers).
#ifndef TOUKA_TOKENIZER_H
#define TOUKA_TOKENIZER_H

#include "touka/status.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TOUKA_TOK_BOS 256u
#define TOUKA_TOK_EOS 257u
#define TOUKA_TOK_THINK_EFFORT 258u

// Byte-level encode: out[i] == src[i]. Requires out_cap >= n.
touka_status_t touka_tok_encode_bytes(const uint8_t *src, size_t n, uint32_t *out, size_t out_cap,
                                      size_t *out_len);
// Inverse of encode. Token ids >= 256 are rejected (TOUKA_ERR_RANGE) until the
// special-token registry is wired to the real vocab.
touka_status_t touka_tok_decode_bytes(const uint32_t *toks, size_t n, uint8_t *out, size_t out_cap,
                                      size_t *out_len);

#ifdef __cplusplus
}
#endif
#endif
