// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — byte-level BPE tokenizer (HF tokenizer.json format).
//
// Scope (pragmatic, documented):
//   decode: exact. id -> vocab string -> byte-level inverse map (the same
//           256-entry table GPT-2 uses: 0x0120 'Ġ' -> ' ', etc.).
//   encode: greedy longest-match over the vocab (with the added/special tokens
//           tried first), falling back to single bytes. This is NOT the exact
//           BPE merge order — it is a lossless approximation for ASCII prompts
//           and always yields valid ids. Exact merges land with the official
//           inference reference.
//
// The tokenizer.json vocab is parsed with a flat scanner (no JSON tree): we
// locate `"vocab": {` and read `"token": id` pairs until the closing brace.
#ifndef TOUKA_TOKENIZER_BPE_H
#define TOUKA_TOKENIZER_BPE_H

#include "touka/status.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_tok_bpe touka_tok_bpe_t;

touka_status_t touka_tok_bpe_load(const char *tokenizer_json_path, touka_tok_bpe_t **out);
void touka_tok_bpe_free(touka_tok_bpe_t *tk);

// Longest-match encode. ids must hold at least strlen(text)+1 entries.
// Returns the number of ids written (>=1 for non-empty input, 0 on failure).
size_t touka_tok_bpe_encode(const touka_tok_bpe_t *tk, const char *text, size_t text_len,
                            int32_t *ids, size_t ids_cap);

// Decode one id to raw bytes. Returns byte count, 0 if the id is unknown.
size_t touka_tok_bpe_decode(const touka_tok_bpe_t *tk, int32_t id, char *out, size_t cap);

uint32_t touka_tok_bpe_vocab_size(const touka_tok_bpe_t *tk);

#ifdef __cplusplus
}
#endif

#endif // TOUKA_TOKENIZER_BPE_H