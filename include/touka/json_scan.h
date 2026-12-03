// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — minimal, allocation-free JSON scanner.
//
// Scope: strictly what split.json and safetensors headers need. Spans point
// into the caller's buffer (a PAL mapping); nothing is copied or allocated.
// Strings are unescaped (full \uXXXX with surrogate pairs) on extraction only.
#ifndef TOUKA_JSON_SCAN_H
#define TOUKA_JSON_SCAN_H

#include "touka/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_json_span {
    const char *p; // start of the raw token (quotes included for strings)
    size_t n;
} touka_json_span_t;

// Callback receives the raw key span (with quotes) and raw value span.
// Return false to stop iteration early.
typedef bool (*touka_json_obj_cb)(void *ctx, touka_json_span_t key, touka_json_span_t val);

// Validates that the document is exactly one JSON value (no trailing garbage).
touka_status_t touka_json_validate(touka_json_span_t doc);

touka_status_t touka_json_obj_foreach(touka_json_span_t obj, void *ctx, touka_json_obj_cb cb);
touka_status_t touka_json_obj_get(touka_json_span_t obj, const char *key, touka_json_span_t *out_val);
touka_status_t touka_json_arr_count(touka_json_span_t arr, size_t *out_count);
touka_status_t touka_json_arr_at(touka_json_span_t arr, size_t index, touka_json_span_t *out_val);

// Unescapes a string span into out (always NUL-terminated; needs content+NUL
// room). out_len may be nullptr. Escaped keys/paths are intentionally rejected
// by callers upstream.
touka_status_t touka_json_str(touka_json_span_t val, char *out, size_t out_cap, size_t *out_len);

// Parses an unsigned integer token (no '-', no fraction/exponent digits mixed).
touka_status_t touka_json_u64(touka_json_span_t val, uint64_t *out);

#ifdef __cplusplus
}
#endif
#endif
