// SPDX-License-Identifier: AGPL-3.0-or-later
// Minimal allocation-free JSON scanner. See include/touka/json_scan.h for scope.
#include "touka/json_scan.h"
#include <stdckdint.h>
#include <string.h>

#define TOUKA_JSON_MAX_DEPTH 64

static const char *js_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

static touka_status_t js_read_hex4(const char *p, const char *end, uint32_t *out) {
    if (p + 4 > end) {
        return TOUKA_ERR_FORMAT;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        const unsigned char h = (unsigned char)p[i];
        uint32_t d;
        if (h >= '0' && h <= '9') {
            d = (uint32_t)(h - '0');
        } else if (h >= 'a' && h <= 'f') {
            d = (uint32_t)(h - 'a' + 10);
        } else if (h >= 'A' && h <= 'F') {
            d = (uint32_t)(h - 'A' + 10);
        } else {
            return TOUKA_ERR_FORMAT;
        }
        v = (v << 4) | d;
    }
    *out = v;
    return TOUKA_OK;
}

static touka_status_t js_skip_string(const char *p, const char *end, const char **next) {
    if (p >= end || *p != '"') {
        return TOUKA_ERR_FORMAT;
    }
    p++;
    while (p < end) {
        const unsigned char c = (unsigned char)*p;
        if (c == '"') {
            *next = p + 1;
            return TOUKA_OK;
        }
        if (c == '\\') {
            if (p + 1 >= end) {
                return TOUKA_ERR_FORMAT;
            }
            const unsigned char e = (unsigned char)p[1];
            p += 2;
            if (e == 'u') {
                uint32_t cp = 0;
                if (js_read_hex4(p, end, &cp) != TOUKA_OK) {
                    return TOUKA_ERR_FORMAT;
                }
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    // High surrogate: must be followed by \uDC00-\uDFFF.
                    if (p + 2 > end || p[0] != '\\' || p[1] != 'u') {
                        return TOUKA_ERR_FORMAT;
                    }
                    uint32_t lo = 0;
                    if (js_read_hex4(p + 2, end, &lo) != TOUKA_OK) {
                        return TOUKA_ERR_FORMAT;
                    }
                    if (lo < 0xDC00u || lo > 0xDFFFu) {
                        return TOUKA_ERR_FORMAT;
                    }
                    p += 6;
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return TOUKA_ERR_FORMAT; // lone low surrogate
                }
            } else if (e == 0 || strchr("\"\\/bfnrt", e) == nullptr) {
                return TOUKA_ERR_FORMAT;
            }
        } else if (c < 0x20) {
            return TOUKA_ERR_FORMAT; // control characters must be escaped
        } else {
            p++;
        }
    }
    return TOUKA_ERR_FORMAT;
}

static touka_status_t js_skip_number(const char *p, const char *end, const char **next) {
    if (p < end && *p == '-') {
        p++;
    }
    if (p >= end || *p < '0' || *p > '9') {
        return TOUKA_ERR_FORMAT;
    }
    while (p < end && *p >= '0' && *p <= '9') {
        p++;
    }
    if (p < end && *p == '.') {
        p++;
        if (p >= end || *p < '0' || *p > '9') {
            return TOUKA_ERR_FORMAT;
        }
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        p++;
        if (p < end && (*p == '+' || *p == '-')) {
            p++;
        }
        if (p >= end || *p < '0' || *p > '9') {
            return TOUKA_ERR_FORMAT;
        }
        while (p < end && *p >= '0' && *p <= '9') {
            p++;
        }
    }
    *next = p;
    return TOUKA_OK;
}

static touka_status_t js_skip_value(const char *p, const char *end, const char **next, int depth) {
    if (depth > TOUKA_JSON_MAX_DEPTH) {
        return TOUKA_ERR_FORMAT;
    }
    p = js_skip_ws(p, end);
    if (p >= end) {
        return TOUKA_ERR_FORMAT;
    }
    switch (*p) {
    case '"':
        return js_skip_string(p, end, next);
    case '{': {
        p = js_skip_ws(p + 1, end);
        if (p < end && *p == '}') {
            *next = p + 1;
            return TOUKA_OK;
        }
        for (;;) {
            if (p >= end || *p != '"') {
                return TOUKA_ERR_FORMAT;
            }
            const char *q = nullptr;
            touka_status_t st = js_skip_string(p, end, &q);
            if (st != TOUKA_OK) {
                return st;
            }
            p = js_skip_ws(q, end);
            if (p >= end || *p != ':') {
                return TOUKA_ERR_FORMAT;
            }
            p = js_skip_ws(p + 1, end);
            st = js_skip_value(p, end, &q, depth + 1);
            if (st != TOUKA_OK) {
                return st;
            }
            p = js_skip_ws(q, end);
            if (p < end && *p == ',') {
                p = js_skip_ws(p + 1, end);
                continue;
            }
            if (p < end && *p == '}') {
                *next = p + 1;
                return TOUKA_OK;
            }
            return TOUKA_ERR_FORMAT;
        }
    }
    case '[': {
        p = js_skip_ws(p + 1, end);
        if (p < end && *p == ']') {
            *next = p + 1;
            return TOUKA_OK;
        }
        for (;;) {
            const char *q = nullptr;
            touka_status_t st = js_skip_value(p, end, &q, depth + 1);
            if (st != TOUKA_OK) {
                return st;
            }
            p = js_skip_ws(q, end);
            if (p < end && *p == ',') {
                p = js_skip_ws(p + 1, end);
                continue;
            }
            if (p < end && *p == ']') {
                *next = p + 1;
                return TOUKA_OK;
            }
            return TOUKA_ERR_FORMAT;
        }
    }
    case 't':
        if (end - p >= 4 && memcmp(p, "true", 4) == 0) {
            *next = p + 4;
            return TOUKA_OK;
        }
        return TOUKA_ERR_FORMAT;
    case 'f':
        if (end - p >= 5 && memcmp(p, "false", 5) == 0) {
            *next = p + 5;
            return TOUKA_OK;
        }
        return TOUKA_ERR_FORMAT;
    case 'n':
        if (end - p >= 4 && memcmp(p, "null", 4) == 0) {
            *next = p + 4;
            return TOUKA_OK;
        }
        return TOUKA_ERR_FORMAT;
    default:
        return js_skip_number(p, end, next);
    }
}

touka_status_t touka_json_validate(touka_json_span_t doc) {
    const char *end = doc.p + doc.n;
    const char *p = js_skip_ws(doc.p, end);
    if (p >= end) {
        return TOUKA_ERR_FORMAT;
    }
    const char *next = nullptr;
    const touka_status_t st = js_skip_value(p, end, &next, 0);
    if (st != TOUKA_OK) {
        return st;
    }
    return js_skip_ws(next, end) == end ? TOUKA_OK : TOUKA_ERR_FORMAT;
}

touka_status_t touka_json_obj_foreach(touka_json_span_t obj, void *ctx, touka_json_obj_cb cb) {
    if (cb == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    const char *end = obj.p + obj.n;
    const char *p = js_skip_ws(obj.p, end);
    if (p >= end || *p != '{') {
        return TOUKA_ERR_FORMAT;
    }
    p = js_skip_ws(p + 1, end);
    if (p < end && *p == '}') {
        return TOUKA_OK;
    }
    for (;;) {
        if (p >= end || *p != '"') {
            return TOUKA_ERR_FORMAT;
        }
        touka_json_span_t key;
        const char *q = nullptr;
        touka_status_t st = js_skip_string(p, end, &q);
        if (st != TOUKA_OK) {
            return st;
        }
        key.p = p;
        key.n = (size_t)(q - p);
        p = js_skip_ws(q, end);
        if (p >= end || *p != ':') {
            return TOUKA_ERR_FORMAT;
        }
        p = js_skip_ws(p + 1, end);
        st = js_skip_value(p, end, &q, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        touka_json_span_t val;
        val.p = p;
        val.n = (size_t)(q - p);
        if (!cb(ctx, key, val)) {
            return TOUKA_OK;
        }
        p = js_skip_ws(q, end);
        if (p < end && *p == ',') {
            p = js_skip_ws(p + 1, end);
            continue;
        }
        if (p < end && *p == '}') {
            return TOUKA_OK;
        }
        return TOUKA_ERR_FORMAT;
    }
}

typedef struct {
    const char *key;
    size_t klen;
    touka_json_span_t *out;
    bool found;
} find_ctx_t;

static bool find_cb(void *ud, touka_json_span_t key, touka_json_span_t val) {
    find_ctx_t *fc = ud;
    if (key.n == fc->klen + 2 && key.p[0] == '"' && memcmp(key.p + 1, fc->key, fc->klen) == 0) {
        *fc->out = val;
        fc->found = true;
        return false;
    }
    return true;
}

touka_status_t touka_json_obj_get(touka_json_span_t obj, const char *key, touka_json_span_t *out_val) {
    if (key == nullptr || out_val == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    find_ctx_t fc;
    fc.key = key;
    fc.klen = strlen(key);
    fc.out = out_val;
    fc.found = false;
    const touka_status_t st = touka_json_obj_foreach(obj, &fc, find_cb);
    if (st != TOUKA_OK) {
        return st;
    }
    return fc.found ? TOUKA_OK : TOUKA_ERR_NOT_FOUND;
}

touka_status_t touka_json_arr_count(touka_json_span_t arr, size_t *out_count) {
    if (out_count == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    const char *end = arr.p + arr.n;
    const char *p = js_skip_ws(arr.p, end);
    if (p >= end || *p != '[') {
        return TOUKA_ERR_FORMAT;
    }
    p = js_skip_ws(p + 1, end);
    size_t n = 0;
    if (p < end && *p == ']') {
        *out_count = 0;
        return TOUKA_OK;
    }
    for (;;) {
        const char *q = nullptr;
        const touka_status_t st = js_skip_value(p, end, &q, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        n++;
        p = js_skip_ws(q, end);
        if (p < end && *p == ',') {
            p = js_skip_ws(p + 1, end);
            continue;
        }
        if (p < end && *p == ']') {
            *out_count = n;
            return TOUKA_OK;
        }
        return TOUKA_ERR_FORMAT;
    }
}

touka_status_t touka_json_arr_at(touka_json_span_t arr, size_t index, touka_json_span_t *out_val) {
    if (out_val == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    const char *end = arr.p + arr.n;
    const char *p = js_skip_ws(arr.p, end);
    if (p >= end || *p != '[') {
        return TOUKA_ERR_FORMAT;
    }
    p = js_skip_ws(p + 1, end);
    size_t i = 0;
    for (;;) {
        const char *q = nullptr;
        const touka_status_t st = js_skip_value(p, end, &q, 0);
        if (st != TOUKA_OK) {
            return st;
        }
        if (i == index) {
            out_val->p = p;
            out_val->n = (size_t)(q - p);
            return TOUKA_OK;
        }
        i++;
        p = js_skip_ws(q, end);
        if (p < end && *p == ',') {
            p = js_skip_ws(p + 1, end);
            continue;
        }
        return TOUKA_ERR_NOT_FOUND;
    }
}

touka_status_t touka_json_str(touka_json_span_t val, char *out, size_t out_cap, size_t *out_len) {
    if (out == nullptr || out_cap == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (val.n < 2 || val.p[0] != '"' || val.p[val.n - 1] != '"') {
        return TOUKA_ERR_FORMAT;
    }
    const char *p = val.p + 1;
    const char *end = val.p + (val.n - 1);
    size_t o = 0;

#define JS_PUT(byte)                                                                               \
    do {                                                                                           \
        if (o >= out_cap) {                                                                        \
            return TOUKA_ERR_RANGE;                                                                \
        }                                                                                          \
        out[o++] = (char)(byte);                                                                   \
    } while (0)

    while (p < end) {
        const unsigned char c = (unsigned char)*p;
        if (c == '\\') {
            if (p + 1 >= end) {
                return TOUKA_ERR_FORMAT;
            }
            const unsigned char e = (unsigned char)p[1];
            p += 2;
            switch (e) {
            case '"':
                JS_PUT('"');
                break;
            case '\\':
                JS_PUT('\\');
                break;
            case '/':
                JS_PUT('/');
                break;
            case 'b':
                JS_PUT('\b');
                break;
            case 'f':
                JS_PUT('\f');
                break;
            case 'n':
                JS_PUT('\n');
                break;
            case 'r':
                JS_PUT('\r');
                break;
            case 't':
                JS_PUT('\t');
                break;
            case 'u': {
                uint32_t cp = 0;
                if (js_read_hex4(p, end, &cp) != TOUKA_OK) {
                    return TOUKA_ERR_FORMAT;
                }
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    if (p + 2 > end || p[0] != '\\' || p[1] != 'u') {
                        return TOUKA_ERR_FORMAT;
                    }
                    uint32_t lo = 0;
                    if (js_read_hex4(p + 2, end, &lo) != TOUKA_OK) {
                        return TOUKA_ERR_FORMAT;
                    }
                    if (lo < 0xDC00u || lo > 0xDFFFu) {
                        return TOUKA_ERR_FORMAT;
                    }
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    p += 6;
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return TOUKA_ERR_FORMAT;
                }
                if (cp < 0x80u) {
                    JS_PUT(cp);
                } else if (cp < 0x800u) {
                    JS_PUT(0xC0u | (cp >> 6));
                    JS_PUT(0x80u | (cp & 0x3Fu));
                } else if (cp < 0x10000u) {
                    JS_PUT(0xE0u | (cp >> 12));
                    JS_PUT(0x80u | ((cp >> 6) & 0x3Fu));
                    JS_PUT(0x80u | (cp & 0x3Fu));
                } else {
                    JS_PUT(0xF0u | (cp >> 18));
                    JS_PUT(0x80u | ((cp >> 12) & 0x3Fu));
                    JS_PUT(0x80u | ((cp >> 6) & 0x3Fu));
                    JS_PUT(0x80u | (cp & 0x3Fu));
                }
                break;
            }
            default:
                return TOUKA_ERR_FORMAT;
            }
        } else if (c < 0x20) {
            return TOUKA_ERR_FORMAT;
        } else {
            JS_PUT(c);
            p++;
        }
    }
#undef JS_PUT

    if (o >= out_cap) {
        return TOUKA_ERR_RANGE; // reserve room for the NUL terminator
    }
    out[o] = '\0';
    if (out_len != nullptr) {
        *out_len = o;
    }
    return TOUKA_OK;
}

touka_status_t touka_json_u64(touka_json_span_t val, uint64_t *out) {
    if (out == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    const char *p = val.p;
    const char *end = val.p + val.n;
    if (p < end && *p == '-') {
        return TOUKA_ERR_FORMAT; // unsigned only
    }
    uint64_t acc = 0;
    bool any = false;
    for (; p < end; p++) {
        if (*p < '0' || *p > '9') {
            return TOUKA_ERR_FORMAT; // token must be a plain integer
        }
        const uint64_t d = (uint64_t)(*p - '0');
        if (ckd_mul(&acc, acc, 10) || ckd_add(&acc, acc, d)) {
            return TOUKA_ERR_FORMAT; // overflow beyond uint64
        }
        any = true;
    }
    if (!any) {
        return TOUKA_ERR_FORMAT;
    }
    *out = acc;
    return TOUKA_OK;
}
