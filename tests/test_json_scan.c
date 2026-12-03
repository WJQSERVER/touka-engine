// SPDX-License-Identifier: AGPL-3.0-or-later
// Unit tests for the minimal JSON scanner: traversal, escapes, boundaries,
// malformed input rejection.
#include "test_util.h"
#include "touka/json_scan.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct iter_ctx {
    int seen;
    char last_key[8];
};

static touka_json_span_t span_of(const char *s) {
    touka_json_span_t sp;
    sp.p = s;
    sp.n = strlen(s);
    return sp;
}

static bool iter_cb(void *ud, touka_json_span_t key, touka_json_span_t val) {
    (void)val;
    struct iter_ctx *c = (struct iter_ctx *)ud;
    c->seen++;
    c->last_key[0] = key.p[1];
    c->last_key[1] = '\0';
    return true;
}

static bool stop_cb(void *ud, touka_json_span_t key, touka_json_span_t val) {
    (void)key;
    (void)val;
    int *seen = (int *)ud;
    (*seen)++;
    return false; // stop after the first entry
}

int main(void) {
    static const char doc[] =
        "{\"a\":1,\"b\":\"x\\n\\u00e9\",\"files\":[{\"path\":\"w.safetensors\",\"bytes\":10},"
        "{\"path\":\"c.bin\",\"bytes\":2}],\"n\":18446744073709551615}";

    const touka_json_span_t root = span_of(doc);
    CHECK(touka_json_validate(root) == TOUKA_OK);

    // integers
    touka_json_span_t v;
    CHECK(touka_json_obj_get(root, "a", &v) == TOUKA_OK);
    uint64_t u = 0;
    CHECK(touka_json_u64(v, &u) == TOUKA_OK && u == 1);
    CHECK(touka_json_obj_get(root, "n", &v) == TOUKA_OK);
    CHECK(touka_json_u64(v, &u) == TOUKA_OK && u == 18446744073709551615ull);

    // string unescape: \n and BMP \u00e9 -> 2-byte UTF-8
    CHECK(touka_json_obj_get(root, "b", &v) == TOUKA_OK);
    char buf[64];
    size_t blen = 0;
    CHECK(touka_json_str(v, buf, sizeof(buf), &blen) == TOUKA_OK);
    CHECK(blen == 4);
    CHECK(buf[0] == 'x' && buf[1] == '\n' && (unsigned char)buf[2] == 0xC3 &&
          (unsigned char)buf[3] == 0xA9);

    // array navigation
    CHECK(touka_json_obj_get(root, "files", &v) == TOUKA_OK);
    size_t count = 0;
    CHECK(touka_json_arr_count(v, &count) == TOUKA_OK && count == 2);
    touka_json_span_t elem;
    CHECK(touka_json_arr_at(v, 0, &elem) == TOUKA_OK);
    CHECK(touka_json_obj_get(elem, "path", &elem) == TOUKA_OK);
    CHECK(touka_json_str(elem, buf, sizeof(buf), &blen) == TOUKA_OK);
    CHECK(strcmp(buf, "w.safetensors") == 0);
    CHECK(touka_json_obj_get(root, "files", &v) == TOUKA_OK);
    CHECK(touka_json_arr_at(v, 1, &elem) == TOUKA_OK);
    CHECK(touka_json_obj_get(elem, "bytes", &elem) == TOUKA_OK);
    CHECK(touka_json_u64(elem, &u) == TOUKA_OK && u == 2);
    CHECK(touka_json_obj_get(root, "files", &v) == TOUKA_OK);
    CHECK(touka_json_arr_at(v, 2, &elem) == TOUKA_ERR_NOT_FOUND);

    // missing key
    CHECK(touka_json_obj_get(root, "missing", &v) == TOUKA_ERR_NOT_FOUND);

    // surrogate pair: \uD83D\uDE00 -> U+1F600 -> F0 9F 98 80
    static const char emoji_doc[] = "{\"e\":\"\\uD83D\\uDE00\"}";
    CHECK(touka_json_obj_get(span_of(emoji_doc), "e", &v) == TOUKA_OK);
    CHECK(touka_json_str(v, buf, sizeof(buf), &blen) == TOUKA_OK);
    CHECK(blen == 4 && (unsigned char)buf[0] == 0xF0 && (unsigned char)buf[1] == 0x9F &&
          (unsigned char)buf[2] == 0x98 && (unsigned char)buf[3] == 0x80);

    // malformed documents must be rejected
    CHECK(touka_json_validate(span_of("{\"a\" 1}")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("{\"a\":1}x")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("{\"a\":}")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("[1,2")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("{\"a\":\"unterminated")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("{\"a\":\"bad\\qescape\"}")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("{\"a\":-1}")) == TOUKA_OK); // valid JSON...
    CHECK(touka_json_validate(span_of("01")) == TOUKA_OK);
    CHECK(touka_json_validate(span_of("")) == TOUKA_ERR_FORMAT);

    // negative numbers / floats rejected by the unsigned integer reader
    CHECK(touka_json_obj_get(span_of("{\"a\":-1}"), "a", &v) == TOUKA_OK);
    CHECK(touka_json_u64(v, &u) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_obj_get(span_of("{\"a\":1.5}"), "a", &v) == TOUKA_OK);
    CHECK(touka_json_u64(v, &u) == TOUKA_ERR_FORMAT);

    // lone low surrogate rejected
    CHECK(touka_json_validate(span_of("{\"a\":\"\\uDC00\"}")) == TOUKA_ERR_FORMAT);

    // unpaired high surrogate rejected
    CHECK(touka_json_validate(span_of("{\"a\":\"\\uD83D\"}")) == TOUKA_ERR_FORMAT);
    CHECK(touka_json_validate(span_of("{\"a\":\"\\uD83D\\u0041\"}")) == TOUKA_ERR_FORMAT);

    // depth limit
    static char deep[512];
    for (size_t i = 0; i < 128; i++) {
        deep[i] = '[';
        deep[255 - i] = ']';
    }
    deep[256] = '\0';
    CHECK(touka_json_validate(span_of(deep)) == TOUKA_ERR_FORMAT);

    // object foreach iteration order
    static const char iter_doc[] = "{\"x\":1,\"y\":2,\"z\":3}";
    struct iter_ctx ictx = {0, {0}};
    CHECK(touka_json_obj_foreach(span_of(iter_doc), &ictx, iter_cb) == TOUKA_OK);
    CHECK(ictx.seen == 3);
    CHECK(ictx.last_key[0] == 'z');

    // foreach early stop
    struct stop_ctx {
        int seen;
    } sctx = {0};
    CHECK(touka_json_obj_foreach(span_of(iter_doc), &sctx, stop_cb) == TOUKA_OK);
    CHECK(sctx.seen == 1);

    // foreach on non-object
    CHECK(touka_json_obj_foreach(span_of("[1,2]"), &sctx, stop_cb) == TOUKA_ERR_FORMAT);

    CHECK_REPORT();
}
