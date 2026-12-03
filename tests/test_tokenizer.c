// SPDX-License-Identifier: AGPL-3.0-or-later
// Tokenizer round-trip tests (byte-level skeleton).
#include "test_util.h"
#include "touka/status.h"
#include "touka/tokenizer.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    // round trip incl. NUL, ASCII boundary, high bytes, UTF-8 multibyte
    static const uint8_t in[] = {'H', 'i', ',', 0x00, 0x7F, 0x80, 0xFF, '\n', 0xE4, 0xB8, 0xAD};
    uint32_t toks[256];
    size_t tn = 0;
    CHECK(touka_tok_encode_bytes(in, sizeof(in), toks, 256, &tn) == TOUKA_OK);
    CHECK(tn == sizeof(in));
    for (size_t i = 0; i < sizeof(in); i++) {
        CHECK(toks[i] == (uint32_t)in[i]);
    }

    uint8_t out[256];
    size_t on = 0;
    CHECK(touka_tok_decode_bytes(toks, tn, out, sizeof(out), &on) == TOUKA_OK);
    CHECK(on == sizeof(in));
    CHECK(memcmp(in, out, on) == 0);

    // capacity enforcement
    CHECK(touka_tok_encode_bytes(in, sizeof(in), toks, sizeof(in) - 1, &tn) == TOUKA_ERR_RANGE);
    CHECK(touka_tok_decode_bytes(toks, tn, out, tn - 1, &on) == TOUKA_ERR_RANGE);

    // special ids rejected on decode until the real vocab registry lands
    const uint32_t special[] = {TOUKA_TOK_EOS};
    CHECK(touka_tok_decode_bytes(special, 1, out, sizeof(out), &on) == TOUKA_ERR_RANGE);

    // empty input is valid
    CHECK(touka_tok_encode_bytes(nullptr, 0, nullptr, 0, &tn) == TOUKA_OK && tn == 0);
    CHECK(touka_tok_decode_bytes(nullptr, 0, nullptr, 0, &on) == TOUKA_OK && on == 0);

    // null source with non-zero length is invalid
    CHECK(touka_tok_encode_bytes(nullptr, 3, toks, 32, &tn) == TOUKA_ERR_INVALID_ARG);

    // full byte domain round trip
    uint8_t all[256];
    for (unsigned i = 0; i < 256; i++) {
        all[i] = (uint8_t)i;
    }
    CHECK(touka_tok_encode_bytes(all, 256, toks, 256, &tn) == TOUKA_OK && tn == 256);
    CHECK(touka_tok_decode_bytes(toks, 256, out, 256, &on) == TOUKA_OK && on == 256);
    CHECK(memcmp(all, out, 256) == 0);

    CHECK_REPORT();
}
