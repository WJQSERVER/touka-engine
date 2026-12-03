// SPDX-License-Identifier: AGPL-3.0-or-later
// SHA-256 known-answer tests (NIST FIPS 180-4 examples + incremental API).
#include "test_util.h"
#include "touka/sha256.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void expect_hex(const char *msg, const char *want, const uint8_t digest[32]) {
    char hex[65];
    touka_sha256_hex(digest, hex);
    CHECK(strcmp(hex, want) == 0);
    if (strcmp(hex, want) != 0) {
        TOUKA_LOGE("%s: want %s got %s", msg, want, hex);
    }
}

int main(void) {
    uint8_t d[32];

    // NIST example: "abc"
    touka_sha256_buffer("abc", 3, d);
    expect_hex("sha256(abc)", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", d);

    // NIST example: 2-block message
    touka_sha256_buffer("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56, d);
    expect_hex("sha256(2-block)",
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", d);

    // empty message
    touka_sha256_buffer(nullptr, 0, d);
    expect_hex("sha256(empty)", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               d);

    // incremental across buffer boundaries == one-shot
    static const char msg[] =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopqabcdbcdecdefdefgefghfghighijhijkij"
        "kljklmklmnlmnomnopnopq";
    touka_sha256_t ctx;
    touka_sha256_init(&ctx);
    const size_t total = strlen(msg);
    for (size_t off = 0; off < total; off += 7) { // odd chunk size crosses 64-byte blocks
        size_t take = total - off;
        if (take > 7) {
            take = 7;
        }
        touka_sha256_update(&ctx, msg + off, take);
    }
    uint8_t d2[32];
    touka_sha256_final(&ctx, d2);
    touka_sha256_buffer(msg, total, d);
    CHECK(memcmp(d, d2, 32) == 0);

    // 1,000,000 × 'a' (NIST long vector), fed in 64 KiB chunks
    static char chunk[65536];
    memset(chunk, 'a', sizeof(chunk));
    touka_sha256_init(&ctx);
    for (size_t i = 0; i < 1000000 / sizeof(chunk); i++) {
        touka_sha256_update(&ctx, chunk, sizeof(chunk));
    }
    touka_sha256_update(&ctx, chunk, 1000000 % sizeof(chunk));
    touka_sha256_final(&ctx, d);
    expect_hex("sha256(1e6 x 'a')", "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
               d);

    CHECK_REPORT();
}
