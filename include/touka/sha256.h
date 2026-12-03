// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — SHA-256 (FIPS 180-4), zero-dependency. Used for LAMQ repo
// file checksums (docs/model-format.md §2/§6).
#ifndef TOUKA_SHA256_H
#define TOUKA_SHA256_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_sha256 {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t buflen;
} touka_sha256_t;

void touka_sha256_init(touka_sha256_t *ctx);
void touka_sha256_update(touka_sha256_t *ctx, const void *data, size_t len);
void touka_sha256_final(touka_sha256_t *ctx, uint8_t out_digest[32]);
// Convenience: lowercase hex (65 bytes incl. NUL).
void touka_sha256_hex(const uint8_t digest[32], char out_hex[65]);
// One-shot helper over a contiguous buffer.
void touka_sha256_buffer(const void *data, size_t len, uint8_t out_digest[32]);

#ifdef __cplusplus
}
#endif
#endif
