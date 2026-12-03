// SPDX-License-Identifier: AGPL-3.0-or-later
// Deterministic fake LAMQ repo writer (see include/touka/fake_model.h).
#include "touka/fake_model.h"
#include "touka/sha256.h"
#include "touka/status.h"
#include "touka/tmpdir.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAKE_DATA_BYTES 568

static void fill_data(unsigned char *data) {
    // blk.0.attn.q: F32 [4,4] — q[i] = 0.5 * i
    float *q = (float *)data;
    for (unsigned i = 0; i < 16; i++) {
        q[i] = 0.5f * (float)i;
    }
    // blk.0.attn.k: F16 [4,4] — deterministic half bit patterns (1.0 + i ulp-ish)
    unsigned short *k = (unsigned short *)(data + 64);
    for (unsigned i = 0; i < 16; i++) {
        k[i] = (unsigned short)(0x3C00u + i);
    }
    // output.norm: F32 [4]
    float *n = (float *)(data + 96);
    n[0] = 1.0f;
    n[1] = 0.5f;
    n[2] = 0.25f;
    n[3] = 0.125f;
    // cold.page.0: U8 [64] — data[i] = i
    for (unsigned i = 0; i < 64; i++) {
        data[112 + i] = (unsigned char)i;
    }
    // blk.0.expert0: F32 [48] — MoE expert 0 (3×[4×4] SwiGLU stack)
    float *e0 = (float *)(data + 176);
    for (unsigned i = 0; i < 48; i++) {
        e0[i] = -1.0f + 0.125f * (float)i;
    }
    // blk.0.expert1: F32 [48] — MoE expert 1
    float *e1 = (float *)(data + 368);
    for (unsigned i = 0; i < 48; i++) {
        e1[i] = 1.0f - 0.0625f * (float)i;
    }
    // blk0.router: F32 [2] — router logits for the two experts
    float *r = (float *)(data + 560);
    r[0] = 0.25f;
    r[1] = -0.5f;
}

static touka_status_t write_file(const char *dir, const char *name, const void *data, size_t len) {
    char path[768];
    const size_t dl = strlen(dir);
    const int n = snprintf(path, sizeof(path), "%s%s%s", dir,
                           (dl > 0 && dir[dl - 1] != '/' && dir[dl - 1] != '\\') ? "/" : "", name);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        return TOUKA_ERR_RANGE;
    }
    FILE *fp = fopen(path, "wb");
    if (fp == nullptr) {
        return TOUKA_ERR_IO;
    }
    const size_t w = fwrite(data, 1, len, fp);
    const int fc = fclose(fp);
    if (w != len || fc != 0) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

touka_status_t touka_fake_model_write(const char *dir) {
    // weights.safetensors = [u64 header_len][header JSON][176 B data]
    unsigned char *blob = (unsigned char *)malloc(8 + 1024 + FAKE_DATA_BYTES);
    if (blob == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    const char *header =
        "{\"blk.0.attn.q\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[0,64]},"
        "\"blk.0.attn.k\":{\"dtype\":\"F16\",\"shape\":[4,4],\"data_offsets\":[64,96]},"
        "\"output.norm\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[96,112]},"
        "\"cold.page.0\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[112,176]},"
        "\"blk.0.expert0\":{\"dtype\":\"F32\",\"shape\":[48],\"data_offsets\":[176,368]},"
        "\"blk.0.expert1\":{\"dtype\":\"F32\",\"shape\":[48],\"data_offsets\":[368,560]},"
        "\"blk0.router\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[560,568]},"
        "\"__metadata__\":{\"format\":\"touka-fake-1\"}}";
    const size_t hdr_len = strlen(header);
    const uint64_t total = 8 + (uint64_t)hdr_len + FAKE_DATA_BYTES;

    for (size_t i = 0; i < 8; i++) {
        blob[i] = (unsigned char)(((uint64_t)hdr_len >> (8 * i)) & 0xFFu); // little-endian
    }
    memcpy(blob + 8, header, hdr_len);
    fill_data(blob + 8 + hdr_len);
    const size_t st_bytes = (size_t)(8 + hdr_len + FAKE_DATA_BYTES);

    // Embed the real digest so loader checksum verification is exercised.
    uint8_t digest[32];
    char sha_hex[65];
    touka_sha256_buffer(blob, st_bytes, digest);
    touka_sha256_hex(digest, sha_hex);

    char jbuf[512];
    int n = snprintf(jbuf, sizeof(jbuf),
                     "{\"format_version\":1,\"files\":[{\"path\":\"weights.safetensors\","
                     "\"bytes\":%llu,\"sha256\":\"%s\"}]}",
                     (unsigned long long)total, sha_hex);
    if (n < 0 || (size_t)n >= sizeof(jbuf)) {
        free(blob);
        return TOUKA_ERR_RANGE;
    }

    const touka_status_t st1 = write_file(dir, "split.json", jbuf, (size_t)n);
    const touka_status_t st2 = write_file(dir, "weights.safetensors", blob, st_bytes);
    free(blob);
    if (st1 != TOUKA_OK) return st1;
    return st2;
}

touka_status_t touka_fake_model_write_evil(const char *dir) {
    // Path traversal fixture: the loader must reject "../escape.safetensors".
    const char *jbuf =
        "{\"format_version\":1,\"files\":[{\"path\":\"../escape.safetensors\",\"bytes\":1,"
        "\"sha256\":\"evil\"}]}";
    return write_file(dir, "split.json", jbuf, strlen(jbuf));
}
