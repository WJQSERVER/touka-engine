// SPDX-License-Identifier: AGPL-3.0-or-later
// End-to-end loader tests: fake repo round trip, tensor spot checks, path
// traversal rejection, security policy unit tests.
#include "test_util.h"
#include "touka/fake_model.h"
#include "touka/loader.h"
#include "touka/status.h"
#include "touka/tmpdir.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static touka_status_t remove_in(const char *dir, const char *name) {
    char path[512];
    const int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        return TOUKA_ERR_RANGE;
    }
    return touka_testutil_remove_file(path);
}

static void test_path_safety(void) {
    CHECK(touka_repo_path_is_safe("weights.safetensors"));
    CHECK(touka_repo_path_is_safe("sub/dir/w.bin"));
    CHECK(!touka_repo_path_is_safe(nullptr));
    CHECK(!touka_repo_path_is_safe(""));
    CHECK(!touka_repo_path_is_safe("/abs/path"));
    CHECK(!touka_repo_path_is_safe("a/../b"));
    CHECK(!touka_repo_path_is_safe(".."));
    CHECK(!touka_repo_path_is_safe("../x"));
    CHECK(!touka_repo_path_is_safe("x/.."));
    CHECK(!touka_repo_path_is_safe("a//b"));
    CHECK(!touka_repo_path_is_safe("a\\b"));
    CHECK(!touka_repo_path_is_safe("C:/x"));
    CHECK(!touka_repo_path_is_safe("a\x01b"));
}

static int test_open_fake_repo(void) {
    char dir[256];
    CHECK(touka_testutil_unique_dir("loader", dir, sizeof(dir)) == TOUKA_OK);
    CHECK(touka_fake_model_write(dir) == TOUKA_OK);

    touka_repo_t *repo = nullptr;
    const touka_status_t ost = touka_repo_open(dir, &repo);
    if (ost != TOUKA_OK || repo == nullptr) {
        TOUKA_LOGE("repo_open unexpectedly failed (%s) — aborting before null deref",
                   touka_status_str(ost));
        return 1;
    }
    CHECK(ost == TOUKA_OK);
    CHECK(touka_repo_format_version(repo) == 1);
    CHECK(touka_repo_file_count(repo) == 1);
    CHECK(touka_repo_tensor_count(repo) == 7);

    const touka_repo_file_t *f = touka_repo_file_at(repo, 0);
    CHECK(f != nullptr);
    CHECK(strcmp(f->rel_path, "weights.safetensors") == 0);
    // digest is now a real 64-char lowercase hex sha256
    CHECK(strlen(f->sha256) == 64);
    bool hex_ok = true;
    for (size_t i = 0; i < 64; i++) {
        const char c = f->sha256[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            hex_ok = false;
        }
    }
    CHECK(hex_ok);
    CHECK(f->bytes > 0);
    CHECK(f->map_addr != nullptr);
    CHECK(f->map_len == f->bytes);

    // tensor metadata
    const touka_tensor_info_t *q = touka_repo_find_tensor(repo, "blk.0.attn.q");
    CHECK(q != nullptr);
    CHECK(strcmp(q->dtype, "F32") == 0);
    CHECK(q->ndim == 2);
    CHECK(q->shape[0] == 4 && q->shape[1] == 4);
    CHECK(q->elem_count == 16);
    CHECK(q->data_end - q->data_begin == 64);
    CHECK(q->file_index == 0);

    const touka_tensor_info_t *k = touka_repo_find_tensor(repo, "blk.0.attn.k");
    CHECK(k != nullptr);
    CHECK(strcmp(k->dtype, "F16") == 0);
    CHECK(k->elem_count == 16);
    CHECK(k->data_end - k->data_begin == 32);

    const touka_tensor_info_t *cold = touka_repo_find_tensor(repo, "cold.page.0");
    CHECK(cold != nullptr);
    CHECK(strcmp(cold->dtype, "U8") == 0);
    CHECK(cold->ndim == 1 && cold->shape[0] == 64);

    CHECK(touka_repo_find_tensor(repo, "nope") == nullptr);
    CHECK(touka_repo_tensor_at(repo, 7) == nullptr);
    CHECK(touka_repo_tensor_at(repo, 3) != nullptr);
    CHECK(touka_repo_tensor_at(repo, 4) != nullptr); // blk.0.expert0

    // data spot checks through the mapped file
    const unsigned char *base = (const unsigned char *)f->map_addr;
    float v0 = 0.0f;
    float v3 = 0.0f;
    memcpy(&v0, base + q->data_begin + 0, sizeof(v0));
    memcpy(&v3, base + q->data_begin + 12, sizeof(v3));
    CHECK(v0 == 0.0f);
    CHECK(v3 == 1.5f);
    CHECK(base[cold->data_begin + 5] == 5);

    CHECK(touka_repo_close(repo) == TOUKA_OK);

    CHECK(remove_in(dir, "split.json") == TOUKA_OK);
    CHECK(remove_in(dir, "weights.safetensors") == TOUKA_OK);
    CHECK(touka_testutil_remove_dir(dir) == TOUKA_OK);
    return 0;
}

static void test_reject_traversal(void) {
    char dir[256];
    CHECK(touka_testutil_unique_dir("evil", dir, sizeof(dir)) == TOUKA_OK);
    CHECK(touka_fake_model_write_evil(dir) == TOUKA_OK);

    touka_repo_t *repo = nullptr;
    CHECK(touka_repo_open(dir, &repo) == TOUKA_ERR_INVALID_ARG);
    CHECK(repo == nullptr);

    CHECK(remove_in(dir, "split.json") == TOUKA_OK);
    CHECK(touka_testutil_remove_dir(dir) == TOUKA_OK);
}

static void test_reject_checksum_mismatch(void) {
    char dir[256];
    CHECK(touka_testutil_unique_dir("corrupt", dir, sizeof(dir)) == TOUKA_OK);
    CHECK(touka_fake_model_write(dir) == TOUKA_OK);

    // Flip one payload byte of the safetensors file → digest no longer matches.
    char path[512];
    snprintf(path, sizeof(path), "%s/weights.safetensors", dir);
    FILE *fp = fopen(path, "r+b");
    if (fp == nullptr) {
        CHECK(false);
        return;
    }
    CHECK(fseek(fp, -1, SEEK_END) == 0);
    const unsigned char flipped = 0xFFu ^ 0x00u;
    CHECK(fwrite(&flipped, 1, 1, fp) == 1); // last byte was 63 (U8 pattern), not 0xFF
    CHECK(fclose(fp) == 0);

    touka_repo_t *repo = nullptr;
    CHECK(touka_repo_open(dir, &repo) == TOUKA_ERR_FORMAT);
    CHECK(repo == nullptr);

    CHECK(remove_in(dir, "split.json") == TOUKA_OK);
    CHECK(remove_in(dir, "weights.safetensors") == TOUKA_OK);
    CHECK(touka_testutil_remove_dir(dir) == TOUKA_OK);
}

static void test_reject_garbage(void) {
    char dir[256];
    CHECK(touka_testutil_unique_dir("garbage", dir, sizeof(dir)) == TOUKA_OK);
    CHECK(touka_testutil_mkdir(dir) == TOUKA_OK);

    touka_repo_t *repo = nullptr;
    // missing split.json
    CHECK(touka_repo_open(dir, &repo) == TOUKA_ERR_IO);
    // corrupt split.json — write via tool contract: reuse write_evil then overwrite content
    // (simplest: call write_evil which writes an otherwise well-formed but unsafe manifest,
    //  already covered above; here assert a nonexistent dir fails)
    CHECK(touka_repo_open("definitely/does/not/exist", &repo) == TOUKA_ERR_IO);

    CHECK(touka_testutil_remove_dir(dir) == TOUKA_OK);
}

int main(void) {
    test_path_safety();
    if (test_open_fake_repo() != 0) {
        return 1;
    }
    test_reject_traversal();
    test_reject_checksum_mismatch();
    test_reject_garbage();
    CHECK_REPORT();
}
