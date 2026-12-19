// SPDX-License-Identifier: AGPL-3.0-or-later
// Zero-conversion LAMQ repository loader. See include/touka/loader.h.
#include "touka/loader.h"
#include "touka/json_scan.h"
#include "touka/log.h"
#include "touka/pal.h"
#include "touka/sha256.h"
#include <stdckdint.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOUKA_MAX_FILES 4096u
#define TOUKA_MAX_HEADER_BYTES (64ull * 1024ull * 1024ull) // safetensors header sanity cap

struct touka_repo {
    uint32_t format_version;
    touka_repo_file_t *files;
    size_t file_count; // == number of mapped files at any time (used for cleanup)
    size_t file_alloc;
    touka_tensor_info_t *tensors;
    size_t tensor_count;
    size_t tensor_cap;
};

// ---- helpers ------------------------------------------------------------------------

static touka_status_t path_join(const char *dir, const char *rel, char *out, size_t cap) {
    const size_t dl = strlen(dir);
    const char *sep = (dl > 0 && dir[dl - 1] != '/' && dir[dl - 1] != '\\') ? "/" : "";
    const int n = snprintf(out, cap, "%s%s%s", dir, sep, rel);
    if (n < 0 || (size_t)n >= cap) {
        return TOUKA_ERR_RANGE;
    }
    return TOUKA_OK;
}

bool touka_repo_path_is_safe(const char *rel_path) {
    if (rel_path == nullptr || rel_path[0] == '\0') {
        return false;
    }
    if (strchr(rel_path, '\\') != nullptr) {
        return false; // backslashes are never allowed (normalization ambiguity)
    }
    if (rel_path[0] == '/') {
        return false; // absolute
    }
    if (strlen(rel_path) >= 2 && rel_path[1] == ':') {
        return false; // drive letter
    }
    for (const char *p = rel_path; *p != '\0'; p++) {
        if ((unsigned char)*p < 0x20u) {
            return false; // control characters
        }
    }
    const char *p = rel_path;
    while (*p != '\0') {
        const char *slash = strchr(p, '/');
        const size_t clen = (slash != nullptr) ? (size_t)(slash - p) : strlen(p);
        if (clen == 0) {
            return false; // empty component ("//" or trailing '/')
        }
        if (clen == 2 && p[0] == '.' && p[1] == '.') {
            return false; // parent traversal
        }
        if (slash == nullptr) {
            break;
        }
        p = slash + 1;
    }
    return true;
}

static uint64_t read_le64(const unsigned char *p) {
    return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32) | ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) | ((uint64_t)p[7] << 56);
}

static bool has_suffix(const char *s, const char *suffix) {
    const size_t ls = strlen(s);
    const size_t lf = strlen(suffix);
    return ls >= lf && strcmp(s + ls - lf, suffix) == 0;
}

static size_t dtype_size(const char *dtype) {
    if (strcmp(dtype, "F64") == 0) return 8;
    if (strcmp(dtype, "F32") == 0) return 4;
    if (strcmp(dtype, "F16") == 0) return 2;
    if (strcmp(dtype, "BF16") == 0) return 2;
    if (strcmp(dtype, "I64") == 0) return 8;
    if (strcmp(dtype, "I32") == 0) return 4;
    if (strcmp(dtype, "I16") == 0) return 2;
    if (strcmp(dtype, "I8") == 0) return 1;
    if (strcmp(dtype, "U8") == 0) return 1;
    if (strcmp(dtype, "U16") == 0) return 2;
    if (strcmp(dtype, "U32") == 0) return 4;  // official head_packed code streams
    if (strcmp(dtype, "U64") == 0) return 8;
    return 0;
}

static touka_status_t repo_push_tensor(touka_repo_t *repo, const touka_tensor_info_t *ti) {
    if (repo->tensor_count == repo->tensor_cap) {
        size_t ncap = (repo->tensor_cap == 0) ? 16 : repo->tensor_cap * 2;
        size_t bytes = 0;
        if (ckd_mul(&bytes, ncap, sizeof(touka_tensor_info_t))) {
            return TOUKA_ERR_NOMEM;
        }
        touka_tensor_info_t *nv = (touka_tensor_info_t *)realloc(repo->tensors, bytes);
        if (nv == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        repo->tensors = nv;
        repo->tensor_cap = ncap;
    }
    repo->tensors[repo->tensor_count++] = *ti;
    return TOUKA_OK;
}

// ---- safetensors header parsing ------------------------------------------------------

typedef struct {
    touka_repo_t *repo;
    size_t file_index;
    uint64_t data_base; // == 8 + header_len
    uint64_t map_len;
    touka_status_t err;
} st_ctx_t;

static bool st_entry_cb(void *ud, touka_json_span_t key, touka_json_span_t val) {
    st_ctx_t *ctx = (st_ctx_t *)ud;

    if (key.n < 2 || key.p[0] != '"') {
        TOUKA_LOGE("dbg-cb: key format (n=%zu)", key.n);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    const size_t klen = key.n - 2;
    const char *kname = key.p + 1;
    if (memchr(kname, '\\', klen) != nullptr) {
        ctx->err = TOUKA_ERR_FORMAT; // escaped tensor names unsupported (spec: plain ASCII)
        return false;
    }
    if (klen == 12 && memcmp(kname, "__metadata__", 12) == 0) {
        return true; // metadata block is skipped but must stay well-formed
    }
    if (klen == 0 || klen >= TOUKA_REPO_MAX_TENSOR_NAME) {
        char nm[64] = {0};
        memcpy(nm, kname, klen < 63 ? klen : 63);
        TOUKA_LOGE("dbg-cb: name len %zu (%s)", klen, nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }

    // dtype
    touka_json_span_t v;
    if (touka_json_obj_get(val, "dtype", &v) != TOUKA_OK) {
        char nm[64] = {0};
        memcpy(nm, kname, klen < 63 ? klen : 63);
        TOUKA_LOGE("dbg-cb: %s dtype get FAIL", nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    char dtype[8];
    if (touka_json_str(v, dtype, sizeof(dtype), nullptr) != TOUKA_OK) {
        char nm[64] = {0};
        memcpy(nm, kname, klen < 63 ? klen : 63);
        TOUKA_LOGE("dbg-cb: %s dtype str FAIL", nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    const size_t dtsz = dtype_size(dtype);
    if (dtsz == 0) {
        char nm[64] = {0};
        memcpy(nm, kname, klen < 63 ? klen : 63);
        TOUKA_LOGE("dbg-cb: %s unknown dtype %s", nm, dtype);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }

    // shape
    char nm[64] = {0};
    memcpy(nm, kname, klen < 63 ? klen : 63);
    if (touka_json_obj_get(val, "shape", &v) != TOUKA_OK) {
        TOUKA_LOGE("dbg-cb: %s shape get FAIL", nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    size_t nd = 0;
    if (touka_json_arr_count(v, &nd) != TOUKA_OK || nd == 0 || nd > TOUKA_REPO_MAX_SHAPE_DIMS) {
        TOUKA_LOGE("dbg-cb: %s shape count FAIL (%zu)", nm, nd);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    uint64_t dims[TOUKA_REPO_MAX_SHAPE_DIMS] = {0};
    for (size_t i = 0; i < nd; i++) {
        touka_json_span_t dv;
        if (touka_json_arr_at(v, i, &dv) != TOUKA_OK || touka_json_u64(dv, &dims[i]) != TOUKA_OK) {
            TOUKA_LOGE("dbg-cb: %s dim %zu FAIL", nm, i);
            ctx->err = TOUKA_ERR_FORMAT;
            return false;
        }
    }

    // data_offsets
    if (touka_json_obj_get(val, "data_offsets", &v) != TOUKA_OK) {
        TOUKA_LOGE("dbg-cb: %s offsets get FAIL", nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    size_t noff = 0;
    uint64_t off[2] = {0, 0};
    if (touka_json_arr_count(v, &noff) != TOUKA_OK || noff != 2) {
        TOUKA_LOGE("dbg-cb: %s offsets count FAIL", nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    for (size_t i = 0; i < 2; i++) {
        touka_json_span_t ov;
        if (touka_json_arr_at(v, i, &ov) != TOUKA_OK || touka_json_u64(ov, &off[i]) != TOUKA_OK) {
            TOUKA_LOGE("dbg-cb: %s off %zu FAIL", nm, i);
            ctx->err = TOUKA_ERR_FORMAT;
            return false;
        }
    }
    if (off[0] > off[1]) {
        TOUKA_LOGE("dbg-cb: %s off[0]>off[1]", nm);
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    uint64_t abs_end = 0;
    if (ckd_add(&abs_end, ctx->data_base, off[1]) || abs_end > ctx->map_len) {
        TOUKA_LOGE("dbg-cb: %s extends past EOF (abs_end=%llu map_len=%zu)", nm,
                   (unsigned long long)abs_end, ctx->map_len);
        ctx->err = TOUKA_ERR_FORMAT; // tensor extends past end of file
        return false;
    }

    // element-count consistency: prod(shape) * dtype_size == byte length
    uint64_t numel = 1;
    bool overflow = false;
    for (size_t i = 0; i < nd; i++) {
        if (ckd_mul(&numel, numel, dims[i])) {
            overflow = true;
            break;
        }
    }
    uint64_t expected = 0;
    if (overflow || ckd_mul(&expected, numel, (uint64_t)dtsz)) {
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }
    if (expected != off[1] - off[0]) {
        TOUKA_LOGE("dbg-cb: %s prod mismatch (%llu != %llu)", nm,
                   (unsigned long long)expected,
                   (unsigned long long)(off[1] - off[0]));
        ctx->err = TOUKA_ERR_FORMAT;
        return false;
    }

    touka_tensor_info_t ti;
    memset(&ti, 0, sizeof(ti));
    memcpy(ti.name, kname, klen);
    ti.name[klen] = '\0';
    strcpy(ti.dtype, dtype); // NOLINT: bounded — dtype[8] fits 4-char codes + NUL
    ti.ndim = (uint32_t)nd;
    for (size_t i = 0; i < nd; i++) {
        ti.shape[i] = dims[i];
    }
    ti.data_begin = ctx->data_base + off[0];
    ti.data_end = abs_end;
    ti.elem_count = numel;
    ti.file_index = (uint32_t)ctx->file_index;

    ctx->err = repo_push_tensor(ctx->repo, &ti);
    return ctx->err == TOUKA_OK;
}

static touka_status_t parse_safetensors(touka_repo_t *repo, size_t file_index) {
    touka_repo_file_t *f = &repo->files[file_index];
    if (f->map_len < 8) {
        return TOUKA_ERR_FORMAT;
    }
    const uint64_t hdr_len = read_le64((const unsigned char *)f->map_addr);
    if (hdr_len == 0 || hdr_len > TOUKA_MAX_HEADER_BYTES) {
        return TOUKA_ERR_FORMAT;
    }
    uint64_t data_base = 0;
    if (ckd_add(&data_base, 8, hdr_len) || data_base > f->map_len) {
        return TOUKA_ERR_FORMAT;
    }
    touka_json_span_t hdr;
    hdr.p = (const char *)f->map_addr + 8;
    hdr.n = (size_t)hdr_len;

    st_ctx_t ctx;
    ctx.repo = repo;
    ctx.file_index = file_index;
    ctx.data_base = data_base;
    ctx.map_len = f->map_len;
    ctx.err = TOUKA_OK;

    const touka_status_t st = touka_json_obj_foreach(hdr, &ctx, st_entry_cb);
    if (st != TOUKA_OK) {
        return st;
    }
    return ctx.err;
}

// ---- split.json parsing -----------------------------------------------------------------

static touka_status_t parse_files_array(touka_repo_t *repo, const char *dir,
                                        const touka_json_span_t files) {
    size_t nf = 0;
    if (touka_json_arr_count(files, &nf) != TOUKA_OK || nf == 0 || nf > TOUKA_MAX_FILES) {
        return TOUKA_ERR_FORMAT;
    }
    repo->files = (touka_repo_file_t *)calloc(nf, sizeof(touka_repo_file_t));
    if (repo->files == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    repo->file_alloc = nf;

    for (size_t i = 0; i < nf; i++) {
        touka_json_span_t elem;
        if (touka_json_arr_at(files, i, &elem) != TOUKA_OK) {
            return TOUKA_ERR_FORMAT;
        }
        touka_json_span_t v;
        if (touka_json_obj_get(elem, "path", &v) != TOUKA_OK) {
            return TOUKA_ERR_FORMAT;
        }
        char rel[TOUKA_REPO_MAX_PATH];
        if (touka_json_str(v, rel, sizeof(rel), nullptr) != TOUKA_OK) {
            return TOUKA_ERR_FORMAT; // malformed or over-long path (spec: <= 255 bytes)
        }
        if (!touka_repo_path_is_safe(rel)) {
            TOUKA_LOGE("split.json: unsafe file path rejected: \"%s\"", rel);
            return TOUKA_ERR_INVALID_ARG;
        }
        uint64_t fbytes = 0;
        if (touka_json_obj_get(elem, "bytes", &v) != TOUKA_OK ||
            touka_json_u64(v, &fbytes) != TOUKA_OK) {
            return TOUKA_ERR_FORMAT;
        }
        char sha[65] = {0};
        if (touka_json_obj_get(elem, "sha256", &v) == TOUKA_OK) {
            if (touka_json_str(v, sha, sizeof(sha), nullptr) != TOUKA_OK) {
                return TOUKA_ERR_FORMAT;
            }
        }

        char path[768];
        touka_status_t st = path_join(dir, rel, path, sizeof(path));
        if (st != TOUKA_OK) {
            return st;
        }
        void *addr = nullptr;
        size_t mlen = 0;
        st = touka_pal_map_file_ro(path, &addr, &mlen);
        if (st != TOUKA_OK) {
            return st;
        }
        if (fbytes != 0 && mlen != (size_t)fbytes) {
            TOUKA_LOGE("split.json: size mismatch for \"%s\": declared %llu, mapped %zu", rel,
                       (unsigned long long)fbytes, mlen);
            touka_pal_map_release(addr, mlen);
            return TOUKA_ERR_FORMAT;
        }
        if (sha[0] != '\0') {
            // Full-file checksum (docs/model-format.md §6): mandatory whenever the
            // manifest declares a digest; empty sha256 = skip (multi-GB cold.bin
            // may opt out and verify per-page later).
            uint8_t digest[32];
            char got[65];
            touka_sha256_buffer(addr, mlen, digest);
            touka_sha256_hex(digest, got);
            if (strcmp(got, sha) != 0) {
                TOUKA_LOGE("split.json: sha256 mismatch for \"%s\": want %.16s… got %.16s…", rel,
                           sha, got);
                touka_pal_map_release(addr, mlen);
                return TOUKA_ERR_FORMAT;
            }
        }

        touka_repo_file_t *f = &repo->files[repo->file_count];
        strcpy(f->rel_path, rel); // NOLINT: rel is <= 255 bytes by touka_json_str contract
        strcpy(f->sha256, sha);   // NOLINT: sha is <= 64 bytes by buffer contract
        f->bytes = fbytes;
        f->map_addr = addr;
        f->map_len = mlen;
        repo->file_count++;

        if (has_suffix(rel, ".safetensors")) {
            TOUKA_LOGI("dbg: parsing safetensors %s", rel);
            st = parse_safetensors(repo, repo->file_count - 1);
            if (st != TOUKA_OK) {
                TOUKA_LOGE("dbg: parse_safetensors(%s) -> %s", rel,
                           touka_status_str(st));
                return st;
            }
        }
    }
    return TOUKA_OK;
}

// ---- public API -------------------------------------------------------------------------

touka_status_t touka_repo_open(const char *dir, touka_repo_t **out_repo) {
    if (dir == nullptr || out_repo == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_repo = nullptr;

    touka_repo_t *repo = (touka_repo_t *)calloc(1, sizeof(*repo));
    if (repo == nullptr) {
        return TOUKA_ERR_NOMEM;
    }

    char path[512];
    void *jmap = nullptr;
    size_t jlen = 0;
    touka_status_t st;

    st = path_join(dir, "split.json", path, sizeof(path));
    if (st != TOUKA_OK) {
        goto fail;
    }
    st = touka_pal_map_file_ro(path, &jmap, &jlen);
    if (st != TOUKA_OK) {
        goto fail;
    }

    const touka_json_span_t doc = {jmap, jlen};
    st = touka_json_validate(doc);
    if (st != TOUKA_OK) {
        goto fail;
    }

    touka_json_span_t v;
    uint64_t fv = 0;
    st = touka_json_obj_get(doc, "format_version", &v);
    if (st == TOUKA_ERR_NOT_FOUND) {
        st = TOUKA_ERR_FORMAT;
    }
    if (st != TOUKA_OK) {
        goto fail;
    }
    if (touka_json_u64(v, &fv) != TOUKA_OK || fv == 0 || fv > UINT32_MAX) {
        st = TOUKA_ERR_FORMAT;
        goto fail;
    }
    repo->format_version = (uint32_t)fv;

    st = touka_json_obj_get(doc, "files", &v);
    if (st == TOUKA_ERR_NOT_FOUND) {
        st = TOUKA_ERR_FORMAT;
    }
    if (st != TOUKA_OK) {
        goto fail;
    }
    st = parse_files_array(repo, dir, v);

    touka_pal_map_release(jmap, jlen);
    jmap = nullptr;
    if (st != TOUKA_OK) {
        goto fail;
    }

    *out_repo = repo;
    return TOUKA_OK;

fail:
    if (jmap != nullptr) {
        touka_pal_map_release(jmap, jlen);
    }
    for (size_t i = 0; i < repo->file_count; i++) {
        if (repo->files[i].map_addr != nullptr) {
            touka_pal_map_release(repo->files[i].map_addr, repo->files[i].map_len);
        }
    }
    free(repo->files);
    free(repo->tensors);
    free(repo);
    return st;
}

touka_status_t touka_repo_close(touka_repo_t *repo) {
    if (repo == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < repo->file_count; i++) {
        if (repo->files[i].map_addr != nullptr) {
            touka_pal_map_release(repo->files[i].map_addr, repo->files[i].map_len);
        }
    }
    free(repo->files);
    free(repo->tensors);
    free(repo);
    return TOUKA_OK;
}

uint32_t touka_repo_format_version(const touka_repo_t *repo) {
    return repo != nullptr ? repo->format_version : 0;
}

size_t touka_repo_file_count(const touka_repo_t *repo) {
    return repo != nullptr ? repo->file_count : 0;
}

const touka_repo_file_t *touka_repo_file_at(const touka_repo_t *repo, size_t index) {
    if (repo == nullptr || index >= repo->file_count) {
        return nullptr;
    }
    return &repo->files[index];
}

size_t touka_repo_tensor_count(const touka_repo_t *repo) {
    return repo != nullptr ? repo->tensor_count : 0;
}

const touka_tensor_info_t *touka_repo_tensor_at(const touka_repo_t *repo, size_t index) {
    if (repo == nullptr || index >= repo->tensor_count) {
        return nullptr;
    }
    return &repo->tensors[index];
}

const touka_tensor_info_t *touka_repo_find_tensor(const touka_repo_t *repo, const char *name) {
    if (repo == nullptr || name == nullptr) {
        return nullptr;
    }
    for (size_t i = 0; i < repo->tensor_count; i++) {
        if (strcmp(repo->tensors[i].name, name) == 0) {
            return &repo->tensors[i];
        }
    }
    return nullptr;
}
