// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — zero-conversion LAMQ model repository loader (charter §3.1).
//
// Layout-descriptor driven (plan v1.1 §1 R1 mitigation): tensor placement and
// pagination come from split.json metadata, never hardcoded, so divergence
// from the official LookAtMyQuant format converges in the metadata layer.
#ifndef TOUKA_LOADER_H
#define TOUKA_LOADER_H

#include "touka/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TOUKA_REPO_MAX_PATH 256
#define TOUKA_REPO_MAX_TENSOR_NAME 128
#define TOUKA_REPO_MAX_SHAPE_DIMS 8

typedef struct touka_repo_file {
    char rel_path[TOUKA_REPO_MAX_PATH];
    char sha256[65];    // as declared in split.json; full verification lands Phase 1 W2
    uint64_t bytes;     // declared size (0 = unspecified)
    void *map_addr;     // PAL read-only mapping
    size_t map_len;
} touka_repo_file_t;

typedef struct touka_tensor_info {
    char name[TOUKA_REPO_MAX_TENSOR_NAME];
    char dtype[8]; // "F64" "F32" "F16" "BF16" "I64" "I32" "I16" "I8" "U8"
    uint32_t ndim;
    uint64_t shape[TOUKA_REPO_MAX_SHAPE_DIMS];
    uint64_t data_begin; // absolute file offset (header included)
    uint64_t data_end;
    uint64_t elem_count;
    uint32_t file_index;
} touka_tensor_info_t;

typedef struct touka_repo touka_repo_t;

// Opens <dir>/split.json, validates it, maps every referenced file and parses
// safetensors headers. Rejects unsafe relative paths with TOUKA_ERR_INVALID_ARG.
touka_status_t touka_repo_open(const char *dir, touka_repo_t **out_repo);
touka_status_t touka_repo_close(touka_repo_t *repo);

uint32_t touka_repo_format_version(const touka_repo_t *repo);
size_t touka_repo_file_count(const touka_repo_t *repo);
const touka_repo_file_t *touka_repo_file_at(const touka_repo_t *repo, size_t index);
size_t touka_repo_tensor_count(const touka_repo_t *repo);
const touka_tensor_info_t *touka_repo_tensor_at(const touka_repo_t *repo, size_t index);
const touka_tensor_info_t *touka_repo_find_tensor(const touka_repo_t *repo, const char *name);

// Exported for direct unit-testing of the security policy:
// non-empty, relative, no backslash, no ".." component, no empty component,
// no control characters, no drive letters.
bool touka_repo_path_is_safe(const char *rel_path);

#ifdef __cplusplus
}
#endif
#endif
