// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — cross-platform temp-dir helpers for tests and tools.
#ifndef TOUKA_TMPDIR_H
#define TOUKA_TMPDIR_H

#include "touka/status.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

touka_status_t touka_testutil_mkdir(const char *path);
touka_status_t touka_testutil_unique_dir(const char *prefix, char *out, size_t cap);
touka_status_t touka_testutil_remove_file(const char *path);
touka_status_t touka_testutil_remove_dir(const char *path);

#ifdef __cplusplus
}
#endif
#endif
