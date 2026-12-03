// SPDX-License-Identifier: AGPL-3.0-or-later
// Cross-platform temp-dir helpers for tests and tools.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#else
#define _DEFAULT_SOURCE 1
#endif

#include "touka/tmpdir.h"
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

touka_status_t touka_testutil_mkdir(const char *path) {
    if (path == nullptr || path[0] == '\0') {
        return TOUKA_ERR_INVALID_ARG;
    }
#ifdef _WIN32
    if (!CreateDirectoryA(path, nullptr)) {
        if (GetLastError() != ERROR_ALREADY_EXISTS) {
            return TOUKA_ERR_IO;
        }
    }
#else
    if (mkdir(path, 0755) != 0) {
        if (errno != EEXIST) {
            return TOUKA_ERR_IO;
        }
    }
#endif
    return TOUKA_OK;
}

touka_status_t touka_testutil_unique_dir(const char *prefix, char *out, size_t cap) {
    if (prefix == nullptr || out == nullptr || cap == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
#ifdef _WIN32
    char tmp[MAX_PATH];
    const UINT n = GetTempPathA((DWORD)sizeof(tmp), tmp);
    if (n == 0 || n >= sizeof(tmp)) {
        return TOUKA_ERR_IO;
    }
    const unsigned long pid = (unsigned long)GetCurrentProcessId();
    for (int i = 0; i < 100; i++) {
        const int w = snprintf(out, cap, "%stouka_%s_%lu_%d", tmp, prefix, pid, i);
        if (w < 0 || (size_t)w >= cap) {
            return TOUKA_ERR_RANGE;
        }
        if (CreateDirectoryA(out, nullptr)) {
            return TOUKA_OK;
        }
        if (GetLastError() != ERROR_ALREADY_EXISTS) {
            return TOUKA_ERR_IO;
        }
    }
    return TOUKA_ERR_IO;
#else
    const char *base = getenv("TMPDIR");
    if (base == nullptr || base[0] == '\0') {
        base = "/tmp";
    }
    const int w = snprintf(out, cap, "%s/touka_%s_XXXXXX", base, prefix);
    if (w < 0 || (size_t)w >= cap) {
        return TOUKA_ERR_RANGE;
    }
    if (mkdtemp(out) == nullptr) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
#endif
}

touka_status_t touka_testutil_remove_file(const char *path) {
    if (path == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (remove(path) != 0) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

touka_status_t touka_testutil_remove_dir(const char *path) {
    if (path == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
#ifdef _WIN32
    if (!RemoveDirectoryA(path)) {
        return TOUKA_ERR_IO;
    }
#else
    if (rmdir(path) != 0) {
        return TOUKA_ERR_IO;
    }
#endif
    return TOUKA_OK;
}
