// SPDX-License-Identifier: AGPL-3.0-or-later
// Win32 implementation of touka_pal (charter §2.2). Compiled with clang-23
// against the Windows SDK; correctness is enforced by the windows CI job.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "touka/pal.h"
#include <malloc.h>
#include <io.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- UTF-8 path helpers -------------------------------------------------------------

static touka_status_t utf8_to_utf16(const char *utf8, wchar_t **out_w) {
    if (utf8 == nullptr || out_w == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
    if (n <= 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (w == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, w, n) <= 0) {
        free(w);
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_w = w;
    return TOUKA_OK;
}

// ---- 1) virtual memory mapping --------------------------------------------------

touka_status_t touka_pal_map_file_ro(const char *path_utf8, void **out_addr, size_t *out_len) {
    if (path_utf8 == nullptr || out_addr == nullptr || out_len == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_addr = nullptr;
    *out_len = 0;

    wchar_t *wpath = nullptr;
    touka_status_t st = utf8_to_utf16(path_utf8, &wpath);
    if (st != TOUKA_OK) {
        return st;
    }
    HANDLE fh = CreateFileW(wpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        free(wpath);
        return TOUKA_ERR_IO;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) {
        CloseHandle(fh);
        free(wpath);
        return TOUKA_ERR_FORMAT;
    }
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(fh); // the mapping object keeps its own reference to the file
    if (mh == nullptr) {
        free(wpath);
        return TOUKA_ERR_IO;
    }
    void *addr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mh);
    free(wpath);
    if (addr == nullptr) {
        return TOUKA_ERR_IO;
    }
    *out_addr = addr;
    *out_len = (size_t)sz.QuadPart;
    return TOUKA_OK;
}

touka_status_t touka_pal_map_release(void *addr, size_t len) {
    if (addr == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    (void)len; // UnmapViewOfFile only needs the base address
    if (!UnmapViewOfFile(addr)) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

// Best effort: Windows has no MADV_DONTNEED equivalent for file mappings.
// VirtualUnlock drops the range out of the working set (pages fall back to the
// standby list instead of being freed). Documented divergence, see pal.h.
touka_status_t touka_pal_map_dontneed(void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    (void)VirtualUnlock(addr, len);
    return TOUKA_OK;
}

size_t touka_pal_page_size(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
}

// ---- 2) physical page locking -----------------------------------------------------

touka_status_t touka_pal_lock_pages(const void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    // Best-effort working set bump so VirtualLock can succeed for larger ranges
    // (charter §2.2: VirtualLock requires headroom in the working-set quota).
    SIZE_T min_ws = 0;
    SIZE_T max_ws = 0;
    HANDLE proc = GetCurrentProcess();
    if (GetProcessWorkingSetSize(proc, &min_ws, &max_ws)) {
        const SIZE_T bump = len + 16u * 1024u * 1024u;
        SetProcessWorkingSetSize(proc, min_ws + bump, max_ws + bump);
    }
    if (!VirtualLock((LPVOID)addr, len)) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

touka_status_t touka_pal_unlock_pages(const void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (!VirtualUnlock((LPVOID)addr, len)) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

// ---- 3) physical memory probing -----------------------------------------------------

touka_status_t touka_pal_mem_available(uint64_t *out_total, uint64_t *out_avail) {
    if (out_total == nullptr || out_avail == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) {
        return TOUKA_ERR_IO;
    }
    *out_total = ms.ullTotalPhys;
    *out_avail = ms.ullAvailPhys;
    return TOUKA_OK;
}

// TODO(Phase 2): swap-in rate via performance counters; the acceptance metric
// "swap delta == 0" is sampled on Linux targets first.
uint64_t touka_pal_swap_in_pages(void) {
    return 0;
}

bool touka_pal_stderr_is_tty(void) {
    return _isatty(_fileno(stderr)) != 0;
}

// ---- 4) dynamic library loading (nvcuda.dll bootstrap) -------------------------------

touka_status_t touka_pal_dlopen(const char *path_utf8, void **out_handle) {
    if (path_utf8 == nullptr || out_handle == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    wchar_t *wpath = nullptr;
    touka_status_t st = utf8_to_utf16(path_utf8, &wpath);
    if (st != TOUKA_OK) {
        return st;
    }
    HMODULE h = LoadLibraryW(wpath);
    free(wpath);
    if (h == nullptr) {
        return TOUKA_ERR_NOT_FOUND;
    }
    *out_handle = (void *)h;
    return TOUKA_OK;
}

touka_status_t touka_pal_dlsym(void *handle, const char *symbol, void **out_ptr) {
    if (handle == nullptr || symbol == nullptr || out_ptr == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    FARPROC f = GetProcAddress((HMODULE)handle, symbol);
    if (f == nullptr) {
        return TOUKA_ERR_NOT_FOUND;
    }
    union {
        FARPROC f;
        void *p;
    } u;
    u.f = f;
    *out_ptr = u.p;
    return TOUKA_OK;
}

touka_status_t touka_pal_dlclose(void *handle) {
    if (handle == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (!FreeLibrary((HMODULE)handle)) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

// ---- 5) aligned host memory ----------------------------------------------------------

void *touka_pal_aligned_alloc(size_t align, size_t bytes) {
    if (align == 0 || bytes == 0 || (align & (align - 1)) != 0) {
        return nullptr;
    }
    return _aligned_malloc(bytes, align);
}

void touka_pal_aligned_free(void *ptr) {
    _aligned_free(ptr);
}

// ---- 6) threads & mutexes -------------------------------------------------------------

struct touka_pal_thread {
    HANDLE h;
    void (*fn)(void *);
    void *arg;
};

static DWORD WINAPI pal_tramp(LPVOID arg) {
    struct touka_pal_thread *t = (struct touka_pal_thread *)arg;
    t->fn(t->arg);
    return 0;
}

touka_status_t touka_pal_thread_create(touka_pal_thread_t **out, void (*fn)(void *), void *arg) {
    if (out == nullptr || fn == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    struct touka_pal_thread *t = (struct touka_pal_thread *)calloc(1, sizeof(*t));
    if (t == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    t->fn = fn;
    t->arg = arg;
    t->h = CreateThread(nullptr, 0, pal_tramp, t, 0, nullptr);
    if (t->h == nullptr) {
        free(t);
        return TOUKA_ERR_STATE;
    }
    *out = t;
    return TOUKA_OK;
}

touka_status_t touka_pal_thread_join(touka_pal_thread_t *t) {
    if (t == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (WaitForSingleObject(t->h, INFINITE) != WAIT_OBJECT_0) {
        CloseHandle(t->h);
        free(t);
        return TOUKA_ERR_STATE;
    }
    CloseHandle(t->h);
    free(t);
    return TOUKA_OK;
}

struct touka_pal_mutex {
    SRWLOCK lock;
};

touka_status_t touka_pal_mutex_create(touka_pal_mutex_t **out) {
    if (out == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    struct touka_pal_mutex *m = (struct touka_pal_mutex *)calloc(1, sizeof(*m));
    if (m == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    InitializeSRWLock(&m->lock);
    *out = m;
    return TOUKA_OK;
}

touka_status_t touka_pal_mutex_lock(touka_pal_mutex_t *m) {
    if (m == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    AcquireSRWLockExclusive(&m->lock);
    return TOUKA_OK;
}

touka_status_t touka_pal_mutex_unlock(touka_pal_mutex_t *m) {
    if (m == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    ReleaseSRWLockExclusive(&m->lock);
    return TOUKA_OK;
}

touka_status_t touka_pal_mutex_destroy(touka_pal_mutex_t *m) {
    if (m == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    free(m); // SRWLOCKs need no explicit destruction
    return TOUKA_OK;
}
