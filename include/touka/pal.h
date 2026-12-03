// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — platform abstraction layer (charter §2.2 "touka_pal.h").
// OS primitive families: file mapping, page locking, memory probing,
// dynamic library loading, aligned host ("pinned") memory, threads/mutexes.
// Implementations: src/pal/pal_posix.c and src/pal/pal_win32.c only.
#ifndef TOUKA_PAL_H
#define TOUKA_PAL_H

#include "touka/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- 1) virtual memory mapping --------------------------------------------------
// Maps a regular file read-only. *out_len receives the file size; empty files
// fail with TOUKA_ERR_FORMAT. All paths are UTF-8 on every platform.
touka_status_t touka_pal_map_file_ro(const char *path_utf8, void **out_addr, size_t *out_len);
touka_status_t touka_pal_map_release(void *addr, size_t len);
// Advisory release of mapped pages: POSIX madvise(MADV_DONTNEED); Windows is a
// documented best-effort VirtualUnlock (pages leave the working set).
touka_status_t touka_pal_map_dontneed(void *addr, size_t len);

size_t touka_pal_page_size(void);

// ---- 2) physical page locking -----------------------------------------------------
touka_status_t touka_pal_lock_pages(const void *addr, size_t len); // mlock / VirtualLock
touka_status_t touka_pal_unlock_pages(const void *addr, size_t len);

// ---- 3) physical memory probing -----------------------------------------------------
touka_status_t touka_pal_mem_available(uint64_t *out_total, uint64_t *out_avail);
// Linux: pswpin+pswpout from /proc/vmstat; Windows: 0 (perf-counter TODO).
uint64_t touka_pal_swap_in_pages(void);
bool touka_pal_stderr_is_tty(void);

// ---- 4) dynamic library loading (CUDA plugin bootstrap, charter §3.3) ---------------
touka_status_t touka_pal_dlopen(const char *path_utf8, void **out_handle);
touka_status_t touka_pal_dlsym(void *handle, const char *symbol, void **out_ptr);
touka_status_t touka_pal_dlclose(void *handle);

// ---- 5) aligned host memory ("pinned" staging for async H2D/D2H) ---------------------
// align must be a power of two. Free ONLY with touka_pal_aligned_free.
void *touka_pal_aligned_alloc(size_t align, size_t bytes);
void touka_pal_aligned_free(void *ptr);

// ---- 6) threads & mutexes --------------------------------------------------------------
typedef struct touka_pal_thread touka_pal_thread_t;
typedef struct touka_pal_mutex touka_pal_mutex_t;

touka_status_t touka_pal_thread_create(touka_pal_thread_t **out, void (*fn)(void *), void *arg);
touka_status_t touka_pal_thread_join(touka_pal_thread_t *t); // joins and frees the handle
touka_status_t touka_pal_mutex_create(touka_pal_mutex_t **out);
touka_status_t touka_pal_mutex_lock(touka_pal_mutex_t *m);
touka_status_t touka_pal_mutex_unlock(touka_pal_mutex_t *m);
touka_status_t touka_pal_mutex_destroy(touka_pal_mutex_t *m);

#ifdef __cplusplus
}
#endif
#endif
