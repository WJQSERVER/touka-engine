// SPDX-License-Identifier: AGPL-3.0-or-later
// POSIX implementation of touka_pal (charter §2.2). Linux is the reference
// platform; other POSIX systems compile but are not charter acceptance targets.
#define _DEFAULT_SOURCE 1

#include "touka/pal.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// ---- 1) virtual memory mapping --------------------------------------------------

touka_status_t touka_pal_map_file_ro(const char *path_utf8, void **out_addr, size_t *out_len) {
    if (path_utf8 == nullptr || out_addr == nullptr || out_len == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_addr = nullptr;
    *out_len = 0;

    const int fd = open(path_utf8, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return TOUKA_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return TOUKA_ERR_FORMAT;
    }
    const size_t len = (size_t)st.st_size;
    void *addr = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (addr == MAP_FAILED) {
        return TOUKA_ERR_IO;
    }
    *out_addr = addr;
    *out_len = len;
    return TOUKA_OK;
}

touka_status_t touka_pal_map_release(void *addr, size_t len) {
    if (addr == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (munmap(addr, len) != 0) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

static void page_align(const void *addr, size_t len, void **out_addr, size_t *out_len) {
    size_t ps = touka_pal_page_size();
    if (ps == 0) {
        ps = 4096;
    }
    const uintptr_t a = (uintptr_t)addr;
    const uintptr_t down = a & ~(uintptr_t)(ps - 1);
    *out_addr = (void *)down;
    *out_len = (size_t)(a - down) + len;
}

touka_status_t touka_pal_map_dontneed(void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    void *a = nullptr;
    size_t l = 0;
    page_align(addr, len, &a, &l);
    if (madvise(a, l, MADV_DONTNEED) != 0) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

size_t touka_pal_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (size_t)ps : 0;
}

// ---- 2) physical page locking -----------------------------------------------------

touka_status_t touka_pal_lock_pages(const void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    void *a = nullptr;
    size_t l = 0;
    page_align(addr, len, &a, &l);
    if (mlock(a, l) != 0) {
        return TOUKA_ERR_IO; // EPERM: RLIMIT_MEMLOCK too low — caller decides policy
    }
    return TOUKA_OK;
}

touka_status_t touka_pal_unlock_pages(const void *addr, size_t len) {
    if (addr == nullptr || len == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    void *a = nullptr;
    size_t l = 0;
    page_align(addr, len, &a, &l);
    if (munlock(a, l) != 0) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

// ---- 3) physical memory probing -----------------------------------------------------

touka_status_t touka_pal_mem_available(uint64_t *out_total, uint64_t *out_avail) {
    if (out_total == nullptr || out_avail == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_total = 0;
    *out_avail = 0;

    FILE *f = fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return TOUKA_ERR_IO;
    }
    uint64_t v_total = 0;
    uint64_t v_free = 0;
    uint64_t v_avail = 0;
    bool have_total = false;
    bool have_free = false;
    bool have_avail = false;
    char key[64];
    unsigned long long val;
    while (fscanf(f, "%63s %llu", key, &val) == 2) {
        int c;
        while ((c = fgetc(f)) != EOF && c != '\n') {
        }
        if (strcmp(key, "MemTotal:") == 0) {
            v_total = val;
            have_total = true;
        } else if (strcmp(key, "MemAvailable:") == 0) {
            v_avail = val;
            have_avail = true;
        } else if (strcmp(key, "MemFree:") == 0) {
            v_free = val;
            have_free = true;
        }
    }
    fclose(f);
    if (!have_total) {
        return TOUKA_ERR_IO;
    }
    *out_total = v_total * 1024ull;
    // MemAvailable is the correct probe (charter §2.2); MemFree is the fallback.
    *out_avail = (have_avail ? v_avail : (have_free ? v_free : 0)) * 1024ull;
    return TOUKA_OK;
}

uint64_t touka_pal_swap_in_pages(void) {
    FILE *f = fopen("/proc/vmstat", "r");
    if (f == nullptr) {
        return 0;
    }
    uint64_t sum = 0;
    char key[64];
    unsigned long long val;
    while (fscanf(f, "%63s %llu", key, &val) == 2) {
        int c;
        while ((c = fgetc(f)) != EOF && c != '\n') {
        }
        if (strcmp(key, "pswpin") == 0 || strcmp(key, "pswpout") == 0) {
            sum += val;
        }
    }
    fclose(f);
    return sum;
}

bool touka_pal_stderr_is_tty(void) {
    return isatty(2) == 1;
}

// ---- 4) dynamic library loading -----------------------------------------------------

touka_status_t touka_pal_dlopen(const char *path_utf8, void **out_handle) {
    if (path_utf8 == nullptr || out_handle == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    dlerror(); // clear stale error state
    void *h = dlopen(path_utf8, RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        return TOUKA_ERR_NOT_FOUND;
    }
    *out_handle = h;
    return TOUKA_OK;
}

touka_status_t touka_pal_dlsym(void *handle, const char *symbol, void **out_ptr) {
    if (handle == nullptr || symbol == nullptr || out_ptr == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    void *p = dlsym(handle, symbol);
    if (p == nullptr) {
        return TOUKA_ERR_NOT_FOUND;
    }
    *out_ptr = p;
    return TOUKA_OK;
}

touka_status_t touka_pal_dlclose(void *handle) {
    if (handle == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (dlclose(handle) != 0) {
        return TOUKA_ERR_IO;
    }
    return TOUKA_OK;
}

// ---- 5) aligned host memory ----------------------------------------------------------

void *touka_pal_aligned_alloc(size_t align, size_t bytes) {
    if (align == 0 || bytes == 0 || (align & (align - 1)) != 0) {
        return nullptr;
    }
    if (align < sizeof(void *)) {
        align = sizeof(void *);
    }
    void *p = nullptr;
    if (posix_memalign(&p, align, bytes) != 0) {
        return nullptr;
    }
    return p;
}

void touka_pal_aligned_free(void *ptr) {
    free(ptr);
}

// ---- 6) threads & mutexes -------------------------------------------------------------

struct touka_pal_thread {
    pthread_t tid;
    void (*fn)(void *);
    void *arg;
};

static void *pal_tramp(void *arg) {
    struct touka_pal_thread *t = arg;
    t->fn(t->arg);
    return nullptr;
}

touka_status_t touka_pal_thread_create(touka_pal_thread_t **out, void (*fn)(void *), void *arg) {
    if (out == nullptr || fn == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    struct touka_pal_thread *t = calloc(1, sizeof(*t));
    if (t == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    t->fn = fn;
    t->arg = arg;
    if (pthread_create(&t->tid, nullptr, pal_tramp, t) != 0) {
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
    if (pthread_join(t->tid, nullptr) != 0) {
        free(t);
        return TOUKA_ERR_STATE;
    }
    free(t);
    return TOUKA_OK;
}

struct touka_pal_mutex {
    pthread_mutex_t m;
};

touka_status_t touka_pal_mutex_create(touka_pal_mutex_t **out) {
    if (out == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    struct touka_pal_mutex *m = calloc(1, sizeof(*m));
    if (m == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    if (pthread_mutex_init(&m->m, nullptr) != 0) {
        free(m);
        return TOUKA_ERR_STATE;
    }
    *out = m;
    return TOUKA_OK;
}

touka_status_t touka_pal_mutex_lock(touka_pal_mutex_t *m) {
    if (m == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    return pthread_mutex_lock(&m->m) == 0 ? TOUKA_OK : TOUKA_ERR_STATE;
}

touka_status_t touka_pal_mutex_unlock(touka_pal_mutex_t *m) {
    if (m == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    return pthread_mutex_unlock(&m->m) == 0 ? TOUKA_OK : TOUKA_ERR_STATE;
}

touka_status_t touka_pal_mutex_destroy(touka_pal_mutex_t *m) {
    if (m == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (pthread_mutex_destroy(&m->m) != 0) {
        free(m);
        return TOUKA_ERR_STATE;
    }
    free(m);
    return TOUKA_OK;
}
