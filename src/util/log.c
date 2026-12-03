// SPDX-License-Identifier: AGPL-3.0-or-later
// Zero-dependency leveled logging to stderr. POSIX paths use flockfile for
// atomicity; Windows single-thread logging is acceptable for the Phase 1
// skeleton (runtime is single-writer) — revisit with PAL mutex in W2.
#define _DEFAULT_SOURCE 1

#include "touka/log.h"
#include "touka/pal.h"
#include <stdatomic.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <time.h>

static _Atomic touka_log_level_t g_level = TOUKA_LOG_INFO;

void touka_log_set_level(touka_log_level_t level) {
    atomic_store_explicit(&g_level, level, memory_order_relaxed);
}

touka_log_level_t touka_log_get_level(void) {
    return atomic_load_explicit(&g_level, memory_order_relaxed);
}

static const char *level_tag(touka_log_level_t level) {
    switch (level) {
    case TOUKA_LOG_DEBUG:
        return "D";
    case TOUKA_LOG_INFO:
        return "I";
    case TOUKA_LOG_WARN:
        return "W";
    case TOUKA_LOG_ERROR:
        return "E";
    default:
        return "?";
    }
}

static const char *level_color(touka_log_level_t level) {
    switch (level) {
    case TOUKA_LOG_DEBUG:
        return "\x1b[90m";
    case TOUKA_LOG_INFO:
        return "\x1b[32m";
    case TOUKA_LOG_WARN:
        return "\x1b[33m";
    case TOUKA_LOG_ERROR:
        return "\x1b[31m";
    default:
        return "";
    }
}

void touka_log_printf(touka_log_level_t level, const char *file, int line, const char *fmt, ...) {
    if (level < TOUKA_LOG_DEBUG || level > TOUKA_LOG_ERROR) {
        return;
    }
    touka_log_level_t cur = atomic_load_explicit(&g_level, memory_order_relaxed);
    if (cur == TOUKA_LOG_OFF || level < cur) {
        return;
    }

    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    time_t sec = ts.tv_sec;
    struct tm tmv;
#ifdef _WIN32
    localtime_s(&tmv, &sec);
#else
    localtime_r(&sec, &tmv);
#endif

    const bool color = touka_pal_stderr_is_tty();
    const char *col = color ? level_color(level) : "";
    const char *rst = color ? "\x1b[0m" : "";

    va_list ap;
#ifndef _WIN32
    flockfile(stderr);
#endif
    fprintf(stderr, "%s[%s]%s %02d:%02d:%02d.%03lu ", col, level_tag(level), rst, tmv.tm_hour,
            tmv.tm_min, tmv.tm_sec, (unsigned long)(ts.tv_nsec / 1000000ul));
    if (level == TOUKA_LOG_DEBUG) {
        fprintf(stderr, "%s:%d ", file, line);
    }
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
#ifndef _WIN32
    funlockfile(stderr);
#endif
}
