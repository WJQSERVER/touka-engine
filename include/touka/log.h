// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — zero-dependency leveled logging (plan v1.1 P1-6).
#ifndef TOUKA_LOG_H
#define TOUKA_LOG_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum touka_log_level {
    TOUKA_LOG_DEBUG = 0,
    TOUKA_LOG_INFO = 1,
    TOUKA_LOG_WARN = 2,
    TOUKA_LOG_ERROR = 3,
    TOUKA_LOG_OFF = 4,
} touka_log_level_t;

void touka_log_set_level(touka_log_level_t level);
touka_log_level_t touka_log_get_level(void);

#if defined(__clang__)
#define TOUKA_LOG_PRINTF_ATTR __attribute__((format(printf, 4, 5)))
#else
#define TOUKA_LOG_PRINTF_ATTR
#endif

void touka_log_printf(touka_log_level_t level, const char *file, int line, const char *fmt, ...)
    TOUKA_LOG_PRINTF_ATTR;

#define TOUKA_LOGD(...) touka_log_printf(TOUKA_LOG_DEBUG, __FILE__, __LINE__, __VA_ARGS__)
#define TOUKA_LOGI(...) touka_log_printf(TOUKA_LOG_INFO, __FILE__, __LINE__, __VA_ARGS__)
#define TOUKA_LOGW(...) touka_log_printf(TOUKA_LOG_WARN, __FILE__, __LINE__, __VA_ARGS__)
#define TOUKA_LOGE(...) touka_log_printf(TOUKA_LOG_ERROR, __FILE__, __LINE__, __VA_ARGS__)

#ifdef __cplusplus
}
#endif
#endif
