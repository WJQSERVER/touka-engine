// SPDX-License-Identifier: AGPL-3.0-or-later
// Shared test assertion helper.
#ifndef TOUKA_TEST_UTIL_H
#define TOUKA_TEST_UTIL_H

#include "touka/log.h"

static int touka_test_fails = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            TOUKA_LOGE("CHECK failed: %s (line %d)", #cond, __LINE__);                             \
            touka_test_fails++;                                                                    \
        }                                                                                          \
    } while (0)

#define CHECK_REPORT()                                                                             \
    do {                                                                                           \
        if (touka_test_fails != 0) {                                                               \
            TOUKA_LOGE("%d check(s) failed", touka_test_fails);                                    \
            return 1;                                                                              \
        }                                                                                          \
        printf("%s: all checks passed\n", __FILE__);                                               \
        return 0;                                                                                  \
    } while (0)

#endif
