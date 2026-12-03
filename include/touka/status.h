// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — shared status codes. Every cross-module call returns one of
// these (plan v1.1 §2: error propagation is part of the frozen ABI contract).
#ifndef TOUKA_STATUS_H
#define TOUKA_STATUS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum touka_status {
    TOUKA_OK = 0,
    TOUKA_ERR_INVALID_ARG = 1,
    TOUKA_ERR_IO = 2,
    TOUKA_ERR_FORMAT = 3,
    TOUKA_ERR_RANGE = 4,
    TOUKA_ERR_NOMEM = 5,
    TOUKA_ERR_UNSUPPORTED = 6,
    TOUKA_ERR_NOT_FOUND = 7,
    TOUKA_ERR_STATE = 8,
} touka_status_t;

const char *touka_status_str(touka_status_t status);

#ifdef __cplusplus
}
#endif
#endif
