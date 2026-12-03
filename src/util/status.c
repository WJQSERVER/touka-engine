// SPDX-License-Identifier: AGPL-3.0-or-later
#include "touka/status.h"

const char *touka_status_str(touka_status_t status) {
    switch (status) {
    case TOUKA_OK:
        return "OK";
    case TOUKA_ERR_INVALID_ARG:
        return "INVALID_ARG";
    case TOUKA_ERR_IO:
        return "IO";
    case TOUKA_ERR_FORMAT:
        return "FORMAT";
    case TOUKA_ERR_RANGE:
        return "RANGE";
    case TOUKA_ERR_NOMEM:
        return "NOMEM";
    case TOUKA_ERR_UNSUPPORTED:
        return "UNSUPPORTED";
    case TOUKA_ERR_NOT_FOUND:
        return "NOT_FOUND";
    case TOUKA_ERR_STATE:
        return "STATE";
    }
    return "UNKNOWN";
}
