// SPDX-License-Identifier: AGPL-3.0-or-later
// Runtime memory planner — see include/touka/planner.h.
#include "touka/planner.h"
#include "touka/budget.h"
#include "touka/pal.h"
#include <stdckdint.h>

touka_status_t touka_planner_init(touka_planner_t *planner) {
    if (planner == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    uint64_t total = 0;
    uint64_t avail = 0;
    touka_status_t st = touka_pal_mem_available(&total, &avail);
    if (st != TOUKA_OK) {
        return st;
    }
    st = touka_budget_ram_cap(total, avail, &planner->ram_cap);
    if (st != TOUKA_OK) {
        return st; // RANGE: no headroom at all — refuse to start
    }
    planner->ram_used = 0;
    planner->swap_baseline = touka_pal_swap_in_pages();
    return TOUKA_OK;
}

touka_status_t touka_planner_admit(touka_planner_t *planner, uint64_t bytes) {
    if (planner == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    uint64_t used = 0;
    if (ckd_add(&used, planner->ram_used, bytes)) {
        return TOUKA_ERR_RANGE;
    }
    if (used > planner->ram_cap) {
        return TOUKA_ERR_RANGE; // caller must shed cold pages (madvise DONTNEED)
    }
    planner->ram_used = used;
    return TOUKA_OK;
}

touka_status_t touka_planner_release(touka_planner_t *planner, uint64_t bytes) {
    if (planner == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    planner->ram_used = bytes >= planner->ram_used ? 0 : planner->ram_used - bytes;
    return TOUKA_OK;
}

touka_status_t touka_planner_verify_zero_swap(const touka_planner_t *planner, uint64_t *out_delta) {
    if (planner == nullptr || out_delta == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    const uint64_t now = touka_pal_swap_in_pages();
    *out_delta = now >= planner->swap_baseline ? now - planner->swap_baseline : 0;
    return *out_delta == 0 ? TOUKA_OK : TOUKA_ERR_STATE;
}
