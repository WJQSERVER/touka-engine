// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — runtime memory planner (charter §5.1, 零 Swap 铁律).
// Wraps the watermark math with live probes and a swap guard for benchmarks.
#ifndef TOUKA_PLANNER_H
#define TOUKA_PLANNER_H

#include "touka/status.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_planner {
    uint64_t ram_cap;        // engine_ram_cap = MemAvailable - max(2.5 GiB, 20% total)
    uint64_t ram_used;       // host bytes handed out through the planner
    uint64_t swap_baseline;  // swap-in pages at planner init
} touka_planner_t;

// Probes the OS, computes the cap. TOUKA_ERR_RANGE when there is no headroom.
touka_status_t touka_planner_init(touka_planner_t *planner);

// Host-allocation admission control: refuses allocations that would cross the
// watermark (callers must shed cold pages instead of pushing into swap).
touka_status_t touka_planner_admit(touka_planner_t *planner, uint64_t bytes);

touka_status_t touka_planner_release(touka_planner_t *planner, uint64_t bytes);

// Zero-Swap guard: returns TOUKA_ERR_STATE if any swap-in occurred since init.
// Benchmarks assert this (charter acceptance: swap delta == 0).
touka_status_t touka_planner_verify_zero_swap(const touka_planner_t *planner, uint64_t *out_delta);

#ifdef __cplusplus
}
#endif
#endif
