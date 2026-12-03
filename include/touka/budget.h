// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — hard RAM watermark planner (charter §5.1, 零 Swap 铁律).
#ifndef TOUKA_BUDGET_H
#define TOUKA_BUDGET_H

#include "touka/status.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// engine_ram_cap = MemAvailable - max(2.5 GiB, 0.20 * TotalPhysicalRAM)
// Returns TOUKA_ERR_RANGE when there is no headroom at all (engine must refuse
// to start or shed cold pages instead of pushing the system into swap).
touka_status_t touka_budget_ram_cap(uint64_t total_phys, uint64_t mem_available, uint64_t *out_cap);

#ifdef __cplusplus
}
#endif
#endif
