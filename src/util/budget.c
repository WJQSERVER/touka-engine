// SPDX-License-Identifier: AGPL-3.0-or-later
// Hard RAM watermark (charter §5.1, 零 Swap 铁律):
//   engine_ram_cap = MemAvailable - max(2.5 GiB, 0.20 * TotalPhysicalRAM)
#include "touka/budget.h"
#include "touka/constants.h"
#include <stdckdint.h>

touka_status_t touka_budget_ram_cap(uint64_t total_phys, uint64_t mem_available, uint64_t *out_cap) {
    if (out_cap == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    const uint64_t pct = total_phys / 5u; // 20%, floored
    const uint64_t reserve = (pct > TOUKA_RAM_RESERVE_FLOOR) ? pct : TOUKA_RAM_RESERVE_FLOOR;
    if (mem_available <= reserve) {
        return TOUKA_ERR_RANGE;
    }
    uint64_t cap = 0;
    if (ckd_sub(&cap, mem_available, reserve)) {
        return TOUKA_ERR_RANGE;
    }
    *out_cap = cap;
    return TOUKA_OK;
}
