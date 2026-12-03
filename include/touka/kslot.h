// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — kslot VRAM page table (charter §5.3).
//
// LRU pool of device-side slots caching cold-expert pages, with the
// Loop 1→2→3 PINNED_IN_TOKEN latch: pages acquired inside a token stay
// unpinnable until every pass released them, preventing same-token reloads.
// The pager tracks residency only — the runtime performs the actual H2D fill
// on eviction and reports metrics through touka_metrics.
#ifndef TOUKA_KSLOT_H
#define TOUKA_KSLOT_H

#include "touka/status.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_kslot_pool touka_kslot_pool_t;

touka_status_t touka_kslot_init(touka_kslot_pool_t **out_pool, uint32_t slot_count,
                                uint32_t page_count);
touka_status_t touka_kslot_destroy(touka_kslot_pool_t *pool);

// Returns the slot caching page_id. Hit: *out_hit == true, slot valid.
// Miss: an unpinned slot is evicted (LRU by last-used token), *out_hit ==
// false and the caller must fill the slot with the page's bytes before use.
// TOUKA_ERR_RANGE when page_id is out of range; TOUKA_ERR_NOMEM when every
// slot is pinned (no victim — the caller must shed or wait).
touka_status_t touka_kslot_acquire(touka_kslot_pool_t *pool, uint32_t page_id, uint64_t token,
                                   int32_t *out_slot, bool *out_hit);

// Drops one PINNED_IN_TOKEN latch from the slot.
touka_status_t touka_kslot_release(touka_kslot_pool_t *pool, int32_t slot, uint64_t token);

uint32_t touka_kslot_slot_page(const touka_kslot_pool_t *pool, int32_t slot);

#ifdef __cplusplus
}
#endif
#endif
