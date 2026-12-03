// SPDX-License-Identifier: AGPL-3.0-or-later
// kslot VRAM page table — see include/touka/kslot.h.
#include "touka/kslot.h"
#include "touka/metrics.h"
#include <stdlib.h>
#include <string.h>

struct touka_kslot_pool {
    uint32_t slot_count;
    uint32_t page_count;
    int32_t *page_to_slot; // page_id -> slot index, -1 = not resident
    struct {
        int32_t page;    // cached page id, -1 = empty
        uint64_t last_used; // token of last use (LRU key)
        uint64_t pins;   // PINNED_IN_TOKEN latch count
    } * slots;
};

touka_status_t touka_kslot_init(touka_kslot_pool_t **out_pool, uint32_t slot_count,
                                uint32_t page_count) {
    if (out_pool == nullptr || slot_count == 0 || page_count == 0) {
        return TOUKA_ERR_INVALID_ARG;
    }
    struct touka_kslot_pool *p = (struct touka_kslot_pool *)calloc(1, sizeof(*p));
    if (p == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    p->slot_count = slot_count;
    p->page_count = page_count;
    p->page_to_slot = (int32_t *)malloc((size_t)page_count * sizeof(int32_t));
    p->slots = (void *)calloc(slot_count, sizeof(*p->slots));
    if (p->page_to_slot == nullptr || p->slots == nullptr) {
        free(p->page_to_slot);
        free(p->slots);
        free(p);
        return TOUKA_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < page_count; i++) {
        p->page_to_slot[i] = -1;
    }
    for (uint32_t s = 0; s < slot_count; s++) {
        p->slots[s].page = -1;
        p->slots[s].last_used = 0;
        p->slots[s].pins = 0;
    }
    *out_pool = p;
    return TOUKA_OK;
}

touka_status_t touka_kslot_destroy(touka_kslot_pool_t *pool) {
    if (pool == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    free(pool->page_to_slot);
    free(pool->slots);
    free(pool);
    return TOUKA_OK;
}

touka_status_t touka_kslot_acquire(touka_kslot_pool_t *pool, uint32_t page_id, uint64_t token,
                                   int32_t *out_slot, bool *out_hit) {
    if (pool == nullptr || out_slot == nullptr || out_hit == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (page_id >= pool->page_count) {
        return TOUKA_ERR_RANGE;
    }
    *out_slot = -1;
    *out_hit = false;

    const int32_t mapped = pool->page_to_slot[page_id];
    if (mapped >= 0) {
        pool->slots[mapped].last_used = token;
        pool->slots[mapped].pins++; // PINNED_IN_TOKEN latch (one per pass)
        *out_slot = mapped;
        *out_hit = true;
        touka_metrics_add_kslot_hits(1);
        return TOUKA_OK;
    }

    // Miss: pick the LRU unpinned slot (empty slots count as last_used 0).
    int32_t victim = -1;
    uint64_t oldest = UINT64_MAX;
    for (uint32_t s = 0; s < pool->slot_count; s++) {
        if (pool->slots[s].page >= 0 && pool->slots[s].pins != 0) {
            continue; // PINNED_IN_TOKEN: never evict within a token
        }
        if (pool->slots[s].last_used < oldest) {
            oldest = pool->slots[s].last_used;
            victim = (int32_t)s;
        }
    }
    if (victim < 0) {
        return TOUKA_ERR_NOMEM; // all slots pinned — caller must shed or wait
    }
    if (pool->slots[victim].page >= 0) {
        pool->page_to_slot[pool->slots[victim].page] = -1;
        touka_metrics_add_kslot_evictions(1);
        // The RUNTIME flushes/decodes the displaced page's bytes here.
    }
    pool->slots[victim].page = (int32_t)page_id;
    pool->slots[victim].last_used = token;
    pool->slots[victim].pins = 1;
    pool->page_to_slot[page_id] = victim;
    *out_slot = victim;
    *out_hit = false;
    return TOUKA_OK;
}

touka_status_t touka_kslot_release(touka_kslot_pool_t *pool, int32_t slot, uint64_t token) {
    if (pool == nullptr || slot < 0 || (uint32_t)slot >= pool->slot_count) {
        return TOUKA_ERR_INVALID_ARG;
    }
    if (pool->slots[slot].page < 0 || pool->slots[slot].pins == 0) {
        return TOUKA_ERR_STATE;
    }
    pool->slots[slot].pins--;
    pool->slots[slot].last_used = token;
    return TOUKA_OK;
}

uint32_t touka_kslot_slot_page(const touka_kslot_pool_t *pool, int32_t slot) {
    if (pool == nullptr || slot < 0 || (uint32_t)slot >= pool->slot_count) {
        return UINT32_MAX;
    }
    return pool->slots[slot].page >= 0 ? (uint32_t)pool->slots[slot].page : UINT32_MAX;
}
