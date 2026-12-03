// SPDX-License-Identifier: AGPL-3.0-or-later
// kslot pager tests: LRU order, PINNED_IN_TOKEN latch (charter §5.3 Loop
// 1→2→3), victim protection, metrics wiring.
#include "test_util.h"
#include "touka/kslot.h"
#include "touka/metrics.h"
#include "touka/status.h"
#include <stdio.h>

int main(void) {
    touka_kslot_pool_t *pool = nullptr;
    CHECK(touka_kslot_init(&pool, 3, 16) == TOUKA_OK);

    int32_t slot = -1;
    bool hit = false;

    // cold miss → slot 0, pinned for this token (pass 1 of 3)
    CHECK(touka_kslot_acquire(pool, 5, 100, &slot, &hit) == TOUKA_OK);
    CHECK(slot == 0 && !hit);
    CHECK(touka_kslot_slot_page(pool, 0) == 5);

    // passes 2 and 3 of the same token: hits, latch deepens
    CHECK(touka_kslot_acquire(pool, 5, 100, &slot, &hit) == TOUKA_OK && hit && slot == 0);
    CHECK(touka_kslot_acquire(pool, 5, 100, &slot, &hit) == TOUKA_OK && hit && slot == 0);
    CHECK(touka_kslot_release(pool, 0, 100) == TOUKA_OK);
    CHECK(touka_kslot_release(pool, 0, 100) == TOUKA_OK);
    CHECK(touka_kslot_release(pool, 0, 100) == TOUKA_OK);
    CHECK(touka_kslot_release(pool, 0, 100) == TOUKA_ERR_STATE); // over-release

    // LRU with empty-slot preference: 6/7 fill empty slots, 8 displaces
    // page 5 (oldest), 9 displaces 6 (now oldest). Latches released each time.
    CHECK(touka_kslot_acquire(pool, 6, 101, &slot, &hit) == TOUKA_OK && !hit);
    CHECK(touka_kslot_release(pool, slot, 101) == TOUKA_OK);
    CHECK(touka_kslot_acquire(pool, 7, 102, &slot, &hit) == TOUKA_OK && !hit);
    CHECK(touka_kslot_release(pool, slot, 102) == TOUKA_OK);
    CHECK(touka_kslot_acquire(pool, 8, 103, &slot, &hit) == TOUKA_OK && !hit);
    CHECK(touka_kslot_release(pool, slot, 103) == TOUKA_OK);
    CHECK(touka_kslot_slot_page(pool, slot) == 8); // 8 displaced page 5 (LRU)
    int32_t s9 = -1;
    CHECK(touka_kslot_acquire(pool, 9, 104, &s9, &hit) == TOUKA_OK && !hit);
    CHECK(touka_kslot_release(pool, s9, 104) == TOUKA_OK);
    CHECK(touka_kslot_slot_page(pool, s9) == 9); // 9 displaced page 6 (LRU)

    // pages 7, 8, 9 resident; re-acquiring them hits
    int32_t tmp = -1;
    bool h2 = false;
    CHECK(touka_kslot_acquire(pool, 7, 105, &tmp, &h2) == TOUKA_OK && h2);
    CHECK(touka_kslot_acquire(pool, 8, 105, &tmp, &h2) == TOUKA_OK && h2);
    CHECK(touka_kslot_acquire(pool, 9, 105, &tmp, &h2) == TOUKA_OK && h2);

    // pin protection: all resident pages latched → a miss has no victim
    CHECK(touka_kslot_acquire(pool, 15, 106, &tmp, &h2) == TOUKA_ERR_NOMEM);

    // error paths
    CHECK(touka_kslot_acquire(pool, 16, 1, &tmp, &h2) == TOUKA_ERR_RANGE);
    CHECK(touka_kslot_acquire(pool, 15, 1, nullptr, &h2) == TOUKA_ERR_INVALID_ARG);
    CHECK(touka_kslot_release(pool, 99, 1) == TOUKA_ERR_INVALID_ARG);

    CHECK(touka_kslot_destroy(pool) == TOUKA_OK);
    CHECK_REPORT();
}
