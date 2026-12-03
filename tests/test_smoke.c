// SPDX-License-Identifier: AGPL-3.0-or-later
// Cross-cutting smoke: version, status strings, metrics, budget watermark,
// PAL primitives (page size, memory probe, threads, mutexes).
#include "test_util.h"
#include "touka/budget.h"
#include "touka/constants.h"
#include "touka/metrics.h"
#include "touka/pal.h"
#include "touka/status.h"
#include "touka/version.h"
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static _Atomic int g_counter = 0;

static void thread_fn(void *arg) {
    (void)arg;
    for (int i = 0; i < 1000; i++) {
        atomic_fetch_add(&g_counter, 1);
    }
}

int main(void) {
    CHECK(strcmp(touka_version_string(), "0.1.0") == 0);
    CHECK(strcmp(touka_status_str(TOUKA_OK), "OK") == 0);
    CHECK(strcmp(touka_status_str((touka_status_t)999), "UNKNOWN") == 0);

    // metrics
    touka_metrics_snapshot_t s0;
    touka_metrics_snapshot_t s1;
    touka_metrics_snapshot(&s0);
    touka_metrics_add_h2d_bytes(1234);
    touka_metrics_add_cold_expert_misses(2);
    touka_metrics_add_kslot_hits(7);
    touka_metrics_snapshot(&s1);
    CHECK(s1.h2d_bytes - s0.h2d_bytes == 1234);
    CHECK(s1.cold_expert_misses - s0.cold_expert_misses == 2);
    CHECK(s1.kslot_hits - s0.kslot_hits == 7);

    // budget watermark (charter §5.1)
    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    uint64_t cap = 0;
    CHECK(touka_budget_ram_cap(16 * gib, 13 * gib, &cap) == TOUKA_OK);
    CHECK(cap == (13 * gib) - (16 * gib) / 5); // 20% of 16 GiB = 3.2 GiB > 2.5 GiB floor
    CHECK(touka_budget_ram_cap(8 * gib, 5 * gib, &cap) == TOUKA_OK);
    CHECK(cap == 5 * gib - TOUKA_RAM_RESERVE_FLOOR); // floor dominates on 8 GiB
    CHECK(touka_budget_ram_cap(16 * gib, 2 * gib, &cap) == TOUKA_ERR_RANGE);
    CHECK(touka_budget_ram_cap(16 * gib, 13 * gib, nullptr) == TOUKA_ERR_INVALID_ARG);

    // PAL
    const size_t ps = touka_pal_page_size();
    CHECK(ps >= 4096);
    CHECK((ps & (ps - 1)) == 0);

    uint64_t total = 0;
    uint64_t avail = 0;
    CHECK(touka_pal_mem_available(&total, &avail) == TOUKA_OK);
    CHECK(total > 0);
    CHECK(avail <= total);

    (void)touka_pal_stderr_is_tty();

    touka_pal_mutex_t *m = nullptr;
    CHECK(touka_pal_mutex_create(&m) == TOUKA_OK);
    CHECK(touka_pal_mutex_lock(m) == TOUKA_OK);
    CHECK(touka_pal_mutex_unlock(m) == TOUKA_OK);
    CHECK(touka_pal_mutex_destroy(m) == TOUKA_OK);

    touka_pal_thread_t *t = nullptr;
    CHECK(touka_pal_thread_create(&t, thread_fn, nullptr) == TOUKA_OK);
    CHECK(touka_pal_thread_join(t) == TOUKA_OK);
    CHECK(atomic_load(&g_counter) == 1000);

    TOUKA_LOGI("smoke log line: %d %s", 42, "ok");

    CHECK_REPORT();
}
