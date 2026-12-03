// SPDX-License-Identifier: AGPL-3.0-or-later
#include "touka/metrics.h"
#include "touka/pal.h"
#include <stdatomic.h>

static _Atomic uint64_t g_h2d_bytes = 0;
static _Atomic uint64_t g_d2h_bytes = 0;
static _Atomic uint64_t g_cold_expert_misses = 0;
static _Atomic uint64_t g_kslot_hits = 0;
static _Atomic uint64_t g_kslot_evictions = 0;
static _Atomic uint64_t g_pinned_allocs = 0;

void touka_metrics_add_h2d_bytes(uint64_t delta) {
    atomic_fetch_add_explicit(&g_h2d_bytes, delta, memory_order_relaxed);
}

void touka_metrics_add_d2h_bytes(uint64_t delta) {
    atomic_fetch_add_explicit(&g_d2h_bytes, delta, memory_order_relaxed);
}

void touka_metrics_add_cold_expert_misses(uint64_t delta) {
    atomic_fetch_add_explicit(&g_cold_expert_misses, delta, memory_order_relaxed);
}

void touka_metrics_add_kslot_hits(uint64_t delta) {
    atomic_fetch_add_explicit(&g_kslot_hits, delta, memory_order_relaxed);
}

void touka_metrics_add_kslot_evictions(uint64_t delta) {
    atomic_fetch_add_explicit(&g_kslot_evictions, delta, memory_order_relaxed);
}

void touka_metrics_add_pinned_allocs(uint64_t delta) {
    atomic_fetch_add_explicit(&g_pinned_allocs, delta, memory_order_relaxed);
}

void touka_metrics_snapshot(touka_metrics_snapshot_t *out) {
    if (out == nullptr) {
        return;
    }
    out->h2d_bytes = atomic_load_explicit(&g_h2d_bytes, memory_order_relaxed);
    out->d2h_bytes = atomic_load_explicit(&g_d2h_bytes, memory_order_relaxed);
    out->cold_expert_misses = atomic_load_explicit(&g_cold_expert_misses, memory_order_relaxed);
    out->kslot_hits = atomic_load_explicit(&g_kslot_hits, memory_order_relaxed);
    out->kslot_evictions = atomic_load_explicit(&g_kslot_evictions, memory_order_relaxed);
    out->pinned_allocs = atomic_load_explicit(&g_pinned_allocs, memory_order_relaxed);
    out->swap_in_pages = touka_pal_swap_in_pages();
}
