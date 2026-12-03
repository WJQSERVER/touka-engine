// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — runtime metrics counters (plan v1.1 P1-6).
// The charter acceptance numbers (cold-read MB/tok, kslot hit rate, H2D bytes,
// "swap delta == 0") must be backed by these counters, not by vibes.
#ifndef TOUKA_METRICS_H
#define TOUKA_METRICS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct touka_metrics_snapshot {
    uint64_t h2d_bytes;
    uint64_t d2h_bytes;
    uint64_t cold_expert_misses;
    uint64_t kslot_hits;
    uint64_t kslot_evictions;
    uint64_t pinned_allocs;
    uint64_t swap_in_pages; // sampled at snapshot time (Linux: /proc/vmstat pswpin+pswpout)
} touka_metrics_snapshot_t;

void touka_metrics_add_h2d_bytes(uint64_t delta);
void touka_metrics_add_d2h_bytes(uint64_t delta);
void touka_metrics_add_cold_expert_misses(uint64_t delta);
void touka_metrics_add_kslot_hits(uint64_t delta);
void touka_metrics_add_kslot_evictions(uint64_t delta);
void touka_metrics_add_pinned_allocs(uint64_t delta);
void touka_metrics_snapshot(touka_metrics_snapshot_t *out);

#ifdef __cplusplus
}
#endif
#endif
