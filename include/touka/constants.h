// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — charter-frozen compile-time constants (C23 constexpr, §2.2).
// Each translation unit gets its own internal copy (static linkage by design).
#ifndef TOUKA_CONSTANTS_H
#define TOUKA_CONSTANTS_H

#include <stdint.h>

static constexpr uint32_t TOUKA_COLD_PAGE_ALIGN = 16384u;  // 冷专家页对齐（charter §2.2）
static constexpr uint32_t TOUKA_TRELLIS_CODEBOOK = 4096u;  // Trellis 码本条目数
static constexpr uint32_t TOUKA_K8V4_SWITCH_TOKENS = 8192u; // FP16 KV → K8V4 自动切换阈值
static constexpr uint32_t TOUKA_PREFILL_CHUNK = 1024u;     // 分块 Prefill 默认 chunk
static constexpr uint32_t TOUKA_BUF_ALIGN = 64u;           // 通用缓冲对齐（cache line）
static constexpr uint64_t TOUKA_RAM_RESERVE_FLOOR = 2684354560ull; // 2.5 GiB 防 Swap 底线（§5.1）

#endif
