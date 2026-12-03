// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — built-in Vulkan compute backend (charter §3.3, Phase 3).
#ifndef TOUKA_BACKENDS_VK_H
#define TOUKA_BACKENDS_VK_H

#include "touka/status.h"
#include "touka/tensor_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

const touka_tensor_ops_t *touka_vk_backend(void);

#ifdef __cplusplus
}
#endif
#endif
