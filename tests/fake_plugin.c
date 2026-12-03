// SPDX-License-Identifier: AGPL-3.0-or-later
// Minimal test plugin: re-exports the CPU backend vtable through the plugin
// entry contract. Exercises the host-side dlopen/ABI-validation machinery
// without requiring nvcc or a GPU.
#include "touka/backends/cpu.h"
#include "touka/tensor_ops.h"

TOUKA_PLUGIN_EXPORT const touka_tensor_ops_t *touka_tensor_plugin(void) {
    return touka_cpu_backend();
}
