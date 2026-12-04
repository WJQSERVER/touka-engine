// SPDX-License-Identifier: AGPL-3.0-or-later
// touka-engine — dynamic backend plugin loading & routing (charter §3.3).
#ifndef TOUKA_BACKEND_LOADER_H
#define TOUKA_BACKEND_LOADER_H

#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// dlopens `path`, resolves the "touka_tensor_plugin" entry symbol, validates
// the returned vtable and hands it back. The dlopen handle is intentionally
// kept for the process lifetime (a live vtable must never be dlclose'd).
touka_status_t touka_backend_load(const char *path, const touka_tensor_ops_t **out_ops);

// Probes for a usable NVIDIA driver (charter §3.3): "libcuda.so.1" on POSIX,
// "nvcuda.dll" on Windows. Absence of the driver is NOT an error — it yields
// (*out_available == false, TOUKA_OK). The driver handle is kept loaded.
touka_status_t touka_backend_probe_nvidia(bool *out_available);

// Returns the canonical CUDA driver library name for this platform.
const char *touka_backend_cuda_driver_name(void);

// Looks up a plugin-private symbol (e.g. touka_tensor_lin_attn_multi_dev) in
// the most recently loaded plugin. ABI v1 stays frozen: this is how new
// capabilities reach the runtime without a vtable bump.
touka_status_t touka_backend_symbol(const char *name, void **out_sym);

#ifdef __cplusplus
}
#endif
#endif
