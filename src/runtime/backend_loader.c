// SPDX-License-Identifier: AGPL-3.0-or-later
#include "touka/backend_loader.h"
#include "touka/pal.h"

// Handle of the most recently loaded compute plugin (kept for the process
// lifetime; the loader never dlcloses a live vtable). Used by
// touka_backend_symbol() to reach plugin-private exports without an ABI bump.
static void *g_plugin_handle = nullptr;
#include "touka/log.h"
#include "touka/pal.h"
#include <string.h>

touka_status_t touka_backend_load(const char *path, const touka_tensor_ops_t **out_ops) {
    if (path == nullptr || out_ops == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_ops = nullptr;

    void *handle = nullptr;
    touka_status_t st = touka_pal_dlopen(path, &handle);
    if (st != TOUKA_OK) {
        TOUKA_LOGD("plugin dlopen failed: %s (%s)", path, touka_status_str(st));
        return st;
    }
    void *sym = nullptr;
    st = touka_pal_dlsym(handle, "touka_tensor_plugin", &sym);
    if (st != TOUKA_OK) {
        TOUKA_LOGW("plugin %s lacks touka_tensor_plugin entry: %s", path, touka_status_str(st));
        touka_pal_dlclose(handle);
        return st;
    }
    // Portable function-pointer materialization (no direct fn/obj cast).
    touka_plugin_entry_fn entry = nullptr;
    memcpy(&entry, &sym, sizeof(entry));
    const touka_tensor_ops_t *ops = entry();
    g_plugin_handle = handle; // keep for touka_backend_symbol()
    if (!touka_tensor_ops_valid(ops)) {
        TOUKA_LOGE("plugin %s returned an invalid vtable (abi=%u)", path,
                   ops != nullptr ? (unsigned)ops->abi_version : 0u);
        touka_pal_dlclose(handle);
        return TOUKA_ERR_FORMAT;
    }
    *out_ops = ops; // handle intentionally leaked for process lifetime
    return TOUKA_OK;
}

const char *touka_backend_cuda_driver_name(void) {
#ifdef _WIN32
    return "nvcuda.dll";
#else
    return "libcuda.so.1";
#endif
}

touka_status_t touka_backend_symbol(const char *name, void **out_sym) {
    if (name == nullptr || out_sym == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    return touka_pal_dlsym(g_plugin_handle, name, out_sym);
}

touka_status_t touka_backend_probe_nvidia(bool *out_available) {
    if (out_available == nullptr) {
        return TOUKA_ERR_INVALID_ARG;
    }
    *out_available = false;

    void *handle = nullptr;
    const touka_status_t st = touka_pal_dlopen(touka_backend_cuda_driver_name(), &handle);
    if (st != TOUKA_OK) {
        TOUKA_LOGD("nvidia probe: cannot load %s (status=%s) -> driver unavailable",
                   touka_backend_cuda_driver_name(), touka_status_str(st));
        return TOUKA_OK; // no driver: not an error (charter §3.3 routing rule)
    }
    void *sym = nullptr;
    if (touka_pal_dlsym(handle, "cuDeviceGetCount", &sym) != TOUKA_OK) {
        TOUKA_LOGW("nvidia probe: %s loaded but cuDeviceGetCount symbol missing",
                   touka_backend_cuda_driver_name());
        return TOUKA_OK;
    }
    // int cuDeviceGetCount(int *count) — CUDA driver API, returns CUresult(0 = success).
    int (*cu_count)(int *) = nullptr;
    memcpy(&cu_count, &sym, sizeof(cu_count));
    int n = 0;
    if (cu_count(&n) == 0 && n > 0) {
        *out_available = true;
    }
    // Keep the driver handle loaded: subsequent plugin init will reuse it.
    return TOUKA_OK;
}
