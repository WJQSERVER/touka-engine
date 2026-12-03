// SPDX-License-Identifier: AGPL-3.0-or-later
// Host-side plugin machinery: dlopen + entry-symbol + ABI validation, NVIDIA
// driver probe, and a live round trip through the loaded vtable.
#include "test_util.h"
#include "touka/backend_loader.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdio.h>
#include <string.h>

#ifndef TOUKA_TEST_PLUGIN_PATH
#define TOUKA_TEST_PLUGIN_PATH "missing"
#endif

int main(void) {
    // absent library -> clean NOT_FOUND, no crash
    const touka_tensor_ops_t *ops = nullptr;
    CHECK(touka_backend_load("/definitely/not/a/plugin", &ops) == TOUKA_ERR_NOT_FOUND);
    CHECK(ops == nullptr);
    CHECK(touka_backend_load(nullptr, &ops) == TOUKA_ERR_INVALID_ARG);

    // real plugin through the full dlopen -> entry -> ABI validation path
    CHECK(touka_backend_load(TOUKA_TEST_PLUGIN_PATH, &ops) == TOUKA_OK);
    CHECK(ops != nullptr && touka_tensor_ops_valid(ops));
    CHECK(strcmp(ops->name, "cpu") == 0);
    touka_caps_t caps;
    CHECK(ops->get_caps(&caps) == TOUKA_OK);
    CHECK(strcmp(caps.backend_name, "cpu") == 0);

    // live round trip through the loaded vtable (buffers + transfer)
    CHECK(ops->init(0, 0) == TOUKA_OK);
    void *pin = ops->pinned_alloc(16);
    touka_buf_t b = ops->buf_alloc(16, TOUKA_BUF_USAGE_STORAGE);
    CHECK(pin != nullptr && b != nullptr);
    memset(pin, 0x5A, 16);
    CHECK(ops->h2d_async(b, 0, pin, 16, 0) == TOUKA_OK);
    CHECK(ops->sync_stream(0) == TOUKA_OK);
    unsigned char back[16] = {0};
    CHECK(ops->d2h_async(back, b, 0, 16, 0) == TOUKA_OK);
    CHECK(memcmp(pin, back, 16) == 0);
    ops->buf_free(b);
    ops->pinned_free(pin);
    ops->shutdown();

    // NVIDIA probe: must succeed gracefully regardless of hardware
    bool nv = true;
    CHECK(touka_backend_probe_nvidia(&nv) == TOUKA_OK);
    printf("nvidia driver present: %s\n", nv ? "yes" : "no");
    CHECK(touka_backend_probe_nvidia(nullptr) == TOUKA_ERR_INVALID_ARG);
    CHECK(strcmp(touka_backend_cuda_driver_name(), "libcuda.so.1") == 0 ||
          strcmp(touka_backend_cuda_driver_name(), "nvcuda.dll") == 0);

    CHECK_REPORT();
}
