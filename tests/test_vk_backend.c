// SPDX-License-Identifier: AGPL-3.0-or-later
// Vulkan backend skeleton tests: device selection, buffer lifecycle, pinned
// round trip through staging copies. Skips gracefully (exit 0) when the host
// has no Vulkan loader/ICD — expected on plain CI runners; lavapipe and real
// GPUs exercise the full path.
#include "test_util.h"
#include "touka/backends/vk.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    const touka_tensor_ops_t *ops = touka_vk_backend();
    CHECK(ops != nullptr && touka_tensor_ops_valid(ops));
    CHECK(strcmp(ops->name, "vulkan") == 0);
    CHECK(ops->abi_version == TOUKA_TENSOR_ABI_VERSION);

    if (ops->init(0, 0) != TOUKA_OK) {
        printf("SKIP: no usable Vulkan device on this host (%s)\n", ops->last_error());
        return 0;
    }
    touka_caps_t caps;
    CHECK(ops->get_caps(&caps) == TOUKA_OK);
    CHECK(strcmp(caps.backend_name, "vulkan") == 0);
    CHECK(!caps.supports_coopmat); // charter §4 blacklist (P3-2 decides per-device)

    // buffer + pinned transfer round trip through the staging path
    void *pin = ops->pinned_alloc(4096);
    CHECK(pin != nullptr);
    touka_buf_t b = ops->buf_alloc(4096, TOUKA_BUF_USAGE_STORAGE | TOUKA_BUF_USAGE_TRANSFER_DST);
    CHECK(b != nullptr);
    memset(pin, 0xC3, 4096);
    CHECK(ops->h2d_async(b, 0, pin, 4096, 0) == TOUKA_OK);
    CHECK(ops->sync_stream(0) == TOUKA_OK);
    unsigned char back[4096] = {0};
    CHECK(ops->d2h_async(back, b, 0, 4096, 0) == TOUKA_OK);
    CHECK(memcmp(pin, back, 4096) == 0);

    // bounds + stream discipline
    CHECK(ops->h2d_async(b, 4000, pin, 4096, 0) == TOUKA_ERR_RANGE);
    CHECK(ops->h2d_async(b, 0, pin, 4096, 9) == TOUKA_ERR_INVALID_ARG);
    CHECK(ops->buf_alloc(0, 0) == nullptr);

    // operator stubs report UNSUPPORTED
    CHECK(ops->trellis_gemv(nullptr, nullptr, nullptr, 0, 0, 0) == TOUKA_ERR_UNSUPPORTED);

    // vram query: OK with a budget extension, UNSUPPORTED otherwise — both fine
    uint64_t vt = 0;
    uint64_t vf = 0;
    const touka_status_t vst = ops->vram_query(&vt, &vf);
    CHECK(vst == TOUKA_OK || vst == TOUKA_ERR_UNSUPPORTED);

    ops->buf_free(b);
    ops->pinned_free(pin);
    ops->shutdown();

    // idempotent shutdown + re-init cycle
    CHECK(ops->init(0, 0) == TOUKA_OK);
    ops->shutdown();

    CHECK_REPORT();
}
