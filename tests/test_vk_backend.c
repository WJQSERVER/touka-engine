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
    CHECK(ops->trellis_gemv(nullptr, nullptr, nullptr, 0, 0, 0) == TOUKA_ERR_INVALID_ARG);

    // vram query: OK with a budget extension, UNSUPPORTED otherwise — both fine
    uint64_t vt = 0;
    uint64_t vf = 0;
    const touka_status_t vst = ops->vram_query(&vt, &vf);
    CHECK(vst == TOUKA_OK || vst == TOUKA_ERR_UNSUPPORTED);

    ops->buf_free(b);
    ops->pinned_free(pin);
    // trellis_gemv: analytic known-answer when the embedded SPIR-V is present;
    // UNSUPPORTED is acceptable when built without glslc
    float w16[16];
    float x4[4];
    for (unsigned i = 0; i < 16; i++) {
        w16[i] = 0.5f * (float)i;
    }
    x4[0] = 1.0f;
    x4[1] = 1.0f;
    x4[2] = 1.0f;
    x4[3] = 1.0f;
    touka_buf_t bw = ops->buf_alloc(sizeof(w16), TOUKA_BUF_USAGE_STORAGE);
    touka_buf_t bx = ops->buf_alloc(sizeof(x4), TOUKA_BUF_USAGE_STORAGE);
    touka_buf_t bo = ops->buf_alloc(sizeof(x4), TOUKA_BUF_USAGE_STORAGE);
    CHECK(bw != nullptr && bx != nullptr && bo != nullptr);
    if (bw != nullptr && bx != nullptr && bo != nullptr) {
        void *pw = ops->pinned_alloc(sizeof(w16));
        void *px = ops->pinned_alloc(sizeof(x4));
        CHECK(pw != nullptr && px != nullptr);
        if (pw != nullptr && px != nullptr) {
            memcpy(pw, w16, sizeof(w16));
            memcpy(px, x4, sizeof(x4));
            CHECK(ops->h2d_async(bw, 0, pw, sizeof(w16), 0) == TOUKA_OK);
            CHECK(ops->h2d_async(bx, 0, px, sizeof(x4), 0) == TOUKA_OK);
            const touka_status_t gst = ops->trellis_gemv(bo, bw, bx, 4, 4, 0);
            if (gst == TOUKA_ERR_UNSUPPORTED) {
                printf("gemv: not built (no glslc) — transfer-only backend\n");
            } else {
                CHECK(gst == TOUKA_OK);
                CHECK(ops->sync_stream(0) == TOUKA_OK);
                float got[4] = {0, 0, 0, 0};
                CHECK(ops->d2h_async(got, bo, 0, sizeof(got), 0) == TOUKA_OK);
                // w16[i] = 0.5*i, x = [1,1,1,1] → row i sums 0.5*(4i+6): 3, 11, 19, 27
                CHECK(got[0] == 3.0f && got[1] == 11.0f && got[2] == 19.0f && got[3] == 27.0f);
            }
            ops->buf_free(bw);
            ops->buf_free(bx);
            ops->buf_free(bo);
            ops->pinned_free(pw);
            ops->pinned_free(px);
        }
    }

    ops->shutdown();

    // idempotent shutdown + re-init cycle
    CHECK(ops->init(0, 0) == TOUKA_OK);
    ops->shutdown();

    CHECK_REPORT();
}
