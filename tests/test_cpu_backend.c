// SPDX-License-Identifier: AGPL-3.0-or-later
// CPU backend tests: ABI vtable integrity, buffer lifecycle, pinned transfer
// round trip, bounds enforcement, error reporting contract.
#include "test_util.h"
#include "touka/backends/cpu.h"
#include "touka/status.h"
#include "touka/tensor_ops.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    const touka_tensor_ops_t *ops = touka_cpu_backend();
    CHECK(ops != nullptr);
    CHECK(touka_tensor_ops_valid(ops));
    CHECK(strcmp(ops->name, "cpu") == 0);
    CHECK(ops->abi_version == TOUKA_TENSOR_ABI_VERSION);
    CHECK(ops->struct_size == sizeof(touka_tensor_ops_t));

    // argument validation
    CHECK(ops->init(-1, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(ops->init(0, 0) == TOUKA_OK);
    CHECK(ops->init(0, 0) == TOUKA_OK); // idempotent re-init

    touka_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    CHECK(ops->get_caps(&caps) == TOUKA_OK);
    CHECK(strcmp(caps.backend_name, "cpu") == 0);
    CHECK(caps.max_streams == 1);
    CHECK(!caps.supports_bda && !caps.supports_coopmat && !caps.supports_imma);

    uint64_t vt = 0;
    uint64_t vf = 0;
    CHECK(ops->vram_query(&vt, &vf) == TOUKA_ERR_UNSUPPORTED);
    CHECK(ops->last_error() != nullptr);
    CHECK(ops->last_error()[0] != '\0');

    // pinned transfer round trip
    void *pin = ops->pinned_alloc(64);
    CHECK(pin != nullptr);
    touka_buf_t b = ops->buf_alloc(64, TOUKA_BUF_USAGE_STORAGE | TOUKA_BUF_USAGE_TRANSFER_DST);
    CHECK(b != nullptr);

    memset(pin, 0xAB, 64);
    CHECK(ops->h2d_async(b, 0, pin, 64, 0) == TOUKA_OK);
    CHECK(ops->sync_stream(0) == TOUKA_OK);
    void *pin2 = ops->pinned_alloc(64);
    CHECK(pin2 != nullptr);
    memset(pin2, 0, 64);
    CHECK(ops->d2h_async(pin2, b, 0, 64, 0) == TOUKA_OK);
    CHECK(memcmp(pin, pin2, 64) == 0);

    // bounds + stream discipline
    CHECK(ops->h2d_async(b, 60, pin, 8, 0) == TOUKA_ERR_RANGE);
    CHECK(ops->h2d_async(b, 0, pin, 64, 7) == TOUKA_ERR_INVALID_ARG);
    CHECK(ops->d2h_async(pin2, b, 64, 1, 0) == TOUKA_ERR_RANGE);
    CHECK(ops->sync_stream(1) == TOUKA_ERR_INVALID_ARG);
    CHECK(ops->buf_alloc(0, 0) == nullptr);
    CHECK(ops->pinned_alloc(0) == nullptr);
    CHECK(ops->last_error()[0] != '\0');

    // zero-byte transfer is a legal no-op
    CHECK(ops->h2d_async(b, 0, nullptr, 0, 0) == TOUKA_OK);

    ops->buf_free(b);
    ops->pinned_free(pin);
    ops->pinned_free(pin2);
    ops->pinned_free(nullptr); // tolerated no-op

    // operators: gemv/gemm/attention/moe are live in REFERENCE mode (null
    // handles rejected); l18 reports UNSUPPORTED until the real
    // l18_memory_flash.bin layout is pinned (docs DRAFT §5)
    CHECK(ops->trellis_gemv(nullptr, nullptr, nullptr, 0, 0, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(ops->prefill_gemm_idot(nullptr, nullptr, nullptr, 0, 0, 0, 0) == TOUKA_ERR_INVALID_ARG);
    CHECK(ops->trellis_moe_fused(nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0) ==
          TOUKA_ERR_INVALID_ARG);
    CHECK(ops->attn_k8v4_gqa3(nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, false, 0) ==
          TOUKA_ERR_INVALID_ARG);
    CHECK(ops->l18_hybrid_memory(nullptr, nullptr, nullptr, 0, 0) == TOUKA_ERR_UNSUPPORTED);

    // mode validation
    CHECK(touka_cpu_backend_set_mode(TOUKA_CPU_MODE_NATIVE) == TOUKA_OK);
    CHECK(touka_cpu_backend_set_mode(TOUKA_CPU_MODE_REFERENCE) == TOUKA_OK);
    CHECK(touka_cpu_backend_set_mode((touka_cpu_mode_t)42) == TOUKA_ERR_INVALID_ARG);

    ops->shutdown();
    CHECK_REPORT();
}
