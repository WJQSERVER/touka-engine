// SPDX-License-Identifier: AGPL-3.0-or-later
// touka_cuda — CUDA tensor backend plugin (charter §3.3, Phase 2).
//
// Built with nvcc (CUDA 12.x, sm_75+) as a standalone shared plugin; the C23
// host binary never links CUDA at compile time and loads this through
// touka_backend_load(). Compiled for T4 (Tesla, sm_75: dp4a + IMMA).
//
// Increment 2 ships the transfer/buffer infrastructure and the fp32
// trellis_gemv kernel. IMMA/dp4a quantized kernels (K8V4, Trellis 4KB SMEM)
// land in the following increments and are validated on Colab T4 (plan v1.1
// A3 ladder vs the CPU REFERENCE oracle).
#include "touka/status.h"
#include "touka/tensor_ops.h"

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define TOUKA_CUDA_BUF_MAGIC 0x43554441u // 'C' 'U' 'D' 'A'
#define TOUKA_CUDA_HDR_BYTES 64u
#define TOUKA_CUDA_MAX_STREAMS 4u

// Must be the global-scope ::touka_buf_s the C header typedefs (touka_buf_t).
struct touka_buf_s {
    uint32_t magic;
    uint32_t usage;
    size_t size;
    void *dev_base; // cudaMalloc base; payload begins at dev_base + 64
};
static_assert(sizeof(touka_buf_s) <= TOUKA_CUDA_HDR_BYTES,
              "cuda buffer header must fit in the reserved 64 bytes");

namespace {

bool g_inited = false;
size_t g_live_bufs = 0;
cudaStream_t g_streams[TOUKA_CUDA_MAX_STREAMS] = {};
thread_local char g_last_err[192] = "";

void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
}

touka_status_t cuda_err(const char *what, cudaError_t e) {
    set_err("%s: %s", what, cudaGetErrorString(e));
    return e == cudaErrorMemoryAllocation ? TOUKA_ERR_NOMEM : TOUKA_ERR_IO;
}

unsigned char *buf_payload(touka_buf_t buf) {
    auto *b = static_cast<touka_buf_s *>(buf);
    return static_cast<unsigned char *>(b->dev_base) + TOUKA_CUDA_HDR_BYTES;
}

touka_status_t buf_check(touka_buf_t buf, size_t off, size_t bytes) {
    auto *b = static_cast<touka_buf_s *>(buf);
    if (b == nullptr || b->magic != TOUKA_CUDA_BUF_MAGIC) {
        set_err("invalid buffer handle");
        return TOUKA_ERR_INVALID_ARG;
    }
    if (off + bytes < off || off + bytes > b->size) {
        set_err("buffer range out of bounds (off=%zu bytes=%zu size=%zu)", off, bytes, b->size);
        return TOUKA_ERR_RANGE;
    }
    return TOUKA_OK;
}

// ---- fp32 GEMV kernel: out[i] = sum_j W[i][j] * x[j], sequential per-thread
// accumulation (mirrors the REFERENCE oracle semantics for the A3 ladder).
__global__ void k_trellis_gemv_fp32(float *out, const float *w, const float *x, unsigned M,
                                    unsigned K) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) {
        return;
    }
    const float *row = w + static_cast<size_t>(i) * K;
    float acc = 0.0f;
    for (unsigned j = 0; j < K; ++j) {
        acc += row[j] * x[j];
    }
    out[i] = acc;
}

// ---- vtable ---------------------------------------------------------------------------------

touka_status_t cuda_init(int device_idx, uint64_t vram_budget_bytes) {
    (void)vram_budget_bytes;
    if (device_idx < 0) {
        set_err("cuda_init: invalid device index %d", device_idx);
        return TOUKA_ERR_INVALID_ARG;
    }
    cudaError_t e = cudaSetDevice(device_idx);
    if (e != cudaSuccess) {
        return cuda_err("cudaSetDevice", e);
    }
    e = cudaFree(nullptr); // force primary context creation
    if (e != cudaSuccess) {
        return cuda_err("context init", e);
    }
    if (!g_inited) {
        for (uint32_t s = 0; s < TOUKA_CUDA_MAX_STREAMS; s++) {
            e = cudaStreamCreateWithFlags(&g_streams[s], cudaStreamNonBlocking);
            if (e != cudaSuccess) {
                return cuda_err("cudaStreamCreate", e);
            }
        }
        g_live_bufs = 0;
        g_inited = true;
    }
    int dev = 0;
    cudaDeviceProp prop{};
    e = cudaGetDevice(&dev);
    if (e == cudaSuccess) {
        e = cudaGetDeviceProperties(&prop, dev);
    }
    if (e == cudaSuccess) {
        set_err("%s initialized (sm_%u%u)", prop.name, prop.major, prop.minor);
    }
    return TOUKA_OK;
}

void cuda_shutdown(void) {
    if (g_live_bufs != 0) {
        set_err("cuda shutdown with %zu live buffer(s)", g_live_bufs);
    }
    if (g_inited) {
        for (auto &s : g_streams) {
            (void)cudaStreamDestroy(s);
            s = nullptr;
        }
    }
    g_inited = false;
}

touka_status_t cuda_get_caps(touka_caps_t *out_caps) {
    if (out_caps == nullptr) {
        set_err("get_caps: null output");
        return TOUKA_ERR_INVALID_ARG;
    }
    out_caps->backend_name = "cuda";
    out_caps->max_streams = TOUKA_CUDA_MAX_STREAMS;
    out_caps->supports_bda = false;
    out_caps->supports_coopmat = false;
    out_caps->supports_imma = true; // sm_75 IMMA/dp4a; quantized kernels land next
    out_caps->arch_id = 75;
    out_caps->arch_name = "sm_75";
    return TOUKA_OK;
}

touka_status_t cuda_vram_query(uint64_t *out_total, uint64_t *out_free) {
    if (out_total == nullptr || out_free == nullptr) {
        set_err("vram_query: null output");
        return TOUKA_ERR_INVALID_ARG;
    }
    size_t free_b = 0;
    size_t total_b = 0;
    const cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) {
        return cuda_err("cudaMemGetInfo", e);
    }
    *out_total = total_b;
    *out_free = free_b;
    return TOUKA_OK;
}

void *cuda_pinned_alloc(size_t bytes) {
    if (bytes == 0) {
        set_err("pinned_alloc: zero bytes");
        return nullptr;
    }
    void *p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (e != cudaSuccess) {
        cuda_err("cudaHostAlloc", e);
        return nullptr;
    }
    return p;
}

void cuda_pinned_free(void *ptr) {
    if (ptr != nullptr) {
        (void)cudaFreeHost(ptr);
    }
}

touka_buf_t cuda_buf_alloc(size_t bytes, uint32_t usage) {
    if (!g_inited) {
        set_err("buf_alloc: backend not initialized");
        return nullptr;
    }
    if (bytes == 0) {
        set_err("buf_alloc: zero-byte buffers are not allowed");
        return nullptr;
    }
    void *dev_base = nullptr;
    cudaError_t e = cudaMalloc(&dev_base, TOUKA_CUDA_HDR_BYTES + bytes);
    if (e != cudaSuccess) {
        cuda_err("cudaMalloc", e);
        return nullptr;
    }
    auto *b = static_cast<touka_buf_s *>(malloc(sizeof(touka_buf_s)));
    if (b == nullptr) {
        (void)cudaFree(dev_base);
        set_err("buf_alloc: host header allocation failed");
        return nullptr;
    }
    b->magic = TOUKA_CUDA_BUF_MAGIC;
    b->usage = usage;
    b->size = bytes;
    b->dev_base = dev_base;
    g_live_bufs++;
    return static_cast<touka_buf_t>(b);
}

void cuda_buf_free(touka_buf_t buf) {
    auto *b = static_cast<touka_buf_s *>(buf);
    if (b == nullptr) {
        return;
    }
    if (b->magic != TOUKA_CUDA_BUF_MAGIC) {
        set_err("buf_free: not a cuda-backend buffer");
        return;
    }
    b->magic = 0;
    (void)cudaFree(b->dev_base);
    free(b);
    g_live_bufs--;
}

touka_status_t cuda_h2d(touka_buf_t dst, size_t dst_off, const void *pinned_src, size_t bytes,
                        uint32_t stream_id) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("h2d: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (pinned_src == nullptr && bytes != 0) {
        set_err("h2d: null source with %zu bytes", bytes);
        return TOUKA_ERR_INVALID_ARG;
    }
    const touka_status_t st = buf_check(dst, dst_off, bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    if (bytes == 0) {
        return TOUKA_OK;
    }
    const cudaError_t e = cudaMemcpyAsync(buf_payload(dst) + dst_off, pinned_src, bytes,
                                          cudaMemcpyHostToDevice, g_streams[stream_id]);
    return e == cudaSuccess ? TOUKA_OK : cuda_err("cudaMemcpyAsync H2D", e);
}

touka_status_t cuda_d2h(void *pinned_dst, touka_buf_t src, size_t src_off, size_t bytes,
                        uint32_t stream_id) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("d2h: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (pinned_dst == nullptr && bytes != 0) {
        set_err("d2h: null destination with %zu bytes", bytes);
        return TOUKA_ERR_INVALID_ARG;
    }
    const touka_status_t st = buf_check(src, src_off, bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    if (bytes == 0) {
        return TOUKA_OK;
    }
    const cudaError_t e = cudaMemcpyAsync(pinned_dst, buf_payload(src) + src_off, bytes,
                                          cudaMemcpyDeviceToHost, g_streams[stream_id]);
    return e == cudaSuccess ? TOUKA_OK : cuda_err("cudaMemcpyAsync D2H", e);
}

touka_status_t cuda_sync_stream(uint32_t stream_id) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("sync: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    const cudaError_t e = cudaStreamSynchronize(g_streams[stream_id]);
    return e == cudaSuccess ? TOUKA_OK : cuda_err("cudaStreamSynchronize", e);
}

const char *cuda_last_error(void) {
    return g_last_err[0] != '\0' ? g_last_err : "no error";
}

touka_status_t cuda_trellis_gemv(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x, uint32_t M,
                                 uint32_t K, uint32_t stream_id) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("gemv: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (M == 0 || K == 0) {
        set_err("gemv: degenerate dims (M=%u K=%u)", M, K);
        return TOUKA_ERR_INVALID_ARG;
    }
    const size_t w_bytes = static_cast<size_t>(M) * K * sizeof(float);
    touka_status_t st = buf_check(out, 0, static_cast<size_t>(M) * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(w_packed, 0, w_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x, 0, static_cast<size_t>(K) * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    const unsigned threads = 256u;
    const unsigned blocks = (M + threads - 1u) / threads;
    k_trellis_gemv_fp32<<<blocks, threads, 0, g_streams[stream_id]>>>(
        reinterpret_cast<float *>(buf_payload(out)),
        reinterpret_cast<const float *>(buf_payload(w_packed)),
        reinterpret_cast<const float *>(buf_payload(x)), M, K);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? TOUKA_OK : cuda_err("k_trellis_gemv_fp32 launch", e);
}

touka_status_t cuda_unsupported_op(const char *name) {
    set_err("%s: not implemented yet (Phase 2 next increments; validated on Colab T4)", name);
    return TOUKA_ERR_UNSUPPORTED;
}

touka_status_t cuda_trellis_moe_fused(touka_buf_t, touka_buf_t, const touka_buf_t *, const uint32_t *,
                                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {
    return cuda_unsupported_op("trellis_moe_fused");
}

touka_status_t cuda_prefill_gemm_idot(touka_buf_t, touka_buf_t, touka_buf_t, uint32_t, uint32_t,
                                      uint32_t, uint32_t) {
    return cuda_unsupported_op("prefill_gemm_idot");
}

touka_status_t cuda_attn_k8v4_gqa3(touka_buf_t, touka_buf_t, touka_buf_t, touka_buf_t, uint32_t,
                                   uint32_t, uint32_t, uint32_t, bool, uint32_t) {
    return cuda_unsupported_op("attn_k8v4_gqa3");
}

touka_status_t cuda_l18_hybrid_memory(touka_buf_t, touka_buf_t, touka_buf_t, uint32_t, uint32_t) {
    return cuda_unsupported_op("l18_hybrid_memory");
}

const touka_tensor_ops_t g_cuda_ops = {
    .abi_version = TOUKA_TENSOR_ABI_VERSION,
    .struct_size = sizeof(touka_tensor_ops_t),
    .name = "cuda",
    .init = cuda_init,
    .shutdown = cuda_shutdown,
    .get_caps = cuda_get_caps,
    .vram_query = cuda_vram_query,
    .pinned_alloc = cuda_pinned_alloc,
    .pinned_free = cuda_pinned_free,
    .buf_alloc = cuda_buf_alloc,
    .buf_free = cuda_buf_free,
    .h2d_async = cuda_h2d,
    .d2h_async = cuda_d2h,
    .sync_stream = cuda_sync_stream,
    .last_error = cuda_last_error,
    .trellis_gemv = cuda_trellis_gemv,
    .trellis_moe_fused = cuda_trellis_moe_fused,
    .prefill_gemm_idot = cuda_prefill_gemm_idot,
    .attn_k8v4_gqa3 = cuda_attn_k8v4_gqa3,
    .l18_hybrid_memory = cuda_l18_hybrid_memory,
};

} // namespace

extern "C" TOUKA_PLUGIN_EXPORT const touka_tensor_ops_t *touka_tensor_plugin(void) {
    return &g_cuda_ops;
}
