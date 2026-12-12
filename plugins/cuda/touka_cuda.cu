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
// NOTE: these must stay at global scope. Including cuda_fp16.h inside an
// anonymous namespace hides ::__shfl_xor_sync from unqualified lookup and
// makes every reduction call ambiguous (half/bfloat16 overloads only).
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

// C++ TUs on nvcc/g++ may lack <stdckdint.h>; the plugin only needs size_t
// overflow-checked multiplication.
static bool touka_mul_ovf(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > static_cast<size_t>(-1) / a) {
        return true;
    }
    *out = a * b;
    return false;
}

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
unsigned g_sm_count = 0; // multiProcessorCount, captured at init (split-K tiling)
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

size_t buf_size(touka_buf_t buf) {
    const auto *b = static_cast<const touka_buf_s *>(buf);
    return b != nullptr ? b->size : 0u;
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

// ---- packed weight header (T1-3) ------------------------------------------------
// Weights travelling as int8 need to say so without touching the frozen ABI v1
// signatures. A 64-byte self-describing header at the head of w_packed carries
// the magic; absence of the magic means "legacy fp32 payload" and the fp16 path
// is used unchanged. Everything the dequant epilogue needs is in the header:
// payload offset, per-row scales, and the logical geometry.
#define TOUKA_PACK_MAGIC 0x51385154u // "TQ8Q"
#define TOUKA_PACK_VERSION 1u
#define TOUKA_PACK_HDR_BYTES 64u
#define TOUKA_PACK_DTYPE_INT8 1u

struct touka_pack_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t dtype;      // TOUKA_PACK_DTYPE_INT8
    uint32_t M;          // rows (outputs)
    uint32_t K;          // reduction dim
    uint32_t data_off;   // byte offset of the int8 payload (M*K bytes)
    uint32_t scale_off;  // byte offset of the per-row fp32 scales (M floats)
    uint32_t flags;      // reserved, must be 0
    uint32_t reserved[8];
};
static_assert(sizeof(touka_pack_hdr) == TOUKA_PACK_HDR_BYTES, "packed header must stay 64B");

// MoE variant: an expert carries three matrices (gate/up IxH, down HxI), each
// with its own int8 payload and per-row fp32 scales. Same idea as touka_pack_hdr:
// presence of the magic selects the int8 path, absence keeps the fp32 ABI
// contract. The header lives in device memory and is read with a D2H copy.
#define TOUKA_PACK_MOE_MAGIC 0x514D3854u // "TQ8M"
#define TOUKA_PACK_MOE_VERSION 1u

struct touka_pack_moe_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t H;
    uint32_t I;
    uint32_t gate_off;     // int8 codes, I*H
    uint32_t up_off;       // int8 codes, I*H
    uint32_t down_off;     // int8 codes, H*I
    uint32_t gate_scale;   // fp32 [I]
    uint32_t up_scale;     // fp32 [I]
    uint32_t down_scale;   // fp32 [H]
    uint32_t reserved[6];
};
static_assert(sizeof(touka_pack_moe_hdr) == TOUKA_PACK_HDR_BYTES, "moe header must stay 64B");

// The header lives in device memory, so it must be copied to the host before it
// can be read. This is a 64-byte D2H on the synchronous null stream; the packed
// buffer must be large enough to hold a header at all.
bool pack_hdr_read_dev(const void *dev_base, size_t bytes, touka_pack_hdr *out) {
    if (dev_base == nullptr || bytes < TOUKA_PACK_HDR_BYTES) {
        return false;
    }
    touka_pack_hdr h{};
    if (cudaMemcpy(&h, dev_base, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    if (h.magic != TOUKA_PACK_MAGIC || h.version != TOUKA_PACK_VERSION ||
        h.dtype != TOUKA_PACK_DTYPE_INT8) {
        return false;
    }
    if (h.M == 0 || h.K == 0 || h.flags != 0) {
        return false;
    }
    size_t need = 0;
    if (touka_mul_ovf(static_cast<size_t>(h.M), h.K, &need) ||
        h.data_off + need > bytes) {
        return false;
    }
    size_t scale_bytes = 0;
    if (touka_mul_ovf(static_cast<size_t>(h.M), sizeof(float), &scale_bytes) ||
        h.scale_off + scale_bytes > bytes) {
        return false;
    }
    *out = h;
    return true;
}

// ---- fp16 HMMA GEMM (sm_75+): out[n*M+m] = sum_k x[n][k] * W[m][k] -----------------
// Weights/activations are fp32 in memory (oracle contract); conversion to
// fp16 happens in shared memory, accumulation in fp32 via m16n16k16 WMMA.
// Layouts: A = W (M×K row-major), B = x viewed as B^T with K×N col_major
// (= N×K row-major). Tiles: 64×64×32, 8 warps (4×2), warp tile 16×32 (1×2 wmma).
constexpr int GEMM_BM = 64;
constexpr int GEMM_BN = 64;
constexpr int GEMM_BK = 32;

__global__ void k_prefill_gemm_fp16(float *out, const float *w, const float *x, unsigned M,
                                    unsigned N, unsigned K) {
    __shared__ alignas(32) __half sA[GEMM_BK][GEMM_BM + 8];
    __shared__ alignas(32) __half sB[GEMM_BK][GEMM_BN + 8];
    __shared__ alignas(32) float sC[GEMM_BM][GEMM_BN + 8];

    const unsigned block_m = blockIdx.x * GEMM_BM;
    const unsigned block_n = blockIdx.y * GEMM_BN;
    const int warp_id = threadIdx.x / 32;
    const int warp_m = warp_id % 4; // 0..3 → 16 rows each
    const int warp_n = warp_id / 4; // 0..1 → 32 columns each
    const int wm = warp_m * 16;
    const int wn = warp_n * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    for (unsigned k0 = 0; k0 < K; k0 += GEMM_BK) {
        // stage W tile (BM×BK) and x tile (BN×BK), converting fp32→fp16
        for (unsigned idx = threadIdx.x; idx < GEMM_BM * GEMM_BK; idx += blockDim.x) {
            const unsigned r = idx / GEMM_BK;
            const unsigned c = idx % GEMM_BK;
            const unsigned gm = block_m + r;
            const unsigned gk = k0 + c;
            sA[c][r] = (gm < M && gk < K) ? __float2half(w[(size_t)gm * K + gk]) : __half(0.f);
        }
        for (unsigned idx = threadIdx.x; idx < GEMM_BN * GEMM_BK; idx += blockDim.x) {
            const unsigned r = idx / GEMM_BK;
            const unsigned c = idx % GEMM_BK;
            const unsigned gn = block_n + r;
            const unsigned gk = k0 + c;
            sB[c][r] = (gn < N && gk < K) ? __float2half(x[(size_t)gn * K + gk]) : __half(0.f);
        }
        __syncthreads();

        for (unsigned k16 = 0; k16 < GEMM_BK; k16 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> fa;
            wmma::load_matrix_sync(fa, &sA[k16][wm], GEMM_BM + 8);
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, &sB[k16][wn + jj * 16], GEMM_BN + 8);
                wmma::mma_sync(acc[jj], fa, fb, acc[jj]);
            }
        }
        __syncthreads();
    }

    // stage accumulators to shared, then write back with bounds check
    for (int jj = 0; jj < 2; jj++) {
        wmma::store_matrix_sync(&sC[wm][wn + jj * 16], acc[jj], GEMM_BN + 8, wmma::mem_row_major);
    }
    __syncthreads();
    for (unsigned idx = threadIdx.x; idx < GEMM_BM * GEMM_BN; idx += blockDim.x) {
        const unsigned r = idx / GEMM_BN;
        const unsigned c = idx % GEMM_BN;
        const unsigned gm = block_m + r;
        const unsigned gn = block_n + c;
        if (gm < M && gn < N) {
            out[(size_t)gn * M + gm] = sC[r][c];
        }
    }
}

// ---- native int8 IMMA GEMM (sm_75: mma.sync.m8n8k16 via wmma 16x16x16 s8) ----------
// Same tiling as the fp16 path; A/B fragments are native signed char.
// Layouts: sA[k][m] (col_major A), sB[k][n] (row_major B).
// Leading dimensions must be multiples of 16 elements for s8 fragments.
constexpr int IMMA_BM = 64;
constexpr int IMMA_BN = 64;
constexpr int IMMA16_BK = 32;

__global__ void k_gemm_imma_int8(const signed char *A, const signed char *B, float *out,
                                   unsigned M, unsigned N, unsigned K,
                                   const float *scale_a) {
    __shared__ alignas(32) signed char sA[32][IMMA_BM + 16]; // ldm = 80 (mult of 16)
    __shared__ alignas(32) signed char sB[32][IMMA_BN + 16];
    __shared__ alignas(32) int32_t sC[IMMA_BM][IMMA_BN + 8];

    const unsigned block_m = blockIdx.x * IMMA_BM;
    const unsigned block_n = blockIdx.y * IMMA_BN;
    const int warp_id = threadIdx.x / 32;
    const int warp_m = warp_id % 4;
    const int warp_n = warp_id / 4;
    const int wm = warp_m * 16;
    const int wn = warp_n * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc[2];
    wmma::fill_fragment(acc[0], 0);
    wmma::fill_fragment(acc[1], 0);

    for (unsigned k0 = 0; k0 < K; k0 += IMMA16_BK) {
        for (unsigned idx = threadIdx.x; idx < IMMA_BM * IMMA16_BK; idx += blockDim.x) {
            const unsigned r = idx / IMMA16_BK;
            const unsigned c = idx % IMMA16_BK;
            const unsigned gm = block_m + r;
            const unsigned gk = k0 + c;
            sA[c][r] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : (signed char)0;
        }
        for (unsigned idx = threadIdx.x; idx < IMMA_BN * IMMA16_BK; idx += blockDim.x) {
            const unsigned r = idx / IMMA16_BK;
            const unsigned c = idx % IMMA16_BK;
            const unsigned gn = block_n + r;
            const unsigned gk = k0 + c;
            sB[c][r] = (gn < N && gk < K) ? B[(size_t)gn * K + gk] : (signed char)0;
        }
        __syncthreads();

        for (unsigned k16 = 0; k16 < IMMA16_BK; k16 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::col_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sA[k16][wm], IMMA_BM + 16);
#pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                wmma::load_matrix_sync(fb, &sB[k16][wn + jj * 16], IMMA_BN + 16);
                wmma::mma_sync(acc[jj], fa, fb, acc[jj]);
            }
        }
        __syncthreads();
    }

    for (int jj = 0; jj < 2; jj++) {
        wmma::store_matrix_sync(&sC[wm][wn + jj * 16], acc[jj], IMMA_BN + 8, wmma::mem_row_major);
    }
    __syncthreads();
    for (unsigned idx = threadIdx.x; idx < IMMA_BM * IMMA_BN; idx += blockDim.x) {
        const unsigned r = idx / IMMA_BN;
        const unsigned c = idx % IMMA_BN;
        const unsigned gm = block_m + r;
        const unsigned gn = block_n + c;
        if (gm < M && gn < N) {
            // scale_a[m] dequantizes row m; scale_b[n] would dequantize the
            // activation row, but the caller folds that into the activation
            // scale on the host side (single scalar per token), so only the
            // weight scale lives here.
            const float s = (scale_a != nullptr) ? scale_a[gm] : 1.0f;
            out[(size_t)gn * M + gm] = (float)sC[r][c] * s;
        }
    }
}

// ---- INT8 DP4A GEMV (decode path) ------------------------------------------------------
// Memory-bound single-token GEMV: one row per warp, 32 lanes strided over int32
// words; __dp4a does 4 int8 MACs/cycle/lane. This is the decode-time kernel
// shape (llama.cpp's mmvq); tensor cores only pay off for batched prefill.
__global__ void k_gemv_int8_dp4a(const int8_t *__restrict__ w, const int8_t *__restrict__ x,
                                 float *__restrict__ out, uint32_t M, uint32_t K) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= M) {
        return;
    }
    const uint32_t lane = threadIdx.x;
    // int4 is 16 bytes (four int32 lanes, each packing four int8 values):
    // one int4 word covers 16 K elements, not 4. K must be 16-aligned.
    const uint32_t words = K >> 4;
    const int4 *w4 = reinterpret_cast<const int4 *>(w + (size_t)row * K);
    const int4 *x4 = reinterpret_cast<const int4 *>(x);

    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint32_t i = lane; i < words; i += 32) {
        const int4 wv = w4[i];
        const int4 xv = x4[i];
        acc0 = __dp4a(wv.x, xv.x, acc0);
        acc1 = __dp4a(wv.y, xv.y, acc1);
        acc2 = __dp4a(wv.z, xv.z, acc2);
        acc3 = __dp4a(wv.w, xv.w, acc3);
    }
    int acc = (acc0 + acc1) + (acc2 + acc3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += (int)__shfl_xor_sync(0xffffffffu, (unsigned)acc, (unsigned)off, 32u);
    }
    if (lane == 0) {
        out[row] = (float)acc; // scale application happens at dequant (quant format TBD)
    }
}

// ---- fused QKV projection (decode): one launch for Q/K/V GEMVs -----------------
// Each output element is one fp32 dot over H (ascending index, oracle order).
// Q = [3*kv_heads*D], K = V = [kv_heads*D]; weights are I×H row-major.
__global__ void k_qkv_gemv(const float *w, const float *hidden, float *out,
                           unsigned rows, unsigned H) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows) {
        return;
    }
    float acc = 0.0f;
    const float *row = w + static_cast<size_t>(idx) * H;
    for (unsigned j = 0; j < H; ++j) {
        acc += row[j] * hidden[j];
    }
    out[idx] = acc;
}

// Fused variant: one grid covers all three weight matrices; the output index
// selects the matrix instead of three separate launches.
__global__ void k_qkv_fused(const float *wq, const float *wk, const float *wv,
                            const float *hidden, float *q, float *k, float *v,
                            unsigned H, unsigned D, unsigned kv_heads) {
    const unsigned qn = kv_heads * 3u * D;
    const unsigned kn = kv_heads * D;
    const unsigned total = qn + 2u * kn;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const float *row = nullptr;
    float *out = nullptr;
    if (idx < qn) {
        row = wq + static_cast<size_t>(idx) * H;
        out = q + idx;
    } else if (idx < qn + kn) {
        const unsigned r = idx - qn;
        row = wk + static_cast<size_t>(r) * H;
        out = k + r;
    } else {
        const unsigned r = idx - qn - kn;
        row = wv + static_cast<size_t>(r) * H;
        out = v + r;
    }
    float acc = 0.0f;
    for (unsigned j = 0; j < H; ++j) {
        acc += row[j] * hidden[j];
    }
    *out = acc;
}

// out[m] *= wscale[m] * xscale[0] for the decode GEMV dequant epilogue.
__global__ void k_apply_rowscale(float *out, const float *wscale, const float *xscale,
                                 unsigned M) {
    const unsigned m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) {
        out[m] *= wscale[m] * xscale[0];
    }
}

// Fold the per-token activation scale into out[n*M + m] (one block per row n).
__global__ void k_scale_cols_fp32(float *out, const float *scales, unsigned M, unsigned N) {
    const unsigned n = blockIdx.x;
    if (n >= N) {
        return;
    }
    const float s = scales[n];
    float *row = out + static_cast<size_t>(n) * M;
    for (unsigned m = threadIdx.x; m < M; m += blockDim.x) {
        row[m] *= s;
    }
}

// Per-token (per-row of x) int8 quantization: one scale per row, symmetric.
// Rows are independent, so this maps to one block per row with a warp reduction.
__global__ void k_quant_rows_int8(const float *x, signed char *q, float *scales,
                                  unsigned rows, unsigned K) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps = blockDim.x >> 5;
    const float *xr = x + static_cast<size_t>(row) * K;
    float amax = 0.0f;
    for (unsigned k = lane; k < K; k += 32u) {
        const float v = fabsf(xr[k]);
        if (v > amax) {
            amax = v;
        }
    }
    // warp-reduce the per-lane maxima, then combine warps through shared memory
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, (int)off, 32);
        if (other > amax) {
            amax = other;
        }
    }
    extern __shared__ float warp_max[];
    if (lane == 0u) {
        warp_max[threadIdx.x >> 5] = amax;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
        for (unsigned w = 0; w < warps; ++w) {
            if (warp_max[w] > m) {
                m = warp_max[w];
            }
        }
        const float scale = (m > 0.0f) ? (m / 127.0f) : 0.0f;
        scales[row] = scale;
        warp_max[0] = scale; // publish for the quantize pass below
    }
    __syncthreads();
    const float inv_scale = (warp_max[0] > 0.0f) ? (1.0f / warp_max[0]) : 0.0f;
    signed char *qr = q + static_cast<size_t>(row) * K;
    for (unsigned k = lane; k < K; k += 32u) {
        float v = xr[k] * inv_scale;
        v = fminf(127.0f, fmaxf(-127.0f, rintf(v)));
        qr[k] = (signed char)v;
    }
}

// ---- fp32 attention fallback (GQA-3): one thread per query head, shared-memory
// accumulators. Used when head_dim is not a multiple of 32 or exceeds 256;
// the warp-per-head kernel below is the fast path.
__global__ void k_attn_gqa3_fp32_thread(float *out, const float *q, const float *K,
                                 const float *V,
                                 unsigned kv_heads, unsigned D, unsigned S, unsigned window,
                                 int global) {
    extern __shared__ float shared_acc[]; // kv_heads * 3 * D floats
    const unsigned hq = kv_heads * 3u;
    const unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hq) {
        return;
    }
    const unsigned kvh = h / 3u;
    const unsigned start = global != 0 ? 0u : (S > window ? S - window : 0u);
    const float *qh = q + static_cast<size_t>(h) * D;
    const float *kb = K + static_cast<size_t>(kvh) * S * D;
    const float *vb = V + static_cast<size_t>(kvh) * S * D;
    const float scale = rsqrtf(static_cast<float>(D));
    float *acc = shared_acc + static_cast<size_t>(h) * D;
    for (unsigned j = 0; j < D; ++j) {
        acc[j] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (unsigned t = start; t < S; ++t) {
        const float *kt = kb + static_cast<size_t>(t) * D;
        float s = 0.0f;
        for (unsigned j = 0; j < D; ++j) {
            s += qh[j] * kt[j];
        }
        s *= scale;
        if (s > m) {
            const float r = __expf(m - s); // 0 on the first token
            l *= r;
            for (unsigned j = 0; j < D; ++j) {
                acc[j] *= r;
            }
            m = s;
        }
        const float p = __expf(s - m);
        l += p;
        const float *vt = vb + static_cast<size_t>(t) * D;
        for (unsigned j = 0; j < D; ++j) {
            acc[j] += p * vt[j];
        }
    }
    const float inv = 1.0f / l;
    float *oh = out + static_cast<size_t>(h) * D;
    for (unsigned j = 0; j < D; ++j) {
        oh[j] = acc[j] * inv;
    }
}

// ---- 128K paged GQA-3 attention -------------------------------------------------
// K/V caches are stored as fixed-size pages (P tokens per page) per kv head;
// a per-head block table maps logical pages to physical pages. This is the
// anti-swap / paged-KV decode path (ABI v1 stays frozen: plugin-private export).
// One thread per query head; online softmax in one pass, D accumulators in
// dynamic shared memory. Token order is logical ascending (oracle order).
__global__ void k_attn_paged_partial(float *scratch, const float *q, const float *kp,
                                     const float *vp, const int32_t *block_table, unsigned KV,
                                     unsigned D, unsigned P, unsigned max_pages, unsigned start,
                                     unsigned S, unsigned chunk, unsigned stride) {
    // One warp per *kv head* (3 query heads share it): the K/V page rows are
    // fetched once and reused for all three query heads, which removes the 3x
    // redundant global traffic of the query-head-per-warp variant.
    // grid.y selects the token split; each split writes partial (m, l, acc[D])
    // for every query head into scratch.
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps = blockDim.x >> 5;
    const unsigned per_lane = D >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const unsigned begin = start + blockIdx.y * chunk;
    const unsigned end = begin + chunk < S ? begin + chunk : S;

    for (unsigned kvh = warp; kvh < KV; kvh += warps) {
        float acc[3][8];
        float m[3];
        float l[3];
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            m[j] = -INFINITY;
            l[j] = 0.0f;
            for (unsigned i = 0; i < per_lane; ++i) {
                acc[j][i] = 0.0f;
            }
        }
        // q is loop-invariant: keep the three query heads' slices in registers.
        float qr[3][8];
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            for (unsigned i = 0; i < per_lane; ++i) {
                qr[j][i] = q[(size_t)(kvh * 3u + j) * D + lane + i * 32u];
            }
        }
        unsigned cur_pg = ~0u;
        const float *cur_kp = nullptr;
        const float *cur_vp = nullptr;
        for (unsigned t = begin; t < end; ++t) {
            const unsigned pg = t / P;
            const unsigned off = t - pg * P;
            // Block-table lookup is per page (P tokens), not per token: hoist it
            // out of the address computation and out of the loop's critical path.
            if (pg != cur_pg) {
                cur_pg = pg;
                const int32_t phys_i = block_table[static_cast<size_t>(kvh) * max_pages + pg];
                cur_kp = phys_i < 0 ? nullptr : kp + (static_cast<size_t>(kvh) * max_pages +
                                                      static_cast<size_t>(phys_i)) * P * D;
                cur_vp = phys_i < 0 ? nullptr : vp + (static_cast<size_t>(kvh) * max_pages +
                                                      static_cast<size_t>(phys_i)) * P * D;
            }
            if (cur_kp == nullptr) {
                continue; // unmapped page (anti-swap eviction)
            }
            const float *kt = cur_kp + static_cast<size_t>(off) * D;
            const float *vt = cur_vp + static_cast<size_t>(off) * D;
            float local[3];
            local[0] = 0.0f;
            local[1] = 0.0f;
            local[2] = 0.0f;
            for (unsigned i = 0; i < per_lane; ++i) {
                const unsigned d = lane + i * 32u;
                const float kv = __ldcs(kt + d);
                local[0] += qr[0][i] * kv;
                local[1] += qr[1][i] * kv;
                local[2] += qr[2][i] * kv;
            }
            #pragma unroll
            for (unsigned o = 16; o > 0; o >>= 1) {
                local[0] += __shfl_xor_sync(0xffffffffu, local[0], (int)o, 32);
                local[1] += __shfl_xor_sync(0xffffffffu, local[1], (int)o, 32);
                local[2] += __shfl_xor_sync(0xffffffffu, local[2], (int)o, 32);
            }
            #pragma unroll
            for (unsigned j = 0; j < 3u; ++j) {
                float sc = local[j] * scale;
                if (sc > m[j]) {
                    const float r = __expf(m[j] - sc);
                    l[j] *= r;
                    for (unsigned i = 0; i < per_lane; ++i) {
                        acc[j][i] *= r;
                    }
                    m[j] = sc;
                }
                const float pr = __expf(sc - m[j]);
                l[j] += pr;
                for (unsigned i = 0; i < per_lane; ++i) {
                    const unsigned d = lane + i * 32u;
                    acc[j][i] += pr * __ldcs(vt + d);
                }
            }
        }
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            float *dst = scratch + ((static_cast<size_t>(blockIdx.y) * (KV * 3u) +
                                     (kvh * 3u + j)) * stride);
            dst[0] = m[j];
            dst[1] = l[j];
            for (unsigned i = 0; i < per_lane; ++i) {
                dst[2u + lane + i * 32u] = acc[j][i];
            }
        }
    }
}

// Contiguous-cache split-K partial: same structure as the paged variant but
// with linear K/V layout (no block table). Each warp owns one kv head and its
// three query heads, so K/V rows are fetched once per kv head.
__global__ void k_attn_contig_partial(float *scratch, const float *q, const float *K,
                                      const float *V, unsigned KV, unsigned D, unsigned S,
                                      unsigned start, unsigned chunk, unsigned stride) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps = blockDim.x >> 5;
    const unsigned per_lane = D >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const unsigned begin = start + blockIdx.y * chunk;
    const unsigned end = begin + chunk < S ? begin + chunk : S;

    for (unsigned kvh = warp; kvh < KV; kvh += warps) {
        float acc[3][8];
        float m[3];
        float l[3];
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            m[j] = -INFINITY;
            l[j] = 0.0f;
            for (unsigned i = 0; i < per_lane; ++i) {
                acc[j][i] = 0.0f;
            }
        }
        // q for the three query heads is loop-invariant: hold it in registers
        // instead of re-reading it from global once per token (that was 3*D
        // global loads per token per kv head).
        float qr[3][8];
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            for (unsigned i = 0; i < per_lane; ++i) {
                qr[j][i] = q[(size_t)(kvh * 3u + j) * D + lane + i * 32u];
            }
        }
        for (unsigned t = begin; t < end; ++t) {
            const size_t base = (static_cast<size_t>(kvh) * S + t) * D;
            const float *kt = K + base;
            const float *vt = V + base;
            float local[3];
            local[0] = 0.0f;
            local[1] = 0.0f;
            local[2] = 0.0f;
            for (unsigned i = 0; i < per_lane; ++i) {
                const unsigned d = lane + i * 32u;
                // __ldcs: K/V stream past once; keep T4's 4 MB L2 for weights.
                const float kv = __ldcs(kt + d);
                local[0] += qr[0][i] * kv;
                local[1] += qr[1][i] * kv;
                local[2] += qr[2][i] * kv;
            }
            #pragma unroll
            for (unsigned o = 16; o > 0; o >>= 1) {
                local[0] += __shfl_xor_sync(0xffffffffu, local[0], (int)o, 32);
                local[1] += __shfl_xor_sync(0xffffffffu, local[1], (int)o, 32);
                local[2] += __shfl_xor_sync(0xffffffffu, local[2], (int)o, 32);
            }
            #pragma unroll
            for (unsigned j = 0; j < 3u; ++j) {
                float sc = local[j] * scale;
                if (sc > m[j]) {
                    const float r = __expf(m[j] - sc);
                    l[j] *= r;
                    for (unsigned i = 0; i < per_lane; ++i) {
                        acc[j][i] *= r;
                    }
                    m[j] = sc;
                }
                const float pr = __expf(sc - m[j]);
                l[j] += pr;
                for (unsigned i = 0; i < per_lane; ++i) {
                    const unsigned d = lane + i * 32u;
                    acc[j][i] += pr * __ldcs(vt + d);
                }
            }
        }
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            float *dst = scratch + ((static_cast<size_t>(blockIdx.y) * (KV * 3u) +
                                     (kvh * 3u + j)) * stride);
            dst[0] = m[j];
            dst[1] = l[j];
            for (unsigned i = 0; i < per_lane; ++i) {
                dst[2u + lane + i * 32u] = acc[j][i];
            }
        }
    }
}

__global__ void k_attn_merge(float *out, const float *scratch, unsigned KV, unsigned D,
                                   unsigned splits, unsigned stride) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned h = blockIdx.x * (blockDim.x >> 5) + warp;
    if (h >= KV * 3u) {
        return;
    }
    const unsigned per_lane = D >> 5;
    float acc[8];
    for (unsigned i = 0; i < per_lane; ++i) {
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (unsigned sp = 0; sp < splits; ++sp) {
        const float *p = scratch + ((static_cast<size_t>(sp) * (KV * 3u) + h) * stride);
        const float m2 = p[0];
        const float l2 = p[1];
        if (l2 <= 0.0f) {
            continue; // empty split (all pages unmapped)
        }
        const float new_m = fmaxf(m, m2);
        const float s_old = __expf(m - new_m);
        const float s_new = __expf(m2 - new_m);
        l = l * s_old + l2 * s_new;
        for (unsigned i = 0; i < per_lane; ++i) {
            const unsigned j = lane + i * 32u;
            acc[i] = acc[i] * s_old + p[2u + j] * s_new;
        }
        m = new_m;
    }
    const float inv = 1.0f / l;
    float *oh = out + static_cast<size_t>(h) * D;
    for (unsigned i = 0; i < per_lane; ++i) {
        const unsigned j = lane + i * 32u;
        oh[j] = acc[i] * inv;
    }
}

// Batch version: the state tile stays in shared memory for the entire token
// batch, so the state is loaded once and stored once per launch instead of once
// per token (that round-trip was the dominant cost of the single-token kernel).
__global__ void k_lin_attn_multi(float *out, const float *q, const float *k,
                                 const float *v, float *state, unsigned KV,
                                 unsigned D, unsigned Hq3, unsigned tokens, float decay) {
    extern __shared__ float smem[];
    const unsigned kvh = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    if (kvh >= KV) {
        return;
    }
    const unsigned per_lane = D >> 5;
    float *st = state + static_cast<size_t>(kvh) * D * D;

    for (unsigned idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
        smem[idx] = st[idx];
    }
    __syncthreads();

    const size_t qstride = static_cast<size_t>(Hq3) * D;
    const size_t kstride = static_cast<size_t>(KV) * D;
    for (unsigned t = 0; t < tokens; ++t) {
        const float *kh = k + t * kstride + static_cast<size_t>(kvh) * D;
        const float *vh = v + t * kstride + static_cast<size_t>(kvh) * D;

        for (unsigned idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
            const unsigned r = idx / D;
            const unsigned c = idx - r * D;
            smem[idx] = smem[idx] * decay + kh[c] * vh[r];
        }
        __syncthreads();

        for (unsigned j = 0; j < 3u; ++j) {
            const unsigned h = kvh * 3u + j;
            if (h >= Hq3) {
                continue;
            }
            const float *qh = q + t * qstride + static_cast<size_t>(h) * D;
            float *oh = out + t * qstride + static_cast<size_t>(h) * D;
            // Readout: each lane owns 4 output columns and walks the D state rows.
            // A warp-split would need a cross-warp reduction per column, and at
            // this size the extra __syncthreads costs more than the parallel win.
            for (unsigned i = 0; i < per_lane; ++i) {
                const unsigned c = lane + i * 32u;
                float acc = 0.0f;
                for (unsigned r = 0; r < D; ++r) {
                    acc += smem[static_cast<size_t>(r) * D + c] * qh[r];
                }
                oh[c] = acc;
            }
        }
        __syncthreads();
    }

    for (unsigned idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
        st[idx] = smem[idx];
    }
}

// ---- FA-style tiled attention for the 4 global layers (sm_75) -------------------
// Real FlashAttention structure: K/V tiles are staged in shared memory and
// reused by all 3 query heads of the kv head, so each K/V byte is fetched from
// global exactly once per block (the streaming kernels re-read per head).
// Turing has no cp.async, so tiles are loaded with __ldcs into smem double
// buffers; the online-softmax state (m, l, acc[D]) stays in registers.
//
// Grid: (kv_heads, splits). Each block: 8 warps = 8 rows of the tile.
// Tile: T tokens x D dims. T is sized so 2 buffers fit in 48 KiB smem:
//   2 * T * D * 4B <= 48 KiB -> T = 48 at D=128.
__global__ void k_attn_fa_tile(float *scratch, const float *q, const float *K,
                               const float *V, unsigned KV, unsigned D, unsigned S,
                               unsigned start, unsigned chunk, unsigned stride) {
    extern __shared__ float smem[]; // [2][T][D] K then V interleaved per buffer
    const unsigned T = 48u;
    const unsigned kvh = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned warps = blockDim.x >> 5;
    const unsigned per_lane = D >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const unsigned begin = start + blockIdx.y * chunk;
    const unsigned end = begin + chunk < S ? begin + chunk : S;

    float *buf0 = smem;
    float *buf1 = smem + static_cast<size_t>(T)*D;
    float *cur = buf0;
    float *nxt = buf1;

    float acc[3][8];
    float m[3];
    float l[3];
    #pragma unroll
    for (unsigned j = 0; j < 3u; ++j) {
        m[j] = -INFINITY;
        l[j] = 0.0f;
        for (unsigned i = 0; i < per_lane; ++i) {
            acc[j][i] = 0.0f;
        }
    }
    float qr[3][8];
    #pragma unroll
    for (unsigned j = 0; j < 3u; ++j) {
        for (unsigned i = 0; i < per_lane; ++i) {
            qr[j][i] = q[(size_t)(kvh * 3u + j) * D + lane + i * 32u];
        }
    }

    const float *kb = K + static_cast<size_t>(kvh) * S * D;
    const float *vb = V + static_cast<size_t>(kvh) * S * D;

    for (unsigned t0 = begin; t0 < end; t0 += T) {
        const unsigned tcnt = (t0 + T < end) ? T : (end - t0);
        // stage the K tile (all threads cooperate; coalesced rows)
        for (unsigned idx = threadIdx.x; idx < tcnt * D; idx += blockDim.x) {
            const unsigned tt = idx / D;
            const unsigned dd = idx - tt * D;
            cur[static_cast<size_t>(tt) * D + dd] = __ldcs(kb + (size_t)(t0 + tt) * D + dd);
        }
        __syncthreads();
        // scores for this tile: each warp handles T/warps tokens
        const unsigned tok_per_warp = (tcnt + warps - 1u) / warps;
        const unsigned tb = warp * tok_per_warp;
        const unsigned te = (tb + tok_per_warp < tcnt) ? tb + tok_per_warp : tcnt;
        for (unsigned tt = tb; tt < te; ++tt) {
            const float *kt = cur + static_cast<size_t>(tt) * D;
            float local[3];
            local[0] = 0.0f;
            local[1] = 0.0f;
            local[2] = 0.0f;
            for (unsigned i = 0; i < per_lane; ++i) {
                const unsigned d = lane + i * 32u;
                const float kvv = kt[d];
                local[0] += qr[0][i] * kvv;
                local[1] += qr[1][i] * kvv;
                local[2] += qr[2][i] * kvv;
            }
            #pragma unroll
            for (unsigned o = 16; o > 0; o >>= 1) {
                local[0] += __shfl_xor_sync(0xffffffffu, local[0], (int)o, 32);
                local[1] += __shfl_xor_sync(0xffffffffu, local[1], (int)o, 32);
                local[2] += __shfl_xor_sync(0xffffffffu, local[2], (int)o, 32);
            }
            #pragma unroll
            for (unsigned j = 0; j < 3u; ++j) {
                const float sc = local[j] * scale;
                if (sc > m[j]) {
                    const float r = __expf(m[j] - sc);
                    l[j] *= r;
                    for (unsigned i = 0; i < per_lane; ++i) {
                        acc[j][i] *= r;
                    }
                    m[j] = sc;
                }
                const float pr = __expf(sc - m[j]);
                l[j] += pr;
                // V row for this token comes from global (streamed once per block)
                const float *vt = vb + static_cast<size_t>(t0 + tt) * D;
                for (unsigned i = 0; i < per_lane; ++i) {
                    const unsigned d = lane + i * 32u;
                    acc[j][i] += pr * __ldcs(vt + d);
                }
            }
        }
        __syncthreads();
        // swap buffers (double buffering: next K tile loads while we compute)
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    // Each warp holds a partial online-softmax state over its token range, and
    // acc[] is per-lane (each lane owns columns lane, lane+32, ...). Write every
    // warp's partial to its own scratch slot — lane-parallel, no cross-warp
    // reduction needed in this kernel — and let k_attn_merge fold the 8x more
    // slots (total = splits * warps_per_block).
    const unsigned wpb = blockDim.x >> 5;
    #pragma unroll
    for (unsigned j = 0; j < 3u; ++j) {
        const size_t slot = (static_cast<size_t>(blockIdx.y) * wpb + warp) * (KV * 3u) +
                            (kvh * 3u + j);
        float *dst = scratch + slot * stride;
        dst[0] = m[j];
        dst[1] = l[j];
        for (unsigned i = 0; i < per_lane; ++i) {
            dst[2u + lane + i * 32u] = acc[j][i];
        }
    }
}

// ---- Linear attention (20/24 layers of Inkling-2-Mini) -------------------------
// Official config: 24 q heads / 8 kv heads, head_dim=128, d_rel=16, rel_extent=1024,
// sconv_kernel_size=4. This is a recurrent-style linear attention: per kv head a
// [D x D] state matrix S evolves as S = S * decay + k_t (v_t)^T, and the query
// reads out S q. State is O(1) per token — that is why the model fits 1M context
// without an O(S) KV cache on 20 of its 24 layers.
//
// Decode kernel: one warp per kv head. The 128x128 state update is split so each
// lane owns 4 state columns in registers; k/v/q rows are coalesced reads.
// The state lives in a persistent device buffer (fp32; 8 heads x 128 x 128 x 4B
// = 512 KiB per layer, 10 MiB for all 20 layers).
// State resident in shared memory: the global-memory version spent ~259 us per
// token on uncoalesced strided access to the 128x128 state, ~8000x the ALU
// cost. One block per kv head: 8 blocks at KV=8. The whole block cooperates on
// the rank-1 update and the three readouts; the state persists in global memory
// between calls (copy in/out per token is 128 KiB per head, still far cheaper
// than the strided traffic it replaces).
//
// Update phase: S[r][c] = S[r][c]*decay + k[c]*v[r]. Thread (r,c) owns one
// element, so the update is fully parallel across the block (256 threads =
// two D-rows at a time, 64 iterations). Readout phase: each warp reduces over r.
__global__ void k_lin_attn_decode(float *out, const float *q, const float *k,
                                  const float *v, float *state, unsigned KV,
                                  unsigned D, unsigned Hq3, float decay) {
    extern __shared__ float smem[]; // [D][D] state tile for this kv head
    const unsigned kvh = blockIdx.x;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    if (kvh >= KV) {
        return;
    }
    const unsigned per_lane = D >> 5;
    float *st = state + static_cast<size_t>(kvh) * D * D;
    const float *kh = k + static_cast<size_t>(kvh) * D;
    const float *vh = v + static_cast<size_t>(kvh) * D;

    // load state: coalesced rows, all 256 threads
    for (unsigned idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
        smem[idx] = st[idx];
    }
    __syncthreads();

    // rank-1 update: element (r, c) lives at smem[r*D + c]
    for (unsigned idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
        const unsigned r = idx / D;
        const unsigned c = idx - r * D;
        smem[idx] = smem[idx] * decay + kh[c] * vh[r];
    }
    __syncthreads();

    // readout for the 3 query heads sharing this kv head: o[c] = sum_r S[r][c] q[r]
    for (unsigned j = 0; j < 3u; ++j) {
        const unsigned h = kvh * 3u + j;
        if (h >= Hq3) {
            continue;
        }
        const float *qh = q + static_cast<size_t>(h) * D;
        float *oh = out + static_cast<size_t>(h) * D;
        // each lane owns 4 output columns (c = lane + i*32); the dot runs over
        // the state rows in shared memory (bank-conflict-free: consecutive
        // lanes read consecutive columns of the same row).
        for (unsigned i = 0; i < per_lane; ++i) {
            const unsigned c = lane + i * 32u;
            float acc = 0.0f;
            for (unsigned r = 0; r < D; ++r) {
                acc += smem[static_cast<size_t>(r) * D + c] * qh[r];
            }
            oh[c] = acc;
        }
    }
    __syncthreads();

    // write state back: coalesced
    for (unsigned idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
        st[idx] = smem[idx];
    }
}

// ---- K8V4 quantized attention (charter prerequisite for 128K) ------------------
// Capacity math: fp32 K/V at 128K with 8 kv heads / D=128 over 32 layers needs
// 32.0 GiB, which cannot fit a 16 GB T4 (weights already take ~9.5 GB). K8V4
// stores K as int8 and V as packed int4, i.e. 1.5 bytes/element/layer instead of
// 4 -> 6.0 GiB total, which does fit. Quantization is per-head symmetric with
// one fp32 scale per (kv head, block of tokens) pair.
//
// Layout (DRAFT v2, docs/model-format.md §5.2):
//   k_pool  : [kv][pages][P][D]  int8
//   v_pool  : [kv][pages][P][D/2] uint8 (two int4 nibbles/element, low first)
//   scales  : [kv][pages][2]     fp32 (k_scale, v_scale)
//   block_table: [kv][pages]     int32 logical -> physical
// V is dequantized in the epilogue rather than on the PV path: the accumulate
// stays fp32 and the nibble unpack costs one shift+mask per element.
__global__ void k_attn_k8v4_partial(float *scratch, const float *q, const signed char *kp,
                                    const unsigned char *vp, const float *pagescale,
                                    const int32_t *block_table, unsigned KV, unsigned D,
                                    unsigned P, unsigned max_pages, unsigned start, unsigned S,
                                    unsigned chunk, unsigned stride) {
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps = blockDim.x >> 5;
    const unsigned per_lane = D >> 5;
    const unsigned half_d = D >> 1;
    const float scale = rsqrtf(static_cast<float>(D));
    const unsigned begin = start + blockIdx.y * chunk;
    const unsigned end = begin + chunk < S ? begin + chunk : S;

    for (unsigned kvh = warp; kvh < KV; kvh += warps) {
        float acc[3][8];
        float m[3];
        float l[3];
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            m[j] = -INFINITY;
            l[j] = 0.0f;
            for (unsigned i = 0; i < per_lane; ++i) {
                acc[j][i] = 0.0f;
            }
        }
        float qr[3][8];
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            for (unsigned i = 0; i < per_lane; ++i) {
                qr[j][i] = q[(size_t)(kvh * 3u + j) * D + lane + i * 32u];
            }
        }
        unsigned cur_pg = ~0u;
        const signed char *cur_kp = nullptr;
        const unsigned char *cur_vp = nullptr;
        float kscale = 1.0f;
        float vscale = 1.0f;
        for (unsigned t = begin; t < end; ++t) {
            const unsigned pg = t / P;
            const unsigned off = t - pg * P;
            if (pg != cur_pg) {
                cur_pg = pg;
                const int32_t phys = block_table[static_cast<size_t>(kvh) * max_pages + pg];
                if (phys < 0) {
                    cur_kp = nullptr;
                } else {
                    const size_t koff = (static_cast<size_t>(kvh) * max_pages +
                                         static_cast<size_t>(phys)) * P * D;
                    cur_kp = kp + koff;
                    cur_vp = vp + koff / 2u;
                    const float *ps = pagescale + (static_cast<size_t>(kvh) * max_pages +
                                                    static_cast<size_t>(phys)) * 2u;
                    kscale = ps[0];
                    vscale = ps[1];
                }
            }
            if (cur_kp == nullptr) {
                continue;
            }
            const signed char *kt = cur_kp + static_cast<size_t>(off) * D;
            const unsigned char *vt = cur_vp + static_cast<size_t>(off) * half_d;
            float local[3];
            local[0] = 0.0f;
            local[1] = 0.0f;
            local[2] = 0.0f;
            // QK^T on int8 keys: dequantize by kscale in the score epilogue so
            // the inner loop stays a plain integer->float FMA.
            for (unsigned i = 0; i < per_lane; ++i) {
                const unsigned d = lane + i * 32u;
                const float kv = static_cast<float>(__ldcs(kt + d));
                local[0] += qr[0][i] * kv;
                local[1] += qr[1][i] * kv;
                local[2] += qr[2][i] * kv;
            }
            #pragma unroll
            for (unsigned o = 16; o > 0; o >>= 1) {
                local[0] += __shfl_xor_sync(0xffffffffu, local[0], (int)o, 32);
                local[1] += __shfl_xor_sync(0xffffffffu, local[1], (int)o, 32);
                local[2] += __shfl_xor_sync(0xffffffffu, local[2], (int)o, 32);
            }
            #pragma unroll
            for (unsigned j = 0; j < 3u; ++j) {
                float sc = local[j] * scale * kscale;
                if (sc > m[j]) {
                    const float r = __expf(m[j] - sc);
                    l[j] *= r;
                    for (unsigned i = 0; i < per_lane; ++i) {
                        acc[j][i] *= r;
                    }
                    m[j] = sc;
                }
                const float pr = __expf(sc - m[j]);
                l[j] += pr;
                for (unsigned i = 0; i < per_lane; ++i) {
                    // nibble unpack: element d lives in byte d/2, low nibble first
                    const unsigned d = lane + i * 32u;
                    const unsigned b = __ldcs(vt + (d >> 1));
                    const int nib = (d & 1u) ? (int)(b >> 4) : (int)(b & 0x0Fu);
                    // 4-bit two's complement in [-8, 7]
                    const float vv = static_cast<float>(nib >= 8 ? nib - 16 : nib);
                    acc[j][i] += pr * vv;
                }
            }
        }
        // one dequant for the whole V accumulation instead of per-token
        #pragma unroll
        for (unsigned j = 0; j < 3u; ++j) {
            float *dst = scratch + ((static_cast<size_t>(blockIdx.y) * (KV * 3u) +
                                     (kvh * 3u + j)) * stride);
            dst[0] = m[j];
            dst[1] = l[j];
            for (unsigned i = 0; i < per_lane; ++i) {
                dst[2u + lane + i * 32u] = acc[j][i] * vscale;
            }
        }
    }
}

// ---- fp32 fused-MoE kernels: router softmax (single thread) + one block per
// active expert with a single worker thread performing the oracle-serial
// FFN (act[] lives in dynamic shared memory). Weighted accumulation into a
// device scratch, copied back over the hidden buffer (no read/write hazard).
__global__ void k_moe_router_fp32(float *wts, const float *logits, const unsigned *ids,
                                  unsigned top_k) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    // official route_top8 (model.py): the routing weight is the raw
    // sigmoid score of the selected expert, normalized over the top-k set
    // (NOT a softmax over logits — sigmoid keeps linear proportion).
    float sum = 0.0f;
    for (unsigned k = 0; k < top_k; ++k) {
        const float l = logits[ids[k]];
        wts[k] = 1.0f / (1.0f + __expf(-l));
        sum += wts[k];
    }
    // official route_top8 scales the normalized weights by route_scale (8.0)
    const float inv = 8.0f / (sum + 1e-20f);
    for (unsigned k = 0; k < top_k; ++k) {
        wts[k] *= inv;
    }
}

// Expert-sorted dispatch, full-card occupancy. Grid = (rows_per_expert, top_k):
// every warp owns one row of the gate/up/down matrices and splits it across
// its 32 lanes, so a warp's global read is a single coalesced 128 B transaction
// (the old code had one thread walking H with a 2 KiB stride per lane).
// gate/up epilogue writes act[] to global scratch (it must be visible to the
// down pass across blocks); the down rows are then reduced with router weights.
__global__ void k_moe_gateup(const float *hidden, const float *e, float *act,
                             unsigned H, unsigned I) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps_per_block = blockDim.x >> 5;
    const unsigned row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= I) {
        return;
    }
    const float *wg = e; // one launch per expert: buffer already offset
    const float *grow = wg + static_cast<size_t>(row) * H;
    const float *urow = grow + static_cast<size_t>(H) * I;

    float g = 0.0f;
    float u = 0.0f;
    for (unsigned t = lane; t < H; t += 32u) {
        const float hv = hidden[t];
        g += grow[t] * hv;
        u += urow[t] * hv;
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, (int)off, 32);
        u += __shfl_xor_sync(0xffffffffu, u, (int)off, 32);
    }
    if (lane == 0u) {
        act[row] = (g / (1.0f + __expf(-g))) * u; // silu(g) * u (A3 fp32 tolerance)
    }
}

__global__ void k_moe_down(const float *act, const float *e, float *scratch,
                           unsigned H, unsigned I) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps_per_block = blockDim.x >> 5;
    const unsigned row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= H) {
        return;
    }
    float *dst = scratch; // per-expert slot, already offset by the caller
    const float *drow = e + (2u * static_cast<size_t>(H) * I) + static_cast<size_t>(row) * I;
    const float *a = act;
    float acc = 0.0f;
    for (unsigned i = lane; i < I; i += 32u) {
        acc += drow[i] * a[i];
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, (int)off, 32);
    }
    if (lane == 0u) {
        dst[row] = acc;
    }
}

// Batched over experts: blockIdx.y = expert slot. Weights come through a
// device pointer array (one payload pointer per active expert); activations
// and scratch are indexed by the same slot. One launch covers all experts.
__global__ void k_moe_gateup_batched(const float *hidden, const float *const *eptrs,
                                     float *act, unsigned H, unsigned I) {
    const unsigned k_idx = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps_per_block = blockDim.x >> 5;
    const unsigned row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= I) {
        return;
    }
    const float *e = eptrs[k_idx];
    const float *grow = e + static_cast<size_t>(row) * H;
    const float *urow = grow + static_cast<size_t>(H) * I;
    float g = 0.0f;
    float u = 0.0f;
    for (unsigned t = lane; t < H; t += 32u) {
        const float hv = hidden[t];
        g += grow[t] * hv;
        u += urow[t] * hv;
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, (int)off, 32);
        u += __shfl_xor_sync(0xffffffffu, u, (int)off, 32);
    }
    if (lane == 0u) {
        act[static_cast<size_t>(k_idx) * I + row] = (g / (1.0f + __expf(-g))) * u;
    }
}

__global__ void k_moe_down_batched(const float *act, const float *const *eptrs,
                                  float *scratch, unsigned top_k, unsigned H, unsigned I) {
    const unsigned k_idx = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps_per_block = blockDim.x >> 5;
    const unsigned row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= H) {
        return;
    }
    const float *e = eptrs[k_idx];
    const float *drow = e + (2u * static_cast<size_t>(H) * I) + static_cast<size_t>(row) * I;
    const float *a = act + static_cast<size_t>(k_idx) * I;
    float acc = 0.0f;
    for (unsigned i = lane; i < I; i += 32u) {
        acc += drow[i] * a[i];
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, (int)off, 32);
    }
    if (lane == 0u) {
        scratch[static_cast<size_t>(k_idx) * H + row] = acc;
    }
}

// int8 variants: weights arrive as int8 codes + per-row fp32 scales. The dot
// stays fp32 (int8 x fp32 products are exact), and the row scale is applied in
// the epilogue, matching the quantized-semantics oracle exactly.
__global__ void k_moe_gateup_i8(const float *hidden, const float *const *eptrs,
                                float *act, unsigned H, unsigned I) {
    const unsigned k_idx = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps_per_block = blockDim.x >> 5;
    const unsigned row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= I) {
        return;
    }
    const auto *e = reinterpret_cast<const touka_pack_moe_hdr *>(eptrs[k_idx]);
    const auto *codes_g = reinterpret_cast<const signed char *>(eptrs[k_idx]) + e->gate_off;
    const auto *codes_u = reinterpret_cast<const signed char *>(eptrs[k_idx]) + e->up_off;
    const auto *sg = reinterpret_cast<const float *>(
        reinterpret_cast<const unsigned char *>(eptrs[k_idx]) + e->gate_scale);
    const auto *su = reinterpret_cast<const float *>(
        reinterpret_cast<const unsigned char *>(eptrs[k_idx]) + e->up_scale);
    const signed char *grow = codes_g + static_cast<size_t>(row) * H;
    const signed char *urow = codes_u + static_cast<size_t>(row) * H;

    float g = 0.0f;
    float u = 0.0f;
    for (unsigned t = lane; t < H; t += 32u) {
        const float hv = hidden[t];
        g += static_cast<float>(grow[t]) * hv;
        u += static_cast<float>(urow[t]) * hv;
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, (int)off, 32);
        u += __shfl_xor_sync(0xffffffffu, u, (int)off, 32);
    }
    if (lane == 0u) {
        g *= sg[row];
        u *= su[row];
        // official softcapped SwiGLU (model.py: softcapped_swiglu):
        //   softcap(x,c) = tanh(x/c) * c, gate_cap 4.0, up_cap 25.0;
        // the sigmoid uses the RAW (uncapped) gate.
        const float gc = tanhf(g / 4.0f) * 4.0f;
        const float uc = tanhf(u / 25.0f) * 25.0f;
        act[static_cast<size_t>(k_idx) * I + row] = (gc / (1.0f + __expf(-g))) * uc;
    }
}

__global__ void k_moe_down_i8(const float *act, const float *const *eptrs, float *scratch,
                              unsigned top_k, unsigned H, unsigned I) {
    const unsigned k_idx = blockIdx.y;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warps_per_block = blockDim.x >> 5;
    const unsigned row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= H) {
        return;
    }
    const auto *e = reinterpret_cast<const touka_pack_moe_hdr *>(eptrs[k_idx]);
    const auto *codes = reinterpret_cast<const signed char *>(eptrs[k_idx]) + e->down_off;
    const auto *sd = reinterpret_cast<const float *>(
        reinterpret_cast<const unsigned char *>(eptrs[k_idx]) + e->down_scale);
    const signed char *drow = codes + static_cast<size_t>(row) * I;
    const float *a = act + static_cast<size_t>(k_idx) * I;
    float acc = 0.0f;
    for (unsigned i = lane; i < I; i += 32u) {
        acc += static_cast<float>(drow[i]) * a[i];
    }
    #pragma unroll
    for (unsigned off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, (int)off, 32);
    }
    if (lane == 0u) {
        scratch[static_cast<size_t>(k_idx) * H + row] = acc * sd[row];
    }
}

__global__ void k_moe_reduce_fp32(float *hidden, const float *scratch, const float *wts,
                                  unsigned top_k, unsigned H) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned j = tid; j < H; j += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (unsigned k = 0; k < top_k; ++k) {
            acc += wts[k] * scratch[static_cast<size_t>(k) * H + j];
        }
        // official: h = h + moe(norm(h)) — the reduced MoE output is ADDED to
        // the residual stream. Overwriting discarded the whole token state.
        hidden[j] += acc;
    }
}

// Persistent device scratch for the MoE oracle path (grown as needed).
float *g_moe_scratch = nullptr;
size_t g_moe_scratch_cap = 0; // floats (top_k * H)
float *g_moe_act = nullptr;   // top_k * I activation scratch
size_t g_moe_act_cap = 0;
const float **g_moe_ptrs_dev = nullptr; // expert payload pointers (device)
size_t g_moe_ptrs_cap = 0;
unsigned *g_ids_dev = nullptr;
size_t g_ids_cap = 0;
float *g_wts_dev = nullptr;
size_t g_wts_cap = 0;

touka_status_t moe_ensure_scratch(size_t H, size_t I, size_t top_k) {
    size_t slots = 0;
    if (touka_mul_ovf(H, top_k, &slots)) {
        set_err("moe scratch geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    if (g_moe_scratch_cap < slots) {
        if (g_moe_scratch != nullptr) {
            (void)cudaFree(g_moe_scratch);
            g_moe_scratch = nullptr;
            g_moe_scratch_cap = 0;
        }
        const cudaError_t e = cudaMalloc(&g_moe_scratch, slots * sizeof(float));
        if (e != cudaSuccess) {
            return cuda_err("moe scratch cudaMalloc", e);
        }
        g_moe_scratch_cap = slots;
    }
    size_t act_slots = 0;
    if (touka_mul_ovf(I, top_k, &act_slots)) {
        set_err("moe act geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    if (g_moe_act_cap < act_slots) {
        if (g_moe_act != nullptr) {
            (void)cudaFree(g_moe_act);
            g_moe_act = nullptr;
            g_moe_act_cap = 0;
        }
        const cudaError_t e = cudaMalloc(&g_moe_act, act_slots * sizeof(float));
        if (e != cudaSuccess) {
            return cuda_err("moe act cudaMalloc", e);
        }
        g_moe_act_cap = act_slots;
    }
    if (g_ids_cap < top_k) {
        if (g_ids_dev != nullptr) {
            (void)cudaFree(g_ids_dev);
            g_ids_dev = nullptr;
            g_ids_cap = 0;
        }
        const cudaError_t e = cudaMalloc(&g_ids_dev, top_k * sizeof(unsigned));
        if (e != cudaSuccess) {
            return cuda_err("moe ids cudaMalloc", e);
        }
        g_ids_cap = top_k;
    }
    if (g_wts_cap < top_k) {
        if (g_wts_dev != nullptr) {
            (void)cudaFree(g_wts_dev);
            g_wts_dev = nullptr;
            g_wts_cap = 0;
        }
        const cudaError_t e = cudaMalloc(&g_wts_dev, top_k * sizeof(float));
        if (e != cudaSuccess) {
            return cuda_err("moe wts cudaMalloc", e);
        }
        g_wts_cap = top_k;
    }
    return TOUKA_OK;
}

// Persistent int8 staging for the prefill path (grown as needed). int8 weights
// and per-token activation scales are derived on device, so the packed payload
// never has to round-trip through the host.
signed char *g_prefill_w8 = nullptr;
size_t g_prefill_w8_cap = 0;
signed char *g_prefill_x8 = nullptr;
size_t g_prefill_x8_cap = 0;
float *g_prefill_wscale = nullptr;
size_t g_prefill_wscale_cap = 0;
float *g_prefill_xscale = nullptr;
size_t g_prefill_xscale_cap = 0;

// Per-stream scratch for split-K attention (grown as needed). One slot per
// stream so concurrent streams never clobber each other's partial states.
float *g_attn_scratch[TOUKA_CUDA_MAX_STREAMS] = {};
size_t g_attn_scratch_cap[TOUKA_CUDA_MAX_STREAMS] = {};

// Split-K tiling. The grid is (1, splits) with one block per split, so the
// split count *is* the achieved occupancy: too few splits leaves most SMs idle
// (the slide case used to run 2 blocks on a 40-SM part). Aim to fill every SM,
// but never cut a chunk below ATTN_MIN_SPLIT_TOKENS so per-split work stays
// worth a block.
static constexpr unsigned ATTN_MIN_SPLIT_TOKENS = 128u;
static constexpr unsigned ATTN_MAX_SPLITS = 512u;

// Split count for split-K attention.
//
// The grid is (1, splits): one block per split, 8 warps each. Two regimes:
//   * short span  -> fill the SMs (the slide case used to run 2 blocks on 40).
//   * long span   -> stay at ~1 block per SM; more splits only shrink each
//     chunk (less coalesced streaming) and add partial-state traffic, which
//     cost 30% on the 128K paged path when the split count was doubled.
// A split never gets fewer than ATTN_MIN_SPLIT_TOKENS tokens.
unsigned attn_split_count(unsigned span) {
    if (span == 0u) {
        return 1u;
    }
    const unsigned sm = g_sm_count != 0u ? g_sm_count : 40u;
    const unsigned max_by_min_chunk = (span + ATTN_MIN_SPLIT_TOKENS - 1u) /
                                      ATTN_MIN_SPLIT_TOKENS;
    // Target: one block per SM, and never fewer splits than SMs when the span
    // allows a reasonable chunk.
    unsigned splits = sm;
    if (splits > max_by_min_chunk) {
        splits = max_by_min_chunk;
    }
    if (splits > ATTN_MAX_SPLITS) {
        splits = ATTN_MAX_SPLITS;
    }
    return splits == 0u ? 1u : splits;
}

touka_status_t attn_ensure_scratch(uint32_t stream_id, size_t need_floats) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("attn scratch: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (g_attn_scratch_cap[stream_id] >= need_floats) {
        return TOUKA_OK;
    }
    if (g_attn_scratch[stream_id] != nullptr) {
        (void)cudaFree(g_attn_scratch[stream_id]);
        g_attn_scratch[stream_id] = nullptr;
        g_attn_scratch_cap[stream_id] = 0;
    }
    const cudaError_t e = cudaMalloc(&g_attn_scratch[stream_id], need_floats * sizeof(float));
    if (e != cudaSuccess) {
        return cuda_err("attn scratch cudaMalloc", e);
    }
    g_attn_scratch_cap[stream_id] = need_floats;
    return TOUKA_OK;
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
        if (prop.multiProcessorCount > 0) {
            g_sm_count = prop.multiProcessorCount;
        }
        set_err("%s initialized (sm_%u%u, %u SM)", prop.name, prop.major, prop.minor, g_sm_count);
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
    (void)cudaFree(g_moe_scratch);
    g_moe_scratch = nullptr;
    g_moe_scratch_cap = 0;
    (void)cudaFree(g_moe_act);
    g_moe_act = nullptr;
    g_moe_act_cap = 0;
    (void)cudaFree(g_moe_ptrs_dev);
    g_moe_ptrs_dev = nullptr;
    g_moe_ptrs_cap = 0;
    (void)cudaFree(g_ids_dev);
    g_ids_dev = nullptr;
    g_ids_cap = 0;
    (void)cudaFree(g_wts_dev);
    g_wts_dev = nullptr;
    g_wts_cap = 0;
    for (uint32_t i = 0; i < TOUKA_CUDA_MAX_STREAMS; i++) {
        (void)cudaFree(g_attn_scratch[i]);
        g_attn_scratch[i] = nullptr;
        g_attn_scratch_cap[i] = 0;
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
    touka_status_t st = buf_check(out, 0, static_cast<size_t>(M) * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x, 0, static_cast<size_t>(K) * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    // w_packed is either a legacy fp32 matrix or a packed int8 payload (which is
    // smaller), so validate against the buffer's actual size and let the packed
    // header / fp32 path decide what is really needed.
    const size_t w_f32_bytes = static_cast<size_t>(M) * K * sizeof(float);
    st = buf_check(w_packed, 0, 1u); // handle validity only
    if (st != TOUKA_OK) {
        return st;
    }
    const size_t w_bytes = buf_size(w_packed);
    // ---- packed int8 weights: DP4A decode GEMV (T1-2) -----------------------
    // The decode path is memory bound, so the moved bytes decide the speed: int8
    // weights are 4x smaller than fp32 and __dp4a does the dot natively. The
    // packed payload already lives in device memory, so the kernel reads it in
    // place (the earlier version also copied it device-to-device every call).
    // K must be a multiple of 16 for the int4-word loop; otherwise fall back.
    const void *wp = buf_payload(w_packed);
    touka_pack_hdr ph{};
    if (pack_hdr_read_dev(wp, w_bytes, &ph) && ph.M == M && ph.K == K && (K & 15u) == 0u) {
        if (g_prefill_x8_cap < K) {
            (void)cudaFree(g_prefill_x8);
            g_prefill_x8 = nullptr;
            g_prefill_x8_cap = 0;
            const cudaError_t me = cudaMalloc(&g_prefill_x8, K);
            if (me != cudaSuccess) {
                return cuda_err("gemv x8 cudaMalloc", me);
            }
            g_prefill_x8_cap = K;
        }
        if (g_prefill_xscale_cap < 1u) {
            (void)cudaFree(g_prefill_xscale);
            g_prefill_xscale = nullptr;
            g_prefill_xscale_cap = 0;
            const cudaError_t me = cudaMalloc(&g_prefill_xscale, sizeof(float));
            if (me != cudaSuccess) {
                return cuda_err("gemv xscale cudaMalloc", me);
            }
            g_prefill_xscale_cap = 1u;
        }
        const unsigned warps = 1u;
        k_quant_rows_int8<<<1, warps * 32u, warps * sizeof(float), g_streams[stream_id]>>>(
            reinterpret_cast<const float *>(buf_payload(x)), g_prefill_x8, g_prefill_xscale, 1u,
            K);
        const auto *wbase = static_cast<const unsigned char *>(wp);
        k_gemv_int8_dp4a<<<dim3((M + 7u) / 8u), dim3(32, 8), 0, g_streams[stream_id]>>>(
            reinterpret_cast<const signed char *>(wbase + ph.data_off), g_prefill_x8,
            reinterpret_cast<float *>(buf_payload(out)), M, K);
        k_apply_rowscale<<<dim3((M + 255u) / 256u), 256, 0, g_streams[stream_id]>>>(
            reinterpret_cast<float *>(buf_payload(out)),
            reinterpret_cast<const float *>(wbase + ph.scale_off), g_prefill_xscale, M);
        const cudaError_t ierr = cudaGetLastError();
        return ierr == cudaSuccess ? TOUKA_OK : cuda_err("trellis_gemv int8 path", ierr);
    }

    if (w_bytes < w_f32_bytes) {
        set_err("gemv: w_packed holds %zu bytes, fp32 path needs %zu", w_bytes, w_f32_bytes);
        return TOUKA_ERR_RANGE;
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

__global__ void k_moe_act_gauge(float *act, const float *signs, unsigned rows,
                                unsigned I, unsigned block) {
    const unsigned blocks_per_row = I / block;
    const unsigned row = blockIdx.y / blocks_per_row;
    const unsigned blk = blockIdx.y % blocks_per_row;
    const unsigned t = threadIdx.x;
    if (row >= rows || t >= block) return;
    const unsigned b0 = row * I + blk * block;
    extern __shared__ float sm[];
    sm[t] = act[b0 + t] * signs[blk * block + t];
    __syncthreads();
    for (unsigned h = 1u; h < block; h <<= 1u) {
        const unsigned pair = t ^ h;
        if (pair > t) {
            const float a = sm[t];
            const float b = sm[pair];
            sm[t] = a + b;
            sm[pair] = a - b;
        }
        __syncthreads();
    }
    act[b0 + t] = sm[t];
}

// registered dn gauge (device signs pointer + geometry); set per layer before
// the fused MoE call.
static float *g_gauge_dn_signs = nullptr;
static unsigned g_gauge_dim = 0;
static unsigned g_gauge_block = 0;

extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_moe_dn_gauge_dev(
    const float *signs_dev, uint32_t dim, uint32_t block) {
    if (signs_dev == nullptr || dim == 0 || block == 0 || dim % block != 0) {
        return -1;
    }
    g_gauge_dn_signs = const_cast<float *>(signs_dev);
    g_gauge_dim = dim;
    g_gauge_block = block;
    return 0;
}

touka_status_t cuda_trellis_moe_fused(touka_buf_t hidden, touka_buf_t router_logits,
                                      const touka_buf_t *expert_ptrs, const uint32_t *active_ids,
                                      uint32_t top_k, uint32_t hidden_size,
                                      uint32_t intermediate_size, uint32_t layer_idx,
                                      uint32_t stream_id) {
    (void)layer_idx;
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("moe: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (top_k == 0 || hidden_size == 0 || intermediate_size == 0) {
        set_err("moe: degenerate geometry (top_k=%u H=%u I=%u)", top_k, hidden_size,
                intermediate_size);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (active_ids == nullptr || expert_ptrs == nullptr) {
        set_err("moe: null routing inputs");
        return TOUKA_ERR_INVALID_ARG;
    }
    const size_t H = hidden_size;
    const size_t I = intermediate_size;
    size_t h_bytes = 0;
    size_t e_bytes = 0;
    if (touka_mul_ovf(H, sizeof(float), &h_bytes) || touka_mul_ovf(H, I, &e_bytes) ||
        touka_mul_ovf(e_bytes, 3u * sizeof(float), &e_bytes)) {
        set_err("moe: geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(hidden, 0, h_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    for (uint32_t k = 0; k < top_k; k++) {
        st = buf_check(router_logits, static_cast<size_t>(active_ids[k]) * sizeof(float),
                       sizeof(float));
        if (st != TOUKA_OK) {
            return st; // router index out of range
        }
        // The expert buffer is either the fp32 payload (e_bytes) or a packed
        // int8 buffer carrying a 64-byte header (which is smaller). Validate
        // against whichever the buffer actually holds: a fakely-sized buffer is
        // rejected below, once the header has been read.
        st = buf_check(expert_ptrs[k], 0, TOUKA_PACK_HDR_BYTES);
        if (st != TOUKA_OK) {
            return st;
        }
    }
    st = moe_ensure_scratch(H, I, top_k);
    if (st != TOUKA_OK) {
        return st;
    }
    cudaError_t e = cudaMemcpyAsync(g_ids_dev, active_ids, top_k * sizeof(unsigned),
                                    cudaMemcpyHostToDevice, g_streams[stream_id]);
    if (e != cudaSuccess) {
        return cuda_err("moe ids H2D", e);
    }
    k_moe_router_fp32<<<1, 1, 0, g_streams[stream_id]>>>(
        g_wts_dev, reinterpret_cast<const float *>(buf_payload(router_logits)), g_ids_dev,
        top_k);
    // Expert-sorted dispatch: one grid covers every active expert; each block
    // carries 8 warps (one row per warp).
    const float *d_hidden = reinterpret_cast<const float *>(buf_payload(hidden));
    const unsigned warps_per_block = 8u;
    const unsigned rows_per_block = warps_per_block;
    const unsigned gx = (intermediate_size + rows_per_block - 1u) / rows_per_block;
    // expert_ptrs[k] is the k-th expert buffer allocated by the caller; the
    // kernel addresses one expert per grid.y slice, so launch once per expert
    // set is unnecessary — but the pointers differ, so keep one launch per
    // expert (still fully occupied) and share the act scratch layout.
    // top-8 (official config): batch all experts into two launches instead of
    // 2*top_k sequential ones. grid.y carries the expert index; the kernel
    // offsets its weight/act/scratch pointers by blockIdx.y.
    {
        // device array of expert payload pointers, staged once per call
        if (g_moe_ptrs_cap < top_k) {
            (void)cudaFree(g_moe_ptrs_dev);
            g_moe_ptrs_dev = nullptr;
            g_moe_ptrs_cap = 0;
            const cudaError_t me = cudaMalloc(&g_moe_ptrs_dev, top_k * sizeof(void *));
            if (me != cudaSuccess) {
                return cuda_err("moe ptrs cudaMalloc", me);
            }
            g_moe_ptrs_cap = top_k;
        }
        // Decide fp32 vs packed-int8 by reading each expert's 64-byte header
        // (D2H: the header lives in device memory, like touka_pack_hdr). A
        // single batched launch needs one uniform protocol, so all-or-nothing.
        bool all_i8 = top_k != 0;
        for (uint32_t k = 0; k < top_k; k++) {
            touka_pack_moe_hdr mh{};
            const touka_status_t bst = buf_check(expert_ptrs[k], 0, sizeof(mh));
            if (bst != TOUKA_OK) {
                return bst;
            }
            if (cudaMemcpy(&mh, buf_payload(expert_ptrs[k]), sizeof(mh),
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                return cuda_err("moe hdr D2H", cudaGetLastError());
            }
            if (mh.magic != TOUKA_PACK_MOE_MAGIC || mh.version != TOUKA_PACK_MOE_VERSION ||
                mh.H != hidden_size || mh.I != intermediate_size) {
                all_i8 = false;
                break;
            }
        }
        const float *h_ptrs[64];
        for (uint32_t k = 0; k < top_k && k < 64u; k++) {
            h_ptrs[k] = reinterpret_cast<const float *>(buf_payload(expert_ptrs[k]));
        }
        if (cudaMemcpyAsync(g_moe_ptrs_dev, h_ptrs, top_k * sizeof(void *),
                            cudaMemcpyHostToDevice, g_streams[stream_id]) != cudaSuccess) {
            return cuda_err("moe ptrs H2D", cudaGetLastError());
        }
        const dim3 grid(gx, top_k);
        const unsigned gxd = (hidden_size + rows_per_block - 1u) / rows_per_block;
        if (all_i8) {
            k_moe_gateup_i8<<<grid, warps_per_block * 32u, 0, g_streams[stream_id]>>>(
                d_hidden, g_moe_ptrs_dev, g_moe_act, hidden_size, intermediate_size);
            // dn-side runtime gauge (rotate_at_runtime down_in): act ↦ act·R
            if (g_gauge_dn_signs != nullptr && g_gauge_dim == intermediate_size &&
                g_gauge_block > 0 && intermediate_size % g_gauge_block == 0) {
                const unsigned bpr = intermediate_size / g_gauge_block;
                const unsigned threads = g_gauge_block;
                const size_t smem = g_gauge_block * sizeof(float);
                k_moe_act_gauge<<<dim3(1, top_k * bpr), threads, smem,
                                   g_streams[stream_id]>>>(
                    g_moe_act, g_gauge_dn_signs, top_k, intermediate_size,
                    g_gauge_block);
            }
            k_moe_down_i8<<<dim3(gxd, top_k), warps_per_block * 32u, 0, g_streams[stream_id]>>>(
                g_moe_act, g_moe_ptrs_dev, g_moe_scratch, top_k, hidden_size,
                intermediate_size);
        } else {
            k_moe_gateup_batched<<<grid, warps_per_block * 32u, 0, g_streams[stream_id]>>>(
                d_hidden, g_moe_ptrs_dev, g_moe_act, hidden_size, intermediate_size);
            k_moe_down_batched<<<dim3(gxd, top_k), warps_per_block * 32u, 0,
                                 g_streams[stream_id]>>>(
                g_moe_act, g_moe_ptrs_dev, g_moe_scratch, top_k, hidden_size,
                intermediate_size);
        }
    }
    k_moe_reduce_fp32<<<1, 256, 0, g_streams[stream_id]>>>(
        reinterpret_cast<float *>(buf_payload(hidden)), g_moe_scratch, g_wts_dev, top_k,
        hidden_size);
    e = cudaGetLastError();
    return e == cudaSuccess ? TOUKA_OK : cuda_err("moe launch", e);
}

touka_status_t cuda_prefill_gemm_idot(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x_q8,
                                      uint32_t M, uint32_t N, uint32_t K, uint32_t stream_id) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("gemm: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (M == 0 || N == 0 || K == 0) {
        set_err("gemm: degenerate dims (M=%u N=%u K=%u)", M, N, K);
        return TOUKA_ERR_INVALID_ARG;
    }
    size_t w_bytes = 0;
    size_t x_bytes = 0;
    size_t o_bytes = 0;
    if (touka_mul_ovf(static_cast<size_t>(M), K, &w_bytes) ||
        touka_mul_ovf(w_bytes, sizeof(float), &w_bytes) ||
        touka_mul_ovf(static_cast<size_t>(N), K, &x_bytes) ||
        touka_mul_ovf(x_bytes, sizeof(float), &x_bytes) ||
        touka_mul_ovf(static_cast<size_t>(N), M, &o_bytes) ||
        touka_mul_ovf(o_bytes, sizeof(float), &o_bytes)) {
        set_err("gemm: geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(out, 0, o_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x_q8, 0, x_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(w_packed, 0, 1u); // handle validity only; size checked below
    if (st != TOUKA_OK) {
        return st;
    }
    const size_t w_buf_bytes = buf_size(w_packed);




// ---- packed int8 weights: IMMA on tensor cores (T1-1) -------------------
    // The packed payload already lives in device memory, so the int8 kernel
    // reads it in place — the earlier version copied the whole weight matrix
    // with a device-to-device memcpy on every call, which doubled the traffic
    // and hid the tensor-core speedup. Only the activations need staging.
    const void *wp = buf_payload(w_packed);
    touka_pack_hdr ph{};
    // The s8 wmma path needs K a multiple of 16 (fragment ldm constraint) and
    // M/N multiples of nothing in particular (the kernel guards edges), but the
    // shared-memory tile loads assume K >= IMMA16_BK.
    if (pack_hdr_read_dev(wp, w_buf_bytes, &ph) && ph.M == M && ph.K == K &&
        (K % 16u) == 0u && K >= 32u) {
        const unsigned bm = (M + IMMA_BM - 1u) / IMMA_BM;
        const unsigned bn = (N + IMMA_BN - 1u) / IMMA_BN;
        const size_t x8_bytes = static_cast<size_t>(N) * K;
        if (g_prefill_x8_cap < x8_bytes) {
            (void)cudaFree(g_prefill_x8);
            g_prefill_x8 = nullptr;
            g_prefill_x8_cap = 0;
            const cudaError_t me = cudaMalloc(&g_prefill_x8, x8_bytes);
            if (me != cudaSuccess) {
                return cuda_err("prefill x8 cudaMalloc", me);
            }
            g_prefill_x8_cap = x8_bytes;
        }
        if (g_prefill_xscale_cap < N) {
            (void)cudaFree(g_prefill_xscale);
            g_prefill_xscale = nullptr;
            g_prefill_xscale_cap = 0;
            const cudaError_t me =
                cudaMalloc(&g_prefill_xscale, static_cast<size_t>(N) * sizeof(float));
            if (me != cudaSuccess) {
                return cuda_err("prefill xscale cudaMalloc", me);
            }
            g_prefill_xscale_cap = N;
        }
        // activations: fp32 -> int8 with one scale per token (online)
        const unsigned warps = 8u;
        k_quant_rows_int8<<<N, warps * 32u, warps * sizeof(float), g_streams[stream_id]>>>(
            reinterpret_cast<const float *>(buf_payload(x_q8)), g_prefill_x8, g_prefill_xscale,
            N, K);
        const auto *wbase = static_cast<const unsigned char *>(wp);
        // The 64-col tile is the right granularity on sm_75: a 16-col variant
        // measured 2.2x SLOWER (4296 us vs 1961 us at M=1024/N=512/K=4096),
        // because each warp then performs only one mma per K-tile instead of
        // two and the block count doubles the __syncthreads overhead.
        k_gemm_imma_int8<<<dim3(bm, bn), 256, 0, g_streams[stream_id]>>>(
            reinterpret_cast<const signed char *>(wbase + ph.data_off), g_prefill_x8,
            reinterpret_cast<float *>(buf_payload(out)), M, N, K,
            reinterpret_cast<const float *>(wbase + ph.scale_off));
        // fold the per-token activation scale into out[n*M + m]
        k_scale_cols_fp32<<<N, 256, 0, g_streams[stream_id]>>>(
            reinterpret_cast<float *>(buf_payload(out)), g_prefill_xscale, M, N);
        const cudaError_t ierr = cudaGetLastError();
        return ierr == cudaSuccess ? TOUKA_OK : cuda_err("prefill int8 path", ierr);
    }

    if (w_buf_bytes < w_bytes) {
        set_err("gemm: w_packed holds %zu bytes, fp32 path needs %zu", w_buf_bytes, w_bytes);
        return TOUKA_ERR_RANGE;
    }
    const dim3 grid((M + GEMM_BM - 1u) / GEMM_BM, (N + GEMM_BN - 1u) / GEMM_BN);
    k_prefill_gemm_fp16<<<grid, 256u, 0, g_streams[stream_id]>>>(
        reinterpret_cast<float *>(buf_payload(out)),
        reinterpret_cast<const float *>(buf_payload(w_packed)),
        reinterpret_cast<const float *>(buf_payload(x_q8)), M, N, K);
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? TOUKA_OK : cuda_err("k_prefill_gemm_fp16 launch", e);
}

touka_status_t cuda_attn_k8v4_gqa3(touka_buf_t out, touka_buf_t q, touka_buf_t k_cache,
                                   touka_buf_t v_cache, uint32_t num_kv_heads, uint32_t head_dim,
                                   uint32_t seq_len, uint32_t window_size, bool is_global,
                                   uint32_t stream_id) {
    if (stream_id >= TOUKA_CUDA_MAX_STREAMS) {
        set_err("attn: stream %u exceeds cap %u", stream_id, TOUKA_CUDA_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (num_kv_heads == 0 || head_dim == 0 || seq_len == 0) {
        set_err("attn: degenerate geometry (kv=%u D=%u S=%u)", num_kv_heads, head_dim, seq_len);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (!is_global && window_size == 0) {
        set_err("attn: sliding layer requires window_size > 0");
        return TOUKA_ERR_INVALID_ARG;
    }
    size_t q_bytes = 0;
    size_t kv_bytes = 0;
    const size_t hq = static_cast<size_t>(num_kv_heads) * 3u;
    if (touka_mul_ovf(hq, head_dim, &q_bytes) ||
        touka_mul_ovf(q_bytes, sizeof(float), &q_bytes) ||
        touka_mul_ovf(static_cast<size_t>(num_kv_heads) * seq_len, head_dim, &kv_bytes) ||
        touka_mul_ovf(kv_bytes, sizeof(float), &kv_bytes)) {
        set_err("attn: geometry overflows");
        return TOUKA_ERR_RANGE;
    }
    touka_status_t st = buf_check(out, 0, q_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(q, 0, q_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(k_cache, 0, kv_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(v_cache, 0, kv_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    const unsigned hq_u = static_cast<unsigned>(hq);
    const unsigned threads = hq_u < 256u ? (hq_u != 0u ? hq_u : 1u) : 256u;
    const unsigned blocks = (hq_u + threads - 1u) / threads;
    float *d_out = reinterpret_cast<float *>(buf_payload(out));
    const float *d_q = reinterpret_cast<const float *>(buf_payload(q));
    const float *d_k = reinterpret_cast<const float *>(buf_payload(k_cache));
    const float *d_v = reinterpret_cast<const float *>(buf_payload(v_cache));
    if (head_dim % 32u == 0u && head_dim <= 256u) {
        // split-K: token range is cut into chunks handled by separate blocks,
        // partial online-softmax states are merged afterwards.
        const unsigned start = is_global ? 0u : (seq_len > window_size ? seq_len - window_size : 0u);
        const unsigned span = seq_len - start;
        const unsigned splits = attn_split_count(span);
        const size_t stride = (size_t)head_dim + 2u;
        size_t need = 0;
        if (touka_mul_ovf((size_t)splits * hq_u, stride, &need)) {
            return TOUKA_ERR_RANGE;
        }
        const touka_status_t sst = attn_ensure_scratch(stream_id, need);
        if (sst != TOUKA_OK) {
            return sst;
        }
        const unsigned chunk = (span + splits - 1u) / splits;
        k_attn_contig_partial<<<dim3(1u, splits), 256, 0, g_streams[stream_id]>>>(
            g_attn_scratch[stream_id], d_q, d_k, d_v, num_kv_heads, head_dim, seq_len, start,
            chunk, static_cast<unsigned>(stride));
        k_attn_merge<<<(hq_u + 7u) / 8u, 256, 0, g_streams[stream_id]>>>(
            d_out, g_attn_scratch[stream_id], num_kv_heads, head_dim, splits,
            static_cast<unsigned>(stride));
    } else {
        const size_t smem_bytes = static_cast<size_t>(hq) * head_dim * sizeof(float);
        k_attn_gqa3_fp32_thread<<<blocks, threads, smem_bytes, g_streams[stream_id]>>>(
            d_out, d_q, d_k, d_v, num_kv_heads, head_dim, seq_len, window_size,
            is_global ? 1 : 0);
    }
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? TOUKA_OK : cuda_err("k_attn_gqa3_fp32 launch", e);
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

// ---- layer-glue kernels (Phase 4: kill the per-layer host round-trips) ---------
// The forward loop used to do, per layer: D2H hidden -> host RMSNorm -> H2D ->
// ... -> D2H MoE output -> host residual add. On Colab's 2 vCPUs the sync
// latency alone (48 layers x ~4 syncs) was ~55 ms/token — 2.2x the GPU work.
// These three tiny kernels keep the hidden state on the device end to end.
__global__ void k_rmsnorm(float *out, const float *x, const float *w, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __shared__ float ss[1];
    float acc = 0.0f;
    for (unsigned j = threadIdx.x; j < n; j += blockDim.x) acc += x[j] * x[j];
    // block reduce (single block, n <= 4096)
    __shared__ float partial[32];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wid = threadIdx.x >> 5;
    #pragma unroll
    for (unsigned o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, 32);
    if (lane == 0) partial[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (unsigned wj = 0; wj < (blockDim.x >> 5); ++wj) t += partial[wj];
        ss[0] = rsqrtf(t / (float)n + 1e-6f);
    }
    __syncthreads();
    out[i] = x[i] * ss[0] * (w != nullptr ? w[i] : 1.0f);
}

__global__ void k_residual_add(float *acc, const float *add, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) acc[i] += add[i];
}

// top-k selection for the MoE router: one block, single warp.
// in: logits[n]; out_ids/out_w: top_k indices and softmax weights.
__global__ void k_top8(float *logits, unsigned *out_ids, float *out_w, unsigned n,
                       unsigned top_k) {
    __shared__ float smax[1];
    __shared__ float sl[1];
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (unsigned e = 0; e < n; ++e) m = fmaxf(m, logits[e]);
        smax[0] = m;
        float l = 0.0f;
        for (unsigned e = 0; e < n; ++e) l += __expf(logits[e] - m);
        sl[0] = l;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    // selection-expulsion: top_k passes, zeroing the chosen logit each time
    float sum = 0.0f;
    for (unsigned k = 0; k < top_k; ++k) {
        unsigned best = 0;
        float bv = -INFINITY;
        for (unsigned e = 0; e < n; ++e) {
            if (logits[e] > bv) { bv = logits[e]; best = e; }
        }
        out_ids[k] = best;
        out_w[k] = __expf(logits[best] - smax[0]);
        sum += out_w[k];
        logits[best] = -INFINITY; // expel for the next pass
    }
    const float inv = 1.0f / sum;
    for (unsigned k = 0; k < top_k; ++k) out_w[k] *= inv;
}

// Standalone INT8 DP4A GEMV entry (device pointers — validation/bench path).
// Layouts mirror the oracle: A is M*K int8 row-major, x is K int8, out is M floats.
// Stream 0 is used; callers stage data via the plugin's buf_alloc/h2d first.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_gemv_int8_dev(
    const signed char *dA, const signed char *dX, float *dOut, uint32_t M, uint32_t K) {
    if (dA == nullptr || dX == nullptr || dOut == nullptr || M == 0 || K == 0 || (K & 15u) != 0) {
        return -1;
    }
    const dim3 grid((M + 7) / 8);          // 8 rows per block
    const dim3 block(32, 8);               // 256 threads
    k_gemv_int8_dp4a<<<grid, block, 0, g_streams[0]>>>(dA, dX, dOut, M, K);
    const cudaError_t e = cudaGetLastError();
    return (int)e;
}

// Raw device pointer of a buffer's payload (base + 64B header). Bench/debug only.
extern "C" TOUKA_PLUGIN_EXPORT void *touka_tensor_buf_payload(void *buf) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    if (b == nullptr || b->magic != TOUKA_CUDA_BUF_MAGIC) {
        return nullptr;
    }
    return buf_payload((touka_buf_t)b);
}

// Standalone INT8 IMMA GEMM entry (validation only — the vtable ABI stays frozen;
// the real loader will call the equivalent packed-weight path once the quant
// format lands in docs/model-format.md).
// Layouts mirror the oracle: A is M*K int8 row-major, B is N*K int8 row-major,
// C is N*M float row-major. Args are HOST pointers; device staging is internal.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_gemm_int8_imma(
    const signed char *A, const signed char *B, float *out, unsigned M, unsigned N, unsigned K) {
    if (A == nullptr || B == nullptr || out == nullptr || M == 0 || N == 0 || K == 0) {
        return -1;
    }
    const size_t a_elems = (size_t)M * K;
    const size_t b_elems = (size_t)N * K;
    const size_t c_elems = (size_t)M * N;

    signed char *dA = nullptr;
    signed char *dB = nullptr;
    float *dC = nullptr;
    cudaError_t e = cudaMalloc(&dA, a_elems);
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    e = cudaMalloc(&dB, b_elems);
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    e = cudaMalloc(&dC, c_elems * sizeof(float));
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    e = cudaMemcpy(dA, A, a_elems, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    e = cudaMemcpy(dB, B, b_elems, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    {
        const dim3 grid((M + IMMA_BM - 1u) / IMMA_BM, (N + IMMA_BN - 1u) / IMMA_BN);
        // sm_75 native IMMA: mma.sync.m8n8k16.s8 with int32 accumulation, so the
        // result is exact for any int8 range (the removed fp16-convert path
        // accumulated ints in fp32 and lost exactness once K*127^2 > 2^24).
        k_gemm_imma_int8<<<grid, 256>>>(dA, dB, dC, M, N, K, nullptr);
        e = cudaDeviceSynchronize();
    }
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    e = cudaMemcpy(out, dC, c_elems * sizeof(float), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        goto cleanup_fail;
    }
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;

cleanup_fail:
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return (int)e;
}


// Standalone fused QKV projection (device pointers — validation/bench path).
// Layouts: hidden[H], weights (3*kv_heads*D rows for Q, kv_heads*D for K/V) × H,
// outputs q[3*kv_heads*D], k/v[kv_heads*D], all fp32 row-major.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_qkv_fused_dev(
    const float *dWq, const float *dWk, const float *dWv, const float *dHidden, float *dQ,
    float *dK, float *dV, uint32_t H, uint32_t D, uint32_t kv_heads, int fused) {
    if (dWq == nullptr || dWk == nullptr || dWv == nullptr || dHidden == nullptr ||
        dQ == nullptr || dK == nullptr || dV == nullptr || H == 0 || D == 0 || kv_heads == 0) {
        return -1;
    }
    const uint32_t qn = kv_heads * 3u * D;
    const uint32_t kn = kv_heads * D;
    if (fused != 0) {
        const uint32_t total = qn + 2u * kn;
        k_qkv_fused<<<(total + 255u) / 256u, 256, 0, g_streams[0]>>>(
            dWq, dWk, dWv, dHidden, dQ, dK, dV, H, D, kv_heads);
    } else {
        k_qkv_gemv<<<(qn + 255u) / 256u, 256, 0, g_streams[0]>>>(dWq, dHidden, dQ, qn, H);
        k_qkv_gemv<<<(kn + 255u) / 256u, 256, 0, g_streams[0]>>>(dWk, dHidden, dK, kn, H);
        k_qkv_gemv<<<(kn + 255u) / 256u, 256, 0, g_streams[0]>>>(dWv, dHidden, dV, kn, H);
    }
    return (int)cudaGetLastError();
}

// Standalone paged attention entry (device pointers — validation/bench path).
// K/V page pools: [KV * pages * P * D] fp32; block table: [KV * pages] int32.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_attn_paged_dev(
    const float *dQ, const float *dKPages, const float *dVPages, const int32_t *dBlockTable,
    float *dOut, uint32_t KV, uint32_t D, uint32_t S, uint32_t P, uint32_t pages,
    uint32_t start) {
    if (dQ == nullptr || dKPages == nullptr || dVPages == nullptr || dBlockTable == nullptr ||
        dOut == nullptr || KV == 0 || D == 0 || S == 0 || P == 0 || pages == 0 || start >= S) {
        return -1;
    }
    const size_t need_pages = ((size_t)S + P - 1u) / P;
    if (need_pages > pages) {
        return -2;
    }
    if (D % 32u != 0 || D > 256u) {
        return -3; // warp-per-head requires D multiple of 32, <= 256
    }
    const uint32_t hq = KV * 3u;
    const uint32_t splits = attn_split_count(S - start);
    const size_t stride = (size_t)D + 2u;
    size_t need = 0;
    if (touka_mul_ovf((size_t)splits * hq, stride, &need)) {
        return -4;
    }
    const touka_status_t sst = attn_ensure_scratch(0u, need);
    if (sst != TOUKA_OK) {
        return (int)sst;
    }
    const uint32_t chunk = ((S - start) + splits - 1u) / splits;
    const dim3 grid(1u, splits);
    k_attn_paged_partial<<<grid, 256, 0, g_streams[0]>>>(
        g_attn_scratch[0], dQ, dKPages, dVPages, dBlockTable, KV, D, P, pages, start, S, chunk,
        static_cast<unsigned>(stride));
    k_attn_merge<<<(hq + 7u) / 8u, 256, 0, g_streams[0]>>>(
        dOut, g_attn_scratch[0], KV, D, splits, static_cast<unsigned>(stride));
    return (int)cudaGetLastError();
}

// Standalone K8V4 paged attention (device pointers — validation/bench path).
// k_pool: [KV][pages][P][D] int8; v_pool: [KV][pages][P][D/2] packed int4;
// page_scale: [KV][pages][2] fp32 (k,v); block_table: [KV][pages] int32.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_attn_k8v4_dev(
    const float *dQ, const signed char *dK8, const unsigned char *dV4, const float *dPageScale,
    const int32_t *dBlockTable, float *dOut, uint32_t KV, uint32_t D, uint32_t S, uint32_t P,
    uint32_t pages, uint32_t start) {
    if (dQ == nullptr || dK8 == nullptr || dV4 == nullptr || dPageScale == nullptr ||
        dBlockTable == nullptr || dOut == nullptr || KV == 0 || D == 0 || S == 0 || P == 0 ||
        pages == 0 || start >= S || (D % 64u) != 0u || D > 256u) {
        return -1;
    }
    const size_t need_pages = ((size_t)S + P - 1u) / P;
    if (need_pages > pages) {
        return -2;
    }
    const uint32_t hq = KV * 3u;
    const uint32_t splits = attn_split_count(S - start);
    const size_t stride = (size_t)D + 2u;
    size_t need = 0;
    if (touka_mul_ovf((size_t)splits * hq, stride, &need)) {
        return -4;
    }
    const touka_status_t sst = attn_ensure_scratch(0u, need);
    if (sst != TOUKA_OK) {
        return (int)sst;
    }
    const uint32_t chunk = ((S - start) + splits - 1u) / splits;
    k_attn_k8v4_partial<<<dim3(1u, splits), 256, 0, g_streams[0]>>>(
        g_attn_scratch[0], dQ, dK8, dV4, dPageScale, dBlockTable, KV, D, P, pages, start, S,
        chunk, static_cast<unsigned>(stride));
    k_attn_merge<<<(hq + 7u) / 8u, 256, 0, g_streams[0]>>>(
        dOut, g_attn_scratch[0], KV, D, splits, static_cast<unsigned>(stride));
    return (int)cudaGetLastError();
}

// Standalone linear-attention decode step (device pointers — validation path).
// state: [KV][D][D] fp32, persistent across tokens; q: [3*KV*D], k/v: [KV*D].
// One call = one token. The CPU oracle mirrors this exactly (state update then
// read-out), so the ladder can validate bit-for-bit semantics.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_lin_attn_dev(
    const float *dQ, const float *dK, const float *dV, float *dState, float *dOut,
    uint32_t KV, uint32_t D, float decay) {
    if (dQ == nullptr || dK == nullptr || dV == nullptr || dState == nullptr ||
        dOut == nullptr || KV == 0 || D == 0 || (D % 32u) != 0u || D > 256u) {
        return -1;
    }
    const uint32_t hq3 = KV * 3u;
    const size_t smem_bytes = (size_t)D * D * sizeof(float);
    // 64 KiB state tile: raise the per-function dynamic-smem cap (sm_75 opt-in)
    static int lin_smem_cap = -1;
    if (lin_smem_cap < 0) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        int cap = 0;
        const cudaError_t qe =
            cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (qe != cudaSuccess) {
            return (int)qe;
        }
        // This kernel uses no static shared memory, so the full opt-in cap is
        // available for the dynamic state tile.
        const cudaError_t ae = cudaFuncSetAttribute(
            reinterpret_cast<const void *>(k_lin_attn_decode),
            cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
        if (ae != cudaSuccess) {
            return (int)ae;
        }
        lin_smem_cap = cap;
    }
    if (smem_bytes > (size_t)lin_smem_cap) {
        return -2; // state tile does not fit; D too large for this path
    }
    k_lin_attn_decode<<<KV, 256, smem_bytes, g_streams[0]>>>(dOut, dQ, dK, dV, dState,
                                                             KV, D, hq3, decay);
    return (int)cudaGetLastError();
}

// Standalone FA-tiled attention (device pointers — validation/bench path).
// Same contract as the streaming split-K kernel; the ladder can A/B them.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_attn_fa_dev(
    const float *dQ, const float *dK, const float *dV, float *dOut, uint32_t KV,
    uint32_t D, uint32_t S, uint32_t start) {
    if (dQ == nullptr || dK == nullptr || dV == nullptr || dOut == nullptr ||
        KV == 0 || D == 0 || S == 0 || start >= S || (D % 32u) != 0u || D > 256u) {
        return -1;
    }
    const uint32_t hq = KV * 3u;
    const uint32_t span = S - start;
    const uint32_t splits = attn_split_count(span);
    const uint32_t warps = 8u; // blockDim 256 / 32 — each warp writes its own slot
    const size_t stride = (size_t)D + 2u;
    size_t need = 0;
    if (touka_mul_ovf((size_t)splits * warps * hq, stride, &need)) {
        return -4;
    }
    const touka_status_t sst = attn_ensure_scratch(0u, need);
    if (sst != TOUKA_OK) {
        return (int)sst;
    }
    const uint32_t chunk = (span + splits - 1u) / splits;
    // 48 KiB dynamic double buffer + ~1 KiB static (warp merge) exceeds the
    // 48 KiB default dynamic-smem cap on sm_75, which made every launch fail
    // with cudaErrorInvalidValue (the kernel silently never ran). Raise the
    // per-function cap once; T4 tops out at 64 KiB.
    static int fa_smem_cap = -1; // resolved once: sm_75 allows 64 KiB minus static
    if (fa_smem_cap < 0) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        int cap = 0;
        const cudaError_t qe =
            cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (qe != cudaSuccess) {
            return (int)qe;
        }
        // the kernel also uses ~1 KiB of static shared memory; the opt-in cap
        // covers dynamic only, so leave headroom below the reported maximum.
        if (cap > 1024) {
            cap -= 1024;
        }
        const cudaError_t ae = cudaFuncSetAttribute(
            reinterpret_cast<const void *>(k_attn_fa_tile),
            cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
        if (ae != cudaSuccess) {
            return (int)ae;
        }
        fa_smem_cap = cap;
    }
    const size_t smem_bytes = 2u * static_cast<size_t>(48u) * D * sizeof(float);
    k_attn_fa_tile<<<dim3(KV, splits), 256, smem_bytes, g_streams[0]>>>(
        g_attn_scratch[0], dQ, dK, dV, KV, D, S, start, chunk,
        static_cast<unsigned>(stride));
    k_attn_merge<<<(hq + 7u) / 8u, 256, 0, g_streams[0]>>>(
        dOut, g_attn_scratch[0], KV, D, splits * warps, static_cast<unsigned>(stride));
    return (int)cudaGetLastError();
}

// Multi-token linear-attention step: one launch advances the recurrent state
// over a whole token batch, which removes the per-token launch overhead that
// dominated the single-token path (8 blocks = 20% of the T4's SMs, plus a
// kernel launch per token on a 2-core Colab vCPU). Tokens must be visited in
// order — that is inherent to the recurrence.
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_lin_attn_multi_dev(
    const float *dQ, const float *dK, const float *dV, float *dState, float *dOut,
    uint32_t KV, uint32_t D, uint32_t tokens, float decay) {
    if (dQ == nullptr || dK == nullptr || dV == nullptr || dState == nullptr ||
        dOut == nullptr || KV == 0 || D == 0 || tokens == 0 || (D % 32u) != 0u || D > 256u) {
        return -1;
    }
    const size_t smem_bytes = (size_t)D * D * sizeof(float);
    static int cap_cache = -1;
    if (cap_cache < 0) {
        int dev = 0;
        (void)cudaGetDevice(&dev);
        int cap = 0;
        const cudaError_t qe =
            cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (qe != cudaSuccess) {
            return (int)qe;
        }
        const cudaError_t ae = cudaFuncSetAttribute(
            reinterpret_cast<const void *>(k_lin_attn_multi),
            cudaFuncAttributeMaxDynamicSharedMemorySize, cap);
        if (ae != cudaSuccess) {
            return (int)ae;
        }
        cap_cache = cap;
    }
    if (smem_bytes > (size_t)cap_cache) {
        return -2;
    }
    // Persistent state in shared memory is per-launch, so the whole batch must
    // run inside one block-grid iteration: launch one block set and loop over
    // tokens on the device.
    k_lin_attn_multi<<<KV, 256, smem_bytes, g_streams[0]>>>(
        dOut, dQ, dK, dV, dState, KV, D, KV * 3u, tokens, decay);
    return (int)cudaGetLastError();
}

// Layer-glue exports (plugin-private; ABI v1 frozen).
extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_rmsnorm_dev(
    float *dOut, const float *dX, const float *dW, uint32_t n) {
    if (dOut == nullptr || dX == nullptr || n == 0) return -1;
    k_rmsnorm<<<1, 256>>>(dOut, dX, dW, n);
    return (int)cudaGetLastError();
}

// block-Hadamard runtime hook (quantize.py rotate_at_runtime): x ↦ x·R where
// R = diag(signs) @ block_diag(Hadamard(block)). The packed weights absorbed
// W@R at quantization time, so activations must be rotated before the matmul.
// Per block: butterfly FWHT of (signs∘x) — O(n·log b) in-place.
__global__ void k_block_hadamard(float *x, const float *signs, unsigned n,
                                 unsigned block) {
    const unsigned b0 = blockIdx.y * block;      // block index
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || b0 >= n) return;
    const unsigned off = i % block;              // position inside block
    const unsigned idx = b0 + off;
    // phase 1: elementwise signs
    float v = x[idx] * signs[idx];
    // phase 2: in-block butterfly (Sylvester FWHT, log2(block) stages)
    for (unsigned h = 1u; h < block; h <<= 1u) {
        // NOTE: butterfly needs cross-lane exchange; do it cooperatively via
        // shared memory instead (handled by the launcher below).
        (void)h;
        break;
    }
    x[idx] = v;
}

// Launcher: per-block signed FWHT using shared memory (block <= 512 → 2 KB).
// grid.y = number of blocks, block threads cooperate inside one block.
__global__ void k_block_hadamard_sm(float *x, const float *signs, unsigned block) {
    extern __shared__ float sm[];                // block floats
    const unsigned b0 = blockIdx.y * block;
    const unsigned t = threadIdx.x;
    if (t >= block) return;
    sm[t] = x[b0 + t] * signs[b0 + t];
    __syncthreads();
    for (unsigned h = 1u; h < block; h <<= 1u) {
        const unsigned pair = t ^ h;
        if (pair > t) {
            const float a = sm[t];
            const float b = sm[pair];
            sm[t] = a + b;
            sm[pair] = a - b;
        }
        __syncthreads();
    }
    x[b0 + t] = sm[t];
}

extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_block_hadamard_dev(
    float *x, const float *signs, uint32_t n, uint32_t block) {
    if (x == nullptr || signs == nullptr || n == 0 || block == 0) return -1;
    if (n % block != 0) return -2;
    if (block > 1024) return -3;
    const dim3 grid(1, n / block);
    const unsigned threads = block;
    const size_t smem = block * sizeof(float);
    k_block_hadamard_sm<<<grid, threads, smem>>>(x, signs, block);
    return (int)cudaGetLastError();
}

// dn-side gauge: act [rows x I] gets the per-layer block-Hadamard rotation
// (rows = top_k; every row uses the same layer-specific signs).
// gated attention: dAttn *= sigmoid(dGate) (model.py gate_mul)
__global__ void k_gate_sigmoid_mul(float *dAttn, const float *dGate, uint32_t n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dAttn[i] *= 1.0f / (1.0f + __expf(-dGate[i]));
    }
}

extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_gate_mul_dev(
    float *dAttn, const float *dGate, uint32_t n) {
    if (dAttn == nullptr || dGate == nullptr || n == 0) return -1;
    k_gate_sigmoid_mul<<<(n + 255u) / 256u, 256>>>(dAttn, dGate, n);
    return (int)cudaGetLastError();
}

extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_residual_dev(
    float *dAcc, const float *dAdd, uint32_t n) {
    if (dAcc == nullptr || dAdd == nullptr || n == 0) return -1;
    k_residual_add<<<(n + 255u) / 256u, 256>>>(dAcc, dAdd, n);
    return (int)cudaGetLastError();
}

extern "C" TOUKA_PLUGIN_EXPORT int touka_tensor_top8_dev(
    float *dLogits, unsigned *dIds, float *dWeights, uint32_t n, uint32_t top_k) {
    if (dLogits == nullptr || dIds == nullptr || dWeights == nullptr || n == 0 ||
        top_k == 0 || top_k > 64u) {
        return -1;
    }
    k_top8<<<1, 32>>>(dLogits, dIds, dWeights, n, top_k);
    return (int)cudaGetLastError();
}

extern "C" TOUKA_PLUGIN_EXPORT const touka_tensor_ops_t *touka_tensor_plugin(void) {
    return &g_cuda_ops;
}
