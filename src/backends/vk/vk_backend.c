// SPDX-License-Identifier: AGPL-3.0-or-later
// touka_vk — Vulkan 1.3 compute backend, skeleton increment (P3-1).
//
// This increment ships the transfer/buffer infrastructure: instance, physical
// device selection (discrete preferred, lavapipe/CPU accepted for CI),
// compute + transfer queues, buffer management, pinned host memory, async H2D
// and synchronous-under-the-hood D2H (documented divergence — the async
// signature is kept so the ladder/parity harness needs no changes).
//
// Compute kernels (4 × SPIR-V, #embed) land in P3-2; operators report
// TOUKA_ERR_UNSUPPORTED until then. Cooperative matrix is OFF unconditionally
// for now (charter §4: RDNA2 has no WMMA; Turing-VK coopmat is blacklisted
// per llama.cpp#19075) — when int8 kernels arrive, caps reflect an explicit
// device allow-list instead.
#define _DEFAULT_SOURCE 1

#include "touka/backends/vk.h"
#include "touka/constants.h"
#include "touka/log.h"
#include "touka/pal.h"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define TOUKA_VK_BUF_MAGIC 0x564B4255u // 'V' 'K' 'B' 'U'
#define TOUKA_VK_HDR_BYTES 64u
#define TOUKA_VK_MAX_STREAMS 4u

struct touka_buf_s {
    uint32_t magic;
    uint32_t usage;
    size_t size;
    VkBuffer buf;
    VkDeviceMemory mem;
    void *host_map; // non-null for host-visible allocations (incl. staging)
};
static_assert(sizeof(struct touka_buf_s) <= TOUKA_VK_HDR_BYTES,
              "vk buffer header must fit in the reserved 64 bytes");

static struct {
    bool inited;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkPhysicalDeviceProperties props;
    uint32_t family_compute;
    uint32_t family_transfer;
    bool transfer_dedicated;
    VkDevice device;
    VkQueue q_compute;
    VkQueue q_transfer;
    VkCommandPool pool_transfer;
    VkCommandBuffer cmd[TOUKA_VK_MAX_STREAMS]; // per-stream transfer cmd buffers
    bool cmd_open[TOUKA_VK_MAX_STREAMS];       // batched-stream recording state
    // persistent per-stream staging buffers (grown as needed)
    touka_buf_t staging[TOUKA_VK_MAX_STREAMS];
    VkPhysicalDeviceMemoryProperties memprops;
    size_t live_bufs;
} g;

static thread_local char g_last_err[192] = "";

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(g_last_err, sizeof(g_last_err), fmt, ap);
    va_end(ap);
}

static touka_status_t vk_err(const char *what, VkResult r) {
    set_err("%s: VkResult %d", what, (int)r);
    return r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? TOUKA_ERR_NOMEM : TOUKA_ERR_IO;
}

static touka_buf_t vk_buf_alloc(size_t bytes, uint32_t usage_flags);
static void vk_buf_free(touka_buf_t buf);
static void gemv_teardown(void); // defined with the compute machinery (P3-2)
static touka_status_t stream_flush(uint32_t stream);

// ---- device & memory selection ------------------------------------------------------

static int mem_type_for(VkMemoryPropertyFlags want, uint32_t type_bits) {
    for (uint32_t i = 0; i < g.memprops.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) != 0 &&
            (g.memprops.memoryTypes[i].propertyFlags & want) == want) {
            return (int)i;
        }
    }
    return -1;
}

static int select_physical_device(VkPhysicalDevice *devices, uint32_t count,
                                  uint32_t *out_index) {
    // Prefer discrete; accept anything with a compute queue (lavapipe/CPU is
    // legitimate for correctness runs). TOUKA_VK_DEVICE=<index> forces a pick.
    const char *forced = getenv("TOUKA_VK_DEVICE");
    if (forced != nullptr) {
        const long idx = strtol(forced, nullptr, 10);
        if (idx >= 0 && (uint32_t)idx < count) {
            *out_index = (uint32_t)idx;
            return 0;
        }
    }
    long best = -1;
    long best_score = -1;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i], &p);
        if (p.limits.maxComputeWorkGroupSize[0] == 0) {
            continue; // no compute support at all
        }
        long score = 0;
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            score = 3;
        } else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            score = 2;
        } else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            score = 1; // lavapipe: correctness-only
        }
        if (score > best_score) {
            best_score = score;
            best = (long)i;
        }
    }
    if (best < 0) {
        return -1;
    }
    *out_index = (uint32_t)best;
    return 0;
}

// ---- lifetime ------------------------------------------------------------------------

static touka_status_t vk_init(int device_idx, uint64_t vram_budget_bytes) {
    (void)vram_budget_bytes;
    (void)device_idx; // multi-device selection lands with the memory planner
    if (g.inited) {
        return TOUKA_OK;
    }
    const VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "touka-engine",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkResult r = vkCreateInstance(&ici, nullptr, &g.instance);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateInstance (no Vulkan loader/ICDs?)", r);
    }
    uint32_t nd = 0;
    r = vkEnumeratePhysicalDevices(g.instance, &nd, nullptr);
    if (r != VK_SUCCESS || nd == 0) {
        set_err("no Vulkan physical devices");
        return TOUKA_ERR_NOT_FOUND;
    }
    VkPhysicalDevice devices[16];
    if (nd > 16) {
        nd = 16;
    }
    r = vkEnumeratePhysicalDevices(g.instance, &nd, devices);
    if (r != VK_SUCCESS) {
        return vk_err("vkEnumeratePhysicalDevices", r);
    }
    uint32_t pick = 0;
    if (select_physical_device(devices, nd, &pick) != 0) {
        set_err("no compute-capable Vulkan device found");
        return TOUKA_ERR_NOT_FOUND;
    }
    g.phys = devices[pick];
    vkGetPhysicalDeviceProperties(g.phys, &g.props);
    vkGetPhysicalDeviceMemoryProperties(g.phys, &g.memprops);

    // queue families: dedicated transfer preferred (no compute bits), else compute
    uint32_t nf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &nf, nullptr);
    VkQueueFamilyProperties fam[16];
    if (nf > 16) {
        nf = 16;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(g.phys, &nf, fam);
    int compute_fam = -1;
    int transfer_fam = -1;
    for (uint32_t i = 0; i < nf; i++) {
        if ((fam[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 && compute_fam < 0) {
            compute_fam = (int)i;
        }
        if ((fam[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
            (fam[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0 && transfer_fam < 0) {
            transfer_fam = (int)i;
        }
    }
    if (compute_fam < 0) {
        set_err("device %s has no compute queue", g.props.deviceName);
        return TOUKA_ERR_NOT_FOUND;
    }
    g.family_compute = (uint32_t)compute_fam;
    if (transfer_fam >= 0) {
        g.family_transfer = (uint32_t)transfer_fam;
        g.transfer_dedicated = true;
    } else {
        g.family_transfer = g.family_compute;
        g.transfer_dedicated = false;
    }

    const float prio = 1.0f;
    uint32_t queue_count = 0;
    VkDeviceQueueCreateInfo qcis[2];
    qcis[queue_count++] = (VkDeviceQueueCreateInfo){
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = g.family_compute,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    if (g.transfer_dedicated) {
        qcis[queue_count++] = (VkDeviceQueueCreateInfo){
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = g.family_transfer,
            .queueCount = 1,
            .pQueuePriorities = &prio,
        };
    }
    const VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = queue_count,
        .pQueueCreateInfos = qcis,
    };
    r = vkCreateDevice(g.phys, &dci, nullptr, &g.device);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateDevice", r);
    }
    vkGetDeviceQueue(g.device, g.family_compute, 0, &g.q_compute);
    vkGetDeviceQueue(g.device, g.family_transfer, 0, &g.q_transfer);

    const VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = g.family_compute, // compute owns all submits (P3-2+ adds cross-queue sync)
    };
    r = vkCreateCommandPool(g.device, &pci, nullptr, &g.pool_transfer);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateCommandPool", r);
    }
    const VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = g.pool_transfer,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = TOUKA_VK_MAX_STREAMS,
    };
    r = vkAllocateCommandBuffers(g.device, &cai, g.cmd);
    if (r != VK_SUCCESS) {
        return vk_err("vkAllocateCommandBuffers", r);
    }
    memset(g.staging, 0, sizeof(g.staging));
    memset(g.cmd_open, 0, sizeof(g.cmd_open));
    g.live_bufs = 0;
    g.inited = true;
    TOUKA_LOGI("vk backend initialized: %s (type=%u, transfer_fam=%u)", g.props.deviceName,
               (unsigned)g.props.deviceType, (unsigned)g.family_transfer);
    return TOUKA_OK;
}

static void vk_shutdown(void) {
    if (!g.inited) {
        return;
    }
    for (uint32_t s = 0; s < TOUKA_VK_MAX_STREAMS; s++) {
        (void)stream_flush(s); // retire recorded work before teardown
    }
    (void)vkDeviceWaitIdle(g.device);
    for (uint32_t s = 0; s < TOUKA_VK_MAX_STREAMS; s++) {
        if (g.staging[s] != nullptr) {
            vk_buf_free(g.staging[s]);
            g.staging[s] = nullptr;
        }
    }
    if (g.live_bufs != 0) {
        TOUKA_LOGW("vk backend shutdown with %zu live buffer(s)", g.live_bufs);
    }
    vkFreeCommandBuffers(g.device, g.pool_transfer, TOUKA_VK_MAX_STREAMS, g.cmd);
    gemv_teardown();
    vkDestroyCommandPool(g.device, g.pool_transfer, nullptr);
    vkDestroyDevice(g.device, nullptr);
    vkDestroyInstance(g.instance, nullptr);
    memset(&g, 0, sizeof(g));
    g_last_err[0] = '\0';
}

// ---- buffers --------------------------------------------------------------------------

static touka_buf_t vk_buf_alloc(size_t bytes, uint32_t usage_flags) {
    if (!g.inited) {
        set_err("buf_alloc: backend not initialized");
        return nullptr;
    }
    if (bytes == 0) {
        set_err("buf_alloc: zero-byte buffers are not allowed");
        return nullptr;
    }
    struct touka_buf_s *b = (struct touka_buf_s *)malloc(sizeof(*b));
    if (b == nullptr) {
        set_err("buf_alloc: host header allocation failed");
        return nullptr;
    }
    memset(b, 0, sizeof(*b));
    b->magic = TOUKA_VK_BUF_MAGIC;
    b->usage = usage_flags;
    b->size = bytes;

    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = TOUKA_VK_HDR_BYTES + bytes, // reserved header keeps CPU parity
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(g.device, &bci, nullptr, &b->buf);
    if (r != VK_SUCCESS) {
        vk_err("vkCreateBuffer", r);
        free(b);
        return nullptr;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g.device, b->buf, &req);

    // Device-local unless the caller needs host visibility (staging buffers).
    VkMemoryPropertyFlags want =
        (usage_flags & TOUKA_BUF_USAGE_HOST_VISIBLE) != 0
            ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    int type = mem_type_for(want, req.memoryTypeBits);
    if (type < 0) {
        type = mem_type_for(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            req.memoryTypeBits);
    }
    if (type < 0) {
        set_err("buf_alloc: no usable memory type (bytes=%zu)", bytes);
        vkDestroyBuffer(g.device, b->buf, nullptr);
        free(b);
        return nullptr;
    }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)type,
    };
    r = vkAllocateMemory(g.device, &mai, nullptr, &b->mem);
    if (r != VK_SUCCESS) {
        vk_err("vkAllocateMemory", r);
        vkDestroyBuffer(g.device, b->buf, nullptr);
        free(b);
        return nullptr;
    }
    r = vkBindBufferMemory(g.device, b->buf, b->mem, 0);
    if (r != VK_SUCCESS) {
        vk_err("vkBindBufferMemory", r);
        vkFreeMemory(g.device, b->mem, nullptr);
        vkDestroyBuffer(g.device, b->buf, nullptr);
        free(b);
        return nullptr;
    }
    if ((want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
        r = vkMapMemory(g.device, b->mem, 0, VK_WHOLE_SIZE, 0, &b->host_map);
        if (r != VK_SUCCESS) {
            vk_err("vkMapMemory", r);
            vkFreeMemory(g.device, b->mem, nullptr);
            vkDestroyBuffer(g.device, b->buf, nullptr);
            free(b);
            return nullptr;
        }
    }
    g.live_bufs++;
    return (touka_buf_t)b;
}

static void vk_buf_free(touka_buf_t buf) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    if (b == nullptr) {
        return;
    }
    if (b->magic != TOUKA_VK_BUF_MAGIC) {
        set_err("buf_free: not a vk-backend buffer");
        return;
    }
    b->magic = 0;
    if (b->host_map != nullptr) {
        vkUnmapMemory(g.device, b->mem);
    }
    vkFreeMemory(g.device, b->mem, nullptr);
    vkDestroyBuffer(g.device, b->buf, nullptr);
    free(b);
    g.live_bufs--;
}

static unsigned char *buf_payload(touka_buf_t buf) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    return (unsigned char *)b->host_map + TOUKA_VK_HDR_BYTES;
}

static touka_status_t buf_check(touka_buf_t buf, size_t off, size_t bytes) {
    struct touka_buf_s *b = (struct touka_buf_s *)buf;
    if (b == nullptr || b->magic != TOUKA_VK_BUF_MAGIC) {
        set_err("invalid buffer handle");
        return TOUKA_ERR_INVALID_ARG;
    }
    if (off + bytes < off || off + bytes > b->size) {
        set_err("buffer range out of bounds (off=%zu bytes=%zu size=%zu)", off, bytes, b->size);
        return TOUKA_ERR_RANGE;
    }
    return TOUKA_OK;
}

// Per-stream persistent staging (grown as needed). Batched-stream model:
// records accumulate into the stream's command buffer; a flush (submit +
// queue wait) happens at sync_stream(), before any host readback, and before
// buffers referenced by recorded commands are freed.
static touka_status_t stream_begin(uint32_t stream) {
    if (g.cmd_open[stream]) {
        return TOUKA_OK;
    }
    const VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    const VkResult r = vkBeginCommandBuffer(g.cmd[stream], &bi);
    if (r != VK_SUCCESS) {
        return vk_err("vkBeginCommandBuffer", r);
    }
    g.cmd_open[stream] = true;
    return TOUKA_OK;
}

static touka_status_t stream_flush(uint32_t stream) {
    if (!g.cmd_open[stream]) {
        return TOUKA_OK;
    }
    VkResult r = vkEndCommandBuffer(g.cmd[stream]);
    if (r != VK_SUCCESS) {
        return vk_err("vkEndCommandBuffer", r);
    }
    const VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &g.cmd[stream],
    };
    // Everything goes through the compute queue so kernel writes and transfer
    // copies stay ordered without cross-queue semaphores (P3-2+ may introduce
    // dedicated transfer overlap with explicit sync).
    r = vkQueueSubmit(g.q_compute, 1, &si, nullptr);
    if (r != VK_SUCCESS) {
        return vk_err("vkQueueSubmit", r);
    }
    r = vkQueueWaitIdle(g.q_compute);
    if (r != VK_SUCCESS) {
        return vk_err("vkQueueWaitIdle", r);
    }
    g.cmd_open[stream] = false; // pool has RESET_COMMAND_BUFFER_BIT
    return TOUKA_OK;
}

static touka_status_t ensure_staging(uint32_t stream, size_t bytes) {
    if (g.staging[stream] != nullptr) {
        struct touka_buf_s *s = (struct touka_buf_s *)g.staging[stream];
        if (s->size >= bytes) {
            return TOUKA_OK;
        }
        touka_status_t st = stream_flush(stream); // old staging may be referenced
        if (st != TOUKA_OK) {
            return st;
        }
        vk_buf_free(g.staging[stream]);
        g.staging[stream] = nullptr;
    }
    g.staging[stream] = vk_buf_alloc(bytes, TOUKA_BUF_USAGE_HOST_VISIBLE);
    if (g.staging[stream] == nullptr) {
        return TOUKA_ERR_NOMEM;
    }
    return TOUKA_OK;
}

static touka_status_t record_copy(uint32_t stream, VkBuffer src, VkBuffer dst,
                                  VkDeviceSize bytes) {
    const touka_status_t st = stream_begin(stream);
    if (st != TOUKA_OK) {
        return st;
    }
    const VkBufferCopy region = {.srcOffset = TOUKA_VK_HDR_BYTES,
                                 .dstOffset = TOUKA_VK_HDR_BYTES,
                                 .size = bytes};
    vkCmdCopyBuffer(g.cmd[stream], src, dst, 1, &region);
    return TOUKA_OK;
}

// ---- transfers ------------------------------------------------------------------------

static touka_status_t vk_h2d(touka_buf_t dst, size_t dst_off, const void *pinned_src, size_t bytes,
                             uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("h2d: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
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
    struct touka_buf_s *d = (struct touka_buf_s *)dst;
    if (d->host_map != nullptr) {
        memcpy(buf_payload(dst) + dst_off, pinned_src, bytes); // coherent host memory
        return TOUKA_OK;
    }
    const touka_status_t st2 = ensure_staging(stream_id, bytes);
    if (st2 != TOUKA_OK) {
        return st2;
    }
    // Staging-reuse hazard: earlier recorded staging reads must EXECUTE before
    // this host memcpy overwrites the staging contents (proven on-device: the
    // second upload corrupted the first's in-flight copy). The double-buffered
    // async upload path is a later optimization.
    touka_status_t fl = stream_flush(stream_id);
    if (fl != TOUKA_OK) {
        return fl;
    }
    memcpy(buf_payload(g.staging[stream_id]), pinned_src, bytes);
    return record_copy(stream_id, ((struct touka_buf_s *)g.staging[stream_id])->buf, d->buf, bytes);
}

static touka_status_t vk_d2h(void *pinned_dst, touka_buf_t src, size_t src_off, size_t bytes,
                             uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("d2h: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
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
    struct touka_buf_s *s = (struct touka_buf_s *)src;
    if (s->host_map != nullptr) {
        memcpy(pinned_dst, buf_payload(src) + src_off, bytes);
        return TOUKA_OK;
    }
    const touka_status_t st2 = ensure_staging(stream_id, bytes);
    if (st2 != TOUKA_OK) {
        return st2;
    }
    touka_status_t r =
        record_copy(stream_id, s->buf, ((struct touka_buf_s *)g.staging[stream_id])->buf, bytes);
    if (r != TOUKA_OK) {
        return r;
    }
    // Readback forces a stream flush (submit + wait) so the host copy below is
    // safe; a deferred-readback mode lands with the command-graph increment.
    r = stream_flush(stream_id);
    if (r != TOUKA_OK) {
        return r;
    }
    memcpy(pinned_dst, buf_payload(g.staging[stream_id]), bytes);
    return TOUKA_OK;
}

static touka_status_t vk_sync_stream(uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("sync: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    return stream_flush(stream_id);
}

static const char *vk_last_error(void) {
    return g_last_err[0] != '\0' ? g_last_err : "no error";
}

// ---- introspection ---------------------------------------------------------------------

static touka_status_t vk_get_caps(touka_caps_t *out_caps) {
    if (out_caps == nullptr) {
        set_err("get_caps: null output");
        return TOUKA_ERR_INVALID_ARG;
    }
    out_caps->backend_name = "vulkan";
    out_caps->max_streams = TOUKA_VK_MAX_STREAMS;
    out_caps->supports_bda = false;
    out_caps->supports_coopmat = false; // charter §4: RDNA2 lacks WMMA; Turing-VK blacklisted
    out_caps->supports_imma = false;    // int8 path arrives with the quantized kernels
    out_caps->arch_id = 0;
    out_caps->arch_name = g.props.deviceName;
    return TOUKA_OK;
}

static touka_status_t vk_vram_query(uint64_t *out_total, uint64_t *out_free) {
    if (out_total == nullptr || out_free == nullptr) {
        set_err("vram_query: null output");
        return TOUKA_ERR_INVALID_ARG;
    }
    // Memory-budget extension, if the device exposes it.
    uint32_t next = 0;
    VkPhysicalDeviceMemoryProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    props2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(g.phys, &props2);
    (void)next;
    uint64_t total = 0;
    uint64_t free_b = 0;
    bool have = false;
    for (uint32_t i = 0; i < props2.memoryProperties.memoryHeapCount; i++) {
        if ((props2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            total += props2.memoryProperties.memoryHeaps[i].size;
            free_b += budget.heapBudget[i] != 0 ? budget.heapBudget[i] - budget.heapUsage[i]
                                                : props2.memoryProperties.memoryHeaps[i].size;
            have = true;
        }
    }
    if (!have) {
        set_err("vram_query: no device-local heap");
        return TOUKA_ERR_UNSUPPORTED;
    }
    *out_total = total;
    *out_free = free_b;
    return TOUKA_OK;
}

static void *vk_pinned_alloc(size_t bytes) {
    if (bytes == 0) {
        set_err("pinned_alloc: zero bytes");
        return nullptr;
    }
    // Host-visible buffer memory doubles as pinned staging (importable by the
    // transfer queue); plain malloc would not be mappable by vkCmdCopyBuffer.
    touka_buf_t b = vk_buf_alloc(bytes, TOUKA_BUF_USAGE_HOST_VISIBLE);
    if (b == nullptr) {
        return nullptr;
    }
    struct touka_buf_s *hb = (struct touka_buf_s *)b;
    // Hand the raw payload out; vk_pinned_free recovers the header from the
    // allocation header slot prefix (payload = base + 64).
    unsigned char *payload = (unsigned char *)hb->host_map + TOUKA_VK_HDR_BYTES;
    memcpy(payload - sizeof(struct touka_buf_s *), &hb, sizeof(hb)); // stash handle
    return payload;
}

static void vk_pinned_free(void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    struct touka_buf_s *hb = nullptr;
    memcpy(&hb, (unsigned char *)ptr - sizeof(hb), sizeof(hb));
    if (hb == nullptr || hb->magic != TOUKA_VK_BUF_MAGIC) {
        set_err("pinned_free: not a vk pinned allocation");
        return;
    }
    vk_buf_free((touka_buf_t)hb);
}

// ---- compute kernels (P3-2) -----------------------------------------------------------
//
// SPIR-V modules are C23-#embed'ed at build time (glslc → .spv, charter §2.2):
// the backend binary carries its shaders, zero external files at runtime.

#if TOUKA_VK_HAS_GEMV_SHADER
// Note: clang's quoted #embed resolves relative to the INCLUDING file only —
// it does not search -I paths. The SPIR-V is therefore generated into
// src/backends/vk/generated/ (gitignored) next to this source file.
alignas(32) static const unsigned char spv_trellis_gemv[] = {
#embed "generated/trellis_gemv.spv"
};
static_assert(sizeof(spv_trellis_gemv) > 64,
              "embedded SPIR-V is empty — #embed did not resolve the shader file");

static struct {
    bool ready;
    VkShaderModule module;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline;
    VkDescriptorPool desc_pool;
} g_gemv;

static void gemv_teardown(void) {
    if (!g_gemv.ready) {
        return;
    }
    vkDestroyDescriptorPool(g.device, g_gemv.desc_pool, nullptr);
    vkDestroyPipeline(g.device, g_gemv.pipeline, nullptr);
    vkDestroyPipelineLayout(g.device, g_gemv.pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(g.device, g_gemv.set_layout, nullptr);
    vkDestroyShaderModule(g.device, g_gemv.module, nullptr);
    memset(&g_gemv, 0, sizeof(g_gemv));
}

static touka_status_t gemv_pipeline_init(void) {    if (g_gemv.ready) {
        return TOUKA_OK;
    }
    const VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(spv_trellis_gemv),
        .pCode = (const uint32_t *)spv_trellis_gemv,
    };
    VkResult r = vkCreateShaderModule(g.device, &smci, nullptr, &g_gemv.module);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateShaderModule(gemv)", r);
    }
    const VkDescriptorSetLayoutBinding bindings[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo slci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    r = vkCreateDescriptorSetLayout(g.device, &slci, nullptr, &g_gemv.set_layout);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateDescriptorSetLayout(gemv)", r);
    }
    const VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 2u * sizeof(uint32_t), // M, K
    };
    const VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &g_gemv.set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    };
    r = vkCreatePipelineLayout(g.device, &plci, nullptr, &g_gemv.pipeline_layout);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreatePipelineLayout(gemv)", r);
    }
    const VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = g_gemv.module,
                  .pName = "main"},
        .layout = g_gemv.pipeline_layout,
    };
    r = vkCreateComputePipelines(g.device, nullptr, 1, &cpci, nullptr, &g_gemv.pipeline);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateComputePipelines(gemv)", r);
    }
    const VkDescriptorPoolSize pool_size = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 3u * 64u,
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 64,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    r = vkCreateDescriptorPool(g.device, &dpci, nullptr, &g_gemv.desc_pool);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateDescriptorPool(gemv)", r);
    }
    g_gemv.ready = true;
    return TOUKA_OK;
}

static touka_status_t vk_trellis_gemv(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x,
                                      uint32_t M, uint32_t K, uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("gemv: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (M == 0 || K == 0) {
        set_err("gemv: degenerate dims (M=%u K=%u)", M, K);
        return TOUKA_ERR_INVALID_ARG;
    }
    touka_status_t st = buf_check(out, 0, (size_t)M * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(w_packed, 0, (size_t)M * K * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x, 0, (size_t)K * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    st = gemv_pipeline_init();
    if (st != TOUKA_OK) {
        return st;
    }

    VkDescriptorSet set = nullptr;
    const VkDescriptorSetAllocateInfo dai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = g_gemv.desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &g_gemv.set_layout,
    };
    VkResult r = vkAllocateDescriptorSets(g.device, &dai, &set);
    if (r == VK_ERROR_OUT_OF_POOL_MEMORY) { // recycle the whole pool
        vkResetDescriptorPool(g.device, g_gemv.desc_pool, 0);
        r = vkAllocateDescriptorSets(g.device, &dai, &set);
    }
    if (r != VK_SUCCESS) {
        return vk_err("vkAllocateDescriptorSets(gemv)", r);
    }
    const VkDescriptorBufferInfo infos[3] = {
        {((struct touka_buf_s *)out)->buf, TOUKA_VK_HDR_BYTES, (VkDeviceSize)M * sizeof(float)},
        {((struct touka_buf_s *)w_packed)->buf, TOUKA_VK_HDR_BYTES,
         (VkDeviceSize)M * K * sizeof(float)},
        {((struct touka_buf_s *)x)->buf, TOUKA_VK_HDR_BYTES, (VkDeviceSize)K * sizeof(float)},
    };
    const VkWriteDescriptorSet writes[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 0,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &infos[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 1,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &infos[1]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 2,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &infos[2]},
    };
    vkUpdateDescriptorSets(g.device, 3, writes, 0, nullptr);

    const uint32_t pc[2] = {M, K};
    const touka_status_t bst = stream_begin(stream_id);
    if (bst != TOUKA_OK) {
        return bst;
    }
    vkCmdBindPipeline(g.cmd[stream_id], VK_PIPELINE_BIND_POINT_COMPUTE, g_gemv.pipeline);
    vkCmdBindDescriptorSets(g.cmd[stream_id], VK_PIPELINE_BIND_POINT_COMPUTE,
                            g_gemv.pipeline_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(g.cmd[stream_id], g_gemv.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof(pc), pc);
    vkCmdDispatch(g.cmd[stream_id], (M + 255u) / 256u, 1, 1);
    return TOUKA_OK; // execution retires at sync_stream / readback flush
}
#else // !TOUKA_VK_HAS_GEMV_SHADER

static void gemv_teardown(void) {
}

static touka_status_t vk_trellis_gemv(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x,
                                      uint32_t M, uint32_t K, uint32_t stream_id) {
    (void)out;
    (void)w_packed;
    (void)x;
    (void)M;
    (void)K;
    (void)stream_id;
    set_err("trellis_gemv: built without glslc (no embedded SPIR-V)");
    return TOUKA_ERR_UNSUPPORTED;
}
#endif // TOUKA_VK_HAS_GEMV_SHADER

// ---- remaining operators (P3-2 follow-ups) ---------------------------------------------

#define TOUKA_VK_NOT_IMPL(op_name)                                                                 \
    do {                                                                                           \
        set_err("%s: not implemented yet (SPIR-V kernels land in P3-2)", op_name);                 \
        return TOUKA_ERR_UNSUPPORTED;                                                              \
    } while (0)

static touka_status_t vk_trellis_moe_fused(touka_buf_t hidden, touka_buf_t router_logits,
                                           const touka_buf_t *expert_ptrs,
                                           const uint32_t *active_ids, uint32_t top_k,
                                           uint32_t hidden_size, uint32_t intermediate_size,
                                           uint32_t layer_idx, uint32_t stream_id) {
    (void)hidden;
    (void)router_logits;
    (void)expert_ptrs;
    (void)active_ids;
    (void)top_k;
    (void)hidden_size;
    (void)intermediate_size;
    (void)layer_idx;
    (void)stream_id;
    TOUKA_VK_NOT_IMPL("trellis_moe_fused");
}

static touka_status_t vk_prefill_gemm_idot(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x_q8,
                                           uint32_t M, uint32_t N, uint32_t K,
                                           uint32_t stream_id) {
    (void)out;
    (void)w_packed;
    (void)x_q8;
    (void)M;
    (void)N;
    (void)K;
    (void)stream_id;
    TOUKA_VK_NOT_IMPL("prefill_gemm_idot");
}

static touka_status_t vk_attn_k8v4_gqa3(touka_buf_t out, touka_buf_t q, touka_buf_t k_cache,
                                        touka_buf_t v_cache, uint32_t num_kv_heads,
                                        uint32_t head_dim, uint32_t seq_len, uint32_t window_size,
                                        bool is_global, uint32_t stream_id) {
    (void)out;
    (void)q;
    (void)k_cache;
    (void)v_cache;
    (void)num_kv_heads;
    (void)head_dim;
    (void)seq_len;
    (void)window_size;
    (void)is_global;
    (void)stream_id;
    TOUKA_VK_NOT_IMPL("attn_k8v4_gqa3");
}

static touka_status_t vk_l18_hybrid_memory(touka_buf_t residual, touka_buf_t pkm_flash,
                                           touka_buf_t tree_flash, uint32_t token_pos,
                                           uint32_t stream_id) {
    (void)residual;
    (void)pkm_flash;
    (void)tree_flash;
    (void)token_pos;
    (void)stream_id;
    TOUKA_VK_NOT_IMPL("l18_hybrid_memory");
}

// ---- vtable ---------------------------------------------------------------------------------

static const touka_tensor_ops_t g_vk_ops = {
    .abi_version = TOUKA_TENSOR_ABI_VERSION,
    .struct_size = sizeof(touka_tensor_ops_t),
    .name = "vulkan",
    .init = vk_init,
    .shutdown = vk_shutdown,
    .get_caps = vk_get_caps,
    .vram_query = vk_vram_query,
    .pinned_alloc = vk_pinned_alloc,
    .pinned_free = vk_pinned_free,
    .buf_alloc = vk_buf_alloc,
    .buf_free = vk_buf_free,
    .h2d_async = vk_h2d,
    .d2h_async = vk_d2h,
    .sync_stream = vk_sync_stream,
    .last_error = vk_last_error,
    .trellis_gemv = vk_trellis_gemv,
    .trellis_moe_fused = vk_trellis_moe_fused,
    .prefill_gemm_idot = vk_prefill_gemm_idot,
    .attn_k8v4_gqa3 = vk_attn_k8v4_gqa3,
    .l18_hybrid_memory = vk_l18_hybrid_memory,
};

const touka_tensor_ops_t *touka_vk_backend(void) {
    return &g_vk_ops;
}
