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
        .queueFamilyIndex = g.family_transfer,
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
        if (g.staging[s] != nullptr) {
            vk_buf_free(g.staging[s]);
            g.staging[s] = nullptr;
        }
    }
    if (g.live_bufs != 0) {
        TOUKA_LOGW("vk backend shutdown with %zu live buffer(s)", g.live_bufs);
    }
    vkFreeCommandBuffers(g.device, g.pool_transfer, TOUKA_VK_MAX_STREAMS, g.cmd);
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

// Per-stream persistent staging (grown as needed).
static touka_status_t ensure_staging(uint32_t stream, size_t bytes) {
    if (g.staging[stream] != nullptr) {
        struct touka_buf_s *s = (struct touka_buf_s *)g.staging[stream];
        if (s->size >= bytes) {
            return TOUKA_OK;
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

static touka_status_t submit_copy(uint32_t stream, VkBuffer src, VkBuffer dst, VkDeviceSize bytes) {
    const VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult r = vkBeginCommandBuffer(g.cmd[stream], &bi);
    if (r != VK_SUCCESS) {
        return vk_err("vkBeginCommandBuffer", r);
    }
    const VkBufferCopy region = {.srcOffset = TOUKA_VK_HDR_BYTES,
                                 .dstOffset = TOUKA_VK_HDR_BYTES,
                                 .size = bytes};
    vkCmdCopyBuffer(g.cmd[stream], src, dst, 1, &region);
    r = vkEndCommandBuffer(g.cmd[stream]);
    if (r != VK_SUCCESS) {
        return vk_err("vkEndCommandBuffer", r);
    }
    const VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &g.cmd[stream],
    };
    r = vkQueueSubmit(g.q_transfer, 1, &si, nullptr);
    return r != VK_SUCCESS ? vk_err("vkQueueSubmit", r) : TOUKA_OK;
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
    memcpy(buf_payload(g.staging[stream_id]), pinned_src, bytes);
    return submit_copy(stream_id, ((struct touka_buf_s *)g.staging[stream_id])->buf, d->buf, bytes);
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
    touka_status_t r = submit_copy(stream_id, s->buf,
                                   ((struct touka_buf_s *)g.staging[stream_id])->buf, bytes);
    if (r != TOUKA_OK) {
        return r;
    }
    // Synchronous-under-the-hood D2H (documented skeleton divergence): the
    // ladder contract requires data to be readable on return unless the caller
    // syncs first; a true async D2H needs readback fencing and lands with the
    // command-graph increment (P3-2+).
    const VkResult wr = vkQueueWaitIdle(g.q_transfer);
    if (wr != VK_SUCCESS) {
        return vk_err("vkQueueWaitIdle", wr);
    }
    memcpy(pinned_dst, buf_payload(g.staging[stream_id]), bytes);
    return TOUKA_OK;
}

static touka_status_t vk_sync_stream(uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("sync: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    const VkResult r = vkQueueWaitIdle(g.q_transfer);
    return r != VK_SUCCESS ? vk_err("vkQueueWaitIdle", r) : TOUKA_OK;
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

// ---- operators (P3-2) --------------------------------------------------------------------

#define TOUKA_VK_NOT_IMPL(op_name)                                                                 \
    do {                                                                                           \
        set_err("%s: not implemented yet (SPIR-V kernels land in P3-2)", op_name);                 \
        return TOUKA_ERR_UNSUPPORTED;                                                              \
    } while (0)

static touka_status_t vk_trellis_gemv(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x,
                                      uint32_t M, uint32_t K, uint32_t stream_id) {
    (void)out;
    (void)w_packed;
    (void)x;
    (void)M;
    (void)K;
    (void)stream_id;
    TOUKA_VK_NOT_IMPL("trellis_gemv");
}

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
