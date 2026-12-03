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
    uint32_t vendor_id;
    uint32_t subgroup_size; // 0 = unknown; kernels pick safe defaults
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
static void vk_kernels_teardown(void);
static touka_status_t stream_flush(uint32_t stream);

// Per-architecture dispatch tuning (charter: dispatch must respect the
// Turing(warp32) vs RDNA2(wave32/64) split). Kernels take local_size_x via
// specialization constant ID 0, sized as a multiple of the device subgroup.
typedef struct {
    uint32_t gemv;
    uint32_t gemm;
    uint32_t attn;     // one thread per query head
    uint32_t moe_act;  // one thread per intermediate unit
    uint32_t moe_reduce; // one thread per output column
} vk_tuning_t;

static vk_tuning_t g_tune = {256, 256, 32, 128, 128};

static const char *vk_vendor_name(uint32_t vendor_id) {
    switch (vendor_id) {
    case 0x10DE:
        return "NVIDIA";
    case 0x1002:
        return "AMD";
    case 0x8086:
        return "Intel";
    case 0x13B5:
        return "ARM";
    case 0x5143:
        return "Qualcomm";
    default:
        return "unknown";
    }
}

static uint32_t block_for(const uint32_t desired, const uint32_t subgroup) {
    uint32_t b = desired;
    const uint32_t sg = subgroup != 0 ? subgroup : 32;
    b = ((b + sg - 1) / sg) * sg; // round up to a subgroup multiple
    if (b > 1024u) {
        b = 1024u;
    }
    if (b < sg) {
        b = sg;
    }
    return b;
}

static void vk_tune(void) {
    const uint32_t sg = g.subgroup_size != 0 ? g.subgroup_size : 32u;
    vk_tuning_t t;
    if (g.vendor_id == 0x10DEu) { // NVIDIA — Turing/Ampere, warp 32
        t = (vk_tuning_t){256, 256, 32, 128, 128};
    } else if (g.vendor_id == 0x1002u) { // AMD — RDNA2 prefers wave64 for compute
        t = (vk_tuning_t){256, 256, 64, 256, 256};
    } else if (g.vendor_id == 0x8086u) { // Intel — EU SIMD8/16/32
        t = (vk_tuning_t){128, 128, 32, 128, 128};
    } else {
        t = (vk_tuning_t){128, 128, 32, 128, 128};
    }
    t.gemv = block_for(t.gemv, sg);
    t.gemm = block_for(t.gemm, sg);
    t.attn = block_for(t.attn, sg);
    t.moe_act = block_for(t.moe_act, sg);
    t.moe_reduce = block_for(t.moe_reduce, sg);
    g_tune = t;
    TOUKA_LOGI("vk dispatch tuning: vendor=%s subgroup=%u gemv=%u gemm=%u attn=%u act=%u reduce=%u",
               vk_vendor_name(g.vendor_id), sg, t.gemv, t.gemm, t.attn, t.moe_act, t.moe_reduce);
}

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
    g.vendor_id = g.props.vendorID;
    {
        // Vulkan 1.1 subgroup properties via pNext chain (core since 1.1)
        VkPhysicalDeviceSubgroupProperties subprops = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &subprops};
        vkGetPhysicalDeviceProperties2(g.phys, &props2);
        g.subgroup_size = subprops.subgroupSize;
    }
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
    vk_tune();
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
    vk_kernels_teardown();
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
// All kernels share one descriptor pool and one dispatch path; barrier calls
// keep compute/transfer stages ordered (the batched-stream model has no
// implicit ordering across recorded commands).

typedef struct {
    const unsigned char *spv;
    size_t spv_size;
    uint32_t binding_count;
    uint32_t push_size;
    VkShaderModule module;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline;
} vk_kernel_t;

typedef struct {
    float *act;      // intermediate_size floats (per MoE expert invocation)
    float *acc;      // hidden_size floats (MoE output accumulator)
    float *wts;      // top_k floats (router weights)
    uint32_t *ids;   // top_k uint32 (host-visible)
    void *ids_map;   // pinned map of ids buffer
    size_t act_cap, acc_cap;
    uint32_t top_k_cap;
} vk_moe_scratch_t;

static vk_moe_scratch_t g_moe = {0};

static touka_buf_t moe_scratch_alloc(size_t bytes, bool host_visible, void **out_map) {
    touka_buf_t b = vk_buf_alloc(bytes, TOUKA_BUF_USAGE_STORAGE | TOUKA_BUF_USAGE_TRANSFER_DST |
                                     TOUKA_BUF_USAGE_TRANSFER_SRC |
                                     (host_visible ? TOUKA_BUF_USAGE_HOST_VISIBLE : 0));
    if (host_visible && b != nullptr) {
        *out_map = ((struct touka_buf_s *)b)->host_map;
        return b;
    }
    if (host_visible) {
        return nullptr;
    }
    *out_map = nullptr;
    return b;
}

static touka_status_t moe_ensure_scratch(uint32_t hidden_size, uint32_t intermediate_size,
                                         uint32_t top_k) {
    if (g_moe.act_cap < intermediate_size) {
        if (g_moe.act != nullptr) {
            vk_buf_free((touka_buf_t)g_moe.act);
            g_moe.act = nullptr;
        }
        void *map = nullptr;
        g_moe.act = (float *)moe_scratch_alloc(intermediate_size * sizeof(float), false, &map);
        if (g_moe.act == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        g_moe.act_cap = intermediate_size;
    }
    if (g_moe.acc_cap < hidden_size) {
        if (g_moe.acc != nullptr) {
            vk_buf_free((touka_buf_t)g_moe.acc);
            g_moe.acc = nullptr;
        }
        void *map = nullptr;
        g_moe.acc = (float *)moe_scratch_alloc(hidden_size * sizeof(float), false, &map);
        if (g_moe.acc == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        g_moe.acc_cap = hidden_size;
    }
    if (g_moe.top_k_cap < top_k) {
        if (g_moe.ids != nullptr) {
            vk_buf_free((touka_buf_t)g_moe.ids);
            g_moe.ids = nullptr;
            g_moe.ids_map = nullptr;
        }
        if (g_moe.wts != nullptr) {
            vk_buf_free((touka_buf_t)g_moe.wts);
            g_moe.wts = nullptr;
        }
        void *map = nullptr;
        g_moe.ids = (uint32_t *)moe_scratch_alloc(top_k * sizeof(uint32_t), true, &map);
        if (g_moe.ids == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        map = nullptr;
        g_moe.wts = (float *)moe_scratch_alloc(top_k * sizeof(float), false, &map);
        if (g_moe.wts == nullptr) {
            return TOUKA_ERR_NOMEM;
        }
        // SSBO bindings carry TOUKA_VK_HDR_BYTES offset; the mapped view must
        // point at the payload, not the raw host_map base.
        g_moe.ids_map = (void *)((unsigned char *)((struct touka_buf_s *)g_moe.ids)->host_map +
                                 TOUKA_VK_HDR_BYTES);
        g_moe.top_k_cap = top_k;
    }
    return TOUKA_OK;
}

// Shared descriptor pool for every kernel.
static VkDescriptorPool g_desc_pool = VK_NULL_HANDLE;

static touka_status_t desc_pool_get(void) {
    if (g_desc_pool != VK_NULL_HANDLE) {
        return TOUKA_OK;
    }
    const VkDescriptorPoolSize pool_size = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 4u * 256u,
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 256,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    const VkResult r = vkCreateDescriptorPool(g.device, &dpci, nullptr, &g_desc_pool);
    return r != VK_SUCCESS ? vk_err("vkCreateDescriptorPool", r) : TOUKA_OK;
}

// Cross-stage memory dependency for the batched stream model.
static void stream_barrier(uint32_t stream, VkAccessFlags src_access, VkAccessFlags dst_access,
                           VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    const VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
    };
    vkCmdPipelineBarrier(g.cmd[stream], src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

static touka_status_t kernel_dispatch(vk_kernel_t *k, const VkBuffer *bufs, uint32_t n_bufs,
                                      const void *push, uint32_t push_size, uint32_t grid_x,
                                      uint32_t stream_id) {
    touka_status_t st = desc_pool_get();
    if (st != TOUKA_OK) {
        return st;
    }
    VkDescriptorSet set = nullptr;
    const VkDescriptorSetAllocateInfo dai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = g_desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &k->set_layout,
    };
    VkResult r = vkAllocateDescriptorSets(g.device, &dai, &set);
    if (r == VK_ERROR_OUT_OF_POOL_MEMORY) {
        vkResetDescriptorPool(g.device, g_desc_pool, 0);
        r = vkAllocateDescriptorSets(g.device, &dai, &set);
    }
    if (r != VK_SUCCESS) {
        return vk_err("vkAllocateDescriptorSets", r);
    }
    VkDescriptorBufferInfo infos[8];
    VkWriteDescriptorSet writes[8];
    for (uint32_t i = 0; i < n_bufs; i++) {
        infos[i] = (VkDescriptorBufferInfo){.buffer = bufs[i],
                                            .offset = TOUKA_VK_HDR_BYTES,
                                            .range = VK_WHOLE_SIZE};
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i]};
    }
    vkUpdateDescriptorSets(g.device, n_bufs, writes, 0, nullptr);

    st = stream_begin(stream_id);
    if (st != TOUKA_OK) {
        return st;
    }
    vkCmdBindPipeline(g.cmd[stream_id], VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);
    vkCmdBindDescriptorSets(g.cmd[stream_id], VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline_layout,
                            0, 1, &set, 0, nullptr);
    if (push != nullptr && push_size > 0) {
        vkCmdPushConstants(g.cmd[stream_id], k->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           push_size, push);
    }
    vkCmdDispatch(g.cmd[stream_id], grid_x, 1, 1);
    return TOUKA_OK;
}

static touka_status_t kernel_init(vk_kernel_t *k, const unsigned char *spv, size_t spv_size,
                                  uint32_t n_bindings, uint32_t push_size, uint32_t local_size) {
    if (k->pipeline != VK_NULL_HANDLE) {
        return TOUKA_OK; // already ready
    }
    const VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_size,
        .pCode = (const uint32_t *)spv,
    };
    VkResult r = vkCreateShaderModule(g.device, &smci, nullptr, &k->module);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateShaderModule", r);
    }
    VkDescriptorSetLayoutBinding binds[8];
    for (uint32_t i = 0; i < n_bindings; i++) {
        binds[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = nullptr,
        };
    }
    const VkDescriptorSetLayoutCreateInfo slci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = n_bindings,
        .pBindings = binds,
    };
    r = vkCreateDescriptorSetLayout(g.device, &slci, nullptr, &k->set_layout);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateDescriptorSetLayout", r);
    }
    const VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = push_size};
    const VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &k->set_layout,
        .pushConstantRangeCount = push_size > 0 ? 1 : 0,
        .pPushConstantRanges = push_size > 0 ? &pc_range : nullptr,
    };
    r = vkCreatePipelineLayout(g.device, &plci, nullptr, &k->pipeline_layout);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreatePipelineLayout", r);
    }
    const VkSpecializationMapEntry spec_entry = {
        .constantID = 0,
        .offset = 0,
        .size = sizeof(uint32_t),
    };
    const VkSpecializationInfo spec_info = {
        .mapEntryCount = 1,
        .pMapEntries = &spec_entry,
        .dataSize = sizeof(uint32_t),
        .pData = &local_size,
    };
    const VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = k->module,
                  .pName = "main",
                  .pSpecializationInfo = &spec_info},
        .layout = k->pipeline_layout,
    };
    r = vkCreateComputePipelines(g.device, nullptr, 1, &cpci, nullptr, &k->pipeline);
    if (r != VK_SUCCESS) {
        return vk_err("vkCreateComputePipelines", r);
    }
    return TOUKA_OK;
}

static void kernel_teardown(vk_kernel_t *k) {
    if (k->pipeline == VK_NULL_HANDLE) {
        return;
    }
    vkDestroyPipeline(g.device, k->pipeline, nullptr);
    vkDestroyPipelineLayout(g.device, k->pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(g.device, k->set_layout, nullptr);
    vkDestroyShaderModule(g.device, k->module, nullptr);
    memset(k, 0, sizeof(*k));
}

static vk_kernel_t g_gemv = {0};
static vk_kernel_t g_gemm = {0};
static vk_kernel_t g_attn = {0};
static vk_kernel_t g_router = {0};
static vk_kernel_t g_act = {0};
static vk_kernel_t g_reduce = {0};

static void vk_kernels_teardown(void) {
    kernel_teardown(&g_gemv);
    kernel_teardown(&g_gemm);
    kernel_teardown(&g_attn);
    kernel_teardown(&g_router);
    kernel_teardown(&g_act);
    kernel_teardown(&g_reduce);
    if (g_desc_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(g.device, g_desc_pool, nullptr);
        g_desc_pool = VK_NULL_HANDLE;
    }
    if (g_moe.act != nullptr) {
        vk_buf_free((touka_buf_t)g_moe.act);
        g_moe.act = nullptr;
    }
    if (g_moe.acc != nullptr) {
        vk_buf_free((touka_buf_t)g_moe.acc);
        g_moe.acc = nullptr;
    }
    if (g_moe.ids != nullptr) {
        vk_buf_free((touka_buf_t)g_moe.ids);
        g_moe.ids = nullptr;
        g_moe.ids_map = nullptr;
    }
    if (g_moe.wts != nullptr) {
        vk_buf_free((touka_buf_t)g_moe.wts);
        g_moe.wts = nullptr;
    }
    memset(&g_moe, 0, sizeof(g_moe));
}

// ---- embedded SPIR-V (C23 #embed) ------------------------------------------------------

#if TOUKA_VK_HAS_GEMV_SHADER
alignas(32) static const unsigned char spv_trellis_gemv[] = {
#embed "generated/trellis_gemv.spv"
};
static_assert(sizeof(spv_trellis_gemv) > 64, "trellis_gemv.spv empty (#embed broken)");
#endif
#if TOUKA_VK_HAS_GEMM_SHADER
alignas(32) static const unsigned char spv_prefill_gemm[] = {
#embed "generated/prefill_gemm.spv"
};
static_assert(sizeof(spv_prefill_gemm) > 64, "prefill_gemm.spv empty (#embed broken)");
#endif
#if TOUKA_VK_HAS_ATTN_SHADER
alignas(32) static const unsigned char spv_attn_gqa3[] = {
#embed "generated/attn_gqa3.spv"
};
static_assert(sizeof(spv_attn_gqa3) > 64, "attn_gqa3.spv empty (#embed broken)");
#endif
#if TOUKA_VK_HAS_MOE_SHADER
alignas(32) static const unsigned char spv_moe_router[] = {
#embed "generated/moe_router.spv"
};
alignas(32) static const unsigned char spv_moe_act[] = {
#embed "generated/moe_act.spv"
};
alignas(32) static const unsigned char spv_moe_reduce[] = {
#embed "generated/moe_reduce.spv"
};
static_assert(sizeof(spv_moe_router) > 64, "moe_router.spv empty");
static_assert(sizeof(spv_moe_act) > 64, "moe_act.spv empty");
static_assert(sizeof(spv_moe_reduce) > 64, "moe_reduce.spv empty");
#endif

// barrier: pending host->device copies must be visible to compute, and compute
// writes must be visible to later compute (same queue, no implicit ordering).
static void barrier_to_compute(uint32_t stream) {
    stream_barrier(stream, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

static void barrier_compute_to_compute(uint32_t stream) {
    stream_barrier(stream, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

static void barrier_compute_to_transfer(uint32_t stream) {
    stream_barrier(stream, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
}

// ---- compute kernels: op implementations ---------------------------------------------

#if TOUKA_VK_HAS_GEMV_SHADER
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
    st = kernel_init(&g_gemv, spv_trellis_gemv, sizeof(spv_trellis_gemv), 3, 2u * sizeof(uint32_t), g_tune.gemv);
    if (st != TOUKA_OK) {
        return st;
    }
    touka_status_t sb = stream_begin(stream_id);
    if (sb != TOUKA_OK) {
        return sb;
    }
    barrier_to_compute(stream_id);
    const VkBuffer bufs[3] = {((struct touka_buf_s *)out)->buf, ((struct touka_buf_s *)w_packed)->buf,
                              ((struct touka_buf_s *)x)->buf};
    const uint32_t pc[2] = {M, K};
    return kernel_dispatch(&g_gemv, bufs, 3, pc, sizeof(pc), (M + g_tune.gemv - 1u) / g_tune.gemv, stream_id);
}
#else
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
#endif

#if TOUKA_VK_HAS_GEMM_SHADER
static touka_status_t vk_prefill_gemm_idot(touka_buf_t out, touka_buf_t w_packed, touka_buf_t x_q8,
                                           uint32_t M, uint32_t N, uint32_t K,
                                           uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("gemm: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (M == 0 || N == 0 || K == 0) {
        set_err("gemm: degenerate dims (M=%u N=%u K=%u)", M, N, K);
        return TOUKA_ERR_INVALID_ARG;
    }
    const size_t w_bytes = (size_t)M * K * sizeof(float);
    const size_t x_bytes = (size_t)N * K * sizeof(float);
    const size_t o_bytes = (size_t)N * M * sizeof(float);
    touka_status_t st = buf_check(out, 0, o_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(w_packed, 0, w_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = buf_check(x_q8, 0, x_bytes);
    if (st != TOUKA_OK) {
        return st;
    }
    st = kernel_init(&g_gemm, spv_prefill_gemm, sizeof(spv_prefill_gemm), 3, 3u * sizeof(uint32_t), g_tune.gemm);
    if (st != TOUKA_OK) {
        return st;
    }
    touka_status_t sb = stream_begin(stream_id);
    if (sb != TOUKA_OK) {
        return sb;
    }
    barrier_to_compute(stream_id);
    const VkBuffer bufs[3] = {((struct touka_buf_s *)out)->buf,
                              ((struct touka_buf_s *)w_packed)->buf,
                              ((struct touka_buf_s *)x_q8)->buf};
    const uint32_t pc[3] = {M, N, K};
    return kernel_dispatch(&g_gemm, bufs, 3, pc, sizeof(pc),
                           ((uint32_t)((size_t)N * M + g_tune.gemm - 1u)) / g_tune.gemm, stream_id);
}
#else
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
    set_err("prefill_gemm_idot: built without glslc (no embedded SPIR-V)");
    return TOUKA_ERR_UNSUPPORTED;
}
#endif

#if TOUKA_VK_HAS_ATTN_SHADER
static touka_status_t vk_attn_k8v4_gqa3(touka_buf_t out, touka_buf_t q, touka_buf_t k_cache,
                                        touka_buf_t v_cache, uint32_t num_kv_heads,
                                        uint32_t head_dim, uint32_t seq_len, uint32_t window_size,
                                        bool is_global, uint32_t stream_id) {
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("attn: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (num_kv_heads == 0 || head_dim == 0 || seq_len == 0) {
        set_err("attn: degenerate geometry (kv=%u D=%u S=%u)", num_kv_heads, head_dim, seq_len);
        return TOUKA_ERR_INVALID_ARG;
    }
    // The fused shader keeps D accumulators in invocation-local registers
    // (MAX_D = 256); reject larger heads instead of silently skipping work.
    if (head_dim > 256u) {
        set_err("attn: head_dim %u exceeds shader MAX_D=256", head_dim);
        return TOUKA_ERR_INVALID_ARG;
    }
    if (!is_global && window_size == 0) {
        set_err("attn: sliding layer requires window_size > 0");
        return TOUKA_ERR_INVALID_ARG;
    }
    const uint32_t hq = num_kv_heads * 3u;
    const size_t q_bytes = (size_t)hq * head_dim * sizeof(float);
    const size_t kv_bytes = (size_t)num_kv_heads * seq_len * head_dim * sizeof(float);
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
    st = kernel_init(&g_attn, spv_attn_gqa3, sizeof(spv_attn_gqa3), 4, 4u * sizeof(uint32_t), g_tune.attn);
    if (st != TOUKA_OK) {
        return st;
    }
    const uint32_t start = is_global ? 0u : (seq_len > window_size ? seq_len - window_size : 0u);
    touka_status_t bst = stream_begin(stream_id);
    if (bst != TOUKA_OK) {
        return bst;
    }
    barrier_to_compute(stream_id);
    const VkBuffer bufs[4] = {((struct touka_buf_s *)q)->buf, ((struct touka_buf_s *)k_cache)->buf,
                              ((struct touka_buf_s *)v_cache)->buf,
                              ((struct touka_buf_s *)out)->buf};
    const uint32_t pc[4] = {num_kv_heads, head_dim, seq_len, start};
    return kernel_dispatch(&g_attn, bufs, 4, pc, sizeof(pc), (hq + g_tune.attn - 1u) / g_tune.attn, stream_id);
}
#else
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
    set_err("attn_k8v4_gqa3: built without glslc (no embedded SPIR-V)");
    return TOUKA_ERR_UNSUPPORTED;
}
#endif

#if TOUKA_VK_HAS_MOE_SHADER
static touka_status_t vk_trellis_moe_fused(touka_buf_t hidden, touka_buf_t router_logits,
                                           const touka_buf_t *expert_ptrs,
                                           const uint32_t *active_ids, uint32_t top_k,
                                           uint32_t hidden_size, uint32_t intermediate_size,
                                           uint32_t layer_idx, uint32_t stream_id) {
    (void)layer_idx;
    if (stream_id >= TOUKA_VK_MAX_STREAMS) {
        set_err("moe: stream %u exceeds cap %u", stream_id, TOUKA_VK_MAX_STREAMS);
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
    const size_t e_bytes = 3u * H * I * sizeof(float);
    touka_status_t st = buf_check(hidden, 0, H * sizeof(float));
    if (st != TOUKA_OK) {
        return st;
    }
    for (uint32_t k = 0; k < top_k; k++) {
        st = buf_check(router_logits, (size_t)active_ids[k] * sizeof(float), sizeof(float));
        if (st != TOUKA_OK) {
            return st; // router index out of range
        }
        st = buf_check(expert_ptrs[k], 0, e_bytes);
        if (st != TOUKA_OK) {
            return st;
        }
    }
    st = moe_ensure_scratch(hidden_size, intermediate_size, top_k);
    if (st != TOUKA_OK) {
        return st;
    }
    st = kernel_init(&g_router, spv_moe_router, sizeof(spv_moe_router), 3, sizeof(uint32_t), 1);
    if (st != TOUKA_OK) {
        return st;
    }
    st = kernel_init(&g_act, spv_moe_act, sizeof(spv_moe_act), 3, 2u * sizeof(uint32_t), g_tune.moe_act);
    if (st != TOUKA_OK) {
        return st;
    }
    st = kernel_init(&g_reduce, spv_moe_reduce, sizeof(spv_moe_reduce), 4, 3u * sizeof(uint32_t), g_tune.moe_reduce);
    if (st != TOUKA_OK) {
        return st;
    }

    touka_status_t bst = stream_begin(stream_id);
    if (bst != TOUKA_OK) {
        return bst;
    }
    barrier_to_compute(stream_id);
    // stage host routing ids via the mapped host-visible scratch buffer
    memcpy(g_moe.ids_map, active_ids, top_k * sizeof(uint32_t));
    // zero the accumulator (fill is a TRANSFER op; ordered in-stream)
    vkCmdFillBuffer(g.cmd[stream_id], ((struct touka_buf_s *)g_moe.acc)->buf, TOUKA_VK_HDR_BYTES,
                    H * sizeof(float), 0);
    barrier_to_compute(stream_id);

    const VkBuffer logit_buf = ((struct touka_buf_s *)router_logits)->buf;
    const VkBuffer ids_buf = ((struct touka_buf_s *)g_moe.ids)->buf;
    const VkBuffer wts_buf = ((struct touka_buf_s *)g_moe.wts)->buf;
    const VkBuffer acc_buf = ((struct touka_buf_s *)g_moe.acc)->buf;
    const VkBuffer act_buf = ((struct touka_buf_s *)g_moe.act)->buf;
    const VkBuffer hid_buf = ((struct touka_buf_s *)hidden)->buf;

    // router: wts = softmax(logits[ids])
    {
        const VkBuffer bufs[3] = {logit_buf, ids_buf, wts_buf};
        const uint32_t pc_router[1] = {top_k};
        bst = kernel_dispatch(&g_router, bufs, 3, pc_router, sizeof(pc_router), 1, stream_id);
        if (bst != TOUKA_OK) {
            return bst;
        }
    }
    barrier_compute_to_compute(stream_id);
    for (uint32_t k = 0; k < top_k; k++) {
        const VkBuffer expert_buf = ((struct touka_buf_s *)expert_ptrs[k])->buf;
        const VkBuffer act_bufs[3] = {expert_buf, hid_buf, act_buf};
        const uint32_t pc_act[2] = {hidden_size, intermediate_size};
        bst = kernel_dispatch(&g_act, act_bufs, 3, pc_act, sizeof(pc_act),
                              (intermediate_size + g_tune.moe_act - 1u) / g_tune.moe_act, stream_id);
        if (bst != TOUKA_OK) {
            return bst;
        }
        barrier_compute_to_compute(stream_id);
        const VkBuffer red_bufs[4] = {expert_buf, act_buf, acc_buf, wts_buf};
        const uint32_t pc_red[3] = {hidden_size, intermediate_size, k};
        bst = kernel_dispatch(&g_reduce, red_bufs, 4, pc_red, sizeof(pc_red),
                              (hidden_size + g_tune.moe_reduce - 1u) / g_tune.moe_reduce, stream_id);
        if (bst != TOUKA_OK) {
            return bst;
        }
        barrier_compute_to_compute(stream_id);
    }
    barrier_compute_to_transfer(stream_id);
    return record_copy(stream_id, acc_buf, hid_buf, H * sizeof(float));
}
#else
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
    set_err("trellis_moe_fused: built without glslc (no embedded SPIR-V)");
    return TOUKA_ERR_UNSUPPORTED;
}
#endif

static touka_status_t vk_l18_hybrid_memory(touka_buf_t residual, touka_buf_t pkm_flash,
                                           touka_buf_t tree_flash, uint32_t token_pos,
                                           uint32_t stream_id) {
    (void)residual;
    (void)pkm_flash;
    (void)tree_flash;
    (void)token_pos;
    (void)stream_id;
    set_err("l18_hybrid_memory: not implemented (blocked on the real l18_memory_flash.bin layout)");
    return TOUKA_ERR_UNSUPPORTED;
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
