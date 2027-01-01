// Same translation unit as ggml's device mapping and scratch allocator. The
// archive still supplies the precompiled shaders and all other backend objects.
#include <atomic>
namespace rv { const char *vk_disable_f16() noexcept; }
#include "vulkan.inc"
#include "bridge.h"

namespace rv {
namespace {
std::mutex lease_mutex;
size_t leases = 0;
std::atomic<bool> vk_allow_f16{false};

bool matches(vk::PhysicalDevice pd, const rv_config &c) {
    vk::PhysicalDeviceIDProperties id{};
    vk::PhysicalDeviceProperties2 props{};
    props.pNext = &id;
    pd.getProperties2(&props);
    return id.deviceLUIDValid && id.deviceNodeMask == c.node_mask &&
           std::memcmp(id.deviceLUID.data(), c.adapter_luid, sizeof(c.adapter_luid)) == 0 &&
           (props.properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu ||
            props.properties.deviceType == vk::PhysicalDeviceType::eIntegratedGpu);
}

ggml_backend_vk_context *context(ggml_backend_t b) {
    require(ggml_backend_is_vk(b), RV_ERR_DEVICE, "Expected a Vulkan backend");
    return static_cast<ggml_backend_vk_context *>(b->context);
}

void measure_matrix(ggml_backend_vk_context *ctx, vk_scratch &sizes,
                    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst, bool disable_split_k) {
#include "matmul.inc"
    sizes.include({qx_needs_dequant ? x_sz : 0, qy_needs_dequant || quantize_y ? y_sz : 0,
                   split_k > 1 ? mul(d_sz, split_k) : 0});
}

void measure_vector(ggml_backend_vk_context *ctx, vk_scratch &sizes, const ggml_cgraph *cgraph, int node_idx) {
    auto *dst = cgraph->nodes[node_idx];
    auto *src0 = dst->src[0];
    auto *src1 = dst->src[1];
#include "matvec.inc"
    sizes.include({qx_needs_dequant ? x_sz : 0, qy_needs_dequant || quantize_y ? y_sz : 0, 0});
}

#include "dispatch.inc"

void measure_flash(ggml_backend_vk_context *ctx, vk_scratch &sizes, ggml_tensor *dst) {
    auto *q = dst->src[0];
    auto *k = dst->src[1];
    auto *v = dst->src[2];
    auto *mask = dst->src[3];
#include "flash.inc"
    sizes.include({0, use_mask_opt ? mask_opt_size : 0, split_k_size});
}
} // namespace

vulkan_lease::vulkan_lease(bool gpu) : enabled(gpu) {
    if (!enabled) return;
    std::lock_guard lock(lease_mutex);
    ++leases;
}

vulkan_lease::~vulkan_lease() {
    if (!enabled) return;
    std::lock_guard lock(lease_mutex);
    if (--leases || !vk_instance_initialized) return;
    // The pinned ggml backend normally keeps its devices for process life.
    // Both the buffer type and the shared staging buffer own the device.
    // Break these cycles before unloading the private Vulkan translation unit.
    for (auto &dev : vk_instance.devices) {
        if (!dev || !dev->device) continue;
        ggml_vk_destroy_buffer(dev->sync_staging);
        delete static_cast<ggml_backend_vk_buffer_type_context *>(dev->buffer_type.context);
        dev->buffer_type.context = nullptr;
    }
    for (auto &dev : vk_instance.devices)
        if (dev && (dev.use_count() != 1 || !dev->device)) return;
    for (auto &dev : vk_instance.devices) dev.reset();
    vk_instance.instance.destroy();
    vk_instance = {};
    vk_instance_initialized = false;
}

const char *vk_disable_f16() noexcept {
    return vk_allow_f16.load(std::memory_order_relaxed) ? nullptr : "1";
}

int vulkan_index(const rv_config &c) {
    require(c.has_adapter_luid == 1 && c.node_mask, RV_ERR_DEVICE, "GPU mode requires adapter LUID and node mask");
    vk_allow_f16.store((c.decoder_caps & RV_CAP_VK_ALLOW_F16) != 0, std::memory_order_relaxed);
    for (const auto *key : {"MTMD_BACKEND_DEVICE", "GGML_VK_PREFER_HOST_MEMORY", "GGML_VK_ALLOW_SYSMEM_FALLBACK",
                            "GGML_DISABLE_VULKAN"}) {
        if (std::getenv(key)) throw failure(RV_ERR_DEVICE, std::string("Conflicting environment variable ") + key);
    }
    const int count = ggml_backend_vk_get_device_count();
    require(count > 0, RV_ERR_DEVICE, "No available Vulkan GPU");
    auto physical = vk_instance.instance.enumeratePhysicalDevices();
    int selected = -1;
    for (int i = 0; i < count; ++i) {
        // ggml may reorder or filter devices. Its index is not a Vulkan ordinal.
        if (matches(physical.at(vk_instance.device_indices.at(i)), c)) {
            require(selected < 0, RV_ERR_DEVICE, "Ambiguous Vulkan adapter LUID and node mask");
            selected = i;
        }
    }
    require(selected >= 0, RV_ERR_DEVICE, "No Vulkan GPU matches the requested adapter LUID and node mask");
    return selected;
}

void verify_vulkan(ggml_backend_t backend, const rv_config &c) {
    auto &device = context(backend)->device;
    require(matches(device->physical_device, c) && !device->prefer_host_memory && !device->allow_sysmem_fallback,
            RV_ERR_DEVICE, "Vulkan device identity or memory policy mismatch");
}

vk_scratch measure_vulkan(ggml_backend_t backend, ggml_cgraph *graph) {
    auto *ctx = context(backend);
    vk_scratch sizes;
    for (int i = 0; i < graph->n_nodes; ++i) {
        auto *node = graph->nodes[i];
        switch (node->op) {
            case GGML_OP_MUL_MAT: measure_mat(ctx, sizes, graph, i); break;
            case GGML_OP_FLASH_ATTN_EXT: measure_flash(ctx, sizes, node); break;
            case GGML_OP_SOFT_MAX:
                if (node->ne[0] > 16384) {
                    const auto tmp = mul(mul((node->ne[0] + 511) / 512, ggml_nrows(node)), sizeof(float));
                    sizes.include({tmp, tmp, 0});
                }
                break;
            case GGML_OP_CUMSUM:
                if (node->ne[0] > 4096 && ggml_nrows(node) < ctx->device->shader_core_count)
                    sizes.include({0, 0, mul(ggml_nelements(node), sizeof(float))});
                break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K:
            case GGML_OP_MUL_MAT_ID:
                throw failure(RV_ERR_MEMORY_BOUND, std::string("Unbounded Vulkan workspace for ") + ggml_op_name(node->op));
            default: break;
        }
    }
    check_bound(std::max({sizes.x, sizes.y, sizes.split}), ctx->device->properties.limits.maxStorageBufferRange,
                "Vulkan scratch exceeds the storage buffer range");
    return sizes;
}

// Query requirements for an unbound VkBuffer. No device memory is allocated.
uint64_t vulkan_bytes(ggml_backend_t backend, uint64_t size) {
    if (!size) return 0;
    auto &device = context(backend)->device;
    vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer |
        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst;
    if (device->buffer_device_address) usage |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
    auto buffer = device->device.createBufferUnique(vk::BufferCreateInfo({}, size, usage));
    return device->device.getBufferMemoryRequirements(*buffer).size;
}

void reserve_vulkan(ggml_backend_t backend, const vk_scratch &sizes, uint64_t staging) {
    auto *ctx = context(backend);
    ctx->prealloc_size_x = sizes.x;
    ctx->prealloc_size_y = sizes.y;
    ctx->prealloc_size_split_k = sizes.split;
    ggml_vk_preallocate_buffers(ctx, nullptr);
    if (staging) ggml_vk_ensure_sync_staging_buffer(ctx->device, staging);
}
} // namespace rv
