#pragma once

#include "vision_abi.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

struct clip_ctx;
struct clip_image_f32_batch;

namespace rv {
struct failure : std::runtime_error {
    int32_t code;
    uint64_t required, available;
    failure(int32_t code, const std::string &msg, uint64_t need = 0, uint64_t have = 0)
        : std::runtime_error(msg), code(code), required(need), available(have) {}
};

inline void require(bool ok, int32_t code, const char *msg) {
    if (!ok) throw failure(code, msg);
}

inline uint64_t add(uint64_t a, uint64_t b) {
    require(b <= UINT64_MAX - a, RV_ERR_MEMORY_BOUND, "Vision byte count overflow");
    return a + b;
}

inline uint64_t mul(uint64_t a, uint64_t b) {
    require(!a || b <= UINT64_MAX / a, RV_ERR_MEMORY_BOUND, "Vision size overflow");
    return a * b;
}

inline void check_bound(uint64_t need, uint64_t limit, const char *label) {
    if (need > limit) throw failure(RV_ERR_MEMORY_BOUND, label, need, limit);
}

struct vk_scratch {
    uint64_t x = 0, y = 0, split = 0;
    void include(const vk_scratch &s) {
        x = std::max(x, s.x);
        y = std::max(y, s.y);
        split = std::max(split, s.split);
    }
};

struct workspace {
    uint64_t device = 0, device_alloc = 0, cpu = 0, work = 0;
    uint64_t inputs = 0, staging = 0, output = 0;
    vk_scratch scratch;

    void include(const workspace &s) {
        device = std::max(device, s.device);
        device_alloc = std::max(device_alloc, s.device_alloc);
        cpu = std::max(cpu, s.cpu);
        work = std::max(work, s.work);
        inputs = std::max(inputs, s.inputs);
        staging = std::max(staging, s.staging);
        output = std::max(output, s.output);
        scratch.include(s.scratch);
    }
};

struct plan {
    uint64_t weights = 0, upload = 0;
    uint64_t retained_per_image = 0;
    workspace peak;
};

struct vulkan_lease {
    explicit vulkan_lease(bool enabled);
    ~vulkan_lease();
    vulkan_lease(const vulkan_lease &) = delete;
    vulkan_lease &operator=(const vulkan_lease &) = delete;
private:
    bool enabled;
};
int vulkan_index(const rv_config &c);
const char *vk_disable_f16() noexcept;
void verify_vulkan(ggml_backend_t backend, const rv_config &c);
vk_scratch measure_vulkan(ggml_backend_t backend, ggml_cgraph *graph);
uint64_t vulkan_bytes(ggml_backend_t backend, uint64_t size);
void reserve_vulkan(ggml_backend_t backend, const vk_scratch &s, uint64_t staging);

clip_ctx *open_clip(const rv_config &c, rv_info &info, plan &p);
workspace measure(clip_ctx *ctx, const clip_image_f32_batch &batch, uint32_t threads);
void activate(clip_ctx *ctx, const rv_config &c, const plan &p, const clip_image_f32_batch &batch,
              const clip_image_f32_batch &host_peak);
void check_shape(clip_ctx *ctx, const plan &p, const clip_image_f32_batch &batch, uint32_t threads);
void memory_info(clip_ctx *ctx, const rv_config &c, const plan &p, rv_info &info);

constexpr int max_side = 8192;
uint64_t decode_limit(uint64_t pixels, uint64_t bytes);
struct rgb_image {
    int width, height;
    struct deleter { void operator()(uint8_t *) const noexcept; };
    std::unique_ptr<uint8_t, deleter> data;
};
rgb_image inspect_image(const rv_config &c, rv_bytes bytes);
void decode_image(rgb_image &image, rv_bytes bytes);
} // namespace rv
