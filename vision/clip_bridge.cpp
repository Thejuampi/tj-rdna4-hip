#include "bridge.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"
#include "ggml-impl.h"
#include "clip-model.h"

size_t rv_device_chunk_bytes(ggml_backend_sched_t, int);

namespace rv {
// Bound the shared staging allocation even for large attention masks. This
// graph uses synchronous contiguous tensor transfers and no backend splits.
constexpr size_t transfer_bytes = 1u << 20;
static void upload(ggml_tensor *t, const void *data, size_t offset, size_t bytes) {
    for (size_t i = 0; i < bytes; i += transfer_bytes)
        ggml_backend_tensor_set(t, static_cast<const uint8_t *>(data) + i, offset + i,
                                std::min(transfer_bytes, bytes - i));
}
static void download(const ggml_tensor *t, void *data, size_t offset, size_t bytes) {
    for (size_t i = 0; i < bytes; i += transfer_bytes)
        ggml_backend_tensor_get(t, static_cast<uint8_t *>(data) + i, offset + i,
                                std::min(transfer_bytes, bytes - i));
}
void verify_nodes(clip_ctx *, ggml_backend_sched_t, ggml_cgraph *);
static void clip_log(ggml_log_level level, const char *message, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) std::fputs(message, stderr);
}
// Upstream stores pixel counts in signed 32-bit fields.
static clip_hparams &checked_limits(clip_hparams &hp) {
    const int64_t side = int64_t(hp.patch_size) * hp.n_merge;
    require(side > 0 && side <= max_side &&
            std::max(hp.custom_image_min_tokens, hp.custom_image_max_tokens) <= INT_MAX / (side * side),
            RV_ERR_ARGUMENT, "Image token limits overflow the projector pixel range");
    return hp;
}
}
#define ggml_backend_tensor_set rv::upload
#define ggml_backend_tensor_get rv::download
#include "clip.inc"
#undef ggml_backend_tensor_get
#undef ggml_backend_tensor_set

namespace rv {
namespace {
void verify_device(clip_ctx *ctx, const rv_config &c) {
    if (c.device == RV_DEVICE_GPU) {
        verify_vulkan(ctx->backend, c);
        require(!ggml_backend_buft_is_host(ctx->backend_buft.front()), RV_ERR_DEVICE,
                "Vulkan selected a host weight buffer");
    } else {
        require(ctx->backend == ctx->backend_cpu && ggml_backend_is_cpu(ctx->backend) &&
                ctx->backend_ptrs.size() == 1, RV_ERR_DEVICE, "Expected a CPU-only projector");
    }
}

ggml_cgraph *graph_for(clip_ctx *ctx, const clip_image_f32_batch &batch) {
    require(!batch.entries.empty(), RV_ERR_MODEL, "Empty vision batch");
    auto *g = clip_get_graph_builder(ctx, batch)->build();
    require(g && g->n_nodes > 0 && g->n_nodes + g->n_leafs <= ctx->max_nodes,
            RV_ERR_MODEL, "Invalid or oversized vision graph");
    auto *last = ggml_graph_node(g, -1);
    require(last->type == GGML_TYPE_F32 && last->ne[0] == clip_n_mmproj_embd(ctx) &&
            last->ne[1] == clip_n_output_tokens(ctx, &batch.entries[0]) && ggml_is_contiguous(last),
            RV_ERR_INCOMPATIBLE, "Projector graph has unexpected output shape or type");
    return g;
}

template<class F>
void each_weight(clip_ctx *ctx, F fn) {
    auto *data = ctx->ctx_data.get();
    for (auto *t = ggml_get_first_tensor(data); t; t = ggml_get_next_tensor(data, t)) fn(t);
}

uint64_t weight_storage(clip_ctx *ctx, uint64_t logical) {
    if (ctx->backend == ctx->backend_cpu) return logical;
    auto *type = ctx->backend_buft.front();
    const size_t align = ggml_backend_buft_get_alignment(type);
    const size_t limit = ggml_backend_buft_get_max_size(type);
    uint64_t group = 0, total = 0;
    each_weight(ctx, [&](ggml_tensor *t) {
        uint64_t bytes = add(ggml_backend_buft_get_alloc_size(type, t), align - 1) & ~(align - 1);
        if (group && add(group, bytes) > limit) {
            total = add(total, vulkan_bytes(ctx->backend, group));
            group = 0;
        }
        group = add(group, bytes);
    });
    return add(total, vulkan_bytes(ctx->backend, group));
}
} // namespace

void verify_nodes(clip_ctx *ctx, ggml_backend_sched_t sched, ggml_cgraph *g) {
    if (ctx->backend == ctx->backend_cpu) return;
    for (int i = 0; i < g->n_nodes; ++i) {
        auto *node = g->nodes[i];
        switch (node->op) {
            case GGML_OP_NONE: case GGML_OP_VIEW: case GGML_OP_RESHAPE:
            case GGML_OP_TRANSPOSE: case GGML_OP_PERMUTE: continue;
            default: break;
        }
        if (ggml_backend_sched_get_tensor_backend(sched, node) != ctx->backend) {
            throw failure(RV_ERR_DEVICE, std::string("Vulkan would fall back to CPU for ") + ggml_op_desc(node));
        }
    }
}

clip_ctx *open_clip(const rv_config &c, rv_info &info, plan &p) {
    clip_model_loader loader(c.path_utf8);
    require(loader.has_vision, RV_ERR_MODEL, "GGUF contains no vision encoder");
    std::string name;
    loader.get_string(KEY_PROJ_TYPE, name, false);
    if (name.empty()) loader.get_string(KEY_VISION_PROJ_TYPE, name);
    require(!name.empty() && name.size() < sizeof(info.projector_name), RV_ERR_MODEL, "Invalid projector type");
    std::memcpy(info.projector_name, name.c_str(), name.size() + 1);

    clip_context_params params{};
    params.no_alloc = true;
    params.use_gpu = c.device == RV_DEVICE_GPU;
    params.image_min_tokens = c.image_min_tokens;
    params.image_max_tokens = c.image_max_tokens;
    params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<clip_ctx> ctx;
    try {
        ctx = std::make_unique<clip_ctx>(params, params.use_gpu ? vulkan_index(c) : -1);
    } catch (const std::runtime_error &ex) {
        throw failure(RV_ERR_DEVICE, ex.what());
    }
    verify_device(ctx.get(), c);
    require(ctx->sched != nullptr, RV_ERR_ALLOCATION, "Cannot create projector scheduler");
    ggml_backend_cpu_set_n_threads(ctx->backend_cpu, c.threads);
    loader.load_hparams(ctx->model, CLIP_MODALITY_VISION);
    const auto &hp = ctx->model.hparams;
    require(hp.patch_size > 0 && hp.n_merge > 0 && hp.n_embd > 0 && hp.n_layer >= 0 &&
            hp.image_size >= 0, RV_ERR_MODEL, "Invalid vision dimensions");
    loader.load_tensors(*ctx);
    auto &model = ctx->model;
    if (model.proj_type == PROJECTOR_TYPE_MUSE_GLIMMER) {
        auto *w = model.patch_embeddings_0;
        require(w && model.position_embeddings && hp.n_head > 0 && hp.n_layer > 0 &&
                w->ne[0] == hp.patch_size && w->ne[1] == hp.patch_size &&
                w->ne[2] == 3 && w->ne[3] == hp.n_embd && hp.n_merge == 2 &&
                (!model.patch_embeddings_1 || ggml_are_same_shape(w, model.patch_embeddings_1)),
                RV_ERR_MODEL, "Incompatible spatial or temporal patch dimensions");
    }
    info.output_width = clip_n_mmproj_embd(ctx.get());
    require(info.output_width == c.input_width, RV_ERR_INCOMPATIBLE, "Projector output and decoder input widths differ");
    info.actual_device = ctx->backend == ctx->backend_cpu ? RV_DEVICE_CPU : RV_DEVICE_GPU;
    ctx->ctx_gguf = std::move(loader.ctx_gguf);
    auto *type = ctx->backend_buft.front();
    p.weights = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx->ctx_data.get(), type);
    require(p.weights > 0, RV_ERR_MODEL, "No projector weights");
    ctx->buf.reset(ggml_backend_buft_alloc_buffer(type, 0));
    require(ctx->buf != nullptr, RV_ERR_ALLOCATION, "Cannot create dummy weight buffer");
    ggml_backend_buffer_set_usage(ctx->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    each_weight(ctx.get(), [&](ggml_tensor *t) {
        t->buffer = ctx->buf.get();
        if (params.use_gpu) p.upload = std::max<uint64_t>(p.upload, std::min(ggml_nbytes(t), transfer_bytes));
    });
    loader.init_ctx(*ctx);
    return ctx.release();
}

workspace measure(clip_ctx *ctx, const clip_image_f32_batch &batch, uint32_t threads) {
    const bool gpu = ctx->backend != ctx->backend_cpu;
    auto *g = graph_for(ctx, batch);
    // Pick one attention implementation for both measurement and execution.
    if (ctx->flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
        for (int i = 0; i < g->n_nodes; ++i) {
            if (g->nodes[i]->op == GGML_OP_FLASH_ATTN_EXT && !ggml_backend_supports_op(ctx->backend, g->nodes[i])) {
                require(ctx->no_alloc, RV_ERR_DEVICE, "Flash attention unsupported for this image shape");
                ctx->flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
                g = graph_for(ctx, batch);
                break;
            }
        }
    }

    workspace result;
    result.output = ggml_nbytes(ggml_graph_node(g, -1));
    result.staging = result.output;
    // Includes dense attention masks and position/permutation vectors, as
    // well as planar RGB. These host copies are separate from graph storage.
    for (int i = 0; i < g->n_leafs; ++i) {
        const auto *t = g->leafs[i];
        if (t->flags & GGML_TENSOR_FLAG_INPUT) {
            result.inputs = add(result.inputs, ggml_nbytes(t));
            result.staging = std::max<uint64_t>(result.staging, ggml_nbytes(t));
        }
    }
    if (gpu) {
        result.staging = std::min<uint64_t>(result.staging, transfer_bytes);
        for (int i = 0; i < g->n_nodes; ++i) {
            auto *node = g->nodes[i];
            if (!ggml_backend_supports_op(ctx->backend, node))
                throw failure(RV_ERR_DEVICE, std::string("Vulkan cannot execute ") + ggml_op_desc(node));
        }
        result.scratch = measure_vulkan(ctx->backend, g);
    } else {
        result.work = ggml_graph_plan(g, threads, nullptr).work_size;
    }

    // reserve_size frees the scheduler's old buffers. Never use the live
    // scheduler here, including when checking a request after activation.
    ggml_backend_sched_ptr sizing(ggml_backend_sched_new(ctx->backend_ptrs.data(), ctx->backend_buft.data(),
        static_cast<int>(ctx->backend_ptrs.size()), ctx->max_nodes, false, true));
    require(sizing != nullptr, RV_ERR_ALLOCATION, "Cannot create measurement scheduler");
    size_t sizes[2]{};
    ggml_backend_sched_reserve_size(sizing.get(), g, sizes);
    verify_nodes(ctx, sizing.get(), g);
    result.cpu = sizes[gpu ? 1 : 0];
    result.device = gpu ? sizes[0] : 0;
    if (gpu) {
        uint64_t logical = 0;
        for (int i = 0; auto n = rv_device_chunk_bytes(sizing.get(), i); ++i) {
            logical = add(logical, n);
            result.device_alloc = add(result.device_alloc, vulkan_bytes(ctx->backend, n));
        }
        require(logical == result.device, RV_ERR_MEMORY_BOUND, "Incomplete Vulkan graph allocation plan");
    }
    require(sizes[0] != 0, RV_ERR_MEMORY_BOUND, "Empty vision graph reservation");
    return result;
}

void check_shape(clip_ctx *ctx, const plan &p, const clip_image_f32_batch &batch, uint32_t threads) {
    const auto s = measure(ctx, batch, threads);
    const auto &m = p.peak;
    check_bound(s.device, m.device, "Image exceeds Vulkan workspace");
    check_bound(s.device_alloc, m.device_alloc, "Image exceeds aligned Vulkan workspace");
    check_bound(s.cpu, m.cpu, "Image exceeds host graph workspace");
    check_bound(s.work, m.work, "Image exceeds CPU work buffer");
    check_bound(s.inputs, m.inputs, "Image exceeds input and mask buffers");
    check_bound(s.output, m.output, "Image exceeds projected output");
    check_bound(s.staging, m.staging, "Image exceeds staging capacity");
    check_bound(s.scratch.x, m.scratch.x, "Image exceeds Vulkan X scratch");
    check_bound(s.scratch.y, m.scratch.y, "Image exceeds Vulkan Y scratch");
    check_bound(s.scratch.split, m.scratch.split, "Image exceeds Vulkan split-K scratch");
}

void activate(clip_ctx *ctx, const rv_config &c, const plan &p, const clip_image_f32_batch &batch,
              const clip_image_f32_batch &host_peak) {
    verify_device(ctx, c);
    // Use the file inspected by the loader even if the path was replaced.
    auto fin = std::move(ctx->weights_file);
    require(fin.good(), RV_ERR_MODEL, "Cannot read probed projector");
    auto *type = ctx->backend_buft.front();
    each_weight(ctx, [](ggml_tensor *t) { t->buffer = nullptr; });
    ctx->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_data.get(), type));
    require(ctx->buf && ggml_backend_buffer_get_size(ctx->buf.get()) == p.weights,
            RV_ERR_ALLOCATION, "Projector weight allocation differs from probe");
    ggml_backend_buffer_set_usage(ctx->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto *metadata = ctx->ctx_gguf.get();
    std::vector<uint8_t> upload(p.upload);
    each_weight(ctx, [&](ggml_tensor *t) {
        require(t->buffer && t->data && ggml_backend_buffer_get_type(t->buffer) == type,
                RV_ERR_DEVICE, "Weight allocated on the wrong backend");
        auto id = gguf_find_tensor(metadata, t->name);
        require(id >= 0 && gguf_get_tensor_size(metadata, id) == ggml_nbytes(t),
                RV_ERR_MODEL, "Projector tensor metadata mismatch");
        fin.seekg(add(gguf_get_data_offset(metadata), gguf_get_tensor_offset(metadata, id)));
        if (c.device == RV_DEVICE_CPU) {
            fin.read(static_cast<char *>(t->data), ggml_nbytes(t));
            require(fin.good(), RV_ERR_MODEL, "Truncated projector weight");
        } else {
            for (size_t offset = 0; offset < ggml_nbytes(t);) {
                size_t n = std::min(upload.size(), ggml_nbytes(t) - offset);
                fin.read(reinterpret_cast<char *>(upload.data()), n);
                require(fin.good(), RV_ERR_MODEL, "Truncated projector upload");
                ggml_backend_tensor_set(t, upload.data(), offset, n);
                offset += n;
            }
        }
    });
    std::vector<uint8_t>().swap(upload);
    ctx->no_alloc = false;
    auto reserve = [&](const clip_image_f32_batch &shape) {
        check_shape(ctx, p, shape, c.threads);
        require(ggml_backend_sched_reserve(ctx->sched.get(), graph_for(ctx, shape)),
                RV_ERR_ALLOCATION, "Projector graph allocation failed");
    };
    reserve(batch);
    if (c.device == RV_DEVICE_GPU) {
        // The largest set of host inputs can occur on a different tile grid.
        if (ggml_backend_sched_get_buffer_size(ctx->sched.get(), ctx->backend_cpu) < p.peak.cpu)
            reserve(host_peak);
        require(ggml_backend_sched_get_buffer_size(ctx->sched.get(), ctx->backend) == p.peak.device,
                RV_ERR_ALLOCATION, "Vulkan workspace reservation mismatch");
        reserve_vulkan(ctx->backend, p.peak.scratch, std::max(p.upload, p.peak.staging));
    }
    require(ggml_backend_sched_get_buffer_size(ctx->sched.get(), ctx->backend_cpu) == p.peak.cpu,
            RV_ERR_ALLOCATION, "CPU graph reservation mismatch");
    verify_device(ctx, c);
    ctx->is_allocated = true;
}

void memory_info(clip_ctx *ctx, const rv_config &c, const plan &p, rv_info &info) {
    const auto &s = p.peak;
    auto &weights = info.weights;
    auto &peak = info.compute_peak;
    if (c.device == RV_DEVICE_GPU) {
        weights.vram_local = weight_storage(ctx, p.weights);
        peak.vram_local = s.device_alloc;
        for (auto n : {s.scratch.x, s.scratch.y, s.scratch.split, uint64_t(1024)})
            peak.vram_local = add(peak.vram_local, vulkan_bytes(ctx->backend, n));
        peak.vram_nonlocal = vulkan_bytes(ctx->backend, std::max(s.staging, p.upload));
    } else {
        weights.host_ram = p.weights;
    }
    // Only one image is decoded at a time. Normalized tiles persist for the
    // request. The CPU backend retains work_data across subsequent requests.
    const uint64_t pixels = std::min<uint64_t>(c.max_image_pixels, max_side * max_side);
    const auto retained = mul(c.max_images, p.retained_per_image);
    const auto decode = decode_limit(pixels, c.max_image_bytes);
    const auto resize = add(mul(pixels, 6), mul(p.retained_per_image, 2));
    const auto encode = add(s.inputs, s.output);
    const auto request = add(retained, std::max({decode, resize, encode}));
    peak.host_ram = add(peak.vram_nonlocal, std::max(p.upload, add(add(s.cpu, s.work), request)));
    info.total_peak = {add(weights.vram_local, peak.vram_local),
                       add(weights.vram_nonlocal, peak.vram_nonlocal), add(weights.host_ram, peak.host_ram)};
}
} // namespace rv
