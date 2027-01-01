#include "bridge.h"
#include "clip.h"
#include "clip-model.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

namespace rv {
rv_bytes bytes(const std::string &s) { return {reinterpret_cast<const uint8_t *>(s.data()), s.size()}; }

void validate_id(const rv_config &c, int32_t id) {
    require(id >= 0 && uint32_t(id) < c.vocabulary_size, RV_ERR_TOKENIZER,
            "Missing marker or token ID outside the decoder vocabulary");
}

std::vector<int32_t> tokenize(const rv_config &c, const std::string &text, bool special) {
    const uint32_t flags = special ? RV_PARSE_SPECIAL : 0;
    uint32_t count = 0;
    require(c.tokenize_cb(c.user, bytes(text), flags, nullptr, 0, &count) == RV_OK && count <= INT32_MAX,
            RV_ERR_TOKENIZER, "Cannot size tokenized text");
    std::vector<int32_t> ids(count);
    if (count) {
        require(c.tokenize_cb(c.user, bytes(text), flags, ids.data(), count, &count) == RV_OK && count == ids.size(),
                RV_ERR_TOKENIZER, "Tokenizer failed or changed its token count");
        for (int32_t id : ids) validate_id(c, id);
    }
    return ids;
}
} // namespace rv

#include "mtmd.inc"

struct rv_context {
    rv::vulkan_lease lease; // destroyed after scheduler, weights and backends
    rv_config config;
    std::string path;
    rv_info info{};
    rv::plan memory;
    std::unique_ptr<mtmd_context> mt;
    clip_image_f32_batch largest;
    clip_image_f32_batch host_peak;
    bool active = false;
    mtmd_input_chunks prompt;
    std::vector<rv_chunk> chunks;
    std::vector<float> output;

    explicit rv_context(const rv_config &c)
        : lease(c.device == RV_DEVICE_GPU), config(c), path(c.path_utf8) { config.path_utf8 = path.c_str(); }

    void clear() noexcept {
        prompt.entries.clear();
        chunks.clear();
        std::vector<float>().swap(output);
    }
};

namespace rv {
namespace {
int32_t error(rv_error *e, uint32_t phase, int32_t code, const char *msg,
              uint64_t need = 0, uint64_t have = 0) noexcept {
    if (e) {
        *e = {code, phase, need, have, {}};
        std::snprintf(e->message, sizeof(e->message), "%s", msg);
    }
    return code;
}

template<class F>
int32_t guarded(rv_error *e, uint32_t phase, int32_t fallback, F fn) noexcept {
    if (e) *e = {};
    try {
        fn();
        return RV_OK;
    } catch (const failure &f) {
        return error(e, phase, f.code, f.what(), f.required, f.available);
    } catch (const std::bad_alloc &) {
        return error(e, phase, RV_ERR_ALLOCATION, "Insufficient memory for vision operation");
    } catch (const std::exception &ex) {
        return error(e, phase, fallback, ex.what());
    } catch (...) {
        return error(e, phase, RV_ERR_INTERNAL, "Unknown vision error");
    }
}

void validate_config(const rv_config &c) {
    require(c.path_utf8 && *c.path_utf8 && c.input_width && c.input_width <= INT32_MAX &&
            c.vocabulary_size && c.vocabulary_size <= INT32_MAX && c.tokenize_cb && c.lookup_cb,
            RV_ERR_ARGUMENT, "Projector path, decoder dimensions and tokenizer callbacks are required");
    require(c.device == RV_DEVICE_CPU || c.device == RV_DEVICE_GPU, RV_ERR_DEVICE, "Select CPU or GPU explicitly");
    require(c.device != RV_DEVICE_GPU || (c.has_adapter_luid == 1 && c.node_mask), RV_ERR_DEVICE,
            "GPU mode requires a valid LUID and node mask");
    require(c.rope_type == RV_ROPE_NORM || c.rope_type == RV_ROPE_NEOX ||
            c.rope_type == RV_ROPE_MROPE || c.rope_type == RV_ROPE_IMROPE,
            RV_ERR_INCOMPATIBLE, "Unsupported decoder rope type");
    require(c.threads && c.threads <= GGML_MAX_N_THREADS && c.max_images &&
            c.max_image_pixels && c.max_image_bytes, RV_ERR_ARGUMENT, "Invalid vision resource limits");
    require((c.image_min_tokens == -1 || c.image_min_tokens > 0) &&
            (c.image_max_tokens == -1 || c.image_max_tokens > 0) &&
            (c.image_max_tokens == -1 || c.image_min_tokens <= c.image_max_tokens),
            RV_ERR_ARGUMENT, "Invalid image token limits");
}

struct layout {
    uint64_t rows = 0;
    uint64_t pixels = 0;
    size_t images = 0;
};

layout inspect_layout(const mtmd_input_chunks &prompt, size_t first) {
    layout result;
    for (size_t i = first; i < prompt.entries.size(); ++i) {
        const auto &entry = prompt.entries[i];
        if (!entry.tokens_image) continue;
        ++result.images;
        result.rows = add(result.rows, mtmd_input_chunk_get_n_tokens(&entry));
        for (auto &tile : entry.tokens_image->batch_f32.entries) {
            require(tile.nx() > 0 && tile.ny() > 0 && uint64_t(tile.nx()) * tile.ny() <= INT_MAX / 3,
                    RV_ERR_INVALID_IMAGE, "Invalid preprocessed image dimensions");
            result.pixels = add(result.pixels, mul(tile.nx(), tile.ny()));
        }
    }
    return result;
}

bool in_range(const rv_config &c, const layout &l) {
    return l.images && l.rows && l.rows <= INT32_MAX &&
           (c.image_min_tokens < 0 || l.rows >= uint32_t(c.image_min_tokens)) &&
           (c.image_max_tokens < 0 || l.rows <= uint32_t(c.image_max_tokens));
}

mtmd_input_chunks placeholder(mtmd_context *mt, int w, int h) {
    mtmd::bitmap_ptr image(mtmd_bitmap_init(w, h, nullptr));
    mtmd_tokenizer tokenizer(mt, true);
    std::vector<const mtmd_bitmap *> images{image.get()};
    require(tokenizer.add_media(images) == 0, RV_ERR_INVALID_IMAGE, "Unsupported placeholder image layout");
    return std::move(tokenizer.cur);
}

using shape_key = std::vector<int>;
shape_key key(const clip_image_f32_batch &batch) {
    shape_key k;
    for (const auto &e : batch.entries) {
        k.insert(k.end(), {e.nx(), e.ny(), e.add_viewsep, e.add_newline, e.anyres.grid_x, e.anyres.grid_y,
                          e.anyres.orig_nx, e.anyres.orig_ny});
    }
    return k;
}

std::set<std::pair<int, int>> candidates(const rv_config &c, const clip_hparams &hp) {
    std::set<std::pair<int, int>> result;
    const int64_t pixels = std::min<uint64_t>(c.max_image_pixels, max_side * max_side);
    auto include = [&](int64_t w, int64_t h) {
        if (w > 0 && h > 0 && w <= max_side && h <= max_side && w * h <= pixels) result.emplace(w, h);
    };
    const int64_t unit = int64_t(hp.patch_size) * hp.n_merge;
    require(unit > 0 && unit <= max_side, RV_ERR_MODEL, "Invalid merged patch size");
    const int64_t limit = hp.image_max_pixels > 0 ? hp.image_max_pixels : pixels;
    const int64_t tokens = c.image_max_tokens > 0 ? c.image_max_tokens : limit / (unit * unit);
    // Use the largest aligned rectangle under the actual token and pixel
    // limits. A square warmup alone rounds non-square token limits down.
    int64_t best = 0, bx = 0, by = 0;
    for (int64_t y = 1; y * unit <= max_side; ++y) {
        int64_t x = std::min({tokens / y, pixels / (unit * unit * y), max_side / unit});
        if (x >= y && x * y >= best) { best = x * y; bx = x; by = y; }
    }
    include(bx * unit, by * unit);
    include(by * unit, bx * unit);
    include(hp.image_size, hp.image_size);
    include(hp.warmup_image_size, hp.warmup_image_size);
    for (auto size : hp.image_res_candidates) include(size.width, size.height);
    for (int aspect : {1, 2, 4, 8}) {
        int64_t h = std::max<int64_t>(1, std::sqrt(double(pixels) / aspect));
        int64_t w = std::min<int64_t>(max_side, std::min(h * aspect, pixels / h));
        include(w, h);
        include(h, w);
    }
    return result;
}

void plan_shapes(rv_context &ctx) {
    auto *clip = ctx.mt->ctx_v;
    const auto &c = ctx.config;
    std::set<shape_key> seen;
    auto &p = ctx.memory;
    for (auto [w, h] : candidates(c, *clip_get_hparams(clip))) {
        auto shapes = placeholder(ctx.mt.get(), w, h);
        auto layout = inspect_layout(shapes, 0);
        if (!in_range(c, layout)) continue;
        p.retained_per_image = std::max(p.retained_per_image, mul(layout.pixels, 3 * sizeof(float)));
        for (const auto &chunk : shapes.entries) {
            if (!chunk.tokens_image) continue;
            const auto &batch = chunk.tokens_image->batch_f32;
            if (!seen.insert(key(batch)).second) continue;
            auto s = measure(clip, batch, c.threads);
            if (s.device > p.peak.device || (s.device == p.peak.device && s.cpu >= p.peak.cpu)) {
                ctx.largest = batch.clone();
            }
            if (c.device == RV_DEVICE_GPU && s.cpu > p.peak.cpu) ctx.host_peak = batch.clone();
            p.peak.include(s);
        }
    }
    require(!ctx.largest.entries.empty(), RV_ERR_MEMORY_BOUND,
            "No valid projector layout within the requested pixel and token limits");
    memory_info(clip, c, p, ctx.info);
}

int32_t __cdecl probe(const rv_config *c, rv_context **out, rv_info *info, rv_error *e) noexcept {
    if (out) *out = nullptr;
    if (info) *info = {};
    return guarded(e, RV_PHASE_PROBE, RV_ERR_MODEL, [&] {
        require(c && c->struct_size == sizeof(rv_config) && out && info, RV_ERR_ARGUMENT, "Invalid probe arguments");
        validate_config(*c);
        auto ctx = std::make_unique<rv_context>(*c);
        std::unique_ptr<clip_ctx, decltype(&clip_free)> clip(open_clip(ctx->config, ctx->info, ctx->memory), clip_free);
        ctx->mt = std::make_unique<mtmd_context>(clip.get(), ctx->config);
        clip.release(); // mtmd now owns it
        auto *mt = ctx->mt.get();
        ctx->info.required_caps = (mtmd_decode_use_mrope(mt) ? RV_CAP_MROPE : 0) |
                                  (mtmd_decode_use_non_causal(mt, nullptr) ? RV_CAP_NON_CAUSAL : 0);
        require(mt->media_marker.size() < sizeof(ctx->info.default_marker), RV_ERR_MODEL, "Oversized mtmd marker");
        std::memcpy(ctx->info.default_marker, mt->media_marker.c_str(), mt->media_marker.size() + 1);
        for (const auto *s : {&mt->img_beg, &mt->img_end}) {
            if (!s->empty()) require(!tokenize(*c, *s, true).empty(), RV_ERR_TOKENIZER, "Empty image delimiter");
        }
        plan_shapes(*ctx);
        *info = ctx->info;
        *out = ctx.release();
    });
}

int32_t __cdecl activate_context(rv_context *ctx, rv_error *e) noexcept {
    return guarded(e, RV_PHASE_ACTIVATE, RV_ERR_ALLOCATION, [&] {
        require(ctx && ctx->mt, RV_ERR_STATE, "Probe a projector before activation");
        if (ctx->active) return;
        require(!(ctx->info.required_caps & ~ctx->config.decoder_caps), RV_ERR_INCOMPATIBLE,
                "Decoder lacks required projector position or attention capabilities");
        try {
            activate(ctx->mt->ctx_v, ctx->config, ctx->memory, ctx->largest, ctx->host_peak);
            ctx->active = true;
        } catch (...) {
            ctx->mt.reset(); // drop partially uploaded weights and scheduler buffers
            throw;
        }
    });
}

void append_image(rv_context &ctx, mtmd_tokenizer &tokenizer, rv_bytes bytes) {
    auto image = inspect_image(ctx.config, bytes);
    auto shapes = placeholder(ctx.mt.get(), image.width, image.height);
    auto expected = inspect_layout(shapes, 0);
    require(in_range(ctx.config, expected), RV_ERR_INVALID_IMAGE, "Image token count outside configured limits");
    check_bound(mul(expected.pixels, 3 * sizeof(float)), ctx.memory.retained_per_image,
                "Preprocessed tiles exceed the probed image storage");
    std::set<shape_key> checked;
    for (auto &entry : shapes.entries) {
        if (!entry.tokens_image) continue;
        const auto &batch = entry.tokens_image->batch_f32;
        if (checked.insert(key(batch)).second) check_shape(ctx.mt->ctx_v, ctx.memory, batch, ctx.config.threads);
    }
    decode_image(image, bytes);
    mtmd::bitmap_ptr bitmap(mtmd_bitmap_init(image.width, image.height, image.data.get()));
    image.data.reset();
    const size_t first = tokenizer.cur.entries.size();
    const uint32_t index = tokenizer.n_images_added;
    std::vector<const mtmd_bitmap *> images{bitmap.get()};
    require(tokenizer.add_media(images) == 0, RV_ERR_INVALID_IMAGE, "Image preprocessing failed");
    const auto actual = inspect_layout(tokenizer.cur, first);
    require(actual.rows == expected.rows && actual.pixels == expected.pixels && actual.images == expected.images,
            RV_ERR_MEMORY_BOUND, "Image layout differs from mtmd placeholder");
    for (size_t i = first; i < tokenizer.cur.entries.size(); ++i) {
        auto &entry = tokenizer.cur.entries[i];
        if (!entry.tokens_image) continue;
        require(checked.count(key(entry.tokens_image->batch_f32)), RV_ERR_MEMORY_BOUND, "Unexpected tile layout");
        entry.tokens_image->image_idx = index;
    }
}

int32_t __cdecl prepare(rv_context *ctx, const rv_part *parts, uint32_t n, const rv_chunk **out,
                        uint32_t *count, rv_error *e) noexcept {
    if (out) *out = nullptr;
    if (count) *count = 0;
    if (ctx) ctx->clear();
    return guarded(e, RV_PHASE_PREPARE, RV_ERR_INVALID_IMAGE, [&] {
        require(ctx && ctx->active, RV_ERR_STATE, "Projector is inactive");
        require((parts || !n) && out && count, RV_ERR_ARGUMENT, "Invalid prepare arguments");
        uint32_t image_count = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const auto &p = parts[i];
            if (p.kind == RV_PART_IMAGE) {
                require(++image_count <= ctx->config.max_images, RV_ERR_INVALID_IMAGE, "Too many images");
            } else {
                require(p.kind == RV_PART_TEXT && (!p.bytes.size || p.bytes.data) && p.bytes.size <= INT32_MAX,
                        RV_ERR_ARGUMENT, "Invalid text part or unknown part kind");
            }
        }
        mtmd_tokenizer tokenizer(ctx->mt.get());
        for (uint32_t i = 0; i < n; ++i) {
            const auto &p = parts[i];
            if (p.kind == RV_PART_IMAGE) {
                append_image(*ctx, tokenizer, p.bytes);
            } else if (p.bytes.size) {
                tokenizer.add_text(std::string(reinterpret_cast<const char *>(p.bytes.data), p.bytes.size), true);
            }
        }
        auto &entries = tokenizer.cur.entries;
        require(entries.size() <= UINT32_MAX, RV_ERR_ARGUMENT, "Too many multimodal chunks");
        std::vector<rv_chunk> chunks;
        chunks.reserve(entries.size());
        for (const auto &entry : entries) {
            size_t rows = mtmd_input_chunk_get_n_tokens(&entry);
            require(rows && rows <= INT32_MAX, RV_ERR_MODEL, "Invalid chunk row count");
            auto advance = mtmd_input_chunk_get_n_pos(&entry);
            require(advance > 0, RV_ERR_MODEL, "Invalid decoder position advance");
            rv_chunk chunk{};
            chunk.rows = static_cast<uint32_t>(rows);
            chunk.position_advance = static_cast<uint32_t>(advance);
            if (entry.tokens_image) {
                chunk.kind = RV_CHUNK_IMAGE;
                chunk.flags = ctx->info.required_caps;
                chunk.image_index = entry.tokens_image->image_idx;
            } else {
                chunk.kind = RV_CHUNK_TEXT;
                chunk.image_index = UINT32_MAX;
                chunk.token_ids = entry.tokens_text.data();
                chunk.token_count = chunk.rows;
            }
            chunks.push_back(chunk);
        }
        ctx->prompt = std::move(tokenizer.cur);
        ctx->chunks = std::move(chunks);
        *out = ctx->chunks.data();
        *count = static_cast<uint32_t>(ctx->chunks.size());
    });
}

int32_t __cdecl encode(rv_context *ctx, uint32_t index, const float **out, uint64_t *count, rv_error *e) noexcept {
    if (out) *out = nullptr;
    if (count) *count = 0;
    return guarded(e, RV_PHASE_ENCODE, RV_ERR_ENCODE, [&] {
        require(ctx && ctx->active, RV_ERR_STATE, "Projector is inactive");
        require(out && count && index < ctx->chunks.size() && ctx->chunks[index].kind == RV_CHUNK_IMAGE,
                RV_ERR_ARGUMENT, "Expected a prepared image chunk index");
        auto &batch = ctx->prompt.entries[index].tokens_image->batch_f32;
        auto elements = mul(ctx->chunks[index].rows, ctx->info.output_width);
        check_bound(mul(elements, sizeof(float)), ctx->memory.peak.output, "Image output exceeds admission");
        if (ctx->output.capacity() < elements) std::vector<float>().swap(ctx->output);
        ctx->output.resize(elements);
        require(clip_image_batch_encode(ctx->mt->ctx_v, ctx->config.threads, &batch, ctx->output) &&
                ctx->output.size() == elements, RV_ERR_ENCODE, "Vision encoding failed or output shape changed");
        for (float f : ctx->output) require(std::isfinite(f), RV_ERR_ENCODE, "Non-finite projector output");
        *out = ctx->output.data();
        *count = elements;
    });
}

void __cdecl clear_request(rv_context *ctx) noexcept { if (ctx) ctx->clear(); }
void __cdecl destroy(rv_context *ctx) noexcept { delete ctx; }

const rv_api_v1 api{RV_ABI_VERSION, sizeof(rv_api_v1), probe, activate_context, prepare, encode, clear_request, destroy};
} // namespace
} // namespace rv

extern "C" __declspec(dllexport) const rv_api_v1 *__cdecl
rdna4_vision_get_api(uint32_t version, uint32_t expected_size) {
    return version == RV_ABI_VERSION && expected_size == sizeof(rv_api_v1) ? &rv::api : nullptr;
}
