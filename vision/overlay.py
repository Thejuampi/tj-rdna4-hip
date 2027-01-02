"""Generate private translation units for the pinned mtmd and ggml archives.

Ranges below are one-based, inclusive lines of the checked files. Always verify
the normalized source before taking any ranges, even for incremental builds.
"""
from hashlib import sha256
from pathlib import Path
import sys

root = Path(sys.argv[1])
dest = Path(__file__).resolve().parent / ".build"
dest.mkdir(exist_ok=True)
mtmd = root / "tools/mtmd"
PINNED_LLAMA_COMMIT = "9731ad3f29da96f588711a0d1eb08cf210721e16"


def source(name, digest):
    data = (mtmd / name).read_text(encoding="utf-8")
    actual = sha256(data.encode()).hexdigest()
    if actual != digest:
        raise RuntimeError(
            f"Vision overlay hash mismatch for {name} (expected {digest}, got {actual}). "
            f"Checkout llama.cpp commit {PINNED_LLAMA_COMMIT} or review vision/overlay.py."
        )
    lines = data.splitlines(keepends=True)
    return lambda first=1, last=None: "".join(lines[first-1:last])


def emit(name, data):
    target = dest / name
    if not target.exists() or target.read_bytes() != data.encode():
        target.write_bytes(data.encode())


clip = source("clip.cpp", "dd742c8b953c4b1896b55ba366ef11a1d31fc7cc6727f7bc3ad27116098e331d")
mt = source("mtmd.cpp", "60e2b09b187f027eccd872677de52fde79e602e6d3911b3518de1f8af7b08c9c")
image = source("mtmd-image.cpp", "dce5c6d052372e264a2691b352a2eacd172bbf8b85541b46a150c02439cf298a")
muse = source("models/muse-glimmer.cpp", "63db3c255908f510378d9dc4981a3968fd6a72466f6269648d06df9c5df65d06")
vk = source("../../ggml/src/ggml-vulkan/ggml-vulkan.cpp", "c73e8f7980cd416f7fd30860c43f85e4ecacb7db84c0bf057cbb505aaf90142f")
scheduler = source("../../ggml/src/ggml-backend.cpp", "507577061d22e673a4f002bb215c65aa9c63b88a4e6d1586f52c74ca0b98fa07")
allocator = source("../../ggml/src/ggml-alloc.c", "881083e2f5d0126738ffe5b246d60cacf7db7b524f1ea471f116697c3211026a")
source("clip-model.h", "7b5af8a45e85cbe90183bc5c752241e5714192de1956496a42dfee0d3a0f8ad8")
source("clip-impl.h", "798e586e74c5ab5a6a11b1940ca132ac176d0e54530a28a2604b562deae93d17")

# With one copy, the scheduler creates at most one transfer per source and
# other backend (tensor_id_copy), and one dependency view per transfer. There
# are no transfers on CPU. The default reserves 30 per node even on CPU.
emit("scheduler.cpp", scheduler(1, 1811) + """
    const size_t transfers = !parallel && n_backends <= 2
        ? sched->hash_set.size * (n_backends - 1) : graph_size * GGML_SCHED_MAX_SPLIT_INPUTS;
    const size_t nodes_size = graph_size + 2 * transfers;
""" + scheduler(1814, 1821) + """
    sched->context_buffer_size = 2 * transfers * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false);
""" + scheduler(1823) + """
extern "C" size_t rv_chunk_bytes(ggml_gallocr_t allocator, int index);
size_t rv_device_chunk_bytes(ggml_backend_sched_t sched, int index) {
    return rv_chunk_bytes(sched->galloc, index);
}
""")

# Expose the same per-buffer sizes used by ggml_vbuffer_alloc. Vulkan rounds
# each allocation individually, including graphs that span multiple buffers.
emit("allocator.c", allocator() + """
size_t rv_chunk_bytes(ggml_gallocr_t allocator, int index) {
    return ggml_dyn_tallocr_max_size(allocator->buf_tallocs[0], index);
}
""")

# Only the DLL's activation routine allocates and reads the selected tensors.
# CPU construction bypasses the global registry, which would enumerate Vulkan.
emit("clip.inc", clip(1, 157).replace("{clip_log_callback_default, NULL}", "{rv::clip_log, nullptr}") + """
    ggml_backend_ptr cpu_owner;
    ggml_backend_ptr gpu_owner;
    std::ifstream weights_file;
""" + clip(158, 180) + """
    clip_ctx(clip_context_params & ctx_params, int gpu_index = -1) {
""" + clip(182, 183) + """
        cpu_owner.reset(ggml_backend_cpu_init());
        backend_cpu = cpu_owner.get();
        rv::require(backend_cpu != nullptr, RV_ERR_DEVICE, "CPU backend initialization failed");
        if (ctx_params.use_gpu) {
            rv::require(gpu_index >= 0, RV_ERR_DEVICE, "Missing Vulkan device identity");
            gpu_owner.reset(ggml_backend_vk_init(gpu_index));
            backend = gpu_owner.get();
            rv::require(ggml_backend_is_vk(backend), RV_ERR_DEVICE, "Vulkan backend initialization failed");
        }
""" + clip(202, 231) + clip(238, 1243) + """
            model.proj_type = proj_type == "muse-glimmer-1.5"
                ? PROJECTOR_TYPE_MUSE_GLIMMER : clip_projector_type_from_string(proj_type);
""" + clip(1245, 3467).replace("hparams.set_limit_image_tokens(",
                               "rv::checked_limits(hparams).set_limit_image_tokens(") + """
        ctx_clip.weights_file = std::move(fin);
""" + clip(3525, 3548) + """
            img.set_size({sz, sz}, true, false);
""" + clip(3550, 4309) + """
    rv::require(ggml_backend_sched_alloc_graph(ctx->sched.get(), gf), RV_ERR_ALLOCATION,
                "Cannot allocate vision graph");
    rv::verify_nodes(ctx, ctx->sched.get(), gf);
""" + clip(4311, 4495) + """
            if (ggml_graph_get_tensor(gf, "muse_glimmer_sp_mask")) {
""" + clip(4496, 4506) + """
            }
""" + clip(4507, 5566) + """
    if (embeddings && (embeddings->type != GGML_TYPE_F32 || !ggml_is_contiguous(embeddings)
            || embeddings->ne[0] != clip_n_mmproj_embd(ctx))) return false;
""" + clip(5567).replace('GGML_ABORT("Invalid number of output tokens");', 'return false;')
                 .replace('GGML_ABORT("Output buffer size mismatch");', 'return false;'))

# Reuse the actual vision dispatch, slice formatting, chunk constructors,
# position rules and typed accessors. No fake llama_model or marker parsing.
emit("mtmd.inc", mt(1, 522) + """
    const rv_config &decoder;

    mtmd_context(clip_ctx *vision, const rv_config &config)
        : ctx_v(vision), ctx_a(nullptr), ctx_gen_a(nullptr), print_timings(false),
          n_threads(config.threads), media_marker(mtmd_default_marker()),
          n_embd_text(config.input_width),
          pos_type(config.rope_type == RV_ROPE_MROPE || config.rope_type == RV_ROPE_IMROPE
                   ? MTMD_POS_TYPE_MROPE : MTMD_POS_TYPE_NORMAL),
          batch_max_tokens(config.image_max_tokens), decoder(config) {
        if (proj_type_v() == PROJECTOR_TYPE_HUNYUANVL) pos_type = MTMD_POS_TYPE_MROPE;
        init_vision();
        for (const auto *ids : {&tok_ov_img_start, &tok_ov_img_end, &tok_slices_start, &tok_slices_end,
                                &tok_sli_img_start, &tok_sli_img_end, &tok_sli_img_mid, &tok_row_end}) {
            for (auto id : *ids) rv::validate_id(decoder, id);
        }
    }
""" + mt(619, 1030) + """
    llama_token lookup_token(const std::string &piece) {
        auto id = decoder.lookup_cb(decoder.user, rv::bytes(piece));
        if (id != LLAMA_TOKEN_NULL) rv::validate_id(decoder, id);
        return id;
    }
};

""" + mt(1075, 1105) + """
    bool shape_only;
    explicit mtmd_tokenizer(mtmd_context *owner, bool measuring = false)
        : ctx(owner), add_special(false), parse_special(true), vocab(nullptr), shape_only(measuring) {}

    void add_text(const std::string &text, bool special) {
        if (!shape_only && !text.empty()) add_text(rv::tokenize(ctx->decoder, text, special));
    }
""" + mt(1287, 1666) + "};\n" + mt(2104, 2465))

# A still frame is repeated across both temporal slabs. Apply the bias once.
emit("muse-glimmer.cpp", muse().replace("ggml_tensor * x = build_inp();", """
    ggml_tensor *x;
    if (model.patch_embeddings_1) {
        auto *raw = build_inp_raw();
        auto conv = [&](ggml_tensor *weight) {
            return ggml_conv_2d(ctx0, weight, raw, patch_size, patch_size, 0, 0, 1, 1);
        };
        x = ggml_add(ctx0, conv(model.patch_embeddings_0), conv(model.patch_embeddings_1));
        x = ggml_reshape_3d(ctx0, x, n_patches, n_embd, n_batch);
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
        if (model.patch_bias) x = ggml_add(ctx0, x, model.patch_bias);
    } else {
        x = build_inp();
    }"""))

# Preserve placeholder status through the few tilers that allocate explicitly.
emit("mtmd-image.cpp", image()
     .replace("row_img.set_size({tile_size, tile_size * grid_w}, false);",
              "row_img.set_size({tile_size, tile_size * grid_w}, img.is_placeholder());")
     .replace("dst.set_size({target_width, target_height}, false, false);",
              "dst.set_size({target_width, target_height}, src.is_placeholder(), false);")
     .replace("padded.set_size({square_size, square_size}, false);",
              "padded.set_size({square_size, square_size}, img.is_placeholder());")
     .replace("dst.set_size({w, h}, false);", "dst.set_size({w, h}, image.is_placeholder());")
     .replace("stacked.set_size({tile_size, tile_size * (1 + grid_x * grid_y)}, false);",
              "stacked.set_size({tile_size, tile_size * (1 + grid_x * grid_y)}, img.is_placeholder());")
     .replace("auto copy_tile = [&](const clip_image_u8 & src, int src_x, int src_y, int dst_idx) {",
              "auto copy_tile = [&](const clip_image_u8 & src, int src_x, int src_y, int dst_idx) {\n"
              "        if (src.is_placeholder()) return;"))

# Keep the Vulkan dispatcher's own shape, pipeline and split-K calculations.
# Omit buffer dereferences, descriptor requests, allocations and dispatches.
# The 2,000-line generated shader registration function takes minutes in the
# LLVM optimizer. Keep the actual shaders and the execution paths optimized.
# This private Vulkan backend only serves the projector. Control FP16 vs FP32
# accumulation via projector.vulkan_fp16 (default false -> FP32) instead of
# process-wide env vars. The native FP16 path on gfx1201 produced large
# per-row deviations on Compact IQ4_XS.
vulkan = (vk(1, 3583) + "                  vk::MemoryPropertyFlagBits::eDeviceLocal});\n" +
          vk(3586, 4159) + "[[clang::optnone]]\n" + vk(4160))
vulkan = vulkan.replace('getenv("GGML_VK_DISABLE_F16")', 'rv::vk_disable_f16()')
emit("vulkan.inc", vulkan)
emit("matmul.inc", vk(9153, 9161) + vk(9189, 9247))
emit("matvec.inc", vk(9507, 9582))
emit("flash.inc", vk(10761, 10866) + vk(10884, 10895) + vk(10897, 10920) + vk(10929, 10930))
emit("dispatch.inc", vk(9986, 10048)
     .replace("ggml_vk_mul_mat(", "measure_mat(")
     .replace("vk_context& subctx", "rv::vk_scratch& sizes")
     .replace("ggml_vk_mul_mat_q_f16(ctx, subctx,", "measure_matrix(ctx, sizes,")
     .replace("ggml_vk_mul_mat_vec_q_f16(ctx, subctx,", "measure_vector(ctx, sizes,")
     .replace("ggml_vk_mul_mat_vec_p021_f16_f32(ctx, subctx, cgraph, node_idx);", "return;")
     .replace("ggml_vk_mul_mat_vec_nc_f16_f32(ctx, subctx, cgraph, node_idx);", "return;")
     .replace("ggml_vk_fwht(ctx, subctx, src1, dst);", "return;"))
