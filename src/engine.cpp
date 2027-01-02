#include "engine.h"
#include "draft.h"
#include "batch_gpu.h"
#include "memory_admission.h"
#include "npz_reader.h"
#include "sampler.h"
#include "tree_policy.h"
#include "weight_delta.h"
#include "kernels/prefill_wmma_layout.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <concepts>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>

// The host and raw check builds enumerate translation units explicitly, as
// with the loaders below. The disk module also builds alone without HIP.
#include "disk_kv_cache.cpp"

namespace rdna4 {
static_assert(PAGE_TOKENS == disk_kv::tokens && FULL_LAYERS == disk_kv::layers &&
              KV_DIM * PAGE_TOKENS == disk_kv::values &&
              KVH * PAGE_TOKENS * sizeof(_Float16) == disk_kv::scales &&
              KVPool::bytes_per_page_all() == disk_kv::page_bytes &&
              SLIDE_LAYERS * WINP * KV_DIM == disk_kv::slide_words &&
              WINP * 1024 == disk_kv::draft_words);
static const char* ggml_kernel_suffix(uint32_t type);

namespace {

// Only strict activation changes the legacy HIP failure policy. Track temporary
// loader allocations too (repack scratch and KV planes not yet in their owners).
struct StrictLoad {
  static inline thread_local StrictLoad* current = nullptr;
  Engine& engine;
  std::unordered_set<void*> allocations;
  bool committed = false;

  explicit StrictLoad(Engine& e) : engine(e) { current = this; }
  ~StrictLoad() {
    if (!committed) {
      if (engine.stream()) {
        hipStreamCaptureStatus capture{};
        if (hipStreamIsCapturing(engine.stream(), &capture) == hipSuccess && capture != hipStreamCaptureStatusNone) {
          hipGraph_t graph = nullptr;
          (void)hipStreamEndCapture(engine.stream(), &graph);
          if (graph) (void)hipGraphDestroy(graph);
        }
        (void)hipStreamSynchronize(engine.stream());
      }
      engine.shutdown();
      for (auto* ptr : allocations) (void)hipFree(ptr);
    }
    current = nullptr;
  }
};

// Keep the normal hot path a single HIP status check. Only the failure branch
// consults the loading transaction, which is local to the activating thread.
[[noreturn]] void hip_failure(hipError_t result, const char* file, int line, const char* expression) {
  if (StrictLoad::current || recover_hip)
    throw std::runtime_error(std::string(expression) + ": " + hipGetErrorString(result));
  std::fprintf(stderr, "[HIP ERROR] %d (%s) at %s:%d: %s\n",
               (int)result, hipGetErrorString(result), file, line, expression);
  std::exit(1);
}

#undef CK_HIP
#define CK_HIP(expr) do { \
  const hipError_t status_ = (expr); \
  if (status_ != hipSuccess) hip_failure(status_, __FILE__, __LINE__, #expr); \
} while (0)

// The legacy loaders assume required tensors exist. Validate them before
// materialization so malformed files cannot reach their fatal require() paths.
void validate_decoder_layout(const GgufFile& file) {
  auto tensor = [&](const std::string& name, int width, int rows = 1) -> const GgufTensor& {
    const auto* t = file.find(name);
    if (!t || t->dims.empty() || t->dims[0] != width ||
        (t->dims.size() >= 2 ? t->dims[1] : 1) != rows ||
        (t->dims.size() > 2 && !std::all_of(t->dims.begin() + 2, t->dims.end(), [](int64_t d) { return d == 1; })))
      throw std::runtime_error("Missing or incompatible decoder tensor: " + name);
    return *t;
  };
  auto norm = [&](const std::string& name) {
    auto type = tensor(name, H).type;
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16)
      throw std::runtime_error("Unsupported normalization tensor: " + name);
  };
  auto matrix = [&](const std::string& name, int width, int rows) {
    (void)ggml_kernel_suffix(tensor(name, width, rows).type);
  };
  if (tensor("token_embd.weight", H, VOCAB).type != GGML_TYPE_BF16)
    throw std::runtime_error("Expected BF16 decoder token embeddings");
  matrix("output.weight", H, VOCAB);
  norm("output_norm.weight");
  for (int i = 0; i < LAYERS; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    matrix(p + "attn_q.weight", H, Q_DIM);
    matrix(p + "attn_k.weight", H, KV_DIM);
    matrix(p + "attn_v.weight", H, KV_DIM);
    matrix(p + "attn_gate.weight", H, Q_DIM);
    matrix(p + "attn_output.weight", Q_DIM, H);
    matrix(p + "ffn_gate.weight", H, INTER);
    matrix(p + "ffn_up.weight", H, INTER);
    matrix(p + "ffn_down.weight", INTER, H);
    for (auto suffix : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"})
      norm(p + suffix);
  }
}

void validate_draft_keys(const std::string& path) {
  char magic[4];
  if (!std::ifstream(path, std::ios::binary).read(magic, sizeof(magic)))
    throw std::runtime_error("Cannot read draft header: " + path);
  if (!std::memcmp(magic, "GGUF", 4)) return; // DFlash already validates every GGUF binding.
  NpzFile npz;
  std::string error;
  if (!npz.open(path, &error)) throw std::runtime_error(error);
  auto require = [&](const std::string& key) {
    if (!npz.has(key)) throw std::runtime_error("Missing draft array: " + key);
  };
  auto quant = [&](const std::string& key) { require(key + "__q"); require(key + "__s"); };
  quant("fc");
  for (auto key : {"enc.output_norm", "output_norm", "mask_row"}) require(key);
  for (int i = 0; i < 5; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    for (auto suffix : {"attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm", "attn_conv_base", "ffn_conv_base"})
      require(p + suffix);
    for (auto suffix : {"attn_conv_proj", "ffn_conv_proj", "attn_q", "attn_k", "attn_v", "attn_output",
                        "ffn_gate", "ffn_up", "ffn_down"}) quant(p + suffix);
  }
}

struct PrefillEvent {
  hipEvent_t handle = nullptr;
  ~PrefillEvent() {
    if (handle) (void)hipEventDestroy(handle);
  }
};

void validate_image_spans(const std::vector<int>& ids, const std::vector<ImageSpan>& spans) {
  std::unordered_set<const ProjectedImage*> checked;
  size_t cursor = 0;
  auto check_text = [&](size_t end) {
    while (cursor < end) {
      const int id = ids[cursor++];
      if (id < 0 || id >= VOCAB) throw std::invalid_argument("Invalid token or uncovered image row");
    }
  };
  for (const auto& span : spans) {
    const size_t end = size_t(span.begin) + span.count;
    const size_t rows = size_t(span.row0) + span.count;
    if (!span.count || span.begin < cursor || end > ids.size() || !span.image ||
        span.image->width != H || span.image->rows <= 0 || rows > size_t(span.image->rows) ||
        rows > span.image->fp32.size() / H)
      throw std::invalid_argument("Invalid image span or projection dimensions");
    check_text(span.begin);
    while (cursor < end) {
      if (ids[cursor++] != kImageRow) throw std::invalid_argument("Text token inside an image span");
    }
    if (checked.insert(span.image.get()).second &&
        !std::all_of(span.image->fp32.begin(), span.image->fp32.end(), [](float x) { return std::isfinite(x); }))
      throw std::invalid_argument("Non-finite projected image embedding");
  }
  check_text(ids.size());
}

std::vector<ImageSpan> clip_spans(const std::vector<ImageSpan>& spans, int new_len) {
  std::vector<ImageSpan> result;
  if (new_len <= 0) return result;
  for (const auto& span : spans) {
    if (span.begin >= static_cast<uint32_t>(new_len)) break;
    result.push_back(span);
    result.back().count = std::min(span.count, static_cast<uint32_t>(new_len) - span.begin);
  }
  return result;
}

const ImageSpan* image_at(const std::vector<ImageSpan>& spans, uint32_t pos) {
  auto it = std::upper_bound(spans.begin(), spans.end(), pos,
                             [](uint32_t p, const ImageSpan& s) { return p < s.begin; });
  if (it == spans.begin()) return nullptr;
  --it;
  return pos - it->begin < it->count ? &*it : nullptr;
}

bool mixed_pos_equal(const std::vector<int>& a_ids, const std::vector<ImageSpan>& a_spans,
                     const std::vector<int>& b_ids, const std::vector<ImageSpan>& b_spans, int pos) {
  if (a_ids[pos] != b_ids[pos]) return false;
  if (a_ids[pos] >= 0) return true;
  const auto* a = image_at(a_spans, pos);
  const auto* b = image_at(b_spans, pos);
  return a && b && a->image && b->image &&
         a->row0 + (pos - a->begin) == b->row0 + (pos - b->begin) &&
         (a->image == b->image || (a->image->width == b->image->width &&
                                   a->image->rows == b->image->rows &&
                                   a->image->digest == b->image->digest &&
                                   a->image->raw_bytes == b->image->raw_bytes &&
                                   a->image->fp32 == b->image->fp32));
}

int mixed_lcp(const std::vector<int>& a_ids, const std::vector<ImageSpan>& a_spans,
              const std::vector<int>& b_ids, const std::vector<ImageSpan>& b_spans, int limit) {
  int pos = 0;
  while (pos < limit && mixed_pos_equal(a_ids, a_spans, b_ids, b_spans, pos)) {
    if (a_ids[pos] >= 0) {
      ++pos;
    } else {
      // Both validated spans advance one source row per position. Compare bytes once per run.
      const auto* a = image_at(a_spans, pos);
      const auto* b = image_at(b_spans, pos);
      pos = std::min(limit, static_cast<int>(std::min(a->begin + a->count, b->begin + b->count)));
    }
  }
  return pos;
}

bool checkpoint_matches(const PrefixSnapshot& ckpt, const std::vector<int>& ids,
                        const std::vector<ImageSpan>& spans) {
  if (ckpt.prefix_ids.size() != size_t(ckpt.aligned_pos) || ckpt.prefix_ids.size() > ids.size()) return false;
  if (ckpt.image_spans.empty() && spans.empty())
    return std::equal(ckpt.prefix_ids.begin(), ckpt.prefix_ids.end(), ids.begin());
  return mixed_lcp(ckpt.prefix_ids, ckpt.image_spans, ids, spans, ckpt.aligned_pos) == ckpt.aligned_pos;
}

// Identical split boundaries for decode GEMV and the small-batch WMMA path.
constexpr int gguf_splits(int rows, int K) {
  int gx = (rows + 127) / 128;
  return (gx <= 4) ? std::min(K >> 8, 26) : (gx <= 64) ? 4 : (gx <= 160) ? 2 : 1;
}

constexpr int Q_SPLITS = gguf_splits(Q_DIM, H);
constexpr int KV_SPLITS = gguf_splits(KV_DIM, H);
constexpr int FFN_SPLITS = gguf_splits(INTER, H);
static_assert(Q_SPLITS == 4 && KV_SPLITS == 26 && FFN_SPLITS == 2);
static_assert(KV_SPLITS == H / 256); // v32 K/V uses one superblock per split
static_assert(INTER == 19968 && INTER % 256 == 0);

} // namespace

struct Engine::DeviceDelta {
  DeltaSlots slots{};
  bool has_slot(int layer, int branch) const { return slots[layer][branch].rank != 0; }
  bool residual = false;
  uint8_t* data = nullptr;
  hipModule_t module = nullptr;
  ~DeviceDelta() {
    if (data) (void)hipFree(data);
    if (module) (void)hipModuleUnload(module);
  }
};

bool Engine::load_weight_delta(std::string* err) {
  try {
    if (!weights_.is_gguf) throw std::runtime_error("weight deltas require the Base GGUF");
    auto host = read_weight_delta(cfg_.weight_delta_path, cfg_.model_dir,
                                  disk_cache_ ? disk_cache_->base_sha256() : nullptr);
    auto dev = std::make_unique<DeviceDelta>();
    dev->slots = host.slots;
    dev->residual = host.residual;
    auto check = [](hipError_t e, const char* op) {
      if (e != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(e));
    };
    const auto module = std::filesystem::path(cfg_.hsaco_path).parent_path() / "weight_delta.hsaco";
    check(hipModuleLoad(&dev->module, module.string().c_str()), "loading weight_delta.hsaco");
    hipFunction_t fn = nullptr, fn_split4 = nullptr;
    check(hipModuleGetFunction(&fn, dev->module, "weight_delta"), "resolving weight_delta");
    check(hipModuleGetFunction(&fn_split4, dev->module, "weight_delta_split4"), "resolving weight_delta_split4");
    check(hipMalloc(reinterpret_cast<void**>(&dev->data), host.payload.size()), "allocating factors");
    check(hipMemcpy(dev->data, host.payload.data(), host.payload.size(), hipMemcpyHostToDevice),
          "uploading factors");
    fn_cache_.insert_or_assign("weight_delta", fn);
    fn_cache_.insert_or_assign("weight_delta_split4", fn_split4);
    delta_ = std::move(dev);
    std::printf("[WEIGHT-DELTA] %s (%s, %zu bytes)\n", cfg_.weight_delta_path.c_str(),
                delta_->residual ? "residual" : "projection", host.payload.size());
    return true;
  } catch (const std::exception& e) {
    if (err) *err = "weight delta " + cfg_.weight_delta_path + ": " + e.what();
    return false;
  }
}

bool Engine::swap_weight_delta(const std::string& new_delta_path, bool new_use_spec, std::string* err) {
  try {
    restore_after_vision();
    const double t0 = now_ms();
    if (!weights_.is_gguf) throw std::runtime_error("weight deltas require the Base GGUF");
    // Pin the incoming patch before reading it. The outgoing namespace
    // remains live until its last archive has completed.
    std::unique_ptr<DiskKVCache> next_cache;
    if (!cfg_.kv_cache_dir.empty() && cfg_.kv_cache_mib > 0 && !cfg_.strict_memory &&
        cfg_.max_t == PAGE_TOKENS) {
      disk_kv::Model inputs{cfg_.model_dir, new_delta_path, cfg_.draft_path};
      inputs.hash_base_for_patches = cfg_.hash_base_for_patches;
      next_cache = DiskKVCache::open(cfg_.kv_cache_dir, cfg_.kv_cache_mib, inputs, disk_cache_.get());
    }
    const double t_cache = now_ms();
    std::optional<WeightDeltaFile> host;
    if (!new_delta_path.empty())
      host = read_weight_delta(new_delta_path, cfg_.model_dir, next_cache ? next_cache->base_sha256() : nullptr);
    const double t_patch = now_ms();

    if (batch_) {
      batch_->drain();
      batch_.reset();
    }
    if (disk_cache_) {
      disk_cache_->drain_io();
      for (auto it = inactive_.rbegin(); it != inactive_.rend(); ++it) disk_cache_->save(*it);
      inactive_.clear();
      archive_prefix(true);
      disk_cache_.reset();
    }
    const double t_archive = now_ms();
    if (stream_) CK_HIP(hipStreamSynchronize(stream_));
    destroy_graphs();
    graphs_warmed_ = false;
    graph_kv_gen_ = UINT64_MAX;
    reset();
    clear_prefix_ckpt();
    fn_cache_.erase("weight_delta");
    fn_cache_.erase("weight_delta_split4");
    delta_.reset();
    cfg_.weight_delta_path = new_delta_path;
    cfg_.use_spec = new_use_spec;
    ++kv_.generation;

    if (host) {
      auto dev = std::make_unique<DeviceDelta>();
      dev->slots = host->slots;
      dev->residual = host->residual;
      auto check = [](hipError_t e, const char* op) {
        if (e != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(e));
      };
      const auto module = std::filesystem::path(cfg_.hsaco_path).parent_path() / "weight_delta.hsaco";
      check(hipModuleLoad(&dev->module, module.string().c_str()), "loading weight_delta.hsaco");
      hipFunction_t fn = nullptr, fn_split4 = nullptr;
      check(hipModuleGetFunction(&fn, dev->module, "weight_delta"), "resolving weight_delta");
      check(hipModuleGetFunction(&fn_split4, dev->module, "weight_delta_split4"), "resolving weight_delta_split4");
      check(hipMalloc(reinterpret_cast<void**>(&dev->data), host->payload.size()), "allocating factors");
      check(hipMemcpy(dev->data, host->payload.data(), host->payload.size(), hipMemcpyHostToDevice),
            "uploading factors");
      fn_cache_.insert_or_assign("weight_delta", fn);
      fn_cache_.insert_or_assign("weight_delta_split4", fn_split4);
      delta_ = std::move(dev);
    }

    disk_cache_ = std::move(next_cache);
    if (cfg_.max_slots == 2) init_batch();
    std::printf("[WEIGHT-DELTA] hot-swapped -> %s in %.1f ms (0 base reload) "
                "cache=%.1fms patch=%.1fms archive=%.1fms fingerprint_bytes=%llu\n",
                new_delta_path.empty() ? "base (no delta)" : new_delta_path.c_str(), now_ms() - t0,
                t_cache - t0, t_patch - t_cache, t_archive - t_patch,
                static_cast<unsigned long long>(disk_cache_ ? disk_cache_->stats().fingerprint_bytes : 0));
    std::fflush(stdout);
    return true;
  } catch (const std::exception& e) {
    if (err) *err = "weight delta hot-swap " + new_delta_path + ": " + e.what();
    return false;
  }
}

Engine::Engine() = default;
Engine::~Engine() { shutdown(); }

bool Engine::init(const EngineConfig& cfg, std::string* err) {
  if (cfg.max_slots == 2 && (cfg.max_ctx <= 0 || cfg.max_ctx > INT_MAX - WINP ||
                              cfg.max_t < 16 || cfg.max_t > PAGE_TOKENS)) {
    if (err) *err = "invalid batch context or workspace dimensions";
    return false;
  }
  if (cfg.max_slots != 1 && cfg.max_slots != 2) {
    if (err) *err = "max_slots must be 1 or 2";
    return false;
  }
  cfg_ = cfg;
  if (!cfg_.strict_memory) return init_resources(err);
  try {
    StrictLoad load(*this);
    if (cfg_.max_ctx <= 0 || cfg_.max_ctx > INT_MAX - PAGE_TOKENS)
      throw std::invalid_argument("Invalid configured KV capacity");
    GgufFile target;
    if (!target.open(cfg_.model_dir, err)) return false;
    validate_decoder_layout(target);
    if (!cfg_.draft_path.empty()) validate_draft_keys(cfg_.draft_path);
    load.committed = init_resources(err);
    return load.committed;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool Engine::init_resources(std::string* err) {
  if (!cfg_.kv_cache_dir.empty() && cfg_.kv_cache_mib > 0 && !cfg_.strict_memory &&
      cfg_.max_t == PAGE_TOKENS) {
    disk_kv::Model inputs{cfg_.model_dir, cfg_.weight_delta_path, cfg_.draft_path};
    inputs.hash_base_for_patches = cfg_.hash_base_for_patches;
    disk_cache_ = DiskKVCache::open(cfg_.kv_cache_dir, cfg_.kv_cache_mib, inputs);
  }
  CK_HIP(hipInit(0));
  CK_HIP(hipSetDevice(0));
  CK_HIP(hipStreamCreate(&stream_));
  CK_HIP(hipStreamCreateWithFlags(&cap_stream_, hipStreamNonBlocking));

  hipError_t e = hipModuleLoad(&mod_, cfg_.hsaco_path.c_str());
  if (e != hipSuccess) {
    if (err) *err = "hipModuleLoad failed for " + cfg_.hsaco_path + ": " + hipGetErrorString(e);
    return false;
  }

  if (!weights_.load(cfg_.model_dir, mod_, cfg_.fp32_q4_scales, err)) {
    if (err && err->empty()) *err = "Failed to load model weights";
    return false;
  }
  if (!cfg_.weight_delta_path.empty() && !load_weight_delta(err)) return false;

  alloc_workspace();
  kv_.init(cfg_.max_ctx, cfg_.strict_memory ? cfg_.max_ctx : cfg_.initial_kv_tokens);
  reset();
  if (!cfg_.draft_path.empty()) {
    draft_ = std::make_unique<DFlashDraft>();
    if (!draft_->load(*this, cfg_.draft_path, err)) {
      if (err && err->empty()) *err = "Failed to load configured draft";
      draft_.reset();
      return false;
    }
  } else if (cfg_.use_graphs) {
    ensure_graphs();
  }
  if (cfg_.max_slots == 2) init_batch();
  print_mem_stats("engine-ready");
  return true;
}

void Engine::shutdown() {
  if (batch_) {
    try { batch_->drain(); } catch (...) { reset(); forget_live_checkpoint(); }
    batch_.reset();
  }
  if (disk_cache_) {
    disk_cache_->drain_io();
    // Oldest first so a tight budget preferentially retains the live chat.
    for (auto it = inactive_.rbegin(); it != inactive_.rend(); ++it) disk_cache_->save(*it);
    inactive_.clear();
    archive_prefix(true); // Full pages still reside on the device.
    disk_cache_.reset();
  }
  if (delta_ && stream_) (void)hipStreamSynchronize(stream_);
  destroy_graphs();
  d_draft_feats_ = nullptr;
  draft_.reset();
  draft_reload_after_ms_ = draft_cooldown_ms_ = draft_backoff_reset_ms_ = 0;
  delta_.reset();
  graphs_warmed_ = false;
  reset();
  clear_prefix_ckpt();
  kv_.free_all();
  free_workspace();
  weights_.free_all();
  fn_cache_.clear();
  if (mod_) { (void)hipModuleUnload(mod_); mod_ = nullptr; }
  if (cap_stream_) { (void)hipStreamDestroy(cap_stream_); cap_stream_ = nullptr; }
  if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
}

size_t Engine::workspace_layout(int M, bool gguf, bool allocate) {
  constexpr int S_ATTN = 32;
  static_assert(S_ATTN * 16 == prefill_wmma::scratch_rows);
  constexpr int S_GEMM = 8;

  size_t off = 0;
  auto reserve = [&](size_t bytes) {
    size_t cur = off;
    off += align_up(bytes, 256);
    return cur;
  };

  size_t o_eraw     = reserve((size_t)M * H * 4);
  size_t o_x        = reserve((size_t)M * H * 4);
  // GGUF draft injection borrows zh + h as one contiguous half buffer.
  // Paired proposals also need h, but their half tiles fit in zh alone.
  static_assert(INTER + 2 * H == 5 * H);
  static_assert(32 * (H + INTER) <= DEFAULT_MAXT * INTER);
  size_t o_zh       = reserve((size_t)M * INTER * 2);
  size_t o_h        = reserve((size_t)M * H * 4);
  size_t o_obuf     = reserve((size_t)M * H * 4);
  // Post-attention consumes obuf before the FFN writes downbuf.
  size_t o_downbuf  = gguf ? o_obuf : reserve((size_t)M * H * 4);
  size_t o_xnorm    = reserve((size_t)(gguf ? 16 : M) * H * 4);
  // Paired draft Q and logits coexist. Keep Q outside the FFN/logits span.
  size_t o_qbuf     = reserve((size_t)M * Q_DIM * 4);
  const size_t attention = off;
  size_t o_gatebuf  = reserve((size_t)M * Q_DIM * 4);
  size_t o_attnbuf  = reserve((size_t)M * Q_DIM * 4);
  size_t o_gatedbuf = reserve((size_t)(gguf ? 1 : M) * Q_DIM * 4);
  size_t o_kbuf     = reserve((size_t)M * KV_DIM * 4);
  size_t o_vbuf     = reserve((size_t)M * KV_DIM * 4);
  size_t o_aacc     = reserve((size_t)S_ATTN * 16 * Q_DIM * 4);
  size_t o_am       = reserve((size_t)S_ATTN * 16 * HEADS * 4);
  size_t o_al       = reserve((size_t)S_ATTN * 16 * HEADS * 4);
  // The output projection consumes the final gated attention values before
  // the first FFN producer (including the fused norm writing m2). At small
  // M the fixed attention partials can be larger than both FFN slots.
  const size_t attention_end = off;
  if (gguf) off = attention;
  size_t o_m1       = reserve((size_t)M * INTER * 4);
  size_t o_m2       = reserve((size_t)M * INTER * 4);
  off = std::max(off, attention_end);
  size_t o_act      = reserve((size_t)(gguf ? 1 : M) * INTER * 4);
  size_t o_z        = gguf ? 0 : reserve((size_t)M * INTER * 4);
  size_t o_qa       = gguf ? 0 : reserve((size_t)M * INTER * 1);
  size_t o_asc      = gguf ? 0 : reserve((size_t)(INTER / 128) * M * 4);
  // Projections reuse one slot. Q/K/V/gate coexist, O and down do not.
  constexpr size_t partials = S_GEMM * 16 * INTER;
  static_assert(32 * 2 * (Q_SPLITS * Q_DIM + KV_SPLITS * KV_DIM) <= partials);
  static_assert(32 * gguf_splits(H, Q_DIM) * H <= partials);
  static_assert(32 * gguf_splits(H, INTER) * H <= partials);
  static_assert(32 * 2 * FFN_SPLITS * INTER == partials);
  static_assert(gguf_splits(VOCAB, H) == 1 && INTER * sizeof(float) % 256 == 0);
  static_assert(2ull * DEFAULT_MAXT * INTER >= 32ull * VOCAB);
  static_assert(topk::partials * sizeof(topk::Entry) + sizeof(topk::Batch) +
                size_t(topk::rows) * 4 * sizeof(float) <=
                partials * sizeof(float));
  size_t part_floats = std::max<size_t>(partials, (size_t)16 * M * KV_DIM);
  size_t o_part     = reserve(part_floats * 4);
  // All heads run after the FFN slots die. The wide head uses both slots.
  size_t o_logits   = gguf && (size_t)M * INTER >= 16ull * VOCAB
                        ? o_m1 : reserve((size_t)16 * VOCAB * 4);
  static_assert(sizeof(VerifyPosition) + sizeof(float) <= sizeof(VerifyLanePosition));
  const size_t pos_bytes = cfg_.max_slots == 2 ? sizeof(VerifyBatch2Position) : sizeof(VerifyLanePosition);
  size_t o_pos      = reserve(pos_bytes);
  size_t o_pid      = reserve(32 * 4);
  size_t o_pval     = reserve(32 * 4);

  if (!allocate) return off;
  arena_bytes_ = off;
  CK_HIP(hipMalloc(reinterpret_cast<void**>(&d_arena_), arena_bytes_));
  auto ptr = [&](size_t o) { return d_arena_ + o; };
  d_wslab_        = nullptr;
  d_eraw_         = reinterpret_cast<float*>(ptr(o_eraw));
  d_x_            = reinterpret_cast<float*>(ptr(o_x));
  d_h_            = reinterpret_cast<float*>(ptr(o_h));
  d_obuf_         = reinterpret_cast<float*>(ptr(o_obuf));
  d_downbuf_      = reinterpret_cast<float*>(ptr(o_downbuf));
  d_xnorm_        = reinterpret_cast<float*>(ptr(o_xnorm));
  d_qbuf_         = reinterpret_cast<float*>(ptr(o_qbuf));
  d_gatebuf_      = reinterpret_cast<float*>(ptr(o_gatebuf));
  d_attnbuf_      = reinterpret_cast<float*>(ptr(o_attnbuf));
  d_gatedbuf_     = reinterpret_cast<float*>(ptr(o_gatedbuf));
  d_kbuf_         = reinterpret_cast<float*>(ptr(o_kbuf));
  d_vbuf_         = reinterpret_cast<float*>(ptr(o_vbuf));
  d_m1_           = reinterpret_cast<float*>(ptr(o_m1));
  d_m2_           = reinterpret_cast<float*>(ptr(o_m2));
  d_act_          = reinterpret_cast<float*>(ptr(o_act));
  d_z_            = gguf ? nullptr : reinterpret_cast<float*>(ptr(o_z));
  d_zh_           = reinterpret_cast< _Float16* >(ptr(o_zh));
  d_qa_           = gguf ? nullptr : reinterpret_cast<int8_t*>(ptr(o_qa));
  d_asc_          = gguf ? nullptr : reinterpret_cast<float*>(ptr(o_asc));
  d_part_         = reinterpret_cast<float*>(ptr(o_part));
  d_attn_acc_     = reinterpret_cast<float*>(ptr(o_aacc));
  d_attn_m_       = reinterpret_cast<float*>(ptr(o_am));
  d_attn_l_       = reinterpret_cast<float*>(ptr(o_al));
  d_logits_batch_ = reinterpret_cast<float*>(ptr(o_logits));
  d_pos_          = reinterpret_cast<int*>(ptr(o_pos));
  d_inv_temp_     = reinterpret_cast<float*>(ptr(o_pos + sizeof(VerifyPosition)));
  d_pick_ids_     = reinterpret_cast<int*>(ptr(o_pid));
  d_pick_vals_    = reinterpret_cast<float*>(ptr(o_pval));

  for (int s = 0; s < 2; s++) {
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_eraw_[s]), (size_t)M * H * 4, hipHostMallocDefault));
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_pos_[s]), pos_bytes, hipHostMallocDefault));
    CK_HIP(hipEventCreateWithFlags(&ev_h2d_[s], hipEventDisableTiming));
    CK_HIP(hipEventRecord(ev_h2d_[s], stream_));
  }
  CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_pick_ids_), 32 * sizeof(int), hipHostMallocDefault));
  std::printf("[ARENA] unified GPU workspace = %.1f MiB (MAXT=%d)\n", arena_bytes_ / (1024.0 * 1024.0), M);
  return arena_bytes_;
}

void Engine::free_workspace() {
  d_inv_temp_ = nullptr;
  if (d_arena_) { (void)hipFree(d_arena_); d_arena_ = nullptr; }
  for (int s = 0; s < 2; s++) {
    if (ev_h2d_[s]) { (void)hipEventDestroy(ev_h2d_[s]); ev_h2d_[s] = nullptr; }
    if (h_eraw_[s]) { (void)hipHostFree(h_eraw_[s]); h_eraw_[s] = nullptr; }
    if (h_pos_[s])  { (void)hipHostFree(h_pos_[s]);  h_pos_[s]  = nullptr; }
  }
  if (h_pick_ids_) { (void)hipHostFree(h_pick_ids_); h_pick_ids_ = nullptr; }
  if (h_top128_) { (void)hipHostFree(h_top128_); h_top128_ = nullptr; }
  if (h_exp_parts_) { (void)hipHostFree(h_exp_parts_); h_exp_parts_ = nullptr; }
  if (h_verify_logits_) { (void)hipHostFree(h_verify_logits_); h_verify_logits_ = nullptr; }
}

hipFunction_t Engine::get_fn(const char* name) {
  auto it = fn_cache_.find(name);
  if (it != fn_cache_.end()) return it->second;
  hipFunction_t fn = nullptr;
  CK_HIP(hipModuleGetFunction(&fn, mod_, name));
  fn_cache_.emplace(name, fn);
  return fn;
}

void Engine::launch_kernel(const char* name, int gx, int gy, int gz, int bx, void** args, hipStream_t st) {
  CK_HIP(hipModuleLaunchKernel(get_fn(name), gx, gy, gz, bx, 1, 1, 0, st ? st : stream_, args, nullptr));
}

void Engine::launch_timed(int bucket, const char* name, int gx, int gy, int gz, int bx, void** args) {
  if (!prof_) {
    launch_kernel(name, gx, gy, gz, bx, args);
    return;
  }
  CK_HIP(hipEventRecord(prof_->ev0, stream_));
  launch_kernel(name, gx, gy, gz, bx, args);
  CK_HIP(hipEventRecord(prof_->ev1, stream_));
  CK_HIP(hipEventSynchronize(prof_->ev1));
  float dt = 0.f;
  CK_HIP(hipEventElapsedTime(&dt, prof_->ev0, prof_->ev1));
  prof_->ms[bucket] += dt;
  prof_->calls[bucket]++;
}

void Engine::assert_kv_writable(int pos0, int count, int lane) const {
  if (!kv_.shared || count <= 0) return;
  if (pos0 < 0 || pos0 > INT_MAX - (count - 1)) throw std::logic_error("invalid KV write");
  const int first = pos0 / PAGE_TOKENS;
  const int last = (pos0 + (count - 1)) / PAGE_TOKENS;
  kv_.shared->pages.assert_writable(lane < 0 ? kv_.shared->bound : lane, first, last - first + 1);
}

// Raw diagnostics can bypass generate() and overwrite the device prefix
// before shutdown. Never persist such rows under the previous request's IDs.
void Engine::guard_prefix_write(int pos0) {
  if (pos0 < ckpt_.aligned_pos || pos0 < replay_anchor_.aligned_pos) {
    forget_live_checkpoint();
    reset();
  }
}

void Engine::clear_prefix_ckpt() {
  forget_live_checkpoint();
  inactive_.clear();
}

size_t Engine::inactive_bytes() const {
  size_t used = 0;
  for (const auto& item : inactive_) used += item.host_bytes();
  return used;
}

// The RAM/disk ABI is logical layer-major, plane-major, then page-major.
// Full pages of transposed V have the same physical stride as K.
bool Engine::transfer_full_prefix(PrefixSnapshot& s, bool restore) {
  const int n = s.aligned_pos, count = n / PAGE_TOKENS;
  if (!s.full || n <= 0 || n % PAGE_TOKENS || count > kv_.cap_pages) return false;
  std::span<const int> map;
  if (kv_.shared) {
    map = kv_.shared->pages[kv_.shared->bound].map;
    if (int(map.size()) < count) return false;
    if (restore) assert_kv_writable(0, n);
  }
  struct TransferPin {
    KVPool::Shared* pool;
    int slot;
    ~TransferPin() { if (pool) pool->pages.unpin(slot); }
  };
  if (kv_.shared) kv_.shared->pages.pin(kv_.shared->bound);
  TransferPin pin{kv_.shared.get(), kv_.shared ? kv_.shared->bound : 0};
  CK_HIP(hipStreamSynchronize(stream_));
  uint8_t* cursor = s.full.get();
  auto plane = [&](auto* device, size_t width) {
    size_t stride = size_t(PAGE_TOKENS) * width * sizeof(*device);
    auto* host = cursor;
    cursor += count * stride;
    return for_page_runs(map, count, kv_.cap_pages, [&](PageRun run) {
      auto* d = reinterpret_cast<uint8_t*>(device) + run.physical * stride;
      auto* h = host + run.logical * stride;
      const auto bytes = run.count * stride;
      return hipSuccess == (restore ? hipMemcpy(d, h, bytes, hipMemcpyHostToDevice)
                                    : hipMemcpy(h, d, bytes, hipMemcpyDeviceToHost));
    });
  };
  for (int i = 0; i < FULL_LAYERS; ++i) {
    // Re-fetch plane pointers after each yield. Admission can grow the
    // pool while this slot is suspended, preserving every physical ID.
    if (running_ && i) yield_transfer();
    if (!plane(kv_.full_k[i], KV_DIM) || !plane(kv_.full_v[i], KV_DIM) ||
        !plane(kv_.full_ks[i], KVH) || !plane(kv_.full_vs[i], KVH)) return false;
  }
  return size_t(cursor - s.full.get()) == s.full_bytes();
}

PrefixSnapshot Engine::take_prefix(const std::vector<int>& prompt, const std::vector<ImageSpan>& spans,
                                   int longer_than, bool prefer_draft) {
  auto best = inactive_.end();
  for (auto it = inactive_.begin(); it != inactive_.end(); ++it) {
    if (it->aligned_pos <= longer_than || size_t(it->aligned_pos) >= prompt.size()) continue;
    if (cfg_.cold_prefix_only && !it->replayable) continue;
    if (best != inactive_.end()) {
      if (it->aligned_pos < best->aligned_pos) continue;
      const bool better_draft = prefer_draft && best->draft_k.empty() && !it->draft_k.empty();
      if (it->aligned_pos == best->aligned_pos && !better_draft) continue;
    }
    if (!checkpoint_matches(*it, prompt, spans)) continue;
    best = it;
  }
  if (best == inactive_.end()) return {};
  auto result = std::move(*best);
  inactive_.erase(best);
  return result;
}

// Called just before a different prompt can overwrite the live full KV.
void Engine::archive_prefix(bool flush) {
  // A checkpoint including the last prompt token cannot serve an identical
  // retry. Keep its shorter prompt boundary too, with the newest entry MRU.
  const bool retry = last_prompt_ > 0 && ckpt_.aligned_pos >= last_prompt_ &&
                     replay_anchor_.aligned_pos > 0 && replay_anchor_.aligned_pos < last_prompt_;
  bool saved_retry = false;
  if (retry) {
    const bool both_fit = replay_anchor_.host_bytes() + ckpt_.host_bytes() <=
                          (size_t(cfg_.context_cache_mib) << 20);
    saved_retry = archive_snapshot(replay_anchor_, flush || !both_fit);
  }
  if (!archive_snapshot(ckpt_, flush) && !saved_retry) archive_snapshot(replay_anchor_, flush);
}

void Engine::evict_for(size_t bytes) {
  const size_t budget = size_t(cfg_.context_cache_mib) << 20;
  size_t used = inactive_bytes();
  while (!inactive_.empty() && used > budget - bytes) {
    used -= inactive_.back().host_bytes();
    if (disk_cache_) {
      if (kv_.shared) disk_cache_->save_async(std::move(inactive_.back()));
      else disk_cache_->save(inactive_.back());
    }
    inactive_.pop_back();
  }
}

bool Engine::archive_snapshot(PrefixSnapshot& s, bool flush) {
  if (s.aligned_pos <= 0 || s.aligned_pos > pos_ || s.aligned_pos % PAGE_TOKENS ||
      !s.valid_windows() || !checkpoint_matches(s, resident_ids_, resident_spans_) ||
      (cfg_.cold_prefix_only && !s.replayable)) return false;
  const size_t budget = size_t(cfg_.context_cache_mib) << 20;
  const size_t bytes = s.host_bytes();
  const bool keep = !flush && bytes <= budget;
  // The synchronous path also persists hot progress on a switch.
  const bool persist = disk_cache_ && (!keep || !s.replayable) && disk_cache_->fits(s);
  if (!keep && !persist) return false;
  if (keep && !kv_.shared) evict_for(bytes);
  try {
    if (!s.full) {
      const auto mem = query_mem_stats();
      // File-backed model pages can be reclaimed. Bound private allocations
      // by system commit as well as the per-engine cache budget.
      if (mem.ram_ok && mem.ram_avail_commit_bytes < bytes + (512ull << 20)) return false;
      s.full = std::make_unique_for_overwrite<uint8_t[]>(s.full_bytes());
      if (!transfer_full_prefix(s, false)) {
        s.full.reset();
        return false;
      }
    }
    // In batch mode retained mirrors use write-back on eviction/drain.
    // Disk-only snapshots detach completely before their slot is recycled.
    if (kv_.shared && persist && !keep) {
      disk_cache_->save_async(std::move(s));
      return true;
    }
    const bool saved = persist && !kv_.shared && disk_cache_->save(s);
    if (keep) {
      if (kv_.shared) evict_for(bytes);
      inactive_.push_front(std::move(s));
    }
    else s.full.reset(); // Release a disk-only retry before staging the latest prefix.
    return saved || keep;
  } catch (const std::bad_alloc&) {
    // A cache miss is preferable to failing a request under memory pressure.
    s.full.reset();
    return false;
  }
}

void Engine::set_draft_feats(float* d_feats_buf) {
  if (d_draft_feats_ != d_feats_buf) {
    d_draft_feats_ = d_feats_buf;
    destroy_graphs();
  }
}

void Engine::wait_h2d(int slot) { CK_HIP(hipEventSynchronize(ev_h2d_[slot])); }
void Engine::record_h2d(int slot) { CK_HIP(hipEventRecord(ev_h2d_[slot], stream_)); }

void Engine::upload_pos(int pos0, int slot) {
  *h_pos_[slot] = pos0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], sizeof(int), hipMemcpyHostToDevice, stream_));
}

void Engine::embed_to_gpu(const int* ids, int T, float* d_dst) {
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(ids, T, h_eraw_[slot]);
  CK_HIP(hipMemcpyAsync(d_dst, h_eraw_[slot], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);
}

hipGraphExec_t& Engine::sampled_graph(bool tree) {
  const int lane = kv_.shared ? kv_.shared->bound : 0;
  return tree ? graph_ver16_tree_sampled_[lane] : graph_ver16_sampled_[lane];
}

void Engine::destroy_graphs() {
  for (auto& g : graph_ver16_sampled_) if (g) (void)hipGraphExecDestroy(std::exchange(g, nullptr));
  for (auto& g : graph_ver16_tree_sampled_) if (g) (void)hipGraphExecDestroy(std::exchange(g, nullptr));
  if (graph_dec1_)   { (void)hipGraphExecDestroy(graph_dec1_);   graph_dec1_   = nullptr; }
  if (graph_ver16_tree_) { (void)hipGraphExecDestroy(graph_ver16_tree_); graph_ver16_tree_ = nullptr; }
  if (graph_ver32_)  { (void)hipGraphExecDestroy(graph_ver32_);  graph_ver32_  = nullptr; }
  if (graph_ver16_)  { (void)hipGraphExecDestroy(graph_ver16_);  graph_ver16_  = nullptr; }
  if (graph_pre256_) { (void)hipGraphExecDestroy(graph_pre256_); graph_pre256_ = nullptr; }
  graph_kv_gen_ = UINT64_MAX;
}

void Engine::ensure_graphs(bool need_ver32, bool need_tree, bool sampled_top128) {
  if (!cfg_.use_graphs) return;
  const bool current = graph_dec1_ && graph_ver16_ && graph_pre256_ && graph_kv_gen_ == kv_.generation;
  if (current && (!need_ver32 || graph_ver32_) &&
      (sampled_top128 ? sampled_graph(need_tree) != nullptr : !need_tree || graph_ver16_tree_)) return;
  if (!current) destroy_graphs();

  hipStream_t saved = stream_;
  if (!graphs_warmed_) {
    // Warm up lazily cached functions only once at pos_ == 0 (never overwrite live KV!)
    assert_kv_writable(0, std::max(16, cfg_.max_t));
    int dummy_pos = 0;
    CK_HIP(hipMemsetAsync(d_eraw_, 0, (size_t)cfg_.max_t * H * 4, saved));
    CK_HIP(hipMemcpyAsync(d_pos_, &dummy_pos, sizeof(int), hipMemcpyHostToDevice, saved));
    CK_HIP(hipStreamSynchronize(saved));
    run_forward_body(1, true); run_head_t1(1);
    run_forward_body(16, true); run_verify_head(16);
    run_forward_body(cfg_.max_t, false);
    CK_HIP(hipStreamSynchronize(saved));
    graphs_warmed_ = true;
  }
  if (d_draft_feats_) {
    (void)get_fn("capture_feat");
  }

  auto capture = [&](auto fn) -> hipGraphExec_t {
    hipGraph_t g = nullptr;
    hipGraphExec_t exec = nullptr;
    CK_HIP(hipStreamBeginCapture(cap_stream_, hipStreamCaptureModeRelaxed));
    stream_ = cap_stream_;
    try {
      fn();
    } catch (...) {
      stream_ = saved;
      if (hipStreamEndCapture(cap_stream_, &g) == hipSuccess && g) (void)hipGraphDestroy(g);
      throw;
    }
    stream_ = saved;
    CK_HIP(hipStreamEndCapture(cap_stream_, &g));
    const auto status = hipGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    (void)hipGraphDestroy(g);
    CK_HIP(status);
    return exec;
  };

  if (sampled_top128 && !sampled_graph(need_tree)) {
    ensure_top128_host(true);
    (void)get_fn("sample_top128_tiles");
    (void)get_fn("sample_top128_rows");
    (void)get_fn("sample_exp_sum_dev");
    sampled_graph(need_tree) = capture([&]() {
      run_forward_body(16, true, need_tree);
      run_verify_head(16, true);
    });
  }
  if (need_tree && !sampled_top128 && !graph_ver16_tree_)
    graph_ver16_tree_ = capture([&]() { run_forward_body(16, true, true); run_verify_head(16); });
  if (need_ver32 && !graph_ver32_ && can_verify32())
    graph_ver32_ = capture([&]() { run_forward_body(32, true); run_verify_head(32); });
  if (current) return;
  graph_dec1_   = capture([&]() { run_forward_body(1, true); run_head_t1(1); });
  graph_ver16_  = capture([&]() { run_forward_body(16, true); run_verify_head(16); });
  graph_pre256_ = capture([&]() { run_forward_body(cfg_.max_t, false); });
  graph_kv_gen_ = kv_.generation;
  std::printf("[GRAPHS] captured decode(1) + verify(16, FP16-WMMA) + prefill(%d)\n", cfg_.max_t);
  std::fflush(stdout);
}

// =========================================================================
// Linear dispatches:
//   - T == 1:    P2PERM exact GEMV (nsk=8, 553 GB/s!)
//   - T <= 16:   LOSSLESS FP16-WMMA (P2PERM / Q4 -> ZERO INT8 act quant error!)
//   - T > 16:    P2PERM DB 4p INT8-WMMA (83.5 ms 52L, bit-exact s8+r+exp2_lut!)
// =========================================================================
void Engine::run_linear(const TernaryWeight& w, float* xin, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&xin, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_f16", K >> 9, 1, 1, 128, ah);
    int nsk = 8, gx = (rows + 127) / 128;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &rows, &K, &nsk};
    launch_timed(2, "gemv_p2_f16z_sk", gx, nsk, 1, 256, ag);
    void* as[] = {&d_part_, &out, &rows, &nsk};
    launch_timed(8, "sum_partials", (rows / 4 + 255) / 256, 1, 1, 256, as);
    return;
  }
  if (T <= 16) {
    void* ap[] = {&xin, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_f16", T * (K >> 9), 1, 1, 128, ap);
    int gx = (rows + 127) / 128;
    int nsk = (gx <= 64) ? 8 : 2;
    int total_out = T * rows;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &T, &rows, &K, &nsk};
    launch_timed(2, "gemm_f16_v16_p2_gs_sk", gx, 1, nsk, 256, ag);
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    return;
  }
  void* ap[] = {&xin, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_i8b_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                const_cast<float**>(&w.r), &out, &T, &rows, &K};
  launch_timed(2, "gemm_p2_db_4p", gx * gy, 1, 1, 256, ag);
}

void Engine::run_linear_q(const QuantWeight& w, float* xin, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&xin, const_cast<float**>(&w.d), &d_z_, &K};
    launch_timed(1, "prep_hadamard_v2", K >> 9, 1, 1, 128, ah);
    if (rows <= 512 && K >= 1024) {
      const char* fn = w.f16_s ? "gemv_q4_nosk_f16" : "gemv_q4_nosk_f32";
      void* ag[] = {&d_z_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &out, &rows, &K};
      launch_timed(3, fn, (rows + 1) / 2, 1, 1, 256, ag);
    } else {
      const char* fn = w.f16_s ? "gemv_q4_f16" : "gemv_q4_f32";
      void* ag[] = {&d_z_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &out, &rows, &K};
      launch_timed(3, fn, (rows + 7) / 8, 1, 1, 256, ag);
    }
    return;
  }
  if (T <= 16) {
    // LOSSLESS FP16-WMMA for k_proj/v_proj at verify16 (split-K saturates all 32 WGPs!)
    void* ap[] = {&xin, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_f16", T * (K >> 9), 1, 1, 128, ap);
    if (rows <= 512 && K >= 2048) {
      int nsk = 26;
      int total_out = T * rows;
      const char* fn = w.f16_s ? "gemm_q4_f16_16_sk_f16" : "gemm_q4_f16_16_sk_f32";
      void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &d_part_, &T, &rows, &K, &nsk};
      launch_timed(3, fn, (rows + 127) / 128, 1, nsk, 256, ag);
      void* as[] = {&d_part_, &out, &total_out, &nsk};
      launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    } else {
      const char* fn = w.f16_s ? "gemm_q4_f16_16_f16" : "gemm_q4_f16_16_f32";
      void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &out, &T, &rows, &K};
      launch_timed(3, fn, (rows + 127) / 128, 1, 1, 256, ag);
    }
    return;
  }
  const char* fn_sk = w.f16_s ? "gemm_q4_i8_sk128_f16" : "gemm_q4_i8_sk128_f32";
  void* ap[] = {&xin, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_i8b_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  int skchunk = 512;
  int nsk = (K + skchunk - 1) / skchunk;
  int total_out = T * rows;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &d_part_, &T, &rows, &K, &skchunk};
  launch_timed(3, fn_sk, gx, gy, nsk, 256, ag);
  void* as[] = {&d_part_, &out, &total_out, &nsk};
  launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
}

void Engine::run_o_proj(const TernaryWeight& w, float* attn, float* gate, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&attn, &gate, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_sig_f16", K >> 9, 1, 1, 128, ah);
    int nsk = 8, gx = (rows + 127) / 128;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &rows, &K, &nsk};
    launch_timed(2, "gemv_p2_f16z_sk", gx, nsk, 1, 256, ag);
    void* as[] = {&d_part_, &out, &rows, &nsk};
    launch_timed(8, "sum_partials", (rows / 4 + 255) / 256, 1, 1, 256, as);
    return;
  }
  if (T <= 16) {
    void* ap[] = {&attn, &gate, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_sig_f16", T * (K >> 9), 1, 1, 128, ap);
    int gx = (rows + 127) / 128;
    int nsk = (gx <= 64) ? 8 : 2;
    int total_out = T * rows;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &T, &rows, &K, &nsk};
    launch_timed(2, "gemm_f16_v16_p2_gs_sk", gx, 1, nsk, 256, ag);
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    return;
  }
  void* ap[] = {&attn, &gate, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_i8b_sig_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                const_cast<float**>(&w.r), &out, &T, &rows, &K};
  launch_timed(2, "gemm_p2_db_4p", gx * gy, 1, 1, 256, ag);
}

void Engine::run_linear_silu_down(const TernaryWeight& w, float* m1, float* m2, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&m1, &m2, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_silu_f16", K >> 9, 1, 1, 128, ah);
    int nsk = 8, gx = (rows + 127) / 128;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &rows, &K, &nsk};
    launch_timed(2, "gemv_p2_f16z_sk", gx, nsk, 1, 256, ag);
    void* as[] = {&d_part_, &out, &rows, &nsk};
    launch_timed(8, "sum_partials", (rows / 4 + 255) / 256, 1, 1, 256, as);
    return;
  }
  if (T <= 16) {
    void* ap[] = {&m1, &m2, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_silu_f16", T * (K >> 9), 1, 1, 128, ap);
    int gx = (rows + 127) / 128;
    int nsk = (gx <= 64) ? 8 : 2;
    int total_out = T * rows;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &T, &rows, &K, &nsk};
    launch_timed(2, "gemm_f16_v16_p2_gs_sk", gx, 1, nsk, 256, ag);
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    return;
  }
  void* ap[] = {&m1, &m2, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_silu_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                const_cast<float**>(&w.r), &out, &T, &rows, &K};
  launch_timed(2, "gemm_p2_db_4p", gx * gy, 1, 1, 256, ag);
}

static const char* ggml_kernel_suffix(uint32_t type) {
  switch (type) {
    case GGML_TYPE_Q8_0:    return "Q8_0";
    case GGML_TYPE_Q2_0:    return "Q2_0";
    case GGML_TYPE_Q2_K:    return "Q2_K";
    case GGML_TYPE_Q3_K:    return "Q3_K";
    case GGML_TYPE_Q4_K:    return "Q4_K";
    case GGML_TYPE_Q5_K:    return "Q5_K";
    case GGML_TYPE_Q6_K:    return "Q6_K";
    case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
    case GGML_TYPE_IQ2_XS:  return "IQ2_XS";
    case GGML_TYPE_IQ2_S:   return "IQ2_S";
    case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
    case GGML_TYPE_IQ3_S:   return "IQ3_S";
    case GGML_TYPE_IQ1_S:   return "IQ1_S";
    case GGML_TYPE_IQ1_M:   return "IQ1_M";
    case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
    default:
      if (StrictLoad::current)
        throw std::runtime_error("Unsupported decoder GGML quant type " + std::to_string(type));
      std::fprintf(stderr, "Unsupported GGML quant type %u in kernel dispatch\n", type);
      std::exit(1);
  }
}

struct GgufPre64 {
  int gx, gy, nsk;
  bool direct;
};

static constexpr GgufPre64 gguf_pre64(const GgufWeight& w, int T, int max_t) {
  int gx = (w.rows + 63) / 64;
  int gy = (T + 255) / 256;
  int nsb = w.K >> 8;
  int nsk = (gx <= 8 && T <= max_t) ? std::min(nsb, 13) : 1;
  bool direct = T == 256 && nsk == 1 && (w.rows & 63) == 0 && w.K > 0 && (w.K & 255) == 0;
  return {gx, gy, nsk, direct};
}

// Packed T=256 only. Match pre64_pipeline and pre64_tail in ggml_kernels.hip.
// Keep the first full tiles and divide the final eight along the token axis.
static constexpr int gguf_pre64_direct_grid(const GgufWeight& w) {
  if (w.type != GGML_TYPE_Q8_0 && w.type != GGML_TYPE_Q5_K && w.type != GGML_TYPE_Q6_K) {
    if (w.rows == H && (w.K == Q_DIM || w.K == INTER)) return 96 + 8 * 4; // O, down
    if (w.rows == INTER && w.K == H) return 304 + 8 * 2; // gate, up
  }
  return w.rows / 64;
}

// Plain and fused direct kernels have the same launch bound.
static constexpr int gguf_pre64_direct_threads(uint32_t type) {
  return type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S ? 128 : 256;
}

// The row-major layout, when needed, always starts at d_zh_. A mixed group
// (e.g. Q/gate and split-K K/V) gets both layouts from one conversion.
const _Float16* Engine::prepare_gguf_input(const float* xin, int T, int K,
                                           std::initializer_list<const GgufWeight*> consumers) {
  if (T == 1) return nullptr;
  int n = T * K;
  if (T == 256) {
    bool need_packed = false, need_plain = false;
    for (const auto* w : consumers) {
      if (w->K != K) { need_packed = false; break; }
      if (gguf_pre64(*w, T, cfg_.max_t).direct) need_packed = true;
      else need_plain = true;
    }
    if (need_packed && (size_t)n * (need_plain ? 2 : 1) <= (size_t)cfg_.max_t * INTER) {
      _Float16* plain = need_plain ? d_zh_ : nullptr;
      _Float16* packed = need_plain ? d_zh_ + n : d_zh_;
      void* ac[] = {&xin, &packed, &plain, &n};
      launch_timed(1, "f32_to_f16_packed256", n / (256 * 8), 1, 1, 256, ac);
      return packed;
    }
  }
  void* ac[] = {&xin, &d_zh_, &n};
  launch_timed(1, "f32_to_f16_plain", (n + 255) / 256, 1, 1, 256, ac);
  return nullptr;
}

void Engine::launch_gguf_splitk(const GgufWeight& w, float* xin, float* dst, int T, int nsk, int bucket) {
  int K = w.K, rows = w.rows, gx = (rows + 127) / 128;
  const char* suf = ggml_kernel_suffix(w.type);
  char kname[64];
  if (T == 1) {
    std::snprintf(kname, sizeof(kname), "ggml_gemv_sk_%s", suf);
    void* ag[] = {&xin, const_cast<uint8_t**>(&w.data), &dst, &rows, &K, &nsk};
    // Change only the number of rows per workgroup. Each dot product
    // still uses the same wave lanes and split boundaries.
    if (!d_draft_feats_ && (rows == H || rows == INTER))
      launch_timed(bucket, kname, (rows + 63) / 64, nsk, 1, 128, ag);
    else
      launch_timed(bucket, kname, gx, nsk, 1, 256, ag);
  } else {
    // Only the paired IQ4_XS codebook supports a tail of whole 16-row waves.
    // Its split boundaries use shifts. Other formats keep their 128-row tiles.
    const bool full_tile = T == 16 && (w.type == GGML_TYPE_IQ4_XS
        ? rows % 16 == 0 && (nsk == 1 || nsk == 2 || nsk == 4)
        : rows % 128 == 0);
    std::snprintf(kname, sizeof(kname), T == 32 ? "ggml_gemm_v32_full_%s" :
                  full_tile ? "ggml_gemm_v16_full_%s" : "ggml_gemm_v16_sk_%s", suf);
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.data), &dst, &T, &rows, &K, &nsk};
    launch_timed(bucket, kname, gx, 1, nsk, 256, ag);
  }
}

void Engine::run_gguf_linear(const GgufWeight& w, float* xin, float* out, int T, bool x_already_f16,
                             int bucket, const _Float16* packed256, bool verify32) {
  int K = w.K, rows = w.rows;
  if (T > 1 && !x_already_f16) packed256 = prepare_gguf_input(xin, T, K, {&w});

  if (T <= 16 || verify32) {
    int nsk = gguf_splits(rows, K);
    launch_gguf_splitk(w, xin, nsk > 1 ? d_part_ : out, T, nsk, bucket);
    if (nsk > 1) {
      int total_out = T * rows;
      void* as[] = {&d_part_, &out, &total_out, &nsk};
      launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    }
    return;
  }

  const char* suf = ggml_kernel_suffix(w.type);
  char kname[64];
  // Prefill T > 16: cooperative 64x256 WMMA (1x weight read & 1x dequant across all 256 tokens!)
  auto [gx, gy, nsk, direct] = gguf_pre64(w, T, cfg_.max_t);
  bool use_packed = direct && packed256;
  if (use_packed) gx = gguf_pre64_direct_grid(w);
  const _Float16* xh = use_packed ? packed256 : d_zh_;
  std::snprintf(kname, sizeof(kname), use_packed ? "ggml_gemm_pre64_direct_%s" : "ggml_gemm_pre64_%s", suf);
  float* dst = (nsk > 1) ? d_part_ : out;
  void* ag[] = {&xh, const_cast<uint8_t**>(&w.data), &dst, &T, &rows, &K, &nsk};
  launch_timed(bucket, kname, gx * gy, nsk, 1, use_packed ? gguf_pre64_direct_threads(w.type) : 256, ag);
  if (nsk > 1) {
    int total_out = T * rows;
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
  }
}

void Engine::apply_weight_delta(int layer, int branch, int T, float* y, const float* x,
                                const _Float16* packed) {
  const auto& slot = delta_->slots[layer][branch];
  if (!slot.rank) return;
  int rank = slot.rank;
  auto [rows, k] = DELTA_SHAPES[branch];
  int layout = !delta_->residual ? 0 : T == 1 ? 1 : packed ? 3 : 2;
  const void* input = T == 1 ? static_cast<const void*>(x) :
                               static_cast<const void*>(packed ? packed : d_zh_);
  const auto* gains = reinterpret_cast<const float*>(delta_->data + slot.offset);
  void* args[] = {&y, &input, &gains, &rank, &k, &layout, &rows};
  launch_timed(12, "weight_delta", T, 1, 1, 256, args);
}

void Engine::apply_weight_delta_split4(int layer, int branch, int T, float* y, const float* part,
                                       const float* x, const _Float16* packed) {
  const auto& slot = delta_->slots[layer][branch];
  if (!slot.rank) return;
  int rank = slot.rank;
  auto [rows, k] = DELTA_SHAPES[branch];
  int layout = !delta_->residual ? 0 : T == 1 ? 1 : packed ? 3 : 2;
  const void* input = T == 1 ? static_cast<const void*>(x) :
                               static_cast<const void*>(packed ? packed : d_zh_);
  const auto* gains = reinterpret_cast<const float*>(delta_->data + slot.offset);
  void* args[] = {&y, &part, &input, &gains, &rank, &k, &layout, &rows, &T};
  launch_timed(12, "weight_delta_split4", T, 1, 1, 256, args);
}

void Engine::run_forward_body(int T, bool with_head, bool tree) {
  // One choice outside the layer loop. The unpatched graph has no delta nodes.
  if (delta_) run_forward_impl<true>(T, with_head, tree);
  else run_forward_impl<false>(T, with_head, tree);
}

void Engine::run_forward_pair(const PairInput& input, PairWriter writer) {
  if (!writer || !can_verify32() || cfg_.max_slots != 2) throw std::logic_error("invalid paired forward");
  if (delta_) run_forward_impl<true, true>(32, true, false, &input, writer);
  else run_forward_impl<false, true>(32, true, false, &input, writer);
}

template<bool Patched, bool Paired>
void Engine::run_forward_impl(int T, bool with_head, bool tree, const PairInput* pair, PairWriter writer) {
  int hdim = H, mode2 = 2, mode0 = 0;
  float eps = RMS_EPS, peps = POST_NORM_EPS, qs = Q_SCALE;
  void* ae[] = {&d_eraw_, &weights_.final_norm, &d_x_, &hdim, &eps, &mode2};
  launch_timed(0, "rms_norm", T, 1, 1, 256, ae);

  static const int CAP_SLOTS[LAYERS] = {
    -1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     4,-1,-1
  };

  // A fused FFN boundary produces the next layer's input. Decide for the
  // entire chain before replacing any FP32 d_h_ producer.
  auto direct = [&](const GgufWeight& w, int rows, int k) {
    return w.rows == rows && w.K == k && gguf_pre64(w, T, cfg_.max_t).direct;
  };
  auto split_q8 = [&](const GgufWeight& w) {
    return w.type == GGML_TYPE_Q8_0 && w.rows == 256 && w.K == 6656 &&
           gguf_pre64(w, T, cfg_.max_t).nsk == 13;
  };
  const bool packed_chain = weights_.is_gguf && T == 256 && cfg_.max_t == 256 &&
      LAYERS == 52 && H == 6656 && Q_DIM == 4096 && KV_DIM == 256 && INTER == 19968 &&
      std::all_of(weights_.layers.begin(), weights_.layers.end(), [&](const LayerWeights& L) {
        return direct(L.g_q, Q_DIM, H) && direct(L.g_gate, Q_DIM, H) && direct(L.g_o, H, Q_DIM) &&
               direct(L.g_mlp_gate, INTER, H) && direct(L.g_mlp_up, INTER, H) &&
               direct(L.g_mlp_down, H, INTER) && split_q8(L.g_k) && split_q8(L.g_v);
      });
  // The grouped writers reduce gate partials to FP32 before the merge
  // applies sigmoid, so a gate residual can keep both producer fusions.
  const bool grouped = with_head && weights_.is_gguf && (T == 1 || T == 16 || T == 32) &&
      std::all_of(weights_.layers.begin(), weights_.layers.end(), [](const LayerWeights& L) {
        auto shape = [](const GgufWeight& w, int rows) { return w.rows == rows && w.K == H; };
        return shape(L.g_q, Q_DIM) && shape(L.g_k, KV_DIM) && shape(L.g_v, KV_DIM) &&
               shape(L.g_gate, Q_DIM) && shape(L.g_mlp_gate, INTER) && shape(L.g_mlp_up, INTER);
      });
  // Carry the next normalized input across layer boundaries in d_h_ (raw)
  // or d_zh_ (verify). Feature taps only read the updated FP32 residual.
  static_assert(gguf_splits(H, Q_DIM) == 4 && gguf_splits(H, INTER) == 4);
  const bool chain = grouped &&
      std::all_of(weights_.layers.begin(), weights_.layers.end(), [](const LayerWeights& L) {
        return L.g_o.rows == H && L.g_o.K == Q_DIM && L.g_mlp_down.rows == H && L.g_mlp_down.K == INTER;
      });
  const bool raw = chain && T == 1;
  const bool wide = with_head && T == 32;
  if (wide && !chain) throw std::invalid_argument("verify32 requires standard GGUF decoder shapes");
  const bool verify = chain && (T == 16 || wide);
  if (tree && !(verify && T == 16))
    throw std::invalid_argument("Tree verification requires grouped GGUF verify16");
  // The verify chain guarantees full H -> INTER tiles for both producers.
  // A gate/up delta needs the original split planes and normalized input.
  auto local_ffn = [&](int layer) {
    if (!verify || FFN_SPLITS != 2 || H != 26 * 256) return false;
    if constexpr (Patched) {
      for (int b = 0; b < (int)DELTA_SHAPES.size(); ++b) {
        if (DELTA_SHAPES[b].k == H && DELTA_SHAPES[b].rows == INTER &&
            delta_->has_slot(layer, b)) return false;
      }
    }
    return true;
  };
  auto* ffn_input = reinterpret_cast<_Float16*>(d_m2_);
  auto finish_projection = [&](int layer, int branch, const GgufWeight& w, float* x,
                               const float* post, const float* pre) {
    void* out = verify ? static_cast<void*>(d_zh_) : static_cast<void*>(d_h_);
    if (branch == DELTA_O && local_ffn(layer)) out = ffn_input;
    if constexpr (Patched) {
      if (delta_->has_slot(layer, branch)) {
        // Keep y in FP32 and the original gated input live through the delta.
        // Only then may the next RMS overwrite d_zh_ (residual layout 2).
        float* y = branch == DELTA_DOWN ? d_downbuf_ : d_obuf_;
        launch_gguf_splitk(w, x, d_part_, T, 4, 2);
        apply_weight_delta_split4(layer, branch, T, y, d_part_, x, nullptr);
        void* args[] = {&d_x_, &y, &post, &pre, &out};
        launch_timed(0, wide ? "ver32_norm_delta" : verify ? "ver16_norm_delta" : "raw_norm_delta", T, 1, 1, 256, args);
        return;
      }
    }
    launch_gguf_splitk(w, x, d_part_, T, 4, 2);
    void* args[] = {&d_x_, &d_part_, &post, &pre, &out};
    launch_timed(0, wide ? "ver32_norm_split4" : verify ? "ver16_norm_split4" : "raw_norm_split4", T, 1, 1, 256, args);
  };
  // Set false for the norm-only A/B. Only the original K/V need plain FP16.
  constexpr bool pair_q8_kv = true;
  const bool paired_kv = packed_chain && pair_q8_kv;
  _Float16* attn_plain = packed_chain && !paired_kv ? d_zh_ : nullptr;
  _Float16* attn_packed = attn_plain ? d_zh_ + T * H : d_zh_;
  float* linear_input = packed_chain ? nullptr : d_h_;
  // The GEMM still reads its packed input from d_zh_. Reuse its FP32 output slot.
  auto gated_gemm = [&](const char* op, const GgufWeight& w, const _Float16* input,
                        const float* other, float* slot) {
    int rows = w.rows, K = w.K;
    auto* out = reinterpret_cast<_Float16*>(slot);
    char name[64];
    std::snprintf(name, sizeof(name), "ggml_gemm_pre64_direct_%s_%s", op, ggml_kernel_suffix(w.type));
    void* args[] = {&input, const_cast<uint8_t**>(&w.data), &other, &out, &rows, &K};
    launch_timed(2, name, gguf_pre64_direct_grid(w), 1, 1, gguf_pre64_direct_threads(w.type), args);
    return out;
  };
  auto add_norm_pack = [&](float* src, const float* post, const float* pre,
                           _Float16* packed, _Float16* plain) {
    void* args[] = {&d_x_, &src, &post, &pre, &packed, &plain};
    launch_timed(0, "r3_add_norm_pack256", T, 1, 1, 256, args);
  };
  if (packed_chain) {
    void* args[] = {&d_x_, &weights_.layers[0].input_ln, &attn_packed, &attn_plain};
    launch_timed(0, "r3_norm_pack256", T, 1, 1, 256, args);
  }

  for (int li = 0; li < LAYERS; li++) {
    const LayerWeights& L = weights_.layers[li];
    const bool gate_delta = Patched && delta_->has_slot(li, DELTA_ATTN_GATE);
    // Use exactly the activation consumed by the GGUF projection, including
    // fused packed256 slots. Apply after reduction, before sigmoid or post-RMS.
    auto project = [&](int branch, const GgufWeight& w, float* x, float* y,
                       const _Float16* packed = nullptr) {
      run_gguf_linear(w, x, y, T, T > 1, 2, packed, wide);
      if constexpr (Patched) apply_weight_delta(li, branch, T, y, x, packed);
    };
    if (!packed_chain && (!chain || li == 0)) {
      void* an1[] = {&d_x_, const_cast<float**>(&L.input_ln), &d_h_, &hdim, &eps, &mode0};
      launch_timed(0, "rms_norm", T, 1, 1, 256, an1);
    }

    const bool raw_pair = raw && L.g_k.type == GGML_TYPE_Q8_0 && L.g_v.type == GGML_TYPE_Q8_0;
    if (grouped) {
      if (!verify || li == 0) prepare_gguf_input(d_h_, T, H, {&L.g_q, &L.g_k, &L.g_v, &L.g_gate});
      float* q = d_part_;
      float* k = q + Q_SPLITS * T * Q_DIM;
      float* v = k + KV_SPLITS * T * KV_DIM;
      float* gate = v + KV_SPLITS * T * KV_DIM;
      if (raw_pair) {
        // Schedule each short K/V projection alongside a larger one. The
        // following sum still consumes the four original partial buffers.
        static_assert(Q_DIM == 4096 && KV_DIM == 256 && H == 6656);
        constexpr int groups = (Q_DIM * Q_SPLITS + KV_DIM * KV_SPLITS) / 128;
        auto pair = [&](const GgufWeight& w, const GgufWeight& kv, float* y, float* y8) {
          char name[64];
          std::snprintf(name, sizeof(name), "raw_pair_%s", ggml_kernel_suffix(w.type));
          auto* weight = w.data;
          auto* weight8 = kv.data;
          void* args[] = {&d_h_, &weight, &weight8, &y, &y8};
          launch_timed(2, name, groups, 1, 1, 256, args);
        };
        pair(L.g_q, L.g_k, q, k);
        pair(L.g_gate, L.g_v, gate, v);
      } else {
        launch_gguf_splitk(L.g_q, d_h_, q, T, Q_SPLITS, 2);
        if (verify && L.g_k.type == GGML_TYPE_Q8_0 && L.g_v.type == GGML_TYPE_Q8_0) {
          // Four waves per projection share the same K256 activation tile.
          static_assert(KV_DIM == 256 && H == 256 * KV_SPLITS);
          auto* wk = L.g_k.data;
          auto* wv = L.g_v.data;
          void* args[] = {&d_zh_, &wk, &wv, &k, &v};
          launch_timed(3, wide ? "ver32_kv_q8_0" : "ver16_kv_q8_0", KV_DIM / 64, 1, KV_SPLITS, 256, args);
        } else {
          launch_gguf_splitk(L.g_k, d_h_, k, T, KV_SPLITS, 3);
          launch_gguf_splitk(L.g_v, d_h_, v, T, KV_SPLITS, 3);
        }
        launch_gguf_splitk(L.g_gate, d_h_, gate, T, Q_SPLITS, 2);
        if (!verify) {
          void* args[] = {&q, &k, &v, &gate, &d_qbuf_, &d_kbuf_, &d_vbuf_, &d_gatebuf_};
          launch_timed(8, "ggml_sum_qkvg", (KV_DIM + Q_DIM / 4) / 64, 2, T, 64, args);
        }
      }
    } else if (weights_.is_gguf) {
      const auto* packed = packed_chain ? attn_packed :
          prepare_gguf_input(d_h_, T, H, {&L.g_q, &L.g_k, &L.g_v, &L.g_gate});
      run_gguf_linear(L.g_q, linear_input, d_qbuf_, T, T > 1, 2, packed);
      if (paired_kv) {
        // d_h_ is now free for exactly 2 * 13 * 256 * 256 FP32 partials.
        void* akv[] = {&attn_packed, const_cast<uint8_t**>(&L.g_k.data),
                       const_cast<uint8_t**>(&L.g_v.data), &d_h_};
        launch_timed(3, "r3_q8_kv256", 8, 13, 1, 256, akv);
      } else {
        run_gguf_linear(L.g_k, linear_input, d_kbuf_, T, T > 1, 3, packed);
        run_gguf_linear(L.g_v, linear_input, d_vbuf_, T, T > 1, 3, packed);
      }
      // A patched gate needs plain FP32 logits. Keep the packed input and
      // the rest of the chain, including the paired K/V that reuses d_h_.
      if (!packed_chain || gate_delta)
        project(DELTA_ATTN_GATE, L.g_gate, linear_input, d_gatebuf_, packed);
    } else if (T == 1) {
      _Float16* zh0 = d_zh_;
      _Float16* zh1 = d_zh_ + H;
      float* z1 = d_z_;
      float* z2 = d_z_ + H;
      void* ap2h[] = {&d_h_, const_cast<float**>(&L.q_proj.d), const_cast<float**>(&L.gate_proj.d),
                      &zh0, &zh1, &hdim};
      launch_timed(1, "prep_hadamard2_f16", 2 * (H >> 9), 1, 1, 128, ap2h);
      void* ap2f[] = {&d_h_, const_cast<float**>(&L.k_proj.d), const_cast<float**>(&L.v_proj.d),
                      &z1, &z2, &hdim};
      launch_timed(1, "prep_hadamard2_v2", 2 * (H >> 9), 1, 1, 128, ap2f);
      int nsk = 8;
      int qr = L.q_proj.rows, kr = L.k_proj.rows, vr = L.v_proj.rows, gr = L.gate_proj.rows;
      void* aq[] = {&zh0, const_cast<uint8_t**>(&L.q_proj.p2), const_cast<uint32_t**>(&L.q_proj.gs),
                    const_cast<float**>(&L.q_proj.r), &d_part_, &qr, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (qr + 127) / 128, nsk, 1, 256, aq);
      void* asq[] = {&d_part_, &d_qbuf_, &qr, &nsk};
      launch_timed(8, "sum_partials", (qr / 4 + 255) / 256, 1, 1, 256, asq);
      const char* fn_k = L.k_proj.f16_s ? "gemv_q4_nosk_f16" : "gemv_q4_nosk_f32";
      void* ak[] = {&z1, const_cast<uint8_t**>(&L.k_proj.q), const_cast<void**>(&L.k_proj.s), &d_kbuf_, &kr, &hdim};
      launch_timed(3, fn_k, (kr + 1) / 2, 1, 1, 256, ak);
      const char* fn_v = L.v_proj.f16_s ? "gemv_q4_nosk_f16" : "gemv_q4_nosk_f32";
      void* av[] = {&z2, const_cast<uint8_t**>(&L.v_proj.q), const_cast<void**>(&L.v_proj.s), &d_vbuf_, &vr, &hdim};
      launch_timed(3, fn_v, (vr + 1) / 2, 1, 1, 256, av);
      void* agt[] = {&zh1, const_cast<uint8_t**>(&L.gate_proj.p2), const_cast<uint32_t**>(&L.gate_proj.gs),
                     const_cast<float**>(&L.gate_proj.r), &d_part_, &gr, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (gr + 127) / 128, nsk, 1, 256, agt);
      void* asg[] = {&d_part_, &d_gatebuf_, &gr, &nsk};
      launch_timed(8, "sum_partials", (gr / 4 + 255) / 256, 1, 1, 256, asg);
    } else {
      run_linear(L.q_proj, d_h_, d_qbuf_, T);
      run_linear_q(L.k_proj, d_h_, d_kbuf_, T);
      run_linear_q(L.v_proj, d_h_, d_vbuf_, T);
      run_linear(L.gate_proj, d_h_, d_gatebuf_, T);
    }

    // raw_pair and the verify GEMM only write split planes. The Q/K writer
    // (or ggml_sum_qkvg for unpaired raw) materializes d_gatebuf_. The
    // normalized input is still live in d_h_ (raw) or d_zh_ (verify).
    auto finish_grouped_gate = [&] {
      if (chain && gate_delta)
        apply_weight_delta(li, DELTA_ATTN_GATE, T, d_gatebuf_, d_h_, nullptr);
    };
    // One group per Q/K head plus one group per 128 gate float4s.
    static_assert(HD == 128 && HEADS == 16 * KVH && KVH == 2);
    static_assert(WINP == prefill_wmma::ring && WIN == prefill_wmma::window &&
                  PAGE_TOKENS == prefill_wmma::page);
    constexpr int input_groups = HEADS + KVH + Q_DIM / (4 * HD);
    bool full = is_full_layer(li);
    int S = (T == 1 && full) ? 128 : 32;
    const bool single_v32_attn = !Paired && wide && !tree &&
        size_t(cfg_.max_t) * INTER >= 32ull * 32 * (Q_DIM + 2 * HEADS);
    float* v32_acc = single_v32_attn ? d_m2_ : d_attn_acc_;
    float* v32_m   = single_v32_attn ? v32_acc + 32 * 32 * Q_DIM : d_attn_m_;
    float* v32_l   = single_v32_attn ? v32_m + 32 * 32 * HEADS : d_attn_l_;
    // Merge immediately, before the next group reuses the 16-query scratch.
    // Single-slot verify32 borrows the dead d_m2_ FFN slot (16.25 <= 19.5 MiB)
    // so all 32 queries share one KV cache pass with zero extra VRAM.
    auto verify_attention = [&](auto launch) {
      int group = single_v32_attn ? 32 : 16;
      for (int t = 0; t < T; t += group) {
        auto* q = d_qbuf_ + t * Q_DIM;
        const int lane = t / group;
        auto* pos = d_pos_ + lane * (Paired ? sizeof(VerifyLanePosition) / sizeof(int) : 1);
        launch(q, pos, lane);
        auto* gate = d_gatebuf_ + t * Q_DIM;
        auto* out = d_zh_ + t * Q_DIM;
        void* am[] = {&v32_acc, &v32_m, &v32_l, &out, &group, &S, &gate};
        launch_timed(7, "ver16_merge_gate", group * HEADS, 1, 1, 128, am);
      }
    };
    if (full) {
      int fi = full_layer_idx(li);
      auto* kb = kv_.full_k[fi];
      auto* vb = kv_.full_v[fi];
      auto* ks = kv_.full_ks[fi];
      auto* vs = kv_.full_vs[fi];
      int* ptable = kv_.d_ptable[fi];
      if constexpr (Paired) {
        writer(*this, *pair, li);
      } else if (raw_pair) {
        void* aqr[] = {&d_part_, &d_qbuf_, &d_gatebuf_, &kb, &vb, &ks, &vs, &ptable, &d_pos_, &qs};
        launch_timed(4, "raw_input_full", input_groups, 1, 1, HD, aqr);
      } else if (verify) {
        void* aqr[] = {&d_part_, &d_qbuf_, &d_gatebuf_, &kb, &vb, &ks, &vs, &ptable, &d_pos_, &qs};
        launch_timed(4, wide ? "ver32_qk_write_q8" : "ver16_qk_write_q8", T * 34, 1, 1, 128, aqr);
      } else if (paired_kv) {
        void* aqr[] = {&d_qbuf_, &d_h_, &kb, &vb, &ks, &vs, &ptable, &d_pos_, &qs};
        launch_timed(4, "r3_qk_write256_q8", T * 34, 1, 1, 128, aqr);
      } else {
        void* aqr[] = {&d_qbuf_, &d_kbuf_, &d_vbuf_, &kb, &vb, &ks, &vs, &ptable, &d_pos_, &qs};
        launch_timed(4, "qk_norm_rope_kv_write_q8", T * 34, 1, 1, 128, aqr);
      }
      finish_grouped_gate();
      if (verify) {
        verify_attention([&](float* q, int* pos, int lane) {
          if constexpr (Paired) {
            ptable = pair->slots[lane].pages[fi];
            tree = (pair->tree_mask >> lane) & 1;
          }
          void* aa[] = {&q, &kb, &vb, &ks, &vs, &ptable, &v32_acc, &v32_m, &v32_l, &pos};
          launch_timed(6, single_v32_attn ? "lc_attn_ver32_q8" :
                          tree ? "tree_attn_ver16_q8" : "lc_attn_ver16_q8",
                       KVH * S, 1, 1, single_v32_attn ? 1024 : 512, aa);
        });
      } else if (T > 16) {
        // Split count depends only on T. Graph replays read the position
        // on device and use the same 512-row arena as decode and verify.
        S = prefill_wmma::splits(T);
        auto* out = S > 1 ? d_attn_acc_ : d_attnbuf_;
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &out,
                      &d_attn_m_, &d_attn_l_, &d_pos_, &T};
        launch_timed(6, "prefill_wmma_full_q8", KVH * prefill_wmma::groups(T), S, 1,
                     prefill_wmma::threads, aa);
      } else if (weights_.is_gguf && T == 16) {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_};
        launch_timed(6, "lc_attn_ver16_q8", KVH * S, 1, 1, 512, aa);
      } else if (raw) {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_};
        launch_timed(6, "lc_attn_dec1_q8", KVH * 128 / 8, 1, 1, 256, aa);
      } else {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_, &T, &S};
        launch_timed(6, "attention_vt_sk_q8", (T * 2 * S + 7) / 8, 1, 1, 256, aa);
      }
    } else {
      int wphys = WINP, do_rope = weights_.is_gguf ? 2 : 1;
      auto* kb = kv_.slide_k[slide_layer_idx(li)];
      auto* vb = kv_.slide_v[slide_layer_idx(li)];
      int* ptable = nullptr;
      if constexpr (Paired) {
        writer(*this, *pair, li);
      } else if (raw_pair) {
        void* aqr[] = {&d_part_, &d_qbuf_, &d_gatebuf_, &kb, &vb, &weights_.invf, &d_pos_, &qs};
        launch_timed(4, "raw_input_slide", input_groups, 1, 1, HD, aqr);
      } else if (verify) {
        void* aqr[] = {&d_part_, &d_qbuf_, &d_gatebuf_, &kb, &vb, &weights_.invf, &d_pos_, &wphys, &qs};
        launch_timed(4, wide ? "ver32_qk_write" : tree ? "tree_ver16_qk_write" : "ver16_qk_write",
                     T * 34, 1, 1, 128, aqr);
      } else if (paired_kv) {
        void* aqr[] = {&d_qbuf_, &d_h_, &kb, &vb, &ptable, &weights_.invf, &d_pos_, &wphys, &qs};
        launch_timed(4, "r3_qk_write256", T * 34, 1, 1, 128, aqr);
      } else {
        void* aqr[] = {&d_qbuf_, &d_kbuf_, &d_vbuf_, &kb, &vb, &ptable, &weights_.invf, &d_pos_, &wphys, &do_rope, &qs};
        launch_timed(4, "qk_norm_rope_kv_write", T * 34, 1, 1, 128, aqr);
      }
      finish_grouped_gate();
      if (verify) {
        verify_attention([&](float* q, int* pos, int lane) {
          if constexpr (Paired) {
            const auto offset = size_t(slide_layer_idx(li)) * WINP * KV_DIM;
            kb = pair->slots[lane].slide_k + offset;
            vb = pair->slots[lane].slide_v + offset;
            tree = (pair->tree_mask >> lane) & 1;
          }
          void* aa[] = {&q, &kb, &vb, &v32_acc, &v32_m, &v32_l, &pos};
          launch_timed(5, single_v32_attn ? "lc_attn_ver32_slide" :
                          tree ? "tree_attn_ver16_slide" : "lc_attn_ver16_slide",
                       KVH * S, 1, 1, single_v32_attn ? 1024 : 512, aa);
        });
      } else if (T > 16) {
        void* aa[] = {&d_qbuf_, &kb, &vb, &d_attnbuf_, &d_pos_, &T};
        launch_timed(5, "prefill_wmma_slide_f16", KVH * prefill_wmma::groups(T), 1, 1,
                     prefill_wmma::threads, aa);
      } else if (raw) {
        static_assert(WIN == 2048 && WINP == 2304);
        void* aa[] = {&d_qbuf_, &kb, &vb, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_};
        launch_timed(5, "lc_attn_dec1_slide", KVH * 32 / 8, 1, 1, 256, aa);
      } else {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_, &T, &wphys, &S};
        launch_timed(5, "attention_vt_sk", (T * 2 * S + 7) / 8, 1, 1, 256, aa);
      }
    }
    if (raw) {
      void* am[] = {&d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_gatedbuf_, &T, &S, &d_gatebuf_};
      launch_timed(7, "raw_merge_gate", T * HEADS, 1, 1, 128, am);
    } else if (!verify && (T <= 16 || (full && S > 1))) {
      void* am[] = {&d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_attnbuf_, &T, &S};
      launch_timed(7, "attention_merge_gqa", T * HEADS, 1, 1, 128, am);
    }

    if (chain) {
      finish_projection(li, DELTA_O, L.g_o, raw ? d_gatedbuf_ : nullptr, L.post_attn_ln, L.pre_ffn_ln);
    } else if (weights_.is_gguf) {
      int nq = T * Q_DIM;
      if (T == 1) {
        void* asig[] = {&d_attnbuf_, &d_gatebuf_, &d_gatedbuf_, &nq};
        launch_timed(1, "sigmoid_mul", (nq + 255) / 256, 1, 1, 256, asig);
        project(DELTA_O, L.g_o, d_gatedbuf_, d_obuf_);
      } else if (packed_chain && !gate_delta) {
        // Q/K/V and attention leave attn_packed intact until the gate consumes it here.
        auto* gated = gated_gemm("sig", L.g_gate, attn_packed, d_attnbuf_, d_gatebuf_);
        project(DELTA_O, L.g_o, nullptr, d_obuf_, gated);
      } else {
        bool pack = L.g_o.K == Q_DIM && gguf_pre64(L.g_o, T, cfg_.max_t).direct;
        void* asig[] = {&d_attnbuf_, &d_gatebuf_, &d_zh_, &nq};
        launch_timed(1, pack ? "sig_mul_f16_packed256" : "sig_mul_f16",
                     pack ? nq / (256 * 8) : (nq + 255) / 256, 1, 1, 256, asig);
        project(DELTA_O, L.g_o, nullptr, d_obuf_, pack ? d_zh_ : nullptr);
      }
    } else {
      run_o_proj(L.o_proj, d_attnbuf_, d_gatebuf_, d_obuf_, T);
    }
    if (packed_chain) {
      add_norm_pack(d_obuf_, L.post_attn_ln, L.pre_ffn_ln, d_zh_, nullptr);
    } else if (!chain) {
      void* apa[] = {&d_x_, &d_obuf_, const_cast<float**>(&L.post_attn_ln), &hdim, &peps};
      launch_timed(0, "rms_norm_add", T, 1, 1, 256, apa);
      void* an2[] = {&d_x_, const_cast<float**>(&L.pre_ffn_ln), &d_h_, &hdim, &eps, &mode0};
      launch_timed(0, "rms_norm", T, 1, 1, 256, an2);
    }
    if (grouped) {
      if (local_ffn(li)) {
        // Both producers read d_m2_. Only the up epilogue writes d_zh_.
        char name[64];
        std::snprintf(name, sizeof(name), "ver%d_ffn_gate_%s", T, ggml_kernel_suffix(L.g_mlp_gate.type));
        void* gate[] = {&ffn_input, const_cast<uint8_t**>(&L.g_mlp_gate.data), &d_m1_};
        launch_timed(2, name, INTER / 128, 1, 1, 256, gate);
        std::snprintf(name, sizeof(name), "ver%d_ffn_up_%s", T, ggml_kernel_suffix(L.g_mlp_up.type));
        void* up[] = {&ffn_input, const_cast<uint8_t**>(&L.g_mlp_up.data), &d_m1_, &d_zh_};
        launch_timed(2, name, INTER / 128, 1, 1, 256, up);
      } else {
        if (!verify) prepare_gguf_input(d_h_, T, H, {&L.g_mlp_gate, &L.g_mlp_up});
        float* up = d_part_ + FFN_SPLITS * T * INTER;
        launch_gguf_splitk(L.g_mlp_gate, d_h_, d_part_, T, FFN_SPLITS, 2);
        launch_gguf_splitk(L.g_mlp_up, d_h_, up, T, FFN_SPLITS, 2);
        // The two producers have finished reading d_zh_ before verify overwrites it.
        void* act = T == 1 ? static_cast<void*>(d_act_) : static_cast<void*>(d_zh_);
        void* args[] = {&d_part_, &act};
        launch_timed(1, T == 1 ? "ggml_sum_silu_f32" : wide ? "ver32_sum_silu_f16" : "ggml_sum_silu_f16",
                     T * INTER / 256, 1, 1, 256, args);
      }
      if (chain && li + 1 < LAYERS)
        finish_projection(li, DELTA_DOWN, L.g_mlp_down, raw ? d_act_ : nullptr, L.post_ffn_ln,
                          weights_.layers[li + 1].input_ln);
      else
        project(DELTA_DOWN, L.g_mlp_down, T == 1 ? d_act_ : nullptr, d_downbuf_);
    } else if (weights_.is_gguf) {
      const auto* packed = packed_chain ? d_zh_ :
          prepare_gguf_input(d_h_, T, H, {&L.g_mlp_gate, &L.g_mlp_up});
      run_gguf_linear(L.g_mlp_gate, linear_input, d_m1_, T, T > 1, 2, packed);
      const bool fuse = packed && direct(L.g_mlp_up, INTER, H) && direct(L.g_mlp_down, H, INTER);
      if (!fuse) run_gguf_linear(L.g_mlp_up, linear_input, d_m2_, T, T > 1, 2, packed);
      int nm = T * INTER;
      if (T == 1) {
        void* asil[] = {&d_m1_, &d_m2_, &d_act_, &nm};
        launch_timed(1, "silu_mul", (nm + 255) / 256, 1, 1, 256, asil);
        project(DELTA_DOWN, L.g_mlp_down, d_act_, d_downbuf_);
      } else if (fuse) {
        auto* act = gated_gemm("silu", L.g_mlp_up, packed, d_m1_, d_m2_);
        project(DELTA_DOWN, L.g_mlp_down, nullptr, d_downbuf_, act);
      } else {
        bool pack = L.g_mlp_down.K == INTER && gguf_pre64(L.g_mlp_down, T, cfg_.max_t).direct;
        void* asil[] = {&d_m1_, &d_m2_, &d_zh_, &nm};
        launch_timed(1, pack ? "silu_mul_f16_packed256" : "silu_mul_f16",
                     pack ? nm / (256 * 8) : (nm + 255) / 256, 1, 1, 256, asil);
        project(DELTA_DOWN, L.g_mlp_down, nullptr, d_downbuf_, pack ? d_zh_ : nullptr);
      }
    } else if (T == 1) {
      _Float16* zh0 = d_zh_;
      _Float16* zh1 = d_zh_ + H;
      void* ap2[] = {&d_h_, const_cast<float**>(&L.mlp_gate.d), const_cast<float**>(&L.mlp_up.d),
                     &zh0, &zh1, &hdim};
      launch_timed(1, "prep_hadamard2_f16", 2 * (H >> 9), 1, 1, 128, ap2);
      int nsk = 8;
      int mr = L.mlp_gate.rows, ur = L.mlp_up.rows;
      void* amg[] = {&zh0, const_cast<uint8_t**>(&L.mlp_gate.p2), const_cast<uint32_t**>(&L.mlp_gate.gs),
                     const_cast<float**>(&L.mlp_gate.r), &d_part_, &mr, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (mr + 127) / 128, nsk, 1, 256, amg);
      void* asmg[] = {&d_part_, &d_m1_, &mr, &nsk};
      launch_timed(8, "sum_partials", (mr / 4 + 255) / 256, 1, 1, 256, asmg);
      void* amu[] = {&zh1, const_cast<uint8_t**>(&L.mlp_up.p2), const_cast<uint32_t**>(&L.mlp_up.gs),
                     const_cast<float**>(&L.mlp_up.r), &d_part_, &ur, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (ur + 127) / 128, nsk, 1, 256, amu);
      void* asmu[] = {&d_part_, &d_m2_, &ur, &nsk};
      launch_timed(8, "sum_partials", (ur / 4 + 255) / 256, 1, 1, 256, asmu);
      run_linear_silu_down(L.mlp_down, d_m1_, d_m2_, d_downbuf_, 1);
    } else {
      run_linear(L.mlp_gate, d_h_, d_m1_, T);
      run_linear(L.mlp_up, d_h_, d_m2_, T);
      run_linear_silu_down(L.mlp_down, d_m1_, d_m2_, d_downbuf_, T);
    }
    if (packed_chain && li + 1 < LAYERS) {
      add_norm_pack(d_downbuf_, L.post_ffn_ln, weights_.layers[li + 1].input_ln,
                    attn_packed, attn_plain);
    } else if (!chain || li + 1 == LAYERS) {
      void* apf[] = {&d_x_, &d_downbuf_, const_cast<float**>(&L.post_ffn_ln), &hdim, &peps};
      launch_timed(0, "rms_norm_add", T, 1, 1, 256, apf);
    }

    if (d_draft_feats_ && CAP_SLOTS[li] >= 0) {
      int slot = CAP_SLOTS[li];
      void* ac[] = {&d_x_, &d_draft_feats_, &slot};
      launch_timed(12, "capture_feat", (T * H + 255) / 256, 1, 1, 256, ac);
    }
  }
}

void Engine::run_lm_head_t16(float* d_in_normed) {
  int hdim = H, vocab = VOCAB, T = 16;
  if (weights_.is_gguf) {
    run_gguf_linear(weights_.g_head, d_in_normed, d_logits_batch_, 16, false, 9);
  } else {
    void* ap[] = {&d_in_normed, &weights_.head.d, &d_zh_, &hdim};
    launch_timed(1, "prep_hadamard_f16", T * (H >> 9), 1, 1, 128, ap);
    const char* fn = weights_.head.f16_s ? "gemm_q4_f16_16_f16" : "gemm_q4_f16_16_f32";
    void* ag[] = {&d_zh_, &weights_.head.q, &weights_.head.s, &d_logits_batch_, &T, &vocab, &hdim};
    launch_timed(9, fn, (VOCAB + 127) / 128, 1, 1, 256, ag);
  }
}

void Engine::run_head_t1(int T) {
  int hdim = H, mode1 = 1, vocab = VOCAB;
  float eps = RMS_EPS;
  // Prefill may pass T > 16. Only its last row feeds this head.
  float* input = d_x_ + (int64_t)(T - 1) * H;
  float* last = d_xnorm_;
  void* an[] = {&input, &weights_.final_norm, &last, &hdim, &eps, &mode1};
  launch_timed(0, "rms_norm", 1, 1, 1, 256, an);
  if (weights_.is_gguf) {
    run_gguf_linear(weights_.g_head, last, d_logits_batch_, 1, false, 9);
  } else {
    void* ah[] = {&last, &weights_.head.d, &d_z_, &hdim};
    launch_timed(1, "prep_hadamard_v2", H >> 9, 1, 1, 128, ah);
    const char* fn = weights_.head.f16_s ? "gemv_q4_f16" : "gemv_q4_f32";
    void* ag[] = {&d_z_, &weights_.head.q, &weights_.head.s, &d_logits_batch_, &vocab, &hdim};
    launch_timed(9, fn, (VOCAB + 7) / 8, 1, 1, 256, ag);
  }
  void* am[] = {&d_logits_batch_, &d_pick_ids_, &d_pick_vals_, &vocab};
  if (T == 1 && weights_.is_gguf && !d_draft_feats_) {
    // The projection scratch is dead. Keep the full logits intact for callers.
    constexpr int groups = (VOCAB + 1023) / 1024;
    static_assert(groups <= 256);
    int blocks = groups;
    void* first[] = {&d_logits_batch_, &d_part_, &vocab};
    launch_timed(10, "raw_pick_blocks", blocks, 1, 1, 256, first);
    void* last_pick[] = {&d_part_, &d_pick_ids_, &d_pick_vals_, &blocks};
    launch_timed(10, "raw_pick_final", 1, 1, 1, 256, last_pick);
  } else {
    launch_timed(10, "draft_argmax", 1, 1, 1, 256, am);
  }
}

void Engine::run_verify_head(int T, bool sampled_top128, int first) {
  int hdim = H, mode1 = 1, vocab = VOCAB;
  float eps = RMS_EPS;
  // The last FFN is done. d_h_ holds the wide norm and d_logits_batch_
  // spans the contiguous d_m1_ + d_m2_ slots when can_verify32() is true.
  auto* norm = T == 32 ? d_h_ : d_xnorm_;
  float* residual = first ? d_x_ + size_t(first) * H : d_x_;
  void* an[] = {&residual, &weights_.final_norm, &norm, &hdim, &eps, &mode1};
  launch_timed(0, "rms_norm", T, 1, 1, 256, an);
  if (T == 32) run_gguf_linear(weights_.g_head, norm, d_logits_batch_, T, false, 9, nullptr, true);
  else run_lm_head_t16(norm);
  if (sampled_top128) {
    enqueue_top128(d_logits_batch_, *h_top128_, 0.0, d_inv_temp_);
    return;
  }
  if (weights_.is_gguf) {
    // Reuse the dead projection scratch. Sampled verification still owns
    // every FP32 logit, including the last partial 1024-column group.
    constexpr int groups = (VOCAB + 1023) / 1024;
    static_assert(groups <= 256 && 2 * groups <= INTER);
    int blocks = groups;
    void* first[] = {&d_logits_batch_, &d_part_, &vocab};
    launch_timed(10, "raw_pick_blocks", blocks, T, 1, 256, first);
    void* last[] = {&d_part_, &d_pick_ids_, &d_pick_vals_, &blocks};
    launch_timed(10, "raw_pick_final", 1, T, 1, 256, last);
    return;
  }
  void* am[] = {&d_logits_batch_, &d_pick_ids_, &d_pick_vals_, &vocab};
  launch_timed(10, "draft_argmax", 16, 1, 1, 256, am);
}

void Engine::forward_tokens(const int* ids, int T, int pos0) {
  bool grew = kv_.ensure_tokens(pos0 + T);
  if (cfg_.use_graphs && (grew || !graph_dec1_ || !graph_ver16_ || !graph_pre256_)) ensure_graphs();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(ids, T, h_eraw_[slot]);
  submit_prefill(slot, pos0, T);
}

void Engine::forward_prompt_slice(const int* ids, const std::vector<ImageSpan>& spans, int pos0, int T) {
  if (spans.empty()) return forward_tokens(ids + pos0, T, pos0);
  bool grew = kv_.ensure_tokens(pos0 + T);
  if (cfg_.use_graphs && (grew || !graph_dec1_ || !graph_ver16_ || !graph_pre256_)) ensure_graphs();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  for (int p = pos0, end = pos0 + T; p < end;) {
    float* dst = h_eraw_[slot] + size_t(p - pos0) * H;
    if (ids[p] != kImageRow) {
      const int begin = p;
      do {
        if (ids[p] < 0 || ids[p] >= VOCAB) throw std::invalid_argument("Invalid prompt token ID");
        ++p;
      } while (p < end && ids[p] != kImageRow);
      weights_.embed.embed_rows(ids + begin, p - begin, dst);
      continue;
    }
    const auto* span = image_at(spans, p);
    if (!span || !span->image || span->image->width != H)
      throw std::invalid_argument("Uncovered image row or incompatible embedding width");
    const size_t offset = p - span->begin;
    const size_t row = size_t(span->row0) + offset;
    const size_t count = std::min<size_t>(span->count - offset, end - p);
    if (row + count > span->image->fp32.size() / H)
      throw std::invalid_argument("Image slice exceeds projected rows");
    std::memcpy(dst, span->image->fp32.data() + row * H, count * H * sizeof(float));
    p += static_cast<int>(count);
  }
  submit_prefill(slot, pos0, T);
}

void Engine::submit_prefill(int slot, int pos0, int T) {
  // Common launch point for text, mixed prompt slices and recovery replay.
  assert_kv_writable(pos0, T);
  guard_prefix_write(pos0);
  upload_pos(pos0, slot);
  CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[slot], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);

  if (cfg_.use_graphs && T == cfg_.max_t && graph_pre256_) {
    CK_HIP(hipGraphLaunch(graph_pre256_, stream_));
  } else {
    run_forward_body(T, false);
  }
}

int Engine::decode1(int tok, int pos0, float* h_logits_out) {
  assert_kv_writable(pos0, 1);
  guard_prefix_write(pos0);
  bool grew = kv_.ensure_tokens(pos0 + 1);
  if (cfg_.use_graphs && (grew || !graph_dec1_ || !graph_ver16_ || !graph_pre256_)) ensure_graphs();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(&tok, 1, h_eraw_[slot]);
  *h_pos_[slot] = pos0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], sizeof(int), hipMemcpyHostToDevice, stream_));
  CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[slot], (size_t)H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);

  if (cfg_.use_graphs && graph_dec1_) {
    CK_HIP(hipGraphLaunch(graph_dec1_, stream_));
  } else {
    run_forward_body(1, true);
    run_head_t1(1);
  }
  if (h_logits_out) {
    CK_HIP(hipMemcpyAsync(h_logits_out, d_logits_batch_, (size_t)VOCAB * 4, hipMemcpyDeviceToHost, stream_));
  }
  CK_HIP(hipMemcpyAsync(h_pick_ids_, d_pick_ids_, sizeof(int), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  return h_pick_ids_[0];
}

void Engine::commit_tree(uint64_t path, int rows) {
  static_assert(FULL_LAYERS == 13 && SLIDE_LAYERS == 39 && (5 * H) % KV_DIM == 0);
  VerifyCache cache{};
  cache.slide_k = kv_.slide_k_slab;
  cache.slide_v = kv_.slide_v_slab;
  cache.features = d_draft_feats_;
  for (int f = 0; f < FULL_LAYERS; ++f) {
    cache.k[f] = kv_.full_k[f];
    cache.v[f] = kv_.full_v[f];
    cache.ks[f] = kv_.full_ks[f];
    cache.vs[f] = kv_.full_vs[f];
    cache.pages[f] = kv_.d_ptable[f];
  }
  void* args[] = {&cache, &pos_, &path, &rows};
  launch_kernel("tree_commit", 52 + (cache.features ? (5 * H) / KV_DIM : 0), 1, 1, KV_DIM, args);
}

void Engine::submit_verify(const int* ids, int pos0, int T, const VerifyPosition* layout,
                           bool sampled_top128, double exp_temp) {
  if (sampled_top128 && T != 16) throw std::invalid_argument("Sampled head requires verify16");
  if (layout && (T != 16 || layout->pos != pos0))
    throw std::invalid_argument("Tree layout must match the verify16 prefix");
  assert_kv_writable(pos0, T);
  guard_prefix_write(pos0);
  kv_.ensure_tokens(pos0 + T);
  ensure_graphs(T == 32, layout != nullptr, sampled_top128);
  if (sampled_top128 && !cfg_.use_graphs) ensure_top128_host(true);
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(ids, T, h_eraw_[slot]);
  size_t bytes = layout ? sizeof(*layout) : (T / 16) * sizeof(int);
  if (layout) std::memcpy(h_pos_[slot], layout, bytes);
  else {
    *h_pos_[slot] = pos0;
    if (T == 32) h_pos_[slot][1] = pos0 + 16;
  }
  if (sampled_top128) {
    // Both position and temperature travel in one event-protected pinned copy.
    const float inv_temp = exp_temp > 0.0 ? float(1.0 / exp_temp) : 0.0f;
    std::memcpy(reinterpret_cast<char*>(h_pos_[slot]) + sizeof(VerifyPosition), &inv_temp, sizeof(inv_temp));
    bytes = sizeof(VerifyPosition) + sizeof(inv_temp);
  }
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], bytes, hipMemcpyHostToDevice, stream_));
  CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[slot], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);

  auto graph = sampled_top128 ? sampled_graph(layout != nullptr) :
               layout ? graph_ver16_tree_ : T == 32 ? graph_ver32_ : graph_ver16_;
  if (cfg_.use_graphs && graph) {
    CK_HIP(hipGraphLaunch(graph, stream_));
  } else {
    run_forward_body(T, true, layout != nullptr);
    run_verify_head(T, sampled_top128);
  }
}

void Engine::read_verify(int T, int* picks, float* logits) {
  if (logits)
    CK_HIP(hipMemcpyAsync(logits, d_logits_batch_, (size_t)T * VOCAB * 4, hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipMemcpyAsync(h_pick_ids_, d_pick_ids_, T * sizeof(int), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  std::memcpy(picks, h_pick_ids_, T * sizeof(int));
}

void Engine::verify16(const int* ids, int pos0, int* picks, float* logits) {
  submit_verify(ids, pos0, 16);
  read_verify(16, picks, logits);
}

void Engine::verify32(const int* ids, int pos0, int* picks, float* logits) {
  if (!can_verify32()) throw std::invalid_argument("verify32 requires a GGUF arena with 32 logits rows");
  submit_verify(ids, pos0, 32);
  read_verify(32, picks, logits);
}

// Price only a long extension of a path already selected for verify32.
// Keep the lookup dependent so this host also builds with the 31-ID SAM.
template<class Source>
static int copy_proposal(const Source& source, int* out, int remaining, int room) {
  constexpr int min_copy = 48;
  const int capacity = room >= 256 ? 256 : room >= 128 ? 128 : room >= 64 ? 64 : 0;
  const int limit = std::min(remaining, capacity) - 1; // exclude the pending anchor
  if (limit < min_copy) return 0;
  if constexpr (requires { { source.propose_copy(out, limit) } -> std::convertible_to<int>; }) {
    const int n = source.propose_copy(out, limit);
    if (n < min_copy || n > limit) return 0;
    const int valid = int(std::find_if(out, out + n, [](int id) {
      return id < 0 || id >= VOCAB || is_stop_token(id);
    }) - out);
    if (valid >= min_copy) return valid;
  }
  return 0;
}

template<class Emit>
int Engine::verify_copy(const int* ids, int width, int active, Emit emit, double& device_ms) {
  // forward_tokens ensures KV capacity. submit_prefill checks CoW and the
  // prefix, then leaves all residuals and teacher features live. Even a
  // row-zero mismatch leaves at most 255 rejected rows in the target ring.
  static_assert(WINP - WIN >= 256);
  double start = now_ms();
  forward_tokens(ids, width, pos_);
  target_writes_.record(pos_ + width);
  for (int off = 0; off < active; off += 32) {
    int picks[32];
    run_verify_head(32, false, off);
    read_verify(32, picks, nullptr);
    device_ms += now_ms() - start;

    // The last pick in a group is its bonus, but also predicts the
    // next group's anchor. Check that seam before launching another head.
    DraftProposal group;
    group.size = std::min(31, active - off - 1);
    std::copy_n(ids + off + 1, group.size, group.ids.begin());
    bool more = false;
    const int n = commit_target_first(group, [&](int i) { return picks[i]; },
                                     [&](int id) { return more = emit(id); });
    if (!more || n < 32 || off + n == active || picks[31] != ids[off + n]) return off + n;
    start = now_ms();
  }
  throw std::logic_error("empty copy verification");
}

static constexpr size_t exp_bytes = size_t(topk::rows) * 4 * sizeof(float);

void Engine::ensure_top128_host(bool need_exp) {
  if (!h_top128_)
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_top128_), sizeof(topk::Batch), hipHostMallocDefault));
  if (need_exp && !h_exp_parts_)
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_exp_parts_), exp_bytes, hipHostMallocDefault));
}

const topk::Batch* Engine::read_top128(double temp, double* out_exp_sum) {
  ensure_top128_host(temp > 0.0 && out_exp_sum);
  read_top128_into(d_logits_batch_, *h_top128_, temp, out_exp_sum);
  return h_top128_;
}

void Engine::read_top128_into(float* logits, topk::Batch& host, double temp, double* out_exp_sum) {
  const bool need_exp = temp > 0.0 && out_exp_sum;
  if (need_exp && !h_exp_parts_) ensure_top128_host(true);
  enqueue_top128(logits, host, need_exp ? temp : 0.0, nullptr);
  finish_top128(need_exp ? out_exp_sum : nullptr);
}

void Engine::enqueue_top128(float* logits, topk::Batch& host, double temp, float* device_inv_temp) {
  // The graph has finished with projection scratch. Leave the original logits
  // intact until the last reached row in case a mask or cutoff needs them.
  auto* parts = reinterpret_cast<topk::Entry*>(d_part_);
  auto* out = reinterpret_cast<topk::Batch*>(parts + topk::partials);
  void* tiles[] = {&logits, &parts};
  launch_kernel("sample_top128_tiles", topk::tiles, topk::rows, 1, topk::threads, tiles);
  void* rows[] = {&parts, &out};
  launch_kernel("sample_top128_rows", 1, topk::rows, 1, topk::threads, rows);
  float* exp_dev = reinterpret_cast<float*>(out + 1);
  if (device_inv_temp) {
    void* es[] = {&logits, &out, &device_inv_temp, &exp_dev};
    launch_kernel("sample_exp_sum_dev", 4, topk::rows, 1, topk::threads, es);
  } else if (temp > 0.0) {
    float inv_temp = static_cast<float>(1.0 / temp);
    void* es[] = {&logits, &out, &inv_temp, &exp_dev};
    launch_kernel("sample_exp_sum", 4, topk::rows, 1, topk::threads, es);
  }
  CK_HIP(hipMemcpyAsync(&host, out, sizeof(*out), hipMemcpyDeviceToHost, stream_));
  if (device_inv_temp || temp > 0.0)
    CK_HIP(hipMemcpyAsync(h_exp_parts_, exp_dev, exp_bytes, hipMemcpyDeviceToHost, stream_));
}

void Engine::finish_top128(double* out_exp_sum) {
  CK_HIP(hipStreamSynchronize(stream_));
  if (out_exp_sum) {
    for (int r = 0; r < topk::rows; ++r) {
      const float* p = h_exp_parts_ + r * 4;
      out_exp_sum[r] = double(p[0]) + double(p[1]) + double(p[2]) + double(p[3]);
    }
  }
}

float* Engine::read_logit_rows(int first, int count) {
  if (!h_verify_logits_)
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_verify_logits_),
                         size_t(topk::rows) * VOCAB * sizeof(float), hipHostMallocDefault));
  CK_HIP(hipMemcpyAsync(h_verify_logits_, d_logits_batch_ + first * VOCAB,
                        size_t(count) * VOCAB * sizeof(float), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  return h_verify_logits_;
}

void Engine::profile_at(int pos0) {
  assert_kv_writable(0, pos0 + cfg_.max_t);
  guard_prefix_write(0);
  static const char* BNAME[ProfileBuckets::N] = {
    "rms_norm", "prep", "tern_gemm", "q4_kv", "qk_rope_kv", "attn_slide",
    "attn_full", "attn_merge", "sum_partials", "lm_head", "argmax", "h2d_embed", "other"
  };
  kv_.ensure_tokens(pos0 + cfg_.max_t + 32);
  std::vector<int> dummy(cfg_.max_t, 954);
  if (pos0 > 0) {
    if (cfg_.use_graphs) ensure_graphs();
    int p = 0;
    while (p < pos0) {
      int seg = std::min(cfg_.max_t, pos0 - p);
      forward_tokens(dummy.data(), seg, p);
      p += seg;
    }
    CK_HIP(hipStreamSynchronize(stream_));
  }
  ProfileBuckets pb;
  CK_HIP(hipEventCreate(&pb.ev0));
  CK_HIP(hipEventCreate(&pb.ev1));
  prof_ = &pb;

  auto run_mode = [&](const char* tag, int T, bool with_head) {
    pb.reset();
    double t0 = now_ms();
    weights_.embed.embed_rows(dummy.data(), T, h_eraw_[0]);
    *h_pos_[0] = pos0;
    CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[0], sizeof(int), hipMemcpyHostToDevice, stream_));
    CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[0], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
    CK_HIP(hipStreamSynchronize(stream_));
    pb.ms[11] += now_ms() - t0; pb.calls[11] = 1;
    run_forward_body(T, with_head);
    if (with_head) {
      if (T == 1) run_head_t1(1);
      else if (T == 16) run_verify_head(16);
    }
    double sum = 0.0;
    std::printf("\n=== PROFILE %s @ pos=%d ===\n", tag, pos0);
    for (int i = 0; i < ProfileBuckets::N; i++) {
      if (pb.calls[i] == 0) continue;
      sum += pb.ms[i];
      std::printf("  %-13s: %7.3f ms (%4d calls, %6.2f us/call)\n",
                  BNAME[i], pb.ms[i], pb.calls[i], pb.ms[i] * 1000.0 / pb.calls[i]);
    }
    std::printf("  TOTAL SUM    : %7.3f ms (eager per-kernel timed)\n", sum);
    std::fflush(stdout);
  };

  run_mode("decode1", 1, true);
  run_mode("verify16", 16, true);
  run_mode("prefill256", cfg_.max_t, false);

  prof_ = nullptr;
  CK_HIP(hipEventDestroy(pb.ev0));
  CK_HIP(hipEventDestroy(pb.ev1));
}

void Engine::compute_logits_last(int T, float* h_logits, bool raw) {
  run_head_t1(T);
  CK_HIP(hipMemcpyAsync(h_logits, d_logits_batch_, (size_t)VOCAB * 4, hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  if (!raw) softcap_logits(h_logits, VOCAB);
}

int Engine::argmax_last(int T) {
  run_head_t1(T);
  CK_HIP(hipMemcpyAsync(h_pick_ids_, d_pick_ids_, sizeof(int), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  return h_pick_ids_[0];
}

void Engine::prepare_bench_prefix(int target_pos, bool with_draft) {
  if (target_pos <= 0) {
    kv_.ensure_tokens(512);
    if (cfg_.use_graphs) ensure_graphs();
    pos_ = 0;
    return;
  }
  const bool draft_ok = with_draft && draft_ && draft_->ready();
  kv_.ensure_tokens(target_pos + 512);
  if (cfg_.use_graphs) ensure_graphs();
  if (pos_ > target_pos) pos_ = 0;

  if (disk_cache_ && pos_ < target_pos && target_pos >= PAGE_TOKENS) {
    std::vector<int> ids(static_cast<size_t>(target_pos) + 1, 954);
    uint64_t disk_bytes = 0;
    const double t0 = now_ms();
    auto disk = disk_cache_->load(ids, pos_, draft_ok, &disk_bytes, false);
    if (disk.full && disk.aligned_pos > pos_ && transfer_full_prefix(disk, true)) {
      CK_HIP(hipStreamSynchronize(stream_));
      kv_.restore_sliding_from_host(disk.slide_k, disk.slide_v);
      if (draft_ok && !disk.draft_k.empty()) draft_->restore_kv_from_host(disk.draft_k, disk.draft_v);
      pos_ = disk.aligned_pos;
      std::fprintf(stderr, "[KV-DISK] bench hit aligned=%d pages=%d read=%.1f MiB in %.1f ms\n",
                   pos_, pos_ / PAGE_TOKENS, disk_bytes / 1048576.0, now_ms() - t0);
    }
  }

  const bool prefilled = pos_ < target_pos;
  std::vector<int> dummy(cfg_.max_t, 954);
  while (pos_ < target_pos) {
    int seg = std::min(cfg_.max_t, target_pos - pos_);
    forward_tokens(dummy.data(), seg, pos_);
    if (draft_ok) draft_->inject(*this, pos_, seg);
    pos_ += seg;
  }
  CK_HIP(hipStreamSynchronize(stream_));

  if (prefilled && disk_cache_ && target_pos > 0 && target_pos % PAGE_TOKENS == 0) {
    PrefixSnapshot snap;
    snap.aligned_pos = target_pos;
    snap.replayable = true;
    snap.prefix_ids.assign(static_cast<size_t>(target_pos), 954);
    kv_.save_sliding_to_host(snap.slide_k, snap.slide_v);
    if (draft_ok) draft_->save_kv_to_host(snap.draft_k, snap.draft_v);
    if (snap.valid_windows() && disk_cache_->fits(snap)) {
      snap.full = std::make_unique_for_overwrite<uint8_t[]>(snap.full_bytes());
      if (transfer_full_prefix(snap, false)) disk_cache_->save(snap);
    }
  }
}

void Engine::bench_draft(int pos0) {
  if (!draft_ || !draft_->ready()) {
    std::printf("[BENCH-DRAFT] no draft loaded\n");
    return;
  }
  prepare_bench_prefix(pos0, true);
  int p = pos_;
  int cand[15];
  draft_->propose(*this, 954, p, cand);
  double t0 = now_ms();
  int nrep = 20;
  for (int i = 0; i < nrep; i++) draft_->propose(*this, 954, p, cand);
  double prop_ms = (now_ms() - t0) / nrep;
  // Also measure inject(16) and inject(256)
  draft_->inject(*this, p, 16);
  CK_HIP(hipStreamSynchronize(stream_));
  t0 = now_ms();
  for (int i = 0; i < nrep; i++) draft_->inject(*this, p, 16);
  CK_HIP(hipStreamSynchronize(stream_));
  double inj16_ms = (now_ms() - t0) / nrep;
  draft_->inject(*this, p, cfg_.max_t);
  CK_HIP(hipStreamSynchronize(stream_));
  t0 = now_ms();
  for (int i = 0; i < 10; i++) draft_->inject(*this, p, cfg_.max_t);
  CK_HIP(hipStreamSynchronize(stream_));
  double inj256_ms = (now_ms() - t0) / 10;
  int picks[16];
  int ids16[16]; ids16[0] = 954; std::memcpy(ids16 + 1, cand, 15 * sizeof(int));
  verify16(ids16, p, picks);
  t0 = now_ms();
  for (int i = 0; i < 10; i++) verify16(ids16, p, picks);
  double ver_ms = (now_ms() - t0) / 10;
  std::printf("[BENCH-DRAFT pos=%6d] propose15=%.2fms | inject16=%.2fms | inject256=%.2fms | verify16=%.2fms | cycle(prop+ver+inj)=%.2fms\n",
              p, prop_ms, inj16_ms, inj256_ms, ver_ms, prop_ms + ver_ms + inj16_ms);
  print_mem_stats("bench-draft");
  std::fflush(stdout);
}

namespace {
constexpr double kGiB = 1073741824.0;
constexpr double kDraftStableMs = 60000.0;

constexpr int64_t local_headroom(const MemStats& ms) {
  return static_cast<int64_t>(ms.vram_local_budget) - static_cast<int64_t>(ms.vram_local_usage);
}

constexpr bool draft_pressure(const MemStats& ms, size_t need) {
  return ms.dxgi_ok && (local_headroom(ms) < need + (need ? 0.32 : 0.30) * kGiB ||
                        ms.vram_nonlocal_usage >= kNonLocalLimitBytes);
}

constexpr bool draft_fits(const MemStats& ms) {
  return ms.dxgi_ok && local_headroom(ms) >= 2.25 * kGiB && ms.vram_nonlocal_usage < kNonLocalLimitBytes;
}

void trim_default_pool() {
  hipMemPool_t pool = nullptr;
  if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool) (void)hipMemPoolTrimTo(pool, 0);
}

MemStats trim_and_query_vram(hipStream_t stream) {
  CK_HIP(hipStreamSynchronize(stream));
  trim_default_pool();
  return query_mem_stats();
}
} // namespace

void Engine::defer_draft_reload() {
  const double now = now_ms();
  // Only time spent resident counts toward recovery, including at the 60s cap.
  if (draft_backoff_reset_ms_ && now >= draft_backoff_reset_ms_) draft_cooldown_ms_ = 0;
  draft_backoff_reset_ms_ = 0;
  if (draft_cooldown_ms_ == 0) draft_cooldown_ms_ = 10000.0;
  else if (draft_cooldown_ms_ == 10000.0) draft_cooldown_ms_ = 30000.0;
  else draft_cooldown_ms_ = 60000.0;
  draft_reload_after_ms_ = now + draft_cooldown_ms_;
}

void Engine::shed_draft() {
  // The caller drained the stream. Invalidate graphs before freeing their feature buffer.
  set_draft_feats(nullptr);
  draft_.reset();
  ckpt_.draft_k.clear();
  ckpt_.draft_v.clear();
  trim_default_pool();
  defer_draft_reload();
}

void Engine::check_vram_pressure(int needed_tokens, bool protect_draft) {
  if (cfg_.strict_memory || !draft_ || !draft_->ready()) return;
  const int pages = kv_.grow_target_pages(needed_tokens) - kv_.cap_pages;
  const size_t extra_bytes = pages * KVPool::bytes_per_page_all();
  MemStats ms = query_mem_stats();
  if (!draft_pressure(ms, extra_bytes)) return;
  ms = trim_and_query_vram(stream_);
  if (!draft_pressure(ms, extra_bytes)) return;
  if (!can_shed_draft(protect_draft))
    throw std::runtime_error("Insufficient VRAM for image request with DFlash resident");
  shed_draft();
  std::printf("[VRAM-GUARD] shed DFlashDraft to avoid WDDM PCIe spill (ctx=%d, headroom=%.2f GiB, nonlocal=%.2f GiB, need=%.2f GiB); prompt-lookup stays active\n",
              needed_tokens, local_headroom(ms) / kGiB, ms.vram_nonlocal_usage / kGiB, extra_bytes / kGiB);
  print_mem_stats("after-shed-draft");
}

void Engine::maybe_reload_draft() {
  if (cfg_.strict_memory || cfg_.draft_path.empty() || draft_ || now_ms() < draft_reload_after_ms_) return;
  if (!draft_fits(query_mem_stats())) return;
  reload_admitted_draft();
}

void Engine::reload_admitted_draft() {
  draft_ = std::make_unique<DFlashDraft>();
  std::string err;
  if (!draft_->load(*this, cfg_.draft_path, &err)) {
    std::fprintf(stderr, "[VRAM-GUARD] draft reload failed: %s\n", err.c_str());
    set_draft_feats(nullptr);
    draft_.reset();
    defer_draft_reload();
    return;
  }
  draft_backoff_reset_ms_ = now_ms() + kDraftStableMs;
  std::printf("[VRAM-GUARD] reloaded DFlashDraft\n");
  std::fflush(stdout);
}

void Engine::prepare_kv(int needed_tokens, bool allow_reload, bool protect_draft) {
  if (needed_tokens > kv_.cap_pages * PAGE_TOKENS) {
    check_vram_pressure(needed_tokens, protect_draft);
    if (kv_.ensure_tokens(needed_tokens)) destroy_graphs();
  }
  // Measure reload eligibility against the final allocation. Loading can capture graphs itself.
  if (allow_reload) maybe_reload_draft();
  check_vram_pressure(needed_tokens, protect_draft);
  ensure_graphs();  // Generation-checked, after both KV and draft pointers have settled.
}

static thread_local SpeculationStats last_spec;
SpeculationStats last_speculation_stats() { return last_spec; }

#if __has_include("batch_gpu.inl") && !defined(RDNA4_BATCH_REPLAY) && !defined(RDNA4_NO_BATCH_GPU)
} // namespace rdna4
#include "batch_gpu.inl"
namespace rdna4 {
#define RDNA4_BATCH_GPU_AVAILABLE
#elif defined(RDNA4_BATCH_REPLAY)
#define RDNA4_BATCH_GPU_AVAILABLE
#else
// Link-safe before Track 2 lands. No adapter is constructed in this build.
// The owner still runs independent single-lane steps and private target KV.
void BatchGpu::submit_pair(const PairInput&) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::read_picks(int*) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::read_top128(int, topk::Batch&, double, double*) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::read_logits(int, float*) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::commit_tree(const SlotDeviceView&, int, int, uint64_t, int) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::propose_async(const SlotDeviceView&, int, int) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::propose(const SlotDeviceView&, int, int, int*) { throw std::logic_error("paired GPU unavailable"); }
bool BatchGpu::propose_selector(const SlotDeviceView&, int, int, selector::SelectorBatch&) { return false; }
bool BatchGpu::propose_pair(const PairInput&, int (*)[15]) { return false; }
void BatchGpu::inject(const SlotDeviceView&, int, int, int) { throw std::logic_error("paired GPU unavailable"); }
void BatchGpu::invalidate(uint64_t) {}
#endif
#include "batch_runtime.inl"

void Engine::park_for_vision(size_t bytes) {
  RecoverHip recover;
  CK_HIP(hipDeviceSynchronize());
  if (batch_) batch_->invalidate_for_vision();
  destroy_graphs();
  weights_.offload(bytes);
  trim_default_pool();
}

void Engine::restore_after_vision() {
  if (weights_.parked.empty()) return;
  weights_.restore();
  CK_HIP(hipDeviceSynchronize());
#ifdef RDNA4_HAS_MEMORY_ADMISSION
  const auto m = query_mem_stats();
  if (m.dxgi_ok && m.vram_nonlocal_usage > kMaxNonLocalVramBytes) {
    throw std::runtime_error("WDDM PCIe spill after vision weight restore: NON_LOCAL=" +
                             std::to_string(m.vram_nonlocal_usage / 1048576.0) + " MiB exceeds limit");
  }
#endif
}

void Engine::reset() {
  if (running_) running_->immutable_pos = 0;
  pos_ = 0;
  last_prompt_ = 0;
  resident_ids_.clear();
  resident_spans_.clear();
  target_writes_ = draft_writes_ = {};
}

void Engine::forget_live_checkpoint() {
  if (running_) running_->immutable_pos = 0;
  ckpt_ = {};
  replay_anchor_ = {};
  last_prompt_ = 0;
}

GenResult Engine::generate(const GenRequest& req) {
  restore_after_vision();
  if (batch_) {
    // A synchronous caller on an opt-in session must still hold a lease.
    last_spec = {};
    if (req.prompt_ids.size() > uint64_t(cfg_.max_ctx)) throw std::length_error("prompt exceeds context");
    if (req.prompt_ids.empty() || req.max_new <= 0 || req.prompt_ids.size() == size_t(cfg_.max_ctx)) {
      GenResult result;
      result.prompt_tokens = int(req.prompt_ids.size());
      return result;
    }
    auto a = batch_->admit(0, TurnDemand::for_prompt(req.prompt_ids, req.image_spans,
                                                    uint32_t(req.max_new), 0, true));
    if (a.status != AdmitStatus::Granted) throw std::runtime_error(a.error.empty() ? "engine busy" : a.error);
    RoundCompletion done;
    try {
      batch_->start_round(a.ticket, req);
      for (;;) {
        auto step = batch_->step(1 << a.ticket.slot);
        if (!step.completed.empty()) { done = std::move(step.completed.front()); break; }
      }
    } catch (...) {
      batch_->release(a.ticket);
      throw;
    }
    batch_->release(a.ticket);
    if (done.failure) std::rethrow_exception(done.failure);
#if defined(RDNA4_HAS_MEMORY_ADMISSION) || defined(RDNA4_BATCH_REPLAY)
    last_spec = static_cast<EngineBatchBackend*>(batch_.get())->stats_for(a.ticket.slot);
#endif
    return std::move(done.result);
  }
  return generate_impl<false>(req, nullptr);
}

template<bool Batch>
GenResult Engine::generate_impl(const GenRequest& req, SequenceState* seq) {
  if constexpr (!Batch) last_spec = {}; // includes empty requests and cancelled prefills
  SpeculationStats spec;
  GenResult res;
  const std::vector<int>& prompt = req.prompt_ids;
  if (prompt.size() > static_cast<size_t>(cfg_.max_ctx))
    throw std::invalid_argument("Prompt exceeds configured context");
  const bool mixed = !req.image_spans.empty();
  if (mixed) {
    validate_image_spans(prompt, req.image_spans);
  } else if (std::any_of(prompt.begin(), prompt.end(), [](int id) { return id < 0 || id >= VOCAB; })) {
    throw std::invalid_argument("Invalid prompt token ID or missing image projection");
  }
  const int P = static_cast<int>(prompt.size());
  res.prompt_tokens = P;
  if (P <= 0 || req.max_new <= 0) return res;
  const int max_new = std::min(req.max_new, cfg_.max_ctx - P);
  if (max_new <= 0) return res;

  bool solo_draft = false;
  bool& draft_on = Batch ? seq->draft_on : solo_draft;
  draft_on = draft_ && draft_->ready();
  if constexpr (Batch) if (seq->lane && !seq->gpu) draft_on = false;
  const int initial_window = P + std::min(max_new, 1024);
  // Refuse before changing the live text prefix. Recheck at actual allocation
  // because a disk lookup or a prefix switch can change the budget.
  if constexpr (!Batch) if (mixed && draft_on) check_vram_pressure(initial_window, true);
  constexpr int draft_ring = WINP;
  const double prepare_start = now_ms();
  const bool cache_enabled = (cfg_.context_cache_mib > 0 || disk_cache_) && !cfg_.strict_memory &&
                             cfg_.max_t == PAGE_TOKENS;
  const bool chat_cache = cache_enabled && !mixed;
  // Live reuse also applies to images. A target-only text snapshot is safe
  // while the draft refills, since proposals require a complete draft ring.
  const bool live_cache = cache_enabled && !cfg_.cold_prefix_only;
  // A peer can join or retire at any decode suspension, including just
  // before a rewind. Consult the current mapping at every recovery.
  auto shared_floor = [&]() -> int {
    if constexpr (Batch) if (kv_.shared) return kv_.shared->pages[seq->lane].shared * PAGE_TOKENS;
    return 0;
  };
  const int shared = shared_floor();

  // Level 1: Hot resident KV reuse (exact within ring slack)
  int lcp = 0;
  int lcp_lim = std::min<int>(static_cast<int>(resident_ids_.size()), std::max(0, P - 1));
  const bool mixed_cache = mixed || !resident_spans_.empty();
  // Never reuse a prefix after an exception interrupted a KV write.
  struct InvalidateOnError {
    Engine& engine;
    int exceptions;
    ~InvalidateOnError() {
      if (std::uncaught_exceptions() > exceptions) {
        engine.reset();
        engine.forget_live_checkpoint();
      }
    }
  } cache_guard{*this, std::uncaught_exceptions()};
  if (mixed_cache) {
    lcp = mixed_lcp(resident_ids_, resident_spans_, prompt, req.image_spans, lcp_lim);
  } else {
    while (lcp < lcp_lim && resident_ids_[lcp] == prompt[lcp]) lcp++;
  }
  // Before the first wrap, even a rewind deeper than the ring's slack
  // is safe. After wrap, count physical writes including rejected proposals.
  // A cancelled prefill can leave a target-only continuation even without
  // a host cache. Distinguish this from rewinding an otherwise ready draft.
  const bool warming = draft_on && !draft_writes_.retains(pos_, WIN, draft_ring);
  bool hot = lcp > 0 && target_writes_.retains(lcp, WIN, WINP) &&
      (shared || live_cache || warming || !draft_on || draft_writes_.retains(lcp, WIN, draft_ring));
  auto usable = [&](const PrefixSnapshot& s) {
    return s.aligned_pos > 0 && s.aligned_pos % PAGE_TOKENS == 0 &&
           s.aligned_pos >= shared && s.aligned_pos < P && s.valid_windows() &&
           (shared || live_cache || warming || !draft_on || !s.draft_k.empty()) &&
           checkpoint_matches(s, prompt, req.image_spans);
  };
  // If a rewind exceeds physical slack, restore the newest matching
  // aligned window. Never lower either high-water mark on a hot retry.
  bool use_live = !hot && usable(ckpt_);
  // An edit can invalidate the newest snapshot while its earlier aligned
  // anchor still matches. Both reference the same untouched full KV pages.
  const bool use_anchor = !hot && (shared || cache_enabled || warming) &&
      (!use_live || replay_anchor_.aligned_pos > ckpt_.aligned_pos) && usable(replay_anchor_);
  if (use_anchor) use_live = false;
  if (shared && (lcp < shared || (!hot && !use_live && !use_anchor)))
    throw std::logic_error("shared CoW prefix unavailable");
  PrefixSnapshot incoming;
  uint64_t disk_bytes = 0;
  double disk_start = 0;
  if (!shared && cache_enabled && req.external && (!inactive_.empty() || disk_cache_)) {
    int local = hot ? lcp : 0;
    if (use_live) local = ckpt_.aligned_pos;
    if (use_anchor) local = replay_anchor_.aligned_pos;
    const int limit = P - 1;
    incoming = take_prefix(prompt, req.image_spans, local, draft_on);
    const int floor = std::max(local, incoming.aligned_pos);
    if (disk_cache_ && floor < limit / PAGE_TOKENS * PAGE_TOKENS) {
      disk_start = now_ms();
      PrefixSnapshot disk;
      if constexpr (Batch) {
        seq->lookup = disk_cache_->lookup_async(prompt, floor, draft_on, cfg_.cold_prefix_only, req.image_spans);
        seq->yield(Phase::Prefill);
        seq->lookup->ready.wait(false);
        disk_bytes = seq->lookup->bytes;
        disk = std::move(seq->lookup->snapshot);
        seq->lookup.reset();
      } else disk = disk_cache_->load(prompt, floor, draft_on, &disk_bytes, cfg_.cold_prefix_only, req.image_spans);
      if (disk.full) {
        if (incoming.full) {
          if constexpr (Batch) evict_for(incoming.host_bytes());
          inactive_.push_front(std::move(incoming));
        }
        incoming = std::move(disk);
      }
    }
    if (mixed && !live_cache && draft_on && incoming.draft_k.empty()) incoming = {};
    if (incoming.full) hot = use_live = false;
  }

  const int prev_pos = pos_;
  const int prev_ckpt = ckpt_.aligned_pos;
  const int prev_anchor = replay_anchor_.aligned_pos;
  int cached = 0;
  if (hot) {
    cached = lcp;
    if (lcp < ckpt_.aligned_pos || lcp < replay_anchor_.aligned_pos) {
      // Recomputing the final logit of the identical aligned prompt will
      // immediately recreate this page. Avoid duplicating it on every retry.
      const bool same = ckpt_.aligned_pos == P && lcp == P - 1 &&
                        resident_ids_.size() >= prompt.size() && resident_ids_[lcp] == prompt[lcp];
      if (!shared && cache_enabled && !same) archive_snapshot(ckpt_, false);
      ckpt_ = {};
      if (lcp < replay_anchor_.aligned_pos) replay_anchor_ = {};
      if (shared && replay_anchor_.aligned_pos == shared) {
        ckpt_ = std::move(replay_anchor_);
        replay_anchor_ = {};
      }
    }
    resident_ids_.resize(lcp);
    pos_ = lcp;
  } else if (use_anchor && !incoming.full) {
    if (!shared) archive_snapshot(ckpt_, false);
    ckpt_ = std::move(replay_anchor_);
    replay_anchor_ = {};
    use_live = true;
  } else if (!use_live) {
    // Save before shrinking, reusing, or overwriting any page of the outgoing chat.
    // Preserve outgoing text even when the incoming request contains an image.
    // archive_prefix itself excludes mixed snapshots.
    if (cache_enabled) archive_prefix();
    reset();
    forget_live_checkpoint();
    if constexpr (Batch) {
      if (seq->cold_pages && !draft_on &&
          int64_t(seq->cold_pages) * PAGE_TOKENS >= std::min(cfg_.max_ctx, P + 32)) {
        seq->yield(Phase::Cold);
        draft_on = draft_ && draft_->ready();
      }
    } else if (!cfg_.strict_memory && P <= cfg_.initial_kv_tokens && kv_.shrink_to(cfg_.initial_kv_tokens))
      destroy_graphs();
  }

  if constexpr (Batch) ensure_graphs();
  else prepare_kv(initial_window, !draft_on, mixed);
  // A reload has no old draft rows. A conservative high-water mark blocks
  // proposals and draft snapshots until WIN new contiguous rows are injected.
  if (hot && !draft_on && draft_ && draft_->ready()) draft_writes_ = {pos_ + draft_ring};
  if (mixed_cache) resident_spans_ = req.image_spans;
  if constexpr (!Batch) draft_on = (draft_ && draft_->ready());

  // Growth can move every full-attention pointer and change draft availability.
  if (incoming.full && transfer_full_prefix(incoming, true)) {
    // Keep a host mirror only if it fits alongside inactive chats. Repeated
    // switches then need just an upload, without re-reading the outgoing KV.
    if (inactive_bytes() + incoming.host_bytes() > (size_t(cfg_.context_cache_mib) << 20))
      incoming.full.reset();
    ckpt_ = std::move(incoming);
    use_live = true;
  }
  incoming = {};
  if (use_live) {
    CK_HIP(hipStreamSynchronize(stream_));
    kv_.restore_sliding_from_host(ckpt_.slide_k, ckpt_.slide_v);
    const bool restore_draft = draft_on && !ckpt_.draft_k.empty();
    if (restore_draft) {
      if constexpr (Batch) seq->draft_snapshot(ckpt_, true);
      else draft_->restore_kv_from_host(ckpt_.draft_k, ckpt_.draft_v);
    }
    resident_ids_ = ckpt_.prefix_ids;
    cached = pos_ = ckpt_.aligned_pos;
    if (disk_bytes) {
      std::fprintf(stderr, "[KV-DISK] hit aligned=%d pages=%d read=%.1f MiB in %.1f ms\n",
                   cached, cached / PAGE_TOKENS, disk_bytes / 1048576.0, now_ms() - disk_start);
    }
    // Only the window ending at the snapshot is guaranteed valid.
    target_writes_ = {pos_ + (WINP - WIN)};
    draft_writes_ = {pos_ + (restore_draft ? draft_ring - WIN : draft_ring)};
  }
  const bool track_growth = live_cache && !mixed && (req.external || last_prompt_ > 0);
  if constexpr (Batch) if (cached < seq->immutable_pos) seq->immutable_pos = 0;
  last_prompt_ = track_growth ? (req.external ? P : last_prompt_) : 0;
  res.cached_tokens = cached;
  if (req.external && cached == 0 && P >= 4096 && prev_pos > 0) {
    std::fprintf(stderr, "[KV-MISS] P=%d lcp=%d prev_pos=%d ckpt=%d anchor=%d\n",
                 P, lcp, prev_pos, prev_ckpt, prev_anchor);
  }
  const bool replayable = chat_cache && (cached == 0 || (use_live && ckpt_.replayable));

  // C must leave a prompt row for logits. A later, complete page ending at
  // or beyond P can still serve an appended turn after eviction.
  const int C = ((P - 1) / PAGE_TOKENS) * PAGE_TOKENS;
  bool need_ckpt = (req.external || track_growth) && C > 0 &&
                   (C != ckpt_.aligned_pos || !checkpoint_matches(ckpt_, prompt, req.image_spans));
  // Keep a way back to text when the mixed tail overwrites the sliding rings.
  // A warm request already has the windows. On cold prefill take them at a
  // natural page boundary, without changing any target forward batch sizes.
  const int first_image = mixed && live_cache ? int(req.image_spans.front().begin) : 0;
  const int text_page = first_image / PAGE_TOKENS * PAGE_TOKENS;
  const int cold_text = need_ckpt && !cached && text_page < C ? text_page : 0;
  const int anchor_limit = last_prompt_ > 0 ? last_prompt_ : P;
  auto capture_checkpoint = [&](int boundary, bool cold) {
    // A verification batch can straddle the boundary. Test physical writes,
    // including rejected rows, independently for the two rings.
    if (boundary <= 0 || boundary > pos_ || !target_writes_.retains(boundary, WIN, WINP)) return;
    CK_HIP(hipStreamSynchronize(stream_));
    // Keep the shared boundary available even across multiple private
    // checkpoints, so an edit or a wrap can replay only the private tail.
    const int floor = shared_floor();
    if (floor) {
      if (ckpt_.aligned_pos == floor && boundary > floor) replay_anchor_ = std::move(ckpt_);
    } else if (first_image && boundary > first_image && ckpt_.aligned_pos > 0 &&
               ckpt_.aligned_pos <= first_image && ckpt_.image_spans.empty()) {
      // Full pages remain resident. Keep only the target and draft windows
      // in the existing anchor slot, never a second full host KV mirror.
      ckpt_.full.reset();
      if (disk_cache_ || ckpt_.host_bytes() - ckpt_.full_bytes() <= (size_t(cfg_.context_cache_mib) << 20))
        replay_anchor_ = std::move(ckpt_);
    } else if (cold) replay_anchor_ = {};
    else if (chat_cache && ckpt_.aligned_pos > 0 &&
             (ckpt_.replayable || (boundary >= anchor_limit && ckpt_.aligned_pos < anchor_limit)) &&
             (disk_cache_ || ckpt_.host_bytes() <= (size_t(cfg_.context_cache_mib) << 20)))
      replay_anchor_ = std::move(ckpt_);
    ckpt_.full.reset(); // A shorter host mirror has different plane strides.
    ckpt_.replayable = cold;
    ckpt_.aligned_pos = boundary;
    ckpt_.prefix_ids.assign(resident_ids_.begin(), resident_ids_.begin() + boundary);
    ckpt_.image_spans = clip_spans(resident_spans_, boundary);
    kv_.save_sliding_to_host(ckpt_.slide_k, ckpt_.slide_v);
    if (draft_on && draft_writes_.retains(boundary, WIN, draft_ring)) {
      if constexpr (Batch) seq->draft_snapshot(ckpt_, false);
      else draft_->save_kv_to_host(ckpt_.draft_k, ckpt_.draft_v);
    }
    else { ckpt_.draft_k.clear(); ckpt_.draft_v.clear(); }
  };

  const auto& on_prefill = req.on_prefill;
  int last_T = 1;
  {
    PrefillEvent event;
    int reported = cached;
    int pending = 0;
    const int progress_step = P - cached <= 4096 ? 1 : 1024;
    constexpr int max_host_lead = 2048;
    if (on_prefill && !on_prefill(pos_, P, cached, 0, 0.0)) {
      if (mixed) resident_spans_ = clip_spans(resident_spans_, pos_);
      return res;
    }
    const double t_pre0 = (!hot && cache_enabled) ? prepare_start : now_ms();

    bool cancelled = false;
    bool skipped_draft = false;
    if (need_ckpt && pos_ >= C) {
      capture_checkpoint(C, false);
      need_ckpt = false;
    }
    while (pos_ < P) {
      int end = (need_ckpt && pos_ < C) ? C : P;
      if (pos_ < cold_text) end = cold_text;
      int seg = std::min(cfg_.max_t, end - pos_);
      forward_prompt_slice(prompt.data(), req.image_spans, pos_, seg);
      // The next snapshot or proposal needs the full ring, including rewind slack.
      target_writes_.record(pos_ + seg);
      if (draft_on && pos_ + seg > end - draft_ring) {
        if constexpr (Batch) seq->inject(pos_, seg);
        else draft_->inject(*this, pos_, seg);
        draft_writes_.record(pos_ + seg);
      } else if (draft_on) {
        skipped_draft = true;
      }
      resident_ids_.insert(resident_ids_.end(), prompt.begin() + pos_, prompt.begin() + pos_ + seg);
      pos_ += seg;
      last_T = seg;
      if (pos_ == cold_text) {
        capture_checkpoint(cold_text, false);
        skipped_draft = false;
      }
      if (need_ckpt && pos_ == C) {
        capture_checkpoint(C, replayable);
        skipped_draft = false;
        need_ckpt = false;
      }
      if (track_growth && pos_ == P && P % PAGE_TOKENS == 0) capture_checkpoint(P, false);
      if constexpr (Batch) {
        if (pos_ < P) {
          CK_HIP(hipStreamSynchronize(stream_));
          if (on_prefill && !on_prefill(pos_, P, cached, pos_-cached, now_ms()-t_pre0)) {
            cancelled = true;
            break;
          }
          if (!seq->yield_committed(Phase::Prefill)) {
            cancelled = true;
            break;
          }
        }
        continue;
      }
      if (!on_prefill) continue;

      if (pending != 0) {
        hipError_t ready = hipEventQuery(event.handle);
        if (ready == hipErrorNotReady && pos_ - pending >= max_host_lead) {
          // Wait on the old marker only, with newer work already queued on the stream.
          ready = hipEventSynchronize(event.handle);
        }
        if (ready == hipErrorNotReady) continue;
        CK_HIP(ready);
        reported = pending;
        pending = 0;
        if (!on_prefill(reported, P, cached, reported - cached, now_ms() - t_pre0)) {
          cancelled = true;
          break;
        }
      }
      if (pos_ < P && pos_ - reported >= progress_step) {
        if (!event.handle) CK_HIP(hipEventCreateWithFlags(&event.handle, hipEventDisableTiming));
        CK_HIP(hipEventRecord(event.handle, stream_));
        pending = pos_;
      }
    }
    CK_HIP(hipStreamSynchronize(stream_));
    res.prefill_ms = now_ms() - t_pre0;
    if (cancelled) {
      // The fence covers even the host lead beyond the last progress event.
      // Keep target rows and both older snapshots. Require WIN contiguous
      // injections after a gap before saving or proposing from the draft.
      // Replace an older reload sentinel after a rewind. A full window
      // starting here supersedes every row before the new gap.
      if (skipped_draft) draft_writes_ = {pos_ + draft_ring};
      if (mixed) resident_spans_ = clip_spans(resident_spans_, pos_);
      if (track_growth && !ckpt_.aligned_pos && !replay_anchor_.aligned_pos)
        capture_checkpoint(pos_ / PAGE_TOKENS * PAGE_TOKENS, replayable);
      return res;
    }
    if (on_prefill && !on_prefill(P, P, cached, P - cached, res.prefill_ms)) return res;
  }
  if constexpr (Batch) {
    if (ckpt_.aligned_pos > 0 && ckpt_.valid_windows())
      seq->immutable_pos = std::max(seq->immutable_pos, ckpt_.aligned_pos);
  }

  // Keep a compact penalty window. Rebuild it from the retained prefix on a rewind.
  std::vector<int> real_history;
  auto rebuild_history = [&] {
    real_history.clear();
    for (auto it = resident_ids_.rbegin(); it != resident_ids_.rend() && real_history.size() < 2048; ++it)
      if (*it >= 0) real_history.push_back(*it);
    std::reverse(real_history.begin(), real_history.end());
  };
  auto append_history = [&](int id) {
    if (real_history.size() >= 4096) real_history.erase(real_history.begin(), real_history.begin() + 2048);
    real_history.push_back(id);
  };
  if (mixed) rebuild_history();
  const auto& history = mixed ? real_history : resident_ids_;
  // The synchronous specialization keeps the same stack-local lifetime.
  std::optional<RoundDecode> solo_decode;
  auto& decode = (Batch ? seq->decode : solo_decode).emplace(req.sampler, P);
  auto& sampler = decode.sampler;
  auto& escape_sampler = decode.escape_sampler;
  auto& escape_steps = decode.escape_steps;
  auto& suffix = decode.suffix;
  auto& gate = decode.gate;
  auto& route_tokens = decode.route_tokens;
  auto& indexed = decode.indexed;
  const bool sampler_active = req.sampler.active();
  std::vector<float> logits_buf;
  if (sampler_active || req.allowed_fn) logits_buf.resize(VOCAB);

  double t_dec0 = now_ms();
  const std::vector<int>* allowed0 = req.allowed_fn ? req.allowed_fn(res.out_ids) : nullptr;
  int& tok = decode.pending_anchor;
  if (!sampler_active && !allowed0) {
    tok = argmax_last(last_T);
  } else {
    compute_logits_last(last_T, logits_buf.data(), false);
    tok = sampler.pick(logits_buf.data(), VOCAB, history, allowed0);
  }

  const bool use_spec = cfg_.use_spec && max_new >= 3 && P + 16 < cfg_.max_ctx;
  const bool copy_enabled = use_spec && !sampler_active && cfg_.max_t == 256 && can_verify32() && [] {
    char* value = nullptr;
    _dupenv_s(&value, nullptr, "TJ_COPY_VERIFY");
    const bool enabled = !value || std::strcmp(value, "0") != 0;
    std::free(value);
    return enabled;
  }();
  const bool sampled_spec = use_spec && cfg_.spec_sample != SpecSample::Off;
  const bool reject = sampled_spec && cfg_.spec_sample == SpecSample::Reject && req.sampler.temp > 0;
  const bool tree_mode = reject && weights_.is_gguf && !cfg_.draft_path.empty() && !req.sampler.has_penalties();
  const bool greedy_trees = !sampler_active && cfg_.spec_sample == SpecSample::Reject &&
                            weights_.is_gguf && !cfg_.draft_path.empty();
  auto tree_option = [enable = tree_mode || greedy_trees](const char* name) {
    char* value = nullptr;
    if (enable) _dupenv_s(&value, nullptr, name);
    return std::unique_ptr<char, decltype(&std::free)>(value, std::free);
  };
  const auto greedy_mode_env = tree_option("RDNA4_GREEDY_TREE_MODE");
  const int greedy_mode = greedy_mode_env
      ? (std::strcmp(greedy_mode_env.get(), "always") == 0 ? 1
         : std::strcmp(greedy_mode_env.get(), "off") == 0 ? -1 : 0)
      : 0;
  const auto greedy_temp_env = tree_option("RDNA4_GREEDY_TREE_TEMP");
  double greedy_temp = 1.0;
  if (greedy_temp_env) {
    char* end = nullptr;
    const double parsed = std::strtod(greedy_temp_env.get(), &end);
    if (end && *end == '\0' && std::isfinite(parsed) && parsed > 0.05 && parsed <= 5.0)
      greedy_temp = parsed;
  }
  const auto sel_temp_env = tree_option("RDNA4_SEL_TEMP");
  double sel_temp = 1.5;
  double sel_temp_sampled = 2.5;
  if (sel_temp_env) {
    char* end = nullptr;
    const double parsed = std::strtod(sel_temp_env.get(), &end);
    if (end && *end == '\0' && std::isfinite(parsed) && parsed > 0.05 && parsed <= 10.0) {
      sel_temp = parsed;
      sel_temp_sampled = parsed;
    }
  }
  const auto sel_decay_env = tree_option("RDNA4_SEL_AGE_DECAY");
  double sel_age_decay = 1.0;
  if (sel_decay_env) {
    char* end = nullptr;
    const double parsed = std::strtod(sel_decay_env.get(), &end);
    if (end && *end == '\0' && std::isfinite(parsed) && parsed > 0.0 && parsed <= 1.0)
      sel_age_decay = parsed;
  }
  GreedyTreePolicy greedy_policy(greedy_mode);
  const auto policy = tree_option("RDNA4_TREE_POLICY");
  const bool conditional = policy ? std::strcmp(policy.get(), "conditional") == 0 : cfg_.conditional_tree;
  const auto trace_path = tree_option("RDNA4_TREE_TRACE");
  const auto sel_trace_path = tree_option("RDNA4_SEL_TRACE");
  std::vector<tree_trace::Round> trace;
  std::vector<sel_trace::Round> sel_trace;
  auto flush_trace = [&](bool truncated = false) {
    if (!trace.empty() && trace_path) {
      const auto& p = req.sampler;
      const int trace_cond = conditional || !sampler_active;
      tree_trace::Header header{tree_trace::magic, P, int(res.out_ids.size()), int(trace.size()),
                                p.top_k, trace_cond, max_new, truncated, p.temp, p.top_p, p.min_p};
      std::ofstream file(trace_path.get(), std::ios::binary | std::ios::app);
      file.write(reinterpret_cast<const char*>(&header), sizeof(header));
      file.write(reinterpret_cast<const char*>(prompt.data()), P * sizeof(int));
      file.write(reinterpret_cast<const char*>(res.out_ids.data()), res.out_ids.size() * sizeof(int));
      file.write(reinterpret_cast<const char*>(trace.data()), trace.size() * sizeof(trace.front()));
      file.close();
      if (!file) std::fprintf(stderr, "[TREE] failed to append trace to %s\n", trace_path.get());
      trace.clear();
    }
    if (!sel_trace.empty() && sel_trace_path) {
      const auto& p = req.sampler;
      const int trace_cond = conditional || !sampler_active;
      sel_trace::Header header{sel_trace::magic, P, int(res.out_ids.size()), int(sel_trace.size()),
                               p.top_k, trace_cond, max_new, truncated, p.temp, p.top_p, p.min_p};
      std::ofstream file(sel_trace_path.get(), std::ios::binary | std::ios::app);
      file.write(reinterpret_cast<const char*>(&header), sizeof(header));
      file.write(reinterpret_cast<const char*>(prompt.data()), P * sizeof(int));
      file.write(reinterpret_cast<const char*>(res.out_ids.data()), res.out_ids.size() * sizeof(int));
      file.write(reinterpret_cast<const char*>(sel_trace.data()), sel_trace.size() * sizeof(sel_trace.front()));
      file.close();
      if (!file) std::fprintf(stderr, "[TREE] failed to append sel trace to %s\n", sel_trace_path.get());
      sel_trace.clear();
    }
  };
  // Tool requests first generate a constrained recipient header. Include it
  // in SAM history, but align edits and identifiers to the answer body.
  auto propose_local = [&]() -> DraftProposal {
    if (res.out_ids.size() <= route_tokens) return {};
    if (!indexed) {
      // resident_ids_ includes all committed inputs except the pending anchor.
      // Image placeholders are opaque to SAM and must never reach the tokenizer.
      const auto context = std::span<const int>(resident_ids_).first(P + route_tokens);
      const int rem_ctx = max_new - static_cast<int>(route_tokens);
      auto& cached_sam = cached_prompt_sam_[Batch ? seq->lane : 0];
      if (!cached_sam.try_extend_prompt(context, rem_ctx, cfg_.tokenizer, suffix)) {
        cached_sam.prepare_cached_prompt(context, rem_ctx, cfg_.tokenizer);
        if (!cached_sam.try_extend_prompt(context, rem_ctx, cfg_.tokenizer, suffix))
          suffix.reset(context, rem_ctx, cfg_.tokenizer);
      }
      indexed = route_tokens;
    }
    while (indexed < res.out_ids.size()) suffix.append(res.out_ids[indexed++]);
    DraftProposal candidate = suffix.propose();
    // As with the old lookup, never pass an image row to the token-only verifier.
    if (std::any_of(candidate.ids.begin(), candidate.ids.begin() + candidate.size,
                    [](int id) { return id < 0 || id >= VOCAB; })) return {};
    return candidate;
  };
  bool stopped_by_client = false;
  auto emit_one = [&](int em, bool constrained = false) -> bool {
    if (constrained && route_tokens == res.out_ids.size()) ++route_tokens;
    res.out_ids.push_back(em);
    if (req.on_token) {
      if (!req.on_token(em)) {
        stopped_by_client = true;
        if constexpr (Batch) seq->immutable_pos = 0;
        return false;
      }
    }
    if (is_stop_token(em) || static_cast<int>(res.out_ids.size()) >= max_new) return false;
    return true;
  };

  bool cont = emit_one(tok, allowed0 != nullptr);
  bool draft_disabled = false;
  constexpr int kMaxEscapes = 8;
  int slow_steps = 0;
  int picks[32];

  auto check_wddm_thrash = [&](double step_ms, double limit_ms) {
    if constexpr (Batch) return; // owner rechecks both slots together
    if (cfg_.strict_memory || !draft_on || !draft_) return;
    if (step_ms > limit_ms) {
      if (++slow_steps >= 2) {
        // On image turns latency alone is not a reason to discard DFlash.
        // Recheck memory before continuing, including on the verify path.
        if (!can_shed_draft(mixed)) {
          check_vram_pressure(pos_, mixed);
          slow_steps = 0;
          return;
        }
        // Preserve the text watchdog even with healthy or unavailable DXGI.
        const auto ms = trim_and_query_vram(stream_);
        shed_draft();
        draft_on = false;
        slow_steps = 0;
        std::printf("[VRAM-GUARD] WDDM paging detected (step=%.1f ms > %.0f ms @ pos=%d, nonlocal=%.2f GiB); shed DFlashDraft to recover decode speed\n",
                    step_ms, limit_ms, pos_, ms.dxgi_ok ? ms.vram_nonlocal_usage / kGiB : -1.0);
        print_mem_stats("after-thrash-shed");
      }
    } else {
      slow_steps = 0;
    }
  };

  // Decode can outgrow the initial 1024-token reservation. Never reload mid-request.
  auto guard_decode_growth = [&](int rows) {
    if constexpr (Batch) {
      kv_.ensure_tokens(pos_ + rows);
      return;
    }
    if (draft_on && pos_ + rows > kv_.cap_pages * PAGE_TOKENS) {
      prepare_kv(pos_ + rows, false, mixed);
      draft_on = draft_ && draft_->ready();
    }
  };

  auto commit_rows = [&](int rows) {
    target_writes_.record(pos_ + rows);
    if (draft_on && !draft_disabled) {
      for (int off = 0; off < rows; off += 16) {
        const int count = std::min(16, rows - off);
        if constexpr (Batch) {
          // The slot adapter only binds feature offsets 0 and 16. Like
          // DFlashDraft::inject, recycle the consumed first slice in order.
          if (seq->gpu && off >= 32) {
            constexpr size_t stride = 5 * H;
            CK_HIP(hipMemcpyAsync(d_draft_feats_, d_draft_feats_ + off * stride,
                                  count * stride * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            seq->inject(pos_ + off, count, 0);
          } else seq->inject(pos_ + off, count, off);
        } else draft_->inject(*this, pos_ + off, count, off);
      }
      draft_writes_.record(pos_ + rows);
    }
  };
  // Advance only after the committed input IDs and any draft injection.
  // Exclude both the pending output and any rejected proposals.
  auto advance_decode = [&](int rows) {
    const int before = pos_;
    pos_ += rows;
    if (track_growth && pos_ / PAGE_TOKENS != before / PAGE_TOKENS)
      capture_checkpoint(pos_ / PAGE_TOKENS * PAGE_TOKENS, false);
  };

  while (cont) {
    if constexpr (Batch) {
      if (!seq->yield_committed(Phase::Decode)) {
        stopped_by_client = true;
        break;
      }
      if (seq->pressure_stop) break; // Pending anchor has not been written.
    }
    // Invariant here: resident_ids_.size() == P + res.out_ids.size() - 1 == pos_
    const int cyc_p = detect_cycle(res.out_ids);
    const int distance = cyc_p ? cyc_p : detect_ngram_loop(res.out_ids);
    if (distance) {
      if constexpr (Batch) seq->yield(Phase::Recovery);
      const size_t target = cycle_rewind_target(res.out_ids, distance);
      const size_t keep = req.published_tokens ? std::max(target, req.published_tokens()) : target;
      if (!req.allow_cycle_escape || res.escapes >= kMaxEscapes ||
          keep > res.out_ids.size() || res.out_ids.size() - target > kCycleRewindLimit) {
        res.aborted_cycle = true;
        break;
      }

      // When the repeated text is already visible, escape from its end.
      const int avoid_tok = res.out_ids[keep == res.out_ids.size() ? keep - distance : keep];
      const int anchor = res.out_ids[keep - 1];
      const int new_pos = P + static_cast<int>(keep) - 1;
      const int floor = shared_floor();
      if (new_pos < floor) throw std::logic_error("rewind inside shared CoW prefix");
      const int rewound = pos_ - new_pos;

      if (trace_path || sel_trace_path) flush_trace(); // never splice a continuation across a rewind
      res.out_ids.resize(keep);
      pos_ = new_pos;
      resident_ids_.resize(static_cast<size_t>(pos_));
      if (ckpt_.aligned_pos > new_pos) {
        ckpt_ = std::move(replay_anchor_);
        replay_anchor_ = {};
        if (ckpt_.aligned_pos > new_pos) ckpt_ = {};
      }
      if (mixed) {
        resident_spans_ = clip_spans(resident_spans_, pos_);
        rebuild_history();
      }
      // Lazily rebuild with only the kept tokens if speculation resumes.
      route_tokens = std::min(route_tokens, keep);
      indexed = 0;
      greedy_policy.reset();
      // During sampled recovery inject each committed row, but let the
      // gate propose only after the entire draft window is resident again.
      if (!live_cache && !sampled_spec && !draft_writes_.retains(pos_, WIN, draft_ring)) draft_disabled = true;
      if (req.on_rewind) req.on_rewind(keep);

      // Verification may have written another 255 rows beyond the committed prefix.
      // If the sliding ring wrapped, resizing the token history cannot restore it.
      if (!target_writes_.retains(new_pos, WIN, WINP)) {
        int from = 0;
        if (ckpt_.aligned_pos > 0 && ckpt_.aligned_pos >= floor && ckpt_.aligned_pos <= new_pos &&
            ckpt_.valid_windows() &&
            checkpoint_matches(ckpt_, resident_ids_, resident_spans_)) {
          kv_.restore_sliding_from_host(ckpt_.slide_k, ckpt_.slide_v);
          from = ckpt_.aligned_pos;
        } else {
          if (floor) throw std::logic_error("no safe checkpoint for shared CoW rewind");
          forget_live_checkpoint();
        }
        target_writes_ = {std::max(new_pos, from + (WINP - WIN))};
        while (from < new_pos) {
          const int seg = std::min(cfg_.max_t, new_pos - from);
          forward_prompt_slice(resident_ids_.data(), resident_spans_, from, seg);
          from += seg;
          if constexpr (Batch) seq->yield(Phase::Recovery);
        }
      }

      ++res.escapes;
      SamplerParams ep = req.sampler;
      ep.temp = std::min(0.85, std::max(ep.temp, 0.45 + 0.08 * (res.escapes - 1)));
      ep.top_p = std::min(ep.top_p, 0.95);
      ep.penalty = std::max(ep.penalty, 1.15 + 0.04 * (res.escapes - 1));
      ep.presence = std::max(ep.presence, 0.35);
      if (ep.has_seed) {
        ep.seed += static_cast<uint64_t>(res.escapes) * 1000003ull + static_cast<uint64_t>(pos_);
      }
      escape_sampler = std::make_unique<Sampler>(ep);
      escape_steps = 64;

      std::printf("[ESCAPE] pos=%d rewound=%d %s=%d avoid=%d escapes=%d\n",
                  pos_, rewound, cyc_p ? "period" : "ngram_lag", distance, avoid_tok, res.escapes);
      std::fflush(stdout);

      logits_buf.resize(VOCAB);
      decode1(anchor, pos_, logits_buf.data());
      softcap_logits(logits_buf.data(), VOCAB);
      const std::vector<int>* alw = req.allowed_fn ? req.allowed_fn(res.out_ids) : nullptr;
      resident_ids_.push_back(anchor);
      if (mixed) append_history(anchor);
      int next_tok = escape_sampler->pick(logits_buf.data(), VOCAB, history, alw, avoid_tok);
      commit_rows(1);
      advance_decode(1);
      tok = next_tok;
      cont = emit_one(tok, alw != nullptr);
      continue;
    }

    int anchor = tok;
    const std::vector<int>* allowed = req.allowed_fn ? req.allowed_fn(res.out_ids) : nullptr;
    int rem = max_new - static_cast<int>(res.out_ids.size());
    const bool escaping = (escape_steps > 0 && escape_sampler != nullptr);
    const bool sampling = sampler_active || escaping;
    if (escaping) rem = std::min(rem, escape_steps);
    const bool can_spec = (sampling ? sampled_spec : use_spec && !allowed) &&
                          rem >= 2 && (pos_ + 16 < cfg_.max_ctx);

    if (can_spec) {
      DraftProposal candidate = propose_local();
      spec.local_16 += candidate.has_more;
      Sampler& live = escaping ? *escape_sampler : sampler;
      const bool use_top128 = sampling && live.params().can_use_top128(allowed);
      const bool local = candidate.route == DraftRoute::Edit || candidate.route == DraftRoute::Bytes ||
                         candidate.route == DraftRoute::Suffix;
      const bool allow_wide = (!Batch || !seq->paired) && rem > 16 && can_verify32() &&
                              pos_ + 32 <= cfg_.max_ctx && (!sampling || (use_top128 && local));
      if (!allow_wide) candidate.size = std::min(candidate.size, 15);
      const bool draft_ready = draft_on && !draft_disabled && draft_writes_.retains(pos_, WIN, draft_ring);
      auto route = gate.choose(candidate, draft_ready, rem);
      // A tree covers several siblings, so the linear gate's acceptance
      // estimate and retry delay don't apply to these neural rounds.
      const bool branch = tree_mode && !escaping && draft_ready && !allowed;
      const bool try_greedy_tree = greedy_trees && !sampling && greedy_policy.use_tree();
      const bool greedy_branch = try_greedy_tree && !escaping && draft_ready && !allowed &&
                                 !gate.neural_backing_off();
      if ((branch || greedy_branch) &&
          (route == DraftRoute::None || (candidate.route == DraftRoute::Suffix && candidate.match < 6)))
        route = DraftRoute::DFlash;
      SampleTree tree;
      bool use_tree = (branch || try_greedy_tree) && route == DraftRoute::DFlash;
      double proposal_ms = 0;
      if (route == DraftRoute::DFlash) {
        candidate = {};
        candidate.route = route;
        candidate.size = 15;
        if constexpr (Batch) {
          seq->tree = use_tree;
          seq->position = linear_position(pos_);
          seq->ids[0] = anchor;
          seq->proposed = false;
          seq->yield(Phase::Proposal);
        }
        const double start = now_ms();
        const topk::Batch* tree_batch = nullptr;
        const selector::SelectorBatch* sel_batch = nullptr;
        const bool want_sel = use_tree && draft_->has_selector() && draft_->fast_head(*this) &&
                              !(policy && std::strcmp(policy.get(), "unary") == 0);
        if constexpr (Batch) {
          if (seq->proposed) {
            std::copy_n(seq->proposal, 15, candidate.ids.begin());
            if (use_tree) tree_batch = &seq->top;
          } else if (want_sel) {
            if (seq->gpu) {
              if (seq->gpu->propose_selector(seq->device, anchor, pos_, seq->sel_batch))
                sel_batch = &seq->sel_batch;
            } else {
              sel_batch = draft_->propose_selector(*this, anchor, pos_);
            }
          } else if (use_tree) {
            if (seq->gpu) {
              seq->gpu->propose_async(seq->device, anchor, pos_);
              seq->gpu->read_top128(0, seq->top);
              tree_batch = &seq->top;
            } else {
              draft_->propose_async(*this, anchor, pos_);
              tree_batch = read_top128();
            }
          } else if (seq->gpu) seq->gpu->propose(seq->device, anchor, pos_, candidate.ids.data());
          else draft_->propose(*this, anchor, pos_, candidate.ids.data());
        } else if (want_sel) {
          sel_batch = draft_->propose_selector(*this, anchor, pos_);
        } else if (use_tree) {
          draft_->propose_async(*this, anchor, pos_);
          tree_batch = read_top128();
        } else draft_->propose(*this, anchor, pos_, candidate.ids.data());
        const selector::SelectorView sel_view = sel_batch ? draft_->selector_view(sel_batch)
                                                          : selector::SelectorView{};
        if (sel_view.active()) {
          sel_view.decode_linear(anchor, candidate.ids.data());
        } else if (tree_batch && !(Batch && seq->proposed)) {
          for (int d = 0; d < 15; ++d) {
            const auto& row = tree_batch->row[d + 1];
            auto best = row.load(0);
            uint64_t best_key = topk::key(best.raw, best.id);
            for (int j = 1; j < topk::width; ++j) {
              const auto e = row.load(j);
              const uint64_t k = topk::key(e.raw, e.id);
              if (k > best_key) { best = e; best_key = k; }
            }
            candidate.ids[d] = best.id;
          }
        }
        if (!sampling && allow_wide && indexed) {
          suffix.extend_dflash(candidate);
          // A suffix from a multimodal prompt may reach an image placeholder.
          auto end = std::find_if(candidate.ids.begin() + 15, candidate.ids.begin() + candidate.size,
                                  [](int id) { return id < 0 || id >= VOCAB; });
          candidate.size = int(end - candidate.ids.begin());
          // Keep long DFlash + suffix continuations on the linear verifier
          // only when the gate will actually choose verify32.
          if (candidate.size > 15) {
            const auto stop_ext = std::find_if(candidate.ids.begin(), candidate.ids.begin() + candidate.size, is_stop_token);
            const int horizon_ext = std::min(rem, 1 + static_cast<int>(stop_ext - candidate.ids.begin()));
            if (gate.width(candidate, horizon_ext) == 32) use_tree = false;
          }
        }
        if (use_tree) {
          if (sel_view.active()) {
            TreePolicy::build(tree, sel_view, anchor, pos_,
                              {req.sampler, indexed ? &suffix : nullptr, rem, greedy_temp, sel_view, sel_temp, sel_age_decay, sel_temp_sampled});
          } else {
            const auto& batch = *tree_batch;
            if (conditional || !sampling)
              TreePolicy::build(tree, batch, anchor, pos_, {req.sampler, indexed ? &suffix : nullptr, rem, greedy_temp});
            else tree.build(batch, anchor, pos_, req.sampler.temp);
          }
          if (!sampling && tree.is_linear()) {
            std::copy_n(tree.token + 1, 15, candidate.ids.begin());
            use_tree = false;
          } else {
            if (trace_path && tree_batch) {
              trace.emplace_back(pos_, rem, int(route_tokens), 0, start, *tree_batch);
            }
            if (sel_trace_path && sel_batch) {
              sel_trace.emplace_back(pos_, rem, int(route_tokens), 0, start, *sel_batch);
            }
          }
        }
        proposal_ms = now_ms() - start;
        // propose() writes the draft ring even if the gate declines verification.
        draft_writes_.record(pos_ + 16);
      }
      // Price only reachable rows. A neural proposal is a sunk cost here.
      const auto stop = std::find_if(candidate.ids.begin(), candidate.ids.begin() + candidate.size, is_stop_token);
      const int horizon = std::min(rem, 1 + static_cast<int>(stop - candidate.ids.begin()));
      int width = allow_wide && !use_tree && (!sampling || route != DraftRoute::DFlash)
                      ? gate.width(candidate, horizon) : 16;
      if (!use_tree && route == DraftRoute::DFlash &&
          gate.expected_tps(candidate, horizon, true, width) <= gate.expected_tps({}, horizon))
        route = DraftRoute::None;
      if (route != DraftRoute::None) {
        candidate.size = std::min(candidate.size, width - 1);
        int ids[256];
        ids[0] = anchor;
        int copy_rows = 0;
        if (copy_enabled && !sampling && !allowed && width == 32 &&
            (route == DraftRoute::Edit || route == DraftRoute::Suffix)) {
          int room = cfg_.max_ctx - pos_;
          if constexpr (Batch) {
            // The owner guarantees only 32 mapped rows at Decode.
            // Never grow past the lane's existing grant for a copy.
            const auto& pages = kv_.shared->pages[seq->lane];
            room = std::min(room, int(pages.map.size()) * PAGE_TOKENS - pos_);
          }
          if (const int n = copy_proposal(suffix, ids + 1, rem, room)) {
            copy_rows = 1 + n;
            width = copy_rows <= 64 ? 64 : copy_rows <= 128 ? 128 : 256;
            std::fill(ids + copy_rows, ids + width, 0);
          }
        }
        if (use_tree) std::copy_n(tree.token, 16, ids);
        else if (!copy_rows) {
          std::copy_n(candidate.ids.begin(), candidate.size, ids + 1);
          std::fill(ids + 1 + candidate.size, ids + width, 0);
        }
        guard_decode_growth(width);
        // Exclude first-use graph capture from the gate and watchdog timings.
        if constexpr (Batch) {
          seq->width = width;
          seq->tree = use_tree;
          seq->position = use_tree ? tree.layout : linear_position(pos_);
          if (!copy_rows) std::copy_n(ids, width, seq->ids);
          seq->yield(Phase::Verify);
        }
        const bool paired = Batch && seq->paired;
        const bool sampled_graph_head = width == 16 && !paired && use_top128 && cfg_.use_graphs && cap_stream_;
        if (sampled_graph_head) ensure_graphs(false, use_tree, true);
        else if (!Batch && (width == 32 || use_tree)) ensure_graphs(width == 32, use_tree);
        const double t_st = now_ms();
        const topk::Batch* compact = nullptr;
        float* full = nullptr;
        // Reuse the decode buffer for one reached row. Reading row zero
        // immediately keeps verification inside the WDDM watchdog interval.
        auto read_single = [&](int r) {
          if constexpr (Batch) if (seq->paired) {
            seq->gpu->read_logits(seq->lane * 16 + r, logits_buf.data());
            return logits_buf.data();
          }
          CK_HIP(hipMemcpyAsync(logits_buf.data(), d_logits_batch_ + size_t(r) * VOCAB,
                                size_t(VOCAB) * sizeof(float), hipMemcpyDeviceToHost, stream_));
          CK_HIP(hipStreamSynchronize(stream_));
          return logits_buf.data();
        };
        double row_exp[16]{};
        const double exp_temp = use_top128 &&
            live.params().top_k == 0 && live.params().top_p < 1.0 && live.params().min_p == 0.0
            ? live.params().temp : 0.0;
        if (paired) {
          if (use_top128) {
            seq->gpu->read_top128(seq->lane * 16, seq->top, exp_temp, exp_temp > 0.0 ? seq->top_exp_sum : nullptr);
            compact = &seq->top;
          } else if (!sampling) std::copy_n(seq->picks, 16, picks);
        } else if (sampling) {
          if (width == 32) submit_verify(ids, pos_, 32, nullptr);
          else submit_verify(ids, pos_, 16, use_tree ? &tree.layout : nullptr, sampled_graph_head, exp_temp);
          double* sums = exp_temp > 0.0 ? row_exp : nullptr;
          if (sampled_graph_head) {
            finish_top128(sums);
            compact = h_top128_;
          } else if (use_top128) compact = read_top128(exp_temp, sums);
          else full = (Batch || reject) ? read_single(0) : read_logit_rows(0, 16);
        } else if (width == 32) {
          verify32(ids, pos_, picks);
        } else if (use_tree) {
          submit_verify(ids, pos_, 16, &tree.layout);
          read_verify(16, picks, nullptr);
        } else if (!copy_rows) {
          verify16(ids, pos_, picks);
        }
        double verify_ms = 0;
        if (!copy_rows) {
          target_writes_.record(pos_ + width);
          verify_ms = now_ms() - t_st;
          check_wddm_thrash(verify_ms, 68.0);
        }
        double sample_ms = 0;
        auto pick_row = [&](int row) {
          if (!sampling) return picks[row];
          if (row && req.allowed_fn) allowed = req.allowed_fn(res.out_ids);
          // A reached row's INPUT is committed: the pending anchor or a
          // matched draft. The output stays pending until the next row.
          resident_ids_.push_back(ids[row]);
          if (mixed) append_history(ids[row]);
          const double start = now_ms();
          // Linear walks only move forward. Reuse the same pinned batch
          // and sums once row 16 is reached. d_part_ never aliases logits.
          if (row == 16) {
            read_top128_into(d_logits_batch_ + size_t(16) * VOCAB, *h_top128_, exp_temp,
                             exp_temp > 0.0 ? row_exp : nullptr);
          }
          const int local_row = row % topk::rows;
          const int next = live.sample_row(compact, local_row, history, allowed, [&](int r) {
            if (width == 32) return read_single(row);
            if (Batch || reject) return full && !r ? full : read_single(r);
            return full ? full + r * VOCAB : read_logit_rows(r, 1);
          }, -1, exp_temp > 0.0 ? (paired ? seq->top_exp_sum[row] : row_exp[local_row]) : -1.0);
          sample_ms += now_ms() - start;
          if (escaping) --escape_steps;
          return next;
        };
        auto emit = [&](int em) {
          tok = em;
          cont = emit_one(em, allowed != nullptr);
          // Never cross a rewind, a sampler change or a greedy mask boundary.
          return cont && !(escaping && !escape_steps) &&
                 !detect_cycle(res.out_ids) && !detect_ngram_loop(res.out_ids) &&
                 (sampling || !(req.allowed_fn && req.allowed_fn(res.out_ids)));
        };
        int committed = 0;
        bool final_match = false;
        if (copy_rows) {
          committed = verify_copy(ids, width, copy_rows, emit, verify_ms);
          // A healthy full prefill already exceeds the verify32 watchdog.
          check_wddm_thrash(verify_ms, 68.0 * (width / 32));
        } else if (use_tree) {
          const auto result = tree.walk(pick_row, emit);
          committed = result.rows;
          final_match = result.final_match;
          if (result.last != committed-1) {
            assert_kv_writable(pos_, committed);
            const auto path = tree.layout.path[result.last];
            if (paired) seq->gpu->commit_tree(seq->device, pos_, seq->lane * 16, path, committed);
            else commit_tree(path, committed);
          }
        } else {
          committed = commit_target_first(candidate, pick_row, emit);
          final_match = sampling && committed <= candidate.size && tok == candidate.ids[committed-1];
        }
        if constexpr (Batch) if (paired) seq->yield(Phase::Walked);
        const double inject = now_ms();
        commit_rows(committed);
        // Copy prefill latency is not a verify32 sample. Feed only the
        // observed prefix of the original proposal to the acceptance model.
        gate.observe_verify(candidate, copy_rows ? std::min(committed, candidate.size + 1) : committed,
                            paired || copy_rows ? 0.0 : verify_ms + sample_ms + (now_ms() - inject),
                            Batch && seq->proposed ? 0.0 : proposal_ms);
        if (!sampling) {
          // Tree rows are in score order. Mirror the GPU gather in the
          // host history, including the old anchor but not the new one.
          if (use_tree) {
            std::copy_n(res.out_ids.end() - committed - 1, committed, ids);
            ++res.greedy_tree_rounds;
          }
          if (greedy_trees && (candidate.route == DraftRoute::DFlash || committed > 2))
            greedy_policy.observe(committed);
          resident_ids_.insert(resident_ids_.end(), ids, ids + committed);
          if (mixed) {
            for (int j = 0; j < committed; ++j) append_history(ids[j]);
          }
        }
        advance_decode(committed);
        if (use_tree) {
          if (trace_path && !trace.empty()) {
            trace.back().committed = committed;
            trace.back().elapsed_ms = now_ms() - trace.back().elapsed_ms;
          }
          if (sel_trace_path && !sel_trace.empty()) {
            sel_trace.back().committed = committed;
            sel_trace.back().elapsed_ms = now_ms() - sel_trace.back().elapsed_ms;
          }
        }
        // A stop, callback or sampler boundary can end on a match, before
        // the bonus row. Preserve the existing greedy accounting.
        const int accepted = committed - 1 + int(final_match);
        res.spec_accepted += accepted;
        if (candidate.route == DraftRoute::DFlash) {
          ++res.dflash_rounds;
          res.dflash_accepted += accepted;
        }
        ++spec.rounds;
        spec.accepted_15 += accepted >= 15;
        spec.local_16_hits += candidate.has_more && accepted >= 15;
        continue;
      }
    }

    if constexpr (Batch) seq->yield(Phase::Raw);
    // Exact plain decode1 path (including unprofitable speculative steps).
    if (trace_path || sel_trace_path) flush_trace(true); // raw GEMV is a different target
    const double t_st = now_ms();
    guard_decode_growth(1);
    if (mixed) append_history(anchor);
    float* logits = nullptr;
    if (sampling || allowed) {
      if (logits_buf.size() != static_cast<size_t>(VOCAB)) logits_buf.resize(VOCAB);
      logits = logits_buf.data();
    }
    // The watchdog measures through readback and sync. The gate also counts CPU sampling.
    const double decode_start = now_ms();
    int next_tok = decode1(anchor, pos_, logits);
    const double decode_ms = now_ms() - decode_start;
    if (logits) {
      softcap_logits(logits, VOCAB);
      resident_ids_.push_back(anchor);
      if (escaping) {
        next_tok = escape_sampler->pick(logits, VOCAB, history, allowed);
        escape_steps--;
      } else {
        next_tok = sampler.pick(logits, VOCAB, history, allowed);
      }
      resident_ids_.pop_back();
    }
    check_wddm_thrash(decode_ms, 52.0);
    commit_rows(1);
    if (can_spec) gate.observe_decode(now_ms() - t_st);
    resident_ids_.push_back(anchor);
    advance_decode(1);
    tok = next_tok;
    cont = emit_one(tok, allowed != nullptr);
  }

  res.decode_ms = now_ms() - t_dec0;
  if (trace_path || sel_trace_path) flush_trace();
  if constexpr (Batch) {
    seq->stats = spec;
    if (seq->pressure_stop) return res; // Keep the committed windows exactly as fenced.
  }
  else last_spec = spec;
  // A callback can stop inside a walk. Fence only after compaction,
  // injection and advance_decode have published the committed inputs.
  if (stopped_by_client) CK_HIP(hipStreamSynchronize(stream_));
  if (draft_on && (draft_disabled || (!live_cache && !warming && !draft_writes_.retains(pos_, WIN, draft_ring)))) {
    if (shared_floor() || stopped_by_client) draft_writes_ = {pos_ + draft_ring};
    else reset();
  }
  return res;
}

std::vector<int> Engine::generate_greedy(const std::vector<int>& prompt, int max_new, GenStats* stats) {
  GenRequest req;
  req.prompt_ids = prompt;
  req.max_new = max_new;
  req.external = false;
  GenResult r = generate(req);
  if (stats) {
    stats->cached = r.cached_tokens;
    stats->prompt_tokens = r.prompt_tokens;
    stats->gen_tokens = static_cast<int>(r.out_ids.size());
    stats->spec_accepted = r.spec_accepted;
    stats->spec_rounds = last_spec.rounds;
    stats->prefill_ms = r.prefill_ms;
    stats->decode_ms = r.decode_ms;
  }
  return r.out_ids;
}

} // namespace rdna4

#ifdef RDNA4_HAS_VISION_SESSION
// Build the loaders in this translation unit so CK_HIP can unwind strict
// activation without changing the error policy in common.h or other modules.
namespace rdna4 {
namespace {
hipError_t hipMalloc(void** ptr, size_t bytes) {
  auto status = ::hipMalloc(ptr, bytes);
  if (status == hipSuccess && StrictLoad::current) {
    try {
      StrictLoad::current->allocations.insert(*ptr);
    } catch (...) {
      (void)::hipFree(*ptr);
      *ptr = nullptr;
      throw;
    }
  }
  return status;
}

hipError_t hipFree(void* ptr) {
  if (StrictLoad::current) StrictLoad::current->allocations.erase(ptr);
  return ::hipFree(ptr);
}
} // namespace
} // namespace rdna4
#include "weights.cpp"
#ifdef RDNA4_HAS_DRAFT
#include "draft.cpp"
#endif
#endif
