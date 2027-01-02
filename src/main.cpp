#include "engine.h"
#include "chat_template.h"
#include "json.h"
#include "memory_admission.h"
#include "model_registry.h"
#include "quality_gate.h"
#include "server.h"
#include "tokenizer.h"
#include "vision_session.h"

#include <windows.h>
#include <algorithm>
#include <charconv>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

// A console interrupt normally bypasses destructors on Windows. Stop accept
// and drain the workers so model teardown can flush on the owning thread.
class ConsoleStop {
  static inline std::mutex mutex_;
  static inline rdna4::HttpServer* server_ = nullptr;
  static BOOL WINAPI handle(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
    std::lock_guard lock(mutex_);
    if (!server_) return FALSE;
    server_->stop();
    return TRUE;
  }
public:
  ConsoleStop(rdna4::HttpServer& server, bool enabled) {
    if (!enabled) return;
    std::lock_guard lock(mutex_);
    if (SetConsoleCtrlHandler(handle, TRUE)) server_ = &server;
  }
  ~ConsoleStop() {
    std::lock_guard lock(mutex_);
    if (server_) SetConsoleCtrlHandler(handle, FALSE);
    server_ = nullptr;
  }
};

std::string model_path_stem(const std::string& model_path) {
  if (model_path.empty()) return {};
  auto path = std::filesystem::absolute(model_path).lexically_normal();
  if (!path.has_filename()) path = path.parent_path();
  auto id = path.stem().u8string();
  return std::string(id.begin(), id.end());
}

std::string find_tokenizer(const std::string& model_path) {
  std::filesystem::path path(model_path);
  std::string extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (extension == ".gguf") path = path.parent_path();
  return (path / "tokenizer.json").string();
}

void log_hip_cleanup_error(const char* operation, hipError_t result) {
  if (result != hipSuccess) {
    std::fprintf(stderr, "[HIP] %s during model release: %s\n", operation, hipGetErrorString(result));
  }
}

uint64_t sum_bytes(std::initializer_list<uint64_t> sizes) {
  uint64_t total = 0;
  for (uint64_t size : sizes) {
    if (size > UINT64_MAX - total) throw std::overflow_error("Memory plan exceeds uint64_t");
    total += size;
  }
  return total;
}

bool check_hip(hipError_t result, const char* operation, std::string& error) {
  if (result == hipSuccess) return true;
  error = std::string(operation) + ": " + hipGetErrorString(result);
  return false;
}

// VisionSession formats the ABI status as "Vision error <code> in phase ...".
bool invalid_image_error(const std::string& error) {
  return error.starts_with("Vision error " + std::to_string(RV_ERR_INVALID_IMAGE) + " ");
}

// Phase 0 builds have no engine-side batch adapter yet.
template<class Engine>
constexpr bool has_batch_adapter = requires(Engine& e) { e.batch_backend(); };

template<class Engine>
rdna4::BatchBackend* batch_adapter(Engine& engine) noexcept {
  if constexpr (has_batch_adapter<Engine>) return engine.batch_backend();
  return nullptr;
}

template<class Engine>
void install_batch_wakeup(Engine& engine, std::function<void()> wake) {
  if constexpr (requires { engine.set_batch_wakeup(std::move(wake)); })
    engine.set_batch_wakeup(std::move(wake));
}

class EngineSession final : public rdna4::ModelSession {
public:
  ~EngineSession() override {
    if (!engine_started_) return;
    log_hip_cleanup_error("hipDeviceSynchronize", hipDeviceSynchronize());
    vision_.reset();
    engine.shutdown();
    hipMemPool_t pool = nullptr;
    auto result = hipDeviceGetDefaultMemPool(&pool, 0);
    if (result == hipSuccess && pool) result = hipMemPoolTrimTo(pool, 0);
    log_hip_cleanup_error("trimming the default memory pool", result);
  }

  bool init(const rdna4::EngineConfig& defaults, const rdna4::ModelEntryConfig& model,
            bool need_tokenizer, std::string& error) {
    const bool load_tokenizer = need_tokenizer || model.projector;
    if (load_tokenizer) {
      double t0 = rdna4::now_ms();
      auto path = model.tokenizer_path.empty() ? find_tokenizer(model.model_path) : model.tokenizer_path;
      if (!tokenizer.load(path, &error)) {
        error = "Tokenizer load failed for " + path + ": " + error;
        return false;
      }
      static_assert(rdna4::kGlimmerVocabSize == rdna4::VOCAB);
      if (tokenizer.vocab_size() != rdna4::VOCAB ||
          tokenizer.encode("<|begin_of_text|><|end_of_text|><|eom|><|eot|><|start|><|message|>") !=
              std::vector<int>{rdna4::BOS_ID, rdna4::STOP_EOS, rdna4::STOP_EOM, rdna4::STOP_EOT,
                               rdna4::kStartToken, rdna4::kMessageToken}) {
        error = "Tokenizer vocabulary or routing tokens are incompatible with the decoder";
        return false;
      }
      std::printf("[TOK] loaded %s (%d vocab) in %.1f ms\n",
                  path.c_str(), tokenizer.vocab_size(), rdna4::now_ms() - t0);
    }

    auto config = defaults;
    config.model_dir = model.model_path;
    config.draft_path = model.draft_path;
    config.weight_delta_path = model.weight_delta_path;
    if (!model.hsaco_path.empty()) config.hsaco_path = model.hsaco_path;
    config.max_ctx = model.context_length;
    config.use_graphs = model.use_graphs;
    config.use_spec = model.use_spec;
    // All registry activations, including lazy HTTP switches, use this session's vocabulary.
    config.tokenizer = load_tokenizer ? &tokenizer : nullptr;
    std::optional<rdna4::AdmissionRequest> projector_plan;
    if (model.eager_projector()) {
      config.max_slots = 1;
      try {
        if (!probe_and_admit(model, config, projector_plan.emplace(), error)) return false;
      } catch (const std::exception& e) {
        error = "Cannot plan model activation: " + std::string(e.what());
        return false;
      }
      config.strict_memory = true;
      config.initial_kv_tokens = model.context_length;
    }
    engine_started_ = true;
    if (!engine.init(config, &error)) {
      error = "Engine init failed: " + error;
      return false;
    }
    if (model.eager_projector() && !activate_projector(*model.projector, *projector_plan, error)) return false;
    configure_on_demand_vision(model);
    std::printf("[MODEL] loaded %s (ctx=%d, draft=%s, spec=%s, spec-sample=%s)\n", model.id.c_str(), config.max_ctx,
                engine.has_draft() ? config.draft_path.c_str() : "none", config.use_spec ? "on" : "off",
                !config.use_spec || config.spec_sample == rdna4::SpecSample::Off ? "off" :
                config.spec_sample == rdna4::SpecSample::Reject ? "reject" : "wmma");
    std::fflush(stdout);
    return true;
  }

  std::vector<int> encode(const std::string& text, bool add_bos) const override {
    return tokenizer.encode(text, add_bos);
  }

  std::string decode(const std::vector<int>& ids, bool skip_special) const override {
    return tokenizer.decode(ids, skip_special);
  }

  rdna4::BatchBackend* batch_backend() noexcept override { return batch_adapter(engine); }
  void set_batch_wakeup(std::function<void()> wake) override {
    install_batch_wakeup(engine, std::move(wake));
  }

  // Reports an eager/resident projector only; on-demand models keep 2-slot
  // text batching and hot-swap while handling text-only turns.
  bool has_projector() const override { return vision_ && vision_->is_active(); }

  void configure_on_demand_vision(const rdna4::ModelEntryConfig& model) {
    on_demand_.reset();
    if (model.projector && model.projector->on_demand) {
      on_demand_.emplace(*model.projector);
      vision_model_ = model.id;
    }
  }

  std::string media_marker() const override {
    if (has_projector() && !vision_->info().default_marker.empty())
      return vision_->info().default_marker;
    if (on_demand_ && !on_demand_->media_marker().empty())
      return on_demand_->media_marker();
    return ModelSession::media_marker();
  }

  bool prepare_multimodal(const rdna4::RenderedPrompt& prompt,
                          const std::vector<rdna4::MultimodalImageInput>& images,
                          rdna4::EncodedPrompt& out, std::string& error, bool& is_client_error,
                          const rdna4::VisionReporter& report = {}) override;

  rdna4::GenResult generate(rdna4::GenRequest req) override {
    return engine.generate(req);
  }

  rdna4::Tokenizer tokenizer; // Must outlive the engine that borrows it.
  rdna4::Engine engine;

private:
  bool probe_and_admit(const rdna4::ModelEntryConfig& model, const rdna4::EngineConfig& config,
                       rdna4::AdmissionRequest& projector_plan, std::string& error) {
    using namespace rdna4;
    if (!check_hip(hipInit(0), "hipInit", error) ||
        !check_hip(hipSetDevice(0), "hipSetDevice", error)) return false;
    const auto live = query_mem_stats();
    VisionDecoder decoder;
    decoder.input_width = H;
    decoder.rope_type = RV_ROPE_NEOX;
    decoder.has_adapter_luid = live.luid_ok;
    decoder.node_mask = live.adapter_node_mask;
    std::copy_n(live.adapter_luid, decoder.adapter_luid.size(), decoder.adapter_luid.begin());
    vision_ = std::make_unique<VisionSession>();
    if (!vision_->probe(*model.projector, decoder, tokenizer, error)) return false;
    const auto& info = vision_->info();
    if (info.output_width != H) {
      error = "Projector output width must match the decoder input width " + std::to_string(H);
      return false;
    }
    if (info.required_caps) {
      error = "Unsupported projector capabilities (M-RoPE, non-causal attention or unknown flags): " +
              std::to_string(info.required_caps);
      return false;
    }
    projector_plan.model_id = model.id;
    projector_plan.device_label = info.actual_device == VisionDevice::GPU ? "gpu" : "cpu";
    projector_plan.max_ctx = model.context_length;
    projector_plan.has_draft = !model.draft_path.empty();
    projector_plan.phase_name = "projector_load";
    projector_plan.add_vram_local = info.total_peak.vram_local;
    projector_plan.add_vram_nonlocal = info.total_peak.vram_nonlocal;
    projector_plan.add_host_ram = info.total_peak.host_ram;

    AdmissionRequest pre_plan = projector_plan;
    pre_plan.phase_name = "pre_load";
    uint64_t weight_peak = 0;
    const auto weights = estimate_gguf_weights_vram_bytes(model.model_path, &weight_peak);
    // The sidecar file upper-bounds the uploaded payload (header and checksum are stripped).
    const uint64_t delta = model.weight_delta_path.empty() ? 0 : std::filesystem::file_size(model.weight_delta_path);
    const uint64_t draft = model.draft_path.empty() ? 0 : estimate_draft_vram_bytes(model.draft_path, config.max_t);
    const uint64_t kv = estimate_kv_vram_bytes(model.context_length);
    const uint64_t arena = engine.estimate_gguf_workspace(config.max_t);
    // The transient repack buffer is gone before the arena, KV, draft and projector are loaded.
    pre_plan.add_vram_local = std::max(weight_peak, sum_bytes({weights, delta, arena, kv, draft,
                                                             projector_plan.add_vram_local}));
    const uint64_t pinned = 2ull * config.max_t * H * sizeof(float) + 2 * sizeof(int) + 16 * sizeof(int);
    pre_plan.add_host_ram = sum_bytes({pinned, delta, projector_plan.add_host_ram});
    return check_memory_admission(live, pre_plan, error);
  }

  bool activate_projector(const rdna4::ProjectorConfig& projector, const rdna4::AdmissionRequest& plan,
                          std::string& error) {
    using namespace rdna4;
    if (!engine.weights().is_gguf || !engine.weights().embed.is_bf16) {
      error = "Image projection requires a compatible GGUF decoder";
      return false;
    }
    const auto pre_activate_mem = query_mem_stats();
    if (!check_post_load_residency(pre_activate_mem, plan, error) ||
        !check_memory_admission(pre_activate_mem, plan, error) || !vision_->activate(error) ||
        !check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize after projector activation", error) ||
        !check_post_load_residency(query_mem_stats(), plan, error)) return false;
    const auto& info = vision_->info();
    auto mib = [](const VisionMemoryEstimate& m) {
      return (static_cast<double>(m.vram_local) + m.host_ram) / 1048576.0;
    };
    std::printf("[VISION] loaded %s (arch=%s, device=%s, out_dim=%u, fp16=%s, weights=%.1f MiB, peak=%.1f MiB)\n",
                projector.path.c_str(), info.projector_name.c_str(), plan.device_label.c_str(),
                info.output_width, projector.vulkan_fp16 ? "on" : "off", mib(info.weights), mib(info.total_peak));
    return true;
  }

  struct Projection {
    std::vector<uint32_t> chunk_rows;
    std::shared_ptr<const rdna4::ProjectedImage> image;
    size_t bytes() const { return image->raw_bytes.size() + image->fp32.size() * sizeof(float); }
  };
  std::shared_ptr<const rdna4::ProjectedImage> project_image(
      const std::vector<uint8_t>& bytes, const std::vector<uint32_t>& indices,
      const rdna4::VisionPreparedPrompt& prepared, std::string& error);

  std::unique_ptr<rdna4::VisionSession> vision_;
  std::optional<rdna4::OnDemandVision> on_demand_;
  std::string vision_model_;
  std::list<Projection> projections_;
  size_t projection_bytes_ = 0;
  bool engine_started_ = false;
};

std::shared_ptr<const rdna4::ProjectedImage> EngineSession::project_image(
    const std::vector<uint8_t>& bytes, const std::vector<uint32_t>& indices,
    const rdna4::VisionPreparedPrompt& prepared, std::string& error) {
  using namespace rdna4;
  uint64_t digest = 14695981039346656037ull;
  for (uint8_t byte : bytes) digest = (digest ^ byte) * 1099511628211ull;
  std::vector<uint32_t> chunk_rows;
  int rows = 0;
  for (uint32_t ci : indices) {
    chunk_rows.push_back(prepared.chunks[ci].rows);
    rows += static_cast<int>(prepared.chunks[ci].rows);
  }
  for (auto it = projections_.begin(); it != projections_.end(); ++it) {
    if (it->image->digest == digest && it->chunk_rows == chunk_rows && it->image->raw_bytes == bytes) {
      projections_.splice(projections_.begin(), projections_, it);
      return projections_.front().image;
    }
  }

  // Each tile borrows the DLL's output until the next encode. Give all tiles
  // one immutable owner, so the source row uniquely identifies the tile too.
  auto image = std::make_shared<ProjectedImage>();
  image->digest = digest;
  image->raw_bytes = bytes;
  image->width = H;
  image->rows = rows;
  image->fp32.reserve(size_t(rows) * H);
  for (uint32_t ci : indices) {
    std::span<const float> values;
    if (!vision_->encode(ci, values, error)) return {};
    if (!values.data() || values.size() != size_t(prepared.chunks[ci].rows) * H ||
        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); })) {
      error = "Invalid projector output size or non-finite image embedding";
      return {};
    }
    image->fp32.insert(image->fp32.end(), values.begin(), values.end());
  }
  // Limit retained host storage independently of the model's image resolution.
  // Oversized projections still work and remain pinned by their request and KV spans.
  constexpr size_t cache_limit = 256ull << 20;
  Projection entry{std::move(chunk_rows), image};
  if (entry.bytes() <= cache_limit) {
    while (projections_.size() >= 8 || projection_bytes_ > cache_limit - entry.bytes()) {
      projection_bytes_ -= projections_.back().bytes();
      projections_.pop_back();
    }
    projections_.push_front(std::move(entry));
    projection_bytes_ += projections_.front().bytes();
  }
  return image;
}

bool EngineSession::prepare_multimodal(const rdna4::RenderedPrompt& prompt,
                                       const std::vector<rdna4::MultimodalImageInput>& images,
                                       rdna4::EncodedPrompt& out, std::string& error, bool& is_client_error,
                                       const rdna4::VisionReporter& report) {
  using namespace rdna4;
  out = {};
  error.clear();
  is_client_error = false;
  if (on_demand_) {
    if (!engine.weights().is_gguf || !engine.weights().embed.is_bf16) {
      error = "Image projection requires a compatible GGUF decoder";
      return false;
    }
    const auto start = now_ms();
    bool loaded = false;
    bool parked = false;
    const bool gpu = on_demand_->device() == VisionDevice::GPU;
    const char* device = gpu ? "gpu" : "cpu";
    VisionDecoder decoder;
    engine.restore_after_vision();
    if (gpu) {
      const auto live = query_mem_stats();
      decoder.has_adapter_luid = live.luid_ok && live.hip_luid_matched;
      decoder.node_mask = live.adapter_node_mask;
      std::copy_n(live.adapter_luid, decoder.adapter_luid.size(), decoder.adapter_luid.begin());
    }
    auto check = [&](const char* phase, std::string& why) {
      auto m = query_mem_stats();
      std::printf("[VISION] %s LOCAL=%.1f/%.1f MiB NON_LOCAL=%.2f MiB draft=%d t=%.1fms\n",
                  phase, m.vram_local_usage / 1048576., m.vram_local_budget / 1048576.,
                  m.vram_nonlocal_usage / 1048576., engine.has_draft(), now_ms() - start);
      std::fflush(stdout);
      return check_post_load_residency(m, vision_model_, device, engine.max_ctx(), why);
    };
    auto admit = [&](VisionMemoryEstimate peak, std::string& why) {
      AdmissionRequest plan;
      plan.model_id = vision_model_;
      plan.device_label = device;
      plan.max_ctx = engine.max_ctx();
      plan.has_draft = engine.has_draft();
      plan.phase_name = "image_encode";
      auto live = query_mem_stats();
      size_t park = 0;
      if (gpu) {
        // Allow for Vulkan pipelines, driver allocations and changing desktop usage.
        constexpr uint64_t margin = kVramSafetyReserveBytes + (160ull << 20);
        if (!live.dxgi_ok || live.vram_local_usage > live.vram_local_budget ||
            peak.vram_local > UINT64_MAX - margin) {
          why = "No reliable local GPU budget for vision";
          return false;
        }
        const auto free = live.vram_local_budget - live.vram_local_usage;
        if (peak.vram_local + margin > free)
          park = engine.weights().plan_offload(peak.vram_local + margin - free);
        plan.add_vram_nonlocal = peak.vram_nonlocal;
        std::printf("[VISION] available=%.1f peak=%.1f park=%.1f MiB NON_LOCAL=%.2f+%.2f MiB\n",
                    free / 1048576., peak.vram_local / 1048576., park / 1048576.,
                    live.vram_nonlocal_usage / 1048576., peak.vram_nonlocal / 1048576.);
      }
      if (peak.host_ram > UINT64_MAX - park) { why = "Vision RAM estimate overflow"; return false; }
      const auto bytes = peak.host_ram + park;
      plan.add_host_ram = bytes;
      if (live.ram_ok && (live.ram_avail_phys_bytes < kRamSafetyReserveBytes ||
                          live.ram_avail_phys_bytes - kRamSafetyReserveBytes < bytes)) {
        // The decoder only reads the embedding table on CPU after upload.
        engine.weights().embed.gguf.trim_except("token_embd.weight");
        const auto before = live.ram_avail_phys_bytes;
        live = query_mem_stats();
        std::printf("[VISION] trimmed GGUF, available RAM %.1f -> %.1f MiB\n",
                    before / 1048576., live.ram_avail_phys_bytes / 1048576.);
      }
      if (park) {
        if (!check_memory_admission(live, plan, why)) return false;
        if (report && !report({VisionProgress::Offload})) { why = "Vision request cancelled"; return false; }
        engine.park_for_vision(park);
        parked = true;
        live = query_mem_stats();
        std::printf("[VISION] parked LOCAL=%.1f MiB draft=%d t=%.1fms\n",
                    live.vram_local_usage / 1048576., engine.has_draft(), now_ms() - start);
        plan.add_host_ram = peak.host_ram;
      }
      plan.add_vram_local = peak.vram_local;
      loaded = check_memory_admission(live, plan, why);
      return loaded;
    };
    bool ok = false;
    try {
      ok = on_demand_->prepare(tokenizer, H, engine.max_ctx(), prompt, images, admit, out,
                               error, is_client_error, decoder, check, report);
      // Never let a lost client or a throwing reporter skip restoration.
      if (parked && report && !report({VisionProgress::Restore}) && ok) {
        error = "Vision request cancelled";
        ok = false;
      }
    } catch (...) {
      engine.restore_after_vision();
      throw;
    }
    // prepare owns the DLL, so all Vulkan allocations are gone before H2D.
    engine.restore_after_vision();
    if (gpu && loaded) {
      std::string why;
      if (!check("restored", why)) {
        error = why;
        is_client_error = false;
        return false;
      }
    }
    if (!ok) return false;
    if (report && !report({VisionProgress::Ready})) { error = "Vision request cancelled"; return false; }
    std::printf("[VISION] %s images=%zu cache=%s prepare=%.1fms\n", device, images.size(),
                loaded ? "miss" : "hit", now_ms() - start);
    std::fflush(stdout);
    return true;
  }
  if (!vision_) return ModelSession::prepare_multimodal(prompt, images, out, error, is_client_error);
  struct ClearRequest {
    VisionSession& session;
    ~ClearRequest() { session.clear_request(); }
  } guard{*vision_};
  auto fail = [&](const char* message, bool client = false) {
    error = message;
    is_client_error = client;
    return false;
  };
  if (images.empty() || prompt.sites.size() != images.size())
    return fail("Number of rendered image sites does not match input images", true);

  const std::string_view text = prompt.text;
  std::vector<VisionInputPart> parts;
  size_t cursor = 0;
  for (size_t i = 0; i < prompt.sites.size(); ++i) {
    const auto& site = prompt.sites[i];
    if (site.image_index != i || site.byte_begin < cursor || site.byte_end <= site.byte_begin ||
        site.byte_end > text.size()) return fail("Invalid rendered image site", true);
    if (site.byte_begin > cursor) parts.push_back(VisionInputPart::text(text.substr(cursor, site.byte_begin - cursor)));
    parts.push_back(VisionInputPart::image(images[site.image_index].bytes));
    cursor = site.byte_end;
  }
  if (cursor < text.size()) parts.push_back(VisionInputPart::text(text.substr(cursor)));

  VisionPreparedPrompt prepared;
  if (!vision_->prepare(parts, prepared, error)) {
    is_client_error = invalid_image_error(error);
    return false;
  }
  // The ABI tokenizes without implicit BOS/EOS. Reserve the same single BOS as encode(prompt, true).
  if (prepared.rows >= static_cast<uint64_t>(engine.max_ctx() - 1)) return fail("context full", true);
  struct Layout {
    std::vector<uint32_t> indices;
    std::shared_ptr<const ProjectedImage> image;
    uint32_t row0 = 0;
  };
  std::vector<Layout> layouts(images.size());
  for (uint32_t ci = 0; ci < prepared.chunks.size(); ++ci) {
    const auto& chunk = prepared.chunks[ci];
    if (chunk.flags || !chunk.rows || chunk.position_advance != chunk.rows)
      return fail("Unsupported projector chunk capabilities or position advance");
    if (chunk.kind == VisionChunk::Kind::Text) {
      if (chunk.token_ids.size() != chunk.rows ||
          !std::all_of(chunk.token_ids.begin(), chunk.token_ids.end(), [](int id) { return id >= 0 && id < VOCAB; }))
        return fail("Invalid projector text chunk or token ID");
    } else if (chunk.kind == VisionChunk::Kind::Image && chunk.image_index < layouts.size()) {
      layouts[chunk.image_index].indices.push_back(ci);
    } else {
      return fail("Invalid projector chunk kind or image index");
    }
  }
  for (const auto& layout : layouts)
    if (layout.indices.empty()) return fail("Projector omitted an input image");

  EncodedPrompt encoded;
  encoded.ids.reserve(prepared.rows + 1);
  encoded.ids.push_back(tokenizer.bos_id());
  for (const auto& chunk : prepared.chunks) {
    if (chunk.kind == VisionChunk::Kind::Text) {
      encoded.ids.insert(encoded.ids.end(), chunk.token_ids.begin(), chunk.token_ids.end());
      continue;
    }
    auto& layout = layouts[chunk.image_index];
    if (!layout.image) {
      layout.image = project_image(images[chunk.image_index].bytes, layout.indices, prepared, error);
      if (!layout.image) {
        is_client_error = invalid_image_error(error);
        return false;
      }
    }
    encoded.image_spans.push_back({static_cast<uint32_t>(encoded.ids.size()), chunk.rows, layout.row0, layout.image});
    encoded.ids.insert(encoded.ids.end(), chunk.rows, kImageRow);
    layout.row0 += chunk.rows;
  }
  out = std::move(encoded);
  return true;
}

uint64_t fnv64_ids(const std::vector<int>& v) {
  uint64_t h = 14695981039346656037ull;
  for (int x : v) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(x));
    h *= 1099511628211ull;
  }
  return h;
}

std::vector<int> plain_ids(const rdna4::Tokenizer& tok, const std::string& user_msg) {
  rdna4::json::Value req = rdna4::json::Value::object();
  rdna4::json::Value msgs = rdna4::json::Value::array();
  rdna4::json::Value m = rdna4::json::Value::object();
  m.set("role", "user");
  m.set("content", user_msg);
  msgs.push_back(std::move(m));
  req.set("messages", std::move(msgs));
  // Single-round speculative parity checks compare answer tokens directly.
  return tok.encode(rdna4::render_plain(req).append(rdna4::kUserRoute), true);
}

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::atoi(item.c_str()));
  }
  return out;
}

void write_f32_file(const std::string& path, const float* data, size_t n) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "Cannot open output file: %s\n", path.c_str());
    std::exit(1);
  }
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}

std::vector<rdna4::MultimodalImageInput> read_images(const std::vector<std::string>& paths,
                                                    const rdna4::ModelEntryConfig& model) {
  if (!model.projector) throw std::invalid_argument("selected model has no image projector configured");
  if (paths.size() > size_t(model.projector->max_images)) throw std::invalid_argument("too many --image files");
  std::vector<rdna4::MultimodalImageInput> images;
  for (const auto& path : paths) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open image: " + path);
    const auto size = static_cast<std::streamoff>(file.tellg());
    if (size <= 0 || static_cast<uint64_t>(size) > model.projector->max_image_bytes)
      throw std::invalid_argument("Image is empty or exceeds max_image_bytes: " + path);
    auto& bytes = images.emplace_back().bytes;
    bytes.resize(static_cast<size_t>(size));
    if (!file.seekg(0).read(reinterpret_cast<char*>(bytes.data()), size))
      throw std::runtime_error("Cannot read image: " + path);
  }
  return images;
}

std::filesystem::path executable_directory(const char* argv0) {
  std::wstring path(260, L'\0');
  for (;;) {
    const DWORD size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!size) return std::filesystem::path(argv0).parent_path();
    if (size < path.size()) {
      path.resize(size);
      return std::filesystem::path(path).parent_path();
    }
    path.resize(path.size() * 2);
  }
}

// Keep full-logit readbacks out of --bench. Replay the very same prefix
// and inputs across a page edge, the logical window, and the physical ring.
bool check_verify32(rdna4::Engine& engine) {
  using namespace rdna4;
  if (!engine.can_verify32()) return true;
  std::vector<int> ids(WINP + 32);
  for (int i = 0; i < int(ids.size()); ++i) ids[i] = 256 + (7919 * i) % 100000;
  std::vector<float> wide(32 * VOCAB), ref(32 * VOCAB);
  int a[32], b[32], pos = 0;
  bool ok = true;
  engine.clear_prefix_ckpt();
  engine.reset();
  for (int start : {0, PAGE_TOKENS - 7, WIN - 8, WINP - 8}) {
    if (start + 32 > engine.max_ctx()) break;
    while (pos < start) {
      const int n = std::min(engine.config().max_t, start - pos);
      engine.forward_tokens(ids.data() + pos, n, pos);
      pos += n;
    }
    engine.verify32(ids.data() + pos, pos, a, wide.data());
    for (int t : {0, 16})
      engine.verify16(ids.data() + pos + t, pos + t, b + t, ref.data() + t * VOCAB);
    int different = 0;
    float peak = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const float error = std::abs(wide[i] - ref[i]);
      if (!std::isfinite(error)) throw std::runtime_error("Nonfinite verify32 comparison");
      peak = std::max(peak, error);
      different += std::memcmp(&wide[i], &ref[i], sizeof(float)) != 0;
    }
    const bool picks = std::equal(a, a + 32, b);
    std::printf("[VERIFY32 pos=%d] picks=%s | FP32 bit differences=%d | max_abs=%.9g\n",
                pos, picks ? "MATCH" : "FAIL", different, peak);
    ok &= picks && different == 0;
    pos += 32;
  }
  engine.reset();
  return ok;
}

struct CommandLine {
  rdna4::EngineConfig cfg;
  std::string ids_str;
  std::string prompt_str;
  std::string tokenizer_path;
  std::optional<std::filesystem::path> models_config_path;
  rdna4::AppCliOverrides overrides;
  std::optional<std::string> model_id;
  std::optional<rdna4::ProjectorConfig> projector;
  std::vector<std::string> image_paths;
  std::string dump_logits_path;
  std::string needles_str = "16,80";
  int max_new = 0;
  bool bench_mode = false;
  bool bench_draft_mode = false;
  bool profile_mode = false;
  bool verify_spec_exact = false;
  bool serve_mode = false;
  rdna4::SamplerParams cli_sampler;
  std::vector<int> bench_positions = {0};
  bool quality_gate = false;
  bool gate_no_basic = false;
  bool gate_no_tools = false;

  std::optional<int> parse(int argc, char** argv);
  int run();
};

std::optional<int> CommandLine::parse(int argc, char** argv) {
  std::string exe_path = argv[0];
  size_t slash = exe_path.find_last_of("\\/");
  if (slash != std::string::npos) {
    cfg.hsaco_path = exe_path.substr(0, slash + 1) + "rdna4_kernels.hsaco";
  }
  bool explicit_model_path = false;
  bool explicit_device = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (overrides.parse_option(a, next)) continue;
    if (a == "--model-dir" || a == "--model") {
      cfg.model_dir = next();
      explicit_model_path = true;
    } else if (a == "--model-id") model_id = next();
    else if (a == "--models-config") models_config_path = next();
    else if (a == "--image") image_paths.emplace_back(next());
    else if (a == "--mmproj" || a == "--mmproj-device" || a == "--mmproj-threads" ||
             a == "--image-min-tokens" || a == "--image-max-tokens") {
      if (!projector) projector.emplace();
      std::string_view value = next();
      if (a == "--mmproj") {
        projector->path = value;
      } else if (a == "--mmproj-device") {
        if (value == "cpu") projector->device = rdna4::ProjectorDevice::CPU;
        else if (value == "gpu") projector->device = rdna4::ProjectorDevice::GPU;
        else {
          std::fprintf(stderr, "--mmproj-device must be cpu or gpu\n");
          return 1;
        }
        explicit_device = true;
      } else {
        int n = 0;
        auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
        if (ec != std::errc{} || end != value.data() + value.size() || n <= 0) {
          std::fprintf(stderr, "%s requires a positive integer\n", a.c_str());
          return 1;
        }
        if (a == "--mmproj-threads") projector->threads = n;
        else if (a == "--image-min-tokens") projector->image_min_tokens = n;
        else projector->image_max_tokens = n;
      }
    }
    else if (a == "--tokenizer") tokenizer_path = next();
    else if (a == "--hsaco") cfg.hsaco_path = next();
    else if (a == "--draft") cfg.draft_path = next();
    else if (a == "--weight-delta") {
      cfg.weight_delta_path = next();
      if (cfg.weight_delta_path.empty()) {
        std::fprintf(stderr, "--weight-delta requires a non-empty path\n");
        return 1;
      }
    }
    else if (a == "--no-spec") cfg.use_spec = false;
    else if (a == "--temperature" || a == "--top-k" || a == "--top-p" || a == "--min-p" ||
             a == "--seed" || a == "--repetition-penalty" || a == "--frequency-penalty" ||
             a == "--presence-penalty") {
      // Use the HTTP sampler's validation and seeded semantics for offline A/B runs.
      std::string key = a.substr(2);
      std::replace(key.begin(), key.end(), '-', '_');
      rdna4::json::Value value;
      if (!rdna4::json::try_parse(next(), value) || !value.is_number() ||
          (key == "top_k" && (!value.is_int() || value.as_int() < 0 || value.as_int() > INT_MAX))) {
        std::fprintf(stderr, "Invalid number for %s\n", a.c_str());
        return 1;
      }
      try {
        cli_sampler = rdna4::SamplerParams::from_json(rdna4::json::Value::object({{key, value}}), cli_sampler);
      } catch (const std::invalid_argument&) {
        std::fprintf(stderr, "Invalid value for %s\n", a.c_str());
        return 1;
      }
    }
    else if (a == "--max-ctx") cfg.max_ctx = std::atoi(next());
    else if (a == "--init-kv") cfg.initial_kv_tokens = std::atoi(next());
    else if (a == "--fp32-scales") cfg.fp32_q4_scales = true;
    else if (a == "--no-graphs") cfg.use_graphs = false;
    else if (a == "--ids") ids_str = next();
    else if (a == "--prompt") prompt_str = next();
    else if (a == "--dump-logits") dump_logits_path = next();
    else if (a == "--max-new") max_new = std::atoi(next());
    else if (a == "--bench") bench_mode = true;
    else if (a == "--bench-draft") bench_draft_mode = true;
    else if (a == "--profile") profile_mode = true;
    else if (a == "--verify-spec-exact") verify_spec_exact = true;
    else if (a == "--bench-pos") {
      bench_positions = parse_ints(next());
      if (bench_positions.empty()) bench_positions.push_back(0);
    }
    else if (a == "--quality-gate") quality_gate = true;
    else if (a == "--needles") needles_str = next();
    else if (a == "--no-basic") gate_no_basic = true;
    else if (a == "--no-tools") gate_no_tools = true;
    else if (a == "--serve") serve_mode = true;
    else if (a == "--help" || a == "-h") {
      std::printf("tj-rdna4-hip: native C++20 + HIP/gfx1201 inference server\n"
                  "Options:\n"
                  "  --model PATH          (also --model-dir, default %s)\n"
                  "  --model-id NAME       (exact single-model ID, defaults to model path stem)\n"
                  "  --models-config PATH  (JSON models, server, kv_cache and sampling defaults)\n"
                  "    Otherwise loads models.config.json beside the executable unless a single\n"
                  "    model, model ID or projector is specified. Explicit flags override JSON.\n"
                  "  --mmproj PATH         (single-model image projector)\n"
                  "  --mmproj-device cpu|gpu (required with --mmproj)\n"
                  "  --mmproj-threads N    (projector threads, default 4)\n"
                  "  --image-min-tokens N  (minimum projected rows per image)\n"
                  "  --image-max-tokens N  (maximum projected rows per image)\n"
                  "  --image PATH          (repeatable, images in order before --prompt TEXT)\n"
                  "  --serve               (start OpenAI-compatible HTTP server)\n"
                  "  --host HOST --port N  (default 127.0.0.1, port 8090, range 1-65535)\n"
                  "  HTTP defaults: --default-temp T --default-top-p P --default-min-p P\n"
                  "                 --default-top-k K --default-rep-penalty R\n"
                  "    Per-model sampling_defaults and request fields take precedence.\n"
                  "  --default-reasoning-effort low|medium|high|xhigh (default high)\n"
                  "  --max-slots 1|2       (concurrent generation slots, default 1)\n"
                  "  --lazy-load           (with --serve, load on first request)\n"
                  "  --hsaco PATH          (default rdna4_kernels.hsaco next to exe)\n"
                  "  --weight-delta FILE   (optional Glimmer GGUF projection or residual sidecar)\n"
                  "  --max-ctx N           (default %d)\n"
                  "  --init-kv N           (default 16384)\n"
                  "  --context-cache-mib N (inactive chat cache in host RAM, default 2304, 0 disables)\n"
                  "  --kv-cache-dir PATH   (persistent GGUF text prefixes, \"\" disables)\n"
                  "  --kv-cache-mib N      (shared disk budget, default 8192, 0 disables)\n"
                  "  --fp32-scales         (store ternary/q4 scales in FP32 instead of FP16)\n"
                  "  --ids id0,id1,...     (token IDs for forward/generate)\n"
                  "  --prompt TEXT         (plain chat user prompt using native C++ tokenizer/template)\n"
                  "  --dump-logits FILE    (write raw fp32 logits [202048] after prompt)\n"
                  "  --max-new N           (generate up to N tokens)\n"
                  "  --no-spec             (disable all speculation)\n"
                  "  --spec-sample=wmma|reject|off (sampled verification, default wmma)\n"
                  "  --prompt/--ids sampling: --temperature T --top-k K --top-p P --min-p P --seed N\n"
                  "                           --repetition-penalty R --frequency-penalty F --presence-penalty P\n"
                  "  --quality-gate        (run math/code/tools/needle quality gates)\n"
                  "  --needles 16,80,160,256 (needle depths in K tokens; empty for none)\n"
                  "  --bench               (run raw prefill/decode bench)\n"
                  "  --bench-pos N[,N...]  (advance KV to N before bench; comma list reuses one process)\n",
                  cfg.model_dir.c_str(), cfg.max_ctx);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 1;
    }
  }

  if (models_config_path && (explicit_model_path || model_id)) {
    std::fprintf(stderr, "Use either --models-config or --model/--model-id\n");
    return 1;
  }
  if (models_config_path && projector) {
    std::fprintf(stderr, "Use either --models-config or single-model --mmproj options\n");
    return 1;
  }
  if (projector && projector->path.empty()) {
    std::fprintf(stderr, "Projector options require --mmproj PATH\n");
    return 1;
  }
  if (projector && !explicit_device) {
    std::fprintf(stderr, "--mmproj requires --mmproj-device cpu|gpu\n");
    return 1;
  }
  if (!image_paths.empty() && prompt_str.empty()) {
    std::fprintf(stderr, "--image requires --prompt TEXT\n");
    return 1;
  }
  if (!models_config_path && !explicit_model_path && !model_id && !projector) {
    models_config_path = rdna4::discover_models_config(executable_directory(argv[0]));
    if (models_config_path) {
      const auto path = models_config_path->u8string();
      std::fprintf(stderr, "[CONFIG] auto-discovered %s\n", std::string(path.begin(), path.end()).c_str());
    }
  }
  return std::nullopt;
}

int CommandLine::run() {
  std::vector<rdna4::MultimodalImageInput> images;
  const bool need_tokenizer = serve_mode || quality_gate || !prompt_str.empty() || verify_spec_exact;
  const bool has_diagnostics = quality_gate || !prompt_str.empty() || !ids_str.empty() ||
                               profile_mode || bench_draft_mode || verify_spec_exact;
  int rc = 0;
  rdna4::ModelEntryConfig defaults;
  defaults.tokenizer_path = std::move(tokenizer_path);
  defaults.draft_path = cfg.draft_path;
  defaults.weight_delta_path = cfg.weight_delta_path;
  defaults.context_length = cfg.max_ctx;
  defaults.use_spec = cfg.use_spec;
  defaults.use_graphs = cfg.use_graphs;
  defaults.projector = projector;
  if (!models_config_path) {
    defaults.id = model_id ? *model_id : model_path_stem(cfg.model_dir);
    defaults.model_path = cfg.model_dir;
  }
  auto app = models_config_path ? rdna4::load_app_config(*models_config_path, defaults, overrides)
                                : rdna4::resolve_app_config(defaults, overrides);
  // On Windows the HIP resource cache otherwise retains hipFree'd VRAM,
  // making it unavailable to Vulkan. Only set when on-demand GPU vision can
  // actually run in this process, and respect any explicit user override.
  const auto has_on_demand_gpu = [](const rdna4::ModelEntryConfig& model) {
    return model.projector && model.projector->on_demand &&
           model.projector->device == rdna4::ProjectorDevice::GPU;
  };
  bool needs_vk_cache_disable = false;
  if (serve_mode) {
    for (const auto& model : app.registry.models()) {
      if (has_on_demand_gpu(model)) {
        needs_vk_cache_disable = true;
        break;
      }
    }
  } else if (!image_paths.empty()) {
    needs_vk_cache_disable = has_on_demand_gpu(app.registry.default_model());
  }
  if (needs_vk_cache_disable) {
    char* existing_cache_env = nullptr;
    size_t existing_cache_len = 0;
    const bool has_cache_env =
        (_dupenv_s(&existing_cache_env, &existing_cache_len, "GPU_RESOURCE_CACHE_SIZE") == 0 &&
         existing_cache_env != nullptr);
    std::free(existing_cache_env);
    if (!has_cache_env) {
      if (_putenv_s("GPU_RESOURCE_CACHE_SIZE", "0"))
        throw std::runtime_error("Cannot disable HIP resource cache for GPU vision");
      std::printf("[VISION] set GPU_RESOURCE_CACHE_SIZE=0 for on-demand GPU projector\n");
    }
  }
  // If this build has no batch runtime at all, even --max-slots 2 takes
  // the original path without starting an owner thread or allocating channels.
  const int slots = has_batch_adapter<rdna4::Engine> ? app.server.max_slots : 1;
  cfg.max_slots = serve_mode ? slots : 1;
  cfg.kv_cache_dir = app.kv_cache.directory.string();
  cfg.kv_cache_mib = app.kv_cache.max_mib;
  cfg.context_cache_mib = app.kv_cache.context_cache_mib;
  cfg.spec_sample = app.sampling.spec_sample;
  const auto& default_reasoning_effort = app.sampling.reasoning_effort;

  auto run_diagnostics = [&](EngineSession& session) {
    auto& eng = session.engine;
    const auto& tok = session.tokenizer;
    const auto& config = eng.config();

    if (quality_gate) {
      std::vector<int> depths_k = parse_ints(needles_str);
      std::vector<int> depths;
      for (int dk : depths_k) if (dk > 0) depths.push_back(dk * 1024);
      auto qr = rdna4::run_quality_gate(eng, tok, depths, !gate_no_tools, !gate_no_basic);
      if (!qr.all_passed) rc = 2;
    }

    if (!prompt_str.empty()) {
      rdna4::json::Value req = rdna4::json::Value::object();
      rdna4::json::Value msgs = rdna4::json::Value::array();
      rdna4::json::Value m = rdna4::json::Value::object();
      m.set("role", "user");
      if (images.empty()) {
        m.set("content", prompt_str);
      } else {
        // The renderer needs only the ordered sites. Supply file bytes directly to the projector.
        auto content = rdna4::json::Value::array();
        for (size_t i = 0; i < images.size(); ++i)
          content.push_back(rdna4::json::Value::object({{"type", "image"}}));
        content.push_back(rdna4::json::Value::object({{"type", "text"}, {"text", prompt_str}}));
        m.set("content", std::move(content));
      }
      msgs.push_back(std::move(m));
      req.set("messages", std::move(msgs));
      req.set("reasoning_effort", default_reasoning_effort);
      rdna4::EncodedPrompt encoded;
      if (images.empty()) {
        encoded.ids = tok.encode(rdna4::render_plain(req), true);
      } else {
        auto rendered = rdna4::render_plain_multimodal(req, session.media_marker());
        std::string error;
        bool client_error = false;
        if (!session.prepare_multimodal(rendered, images, encoded, error, client_error))
          throw std::runtime_error(error);
      }
      const auto turn = rdna4::generate_chat(session, std::move(encoded), req, config.max_ctx,
                                             max_new > 0 ? max_new : 128, cli_sampler);
      rdna4::Engine::GenStats st;
      st.cached = static_cast<int>(turn.usage.get_int("muse_cached"));
      st.prompt_tokens = static_cast<int>(turn.usage.get_int("prompt_tokens"));
      st.gen_tokens = static_cast<int>(turn.usage.get_int("completion_tokens"));
      st.prefill_ms = turn.usage.get_double("muse_prefill_ms");
      st.decode_ms = turn.usage.get_double("muse_decode_ms");
      if (cli_sampler.active())
        std::printf("[SAMPLED] accepted=%d\n", int(turn.usage.get_int("muse_speculative")));
      std::printf("[GEN] prompt=%d gen=%d prefill=%.1fms (%.0f tok/s) decode=%.1fms (%.2f tok/s)\n",
                  st.prompt_tokens, st.gen_tokens, st.prefill_ms, st.prefill_tps(), st.decode_ms, st.decode_tps());
      std::printf("OUT_TEXT:\n%s\n", turn.content.c_str());
    }

    if (!ids_str.empty()) {
      std::vector<int> ids = parse_ints(ids_str);
      if (!dump_logits_path.empty()) {
        double t0 = rdna4::now_ms();
        int pos = 0, last_T = 1;
        for (int s = 0; s < (int)ids.size(); s += config.max_t) {
          int seg = std::min(config.max_t, (int)ids.size() - s);
          eng.forward_tokens(ids.data() + s, seg, pos);
          pos += seg;
          last_T = seg;
        }
        std::vector<float> logits(rdna4::VOCAB);
        eng.compute_logits_last(last_T, logits.data(), true);
        int top = 0;
        for (int i = 1; i < rdna4::VOCAB; i++) if (logits[i] > logits[top]) top = i;
        write_f32_file(dump_logits_path, logits.data(), rdna4::VOCAB);
        std::printf("[DUMP] prompt=%zu tokens, time=%.1fms, top=%d (%.4f), saved=%s\n",
                    ids.size(), rdna4::now_ms() - t0, top, logits[top], dump_logits_path.c_str());
      }
      if (max_new > 0) {
        rdna4::GenRequest request;
        request.prompt_ids = std::move(ids);
        request.max_new = max_new;
        request.sampler = cli_sampler;
        request.external = false;
        const auto result = eng.generate(request);
        const auto& out = result.out_ids;
        rdna4::Engine::GenStats st;
        st.prompt_tokens = result.prompt_tokens;
        st.cached = result.cached_tokens;
        st.gen_tokens = int(out.size());
        st.prefill_ms = result.prefill_ms;
        st.decode_ms = result.decode_ms;
        if (cli_sampler.active()) std::printf("[SAMPLED] accepted=%d\n", result.spec_accepted);
        std::printf("[GEN] prompt=%d gen=%d prefill=%.1fms (%.0f tok/s) decode=%.1fms (%.2f tok/s)\n",
                    st.prompt_tokens, st.gen_tokens, st.prefill_ms, st.prefill_tps(), st.decode_ms, st.decode_tps());
        std::printf("OUT_IDS:");
        for (size_t i = 0; i < out.size(); i++) std::printf("%s%d", i ? "," : "", out[i]);
        std::printf("\n");
      }
    }

    if (profile_mode) {
      for (int bp : bench_positions) eng.profile_at(bp);
    }

    if (bench_draft_mode) {
      for (int bp : bench_positions) eng.bench_draft(bp);
    }

    if (verify_spec_exact) {
      if (!check_verify32(eng)) rc = 3;
      const bool use_spec = config.use_spec;
      struct Case { const char* name; const char* prompt; int max_n; };
      static const Case CASES[] = {
        {"math",  "What is 2+2? Answer with just the number.", 32},
        {"math2", "A store has 17 boxes. Each box holds 12 apples. It sells 49 apples. How many apples remain? Show the answer number clearly.", 128},
        {"code",  "Write a complete Python implementation of merge_sort(arr) with docstrings, type hints, and a brief unit test.", 256},
        {"prose", "Explain clearly how paged KV caches prevent VRAM fragmentation during long-context LLM inference in three concise paragraphs.", 256},
        {"edit",  "Copy the following Python class verbatim, changing only timeout=30 to timeout=60:\n\nclass HttpClient:\n    def __init__(self, base_url: str, timeout: int = 30, retries: int = 3):\n        self.base_url = base_url.rstrip('/')\n        self.timeout = timeout\n        self.retries = retries\n\n    def build_url(self, path: str) -> str:\n        return f\"{self.base_url}/{path.lstrip('/')}\"\n\n    def headers(self) -> dict:\n        return {\"Accept\": \"application/json\", \"User-Agent\": \"rdna4-client/1.0\"}\n", 220},
      };
      int exact_all = 0, n_cases = 5;
      for (const auto& cs : CASES) {
        auto ids = plain_ids(tok, cs.prompt);
        eng.clear_prefix_ckpt(); eng.reset(); eng.set_use_spec(false);
        rdna4::GenRequest r0; r0.prompt_ids = ids; r0.max_new = cs.max_n; r0.external = false;
        auto o0 = eng.generate(r0);
        eng.clear_prefix_ckpt(); eng.reset(); eng.set_use_spec(true);
        rdna4::GenRequest r1; r1.prompt_ids = ids; r1.max_new = cs.max_n; r1.external = false;
        auto o1 = eng.generate(r1);
        uint64_t h0 = fnv64_ids(o0.out_ids), h1 = fnv64_ids(o1.out_ids);
        bool eq = (o0.out_ids == o1.out_ids);
        if (eq) exact_all++;
        double tps0 = o0.decode_ms > 0 ? std::max(0, (int)o0.out_ids.size() - 1) * 1000.0 / o0.decode_ms : 0.0;
        double tps1 = o1.decode_ms > 0 ? std::max(0, (int)o1.out_ids.size() - 1) * 1000.0 / o1.decode_ms : 0.0;
        std::printf("[SPEC-EXACT %-5s] match=%s | tok=%zu/%zu | fnv=%016llx/%016llx | acc=%d | plain=%.1f spec=%.1f tok/s (%.2fx)\n",
                    cs.name, eq ? "EXACT" : "DIFF ", o0.out_ids.size(), o1.out_ids.size(),
                    (unsigned long long)h0, (unsigned long long)h1, o1.spec_accepted,
                    tps0, tps1, tps0 > 0 ? tps1 / tps0 : 0.0);
        if (!eq) {
          size_t lim = std::min(o0.out_ids.size(), o1.out_ids.size());
          size_t d = 0; while (d < lim && o0.out_ids[d] == o1.out_ids[d]) d++;
          std::printf("  first diff @%zu: plain=%d (%s) vs spec=%d (%s)\n", d,
                      d < o0.out_ids.size() ? o0.out_ids[d] : -1,
                      d < o0.out_ids.size() ? tok.decode({o0.out_ids[d]}, false).c_str() : "",
                      d < o1.out_ids.size() ? o1.out_ids[d] : -1,
                      d < o1.out_ids.size() ? tok.decode({o1.out_ids[d]}, false).c_str() : "");
        }
        std::fflush(stdout);
      }
      eng.set_use_spec(use_spec);
      std::printf("[SPEC-EXACT SUMMARY] %d/%d EXACT MATCH\n", exact_all, n_cases);
      if (exact_all != n_cases) rc = 3;
    }
  };

  auto run_benchmark = [&](EngineSession& session) {
    auto& eng = session.engine;
    const auto& config = eng.config();
    std::vector<int> dummy(config.max_t, 954);
    for (int target_pos : bench_positions) {
      eng.prepare_bench_prefix(target_pos, false);
      int pos = eng.pos();
      rdna4::print_mem_stats("bench-at-pos");
      // Prefill T=256 (graphed)
      eng.forward_tokens(dummy.data(), 256, pos);
      CK_HIP(hipStreamSynchronize(eng.stream()));
      double t0 = rdna4::now_ms();
      int npre = 5;
      for (int i = 0; i < npre; i++) eng.forward_tokens(dummy.data(), 256, pos);
      CK_HIP(hipStreamSynchronize(eng.stream()));
      double pre_ms = (rdna4::now_ms() - t0) / npre;
      // Verify T=16 (graphed, lossless FP16-WMMA)
      int picks[32];
      eng.verify16(dummy.data(), pos, picks);
      t0 = rdna4::now_ms();
      int nver = 8;
      for (int i = 0; i < nver; i++) eng.verify16(dummy.data(), pos, picks);
      double ver_ms = (rdna4::now_ms() - t0) / nver;
      std::string wide;
      if (eng.can_verify32()) {
        eng.verify32(dummy.data(), pos, picks);
        rdna4::print_mem_stats("bench-after-verify32-capture");
        t0 = rdna4::now_ms();
        for (int i = 0; i < nver; ++i) eng.verify32(dummy.data(), pos, picks);
        char timing[48];
        std::snprintf(timing, sizeof(timing), " | verify32=%.2fms", (rdna4::now_ms() - t0) / nver);
        wide = timing;
      }
      // Decode T=1 (graphed)
      eng.decode1(954, pos);
      t0 = rdna4::now_ms();
      int ndec = 10;
      for (int i = 0; i < ndec; i++) eng.decode1(954, pos);
      double dec_ms = (rdna4::now_ms() - t0) / ndec;
      std::printf("[BENCH pos=%6d] prefill256=%.2fms (%.0f tok/s) | verify16=%.2fms%s | decode1=%.2fms (%.2f tok/s)\n",
                  pos, pre_ms, 256000.0 / pre_ms, ver_ms, wide.c_str(), dec_ms, 1000.0 / dec_ms);
      std::fflush(stdout);
    }
  };

  auto& registry = app.registry;
  std::unordered_set<std::string> patched_bases;
  if (serve_mode) for (const auto& m : registry.models())
    if (!m.weight_delta_path.empty()) patched_bases.insert(m.model_path);
  if (!image_paths.empty()) images = read_images(image_paths, registry.default_model());
  rdna4::ModelManager manager(
      std::move(registry),
      [&](const rdna4::ModelEntryConfig& model, std::string& error) -> std::unique_ptr<rdna4::ModelSession> {
        auto session = std::make_unique<EngineSession>();
        auto config = cfg;
        config.hash_base_for_patches = patched_bases.contains(model.model_path);
        if (!session->init(config, model, need_tokenizer, error)) return nullptr;
        return session;
      },
      [&](rdna4::ModelSession& session, const rdna4::ModelEntryConfig& from,
          const rdna4::ModelEntryConfig& to, std::string& error) -> rdna4::ModelManager::HotSwapStatus {
        auto& eng_session = static_cast<EngineSession&>(session);
        if (from.model_path != to.model_path || from.tokenizer_path != to.tokenizer_path ||
            from.draft_path != to.draft_path || from.hsaco_path != to.hsaco_path ||
            from.context_length != to.context_length || from.use_graphs != to.use_graphs ||
            from.eager_projector() || to.eager_projector() || eng_session.has_projector() ||
            !eng_session.engine.weights().is_gguf) {
          return rdna4::ModelManager::HotSwapStatus::Incompatible;
        }
        if (!eng_session.engine.swap_weight_delta(to.weight_delta_path, to.use_spec, &error)) {
          return rdna4::ModelManager::HotSwapStatus::Failed;
        }
        eng_session.configure_on_demand_vision(to);
        std::printf("[MODEL] hot-swapped %s -> %s (ctx=%d, spec=%s)\n",
                    from.id.c_str(), to.id.c_str(), to.context_length, to.use_spec ? "on" : "off");
        std::fflush(stdout);
        return rdna4::ModelManager::HotSwapStatus::Swapped;
      });

  std::string err;
  auto with_default = [&](const auto& action) {
    return manager.with_model(manager.default_model_id(), [&](rdna4::ModelSession& session) {
      action(static_cast<EngineSession&>(session));
    }, err);
  };
  if (!serve_mode || has_diagnostics) {
    if (!with_default(run_diagnostics)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
  } else if (slots == 1 && !app.server.lazy_load && !manager.preload(err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }

  if (serve_mode) {
    auto callbacks = manager.server_callbacks();
    callbacks.active_vision_projectors = rdna4::active_vision_projectors;
    callbacks.max_slots = slots;
    if (callbacks.max_slots == 2 && !app.server.lazy_load) callbacks.preload_model = manager.default_model_id();
    callbacks.default_reasoning_effort = default_reasoning_effort;
    if (slots != app.server.max_slots)
      std::fprintf(stderr, "[SERVE] Batch runtime unavailable in this build. Using one slot.\n");
    std::printf("[SERVE] listening on http://%s:%d (models=%zu, default=%s)\n",
                app.server.host.c_str(), app.server.port, callbacks.models.size(), manager.default_model_id().c_str());
    std::fflush(stdout);
    rdna4::HttpServer server(std::move(callbacks));
    ConsoleStop console_stop(server, slots == 2 || (!cfg.kv_cache_dir.empty() && cfg.kv_cache_mib > 0));
    if (!server.serve(app.server.host, app.server.port, &err)) {
      std::fprintf(stderr, "Server error: %s\n", err.c_str());
      rc = 1;
    }
  }

  if (bench_mode && !with_default(run_benchmark)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  return rc;
}

} // namespace

int main(int argc, char** argv) {
  try {
    CommandLine options;
    if (auto result = options.parse(argc, argv)) return *result;
    return options.run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
