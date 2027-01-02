#include <atomic>
#include "vision_session.h"
#include "tokenizer.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <system_error>

namespace rdna4 {
namespace {

std::wstring library_path() {
  std::wstring path(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  if (!n || n >= path.size()) throw std::runtime_error("Cannot resolve executable path");
  path.resize(n);
  auto sep = path.find_last_of(L"\\/");
  if (sep == std::wstring::npos) throw std::runtime_error("Expected absolute executable path");
  path.resize(sep + 1);
  return path + L"vision\\rdna4_vision.dll";
}

VisionMemoryEstimate memory(const rv_memory& v) {
  return {v.vram_local, v.vram_nonlocal, v.host_ram};
}

bool failure(std::string& error, const rv_error& e) {
  error = "Vision error " + std::to_string(e.code) + " in phase " + std::to_string(e.phase) +
          " (" + std::string(e.message, strnlen(e.message, sizeof(e.message))) + ")";
  if (e.required_bytes) {
    error += " required_bytes=" + std::to_string(e.required_bytes) +
             " available_bytes=" + std::to_string(e.available_bytes);
  }
  return false;
}

int32_t __cdecl tokenize(void* user, rv_bytes text, uint32_t flags, int32_t* dst,
                         uint32_t capacity, uint32_t* count) noexcept {
  try {
    if (!count || flags != RV_PARSE_SPECIAL) return RV_ERR_TOKENIZER;
    auto& tokenizer = *static_cast<const Tokenizer*>(user);
    auto ids = tokenizer.encode(std::string(reinterpret_cast<const char*>(text.data), text.size), false);
    if (ids.size() > UINT32_MAX || (dst && ids.size() > capacity)) return RV_ERR_TOKENIZER;
    *count = static_cast<uint32_t>(ids.size());
    if (dst) std::copy(ids.begin(), ids.end(), dst);
    return RV_OK;
  } catch (...) {
    return RV_ERR_TOKENIZER;
  }
}

int32_t __cdecl lookup(void* user, rv_bytes piece) noexcept {
  try {
    auto& tokenizer = *static_cast<const Tokenizer*>(user);
    std::string_view value(reinterpret_cast<const char*>(piece.data), piece.size);
    // mtmd compares decoded pieces, including special tokens and real newlines.
    for (int i = 0; i < tokenizer.vocab_size(); ++i) {
      if (tokenizer.decode_token(i, false) == value) return i;
    }
    return -1;
  } catch (...) {
    return -2;
  }
}

} // namespace

static std::atomic<unsigned> active_projectors{0};
unsigned active_vision_projectors() noexcept { return active_projectors.load(std::memory_order_relaxed); }

struct VisionSession::State {
  HMODULE module = nullptr;
  const rv_api_v1* api = nullptr;
  rv_context* context = nullptr;
  VisionProbeInfo info;
  bool active = false;

  ~State() {
    if (context) api->destroy(context);
    if (module) FreeLibrary(module);
    if (active) active_projectors.fetch_sub(1, std::memory_order_relaxed);
  }
};

VisionSession::VisionSession() = default;
VisionSession::~VisionSession() = default;
VisionSession::VisionSession(VisionSession&&) noexcept = default;
VisionSession& VisionSession::operator=(VisionSession&&) noexcept = default;

bool VisionSession::probe(const ProjectorConfig& config, const VisionDecoder& decoder,
                          const Tokenizer& tokenizer, std::string& error) {
  error.clear();
  if (config.path.empty() || config.path.find('\0') != std::string::npos) {
    error = "Expected a nonempty projector path";
    return false;
  }
  if ((config.device != VisionDevice::CPU && config.device != VisionDevice::GPU) ||
      config.threads <= 0 || config.max_images <= 0) {
    error = "Invalid projector device, thread count or image limit";
    return false;
  }
  try {
    auto s = std::make_unique<State>();
    s->module = LoadLibraryExW(library_path().c_str(), nullptr,
                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!s->module) {
      const auto code = GetLastError();
      throw std::system_error(code, std::system_category(), "Cannot load vision\\rdna4_vision.dll");
    }
    auto get_api = reinterpret_cast<rv_get_api_fn>(GetProcAddress(s->module, "rdna4_vision_get_api"));
    s->api = get_api ? get_api(RV_ABI_VERSION, sizeof(rv_api_v1)) : nullptr;
    const auto* api = s->api;
    if (!api || api->abi_version != RV_ABI_VERSION || api->struct_size != sizeof(rv_api_v1) ||
        !api->probe || !api->activate || !api->prepare || !api->encode ||
        !api->clear_request || !api->destroy) {
      throw std::runtime_error("Incompatible rdna4_vision.dll ABI");
    }
    rv_config c{};
    c.struct_size = sizeof(c);
    c.device = config.device == VisionDevice::GPU ? RV_DEVICE_GPU : RV_DEVICE_CPU;
    c.path_utf8 = config.path.c_str();
    c.image_min_tokens = config.image_min_tokens;
    c.image_max_tokens = config.image_max_tokens;
    c.threads = config.threads;
    c.max_images = config.max_images;
    c.max_image_pixels = config.max_image_pixels;
    c.max_image_bytes = config.max_image_bytes;
    c.input_width = decoder.input_width;
    c.vocabulary_size = static_cast<uint32_t>(tokenizer.vocab_size());
    c.rope_type = decoder.rope_type;
    c.decoder_caps = decoder.decoder_caps | (config.vulkan_fp16 ? RV_CAP_VK_ALLOW_F16 : 0u);
    std::copy(decoder.adapter_luid.begin(), decoder.adapter_luid.end(), c.adapter_luid);
    c.has_adapter_luid = decoder.has_adapter_luid;
    c.node_mask = decoder.node_mask;
    c.user = const_cast<Tokenizer*>(&tokenizer);
    c.tokenize_cb = tokenize;
    c.lookup_cb = lookup;
    rv_info info{};
    rv_error e{};
    if (api->probe(&c, &s->context, &info, &e)) return failure(error, e);
    if (!s->context || info.actual_device != c.device || info.output_width != c.input_width ||
        info.projector_name[sizeof(info.projector_name)-1] || info.default_marker[sizeof(info.default_marker)-1]) {
      throw std::runtime_error("Invalid projector probe result");
    }
    s->info = {info.output_width, info.required_caps, config.device,
               info.projector_name, info.default_marker, memory(info.weights),
               memory(info.compute_peak), memory(info.total_peak)};
    state_ = std::move(s);
    return true;
  } catch (const std::exception& e) {
    error = e.what();
    return false;
  }
}

bool VisionSession::activate(std::string& error) {
  error.clear();
  if (!state_) {
    error = "Probe the projector before activation";
    return false;
  }
  if (state_->active) return true;
  rv_error e{};
  if (state_->api->activate(state_->context, &e)) return failure(error, e);
  state_->active = true;
  active_projectors.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool VisionSession::prepare(std::span<const VisionInputPart> parts, VisionPreparedPrompt& out,
                            std::string& error) {
  error.clear();
  out = {};
  clear_request();
  if (!is_active() || parts.size() > UINT32_MAX) {
    error = !is_active() ? "Projector is inactive" : "Too many input parts";
    return false;
  }
  try {
    std::vector<rv_part> raw;
    raw.reserve(parts.size());
    for (const auto& p : parts) {
      raw.push_back({static_cast<uint32_t>(p.kind), {p.bytes.data(), p.bytes.size()}});
    }
    const rv_chunk* chunks = nullptr;
    uint32_t count = 0;
    rv_error e{};
    if (state_->api->prepare(state_->context, raw.data(), static_cast<uint32_t>(raw.size()),
                             &chunks, &count, &e)) return failure(error, e);
    out.chunks.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& c = chunks[i];
      VisionChunk chunk{static_cast<VisionChunk::Kind>(c.kind), c.flags, c.rows,
                        c.position_advance, c.image_index, {}};
      if (c.token_count) chunk.token_ids.assign(c.token_ids, c.token_ids + c.token_count);
      out.chunks.push_back(std::move(chunk));
      out.rows += c.rows;
      out.position_advance += c.position_advance;
    }
    return true;
  } catch (const std::exception& e) {
    clear_request();
    out = {};
    error = e.what();
    return false;
  }
}

bool VisionSession::encode(uint32_t chunk_index, std::span<const float>& out, std::string& error) {
  error.clear();
  out = {};
  if (!is_active()) {
    error = "Projector is inactive";
    return false;
  }
  const float* data = nullptr;
  uint64_t count = 0;
  rv_error e{};
  if (state_->api->encode(state_->context, chunk_index, &data, &count, &e)) return failure(error, e);
  out = {data, count};
  return true;
}

void VisionSession::clear_request() noexcept {
  if (state_) state_->api->clear_request(state_->context);
}

const VisionProbeInfo& VisionSession::info() const noexcept {
  static const VisionProbeInfo empty;
  return state_ ? state_->info : empty;
}

bool VisionSession::is_active() const noexcept { return state_ && state_->active; }

bool OnDemandVision::prepare(const Tokenizer& tokenizer, int width, int context, const RenderedPrompt& prompt,
                             const std::vector<MultimodalImageInput>& images, const Admit& admit,
                             EncodedPrompt& out, std::string& error, bool& client_error,
                             VisionDecoder decoder, const Check& check, const VisionReporter& report) {
  out = {};
  error.clear();
  client_error = false;
  auto fail = [&](const char* why, bool client = false) {
    error = why;
    client_error = client;
    return false;
  };
  const bool gpu = config_.device == VisionDevice::GPU;
  if (config_.image_max_tokens <= 0 || width <= 0 || (gpu && (!decoder.has_adapter_luid || !check)))
    return fail("Invalid on-demand projector or missing GPU identity");
  if (images.empty() || images.size() != prompt.sites.size() || images.size() > size_t(config_.max_images))
    return fail("Invalid image count", true);
  if (context <= 0 || images.size() >= size_t(context)) return fail("context full", true);

  // Keys borrow the request's byte buffers, including embedded NULs. Equality
  // checks the entire payload. Each distinct cold image is admitted and encoded
  // once, but every occurrence still contributes its own rows to the prompt.
  auto key = [](const std::vector<uint8_t>& bytes) {
    return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  };
  std::map<std::string_view, std::shared_ptr<const Entry>> parts;
  for (const auto& input : images) {
    if (input.bytes.empty() || input.bytes.size() > config_.max_image_bytes)
      return fail("Invalid image size", true);
    parts.try_emplace(key(input.bytes));
  }
  std::erase_if(live_, [](const auto& entry) { return entry.expired(); });
  for (const auto& weak : live_) {
    if (auto entry = weak.lock(); entry && entry->image.width == width) {
      auto it = parts.find(key(entry->image.raw_bytes));
      if (it != parts.end()) it->second = std::move(entry);
    }
  }

  VisionSession session;
  EncodedPrompt result;
  result.ids.push_back(tokenizer.bos_id());
  auto append_text = [&](std::string_view text) {
    if (text.empty()) return;
    auto ids = tokenizer.encode(std::string(text), false);
    result.ids.insert(result.ids.end(), ids.begin(), ids.end());
  };
  size_t cursor = 0;
  const std::string_view text = prompt.text;
  for (size_t i = 0; i < images.size(); ++i) {
    const auto& site = prompt.sites[i];
    if (site.image_index != i || site.byte_begin < cursor || site.byte_end <= site.byte_begin ||
        site.byte_end > text.size()) return fail("Invalid rendered image site", true);
    append_text(text.substr(cursor, site.byte_begin - cursor));
    cursor = site.byte_end;
    const auto& raw = images[i].bytes;
    auto& part = parts.at(key(raw));
    if (!part) {
      if (!session.is_active()) {
        decoder.input_width = width;
        decoder.rope_type = RV_ROPE_NEOX;
        auto single = config_;
        single.max_images = 1; // clear_request() releases DLL buffers after each unique image.
        if (!session.probe(single, decoder, tokenizer, error)) return false;
        const auto& info = session.info();
        if (info.output_width != uint32_t(width))
          return fail("Projector output width must match the decoder input width");
        if (info.required_caps)
          return fail("Unsupported projector capabilities (M-RoPE, non-causal attention or unknown flags)");
        if (info.actual_device != config_.device || bool(info.total_peak.vram_local) != gpu ||
            (!gpu && info.total_peak.vram_nonlocal))
          return fail("Projector memory plan does not match the configured device");
        const std::string expected_marker = config_.media_marker.empty() ? "<__media__>" : config_.media_marker;
        if (!info.default_marker.empty() && info.default_marker != expected_marker)
          return fail(("Projector default_marker '" + info.default_marker +
                       "' does not match configured projector.media_marker '" + expected_marker + "'").c_str());
        auto peak = info.total_peak;
        uint64_t misses = 0;
        for (const auto& [bytes, cached] : parts) {
          if (cached) continue;
          ++misses;
          if (bytes.size() > UINT64_MAX - peak.host_ram) return fail("Vision estimate overflow");
          peak.host_ram += bytes.size();
        }
        const uint64_t rows = std::min<uint64_t>(context, misses * config_.image_max_tokens);
        const uint64_t row_bytes = uint64_t(width) * sizeof(float);
        if (rows > (UINT64_MAX - peak.host_ram) / row_bytes) return fail("Vision estimate overflow");
        peak.host_ram += rows * row_bytes;
        if (!admit(peak, error)) return false;
        if (report && !report({VisionProgress::Load})) return fail("Vision request cancelled");
        if (!session.activate(error)) return false;
        if (gpu && !check("activated", error)) return false;
      }
      if (report && !report({VisionProgress::Encode, int(i + 1), int(images.size())}))
        return fail("Vision request cancelled");
      const auto input = VisionInputPart::image(raw);
      VisionPreparedPrompt prepared;
      if (!session.prepare({&input, 1}, prepared, error)) {
        client_error = error.starts_with("Vision error " + std::to_string(RV_ERR_INVALID_IMAGE) + " ");
        return false;
      }
      if (result.ids.size() + prepared.rows >= size_t(context)) return fail("context full", true);
      auto entry = std::make_shared<Entry>();
      auto& fresh = *entry;
      auto* image = &fresh.image;
      image->width = width;
      image->raw_bytes = raw;
      uint64_t rows = 0;
      for (const auto& c : prepared.chunks) if (c.kind == VisionChunk::Kind::Image) rows += c.rows;
      if (rows > uint64_t(config_.image_max_tokens)) return fail("Invalid image rows");
      image->fp32.reserve(rows * width);
      image->digest = 14695981039346656037ull;
      for (uint8_t byte : raw) image->digest = (image->digest ^ byte) * 1099511628211ull;
      for (uint32_t j = 0; j < prepared.chunks.size(); ++j) {
        const auto& c = prepared.chunks[j];
        if (!c.rows || c.flags || c.position_advance != c.rows) return fail("Invalid vision layout");
        if (c.kind == VisionChunk::Kind::Text) {
          if (c.token_ids.size() != c.rows || !std::all_of(c.token_ids.begin(), c.token_ids.end(),
              [&](int id) { return id >= 0 && id < tokenizer.vocab_size(); }))
            return fail("Invalid vision delimiter");
          fresh.ids.insert(fresh.ids.end(), c.token_ids.begin(), c.token_ids.end());
          continue;
        }
        if (c.kind != VisionChunk::Kind::Image || c.image_index ||
            c.rows > uint32_t(config_.image_max_tokens - image->rows)) return fail("Invalid image rows");
        std::span<const float> values;
        if (!session.encode(j, values, error)) return false;
        if (gpu && !check("encoded", error)) return false;
        if (values.size() != size_t(c.rows) * width ||
            !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
          return fail("Invalid image embeddings");
        fresh.spans.push_back({uint32_t(fresh.ids.size()), c.rows, uint32_t(image->rows)});
        fresh.ids.insert(fresh.ids.end(), c.rows, kImageRow);
        image->fp32.insert(image->fp32.end(), values.begin(), values.end());
        image->rows += c.rows;
      }
      if (!image->rows) return fail("Missing image rows");
      session.clear_request();
      part = std::move(entry);
      live_.emplace_back(part);
    }
    if (result.ids.size() + part->ids.size() >= size_t(context)) return fail("context full", true);
    for (const auto& span : part->spans) {
      result.image_spans.push_back({uint32_t(result.ids.size()) + span.begin, span.count, span.row0,
                                   std::shared_ptr<const ProjectedImage>(part, &part->image)});
    }
    result.ids.insert(result.ids.end(), part->ids.begin(), part->ids.end());
  }
  append_text(text.substr(cursor));
  if (result.ids.size() >= size_t(context)) return fail("context full", true);
  out = std::move(result);
  return true;
}

} // namespace rdna4
