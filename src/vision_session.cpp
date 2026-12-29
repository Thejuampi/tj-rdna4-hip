#include "vision_session.h"
#include "tokenizer.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cstring>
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

struct VisionSession::State {
  HMODULE module = nullptr;
  const rv_api_v1* api = nullptr;
  rv_context* context = nullptr;
  VisionProbeInfo info;
  bool active = false;

  ~State() {
    if (context) api->destroy(context);
    if (module) FreeLibrary(module);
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
    c.decoder_caps = decoder.decoder_caps;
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

} // namespace rdna4
