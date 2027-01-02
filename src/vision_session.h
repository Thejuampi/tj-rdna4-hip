#pragma once

#include "model_registry.h"
#include "vision_abi.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {

class Tokenizer;
unsigned active_vision_projectors() noexcept;
using VisionDevice = ProjectorDevice;

struct VisionDecoder {
  uint32_t input_width = 0;
  uint32_t rope_type = RV_ROPE_NORM;
  uint32_t decoder_caps = 0;
  std::array<uint8_t, 8> adapter_luid{};
  bool has_adapter_luid = false;
  uint32_t node_mask = 0;
};

struct VisionMemoryEstimate {
  uint64_t vram_local = 0;
  uint64_t vram_nonlocal = 0;
  uint64_t host_ram = 0;
};

struct VisionProbeInfo {
  uint32_t output_width = 0;
  uint32_t required_caps = 0;
  VisionDevice actual_device{};
  std::string projector_name;
  std::string default_marker;
  VisionMemoryEstimate weights, compute_peak, total_peak;
};

// Input storage must remain valid until prepare returns.
struct VisionInputPart {
  enum class Kind : uint32_t { Text = RV_PART_TEXT, Image = RV_PART_IMAGE };
  Kind kind = Kind::Text;
  std::span<const uint8_t> bytes;

  static VisionInputPart text(std::string_view s) {
    return {Kind::Text, {reinterpret_cast<const uint8_t*>(s.data()), s.size()}};
  }
  static VisionInputPart image(std::span<const uint8_t> data) { return {Kind::Image, data}; }
};

struct VisionChunk {
  enum class Kind : uint32_t { Text = RV_CHUNK_TEXT, Image = RV_CHUNK_IMAGE };
  Kind kind = Kind::Text;
  uint32_t flags = 0;
  uint32_t rows = 0;
  uint32_t position_advance = 0;
  uint32_t image_index = UINT32_MAX;
  std::vector<int32_t> token_ids;
};

struct VisionPreparedPrompt {
  std::vector<VisionChunk> chunks;
  uint64_t rows = 0;
  uint64_t position_advance = 0;
};

// One serialized session per configured projector. The tokenizer must outlive it.
class VisionSession {
public:
  VisionSession();
  ~VisionSession();
  VisionSession(VisionSession&&) noexcept;
  VisionSession& operator=(VisionSession&&) noexcept;

  bool probe(const ProjectorConfig& config, const VisionDecoder& decoder,
             const Tokenizer& tokenizer, std::string& error);
  bool activate(std::string& error);
  bool prepare(std::span<const VisionInputPart> parts, VisionPreparedPrompt& out, std::string& error);
  // Index into the complete chunk list. The span expires on the next encode,
  // prepare, clear_request, successful probe or session destruction.
  bool encode(uint32_t chunk_index, std::span<const float>& out, std::string& error);
  void clear_request() noexcept;
  const VisionProbeInfo& info() const noexcept;
  bool is_active() const noexcept;

private:
  struct State;
  std::unique_ptr<State> state_;
};

// Prompts and live KV spans own the projected rows and their delimiter layout.
// The lookup index alone never retains a projection after the last span expires.
class OnDemandVision {
public:
  explicit OnDemandVision(ProjectorConfig config) : config_(std::move(config)) {}
  VisionDevice device() const { return config_.device; }
  const std::string& media_marker() const noexcept { return config_.media_marker; }
  using Admit = std::function<bool(VisionMemoryEstimate, std::string& error)>;
  using Check = std::function<bool(const char*, std::string&)>;
  bool prepare(const Tokenizer&, int width, int context, const RenderedPrompt&,
               const std::vector<MultimodalImageInput>&, const Admit&,
               EncodedPrompt&, std::string& error, bool& client_error,
               VisionDecoder decoder = {}, const Check& check = {}, const VisionReporter& report = {});
private:
  struct Layout { uint32_t begin, count, row0; };
  // ImageSpan shares this allocation through an aliasing shared_ptr. Keep
  // offsets here, never a pointer back to the entry itself.
  struct Entry {
    ProjectedImage image;
    std::vector<int> ids;
    std::vector<Layout> spans;
  };
  ProjectorConfig config_;
  std::vector<std::weak_ptr<const Entry>> live_;
};

} // namespace rdna4
