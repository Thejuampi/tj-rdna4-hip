#pragma once

#include "chat_template.h"
#include "sampler.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rdna4 {

// One complete copy plus up to 31 further tokens committed by verify32.
inline constexpr size_t kCycleRewindLimit = kMaxCyclePeriod + 31;

// Each projected row occupies one physical prompt position, outside the vocabulary.
inline constexpr int kImageRow = -1;

struct ProjectedImage {
  uint64_t digest = 0;
  std::vector<uint8_t> raw_bytes;
  int width = 0;
  int rows = 0;
  std::vector<float> fp32;
};

struct ImageSpan {
  uint32_t begin = 0;
  uint32_t count = 0;
  uint32_t row0 = 0;
  std::shared_ptr<const ProjectedImage> image;
};

struct EncodedPrompt {
  std::vector<int> ids;
  std::vector<ImageSpan> image_spans;
};

struct VisionProgress {
  enum Phase { Offload, Load, Encode, Restore, Ready } phase;
  int image = 0; // One-based position in the request, only during Encode.
  int total = 0;
};
using VisionReporter = std::function<bool(VisionProgress)>;

struct MultimodalImageInput {
  std::vector<uint8_t> bytes;
  std::string mime;
};

/// Parameters passed to the inference backend for a single generation round.
struct GenRequest {
  std::vector<int> prompt_ids;
  int max_new = 0;
  SamplerParams sampler;
  // Optional routing constraint: returns nullptr if unconstrained, or non-null vector of allowed next token IDs.
  std::function<const std::vector<int>*(const std::vector<int>& out_so_far)> allowed_fn;
  // Called per emitted token; return false to abort generation early.
  std::function<bool(int tok)> on_token;
  // Called when in-generation cycle recovery rewinds out_ids to new_len.
  std::function<void(size_t new_len)> on_rewind;
  // A live SSE consumer cannot retract text it has already published.
  std::function<size_t()> published_tokens;
  bool allow_cycle_escape = true;
  bool external = true;
  // Return false to stop generation during prefill.
  std::function<bool(int loaded, int total, int cached, int computed, double elapsed_ms)> on_prefill;
  std::vector<ImageSpan> image_spans;
};

/// Result and timing statistics returned by the inference backend.
struct GenResult {
  std::vector<int> out_ids;
  int cached_tokens = 0;
  int prompt_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int spec_accepted = 0;
  int escapes = 0;
  bool aborted_cycle = false;
  // Accepted suffix copies can mask a missing or unproductive neural draft.
  int dflash_rounds = 0;
  int dflash_accepted = 0;
  int greedy_tree_rounds = 0;
};

struct RegisteredModelInfo {
  std::string id;
  int context_length = 0;
  int max_output_tokens = 65536;
  SamplerParams sampling_defaults;
  bool has_projector = false;
  uint32_t max_images = 8;
  uint64_t max_image_bytes = 16777216;
  bool on_demand = false;
  bool eager_projector() const { return has_projector && !on_demand; }
};

class BatchBackend;

/// The tokenizer and inference functions of one loaded model.
class ModelSession {
public:
  virtual ~ModelSession() = default;
  virtual std::vector<int> encode(const std::string& text, bool add_bos) const = 0;
  virtual std::string decode(const std::vector<int>& ids, bool skip_special) const = 0;
  virtual GenResult generate(GenRequest req) = 0;
  virtual BatchBackend* batch_backend() noexcept { return nullptr; }
  // Async backends signal cache/budget readiness after Wait or StepKind::Waiting.
  virtual void set_batch_wakeup(std::function<void()>) {}
  // Reports an eager/resident projector only; on-demand models stay text-only
  // for 2-slot batching and hot-swap until an image turn arrives.
  virtual bool has_projector() const { return false; }
  virtual std::string media_marker() const { return "<__media__>"; }
  virtual bool prepare_multimodal(const RenderedPrompt&, const std::vector<MultimodalImageInput>&,
                                  EncodedPrompt&, std::string& error, bool& is_client_error,
                                  const VisionReporter& = {}) {
    error = "selected model has no image projector configured";
    is_client_error = true;
    return false;
  }
};

// A pin is shared only by the owner thread and its active turns. The final
// lease releases the registry lock on that same thread.
class ModelLease {
public:
  ModelLease() = default;
  ModelLease(std::shared_ptr<ModelSession> pin, uint64_t epoch, uint64_t request = 0)
      : session_(std::move(pin)), epoch_(epoch), request_(request) {}
  ModelLease(ModelLease&&) noexcept = default;
  ModelLease& operator=(ModelLease&&) noexcept = default;
  ModelLease for_request(uint64_t request) const { return {session_, epoch_, request}; }
  ModelSession& session() const { return *session_; }
  uint64_t epoch() const { return epoch_; }
  uint64_t request_id() const { return request_; }
  explicit operator bool() const { return bool(session_); }

private:
  std::shared_ptr<ModelSession> session_;
  uint64_t epoch_ = 0, request_ = 0;
};

struct ServerCallbacks {
  std::vector<RegisteredModelInfo> models;
  // Keep the selected session available throughout the synchronous callback.
  std::function<bool(std::string_view id, const std::function<void(ModelSession&)>& use,
                     std::string& error)> with_model;
  // Empty while no model is loaded. This can be called during generation or a switch.
  std::function<std::string()> active_model;
  std::string default_reasoning_effort = kDefaultReasoningEffort;
  // Optional readiness notification, including the port selected for a port-0 bind.
  std::function<void(int)> on_listen;
  // Queued streams receive SSE comments at this interval (minimum 50 ms).
  int queue_keepalive_ms = 5000;
  // Includes connections still reading a request or waiting for the engine.
  size_t max_workers = 16;
  // Called once, outside the gate mutex, when a request first finds the engine busy.
  std::function<void()> on_queued;
  int max_slots = 1;
  // Optional for embedders that provide only the original scoped with_model.
  std::function<ModelLease(std::string_view, std::string&)> lease_model;
  std::function<void()> unload_model;
  std::string preload_model;
  std::function<unsigned()> active_vision_projectors;
};

struct ChatStream {
  std::function<bool(const json::Value& delta)> on_delta;
  decltype(GenRequest::on_prefill) on_prefill;
  std::function<bool()> disconnected;
  double queue_wait_ms = 0.0;
  bool defer_structured_content = false; // Batch HTTP sends the validated body with completion.
  VisionReporter on_vision;
};

struct ChatResult {
  std::string content;
  std::string reasoning;
  json::Value::Array tool_calls;
  json::Value usage;
  const char* finish_reason = "length";
  bool deferred_content = false;
};

// One logical turn. Internal continuations extend the original token prefix.
ChatResult generate_chat(ModelSession& session, EncodedPrompt prompt, const json::Value& req,
                         int context_length, int limit, const SamplerParams& sampler,
                         const ChatStream& stream = {});

using HttpWrite = std::function<bool(std::string_view)>;

/// Native Windows Winsock2 HTTP/1.1 + SSE OpenAI-compatible server.
class HttpServer {
public:
  explicit HttpServer(ServerCallbacks cb);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  // Blocking serve loop (returns when stop() is called or fatal bind error).
  bool serve(const std::string& host, int port, std::string* err = nullptr);
  void stop();

  // Synchronously write the complete HTTP/SSE response to a caller-supplied transport.
  void chat_completions(std::string_view body, const HttpWrite& write, bool inkling_prefill = false);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace rdna4
