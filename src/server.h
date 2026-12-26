#pragma once

#include "json.h"
#include "sampler.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rdna4 {

// The generator can replace at most this many trailing tokens during cycle recovery.
inline constexpr size_t kCycleRewindLimit = 200;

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
  bool allow_cycle_escape = true;
  bool external = true;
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
};

/// Callbacks and model metadata decoupling HttpServer from GPU/Engine details.
struct ServerCallbacks {
  std::string model_id = "muse-glimmer-1.5-30b";
  int context_length = 294912;
  int max_output_tokens = 32768;
  SamplerParams sampling_defaults;
  std::function<std::vector<int>(const std::string& text, bool add_bos)> encode;
  std::function<std::string(const std::vector<int>& ids, bool skip_special)> decode;
  std::function<GenResult(const GenRequest& req)> generate;
};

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

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace rdna4
