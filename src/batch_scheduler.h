#pragma once

#include "request_channel.h"

namespace rdna4 {

// The optional direct transport is borrowed only during a synchronous fallback.
// The worker detaches under the same lock before destroying its callbacks.
struct SynchronousTransport {
  std::mutex mutex;
  const ChatStream* stream = nullptr;
};

struct BatchRequest {
  RegisteredModelInfo model;
  json::Value request;
  std::vector<MultimodalImageInput> images;
  int limit;
  SamplerParams sampler;
  std::shared_ptr<SynchronousTransport> fallback = {};
};

class BatchScheduler {
public:
  explicit BatchScheduler(ServerCallbacks callbacks);
  ~BatchScheduler();

  std::shared_ptr<RequestChannel> submit(BatchRequest request);
  // Cache completion / budget-change signal for a backend returning Wait.
  void notify_ready();
  void stop();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace rdna4
