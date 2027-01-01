#pragma once

#include "server.h"

#include <windows.h>
#include <atomic>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <variant>

namespace rdna4 {

// Internal service measurements. The OpenAI usage schema stays unchanged.
struct BatchMetrics {
  uint64_t model_epoch = 0, request_id = 0;
  double queued_ms = 0, admission_ms = 0, prefill_wall_ms = 0, prefill_gpu_ms = 0;
  double decode_wall_ms = 0, time_to_first_token_ms = 0, maximum_inter_token_gap_ms = 0;
  uint32_t paired_rounds = 0, solo_rounds = 0, decode_steps = 0;
  uint32_t committed_rows = 0, accepted_draft_rows = 0;
};

struct PrefillProgress {
  int loaded, total, cached, computed;
  double elapsed_ms;
};

// One producer, one consumer. The auto-reset event also participates in
// WaitForMultipleObjects with FD_CLOSE. Always drain before waiting again.
class RequestChannel {
public:
  using Event = std::variant<std::monostate, json::Value, PrefillProgress, ChatResult, std::exception_ptr, VisionProgress>;

  explicit RequestChannel(std::function<void()> wake) : wake_(std::move(wake)) {
    if (!ready_) throw std::runtime_error("Cannot create response event");
  }
  ~RequestChannel() { CloseHandle(ready_); }

  HANDLE ready() const { return ready_; }
  bool cancelled() const { return cancelled_.load(); }
  bool failed() const { return overflow_.load(); }
  bool admitted() const { return admitted_.load(); }
  void admit() {
    admitted_ = true;
    SetEvent(ready_);
  }
  void cancel() {
    if (!cancelled_.exchange(true)) {
      SetEvent(ready_);
      wake_();
    }
  }

  bool push(const json::Value& delta) {
    // ChatTurn emits flat string deltas. Tool calls travel in the final result.
    size_t bytes = sizeof(Event);
    for (const auto& [key, value] : delta.as_object())
      bytes += sizeof(json::Value::Object::value_type) + key.size() + value.size();
    return enqueue(delta, bytes);
  }
  bool push(PrefillProgress progress) { return enqueue(progress, sizeof(Event)); }
  bool push(VisionProgress progress) { return enqueue(progress, sizeof(Event)); }

  bool writable() const {
    std::lock_guard lock(mu_);
    return !cancelled() && !paused() && !terminal_.index();
  }

  // Completion has its own mailbox, so it never needs queue capacity.
  BatchMetrics metrics() const {
    std::lock_guard lock(mu_);
    return metrics_;
  }
  void finish(ChatResult result = {}, std::exception_ptr failure = {}, BatchMetrics metrics = {}) {
    std::lock_guard lock(mu_);
    metrics_ = metrics;
    if (!terminal_.index()) terminal_ = failure ? Event(failure) : Event(std::move(result));
    SetEvent(ready_);
  }

  Event pop() {
    std::unique_lock lock(mu_);
    if (cancelled()) return ChatResult{};
    if (queue_.empty()) return std::move(terminal_);
    const bool blocked = paused();
    auto [event, size] = std::move(queue_.front());
    queue_.pop_front();
    bytes_ -= size;
    const bool resumed = blocked && !paused();
    lock.unlock();
    if (resumed) wake_();
    return std::move(event);
  }

private:
  // Leave space for a whole verify32 burst, including a held stop prefix.
  static constexpr size_t kEvents = 256, kBytes = 1024 * 1024;
  bool paused() const { return queue_.size() >= kEvents - 32 || bytes_ >= kBytes / 2; }
  bool enqueue(Event event, size_t bytes) {
    std::lock_guard lock(mu_);
    if (cancelled() || terminal_.index()) return false;
    if (queue_.size() == kEvents || bytes > kBytes - bytes_) {
      overflow_ = true;
      terminal_ = std::make_exception_ptr(std::runtime_error("Response buffer limit exceeded"));
      SetEvent(ready_);
      return false;
    }
    queue_.emplace_back(std::move(event), bytes);
    bytes_ += bytes;
    if (queue_.size() == 1) SetEvent(ready_);
    return true;
  }

  std::function<void()> wake_;
  HANDLE ready_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  std::atomic<bool> cancelled_{false}, admitted_{false}, overflow_{false};
  mutable std::mutex mu_;
  std::deque<std::pair<Event, size_t>> queue_;
  size_t bytes_ = 0;
  Event terminal_;
  BatchMetrics metrics_;
};

} // namespace rdna4
