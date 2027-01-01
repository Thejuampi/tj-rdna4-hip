#pragma once

#include "server.h"
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna4 {

// Public batching contract (HIP-free).

struct SlotTicket {
  uint64_t model_epoch = 0;
  uint64_t request_id = 0;
  uint64_t incarnation = 0;
  uint8_t slot = 0;
};

struct TurnDemand {
  uint32_t prompt_tokens = 0;
  uint32_t max_generated = 0;
  uint32_t max_inserted = 0;
  bool exclusive = false;
  // Borrowed for admission only. A null pointer disables prefix matching.
  const int* prompt_data = nullptr;
  size_t prompt_len = 0;
  bool protect_draft = false; // Reject an image turn before sacrificing the text draft.

  static TurnDemand for_prompt(const std::vector<int>& ids, const std::vector<ImageSpan>& images,
                               uint32_t generated, uint32_t inserted, bool solo) {
    const bool mixed = !images.empty();
    const bool exclusive = solo || mixed;
    return {uint32_t(ids.size()), generated, inserted, exclusive,
            exclusive || ids.empty() ? nullptr : ids.data(), ids.size(), mixed};
  }
};

enum class AdmitStatus : uint8_t {
  Granted,
  Wait,
  RequiresSolo,
  Rejected
};

struct Admission {
  AdmitStatus status = AdmitStatus::Wait;
  SlotTicket ticket{};
  std::string error;
};

enum class StepKind : uint8_t {
  Prefill,
  Decode,
  PairedVerify,
  Recovery,
  Waiting,
  Finished
};

struct RoundCompletion {
  SlotTicket ticket{};
  GenResult result{};
  std::exception_ptr failure;
};

struct StepResult {
  StepKind kind = StepKind::Waiting;
  uint8_t advanced_mask = 0;
  std::vector<RoundCompletion> completed;
};

class BatchBackend {
public:
  virtual ~BatchBackend() = default;
  virtual void invalidate_for_vision() { throw std::logic_error("No support for decoder offload"); }

  virtual Admission admit(uint64_t request_id, const TurnDemand& demand) = 0;
  virtual void start_round(SlotTicket ticket, GenRequest req) = 0;
  virtual StepResult step(uint8_t eligible_mask) = 0;
  virtual void cancel(SlotTicket ticket) noexcept = 0;
  // Ends a logical HTTP turn; completed internal rounds keep the ticket valid.
  virtual void release(SlotTicket ticket) = 0;
  virtual void drain() = 0;
};

} // namespace rdna4
