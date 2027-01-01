#pragma once

#include "batch_api.h"
#include <optional>

namespace rdna4 {

// Internal only. The completions API still requires a positive output budget.
inline constexpr int kPrefillOnly = 0;

EncodedPrompt prepare_prompt(ModelSession&, const RegisteredModelInfo&, const json::Value&,
                             const std::vector<MultimodalImageInput>&, const VisionReporter& = {});

// Single-owner state machine. Session and request must outlive the turn.
// A backend must retire the round callbacks before reporting completion.
class ChatTurn {
public:
  ChatTurn(ModelSession&, EncodedPrompt, const json::Value&, int context_length,
           int limit, const SamplerParams&, ChatStream);
  ~ChatTurn();
  TurnDemand demand() const;
  // Empty on disconnect before the round starts.
  std::optional<GenRequest> begin_round();
  bool complete_round(GenResult); // true if another round is needed
  ChatResult finish();

private:
  struct State;
  ChatStream stream_;
  std::unique_ptr<State> state_;
  friend ChatResult generate_chat(ModelSession&, EncodedPrompt, const json::Value&, int, int,
                                  const SamplerParams&, const ChatStream&);
};

} // namespace rdna4
