#pragma once

#include "json.h"

#include <cstdint>
#include <random>
#include <vector>

namespace rdna4 {

inline constexpr int STOP_EOS = 200001;
inline constexpr int STOP_EOM = 200007;
inline constexpr int STOP_EOT = 200008;

inline bool is_stop_token(int tok) {
  return tok == STOP_EOS || tok == STOP_EOM || tok == STOP_EOT;
}

struct SamplerParams {
  double temp = 0.0;
  double top_p = 1.0;
  double min_p = 0.0;
  int top_k = 0;
  double penalty = 1.0;
  double frequency = 0.0;
  double presence = 0.0;
  uint64_t seed = 0;
  bool has_seed = false;

  bool active() const {
    return temp != 0.0 || frequency != 0.0 || presence != 0.0 || penalty != 1.0;
  }

  static SamplerParams from_json(const json::Value& req) { return from_json(req, SamplerParams{}); }
  static SamplerParams from_json(const json::Value& req, SamplerParams defaults);
};

class Sampler {
public:
  explicit Sampler(const SamplerParams& params = {});

  const SamplerParams& params() const { return params_; }
  bool active() const { return params_.active(); }

  int pick(const float* scores,
           int vocab,
           const std::vector<int>& history,
           const std::vector<int>* allowed_ids = nullptr,
           int avoid = -1);

private:
  SamplerParams params_;
  std::mt19937_64 rng_;
  std::vector<double> work_;
};

// Detects sustained exact cycles in token output (periods 1..384).
// Returns period p >= 1 if a cycle is detected, or 0 otherwise.
int detect_cycle(const std::vector<int>& ids);

// Detects near-exact / template-variation repetition loops (e.g. varying identifiers
// on repeated lines or oscillating reasoning) over the trailing 256 tokens.
bool detect_ngram_loop(const std::vector<int>& ids);

} // namespace rdna4
