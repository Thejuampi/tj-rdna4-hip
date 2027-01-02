#pragma once

#include "json.h"
#include "sample_topk.h"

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

enum class SpecSample { Off, Wmma, Reject };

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

  bool has_penalties() const {
    return frequency != 0.0 || presence != 0.0 || penalty != 1.0;
  }
  bool active() const { return temp != 0.0 || has_penalties(); }
  bool can_use_top128(const std::vector<int>* allowed_ids, int avoid = -1) const {
    // Only nullptr is unconstrained. A non-null empty list must fail in pick().
    const bool bounded = (top_k > 0 && top_k <= topk::width) || min_p > 0.0 || top_p < 1.0;
    return temp > 0.0 && bounded && !has_penalties() && !allowed_ids && avoid < 0;
  }

  static SamplerParams from_json(const json::Value& req) { return from_json(req, SamplerParams{}); }
  static SamplerParams from_json(const json::Value& req, SamplerParams defaults);
};

class Sampler {
public:
  explicit Sampler(const SamplerParams& params = {});

  const SamplerParams& params() const { return params_; }
  bool active() const { return params_.active(); }
  const std::mt19937_64& rng_state() const { return rng_; }

  int pick(const float* scores,
           int vocab,
           const std::vector<int>& history,
           const std::vector<int>* allowed_ids = nullptr,
           int avoid = -1);

  // FullRow supplies writable raw logits only when this reached row needs
  // them. A new mask, or an ambiguous FP32 cutoff, can force a late read.
  template<class FullRow>
  int sample_row(const topk::Batch* compact, int row, const std::vector<int>& history,
                 const std::vector<int>* allowed_ids, FullRow&& full_row, int avoid = -1,
                 double total_exp_gpu = -1.0) {
    if (compact && params_.can_use_top128(allowed_ids, avoid)) {
      const int tok = try_top128(*compact, row, total_exp_gpu);
      if (tok >= 0) return tok;
    }
    float* scores = full_row(row);
    softcap_logits(scores, VOCAB);
    return pick(scores, VOCAB, history, allowed_ids, avoid);
  }

private:
  int try_top128(const topk::Batch& batch, int row, double total_exp_gpu = -1.0);
  SamplerParams params_;
  std::mt19937_64 rng_;
  std::vector<double> work_;
  std::vector<int> cands_;
  std::vector<double> weights_;
};

inline constexpr int kMaxCyclePeriod = 1024;

// Return a sustained exact period (1..1024) or an in-thought counting
// period (3..16, one slot per counter), or 0. Rewind uses raw token offsets.
int detect_cycle(const std::vector<int>& ids);

// Return the distance to a disjoint copy of the final 256 tokens within the
// last 1024 tokens, or 0.
int detect_ngram_loop(const std::vector<int>& ids);

// Given a positive distance from either detector, keep the original and drop
// the entire matching suffix, including any speculative overshoot.
size_t cycle_rewind_target(const std::vector<int>& ids, int distance);

} // namespace rdna4
