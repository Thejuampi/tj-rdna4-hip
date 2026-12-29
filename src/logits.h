#pragma once

#include <cmath>

namespace rdna4 {

inline constexpr int VOCAB = 202048;
inline constexpr float SOFTMULT = 0.19611613513818404f;
inline constexpr float SOFTCAP = 20.0f;

// Keep the same FP32 operations for prefill, decode1 and both verify16 paths.
inline float softcap_logit(float raw) {
  return SOFTCAP * std::tanh(raw * SOFTMULT / SOFTCAP);
}

inline void softcap_logits(float* row, int n) {
  for (int i = 0; i < n; ++i) row[i] = softcap_logit(row[i]);
}

} // namespace rdna4
