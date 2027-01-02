#pragma once

#include "sample_topk.h"
#include <cstddef>
#include <cstdint>
#if !defined(__HIPCC__) && !defined(__HIP__)
#include <cmath>
#include <cstdlib>
#include <cstring>
#endif

namespace rdna4::selector {

inline constexpr int kRows = 15;
inline constexpr int kTopK = 16;
inline constexpr int kRank = 256;
inline constexpr int kPartials = kRows * topk::tiles * kTopK;
inline constexpr float kDefaultWD0 = 0.75f;
inline constexpr float kDefaultWRest = 0.75f;

struct alignas(16) SelectorBatch {
  topk::Entry top[kRows][kTopK]; // 15 * 16 * 8 = 1,920 B (draft positions 1..15)
  float hidden[kRows][kRank];    // 15 * 256 * 4 = 15,360 B (draft positions 1..15)
};
static_assert(sizeof(SelectorBatch) == 17280);

#if !defined(__HIPCC__) && !defined(__HIP__)

inline float bf16_to_f32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline bool env_enabled() {
  static const bool enabled = [] {
    size_t len = 0;
    char* val = nullptr;
    if (_dupenv_s(&val, &len, "RDNA4_DFLASH_SELECTOR") == 0 && val) {
      const bool off = (std::strcmp(val, "0") == 0);
      std::free(val);
      return !off;
    }
    return true;
  }();
  return enabled;
}

struct SelectorView {
  const uint16_t* prev = nullptr;
  const uint16_t* next = nullptr;
  const SelectorBatch* batch = nullptr;

  bool active() const { return prev && next && batch; }

  void score_depth(int d, int prev_tok, float out_scores[kTopK], int out_ids[kTopK],
                   float weight = -1.0f) const {
    const auto* row = batch->top[d];
    const float w = weight >= 0.0f ? weight : (d == 0 ? kDefaultWD0 : kDefaultWRest);
    if (prev_tok < 0 || prev_tok >= VOCAB || w == 0.0f) {
      for (int k = 0; k < kTopK; ++k) {
        out_ids[k] = row[k].id;
        out_scores[k] = row[k].raw;
      }
      return;
    }
    const uint16_t* prow = prev + static_cast<size_t>(prev_tok) * kRank;
    const float* hrow = batch->hidden[d];
    alignas(32) float cond[kRank];
    for (int r = 0; r < kRank; ++r) {
      cond[r] = bf16_to_f32(prow[r]) * hrow[r];
    }
    for (int k = 0; k < kTopK; ++k) {
      const int id = row[k].id;
      out_ids[k] = id;
      if (id < 0 || id >= VOCAB) {
        out_scores[k] = row[k].raw;
        continue;
      }
      const uint16_t* nrow = next + static_cast<size_t>(id) * kRank;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      for (int r = 0; r < kRank; r += 4) {
        s0 += bf16_to_f32(nrow[r + 0]) * cond[r + 0];
        s1 += bf16_to_f32(nrow[r + 1]) * cond[r + 1];
        s2 += bf16_to_f32(nrow[r + 2]) * cond[r + 2];
        s3 += bf16_to_f32(nrow[r + 3]) * cond[r + 3];
      }
      out_scores[k] = row[k].raw + w * ((s0 + s1) + (s2 + s3));
    }
  }

  void decode_linear(int anchor, int out15[kRows]) const {
    int prev_tok = anchor;
    float scores[kTopK];
    int ids[kTopK];
    for (int d = 0; d < kRows; ++d) {
      score_depth(d, prev_tok, scores, ids);
      int best = 0;
      uint64_t best_key = topk::key(scores[0], ids[0]);
      for (int k = 1; k < kTopK; ++k) {
        const uint64_t key = topk::key(scores[k], ids[k]);
        if (key > best_key) {
          best_key = key;
          best = k;
        }
      }
      out15[d] = ids[best];
      prev_tok = ids[best];
    }
  }
};

#endif

} // namespace rdna4::selector
