#pragma once

#include "logits.h"
#include <cstdint>

// Wire format and radix walk shared by the HIP kernels and the CPU replay.
namespace rdna4::topk {
inline constexpr int width = 128, rows = 16, threads = 256;
inline constexpr int tile = 4096, tiles = (VOCAB + tile - 1) / tile;
// Rank 129 bounds every omitted logit, even when one tile owns all winners.
inline constexpr int keep = width + 1;
static_assert(VOCAB < (1 << 24) && VOCAB - (tiles - 1) * tile >= keep);

struct alignas(8) Entry {
  float raw;
  int id;
};
inline constexpr int partials = rows * tiles * keep;

#if defined(__HIPCC__) || defined(__HIP__)
#define TOPK_INLINE __host__ __device__ __forceinline__
#else
#define TOPK_INLINE inline
#endif

// The vocabulary fits in 24 bits. Separate planes avoid unaligned loads and
// fit the rank-129 guard for every row inside the 16 KiB readback budget.
struct Row {
  float raw[width];
  uint16_t lo[width];
  uint8_t hi[width];
  float excluded;
  TOPK_INLINE void store(int i, Entry e) {
    raw[i] = e.raw;
    lo[i] = uint16_t(e.id);
    hi[i] = uint8_t(e.id >> 16);
  }
  TOPK_INLINE Entry load(int i) const { return {raw[i], (int(hi[i]) << 16) | lo[i]}; }
};
struct Batch { Row row[rows]; };
static_assert(sizeof(Entry) == 8 && sizeof(Batch) == 14400);

// Larger keys win. Normalize signed zeros, then break raw ties by smaller
// vocabulary ID. A NaN sorts first so the host can request the original row.
TOPK_INLINE uint64_t key(float raw, int id) {
  uint32_t bits = __builtin_bit_cast(uint32_t, raw);
  const uint32_t magnitude = bits & 0x7fffffffu;
  if (!magnitude) bits = 0;
  const uint32_t ordered = magnitude > 0x7f800000u ? 0xffffffffu :
      bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
  return (uint64_t(ordered) << 32) | ~(uint32_t(id) << 8);
}

struct Bucket {
  unsigned digit, above, count;
};
struct Cut {
  uint64_t prefix, mask;
  TOPK_INLINE bool matches(uint64_t k) const { return (k & mask) == prefix; }
  TOPK_INLINE bool take(uint64_t k, bool final) const {
    return final ? (k & mask) > prefix : (k & mask) >= prefix;
  }
};

// The histogram reports the bucket containing the requested one-based rank
// among the keys matching the prefix. Stop as soon as that key is unique.
template<class Histogram>
TOPK_INLINE Cut select_k(Histogram& histogram, unsigned rank) {
  Cut cut{0, 0};
  for (int shift = 56; shift >= 8; shift -= 8) {
    const Bucket b = histogram(cut, shift, rank);
    cut.mask |= uint64_t(255) << shift;
    cut.prefix |= uint64_t(b.digit) << shift;
    if (b.count == 1) break;
    rank -= b.above;
  }
  return cut;
}

template<class Histogram>
TOPK_INLINE Cut select(Histogram& histogram) {
  return select_k(histogram, keep);
}
#undef TOPK_INLINE
} // namespace rdna4::topk
