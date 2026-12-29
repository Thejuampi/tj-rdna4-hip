#pragma once
#include <stdint.h>

// Shared by the launch code, the gfx12 kernels and the CPU layout tests.
namespace prefill_wmma {
#if defined(__HIP__)
#define PF_CONSTEXPR __host__ __device__ constexpr
#else
#define PF_CONSTEXPR constexpr
#endif

inline constexpr int rows = 16, keys = 32, threads = rows * 32;
inline constexpr int window = 2048, ring = 2304, page = 256;
inline constexpr int scratch_rows = 32 * 16;
static_assert(ring % keys == 0 && page % keys == 0);

// The existing decode/verify arena holds 512 token partials. Spend the
// spare rows on parallel K ranges for short prefill tails, independently
// of the device position. Splits are always ordered, with empty ones last.
PF_CONSTEXPR int splits(int t) {
  return t <= 32 ? 16 : t <= 64 ? 8 : t <= 128 ? 4 : t <= 256 ? 2 : 1;
}
PF_CONSTEXPR int groups(int t) { return (t + rows - 1) / rows; }
PF_CONSTEXPR int lower(int end) { return end > window ? end - window : 0; }

struct Range {
  int first, stop;  // aligned, exclusive stop
};

template<bool Sliding>
PF_CONSTEXPR Range range(int pos, int base, int t, int split, int count) {
  const int end = pos + (base + rows < t ? base + rows : t);
  const int tiles = (end + keys - 1) / keys;
  if constexpr (Sliding)
    return {lower(pos + base + 1) & -keys, tiles * keys};
  const int size = tiles / count, extra = tiles % count;
  const int start = split * size + (split < extra ? split : extra);
  return {start * keys, (start + size + (split < extra)) * keys};
}

// Layout in units of half8. For a fixed WMMA fragment, sixteen consecutive
// lanes select sixteen distinct groups of four banks. The stores invert
// the same XORs on coalesced K rows and native transposed V rows.
PF_CONSTEXPR int kpack(int key, int d8) { return d8 ^ (key & 15); }
PF_CONSTEXPR int vpack(int dim, int k8) { return k8 ^ ((dim >> 2) & 3); }

// A ring is a single physical page with a longer V stride. Indices
// below are in elements of the corresponding K, Vt, Ks and Vs planes.
template<int D, int Heads, int Stride>
struct TileAddress {
  int physical, slot, kv;
  PF_CONSTEXPR int64_t k(int key, int d) const {
    return (int64_t)physical * page * Heads * D + ((slot + key) * Heads * D + kv * D + d);
  }
  PF_CONSTEXPR int64_t v(int dim, int key) const {
    return (int64_t)physical * page * Heads * D + ((kv * D + dim) * Stride + slot + key);
  }
  PF_CONSTEXPR int64_t ks(int key) const {
    return (int64_t)physical * page * Heads + ((slot + key) * Heads + kv);
  }
  PF_CONSTEXPR int64_t vs(int key) const {
    return (int64_t)physical * page * Heads + (kv * Stride + slot + key);
  }
};

#undef PF_CONSTEXPR
} // namespace prefill_wmma
