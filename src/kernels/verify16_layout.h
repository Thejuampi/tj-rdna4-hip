#pragma once

// Shared with the host-side differential tests. Intervals are half-open.
namespace v16 {
#ifdef __HIP__
#define V16_INLINE __device__ __forceinline__
#else
#define V16_INLINE inline
#endif
struct Range { int lo, end; };
struct Tiles { int first, stop, interior, limit; };

template<bool Sliding>
V16_INLINE Range range(int p, int split) {
  const int start = Sliding && p >= 2048 ? p - 2047 : 0;
  const int chunk = (p - start + 32) / 32;
  const int lo = start + split * chunk;
  return {lo, lo + chunk < p + 1 ? lo + chunk : p + 1};
}

// Both endpoints are monotone, including the 2048-key transition and a
// change of ceil(visible/32). Only the intersection can bypass all masks.
template<bool Sliding>
V16_INLINE Tiles tiles(int pos, int split) {
  const Range a = range<Sliding>(pos, split), b = range<Sliding>(pos + 15, split);
  return {a.lo, b.end, (b.lo + 31) & ~31, a.end & ~31};
}

// One contiguous 32-lane read per WMMA operand. The XOR also distributes
// the eight adjacent 16-byte producer stores over distinct bank groups.
V16_INLINE int kfrag(int key, int col8) {
  return (col8 >> 1) * 64 + (key & 16) * 2 + (col8 & 1) * 16 + ((key & 15) ^ (col8 & 7));
}
V16_INLINE int vfrag(int dim, int t8) {
  return (dim >> 4) * 64 + t8 * 16 + ((dim & 15) ^ (t8 << 1));
}
#undef V16_INLINE
} // namespace v16
