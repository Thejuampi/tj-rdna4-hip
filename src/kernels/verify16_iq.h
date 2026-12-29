#pragma once
#include <cstdint>

// Pure fragment arithmetic shared with the CPU checker. The caller stages
// these tables once per block and publishes them with the first X tile.
namespace v16 {
using H2 = _Float16 __attribute__((ext_vector_type(2)));
using H8 = _Float16 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ H2 iq4_pair(unsigned byte, const int8_t* values) {
  return {(_Float16)values[byte & 15], (_Float16)values[byte >> 4]};
}

// One packed table read per byte supplies the low and high K16 fragments.
// Keep d in FP32. Rounding (ls-32)*code in half first loses odd products.
__device__ __forceinline__ void iq4_fragments(const H2* pairs, const uint16_t (&q)[4],
                                             float d, H8& lo, H8& hi) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    H2 codes = pairs[(q[i >> 1] >> (8 * (i & 1))) & 255];
    lo[i] = (_Float16)(d * (float)codes[0]);
    hi[i] = (_Float16)(d * (float)codes[1]);
  }
}
} // namespace v16
