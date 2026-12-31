#pragma once
#include <stdint.h>

namespace rdna4 {
// Passed by value. Slots 0..4 are keys, 5..9 values. In the second
// five-way launch slots 0..4 are values and all norm pointers are null.
struct InjectBindings {
  const uint8_t* weight[10];
  const float* k_norm[5];
  _Float16* ring[10];
};
static_assert(sizeof(InjectBindings) == 200);
} // namespace rdna4
