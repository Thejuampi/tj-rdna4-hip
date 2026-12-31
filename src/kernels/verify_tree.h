#pragma once
#include <cstdint>

// Fits the existing 256-byte position slot. A linear batch uses depth[i] = i.
struct VerifyPosition {
  int pos;
  int depth[16];
  uint64_t path[16];
};
static_assert(sizeof(VerifyPosition) <= 256);

// Passed by value as kernel arguments. No device pointer table to maintain
// across KV growth or eviction.
struct VerifyCache {
  _Float16 *slide_k, *slide_v;
  int8_t *k[13], *v[13];
  _Float16 *ks[13], *vs[13];
  int* pages[13];
  float* features;
};
