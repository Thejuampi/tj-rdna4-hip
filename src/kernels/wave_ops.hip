#pragma once
#include <cstdint>

// Only LDS is exchanged between waves. No global-memory acquire is needed.
namespace lc {
__device__ __forceinline__ __attribute__((convergent)) void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
} // namespace lc

// DPP16 row_xmask exchanges bits within each 16-lane row.
template<int CTRL>
__device__ __forceinline__ float pre16_xor(float x) {
  int bits = __builtin_bit_cast(int, x);
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(bits, CTRL, 0xf, 0xf, false));
}

// Identity selectors in the opposite 16-lane row give lane ^ 16.
__device__ __forceinline__ float attn_xor16(float value) {
  const uint32_t x = __builtin_bit_cast(uint32_t, value);
  const uint32_t peer = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
  return __builtin_bit_cast(float, peer);
}

// RMSNorm and draft attention reduce in descending XOR order. Only XOR16
// crosses a DPP row boundary.
__device__ __forceinline__ float wave32_sum_xor(float v) {
  v += attn_xor16(v);
  v += pre16_xor<0x168>(v);
  v += pre16_xor<0x164>(v);
  v += pre16_xor<0x162>(v);
  v += pre16_xor<0x161>(v);
  return v;
}
