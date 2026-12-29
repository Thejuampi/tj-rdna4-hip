// Shared host primitives for test_decode_cpu.py. No HIP library or driver.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using std::min, std::max;
using half8 = _Float16 __attribute__((ext_vector_type(8)));
using half2v = _Float16 __attribute__((ext_vector_type(2)));
using float8 = float __attribute__((ext_vector_type(8)));
using vu4 = uint32_t __attribute__((ext_vector_type(4)));
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct Dim { int x, y, z; };
inline thread_local Dim blockIdx{}, threadIdx{}, blockDim{}, gridDim{};
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d, %s\n", __LINE__, #c); std::exit(1); } } while (0)
#define __device__
#define __global__
#define __launch_bounds__(...)
#define __forceinline__ inline
#define __shared__ static thread_local
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_readfirstlane(x) (x)
#define __builtin_nontemporal_load(p) (*(p))
#define __syncwarp() ((void)0)
#define __popc(x) std::popcount(unsigned(x))
#define __uint_as_float(x) std::bit_cast<float>(x)
#define __float_as_uint(x) std::bit_cast<uint32_t>(x)

inline uint32_t __builtin_amdgcn_perm(uint32_t a, uint32_t b, uint32_t sel) {
  uint64_t bytes = uint64_t(a) << 32 | b;
  uint32_t r = 0;
  for (int i = 0; i < 32; i += 8) {
    unsigned index = (sel >> i) & 255;
    CHECK(index < 8);
    r |= ((bytes >> (8 * index)) & 255) << i;
  }
  return r;
}

template<class Fn> void parallel_for(int n, Fn run) {
  std::atomic<int> next = 0;
  std::vector<std::jthread> threads;
  for (int i = 0; i < min(n, 8); ++i) threads.emplace_back([&] {
    for (int j; (j = next++) < n;) run(j);
  });
}

inline void same(float actual, float expected) {
  if (!std::isfinite(expected) || std::bit_cast<uint32_t>(actual) != std::bit_cast<uint32_t>(expected)) {
    std::fprintf(stderr, "FAIL %.9g vs %.9g (0x%08x vs 0x%08x)\n", actual, expected,
                 std::bit_cast<uint32_t>(actual), std::bit_cast<uint32_t>(expected));
    std::exit(1);
  }
}
