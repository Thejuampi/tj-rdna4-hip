#pragma once

#include "logits.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>

namespace rdna4 {

// Model architecture constants: Muse-Glimmer-1.5-30B (muse_glimmer_text)
inline constexpr int H = 6656;
inline constexpr int LAYERS = 52;
inline constexpr int FULL_LAYERS = 13;
inline constexpr int SLIDE_LAYERS = 39;
inline constexpr int HEADS = 32;
inline constexpr int KVH = 2;
inline constexpr int HD = 128;
inline constexpr int Q_DIM = HEADS * HD;   // 4096
inline constexpr int KV_DIM = KVH * HD;    // 256
inline constexpr int INTER = 19968;
inline constexpr int WIN = 2048;
inline constexpr int WINP = 2304;          // physical ring >= WIN + MAXT
inline constexpr int PAGE_TOKENS = 256;    // paged full KV block size
inline constexpr int DEFAULT_MAX_CTX = 294912; // 256K in + 32K out
inline constexpr int DEFAULT_MAXT = 256;
inline constexpr int BOS_ID = 200000;
inline constexpr int EOS_ID = 200001;
inline constexpr int EOM_ID = 200007;
inline constexpr int EOT_ID = 200008;
inline constexpr float ROPE_THETA = 500000.0f;
inline constexpr float Q_SCALE = 3.87f;
inline constexpr float RMS_EPS = 1e-5f;
inline constexpr float POST_NORM_EPS = 1e-8f;
inline constexpr float INV_SQRT_512 = 0.04419417382415922f;

inline bool is_full_layer(int li) { return (li % 4) == 3; }
inline int full_layer_idx(int li) { return li >> 2; }            // 0..12
inline int slide_layer_idx(int li) { return li - (li >> 2); }      // 0..38

// Only the owner thread inside a recoverable operation changes policy.
inline thread_local bool recover_hip = false;
struct RecoverHip {
  bool prior = recover_hip;
  RecoverHip() { recover_hip = true; }
  ~RecoverHip() { recover_hip = prior; }
};

#define CK_HIP(expr) do { \
  hipError_t _e = (expr); \
  if (_e != hipSuccess) { \
    if (::rdna4::recover_hip) throw std::runtime_error(std::string(#expr) + ": " + hipGetErrorString(_e)); \
    std::fprintf(stderr, "[HIP ERROR] %d (%s) at %s:%d: %s\n", \
                 (int)_e, hipGetErrorString(_e), __FILE__, __LINE__, #expr); \
    std::exit(1); \
  } \
} while (0)

double now_ms();

struct MemStats {
  uint64_t vram_local_budget = 0;
  uint64_t vram_local_usage = 0;
  uint64_t vram_nonlocal_budget = 0;
  uint64_t vram_nonlocal_usage = 0;
  uint64_t host_rss_bytes = 0;
  uint64_t host_private_bytes = 0;
  bool dxgi_ok = false;
  uint64_t ram_total_bytes = 0;
  uint64_t ram_avail_phys_bytes = 0;
  uint64_t ram_avail_commit_bytes = 0;
  bool ram_ok = false;
  uint8_t adapter_luid[8] = {};
  uint32_t adapter_node_mask = 0;
  bool luid_ok = false;
  bool hip_luid_matched = false;
};

MemStats query_mem_stats();
void print_mem_stats(const char* tag);

inline float fp16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t bits;
  if (e == 0) {
    if (m == 0) {
      bits = s;
    } else {
      e = 1;
      while ((m & 0x400u) == 0) { m <<= 1; e--; }
      m &= 0x3FFu;
      bits = s | ((e + 112) << 23) | (m << 13);
    }
  } else if (e == 31) {
    bits = s | 0x7F800000u | (m << 13);
  } else {
    bits = s | ((e + 112) << 23) | (m << 13);
  }
  float out;
  __builtin_memcpy(&out, &bits, 4);
  return out;
}

inline uint16_t f32_to_fp16(float f) {
  uint32_t x;
  __builtin_memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    int shift = 14 - exp;
    uint32_t half_m = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
    return (uint16_t)(sign | half_m);
  }
  if (exp >= 31) {
    if ((x & 0x7F800000u) == 0x7F800000u && mant != 0)
      return (uint16_t)(sign | 0x7E00u);
    return (uint16_t)(sign | 0x7C00u);
  }
  uint32_t half_m = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
    half_m++;
    if (half_m == 0x400u) { half_m = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | half_m);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float out;
  __builtin_memcpy(&out, &u, 4);
  return out;
}

inline size_t align_up(size_t x, size_t a = 256) {
  return (x + a - 1) & ~(a - 1);
}

} // namespace rdna4
