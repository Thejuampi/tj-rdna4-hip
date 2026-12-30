#pragma once
#include "prefill_wmma_layout.h"

// 16 tokens x 16 GQA heads x 32 keys. A wave owns one token, so column
// c of K Q^T is head c. Its eight key probabilities per half wave are
// already the B fragment of V^T P^T. Neither P nor O goes through LDS.
namespace prefill_wmma {
static_assert(HD == 128 && HEADS == 32 && KVH == 2 && KV_DIM == 2 * HD);
static_assert(PAGE_TOKENS == page && WIN_LOGICAL == window && keys * HD == threads * 8);

struct Bank {
  half8 k[keys][HD / 8];
  half8 v[HD][keys / 8];
};

__device__ __forceinline__ void native_probabilities(float8& a, float8& b, float nm) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = __builtin_amdgcn_exp2f((a[i] - nm) * LOG2E);
    b[i] = __builtin_amdgcn_exp2f((b[i] - nm) * LOG2E);
  }
}

// Keep exp2f's subnormal handling and the original FP32 expression for
// each key if either the scores or the old maximum can underflow.
__device__ __forceinline__ float probabilities(float8& a, float8& b, float m, float nm,
                                               bool safe_scores) {
  const bool seen = m > -1e29f;
  const float delta = seen ? m - nm : 0.f;
  if (__all(safe_scores & (delta * LOG2E >= -125.f))) [[likely]] {
    native_probabilities(a, b, nm);
    return seen ? __builtin_amdgcn_exp2f(delta * LOG2E) : 0.f;
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = exp2f((a[i] - nm) * LOG2E);
    b[i] = exp2f((b[i] - nm) * LOG2E);
    if (i & 1) __builtin_amdgcn_sched_barrier(0);
  }
  return seen ? exp2f(r3::keep_f32(m - nm) * LOG2E) : 0.f;
}

// Keep the scores intact until the whole wave can reuse m. Unsigned ordering
// rejects negative differences and nonfinite values. The magnitude bounds
// exclude the initial sentinel and maxima with subnormal spacing.
__device__ __forceinline__ bool safe_differences(float8 da, float8 db, float m) {
  using u32x8 = uint32_t __attribute__((ext_vector_type(8)));
  const auto x = __builtin_bit_cast(u32x8, da), y = __builtin_bit_cast(u32x8, db);
  auto max3 = [](uint32_t a, uint32_t b, uint32_t c) { return max(max(a, b), c); };
  const uint32_t left = max3(max3(x[0], x[1], x[2]), max3(x[3], x[4], x[5]), x[6]);
  const uint32_t right = max3(max3(y[0], y[1], y[2]), max3(y[3], y[4], y[5]),
                              max3(y[6], y[7], x[7]));
  // 86 * -LOG2E stays above the native-exp2 cutoff of -125.
  int ok = __all((fabsf(m) >= 0x1p-64f) & (fabsf(m) <= 0x1p64f) &
                 (max(left, right) <= __builtin_bit_cast(uint32_t, 86.f)));
  // Keep the vote uniform through LLVM's control-flow lowering. Otherwise
  // the 16 differences stay live across the entire fallback on gfx1201.
  asm("" : "+v"(ok));
  return __builtin_amdgcn_readfirstlane(ok);
}

template<bool Q8, bool Sliding>
__device__ __forceinline__ void run(
    const float* __restrict__ q, const lc::KV<Q8>* __restrict__ kb,
    const lc::KV<Q8>* __restrict__ vt, const _Float16* __restrict__ ks,
    const _Float16* __restrict__ vs, const int* __restrict__ ptable,
    float* __restrict__ out, float* __restrict__ pm, float* __restrict__ pl,
    const int* __restrict__ posp, int t) {
  constexpr int stride = Sliding ? ring : page;
  const int tid = threadIdx.x, c = tid & 15, h = (tid >> 4) & 1;
  const int kv = blockIdx.x & 1, base = rows * (blockIdx.x >> 1);
  const int tok = base + __builtin_amdgcn_readfirstlane(tid >> 5);
  const int pos = *posp, end = pos + tok + 1, lo = Sliding ? lower(end) : 0;
  const int split = blockIdx.y, count = gridDim.y;
  const Range span = range<Sliding>(pos, base, t, split, count);
  if (span.first == span.stop) {
    if constexpr (!Sliding) {
      if (tok < t) store_empty_attn_split(pm, pl, split, t, tok, kv);
    }
    return;  // Uniform, before any LDS barrier.
  }

  // Incomplete groups still need every producer. Inactive waves use a
  // safe Q address, do no attention math and never store an output.
  const int head = kv * 16 + c;
  const int row = min(tok, t - 1) * Q_DIM + head * HD + 8*h;
  half8 query[8];
  float8 o[8] = {};
  #pragma unroll
  for (int u = 0; u < 8; ++u)
    query[u] = __builtin_convertvector(*(const float8*)(q + row + 16*u), half8);

  __shared__ Bank banks[2];
  const int key = tid >> 4, d8 = tid & 15, dim = tid >> 2, k8 = tid & 3;
  using Pack = std::conditional_t<Q8, lc::word2, half8>;
  Pack pk, pv;
  half8 sv;
  _Float16 sk;
  int physical = 0, slot = Sliding ? span.first % ring : 0;
  int next_page = 0;
  // Full Q8 pages are 64 KiB per data plane and 1 KiB per scale
  // plane. Keep the physical base wide and only the offsets unsigned.
  const unsigned k_lane = key * KV_DIM + kv * HD + 8*d8;
  const unsigned v_lane = (kv * HD + dim) * page + 8*k8;
  const unsigned ks_lane = (8*h + (c & 7) + 16*(c >> 3)) * KVH + kv;
  const unsigned vs_lane = kv * page + 8*k8;
  const auto *kp = kb, *vp = vt;
  const auto *ksp = ks, *vsp = vs;
  if constexpr (!Sliding) next_page = ptable[span.first >> PAGE_SHIFT];
  auto fetch = [&](int start, bool first) {
    // Aligned tiles cannot straddle a page or the end of the physical ring.
    if constexpr (!Sliding) {
      slot = start & PAGE_MASK;
      // Enter even a partial first page. Keep the lookup in a VGPR until
      // the next boundary so it can overlap the current page's tile loads.
      if (first || !slot) {
        physical = __builtin_amdgcn_readfirstlane(next_page);
        if constexpr (Q8) {
          const int64_t offset = (int64_t)physical * page * KVH;
          kp = kb + offset * HD;
          vp = vt + offset * HD;
          ksp = ks + offset;
          vsp = vs + offset;
        }
        const int pg = start >> PAGE_SHIFT;
        if (pg < ((span.stop - 1) >> PAGE_SHIFT)) next_page = ptable[pg + 1];
      }
    }
    if constexpr (Q8 && !Sliding) {
      const unsigned s = slot;
      pk = *(const Pack*)(kp + (s * KV_DIM + k_lane));
      pv = *(const Pack*)(vp + (s + v_lane));
      sk = ksp[s * KVH + ks_lane];
      sv = *(const half8*)(vsp + (s + vs_lane));
    } else {
      const TileAddress<HD, KVH, stride> addr{physical, slot, kv};
      pk = *(const Pack*)(kb + addr.k(key, 8*d8));
      pv = *(const Pack*)(vt + addr.v(dim, 8*k8));
      if constexpr (Q8) {
        sk = ks[addr.ks(8*h + (c & 7) + 16*(c >> 3))];
        sv = *(const half8*)(vs + addr.vs(8*k8));
      }
      if constexpr (Sliding) slot = slot + keys == ring ? 0 : slot + keys;
    }
  };
  fetch(span.first, true);

  float m = -1e30f, l = 0.f;
  int best = 0;
  // The earliest query bounds the prefix visible to every active wave.
  // Leave partial groups and shorter prefills entirely on the general path.
  constexpr bool split_loop = Q8 && !Sliding;
  int interior_stop = span.first;
  if constexpr (split_loop) {
    if (t == 256 && base + rows - 1 < t)
      interior_stop = min(span.stop, (pos + base + 1) & -keys);
  }

  // Unroll only the two phases. Both loops share the rolling state, and
  // the last interior fetch still looks ahead to span.stop across the seam.
  int phase = 0;
  #pragma unroll 2
  do {
    const bool interior = split_loop && phase == 0;
    const int first = interior ? span.first : max(span.first, interior_stop);
    const int stop = interior ? interior_stop : span.stop;
    #pragma unroll 1
    for (int start = first; start < stop; start += keys) {
      const int bank = (start / keys) & 1;
      Bank& tile = banks[bank];
      float scale;
      if constexpr (Q8) {
        // Signed bytes are exact in half. Apply the per-key K multiplier
        // once to the FP32 score. Dequantize V here, never fold Vs into P.
        tile.k[key][kpack(key, d8)] = lc::unpack8(pk);
        tile.v[dim][vpack(dim, k8)] = lc::unpack8(pv) * sv;
        scale = (float)sk * ATTN_SCALE;
      } else {
        tile.k[key][kpack(key, d8)] = pk;
        tile.v[dim][vpack(dim, k8)] = pv;
      }
      // Publish this bank and retire the previous one. Only LDS crosses
      // waves. Preload the next compressed tile while consuming this one.
      lc::lds_barrier();
      if (start + keys < span.stop) fetch(start + keys, false);
      if (!interior && (tok >= t || start >= end || start + keys <= lo)) continue;

      // Load in reverse pairs so a single wait covers both operands. Keep
      // one more pair in flight while accumulating the current K16 step.
      // The scheduling barrier places the reads before WMMA. The empty
      // asm bounds live fragments without a hardware fence.
      half8 next_a, next_b;
      auto load_k = [&](int u) {
        // h is one bit. Share the lane XOR across all eight K reads.
        const int col = (Q8 && !Sliding) ? (kpack(c, h) ^ (2*u)) : kpack(c, 2*u + h);
        next_b = tile.k[c+16][col];
        next_a = tile.k[c][col];
      };
      load_k(0);
      float8 a = {}, b = {};
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const half8 k0 = next_a, k1 = next_b;
        if (u < 7) load_k(u + 1);
        __builtin_amdgcn_sched_barrier(0);
        a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k0, query[u], a);
        b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k1, query[u], b);
        asm volatile("" : : "v"(a), "v"(b) : "memory");
      }
      if constexpr (Q8) {
        // Lanes 0..7 of each DPP16 row hold a's multipliers, 8..15 hold b's.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          asm("v_mul_f32_dpp %0, %1, %2 row_share:%3" : "=v"(a[i]) : "v"(scale), "v"(a[i]), "n"(i));
          asm("v_mul_f32_dpp %0, %1, %2 row_share:%3" : "=v"(b[i]) : "v"(scale), "v"(b[i]), "n"(i+8));
        }
      } else {
        a *= ATTN_SCALE;
        b *= ATTN_SCALE;
      }
      const bool edge = !interior && (start < lo || start + keys > end);
      vu4 mask0, mask1;
      if (edge) {
        lc::mask8 keep0, keep1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int k = start + 8*h + i;
          keep0[i] = -(k >= lo && k < end);
          keep1[i] = -(k + 16 >= lo && k + 16 < end);
          if (!keep0[i]) a[i] = -1e30f;
          if (!keep1[i]) b[i] = -1e30f;
        }
        mask0 = __builtin_bit_cast(vu4, keep0);
        mask1 = __builtin_bit_cast(vu4, keep1);
        asm("" : "+v"(mask0), "+v"(mask1));
      }

      float nm = m, sf = 1.f;
      bool rescale = false;
      const float8 da = m - a, db = m - b;
      if (Q8 && !Sliding && safe_differences(da, db, m)) [[likely]] {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          a[i] = __builtin_amdgcn_exp2f(da[i] * -LOG2E);
          b[i] = __builtin_amdgcn_exp2f(db[i] * -LOG2E);
        }
      } else {
        const float peak = r3_attn_reduce<true>(a, b);
        nm = fmaxf(m, peak);
        const float low = __builtin_reduce_minimum(__builtin_elementwise_minimum(a, b));
        const bool safe_scores = ((low - nm) * LOG2E >= -125.f) & isfinite(nm);
        // A seen, unchanged finite maximum makes delta zero and sf exactly one.
        if (__all((peak <= m) & (m > -1e29f) & safe_scores)) [[likely]] {
          native_probabilities(a, b, nm);
        } else {
          sf = probabilities(a, b, m, nm, safe_scores);
          rescale = !__all(sf == 1.f);
        }
      }
      l = fmaf(l, sf, r3_attn_reduce<false>(a, b));
      if (rescale) {
        if constexpr (Q8) {
          // Only a new maximum can become the unique majority key. The
          // other half wave owns the other eight rows of each fragment.
          int hit = 0, origin = 8*h;
          // Keep the 15 derived key offsets out of the loop's live set.
          if constexpr (!Sliding) asm volatile("" : "+v"(origin));
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (a[i] == 1.f) hit = origin + i;
            if (b[i] == 1.f) hit = origin + i + 16;
          }
          int peer = __builtin_amdgcn_permlanex16(hit, hit, 0x76543210u, 0xfedcba98u, false, false);
          if (sf != 1.f) best = start + max(hit, peer);
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) o[u] *= sf;
      }
      m = nm;
      const half8 p0 = __builtin_convertvector(a, half8);
      const half8 p1 = __builtin_convertvector(b, half8);
      // Release the FP32 scores before issuing V reads.
      asm volatile("" : : "v"(p0), "v"(p1) : "memory");
      // Alternate two independent output rows, first p0 then p1. Fetch
      // the next pair before consuming either fragment of the current one.
      half8 next_v0, next_v1;
      auto load_v = [&](int step) {
        const int u = step & ~1, col = vpack(c, h + 2*(step & 1));
        next_v1 = tile.v[16*(u+1) + c][col];
        next_v0 = tile.v[16*u + c][col];
      };
      load_v(0);
      #pragma unroll
      for (int step = 0; step < 8; ++step) {
        half8 v0 = next_v0, v1 = next_v1;
        if (step < 7) load_v(step + 1);
        __builtin_amdgcn_sched_barrier(0);
        if (!(step & 1) && edge) [[unlikely]] {
          // Mask both rows for p0 now and p1 before the next step.
          // A zero probability does not suppress a stale NaN in a masked slot.
          auto masked = [](half8 v, vu4 mask) {
            return __builtin_bit_cast(half8, __builtin_bit_cast(vu4, v) & mask);
          };
          v0 = masked(v0, mask0);
          v1 = masked(v1, mask0);
          next_v0 = masked(next_v0, mask1);
          next_v1 = masked(next_v1, mask1);
        }
        const int u = step & ~1;
        const half8 p = step & 1 ? p1 : p0;
        o[u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v0, p, o[u]);
        o[u+1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v1, p, o[u+1]);
        asm volatile("" : : "v"(o[u]), "v"(o[u+1]) : "memory");
      }
    }
  } while (split_loop && ++phase < 2);
  if (tok >= t) return;
  if constexpr (Q8) {
    // If one key owns > 1/2 of this split, its unnormalized P is exactly
    // one. Restore the residual lost when its byte * scale rounded to half.
    // Use the cached byte and scale directly, with no extra KV plane.
    if (l >= 1.f && l < 2.f) {
      const int pg = Sliding ? 0 : ptable[best >> PAGE_SHIFT];
      const int offset = Sliding ? best % stride : best & PAGE_MASK;
      const TileAddress<HD, KVH, stride> addr{pg, offset, kv};
      const int8_t* values = vt + addr.v(8*h, 0);
      const float scale = (float)vs[addr.vs(0)];
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float value = (float)values[(16*u + i) * stride] * scale;
          o[u][i] += value - (float)(_Float16)value;
        }
        if ((u & 3) == 3) asm volatile("" : : "v"(o[u]) : "memory");
      }
    }
  }
  const bool partial = !Sliding && count > 1;
  if (partial && !h) {
    const int idx = (split * t + tok) * HEADS + head;
    pm[idx] = m;
    pl[idx] = l;
  }
  if (l > 0.f) {
    const float inv = partial ? 1.f : 1.f / l;
    #pragma unroll
    for (int u = 0; u < 8; ++u)
      *(float8*)(out + split * t * Q_DIM + row + 16*u) = o[u] * inv;
  }
}
} // namespace prefill_wmma

// KVPool currently binds full Q8 and sliding FP16. Keep the other two
// layout specializations callable without changing the cache allocation.
extern "C" __global__ void __launch_bounds__(512)
prefill_wmma_full_q8(const float* q, const int8_t* k, const int8_t* vt,
    const _Float16* ks, const _Float16* vs, const int* pt,
    float* out, float* m, float* l, const int* pos, int t) {
  prefill_wmma::run<true, false>(q, k, vt, ks, vs, pt, out, m, l, pos, t);
}

extern "C" __global__ void __launch_bounds__(512)
prefill_wmma_slide_f16(const float* q, const _Float16* k, const _Float16* vt,
    float* out, const int* pos, int t) {
  prefill_wmma::run<false, true>(q, k, vt, nullptr, nullptr, nullptr, out, nullptr, nullptr, pos, t);
}

extern "C" __global__ void __launch_bounds__(512)
prefill_wmma_full_f16(const float* q, const _Float16* k, const _Float16* vt,
    const int* pt, float* out, float* m, float* l, const int* pos, int t) {
  prefill_wmma::run<false, false>(q, k, vt, nullptr, nullptr, pt, out, m, l, pos, t);
}

extern "C" __global__ void __launch_bounds__(512)
prefill_wmma_slide_q8(const float* q, const int8_t* k, const int8_t* vt,
    const _Float16* ks, const _Float16* vs, float* out, const int* pos, int t) {
  prefill_wmma::run<true, true>(q, k, vt, ks, vs, nullptr, out, nullptr, nullptr, pos, t);
}
