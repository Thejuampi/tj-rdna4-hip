#pragma once
#include <type_traits>
#include "verify16_layout.h"
#include "verify_tree.h"

namespace prefill_wmma {
__device__ __forceinline__ bool safe_differences(float8 da, float8 db, float m);
}

// Defined below the prefill kernel. Preserve its pairwise XOR reduction order.
template<bool Max>
__device__ __forceinline__ float r3_attn_reduce(float8 a, float8 b);

namespace lc {
using word2 = uint32_t __attribute__((ext_vector_type(2)));
using mask8 = short __attribute__((ext_vector_type(8)));
template<bool IsQ8> using KV = std::conditional_t<IsQ8, int8_t, _Float16>;

__device__ __forceinline__ half8 unpack8(word2 bytes) {
  // Bias signed bytes into [0,255]. FP16 0x6400 + n is exactly 1024 + n.
  const word2 x = bytes ^ 0x80808080u;
  const vu4 bits = {
    __builtin_amdgcn_perm(0x64u, x[0], 0x04010400u),
    __builtin_amdgcn_perm(0x64u, x[0], 0x04030402u),
    __builtin_amdgcn_perm(0x64u, x[1], 0x04010400u),
    __builtin_amdgcn_perm(0x64u, x[1], 0x04030402u)
  };
  return __builtin_bit_cast(half8, bits) - (_Float16)1152;
}

template<bool IsQ8>
__device__ __forceinline__ half8 load8(const KV<IsQ8>* p) {
  if constexpr (IsQ8) return unpack8(*(const word2*)p);
  else return *(const half8*)p;
}

// Both Verify paths stage FP16. XOR whole half8 packs to spread WMMA reads across banks.
__device__ __forceinline__ int kxor(int key) { return (key & 7) * 8; }
__device__ __forceinline__ int vxor(int dim) { return (dim & 12) << 1; }

// Preserve the FP32 delta for exp2f's underflow adjustment on exceptional tiles.
__device__ __forceinline__ float adjusted_exp(float8& a, float8& b, float m, float nm) {
  const bool seen = m > -1e29f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = exp2f((a[i] - nm) * LOG2E);
    b[i] = exp2f((b[i] - nm) * LOG2E);
    if (i & 1) __builtin_amdgcn_sched_barrier(0);
  }
  return seen ? exp2f(r3::keep_f32(m - nm) * LOG2E) : 0.f;
}

// exp2f on this target adjusts exponents below -126 before v_exp_f32.
// Keep its original expressions on the exceptional path so the adjustment
// still contracts with the LOG2E multiply. IEEE minimum propagates NaNs.
__device__ __forceinline__ float verify_exp(float8& a, float8& b, float m, float nm) {
  const float lowest = __builtin_reduce_minimum(__builtin_elementwise_minimum(a, b));
  // nm already bounds every finite score and the previous maximum.
  // IEEE minimum propagates NaNs, including inf - inf, to the slow path.
  const bool seen = m > -1e29f;
  const float floor = seen ? __builtin_elementwise_minimum(lowest, m) : lowest;
  if (__all((floor - nm) * LOG2E >= -125.f)) [[likely]] {
    const float8 x = (a - nm) * LOG2E, y = (b - nm) * LOG2E;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = __builtin_amdgcn_exp2f(x[i]);
      b[i] = __builtin_amdgcn_exp2f(y[i]);
    }
    return seen ? __builtin_amdgcn_exp2f((m - nm) * LOG2E) : 0.f;
  }
  return adjusted_exp(a, b, m, nm);
}

// Decode also sees partially masked tiles. Check both bounds after scaling.
__device__ __forceinline__ float decode_exp(float8& a, float8& b, float m, float nm) {
  const float8 x = (a - nm) * LOG2E, y = (b - nm) * LOG2E;
  const float xmin = __builtin_reduce_minimum(__builtin_elementwise_minimum(x, y));
  const float xmax = __builtin_reduce_maximum(__builtin_elementwise_maximum(x, y));
  const bool seen = m > -1e29f;
  const float sx = seen ? (m - nm) * LOG2E : 0.f;
  if (__all((xmin >= -125.f) & (xmax <= 0.f) & (sx >= -125.f) & (sx <= 0.f))) [[likely]] {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      a[i] = __builtin_amdgcn_exp2f(x[i]);
      b[i] = __builtin_amdgcn_exp2f(y[i]);
    }
    return seen ? __builtin_amdgcn_exp2f(sx) : 0.f;
  }
  return adjusted_exp(a, b, m, nm);
}

// Each permuted physical page holds 256 tokens. The largest byte offset
// in the 294912-token cache fits in 32 bits. Unsigned indices also avoid
// sign-extension chains in the VMEM address generation.
struct PackedTile { word2 k, v; half8 vs; _Float16 ks; };

__device__ __forceinline__ void load_tile(PackedTile& packed, unsigned tid,
    unsigned kb, unsigned page, unsigned kv, const int8_t* Kb, const int8_t* Vtp,
    const _Float16* Ks, const _Float16* Vs) {
  const unsigned off = kb & PAGE_MASK, slot = page * PAGE_TOKENS + off;
  const unsigned group = page * KVH + kv, vt = (tid & 3) * 8;
  packed.k = *(const word2*)(Kb + ((slot + tid / 16) * KV_DIM + kv * HD + (tid & 15) * 8));
  packed.v = *(const word2*)(Vtp + ((group * HD + tid / 4) * PAGE_TOKENS + off + vt));
  packed.vs = *(const half8*)(Vs + (group * PAGE_TOKENS + off + vt));
  if (tid < 32) packed.ks = Ks[(slot + tid) * KVH + kv];
}

template<bool Sliding>
__device__ __forceinline__ void stage_tile(int tid, const PackedTile& packed,
    const _Float16* k, const _Float16* v, half8* Ksh, half8* Vsh, float* factors) {
  const int key = tid / 16, col = tid & 15, dim = tid / 4, t = tid & 3;
  if constexpr (Sliding) {
    Ksh[v16::kfrag(key, col)] = *(const half8*)(k + key * KV_DIM + col * 8);
    Vsh[v16::vfrag(dim, t)] = *(const half8*)(v + dim * 2304 + t * 8);
  } else {
    if (tid < 32) factors[tid] = (float)packed.ks * ATTN_SCALE;
    Ksh[v16::kfrag(key, col)] = unpack8(packed.k);
    Vsh[v16::vfrag(dim, t)] = unpack8(packed.v) * packed.vs;
  }
}

// Stage the union once. A tile is unconditionally visible only if both
// 16-token groups classify it as interior, even across a split-size change.
template<bool Sliding, bool Wide>
__device__ __forceinline__ v16::Tiles verify_tiles(int pos, int split) {
  auto tiles = v16::tiles<Sliding>(pos, split);
  if constexpr (Wide) {
    const auto second = v16::tiles<Sliding>(pos + 16, split);
    tiles.stop = second.stop;
    tiles.interior = second.interior;
  }
  return tiles;
}

template<bool IsQ8, bool Verify, bool Sliding = false, bool Tree = false, bool Wide = false>
__device__ __forceinline__ void split_k(
    const float* __restrict__ Q, const KV<IsQ8>* __restrict__ Kb,
    const KV<IsQ8>* __restrict__ Vtp, const _Float16* __restrict__ Ks,
    const _Float16* __restrict__ Vs, const int* __restrict__ ptable,
    float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
    const int* __restrict__ pos0p) {
  static_assert(HD == 128 && KVH == 2 && HEADS == 32 && PAGE_TOKENS == 256);
  constexpr bool DirectQ8 = IsQ8 && !Verify;
  static_assert(!Sliding || (!IsQ8 && WIN_LOGICAL == 2048));
  constexpr bool SharedQ8 = IsQ8 && Verify;
  constexpr bool Shared16 = Verify && (IsQ8 || Sliding);
  constexpr bool DirectSlide = Sliding && !Verify;
  constexpr bool Decode = DirectQ8 || DirectSlide;
  constexpr int ring = 2304;
  static_assert(ring % 32 == 0);
  static_assert(!Wide || (Shared16 && !Tree));
  constexpr int T = Wide ? 32 : Verify ? 16 : 1, S = Verify || Sliding ? 32 : 128;
  constexpr int kstride = Verify ? HD : KV_DIM, vstride = Verify ? 32 : Sliding ? ring : PAGE_TOKENS;
  const int tid = threadIdx.x, c = tid & 15, h = (tid >> 4) & 1;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int id = Verify ? blockIdx.x : blockIdx.x * 8 + wave;
  // Adjacent Q8 waves consume both heads of the same key rows.
  const int split = DirectQ8 ? id >> 1 : id % S, kv = DirectQ8 ? id & 1 : (id / S) & 1;
  const int group = Verify && !Shared16 ? (id / (2*S)) * 8 : 0;
  const int tok = Verify ? group + wave : 0;
  const int head = kv * 16 + c;
  const int pos = *pos0p;
  // Physical rows stay distinct. Attention must use the same logical positions,
  // split boundaries and WMMA lanes as a linear verification of this path.
  const int depth = Tree ? reinterpret_cast<const VerifyPosition*>(pos0p)->depth[tok] : tok;
  const auto interval = v16::range<Sliding>(pos + depth, split);
  const int base = DirectSlide ? max(0, pos + 1 - WIN_LOGICAL) : 0;
  const int chunk = (pos + tok + S - base) / S;
  const int lo = Shared16 ? interval.lo : base + split * chunk;
  const int end = Shared16 ? interval.end : min(pos + tok + 1, lo + chunk);
  const auto tiles = verify_tiles<Sliding, Wide>(pos, split);
  const int first = !Verify ? lo : Shared16 ? tiles.first : split * ((pos + group + S) / S);
  const int visible = pos + group + (Verify ? 8 : 1);
  const int stop = !Verify ? end : Shared16 ? tiles.stop : min(visible, (split + 1) * ((visible + S - 1) / S));
  // Check the unrounded union before reading the page table.
  if (first >= stop) {
    store_empty_attn_split(pm, pl, split, T, tok, kv);
    return;
  }

  const int row = tok * Q_DIM + head * HD + h * 8;
  half8 Qf[8];
  #pragma unroll
  for (int u = 0; u < 8; ++u)
    Qf[u] = __builtin_convertvector(*(const float8*)(Q + row + 16*u), half8);

  float8 O[8] = {};
  float m = -1e30f, l = 0.f;
  // Publish K, V and scaled K factors together. Alternating banks by the
  // absolute tile number also protects transitions between the three loops.
  // At the next barrier every reader of the bank about to be reused is done.
  __shared__ half8 Ksh[Shared16 ? 2 : 1][512], Vsh[Shared16 ? 2 : 1][512];
  __shared__ alignas(32) float factors[2][32];
  PackedTile packed;
  int next_page, lookahead = 0;
  auto peek_page = [&](int kb) {
    const int pg = kb >> PAGE_SHIFT;
    if (pg < ((tiles.limit - 1) >> PAGE_SHIFT)) lookahead = ptable[pg + 1];
  };
  auto prefetch = [&](int kb, int page) {
    next_page = page;
    if constexpr (SharedQ8) {
      if (!Wide || tid < 512) load_tile(packed, tid, kb, page, kv, Kb, Vtp, Ks, Vs);
    }
  };
  auto tile = [&]<bool Interior>(int kb, int page) {
    const int off = kb & PAGE_MASK;
    const int pagekv = page * KVH + kv;
    // Decode advances the ring slot directly. Verify shares a tile across waves.
    const int slot = DirectSlide ? page : Sliding ? kb % ring : page * PAGE_TOKENS + off;
    const auto* Ksrc = Kb + (int64_t)slot * KV_DIM + kv * HD;
    const auto* Vsrc = Sliding ? Vtp + kv * HD * ring + slot
                               : Vtp + (int64_t)pagekv * HD * PAGE_TOKENS + off;
    const int bank = Shared16 && (!Tree || Interior) ? (kb >> 5) & 1 : 0;
    const _Float16 *ks = nullptr, *vs = nullptr;
    const KV<DirectQ8> *K = nullptr, *V = nullptr;
    if constexpr (Shared16) {
      if constexpr (SharedQ8) {
        if constexpr (!Interior) prefetch(kb, page);
        if (!Wide || tid < 512)
          stage_tile<false>(tid, packed, nullptr, nullptr, Ksh[bank], Vsh[bank], factors[bank]);
      } else {
        if (!Wide || tid < 512)
          stage_tile<true>(tid, packed, Ksrc, Vsrc, Ksh[bank], Vsh[bank], nullptr);
      }
      if constexpr (Tree && !Interior) {
        // A logical key in this tile can live in the next physical tile.
        // Both are in the reserved 16-write span, even at page/ring wrap.
        if (kb + 32 > pos && kb + 32 < pos + 16) {
          if constexpr (Sliding) {
            const int next = (kb + 32) % ring;
            stage_tile<true>(tid, packed, Kb + next * KV_DIM + kv * HD,
                             Vtp + kv * HD * ring + next, Ksh[1], Vsh[1], nullptr);
          } else {
            PackedTile extra;
            load_tile(extra, tid, kb + 32, ptable[(kb + 32) >> PAGE_SHIFT], kv, Kb, Vtp, Ks, Vs);
            stage_tile<false>(tid, extra, nullptr, nullptr, Ksh[1], Vsh[1], factors[1]);
          }
        }
      }
      lds_barrier();
    } else if constexpr (Verify) {
      #pragma unroll
      for (int i = 0; i < 32 * HD; i += 256 * 8) {
        const int j = i + tid * 8, key = j / HD, dim = j / 32;
        const int col = j % HD, t = j % 32;
        *(vu4*)((_Float16*)Ksh + key * HD + (col ^ kxor(key))) = *(const vu4*)(Ksrc + key * KV_DIM + col);
        *(vu4*)((_Float16*)Vsh + dim * 32 + (t ^ vxor(dim))) = *(const vu4*)(Vsrc + dim * PAGE_TOKENS + t);
      }
      __syncthreads();
      K = (const _Float16*)Ksh;
      V = (const _Float16*)Vsh;
    } else {
      K = Ksrc;
      V = Vsrc;
      if constexpr (IsQ8) {
        ks = Ks + slot * KVH + kv;
        vs = Vs + pagekv * PAGE_TOKENS + off;
      }
    }
    if constexpr (Interior && SharedQ8) {
      const int next = kb + 32;
      if (next < tiles.limit) {
        if (!(next & PAGE_MASK)) {
          page = __builtin_amdgcn_readfirstlane(lookahead);
          peek_page(next);
        }
        prefetch(next, page);
      }
    }
    // Even empty waves have staged their share before this wave-uniform branch.
    const bool active = !Verify || Interior || (kb < end && kb + 32 > lo && lo < end);
    // Each K-scale load covers both KV heads, selected by a byte permutation.
    word2 packed_k[8][2], packed_v[4][2];
    half8 ks0, ks1, vs0, vs1;
    if constexpr (DirectQ8) {
      const auto* pairs = ks - kv + h * 8 * KVH;
      ks0 = q8_scale_pack(pairs, kv);
      ks1 = q8_scale_pack(pairs + 16 * KVH, kv);
      // Issue all 16 packed K loads together. Unpack four pairs per WMMA group.
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const auto* k = K + c * kstride + 16*u + 8*h;
        packed_k[u][0] = *(const word2*)k;
        packed_k[u][1] = *(const word2*)(k + 16 * kstride);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    // A path packs one physical row per logical depth in four bits.
    const bool gather = Tree && !Interior && depth != tok && kb + 32 > pos;
    const uint64_t path = Tree ? reinterpret_cast<const VerifyPosition*>(pos0p)->path[tok] : 0;
    auto source = [&](int key) {
      const int j = kb + key - pos;
      const int physical = (path >> (4 * (j & 15))) & 15;
      return gather && unsigned(j) <= unsigned(depth) ? pos - kb + physical : key;
    };
    const int k0row = source(c), k1row = source(c + 16);
    float8 a = {}, b = {};
    if (active) {
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int col = (16*u + 8*h) ^ (Verify ? kxor(c) : 0);
        const half8 k0 = Shared16 ? Ksh[bank + (k0row >> 5)][v16::kfrag(k0row & 31, 2*u + h)] :
                         DirectQ8 ? unpack8(packed_k[u][0]) : load8<DirectQ8>(K + c * kstride + col);
        const half8 k1 = Shared16 ? Ksh[bank + (k1row >> 5)][v16::kfrag(k1row & 31, 2*u + h)] :
                         DirectQ8 ? unpack8(packed_k[u][1]) : load8<DirectQ8>(K + (c + 16) * kstride + col);
        a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k0, Qf[u], a);
        b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k1, Qf[u], b);
        if constexpr (Interior) {
          // Pin two QK pairs at a time. Otherwise LLVM hoists all 16
          // LDS operands and holds 64 extra VGPRs.
          if (u & 1) asm volatile("" : : "v"(a), "v"(b) : "memory");
        } else if ((u + 1) % (SharedQ8 ? 2 : 4) == 0) __builtin_amdgcn_sched_barrier(0);
      }

      float8 scale0, scale1;
      if constexpr (SharedQ8) {
        scale0 = *(const float8*)&factors[bank][8*h];
        scale1 = *(const float8*)&factors[bank][8*h + 16];
        if (gather) {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            int a = source(8*h+i), b = source(8*h+i+16);
            scale0[i] = factors[a >> 5][a & 31];
            scale1[i] = factors[b >> 5][b & 31];
          }
        }
      }
      // K * Q^T puts keys 8*h+i and 16+8*h+i in head column c.
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if constexpr (IsQ8) {
          a[i] *= SharedQ8 ? scale0[i] : (float)ks0[i] * ATTN_SCALE;
          b[i] *= SharedQ8 ? scale1[i] : (float)ks1[i] * ATTN_SCALE;
          if constexpr (Interior) {
            // The baseline mask materializes each FP32 score. Without it,
            // LLVM can fuse scaling with -nm in verify_exp, even though
            // the max reduction used the rounded product.
            a[i] = r3::keep_f32(a[i]);
            b[i] = r3::keep_f32(b[i]);
          }
        } else {
          a[i] *= ATTN_SCALE;
          b[i] *= ATTN_SCALE;
          if constexpr (Sliding && Verify) {
            a[i] = r3::keep_f32(a[i]);
            b[i] = r3::keep_f32(b[i]);
          }
        }
      }
      // For a shared boundary use the same masks in all active waves.
      // A wave whose own interval covers the tile simply gets all ones.
      const bool full = Interior || (!Shared16 && kb >= lo && kb + 32 <= end);
      mask8 valid0 = {}, valid1 = {};
      if (!full) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int k = kb + h * 8 + i;
          valid0[i] = -(k >= lo && k < end);
          valid1[i] = -(k + 16 >= lo && k + 16 < end);
          if (!valid0[i]) a[i] = -1e30f;
          if (!valid1[i]) b[i] = -1e30f;
        }
      }
      if constexpr (DirectQ8) {
        // Prefetch half the V rows ahead of softmax. Bound live packed data.
        vs0 = *(const half8*)(vs + 8*h);
        vs1 = *(const half8*)(vs + 8*h + 16);
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
          const auto* v = V + (16*d + c) * vstride + 8*h;
          packed_v[d][0] = *(const word2*)v;
          packed_v[d][1] = *(const word2*)(v + 16);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      if constexpr (Interior || Decode) {
        bool reuse = false;
        if constexpr (SharedQ8 && Interior) {
          // Keep the rounded scores intact until the whole wave agrees
          // that m is unchanged and all exponents are safe.
          const float8 da = m - a, db = m - b;
          reuse = prefill_wmma::safe_differences(da, db, m);
          if (reuse) [[likely]] {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              a[i] = __builtin_amdgcn_exp2f(da[i] * -LOG2E);
              b[i] = __builtin_amdgcn_exp2f(db[i] * -LOG2E);
            }
          }
        }
        float sf = 1.f;
        if (!reuse) {
          const float peak = r3_attn_reduce<true>(a, b);
          const float nm = fmaxf(m, peak);
          sf = Decode ? decode_exp(a, b, m, nm) : verify_exp(a, b, m, nm);
          if constexpr (Decode) {
            // Match attention_vt_sk[_q8] for a degenerate tile.
            if (!(peak > -1e29f)) a = b = float8{};
          }
          if (!__all(sf == 1.f)) [[unlikely]] {
            #pragma unroll
            for (int d = 0; d < 8; ++d) O[d] *= sf;
          }
          m = nm;
        }
        l = fmaf(l, sf, r3_attn_reduce<false>(a, b));
      } else {
        const float peak = r3_attn_reduce<true>(a, b);
        const float nm = fmaxf(m, peak);
        const float sf = m > -1e29f ? exp2f((m - nm) * LOG2E) : 0.f;
        l *= sf;
        #pragma unroll
        for (int d = 0; d < 8; ++d) O[d] *= sf;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          a[i] = exp2f((a[i] - nm) * LOG2E);
          b[i] = exp2f((b[i] - nm) * LOG2E);
          if (i & 1) __builtin_amdgcn_sched_barrier(0);
        }
        l += r3_attn_reduce<false>(a, b);
        m = nm;
      }
      const half8 p0 = __builtin_convertvector(a, half8);
      const half8 p1 = __builtin_convertvector(b, half8);
      vu4 keep0, keep1;
      if constexpr ((Shared16 && !Interior) || DirectSlide) {
        if (full) valid0 = valid1 = (mask8)-1;
        // Pack once for all 16 V fragments. Per-half masking otherwise
        // makes LLVM unpack and re-pack every V fragment in the PV loop.
        keep0 = __builtin_bit_cast(vu4, valid0);
        keep1 = __builtin_bit_cast(vu4, valid1);
        asm("" : "+v"(keep0), "+v"(keep1));
      }
      if constexpr (DirectQ8) {
        // Mask stale scales once, before all 16 V fragments.
        if (!full) {
          vs0 = __builtin_bit_cast(half8, __builtin_bit_cast(mask8, vs0) & valid0);
          vs1 = __builtin_bit_cast(half8, __builtin_bit_cast(mask8, vs1) & valid1);
        }
      }
      #pragma unroll
      for (int d = 0; d < 8; ++d) {
        const auto* v = Shared16 ? nullptr : V + (16*d + c) * vstride;
        const int sw = Verify ? vxor(c) : 0;
        half8 v0, v1;
        if constexpr (Shared16) {
          v0 = Vsh[bank][v16::vfrag(16*d + c, h)];
          v1 = Vsh[bank][v16::vfrag(16*d + c, h + 2)];
          if (gather) {
            auto value = [&](int key) {
              const int a = source(key);
              const auto* base = reinterpret_cast<const _Float16*>(&Vsh[a >> 5][v16::vfrag(16*d+c, (a & 31) >> 3)]);
              return base[a & 7];
            };
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              v0[i] = value(8*h+i);
              v1[i] = value(8*h+i+16);
            }
          }
        } else if constexpr (DirectQ8) {
          v0 = (d < 4 ? unpack8(packed_v[d][0]) : load8<true>(v + 8*h)) * vs0;
          v1 = (d < 4 ? unpack8(packed_v[d][1]) : load8<true>(v + 8*h + 16)) * vs1;
        } else {
          v0 = load8<false>(v + (8*h ^ sw));
          v1 = load8<false>(v + ((16 + 8*h) ^ sw));
        }
        // Mask stale values too: a zero probability cannot suppress a NaN.
        if constexpr ((Shared16 && !Interior) || DirectSlide) {
          v0 = __builtin_bit_cast(half8, __builtin_bit_cast(vu4, v0) & keep0);
          v1 = __builtin_bit_cast(half8, __builtin_bit_cast(vu4, v1) & keep1);
        } else if (!DirectQ8 && !full) {
          v0 = __builtin_bit_cast(half8, __builtin_bit_cast(mask8, v0) & valid0);
          v1 = __builtin_bit_cast(half8, __builtin_bit_cast(mask8, v1) & valid1);
        }
        O[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v0, p0, O[d]);
        O[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v1, p1, O[d]);
        if ((d + 1) % (Decode ? 4 : 2) == 0) asm volatile("" : : "v"(O[d-1]), "v"(O[d]) : "memory");
      }
    }
    if constexpr ((Tree && !Interior) || (Verify && !Shared16)) __syncthreads();
  };

  // Verify intervals and page lookups are uniform across the workgroup.
  int kb = first & ~31;
  if constexpr (SharedQ8) {
    for (; kb < stop && kb < tiles.interior; kb += 32)
      tile.template operator()<false>(kb, ptable[kb >> PAGE_SHIFT]);
    if (kb < tiles.limit) {
      prefetch(kb, ptable[kb >> PAGE_SHIFT]);
      // Carry the next mapping in a VGPR, including on a partial first page.
      peek_page(kb);
      do {
        tile.template operator()<true>(kb, next_page);
        kb += 32;
      } while (kb < tiles.limit);
      if constexpr (Tree) __syncthreads();
    }
  }
  if constexpr (DirectSlide) {
    int slot = kb % ring;
    for (; kb < stop; kb += 32) {
      tile.template operator()<false>(kb, slot);
      slot += 32;
      if (slot == ring) slot = 0;
    }
  } else if constexpr (DirectQ8) {
    int page = ptable[kb >> PAGE_SHIFT];
    for (;;) {
      tile.template operator()<false>(kb, page);
      kb += 32;
      if (kb >= stop) break;
      if (!(kb & PAGE_MASK)) page = ptable[kb >> PAGE_SHIFT];
    }
  } else {
    for (; kb < stop; kb += 32)
      tile.template operator()<false>(kb, Sliding ? 0 : ptable[kb >> PAGE_SHIFT]);
  }

  // A wave with no keys still staged tiles for its peers. Its initial m,l
  // mark the split empty, and the merge will never read its previous O.
  const int out_row = split * T * Q_DIM + row;
  if (lo < end) {
    #pragma unroll
    for (int d = 0; d < 8; ++d)
      *(float8*)(pacc + out_row + 16*d) = O[d];
  }
  if (!h) {
    // Derive the scalar slot from the accumulator offset instead of
    // keeping a second per-lane output index live across all three loops.
    const int idx = Shared16 ? out_row >> 7 : (split * T + tok) * HEADS + head;
    pm[idx] = m;
    pl[idx] = l;
  }
}
} // namespace lc

extern "C" __global__ void __launch_bounds__(256, 2)
lc_attn_dec1_fp16(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, false>(Q, Kb, Vtp, nullptr, nullptr, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
lc_attn_dec1_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
    const _Float16* Ks, const _Float16* Vs,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<true, false>(Q, Kb, Vtp, Ks, Vs, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
lc_attn_dec1_slide(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, false, true>(Q, Kb, Vtp, nullptr, nullptr, nullptr, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
lc_attn_ver16_fp16(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, true>(Q, Kb, Vtp, nullptr, nullptr, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(512, 8)
lc_attn_ver16_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
    const _Float16* Ks, const _Float16* Vs,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<true, true>(Q, Kb, Vtp, Ks, Vs, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(512, 8)
lc_attn_ver16_slide(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, true, true>(Q, Kb, Vtp, nullptr, nullptr, nullptr, pacc, pm, pl, pos0p);
}

// One wave per query. The first 16 waves stage KV for all 32 waves.
// Partials are [32 splits][32 tokens][heads][HD] (m/l omit HD).
// Supply double the ver16 scratch and pass T=32 to ver16_merge_gate.
extern "C" __global__ void __launch_bounds__(1024, 1)
lc_attn_ver32_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
    const _Float16* Ks, const _Float16* Vs,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<true, true, false, false, true>(Q, Kb, Vtp, Ks, Vs, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(1024, 1)
lc_attn_ver32_slide(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, true, true, false, true>(Q, Kb, Vtp, nullptr, nullptr, nullptr, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(512, 1)
tree_attn_ver16_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
    const _Float16* Ks, const _Float16* Vs,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<true, true, false, true>(Q, Kb, Vtp, Ks, Vs, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(512, 1)
tree_attn_ver16_slide(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, true, true, true>(Q, Kb, Vtp, nullptr, nullptr, nullptr, pacc, pm, pl, pos0p);
}

// Each lane owns one column for the entire move. Physical indices strictly
// increase along the path, so a forward in-place gather cannot clobber an
// unread source. Include the draft's five residual taps before injection.
extern "C" __global__ void tree_commit(VerifyCache cache, int pos, uint64_t path, int count) {
  const int layer = blockIdx.x, d = threadIdx.x;
  for (int i = 1; i < count; ++i) {
    int src = (path >> (4*i)) & 15;
    if (src == i) continue;
    int a = pos + src, b = pos + i;
    if (layer < 39) {
      int x = a % 2304, y = b % 2304;
      auto* k = cache.slide_k + layer * 2304 * KV_DIM + d;
      auto* v = cache.slide_v + (layer * KV_DIM + d) * 2304;
      k[y * KV_DIM] = k[x * KV_DIM];
      v[y] = v[x];
    } else if (layer < 52) {
      const int f = layer - 39;
      const int pa = cache.pages[f][a >> PAGE_SHIFT], pb = cache.pages[f][b >> PAGE_SHIFT];
      const int x = a & PAGE_MASK, y = b & PAGE_MASK;
      const int sa = pa * PAGE_TOKENS + x, sb = pb * PAGE_TOKENS + y;
      cache.k[f][sb * KV_DIM + d] = cache.k[f][sa * KV_DIM + d];
      cache.v[f][(pb * KV_DIM + d) * PAGE_TOKENS + y] =
          cache.v[f][(pa * KV_DIM + d) * PAGE_TOKENS + x];
      if (d < KVH) {
        cache.ks[f][sb * KVH + d] = cache.ks[f][sa * KVH + d];
        cache.vs[f][(pb * KVH + d) * PAGE_TOKENS + y] =
            cache.vs[f][(pa * KVH + d) * PAGE_TOKENS + x];
      }
    } else {
      auto* col = cache.features + (layer - 52) * KV_DIM + d;
      col[i * H_DIM * 5] = col[src * H_DIM * 5];
    }
  }
}
