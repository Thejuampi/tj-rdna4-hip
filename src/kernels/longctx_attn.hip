#pragma once
#include <type_traits>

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

__device__ __forceinline__ __attribute__((convergent)) void lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template<bool IsQ8, bool Verify>
__device__ __forceinline__ void split_k(
    const float* __restrict__ Q, const KV<IsQ8>* __restrict__ Kb,
    const KV<IsQ8>* __restrict__ Vtp, const _Float16* __restrict__ Ks,
    const _Float16* __restrict__ Vs, const int* __restrict__ ptable,
    float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
    const int* __restrict__ pos0p) {
  static_assert(HD == 128 && KVH == 2 && HEADS == 32 && PAGE_TOKENS == 256);
  constexpr bool DirectQ8 = IsQ8 && !Verify;
  constexpr int T = Verify ? 16 : 1, S = Verify ? 32 : 128;
  constexpr int kstride = Verify ? HD : KV_DIM, vstride = Verify ? 32 : PAGE_TOKENS;
  const int tid = threadIdx.x, c = tid & 15, h = (tid >> 4) & 1;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int id = Verify ? blockIdx.x : blockIdx.x * 8 + wave;
  const int split = id % S, kv = (id / S) & 1;
  const int group = Verify ? (id / (2*S)) * 8 : 0;
  const int tok = Verify ? group + wave : 0;
  const int head = kv * 16 + c;
  const int pos = *pos0p;
  // Both endpoints increase with token index. Stage the union, but retain the
  // original per-token chunking (even when ceil(visible/S) changes mid-group).
  const int chunk = (pos + tok + S) / S;
  const int lo = split * chunk, end = min(pos + tok + 1, lo + chunk);
  const int first = split * ((pos + group + S) / S);
  const int visible = pos + group + (Verify ? 8 : 1);
  const int stop = min(visible, (split + 1) * ((visible + S - 1) / S));
  // Test the unrounded union before staging K/V. In verify, first and stop
  // are common to all eight waves, even across a per-token chunk change.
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
  for (int kb = first & ~31; kb < stop; kb += 32) {
    const int page = ptable[kb >> PAGE_SHIFT], off = kb & PAGE_MASK;
    const int pagekv = page * KVH + kv;
    const int slot = page * PAGE_TOKENS + off;
    const auto* Ksrc = Kb + (int64_t)slot * KV_DIM + kv * HD;
    const auto* Vsrc = Vtp + (int64_t)pagekv * HD * PAGE_TOKENS + off;
    const _Float16 *ks = nullptr, *vs = nullptr;
    if constexpr (IsQ8) {
      ks = Ks + slot * KVH + kv;
      vs = Vs + pagekv * PAGE_TOKENS + off;
    }

    const KV<DirectQ8> *K, *V;
    __shared__ alignas(16) _Float16 Ksh[32][HD], Vsh[HD][32];
    const int vdim = tid / 2, vt = (tid & 1) * 16;
    vu4 vbytes;
    if constexpr (Verify) {
      if constexpr (IsQ8) {
        // One 16-byte load of each tile per thread. Keep V packed across QK.
        const int key = tid / 8, col = (tid & 7) * 16;
        const vu4 kbytes = *(const vu4*)(Ksrc + key * KV_DIM + col);
        vbytes = *(const vu4*)(Vsrc + vdim * PAGE_TOKENS + vt);
        __shared__ alignas(16) _Float16 scales[64];
        if (tid < 32) {
          scales[tid] = ks[tid * KVH];
          scales[32 + tid] = vs[tid];
        }
        ks = scales;
        vs = scales + 32;
        *(half8*)&Ksh[key][col ^ kxor(key)] = unpack8(kbytes.xy);
        *(half8*)&Ksh[key][(col + 8) ^ kxor(key)] = unpack8(kbytes.zw);
        // Publish K and scales. The preceding tile's V readers have now finished.
        lds_barrier();
      } else {
        #pragma unroll
        for (int i = 0; i < 32 * HD; i += 256 * 8) {
          const int j = i + tid * 8, key = j / HD, dim = j / 32;
          const int col = j % HD, t = j % 32;
          *(vu4*)&Ksh[key][col ^ kxor(key)] = *(const vu4*)(Ksrc + key * KV_DIM + col);
          *(vu4*)&Vsh[dim][t ^ vxor(dim)] = *(const vu4*)(Vsrc + dim * PAGE_TOKENS + t);
        }
        __syncthreads();
      }
      K = &Ksh[0][0];
      V = &Vsh[0][0];
    } else {
      K = Ksrc;
      V = Vsrc;
    }

    // Wave-uniform. Even empty waves participate in both workgroup barriers.
    const bool active = kb < end && kb + 32 > lo && lo < end;
    float8 a = {}, b = {};
    if (active) {
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int col = (16*u + 8*h) ^ (Verify ? kxor(c) : 0);
        const half8 k0 = load8<DirectQ8>(K + c * kstride + col);
        const half8 k1 = load8<DirectQ8>(K + (c + 16) * kstride + col);
        a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k0, Qf[u], a);
        b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k1, Qf[u], b);
        if ((u + 1) % (IsQ8 ? 2 : 4) == 0) __builtin_amdgcn_sched_barrier(0);
      }

      // K * Q^T puts keys 8*h+i and 16+8*h+i in head column c.
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int k = h * 8 + i;
        if constexpr (IsQ8) {
          constexpr int stride = Verify ? 1 : KVH;
          a[i] *= (float)ks[k * stride] * ATTN_SCALE;
          b[i] *= (float)ks[(k + 16) * stride] * ATTN_SCALE;
        } else {
          a[i] *= ATTN_SCALE;
          b[i] *= ATTN_SCALE;
        }
      }
    }
    if constexpr (Verify && IsQ8) {
      const int sw = vxor(vdim);
      *(half8*)&Vsh[vdim][vt ^ sw] = unpack8(vbytes.xy) * *(const half8*)(vs + vt);
      *(half8*)&Vsh[vdim][(vt + 8) ^ sw] = unpack8(vbytes.zw) * *(const half8*)(vs + vt + 8);
      // Publish V and retire all K/scale reads before the next tile can overwrite them.
      lds_barrier();
    }
    if (active) {
      const bool full = kb >= lo && kb + 32 <= end;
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
      const float nm = fmaxf(m, r3_attn_reduce<true>(a, b));
      const float sf = m > -1e29f ? exp2f((m - nm) * LOG2E) : 0.f;
      m = nm;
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
      const half8 p0 = __builtin_convertvector(a, half8);
      const half8 p1 = __builtin_convertvector(b, half8);
      half8 vs0, vs1;
      if constexpr (DirectQ8) {
        vs0 = *(const half8*)(vs + 8*h);
        vs1 = *(const half8*)(vs + 8*h + 16);
      }
      #pragma unroll
      for (int d = 0; d < 8; ++d) {
        const auto* v = V + (16*d + c) * vstride;
        const int sw = Verify ? vxor(c) : 0;
        half8 v0 = load8<DirectQ8>(v + (8*h ^ sw));
        half8 v1 = load8<DirectQ8>(v + ((16 + 8*h) ^ sw));
        if constexpr (DirectQ8) {
          v0 *= vs0;
          v1 *= vs1;
        }
        // Mask stale values too: a zero probability cannot suppress a NaN.
        if (!full) {
          v0 = __builtin_bit_cast(half8, __builtin_bit_cast(mask8, v0) & valid0);
          v1 = __builtin_bit_cast(half8, __builtin_bit_cast(mask8, v1) & valid1);
        }
        O[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v0, p0, O[d]);
        O[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v1, p1, O[d]);
        if (d & 1) asm volatile("" : : "v"(O[d-1]), "v"(O[d]) : "memory");
      }
    }
    if constexpr (Verify && !IsQ8) __syncthreads();
  }

  // A wave with no keys still staged tiles for its peers. Its initial m,l
  // mark the split empty, and the merge will never read its previous O.
  if (lo < end) {
    #pragma unroll
    for (int d = 0; d < 8; ++d)
      *(float8*)(pacc + split * T * Q_DIM + row + 16*d) = O[d];
  }
  if (!h) {
    const int idx = (split * T + tok) * HEADS + head;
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
lc_attn_ver16_fp16(const float* Q, const _Float16* Kb, const _Float16* Vtp,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<false, true>(Q, Kb, Vtp, nullptr, nullptr, ptable, pacc, pm, pl, pos0p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
lc_attn_ver16_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
    const _Float16* Ks, const _Float16* Vs,
    const int* ptable, float* pacc, float* pm, float* pl, const int* pos0p) {
  lc::split_k<true, true>(Q, Kb, Vtp, Ks, Vs, ptable, pacc, pm, pl, pos0p);
}

