// One 256-thread block per Glimmer row. Both chains use the same seven
// float4 items per lane, split order, residual contraction and RMS trees.
namespace raw_norm {
// Match rms_norm_add and rms_norm: round y*y first, then contract x, z, w.
__device__ __forceinline__ float squares(float4 v) {
  float xy = fmaf(v.x, v.x, v.y * v.y);
  return fmaf(v.w, v.w, fmaf(v.z, v.z, xy));
}

// Specialize away both the split loop and output type at compile time.
// A patched row already contains sum_partials followed by weight_delta.
template<int T, int Splits, class Out4>
__device__ __forceinline__ void finish(float* __restrict__ x, const float* __restrict__ src,
                                        const float* __restrict__ post, const float* __restrict__ pre,
                                        Out4* __restrict__ out4) {
  static_assert((T == 1 || T == 16 || T == 32) && (Splits == 1 || Splits == 4));
  static_assert(H_DIM == 6656);
  constexpr int n4 = H_DIM / 4, items = (n4 + 255) / 256;
  const int base = T == 1 ? 0 : blockIdx.x * n4;
  const auto* s4 = reinterpret_cast<const float4*>(src) + base;
  const auto* post4 = reinterpret_cast<const float4*>(post);
  const auto* pre4 = reinterpret_cast<const float4*>(pre);
  auto* x4 = reinterpret_cast<float4*>(x) + base;
  // Disjoint slots keep the two reductions independent across waves.
  __shared__ float partial[2][8];
  float4 values[items], residual[items], scale[items];
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 v = s4[i];
      // Same initialization and ordered FP32 additions as sum_partials.
      #pragma unroll
      for (int s = 1; s < Splits; ++s) {
        float4 p = s4[i + s * T * n4];
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
      values[j] = v;
      ss += raw_norm::squares(v);
    }
  }
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      residual[j] = x4[i];
      scale[j] = post4[i];
    }
  }
  const float inv = rsqrtf(raw_norm::sum(ss, partial[0]) / (float)H_DIM + 1e-8f);
  float rr = 0.f;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 a = residual[j], s = values[j], w = scale[j];
      float4 r = {fmaf(s.x * inv, 1.f + w.x, a.x), fmaf(s.y * inv, 1.f + w.y, a.y),
                  fmaf(s.z * inv, 1.f + w.z, a.z), fmaf(s.w * inv, 1.f + w.w, a.w)};
      x4[i] = r;
      values[j] = r;
      rr += raw_norm::squares(r);
      scale[j] = pre4[i];
    }
  }
  const float norm = rsqrtf(raw_norm::sum(rr, partial[1]) / (float)H_DIM + 1e-5f);
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 v = values[j], w = scale[j];
      float4 z = {v.x * norm * (1.f + w.x), v.y * norm * (1.f + w.y),
                  v.z * norm * (1.f + w.z), v.w * norm * (1.f + w.w)};
      if constexpr (T != 1) {
        // Round to FP32 before f32_to_f16_plain's conversion.
        out4[base + i] = {(_Float16)r3::keep_f32(z.x), (_Float16)r3::keep_f32(z.y),
                          (_Float16)r3::keep_f32(z.z), (_Float16)r3::keep_f32(z.w)};
      } else {
        out4[i] = z;
      }
    }
  }
}
} // namespace raw_norm

// Keep the one-token fast path independent. Inlining the common helper
// changes branches and waits on the original 631-launch graph.
extern "C" __global__ void __launch_bounds__(256)
raw_norm_split4(float* __restrict__ x, const float* __restrict__ src,
                const float* __restrict__ post, const float* __restrict__ pre,
                float* __restrict__ out) {
  static_assert(H_DIM == 6656);
  constexpr int n4 = H_DIM / 4, items = (n4 + 255) / 256;
  const auto* s4 = reinterpret_cast<const float4*>(src);
  const auto* post4 = reinterpret_cast<const float4*>(post);
  const auto* pre4 = reinterpret_cast<const float4*>(pre);
  auto* x4 = reinterpret_cast<float4*>(x);
  auto* out4 = reinterpret_cast<float4*>(out);
  // Disjoint slots keep the two reductions independent across waves.
  __shared__ float partial[2][8];
  float4 values[items], residual[items], scale[items];
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 v = s4[i];
      // Same initialization and ordered FP32 additions as sum_partials.
      #pragma unroll
      for (int s = 1; s < 4; ++s) {
        float4 p = s4[i + s * n4];
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
      values[j] = v;
      ss += raw_norm::squares(v);
    }
  }
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      residual[j] = x4[i];
      scale[j] = post4[i];
    }
  }
  const float inv = rsqrtf(raw_norm::sum(ss, partial[0]) / (float)H_DIM + 1e-8f);
  float rr = 0.f;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 a = residual[j], s = values[j], w = scale[j];
      float4 r = {fmaf(s.x * inv, 1.f + w.x, a.x), fmaf(s.y * inv, 1.f + w.y, a.y),
                  fmaf(s.z * inv, 1.f + w.z, a.z), fmaf(s.w * inv, 1.f + w.w, a.w)};
      x4[i] = r;
      values[j] = r;
      rr += raw_norm::squares(r);
      scale[j] = pre4[i];
    }
  }
  const float norm = rsqrtf(raw_norm::sum(rr, partial[1]) / (float)H_DIM + 1e-5f);
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 v = values[j], w = scale[j];
      out4[i] = {v.x * norm * (1.f + w.x), v.y * norm * (1.f + w.y),
                 v.z * norm * (1.f + w.z), v.w * norm * (1.f + w.w)};
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
ver16_norm_split4(float* __restrict__ x, const float* __restrict__ src,
                  const float* __restrict__ post, const float* __restrict__ pre, r3::half4* __restrict__ out) {
  raw_norm::finish<16, 4>(x, src, post, pre, out);
}

extern "C" __global__ void __launch_bounds__(256)
ver32_norm_split4(float* __restrict__ x, const float* __restrict__ src,
                  const float* __restrict__ post, const float* __restrict__ pre, r3::half4* __restrict__ out) {
  raw_norm::finish<32, 4>(x, src, post, pre, out);
}

extern "C" __global__ void __launch_bounds__(256)
raw_norm_delta(float* __restrict__ x, const float* __restrict__ src,
               const float* __restrict__ post, const float* __restrict__ pre, float4* __restrict__ out) {
  raw_norm::finish<1, 1>(x, src, post, pre, out);
}

extern "C" __global__ void __launch_bounds__(256)
ver16_norm_delta(float* __restrict__ x, const float* __restrict__ src,
                 const float* __restrict__ post, const float* __restrict__ pre, r3::half4* __restrict__ out) {
  raw_norm::finish<16, 1>(x, src, post, pre, out);
}

extern "C" __global__ void __launch_bounds__(256)
ver32_norm_delta(float* __restrict__ x, const float* __restrict__ src,
                 const float* __restrict__ post, const float* __restrict__ pre, r3::half4* __restrict__ out) {
  raw_norm::finish<32, 1>(x, src, post, pre, out);
}

// One argmax per grid row. Every lane, wave and block covers a contiguous interval of
// increasing IDs. The first lane matching the maximum wins all ties.
namespace raw_pick {
struct alignas(8) Pick {
  float score = -INFINITY;
  int id = -1;
  __device__ __forceinline__ void visit(float v, int i) {
    if (v > score) { score = v; id = i; }  // Ignore NaNs and -infinity.
  }
};

template<bool Final>
__device__ __forceinline__ void reduce(Pick p, Pick* parts, int* ids, float* values) {
  const int tid = threadIdx.x;
  // visit() discards NaNs. Maximum needs no NaN repair on the shuffle
  // results. Read both fields of the winning lane with one LDS load.
  __shared__ uint64_t winners[8];
  auto max8 = [](float v) {
    v = __builtin_elementwise_maximum(v, pre16_xor<0x161>(v));
    v = __builtin_elementwise_maximum(v, pre16_xor<0x162>(v));
    return __builtin_elementwise_maximum(v, pre16_xor<0x164>(v));
  };
  float m = max8(p.score);
  m = __builtin_elementwise_maximum(m, pre16_xor<0x168>(m));
  m = __builtin_elementwise_maximum(m, attn_xor16(m));
  const int first = __ffs((unsigned)__ballot(p.score == m)) - 1;
  if ((tid & 31) == first) {
    winners[tid >> 5] = __builtin_bit_cast(uint64_t, p); // Preserve signed zero.
  }
  lc::lds_barrier();
  if (tid < 32) {
    uint64_t pair = winners[tid & 7];
    asm("" : "+v"(pair)); // Keep the ID load out of the final divergent branch.
    Pick w = __builtin_bit_cast(Pick, pair);
    float v = w.score;
    int winner = __ffs((unsigned)__ballot(v == max8(v))) - 1;
    if (tid == winner) {
      int id = w.id;
      if constexpr (Final) {
        ids[0] = id;
        values[0] = v;
      } else {
        parts[blockIdx.x] = {v, id};
      }
    }
  }
}
} // namespace raw_pick

// The graph launches ceil(n/1024) groups of 256, then one group of 256.
extern "C" __global__ void __launch_bounds__(256)
raw_pick_blocks(const float* __restrict__ scores, raw_pick::Pick* __restrict__ parts, int n) {
  scores += blockIdx.y * n;
  parts += blockIdx.y * gridDim.x;
  int i = 1024 * blockIdx.x + 4 * threadIdx.x;
  raw_pick::Pick p{};
  if (i + 3 < n) {
    float4 v = *reinterpret_cast<const float4*>(scores + i);
    p.visit(v.x, i);
    p.visit(v.y, i + 1);
    p.visit(v.z, i + 2);
    p.visit(v.w, i + 3);
  } else {
    for (; i < n; ++i) p.visit(scores[i], i);
  }
  raw_pick::reduce<false>(p, parts, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
raw_pick_final(const raw_pick::Pick* __restrict__ parts, int* __restrict__ ids,
               float* __restrict__ values, int blocks) {
  parts += blockIdx.y * blocks;
  raw_pick::Pick p{};
  if (threadIdx.x < blocks) p = parts[threadIdx.x];
  raw_pick::reduce<true>(p, nullptr, ids + blockIdx.y, values + blockIdx.y);
}

#include "../sample_topk.h"

// Sampled verify16 only. Each tile keeps its best 129 entries. No discarded
// entry can reach global rank 129, so the second pass sees the exact cutoff.
namespace rdna4::topk {
struct Scratch {
  unsigned bins[8][257]; // stripe hot exponent buckets across LDS banks
  unsigned waves[8];
  Bucket chosen;
  unsigned cursor;
};

template<int N>
struct Histogram {
  Scratch* s;
  uint64_t keys[N];

  __device__ __forceinline__ Bucket operator()(Cut cut, int shift, unsigned rank) {
    const unsigned tid = threadIdx.x, lane = tid & 31;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s->bins[i][tid] = 0;
    lc::lds_barrier();
    #pragma unroll
    for (int j = 0; j < N; ++j) {
      if (cut.matches(keys[j]))
        atomicAdd(&s->bins[tid & 7][(keys[j] >> shift) & 255], 1u);
    }
    lc::lds_barrier();
    // One lane per byte value, high to low. The two-level scan gives the
    // number of strictly better keys before this bin.
    const unsigned digit = 255 - tid;
    unsigned count = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) count += s->bins[i][digit];
    unsigned sum = count;
    #pragma unroll
    for (unsigned d = 1; d < 32; d <<= 1) {
      const unsigned prev = __shfl_up_sync(0xffffffffull, sum, d);
      if (lane >= d) sum += prev;
    }
    if (lane == 31) s->waves[tid >> 5] = sum;
    lc::lds_barrier();
    unsigned above = sum - count;
    #pragma unroll
    for (int i = 0; i < 7; ++i)
      if ((tid >> 5) > i) above += s->waves[i];
    if (above < rank && rank <= above + count) s->chosen = {digit, above, count};
    lc::lds_barrier();
    return s->chosen;
  }
};

template<bool Final>
__device__ __forceinline__ void extract(const float* raw, Entry* parts, Batch* out) {
  constexpr int n = Final ? tiles * keep : tile;
  constexpr int items = (n + threads - 1) / threads;
  static_assert(items <= 32);
  const int tid = threadIdx.x, row = blockIdx.y, start = blockIdx.x * tile;
  __shared__ Scratch s;
  if (!tid) s.cursor = 0;
  Histogram<items> hist;
  hist.s = &s;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    const int i = tid + j * threads;
    uint64_t k = 0; // padding sorts below every real key, including -inf
    if constexpr (Final) {
      if (i < n) {
        Entry e = parts[row * n + i];
        k = key(e.raw, e.id);
      }
    } else {
      if (start + i < VOCAB) k = key(raw[row * VOCAB + start + i], start + i);
    }
    hist.keys[j] = k;
  }
  const Cut cut = select(hist);
  // Order within the compact list is immaterial. The host restores token-ID
  // order before the original Sampler applies its FP32-softcapped tie break.
  unsigned selected = 0;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    if (cut.take(hist.keys[j], Final)) selected |= 1u << j;
    if constexpr (Final) {
      if (cut.matches(hist.keys[j])) out->row[row].excluded = parts[row * n + tid + j * threads].raw;
    }
  }
  unsigned dst = selected ? atomicAdd(&s.cursor, unsigned(__popc(selected))) : 0;
  while (selected) {
    const int i = tid + (__ffs(selected) - 1) * threads;
    if constexpr (Final) out->row[row].store(dst++, parts[row * n + i]);
    else parts[(row * tiles + blockIdx.x) * keep + dst++] = {raw[row * VOCAB + start + i], start + i};
    selected &= selected - 1;
  }
}
} // namespace rdna4::topk

extern "C" __global__ void __launch_bounds__(256)
sample_top128_tiles(const float* raw, rdna4::topk::Entry* parts) {
  rdna4::topk::extract<false>(raw, parts, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
sample_top128_rows(rdna4::topk::Entry* parts, rdna4::topk::Batch* out) {
  rdna4::topk::extract<true>(nullptr, parts, out);
}

static __device__ __forceinline__ float softcap_dev(float x) {
  return rdna4::SOFTCAP * tanhf((x * rdna4::SOFTMULT) / rdna4::SOFTCAP);
}

static __device__ __forceinline__ void sample_exp_sum_impl(
    const float* __restrict__ raw, const rdna4::topk::Batch* __restrict__ batch,
    float inv_temp, float* __restrict__ out_parts) {
  using namespace rdna4;
  constexpr int kSplits = 4, kChunk = VOCAB / kSplits;
  static_assert(kChunk * kSplits == VOCAB);
  const int split = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  __shared__ float sm[8];
  __shared__ int snan[8];
  // topk::key ranks NaNs first, so the compact row also detects any NaN.
  if (tid < topk::width) {
    const float x = batch->row[row].raw[tid];
    float m = softcap_dev(x);
    int any_nan = isnan(x);
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
      m = fmaxf(m, __shfl_xor(m, d, 32));
      any_nan |= __shfl_xor(any_nan, d, 32);
    }
    if (!lane) { sm[wave] = m; snan[wave] = any_nan; }
  }
  lc::lds_barrier();
  if (!tid) {
    sm[0] = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    snan[0] |= snan[1] | snan[2] | snan[3];
  }
  lc::lds_barrier();
  const float max_sc = sm[0];
  const int bad = snan[0];
  lc::lds_barrier(); // All waves must read the maximum before reusing sm.
  if (isnan(max_sc) || !isfinite(max_sc) || !(inv_temp > 0.0f) || bad) {
    if (!tid) out_parts[row * kSplits + split] = NAN;
    return;
  }

  const float sc_cut = max_sc - 30.0f / inv_temp;
  const float x_cut = sc_cut <= -SOFTCAP + 1e-4f ? -1e30f :
                      sc_cut >= SOFTCAP - 1e-4f ? 1e30f :
                      atanhf(sc_cut / SOFTCAP) * (SOFTCAP / SOFTMULT) - 1e-3f;
  // Each float4 carries four original stride-256 sums. Preserve both
  // the scalar addition order and the descending XOR reduction tree.
  static_assert(kChunk % 4 == 0);
  if (tid < 64) {
    const auto* data = reinterpret_cast<const float4*>(raw + size_t(row) * VOCAB + split * kChunk);
    float acc[4] = {};
    for (int i = tid; i < kChunk / 4; i += 64) {
      const float4 v = data[i];
      const float xs[] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        if (xs[j] >= x_cut) acc[j] += expf((softcap_dev(xs[j]) - max_sc) * inv_temp);
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] += __shfl_xor(acc[j], d, 32);
    if (!(tid & 7)) sm[tid >> 3] = (acc[0] + acc[2]) + (acc[1] + acc[3]);
  }
  lc::lds_barrier();
  if (!tid) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += sm[i];
    out_parts[row * kSplits + split] = sum;
  }
}

extern "C" __global__ void __launch_bounds__(256)
sample_exp_sum(const float* __restrict__ raw, const rdna4::topk::Batch* __restrict__ batch,
               float inv_temp, float* __restrict__ out_parts) {
  sample_exp_sum_impl(raw, batch, inv_temp, out_parts);
}

extern "C" __global__ void __launch_bounds__(256)
sample_exp_sum_dev(const float* __restrict__ raw, const rdna4::topk::Batch* __restrict__ batch,
                   const float* __restrict__ inv_temp_ptr, float* __restrict__ out_parts) {
  const float inv_temp = *inv_temp_ptr;
  if (!(inv_temp > 0.0f)) return;
  sample_exp_sum_impl(raw, batch, inv_temp, out_parts);
}

#include "../selector.h"

namespace rdna4::selector {
template<bool Final>
__device__ __forceinline__ void extract_top16(const float* raw, topk::Entry* parts, topk::Entry* out) {
  constexpr int n = Final ? topk::tiles * kTopK : topk::tile;
  constexpr int items = (n + topk::threads - 1) / topk::threads;
  static_assert(items <= 32);
  const int tid = threadIdx.x, row = blockIdx.y, start = blockIdx.x * topk::tile;
  __shared__ topk::Scratch s;
  if (!tid) s.cursor = 0;
  topk::Histogram<items> hist;
  hist.s = &s;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    const int i = tid + j * topk::threads;
    uint64_t k = 0; // strictly below every valid topk::key
    if constexpr (Final) {
      if (i < n) {
        const topk::Entry e = parts[row * n + i];
        k = topk::key(e.raw, e.id);
      }
    } else {
      if (start + i < VOCAB) k = topk::key(raw[row * VOCAB + start + i], start + i);
    }
    hist.keys[j] = k;
  }
  const topk::Cut cut = topk::select_k(hist, unsigned(kTopK));
  unsigned selected = 0;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    if (cut.take(hist.keys[j], false)) selected |= 1u << j;
  }
  unsigned dst = selected ? atomicAdd(&s.cursor, unsigned(__popc(selected))) : 0;
  while (selected) {
    const int i = tid + (__ffs(selected) - 1) * topk::threads;
    if (dst < unsigned(kTopK)) {
      if constexpr (Final) out[row * kTopK + dst] = parts[row * n + i];
      else parts[(row * topk::tiles + blockIdx.x) * kTopK + dst] = {raw[row * VOCAB + start + i], start + i};
    }
    ++dst;
    selected &= selected - 1;
  }
}
} // namespace rdna4::selector

extern "C" __global__ void __launch_bounds__(256)
draft_top16_tiles(const float* raw, rdna4::topk::Entry* parts) {
  rdna4::selector::extract_top16<false>(raw, parts, nullptr);
}

extern "C" __global__ void __launch_bounds__(256)
draft_top16_rows(const rdna4::topk::Entry* parts, rdna4::topk::Entry* out) {
  rdna4::selector::extract_top16<true>(nullptr, const_cast<rdna4::topk::Entry*>(parts), out);
}

// Consume the ordered Q[4], K[26], V[26] and gate[4] split planes directly.
// Each group owns one Q or K head, or 128 float4s of the gate.
namespace raw_in {
static_assert(HD == 128 && Q_DIM == 4096 && KV_DIM == 256);
constexpr int ring = 2304;

__device__ __forceinline__ float reduce4(const float* p) {
  return ((p[0] + p[Q_DIM]) + p[2 * Q_DIM]) + p[3 * Q_DIM];
}

// Full layers write paged Q8 keys and values. Sliding layers rotate
// adjacent lanes and write a transposed FP16 value ring.
template<bool Full>
__device__ __forceinline__ void finish(
    const float* p, float* q, float* gate, int8_t* fk, int8_t* fv, _Float16* ks, _Float16* vs,
    const int* pt, _Float16* sk, _Float16* sv, const float* invf, const int* pos, float qs) {
  int head = blockIdx.x, d = threadIdx.x;
  if (head >= HEADS + KVH) {
    int i = (head - HEADS - KVH) * HD + d;
    const auto* in = reinterpret_cast<const r6::f4*>(p + 4 * Q_DIM + 2 * 26 * KV_DIM);
    reinterpret_cast<r6::f4*>(gate)[i] = r6::sum4<Q_DIM / 4>(in + i);
    return;
  }
  const bool query = head < HEADS;
  int i = (query ? head : (head - HEADS)) * HD + d;
  const float* pk = p + 4 * Q_DIM;
  float val = query ? reduce4(p + i) : r6::sum26<KV_DIM>(pk + i);
  float v = query ? 0.f : r6::sum26<KV_DIM>(pk + 26 * KV_DIM + i);
  if constexpr (Full) {
    write_full_q8(q, val, v, fk, fv, ks, vs, pt, pos, qs, 0, head);
  } else {
    float ss = qk_squares_128(val);
    float scale = query ? qs : 1.f;
    float n = val * (scale / sqrtf(ss * (1.f / HD) + 1e-5f));
    float a = (float)*pos * invf[d >> 1];
    float other = pre16_xor<0x161>(n);
    float c = cosf(a), s = sinf(a);
    // Match qk_norm_rope_kv_write. Contracting either product changes logits.
    float ca = r3::keep_f32(n * c), sn = r3::keep_f32(other * s);
    n = (d & 1) ? ca + sn : ca - sn;
    if (query) {
      q[i] = n;
    } else {
      int slot = *pos % ring;
      sk[slot * KV_DIM + i] = (_Float16)n;
      sv[i * ring + slot] = (_Float16)v;
    }
  }
}
} // namespace raw_in

extern "C" __global__ void __launch_bounds__(128)
raw_input_full(const float* p, float* q, float* gate, int8_t* k, int8_t* v, _Float16* ks, _Float16* vs,
               const int* pt, const int* pos, float qs) {
  raw_in::finish<true>(p, q, gate, k, v, ks, vs, pt, nullptr, nullptr, nullptr, pos, qs);
}

extern "C" __global__ void __launch_bounds__(128)
raw_input_slide(const float* p, float* q, float* gate, _Float16* k, _Float16* v,
                const float* invf, const int* pos, float qs) {
  raw_in::finish<false>(p, q, gate, nullptr, nullptr, nullptr, nullptr, nullptr, k, v, invf, pos, qs);
}
