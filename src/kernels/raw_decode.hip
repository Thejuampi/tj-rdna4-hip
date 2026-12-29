// One 256-thread block per Glimmer row. Both chains use the same seven
// float4 items per lane, split order, residual contraction and RMS trees.
namespace raw_norm {
// Match rms_norm_add and rms_norm: round y*y first, then contract x, z, w.
__device__ __forceinline__ float squares(float4 v) {
  float xy = fmaf(v.x, v.x, v.y * v.y);
  return fmaf(v.w, v.w, fmaf(v.z, v.z, xy));
}

__device__ __forceinline__ __attribute__((convergent))
float sum(float ss, float* partial) {
  const int tid = threadIdx.x;
  float wave = wave32_sum_xor(ss);
  if ((tid & 31) == 0) partial[tid >> 5] = wave;
  lc::lds_barrier();

  // Replicate the original wave-zero tree in every wave. Only lane zero
  // supplies the answer, so the final LDS store and barrier disappear.
  float v = partial[tid & 7];
  v += pre16_xor<0x164>(v);
  v += pre16_xor<0x162>(v);
  v += pre16_xor<0x161>(v);
  return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
}

// Keep the one-token kernel below independent. Inlining a shared T=1/16
// specialization adds branches and waits to the captured decode1 graph.
__device__ __forceinline__ void verify_split4(float* __restrict__ x, const float* __restrict__ src,
                                              const float* __restrict__ post, const float* __restrict__ pre,
                                              r3::half4* __restrict__ out4) {
  constexpr int T = 16;
  static_assert(H_DIM == 6656);
  constexpr int n4 = H_DIM / 4, items = (n4 + 255) / 256;
  const int base = blockIdx.x * n4;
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
      for (int s = 1; s < 4; ++s) {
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
      // Materialize the four FP32 products before f32_to_f16_plain's rounding.
      out4[base + i] = {(_Float16)r3::keep_f32(z.x), (_Float16)r3::keep_f32(z.y),
                        (_Float16)r3::keep_f32(z.z), (_Float16)r3::keep_f32(z.w)};
    }
  }
}
} // namespace raw_norm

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
  raw_norm::verify_split4(x, src, post, pre, out);
}

// T=1 argmax. Every lane, wave and block covers a contiguous interval of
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
  __shared__ float scores[8];
  __shared__ int indices[8];
  float m = softmax_row_max(p.score);
  m = fmaxf(m, attn_xor16(m));
  const int first = __ffs((unsigned)__ballot(p.score == m)) - 1;
  if ((tid & 31) == first) {
    scores[tid >> 5] = p.score;  // Keep the selected score's original zero sign.
    indices[tid >> 5] = p.id;
  }
  lc::lds_barrier();
  if (tid < 32) {
    float v = scores[tid & 7];
    float top = fmaxf(v, pre16_xor<0x161>(v));
    top = fmaxf(top, pre16_xor<0x162>(top));
    top = fmaxf(top, pre16_xor<0x164>(top));
    int winner = __ffs((unsigned)__ballot(v == top)) - 1;
    if (tid == winner) {
      int id = indices[tid & 7];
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
  raw_pick::Pick p{};
  if (threadIdx.x < blocks) p = parts[threadIdx.x];
  raw_pick::reduce<true>(p, nullptr, ids, values);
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
    // Replicate the original stride 64, 32, 16, 8, 4, 2, 1 tree in each wave.
    __shared__ float sh[HD];
    sh[d] = val * val;
    lc::lds_barrier();
    int u = d & 31;
    float ss = (sh[u] + sh[u + 64]) + (sh[u + 32] + sh[u + 96]);
    ss += attn_xor16(ss);
    ss += pre16_xor<0x168>(ss);
    ss += pre16_xor<0x164>(ss);
    ss += pre16_xor<0x162>(ss);
    ss += pre16_xor<0x161>(ss);
    ss = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, ss)));
    float scale = query ? qs : 1.f;
    float n = val * (scale / sqrtf(ss * (1.f / HD) + 1e-5f));
    float a = (float)*pos * invf[d >> 1];
    float other = __shfl_xor_sync(0xffffffffull, n, 1);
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
