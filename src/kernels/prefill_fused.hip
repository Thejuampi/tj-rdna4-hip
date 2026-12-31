// GGUF prefill and small-batch consumers. The host checks all layer shapes.
namespace r3 {
using half4 = _Float16 __attribute__((ext_vector_type(4)));
constexpr int n4 = H_DIM / 4;
constexpr int items = (n4 + 255) / 256;
constexpr int splits = 13;
constexpr int plane = 256 * KV_DIM;
static_assert(H_DIM == 6656 && 2 * splits * plane == 256 * H_DIM);

// Match the contraction in rms_norm and rms_norm_add. Round y*y first,
// then accumulate x, z and w, before adding this float4 to the lane sum.
__device__ __forceinline__ float squares(float4 v) {
  float xy = fmaf(v.x, v.x, v.y * v.y);
  return fmaf(v.w, v.w, fmaf(v.z, v.z, xy));
}

__device__ __forceinline__ float load_row(const float4* row, float4 (&v)[items]) {
  float ss = 0.f;
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      v[j] = row[i];
      ss += squares(v[j]);
    }
  }
  return ss;
}

__device__ __forceinline__ void norm_pack(const float4 (&v)[items], float ss,
                                          const float4* pre, half4* packed, half4* plain) {
  int t = blockIdx.x;
  float inv = rsqrtf(block_reduce_sum_shfl(ss) / (float)H_DIM + 1e-5f);
  #pragma unroll
  for (int j = 0; j < items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < n4) {
      float4 r = v[j], w = pre[i];
      half4 z = {(_Float16)keep_f32(r.x * inv * (1.f + w.x)), (_Float16)keep_f32(r.y * inv * (1.f + w.y)),
                 (_Float16)keep_f32(r.z * inv * (1.f + w.z)), (_Float16)keep_f32(r.w * inv * (1.f + w.w))};
      // Each packed256 half8 consists of two adjacent, aligned half4 stores.
      int k = 4 * i;
      int frag = ((k >> 4) * 16 + (t >> 4)) * 32 + 16 * ((k >> 3) & 1) + (t & 15);
      packed[2 * frag + (i & 1)] = z;
      if (plain) plain[t * n4 + i] = z;
    }
  }
}
} // namespace r3

extern "C" __global__ void __launch_bounds__(256)
r3_norm_pack256(const float4* __restrict__ x, const float4* __restrict__ pre,
                r3::half4* __restrict__ packed, r3::half4* __restrict__ plain) {
  float4 v[r3::items];
  float ss = r3::load_row(x + blockIdx.x * r3::n4, v);
  r3::norm_pack(v, ss, pre, packed, plain);
}

extern "C" __global__ void __launch_bounds__(256)
r3_add_norm_pack256(float4* __restrict__ x, const float4* __restrict__ src,
                    const float4* __restrict__ post, const float4* __restrict__ pre,
                    r3::half4* __restrict__ packed, r3::half4* __restrict__ plain) {
  int base = blockIdx.x * r3::n4;
  float4 v[r3::items];
  float ss = r3::load_row(src + base, v);
  float inv = rsqrtf(block_reduce_sum_shfl(ss) / (float)H_DIM + 1e-8f);
  float rr = 0.f;
  #pragma unroll
  for (int j = 0; j < r3::items; ++j) {
    int i = threadIdx.x + 256 * j;
    if (i < r3::n4) {
      float4 a = x[base + i], s = v[j], w = post[i];
      float4 r = {fmaf(s.x * inv, 1.f + w.x, a.x), fmaf(s.y * inv, 1.f + w.y, a.y),
                  fmaf(s.z * inv, 1.f + w.z, a.z), fmaf(s.w * inv, 1.f + w.w, a.w)};
      x[base + i] = r;
      v[j] = r;
      rr += r3::squares(r);
    }
  }
  // All waves must have read the partials before the second reduction reuses it.
  ggml_hip::pre64_lds_barrier();
  r3::norm_pack(v, rr, pre, packed, plain);
}

// Eight K64 tiles per split, with the original 26-superblock R16 row stride.
// Each wave produces 16 rows x K32 and consumes all 64 rows for 32 tokens.
extern "C" __global__ void __launch_bounds__(256, 1)
r3_q8_kv256(const _Float16* __restrict__ packed, const uint8_t* __restrict__ wK,
            const uint8_t* __restrict__ wV, float* __restrict__ partials) {
  using namespace ggml_hip;
  __shared__ half8 ash[2][64][8];
  int j = blockIdx.x >> 2, b = blockIdx.x & 3, s = blockIdx.y;
  int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  int lane = tid & 31, c = lane & 15, h = lane >> 4;
  int row = 16 * (wave & 3) + c;
  constexpr int group_words = 16 * (sb256_bytes<8>() / sizeof(uint16_t));
  int group = (4 * b + (wave & 3)) * 26 + 2 * s;
  const uint16_t* first = reinterpret_cast<const uint16_t*>(j ? wV : wK) + group * group_words;
  LaneBlock lo = load_lane_r16<8>(first, h, c, wave >> 2);
  LaneBlock hi = load_lane_r16<8>(first + group_words, h, c, wave >> 2);
  auto produce = [&](int tile) {
    int q = tile & 3;
    auto store = [&](int u, half8 a) {
      int k8 = 2 * (u - 4 * q) + h;
      ash[tile & 1][row][k8 ^ (row & 7)] = a;
    };
    lane_ib_r16<8, true>(first + (tile >> 2) * group_words, tile < 4 ? lo : hi,
                         q, wave >> 2, h, c, nullptr, store, true);
  };

  float8 acc[4][2] = {};
  const half8* wave_b = reinterpret_cast<const half8*>(packed) + 64 * wave + lane;
  produce(0);
  #pragma unroll
  for (int tile = 0; tile < 8; ++tile) {
    int k16 = 32 * s + 4 * tile;
    half8 B[4][2];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      B[u][0] = wave_b[(k16 + u) * 512];
      B[u][1] = wave_b[(k16 + u) * 512 + 32];
    }
    // Publish this bank and retire the previous bank before refilling it.
    pre64_lds_barrier();
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      if (u) __builtin_amdgcn_sched_barrier(0);
      if (u == 2 && tile < 7) produce(tile + 1);
      int swz = (2 * u + h) ^ (c & 7);
      #pragma unroll
      for (int m = 0; m < 4; ++m) {
        half8 A = ash[tile & 1][16 * m + c][swz];
        #pragma unroll
        for (int n = 0; n < 2; ++n)
          acc[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B[u][n], A, acc[m][n]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  }

  float* out = partials + (j * r3::splits + s) * r3::plane + 64 * b + c;
  #pragma unroll
  for (int m = 0; m < 4; ++m) {
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int t = 32 * wave + 16 * n + 8 * h + i;
        out[t * KV_DIM + 16 * m] = acc[m][n][i];
      }
    }
  }
}

namespace r3 {
// Verify16 always writes the sliding ring here. Keep the original prefill256
// writers below in their own entry points to preserve their generated ISA.
template<bool Tree = false>
__device__ __forceinline__ void write_slide(
    float* q, float val, float v, _Float16* kpool, _Float16* vtp,
    const float* invf, const int* pos0p, int wphys, float q_scale, int t, int head) {
  int d = threadIdx.x;
  int p = *pos0p + t;
  int col = (head - HEADS) * HD + d;

  float ss = qk_squares_128(val);
  float scale = head < HEADS ? q_scale : 1.f;
  float normed = val * (scale / sqrtf(ss * (1.f / HD) + 1e-5f));
  // GGUF sliding RoPE pairs adjacent lanes within each 16-lane row.
  // K/V use physical slots even when several nodes share a RoPE depth.
  int rope_pos = p;
  if constexpr (Tree) rope_pos = *pos0p + reinterpret_cast<const VerifyPosition*>(pos0p)->depth[t];
  float ang = (float)rope_pos * invf[d >> 1];
  float c = cosf(ang), s = sinf(ang);
  float part = pre16_xor<0x161>(normed);
  float a = r3::keep_f32(normed * c), b = r3::keep_f32(part * s);
  normed = (d & 1) ? (a + b) : (a - b);

  if (head < HEADS) {
    q[t * Q_DIM + head * HD + d] = normed;
  } else {
    int slot = p % wphys;
    kpool[slot * KV_DIM + col] = (_Float16)normed;
    vtp[col * wphys + slot] = (_Float16)v;
  }
}
} // namespace r3

extern "C" __global__ void __launch_bounds__(128)
r3_qk_write256(float* __restrict__ q, const float* __restrict__ partials,
               _Float16* __restrict__ kpool, _Float16* __restrict__ vtp,
               const int* __restrict__ ptable, const float* __restrict__ invf,
               const int* __restrict__ pos0p, int wphys, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34, d = threadIdx.x;
  int p = *pos0p + t;
  int col = (head - HEADS) * HD + d;
  float val, v = 0.f;
  if (head < HEADS) {
    val = q[t * Q_DIM + head * HD + d];
  } else {
    const float* kp = partials + t * KV_DIM + col;
    const float* vp = kp + r3::splits * r3::plane;
    // Preserve sum_partials' split-zero initialization and ordered FP32 adds.
    val = kp[0];
    v = vp[0];
    #pragma unroll
    for (int s = 1; s < r3::splits; ++s) {
      val += kp[s * r3::plane];
      v += vp[s * r3::plane];
    }
  }

  float ss = qk_squares_128(val);
  float scale = head < HEADS ? q_scale : 1.f;
  float normed = val * (scale / sqrtf(ss * (1.f / HD) + 1e-5f));
  if (wphys > 0) {
    // GGUF sliding RoPE pairs adjacent lanes within each 16-lane row.
    float ang = (float)p * invf[d >> 1];
    float c = cosf(ang), s = sinf(ang);
    float part = pre16_xor<0x161>(normed);
    float a = r3::keep_f32(normed * c), b = r3::keep_f32(part * s);
    normed = (d & 1) ? (a + b) : (a - b);
  }

  if (head < HEADS) {
    q[t * Q_DIM + head * HD + d] = normed;
  } else if (wphys > 0) {
    int slot = p % wphys;
    kpool[slot * KV_DIM + col] = (_Float16)normed;
    vtp[col * wphys + slot] = (_Float16)v;
  } else {
    int page = ptable[p >> PAGE_SHIFT], off = p & PAGE_MASK;
    kpool[((int64_t)page * PAGE_TOKENS + off) * KV_DIM + col] = (_Float16)normed;
    vtp[((int64_t)page * KV_DIM + col) * PAGE_TOKENS + off] = (_Float16)v;
  }
}

extern "C" __global__ void __launch_bounds__(128)
r3_qk_write256_q8(float* __restrict__ q, const float* __restrict__ partials,
                  int8_t* __restrict__ kpool, int8_t* __restrict__ vtp,
                  _Float16* __restrict__ ks, _Float16* __restrict__ vs,
                  const int* __restrict__ ptable, const int* __restrict__ pos0p, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34, d = threadIdx.x;
  int col = (head - HEADS) * HD + d;
  float val, v = 0.f;
  if (head < HEADS) {
    val = q[t * Q_DIM + head * HD + d];
  } else {
    const float* kp = partials + t * KV_DIM + col;
    const float* vp = kp + r3::splits * r3::plane;
    // Preserve sum_partials' split-zero initialization and ordered FP32 adds.
    val = kp[0];
    v = vp[0];
    #pragma unroll
    for (int s = 1; s < r3::splits; ++s) {
      val += kp[s * r3::plane];
      v += vp[s * r3::plane];
    }
  }

  write_full_q8(q, val, v, kpool, vtp, ks, vs, ptable, pos0p, q_scale, t, head);
}

// GGUF decode1 / verify16. Each producer writes [split][token][row].
namespace r6 {
using f4 = float __attribute__((ext_vector_type(4)));
constexpr int ffn_dim = 19968;

template<int stride, typename V>
__device__ __forceinline__ V sum4(const V* p) {
  return ((p[0] + p[stride]) + p[2 * stride]) + p[3 * stride];
}

template<int stride>
__device__ __forceinline__ float sum26(const float* p) {
  auto load4 = [&](int s) {
    const float* x = p + s * stride;
    return f4{x[0], x[stride], x[2 * stride], x[3 * stride]};
  };
  // Prefetch the next four splits while folding the previous four in order.
  float acc = p[0] + p[stride];
  f4 v = load4(2);
  #pragma unroll
  for (int s = 6; s < 26; s += 4) {
    f4 next = load4(s);
    __builtin_amdgcn_sched_barrier(0);
    acc = (((acc + v.x) + v.y) + v.z) + v.w;
    v = next;
  }
  return (((acc + v.x) + v.y) + v.z) + v.w;
}

// One lane per head dimension. Q and gate use the same column, as do
// K and V. Only Q and the gate need to survive the writer in FP32.
template<int T>
__device__ __forceinline__ void verify_qkvg(const float* part, float* gate, int t, int head,
                                             int d, float& val, float& v) {
  constexpr int nq = T * Q_DIM, nk = T * KV_DIM;
  const float* k = part + 4 * nq;
  const float* vp = k + 26 * nk;
  if (head < HEADS) {
    int i = t * Q_DIM + head * HD + d;
    val = sum4<nq>(part + i);
    gate[i] = sum4<nq>(vp + 26 * nk + i);
    v = 0.f;
  } else {
    int i = t * KV_DIM + (head - HEADS) * HD + d;
    val = sum26<nk>(k + i);
    v = sum26<nk>(vp + i);
  }
}

template<int n>
__device__ __forceinline__ float sum_silu(const float* p) {
  // Contiguous planes: gate 0, gate 1, up 0, up 1. One thread per element.
  float g = p[0] + p[n];
  float u = p[2 * n] + p[3 * n];
  return (g / (1.0f + expf(-g))) * u;
}
} // namespace r6

extern "C" __global__ void __launch_bounds__(128)
ver16_qk_write(const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate,
               _Float16* __restrict__ kpool, _Float16* __restrict__ vtp,
               const float* invf, const int* pos0p, int wphys, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34;
  float val, v;
  r6::verify_qkvg<16>(part, gate, t, head, threadIdx.x, val, v);
  r3::write_slide(q, val, v, kpool, vtp, invf, pos0p, wphys, q_scale, t, head);
}

extern "C" __global__ void __launch_bounds__(128)
tree_ver16_qk_write(const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate,
               _Float16* __restrict__ kpool, _Float16* __restrict__ vtp,
               const float* invf, const int* pos0p, int wphys, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34;
  float val, v;
  r6::verify_qkvg<16>(part, gate, t, head, threadIdx.x, val, v);
  r3::write_slide<true>(q, val, v, kpool, vtp, invf, pos0p, wphys, q_scale, t, head);
}

extern "C" __global__ void __launch_bounds__(128)
ver16_qk_write_q8(const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate,
                  int8_t* __restrict__ kpool, int8_t* __restrict__ vtp,
                  _Float16* __restrict__ ks, _Float16* __restrict__ vs,
                  const int* ptable, const int* pos0p, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34;
  float val, v;
  r6::verify_qkvg<16>(part, gate, t, head, threadIdx.x, val, v);
  write_full_q8(q, val, v, kpool, vtp, ks, vs, ptable, pos0p, q_scale, t, head);
}

extern "C" __global__ void __launch_bounds__(128)
ver32_qk_write(const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate,
               _Float16* __restrict__ kpool, _Float16* __restrict__ vtp,
               const float* invf, const int* pos0p, int wphys, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34;
  float val, v;
  r6::verify_qkvg<32>(part, gate, t, head, threadIdx.x, val, v);
  r3::write_slide(q, val, v, kpool, vtp, invf, pos0p, wphys, q_scale, t, head);
}

extern "C" __global__ void __launch_bounds__(128)
ver32_qk_write_q8(const float* __restrict__ part, float* __restrict__ q, float* __restrict__ gate,
                  int8_t* __restrict__ kpool, int8_t* __restrict__ vtp,
                  _Float16* __restrict__ ks, _Float16* __restrict__ vs,
                  const int* ptable, const int* pos0p, float q_scale) {
  int t = blockIdx.x / 34, head = blockIdx.x % 34;
  float val, v;
  r6::verify_qkvg<32>(part, gate, t, head, threadIdx.x, val, v);
  write_full_q8(q, val, v, kpool, vtp, ks, vs, ptable, pos0p, q_scale, t, head);
}

// Grid y selects K/Q or V/gate, z selects token. Give long K/V reductions
// one lane per scalar and short Q/gate reductions one lane per float4.
extern "C" __global__ void __launch_bounds__(64)
ggml_sum_qkvg(const r6::f4* __restrict__ pq, const float* __restrict__ pk,
              const float* __restrict__ pv, const r6::f4* __restrict__ pg,
              r6::f4* __restrict__ q, float* __restrict__ k,
              float* __restrict__ v, r6::f4* __restrict__ gate) {
  static_assert(KV_DIM % 64 == 0 && Q_DIM % (64 * 4) == 0);
  int col = blockIdx.x * 64 + threadIdx.x;
  if (blockIdx.x < KV_DIM / 64) {
    int i = blockIdx.z * KV_DIM + col;
    const float* p = (blockIdx.y ? pv : pk) + i;
    (blockIdx.y ? v : k)[i] = gridDim.z == 1 ? r6::sum26<KV_DIM>(p) : r6::sum26<16 * KV_DIM>(p);
  } else {
    int i = blockIdx.z * (Q_DIM / 4) + col - KV_DIM;
    const r6::f4* p = (blockIdx.y ? pg : pq) + i;
    (blockIdx.y ? gate : q)[i] = gridDim.z == 1 ? r6::sum4<Q_DIM / 4>(p) : r6::sum4<16 * Q_DIM / 4>(p);
  }
}

extern "C" __global__ void __launch_bounds__(256)
ggml_sum_silu_f32(const float* __restrict__ part, float* __restrict__ out) {
  int i = blockIdx.x * 256 + threadIdx.x;
  out[i] = r6::sum_silu<r6::ffn_dim>(part + i);
}

extern "C" __global__ void __launch_bounds__(256)
ggml_sum_silu_f16(const float* __restrict__ part, _Float16* __restrict__ out) {
  int i = blockIdx.x * 256 + threadIdx.x;
  out[i] = (_Float16)r6::sum_silu<16 * r6::ffn_dim>(part + i);
}

extern "C" __global__ void __launch_bounds__(256)
ver32_sum_silu_f16(const float* __restrict__ part, _Float16* __restrict__ out) {
  int i = blockIdx.x * 256 + threadIdx.x;
  out[i] = (_Float16)r6::sum_silu<32 * r6::ffn_dim>(part + i);
}
