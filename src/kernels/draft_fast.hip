#include "draft_inject.h"

// GGUF DFlash only. A group covers 16 rows at one K256 position. Each
// lane reads a shared row header and four contiguous 16-byte fragments.
namespace draft_fast {
struct Group {
  vu4 header[16];
  vu4 codes[4][32];
};
static_assert(sizeof(Group) == 16 * 144);

struct Scale {
  float d, min;
  half2v sc, bias;
};

__device__ __forceinline__ Scale scale(vu4 hdr, int ib) {
  half2v dm = __builtin_bit_cast(half2v, hdr[0]);
  int shift = (ib & 3) * 8;
  unsigned s = hdr[1] >> shift, m = hdr[2] >> shift, aux = hdr[3] >> shift;
  int sc = ib < 4 ? s & 63 : ((s >> 2) & 48) | (aux & 15);
  int mn = ib < 4 ? m & 63 : ((m >> 2) & 48) | ((aux >> 4) & 15);
  _Float16 a = sc, b = -1024 * sc;
  return {float(dm[0]), float(dm[1]) * mn, {a, a}, {b, b}};
}

// (1024 + q)*sc - 1024*sc is an exact fused half2 operation: the bias
// is representable and q*sc <= 945. Both associations of d*sc*q are
// exact in FP32 (<=21 significant bits). Never round d*sc or min to half.
template<bool High, class V>
__device__ __forceinline__ V decode(uint32_t lo, uint32_t hi, Scale s) {
  V v;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    uint32_t bytes = ((p < 2 ? lo : hi) >> (High ? 4 : 0)) & 0x0f0f0f0fu;
    half2v factor = __builtin_elementwise_fma(ggml_hip::magic_pair(bytes, p & 1), s.sc, s.bias);
    v[p*2]   = s.d * float(factor[0]) - s.min;
    v[p*2+1] = s.d * float(factor[1]) - s.min;
  }
  return v;
}

// Each packed weight stripe streams past once. Keep the shared activation
// and the frequently revisited KV ring on the normal cache policy.
struct Fragments {
  vu4 hdr, codes[4];
  __device__ __forceinline__ Fragments(const Group& g, int lane) : hdr(__builtin_nontemporal_load(&g.header[lane & 15])) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) codes[j] = __builtin_nontemporal_load(&g.codes[j][lane]);
  }
};

template<class V, class Fn>
__device__ __forceinline__ void visit64(vu4 hdr, vu4 q, int j, Fn fn) {
  Scale a = scale(hdr, 2*j), b = scale(hdr, 2*j+1);
  fn(4*j,   decode<false,V>(q[0], q[1], a));
  fn(4*j+1, decode<false,V>(q[2], q[3], a));
  fn(4*j+2, decode<true,V>(q[0], q[1], b));
  fn(4*j+3, decode<true,V>(q[2], q[3], b));
}
} // namespace draft_fast

extern "C" __global__ void draft_repack_q4_k(const vu4* __restrict__ src,
                                             draft_fast::Group* __restrict__ dst, int nsb, int groups) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int lane = i & 31, c = lane & 15, h = lane >> 4, group = i >> 5;
  if (group >= groups) return;
  int row = group / nsb * 16 + c;
  const vu4* p = src + (row * nsb + group % nsb) * 9;
  if (!h) dst[group].header[c] = p[0];
  const uint2* q = reinterpret_cast<const uint2*>(p + 1) + h;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint2 a = q[4*j], b = q[4*j+2];
    dst[group].codes[j][lane] = {a.x, a.y, b.x, b.y};
  }
}

// All DFlash row counts are multiples of 128. Keep the original K split
// boundaries, lane assignment and FMA order even for single-token inject.
extern "C" __global__ void draft_gemv_q4_k(const float* __restrict__ x,
                                           const draft_fast::Group* __restrict__ w,
                                           float* __restrict__ y, int rows, int K, int splits) {
  int lane = threadIdx.x & 31, rb = blockIdx.x * 8 + (threadIdx.x >> 5);
  int nsb = K / 256, sk = blockIdx.y;
  float acc = 0;
  for (int sb = sk * nsb / splits; sb < (sk+1) * nsb / splits; ++sb) {
    const auto& g = w[rb*nsb+sb];
    vu4 hdr = __builtin_nontemporal_load(&g.header[lane & 15]);
    auto dot = [&](int u, float8 a) {
      const float* b = x + sb*256 + u*16 + (lane >> 4)*8;
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(a[i], b[i], acc);
    };
    #pragma unroll 1
    for (int j = 0; j < 4; ++j)
      draft_fast::visit64<float8>(hdr, __builtin_nontemporal_load(&g.codes[j][lane]), j, dot);
  }
  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16) y[sk*rows + rb*16 + lane] = acc;
}

extern "C" __global__ void __launch_bounds__(256, 4)
draft_gemm_v16_q4_k(const _Float16* __restrict__ x, const draft_fast::Group* __restrict__ w,
                    float* __restrict__ y, int T, int rows, int K, int splits) {
  __shared__ half8 tile[2][16][33];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int c = lane & 15, h = lane >> 4, rb = blockIdx.x * 8 + warp;
  int nsb = K / 256, sk = blockIdx.z, end = (sk+1)*nsb / splits;
  float8 acc = {};
  // Publish this K256 tile and retire the previous bank's readers with
  // one local barrier. No workgroup reads the other waves' global writes.
  for (int sb = sk*nsb / splits; sb < end; ++sb) {
    auto& bank = tile[sb & 1];
    // Unused columns of a short injection may repeat the last valid token.
    const half8* p = reinterpret_cast<const half8*>(x + sb*256) + lane;
    half8 x0 = p[min(warp, T-1)*(K/8)], x1 = p[min(warp+8, T-1)*(K/8)];
    draft_fast::Fragments f(w[rb*nsb+sb], lane);
    bank[warp][lane] = x0;
    bank[warp+8][lane] = x1;
    lc::lds_barrier();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      draft_fast::visit64<half8>(f.hdr, f.codes[j], j, [&](int u, half8 a) {
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank[c][2*u+h], a, acc);
      });
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int t = h*8 + i;
    if (t < T) y[(sk*T + t)*rows + rb*16 + c] = acc[i];
  }
}

namespace draft_fast {
// Proposal only. Each block owns 128 output channels and all 16 tokens.
// XOR the low three half8 index bits so two LDS banks fit in 16 KiB.
using Tile = half8[16][32];
__device__ __forceinline__ int col(int t, int k8) { return k8 ^ (t & 7); }

__device__ __forceinline__ void stage(Tile& bank, const half8* x, int stride, int lane, int wave) {
  half8 a = x[wave*stride + lane], b = x[(wave+8)*stride + lane];
  bank[wave][col(wave, lane)] = a;
  bank[wave+8][col(wave+8, lane)] = b;
}

__device__ __forceinline__ void accumulate16(const Tile& bank, const Fragments& f,
                                            int c, int h, float8& acc) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    visit64<half8>(f.hdr, f.codes[j], j, [&](int u, half8 a) {
      int k8 = 8*j + col(c, 2*(u&3)+h);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank[c][k8], a, acc);
      if (u & 1) __builtin_amdgcn_sched_barrier(0);
    });
  }
}

__device__ __forceinline__ void full16(const half8* __restrict__ x, const Group* __restrict__ w,
                                       float* __restrict__ y, int rb0, int rows, int nsb,
                                       int begin, int end) {
  __shared__ Tile tile[2];
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = lane & 15, h = lane >> 4, rb = rb0 + wave;
  float8 acc = {};
  #pragma unroll 1
  for (int sb = begin; sb < end; ++sb) {
    auto& bank = tile[sb & 1];
    Fragments f(w[rb*nsb+sb], lane);
    stage(bank, x + sb*32, nsb*32, lane, wave);
    lc::lds_barrier(); // publishes this bank, retires the other one
    accumulate16(bank, f, c, h, acc);
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) y[(h*8+i)*rows + rb*16 + c] = acc[i];
}

constexpr int nq = 16*Q_DIM, nk = 16*1024;
struct Span {
  int matrix, plane, rb0, rows, begin, end;
};

// 32 x 8 Q blocks, then 8 x 26 each for K and V. K/V split into
// single K256s; Q's 26 K256s divide unevenly and must stay that way.
__device__ __forceinline__ Span qkv_span(int block) {
  if (block < 256) {
    int sk = block / 32;
    return {0, sk*nq, (block%32)*8, Q_DIM, sk*26/8, (sk+1)*26/8};
  }
  int s = (block-256)/8, sk = s >= 26 ? s-26 : s;
  return {1 + (s >= 26), 8*nq + s*nk, (block%8)*8, 1024, sk, sk+1};
}
} // namespace draft_fast

extern "C" __global__ void __launch_bounds__(256, 4)
draft_qkv16(const half8* __restrict__ x, const draft_fast::Group* __restrict__ q,
            const draft_fast::Group* __restrict__ k, const draft_fast::Group* __restrict__ v,
            float* __restrict__ parts) {
  auto p = draft_fast::qkv_span(blockIdx.x);
  draft_fast::full16(x, p.matrix == 0 ? q : p.matrix == 1 ? k : v,
                     parts+p.plane, p.rb0, p.rows, 26, p.begin, p.end);
}

extern "C" __global__ void __launch_bounds__(256, 4)
draft_gate_up16(const half8* __restrict__ x, const draft_fast::Group* __restrict__ gate,
                const draft_fast::Group* __restrict__ up, _Float16* __restrict__ y) {
  using namespace draft_fast;
  __shared__ Tile tile[2];
  constexpr int nsb = H_DIM / 256, half_k = nsb / 2;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int c = lane & 15, h = lane >> 4, rb = blockIdx.x * 8 + wave;
  float8 g[2] = {}, u[2] = {};
  // Keep the original two K halves for each projection and share each
  // activation tile across gate and up before either LDS bank is reused.
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    #pragma unroll 1
    for (int sb = s*half_k; sb < (s+1)*half_k; ++sb) {
      auto& bank = tile[sb & 1];
      Fragments fg(gate[rb*nsb+sb], lane);
      stage(bank, x + sb*32, nsb*32, lane, wave);
      lc::lds_barrier();
      accumulate16(bank, fg, c, h, g[s]);
      Fragments fu(up[rb*nsb+sb], lane);
      accumulate16(bank, fu, c, h, u[s]);
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float gate_sum = g[0][i] + g[1][i];
    float up_sum = u[0][i] + u[1][i];
    y[(h*8+i)*r6::ffn_dim + rb*16 + c] = (_Float16)((gate_sum / (1.0f + expf(-gate_sum))) * up_sum);
  }
}

extern "C" __global__ void __launch_bounds__(256, 4)
draft_out16(const half8* __restrict__ x, const draft_fast::Group* __restrict__ w,
            float* __restrict__ parts, unsigned nsb) {
  unsigned s = blockIdx.z; // O: 16 K256s, down: 78 K256s
  draft_fast::full16(x, w, parts+s*16*H_DIM, blockIdx.x*8, H_DIM, nsb,
                     s*nsb/8, (s+1)*nsb/8);
}

// One K256 per split, exactly as in draft_gemm_v16_q4_k with splits=26.
// Only the LDS swizzle differs. Repeat the last input for inactive lanes
// and leave the corresponding rows of the fixed-stride planes untouched.
extern "C" __global__ void draft_inject_kv16(const _Float16* __restrict__ x,
                                             rdna4::InjectBindings bindings,
                                             float* __restrict__ partial, int T) {
  using namespace draft_fast;
  __shared__ Tile bank;
  int m = blockIdx.z, sk = blockIdx.y;
  int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int rb = blockIdx.x*8 + wave, c = lane & 15, h = lane >> 4;
  auto* w = reinterpret_cast<const Group*>(bindings.weight[m]);
  Fragments f(w[rb*26+sk], lane);
  auto* p = reinterpret_cast<const half8*>(x + sk*256) + lane;
  bank[wave][col(wave, lane)] = p[min(wave, T-1)*(H_DIM/8)];
  bank[wave+8][col(wave+8, lane)] = p[min(wave+8, T-1)*(H_DIM/8)];
  lc::lds_barrier();
  float8 acc = {};
  accumulate16(bank, f, c, h, acc);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int t = 8*h+i;
    if (t < T) partial[(m*26+sk)*nk + t*1024 + rb*16 + c] = acc[i];
  }
}

// Injection above T16: reuse each decoded K64 stripe across 256 tokens.
// Same XOR swizzle and WMMA chains as ggml_gemm_pre64_impl.
extern "C" __global__ void __launch_bounds__(256, 1)
draft_gemm_pre64_q4_k(const _Float16* __restrict__ x, const draft_fast::Group* __restrict__ w,
                      float* __restrict__ y, int T, int rows, int K, int splits) {
  __shared__ half8 A[64][8], B[256][8];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = lane >> 4, c = lane & 15;
  int row0 = blockIdx.x * 64, tok0 = blockIdx.z * 256, sk = blockIdx.y, nsb = K/256;
  int r = (warp & 3)*16+c, side = warp >> 2, ar = side*32+c, bt = (warp & 3)*64+c;
  float8 acc[2][4] = {};
  for (int sb = sk*nsb / splits; sb < (sk+1)*nsb / splits; ++sb) {
    const auto& g = w[((row0+r)/16)*nsb+sb];
    vu4 hdr = g.header[c];
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int t = i*32 + (tid >> 3), b = tid & 7;
        B[t][b ^ (t & 7)] = tok0+t < T ?
            *reinterpret_cast<const half8*>(x + (tok0+t)*K + sb*256 + j*64 + b*8) : half8{};
      }
      vu4 q = g.codes[j][lane];
      auto s = draft_fast::scale(hdr, 2*j+side);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        uint32_t lo = q[2*i] >> (side*4), hi = q[2*i+1] >> (side*4);
        A[r][(side*4 + i*2 + h) ^ (r & 7)] = draft_fast::decode<false,half8>(lo, hi, s);
      }
      lc::lds_barrier();
      #pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        int b = (2*u+h) ^ (c & 7);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int t = 0; t < 4; ++t)
            acc[i][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                B[bt+t*16][b], A[ar+i*16][b], acc[i][t]);
      }
      lc::lds_barrier();
    }
  }
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int t = 0; t < 4; ++t)
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        int tok = tok0 + (warp & 3)*64 + t*16 + h*8 + j;
        if (tok < T) y[(sk*T+tok)*rows + row0+ar+i*16] = acc[i][t][j];
      }
}

// Four times as many waves as the float4 reducer for this narrow projection.
extern "C" __global__ void draft_bf16_sum13(const float* __restrict__ part,
                                            float* __restrict__ out, int n) {
  int i = blockIdx.x*256 + threadIdx.x;
  float v = part[i];
  #pragma unroll
  for (int s = 1; s < H_DIM/512; ++s) v += part[s*n+i];
  out[i] = v;
}

// Use the same float4 reduction tree as rms_norm(mode=1). The convolution
// needs the FP32 result too, so emit both representations in one pass.
using draft_bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
using draft_f32x4 = float __attribute__((ext_vector_type(4)));
template<bool Layer0>
static __device__ __forceinline__ void draft_rms_bf16_impl(
    const draft_f32x4* x, const draft_f32x4* __restrict__ w, draft_f32x4* __restrict__ y,
    draft_bf16x4* __restrict__ tiles, float eps, draft_f32x4* residual) {
  int t = blockIdx.x, start = t * (H_DIM/4);
  float ss = 0;
  for (int i = threadIdx.x; i < H_DIM/4; i += 256) {
    auto v = x[start+i];
    ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
  }
  __shared__ float waves[8];
  float inv = rsqrtf(raw_norm::sum(ss, waves) / float(H_DIM) + eps);
  for (int i = threadIdx.x; i < H_DIM/4; i += 256) {
    auto input = x[start+i];
    // draft_sum_conv_add reads the original residual before updating it.
    if constexpr (Layer0) if (t) residual[start+i] = input;
    auto v = input * inv * w[i];
    asm volatile("" : "+v"(v)); // BF16 residual must start from the rounded RMS output
    y[start+i] = v;
    int dst = (i/4)*128 + (i&2)*16 + 2*t + (i&1);
    auto hi = __builtin_convertvector(v, draft_bf16x4);
    tiles[dst] = hi;
    tiles[dst+64] = __builtin_convertvector(v - __builtin_convertvector(hi, draft_f32x4), draft_bf16x4);
  }
}

extern "C" __global__ void draft_rms_bf16(const draft_f32x4* __restrict__ x,
                                          const draft_f32x4* __restrict__ w,
                                          draft_f32x4* __restrict__ y,
                                          draft_bf16x4* __restrict__ tiles, float eps) {
  draft_rms_bf16_impl<false>(x, w, y, tiles, eps, nullptr);
}

extern "C" __global__ void draft_rms_bf16_layer0(draft_f32x4* x0, const draft_f32x4* mask_rows,
                                                 const draft_f32x4* w, draft_f32x4* y,
                                                 draft_bf16x4* tiles, float eps) {
  draft_rms_bf16_impl<true>(blockIdx.x ? mask_rows : x0, w, y, tiles, eps, x0);
}

namespace draft_fast {
template<int Side>
__device__ __forceinline__ float conv(const float* x, const float* dyn, const float* base, int idx) {
  int t = idx/H_DIM, i = idx%H_DIM;
  base += Side*13312 + i;
  dyn += t*1664 + Side*832 + i/16;
  return x[idx]*(base[0]+dyn[0]) + (t ? x[idx-H_DIM]*(base[H_DIM]+dyn[416]) : 0.f);
}

__device__ __forceinline__ float sum(const float* part, int stride, int splits) {
  float v = part[0];
  #pragma unroll 4
  for (int s = 1; s < splits; ++s) v += part[s*stride];
  return v;
}
} // namespace draft_fast

extern "C" __global__ void draft_conv_half(const float* __restrict__ x, const float* __restrict__ dyn,
                                           const float* __restrict__ base, _Float16* __restrict__ y) {
  int i = blockIdx.x*256 + threadIdx.x;
  float v = draft_fast::conv<0>(x, dyn, base, i);
  asm volatile("" : "+v"(v));
  y[i] = (_Float16)v;
}

// O and down both use eight ordered FP32 planes. Reuse each reduced
// channel as the previous tap of the next token within a four-row strip.
extern "C" __global__ void draft_sum_conv_add(const float* __restrict__ part, const float* __restrict__ dyn,
                                              const float* __restrict__ base, float* __restrict__ residual) {
  static_assert(H_DIM % 256 == 0);
  int col = blockIdx.x * 256 + threadIdx.x, first = blockIdx.y * 4;
  auto sum8 = [&](int t) {
    const float* x = part + t * H_DIM + col;
    float v = x[0];
    #pragma unroll
    for (int s = 1; s < 8; ++s) v += x[s * 16 * H_DIM];
    return v;
  };
  base += 2 * H_DIM + col;
  dyn += 832 + col / 16;
  float prev = first ? sum8(first - 1) : 0.f;
  #pragma unroll
  for (int t = first; t < first + 4; ++t) {
    int i = t * H_DIM + col;
    float cur = sum8(t);
    // The original contraction rounds the previous tap before the FMA.
    float tap = t ? prev * (base[H_DIM] + dyn[t*1664 + 416]) : 0.f;
    float v = fmaf(cur, base[0] + dyn[t*1664], tap);
    residual[i] += r3::keep_f32(v);
    prev = cur;
  }
}

namespace draft_fast {
// Both injection and proposal retain the original 128-wide tree.
__device__ __forceinline__ void rope(float v, int i, int t, const float* w, const float* invf,
                                     float* q, _Float16* k, const int* pos) {
  __shared__ float sq[128], sh[128];
  int tid = threadIdx.x;
  sq[tid] = v*v;
  lc::lds_barrier();
  int lane = tid & 31;
  float ss = (sq[lane] + sq[lane+64]) + (sq[lane+32] + sq[lane+96]);
  ss = wave32_sum_xor(ss);
  ss = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, ss)));
  float inv = 1.0f / sqrtf(ss*(1.0f/128.0f)+1e-5f);
  sh[tid] = v*inv*w[tid];
  lc::lds_barrier();
  int p = *pos+t;
  float ang = float(p)*invf[tid&63], c = cosf(ang), sn = sinf(ang), other = sh[tid^64];
  float y = tid >= 64 ? sh[tid]*c + other*sn : sh[tid]*c - other*sn;
  asm volatile("" : "+v"(y));
  if (k) k[(p%2304)*1024 + i%1024] = (_Float16)y;
  else q[i] = y;
}
} // namespace draft_fast

extern "C" __global__ void draft_inject_finish(const float* __restrict__ partial,
                                               rdna4::InjectBindings bindings,
                                               const float* __restrict__ invf,
                                               const int* __restrict__ pos, int T) {
  int m = blockIdx.x / 8, t = blockIdx.y;
  if (t >= T) return;
  int i = t*1024 + (blockIdx.x & 7)*128 + threadIdx.x;
  float v = draft_fast::sum(partial + m*26*draft_fast::nk + i, draft_fast::nk, 26);
  auto* dst = bindings.ring[m];
  auto* norm = m < 5 ? bindings.k_norm[m] : nullptr;
  if (norm) draft_fast::rope(v, i, t, norm, invf, nullptr, dst, pos);
  else dst[((*pos+t)%2304)*1024 + i%1024] = (_Float16)v;
}

extern "C" __global__ void draft_sum_rope(const float* __restrict__ part,
                                          const float* __restrict__ w, const float* __restrict__ invf,
                                          float* __restrict__ q, _Float16* __restrict__ k,
                                          const int* __restrict__ pos, int heads, int splits) {
  int i = blockIdx.x*128 + threadIdx.x;
  float v = draft_fast::sum(part+i, gridDim.x*128, splits);
  draft_fast::rope(v, i, blockIdx.x/heads, w, invf, q, k, pos);
}

extern "C" __global__ void __launch_bounds__(128)
draft_qkv_finish(const float* __restrict__ part, const float* __restrict__ qw,
                 const float* __restrict__ kw, const float* __restrict__ invf,
                 float* __restrict__ q, _Float16* __restrict__ k, _Float16* __restrict__ v,
                 const int* __restrict__ pos) {
  using namespace draft_fast;
  int t = blockIdx.y, head = blockIdx.x, d = threadIdx.x;
  bool query = head < 32;
  int i = query ? t*Q_DIM + head*128 + d : t*1024 + (head&7)*128 + d;
  if (head >= 40) {
    v[((*pos+t)%2304)*1024 + i%1024] = (_Float16)r6::sum26<nk>(part + 8*nq + 26*nk + i);
    return;
  }
  float x = query ? draft_fast::sum(part+i, nq, 8) : r6::sum26<nk>(part + 8*nq + i);
  draft_fast::rope(x, i, t, query ? qw : kw, invf, q, query ? nullptr : k, pos);
}

extern "C" __global__ void draft_sum_store(const float* __restrict__ part, _Float16* __restrict__ v,
                                           const int* __restrict__ pos, int splits) {
  int i = blockIdx.x*256 + threadIdx.x;
  v[((*pos+i/1024)%2304)*1024 + i%1024] = (_Float16)draft_fast::sum(part+i, gridDim.x*256, splits);
}

namespace draft_fast {
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using F4 = draft_f32x4;
struct State {
  float m = -INFINITY, z = 0.f;
  F4 y = {};
};
struct Range { int slot, len; };

__device__ __forceinline__ Range range(int pos, int t, int wave) {
  int lo = max(0, pos+t-2047), hi = pos+16, chunk = (hi-lo+7) >> 3;
  int first = lo + wave*chunk;
  return {first%2304, min(chunk, hi-first)};
}

// The original ISA rounds q1*k1, then contracts q0, q2, q3 in order.
// Keep Q in FP32. A half WMMA here would change both inputs and the tree.
__device__ __forceinline__ float dot4(F4 q, Half4 k) {
  float d = fmaf(q[0], float(k[0]), q[1]*float(k[1]));
  return fmaf(q[3], float(k[3]), fmaf(q[2], float(k[2]), d));
}

__device__ __forceinline__ __attribute__((convergent)) float reduce_dot(float v) {
  v += attn_xor16(v);
  asm("v_add_f32_dpp %0, %0, %0 row_xmask:8" : "+v"(v));
  asm("v_add_f32_dpp %0, %0, %0 row_xmask:4" : "+v"(v));
  asm("v_add_f32_dpp %0, %0, %0 row_xmask:2" : "+v"(v));
  asm("v_add_f32_dpp %0, %0, %0 row_xmask:1" : "+v"(v));
  return v;
}

__device__ __forceinline__ void step(State& s, float dot, Half4 v) {
  float nm = fmaxf(s.m, dot*ATTN_SCALE);
  float a = exp2f((s.m-nm)*LOG2E);
  // The old compiler contracts the scale into (score - nm), even at a new max.
  float b = exp2f(fmaf(dot, ATTN_SCALE, -nm)*LOG2E);
  s.m = nm;
  s.z = fmaf(s.z, a, b);
  #pragma unroll
  for (int d = 0; d < 4; ++d) s.y[d] = fmaf(s.y[d], a, b*float(v[d]));
}

// Most complete groups see no new max. Then a == 1 at every step, and
// four independent normal-range exponents replace eight general exp2fs.
// Keep the product rounded *before* the sum, including in this fast path.
__device__ __forceinline__ void step4(State& s, F4 dots, const Half4* v) {
  F4 x;
  #pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = fmaf(dots[i], ATTN_SCALE, -s.m)*LOG2E;
  if (__all((__builtin_reduce_maximum(x) <= 0.f) & (__builtin_reduce_minimum(x) >= -125.f))) [[likely]] {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float b = __builtin_amdgcn_exp2f(x[i]);
      s.z += b;
      uint2 packed = __builtin_bit_cast(uint2, v[i]);
      #pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        uint32_t word = pair == 0 ? packed.x : packed.y;
        float lo, hi;
        // FP32 -0 preserves signed zero. The assembly rounds before the adds.
        asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[0,0,0] op_sel_hi:[0,1,0]"
            : "=v"(lo) : "v"(b), "v"(word));
        asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[0,1,0] op_sel_hi:[0,1,0]"
            : "=v"(hi) : "v"(b), "v"(word));
        s.y[2*pair] += lo;
        s.y[2*pair+1] += hi;
      }
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 4; ++i) step(s, dots[i], v[i]);
  }
}

__device__ __forceinline__ int wrap(int slot) { return slot >= 2304 ? slot-2304 : slot; }
} // namespace draft_fast

// Two heads per block share a KV stream. Wave-uniform bounds keep the
// wrap and loop control scalar. A short tail never reads a padded slot.
extern "C" __global__ void draft_att_half(const float* __restrict__ q,
                                          const _Float16* __restrict__ K,
                                          const _Float16* __restrict__ V,
                                          _Float16* __restrict__ out, const int* __restrict__ pos0p) {
  int pos = *pos0p, h = (blockIdx.x & 15)*2, t = blockIdx.x >> 4;
  using namespace draft_fast;
  int warp = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31;
  auto [slot, len] = range(pos, t, warp);
  const F4* qp = reinterpret_cast<const F4*>(q) + blockIdx.x*64 + lane;
  F4 qv[2] = {qp[0], qp[32]};
  const unsigned koff = (h >> 2)*32 + lane;
  const Half4* keys = reinterpret_cast<const Half4*>(K);
  const Half4* vals = reinterpret_cast<const Half4*>(V);
  State state[2];
  struct Four { Half4 k[4], v[4]; };
  auto load = [&](int first) {
    Four f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned off = wrap(first+i)*256u + koff;
      __builtin_assume(off < 2304u*256);
      f.k[i] = keys[off];
      f.v[i] = vals[off];
    }
    return f;
  };
  if (len >= 4) {
    Four current = load(slot);
    for (; len >= 4; len -= 4) {
      // Keep a full group in flight even on the final iteration. Reuse
      // this group's live addresses there so the compiler needn't drain
      // loadcnt at a conditional prefetch join.
      int next_slot = wrap(slot+4);
      Four next = load(len >= 8 ? next_slot : slot);
      __builtin_amdgcn_sched_barrier(0);
      F4 dots[2];
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) dots[r][i] = reduce_dot(dot4(qv[r], current.k[i]));
      }
      step4(state[0], dots[0], current.v);
      step4(state[1], dots[1], current.v);
      current = next;
      slot = next_slot;
    }
  }
  for (; len > 0; --len) {
    Half4 k = keys[slot*256u+koff], v = vals[slot*256u+koff];
    #pragma unroll
    for (int r = 0; r < 2; ++r) step(state[r], reduce_dot(dot4(qv[r], k)), v);
    slot = wrap(slot+1);
  }
  __shared__ float sm[2][8], sz[2][8], sy[2][8][128];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (!lane) { sm[r][warp] = state[r].m; sz[r][warp] = state[r].z; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sy[r][warp][lane*4+i] = state[r].y[i];
  }
  lc::lds_barrier();
  int r = threadIdx.x >> 7, d = threadIdx.x & 127;
  float mm = -INFINITY, zz = 0.f, yy = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) mm = fmaxf(mm, sm[r][i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float w = exp2f((sm[r][i]-mm)*LOG2E);
    zz = fmaf(sz[r][i], w, zz);
    yy = fmaf(sy[r][i][d], w, yy);
  }
  out[blockIdx.x*256 + threadIdx.x] = (_Float16)(zz > 0.f ? yy/zz : 0.f);
}

// Only tokens 1..15 need the last RMS and logits. Keep rms_norm(mode=1)'s
// float4 grouping, wave tree and FP32 rounding before converting to half.
extern "C" __global__ void draft_head_rms(const float4* __restrict__ x, const float4* __restrict__ w,
                                          draft_fast::Half4* __restrict__ out, float eps) {
  constexpr int n = H_DIM/4;
  int start = (blockIdx.x+1)*n;
  float ss = 0;
  for (int i = threadIdx.x; i < n; i += 256) ss += raw_norm::squares(x[start+i]);
  __shared__ float partial[8];
  float inv = rsqrtf(raw_norm::sum(ss, partial) / float(H_DIM) + eps);
  for (int i = threadIdx.x; i < n; i += 256) {
    float4 v = x[start+i], a = w[i];
    out[start+i] = {(_Float16)r3::keep_f32(v.x*inv*a.x), (_Float16)r3::keep_f32(v.y*inv*a.y),
                    (_Float16)r3::keep_f32(v.z*inv*a.z), (_Float16)r3::keep_f32(v.w*inv*a.w)};
  }
}

namespace draft_fast {
constexpr int vocab = 202048, picks = (vocab+1023)/1024;
static_assert(vocab%128 == 64 && H_DIM == 26*256 && picks <= 256);

// The shared teacher head stays in its word-transposed r16 layout.
// One byte indexes both exact signed codebook values, low then high.
__device__ __forceinline__ half2v iq_pair(int byte) {
  return {(_Float16)ggml_hip::iq4nl_val_alu(byte & 15), (_Float16)ggml_hip::iq4nl_val_alu(byte >> 4)};
}

struct IQHeader {
  float d;
  unsigned high, low;
};
__device__ __forceinline__ IQHeader iq_header(const uint16_t* p, int c) {
  return {ggml_hip::rd_f16_r16(p, 0, c), p[16+c], p[32+c] | (unsigned(p[48+c]) << 16)};
}

__device__ __forceinline__ void iq32(const uint16_t* words, IQHeader hdr, int ib,
                                     const half2v* lut, half8& lo, half8& hi) {
  int sc = ((hdr.low >> (4*ib)) & 15) | (((hdr.high >> (2*ib)) & 3) << 4);
  float scale = hdr.d * (sc-32);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned word = words[j];
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
      half2v pair = lut[(word >> (8*b)) & 255];
      lo[2*j+b] = (_Float16)(scale * float(pair[0]));
      hi[2*j+b] = (_Float16)(scale * float(pair[1]));
    }
  }
}
} // namespace draft_fast

// A T16 WMMA still costs one tile for 15 rows. Duplicate token 1 into
// the unused input and suppress its row-0 store. Only the last four waves
// have dummy weights. They still participate in every local barrier.
extern "C" __global__ void __launch_bounds__(256, 4)
draft_head_iq4_xs(const half8* __restrict__ x, const uint16_t* __restrict__ w,
                  float* __restrict__ logits) {
  using namespace draft_fast;
  __shared__ Tile tile[2];
  __shared__ half2v lut[256];
  int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int c = lane & 15, h = lane >> 4, rb = blockIdx.x*8 + wave;
  int row = rb*16+c;
  const uint16_t* base = w + min(rb, vocab/16-1)*26*(68*16);
  lut[threadIdx.x] = iq_pair(threadIdx.x);
  float8 acc = {};
  #pragma unroll 1
  for (int sb = 0; sb < 26; ++sb) {
    auto& bank = tile[sb&1];
    const uint16_t* p = base + sb*(68*16);
    IQHeader hdr = iq_header(p, c);
    uint16_t words[8][4];
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) words[ib][j] = p[(4+ib*8+h*4+j)*16+c];
    }
    const half8* src = x + sb*32 + lane;
    half8 a = src[max(wave, 1)*(H_DIM/8)], b = src[(wave+8)*(H_DIM/8)];
    bank[wave][col(wave, lane)] = a;
    bank[wave+8][col(wave+8, lane)] = b;
    lc::lds_barrier();
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
      half8 lo, hi;
      iq32(words[ib], hdr, ib, lut, lo, hi);
      int k8 = (ib&1)*4 + h;
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank[c][(ib/2)*8 + col(c, k8)], lo, acc);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank[c][(ib/2)*8 + col(c, k8+2)], hi, acc);
      if (ib & 1) __builtin_amdgcn_sched_barrier(0);
    }
  }
  if (row < vocab) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int t = h*8+i;
      if (t) logits[t*vocab + row] = acc[i];
    }
  }
}

// Give each 1024 consecutive IDs to a block. Both stages use increasing
// ID order, including the last 320 columns and ties across block edges.
extern "C" __global__ void draft_pick_blocks(const float4* __restrict__ logits,
                                             raw_pick::Pick* __restrict__ parts) {
  using namespace draft_fast;
  int i = blockIdx.x*1024 + threadIdx.x*4;
  raw_pick::Pick p{};
  if (i < vocab) {
    float4 a = logits[((blockIdx.y+1)*vocab+i)/4];
    p.visit(a.x, i);
    p.visit(a.y, i+1);
    p.visit(a.z, i+2);
    p.visit(a.w, i+3);
  }
  raw_pick::reduce<false>(p, parts + blockIdx.y*picks, nullptr, nullptr);
}

extern "C" __global__ void draft_pick_final(const raw_pick::Pick* __restrict__ parts,
                                            int* __restrict__ ids, float* __restrict__ values) {
  using namespace draft_fast;
  raw_pick::Pick p{};
  if (threadIdx.x < picks) p = parts[blockIdx.x*picks + threadIdx.x];
  raw_pick::reduce<true>(p, nullptr, ids + blockIdx.x+1, values + blockIdx.x+1);
}

// Project output_norm(d_dx_)[1..15] through selector_hidden [256, H_DIM] BF16.
// One block computes one rank channel across all 15 draft rows.
extern "C" __global__ void __launch_bounds__(256)
draft_selector_hidden(const _Float16* __restrict__ x, const uint16_t* __restrict__ w,
                      float* __restrict__ out) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  static_assert(H_DIM % 256 == 0);
  using Half8 = _Float16 __attribute__((ext_vector_type(8)));
  using Bits8 = uint16_t __attribute__((ext_vector_type(8)));
  const auto* wr = reinterpret_cast<const uint4*>(w + size_t(r) * H_DIM);
  const auto* xr = reinterpret_cast<const Half8*>(x + (wave + 1) * H_DIM);
  // One wave owns rows wave and wave+8. Keep eight independent original
  // stride-256 FMA chains per lane so vector loads do not reassociate them.
  float acc[2][8] = {};
  #pragma unroll 2
  for (int k = lane; k < H_DIM / 8; k += 32) {
    const auto bits = __builtin_bit_cast(Bits8, wr[k]);
    const Half8 a = xr[k];
    const Half8 b = wave < 7 ? xr[H_DIM + k] : Half8{};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wv = __builtin_bit_cast(float, uint32_t(bits[j]) << 16);
      acc[0][j] = fmaf(wv, float(a[j]), acc[0][j]);
      acc[1][j] = fmaf(wv, float(b[j]), acc[1][j]);
    }
  }
  // Original XOR 16,8 now crosses lanes, XOR 4,2,1 is local.
  #pragma unroll
  for (int t = 0; t < 2; ++t) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[t][j] += __shfl_xor(acc[t][j], 2, 32);
      acc[t][j] += __shfl_xor(acc[t][j], 1, 32);
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1)
      #pragma unroll
      for (int j = 0; j < d; ++j) acc[t][j] += acc[t][j+d];
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s += __shfl(acc[t][0], 4*i, 32);
    if (!lane && wave + 8*t < 15) out[(wave + 8*t) * 256 + r] = s;
  }
}
