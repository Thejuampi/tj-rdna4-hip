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

struct Fragments {
  vu4 hdr, codes[4];
  __device__ __forceinline__ Fragments(const Group& g, int lane) : hdr(g.header[lane & 15]) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) codes[j] = g.codes[j][lane];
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
    vu4 hdr = g.header[lane & 15];
    auto dot = [&](int u, float8 a) {
      const float* b = x + sb*256 + u*16 + (lane >> 4)*8;
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc = fmaf(a[i], b[i], acc);
    };
    #pragma unroll 1
    for (int j = 0; j < 4; ++j)
      draft_fast::visit64<float8>(hdr, g.codes[j][lane], j, dot);
  }
  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16) y[sk*rows + rb*16 + lane] = acc;
}

extern "C" __global__ void __launch_bounds__(256, 4)
draft_gemm_v16_q4_k(const _Float16* __restrict__ x, const draft_fast::Group* __restrict__ w,
                    float* __restrict__ y, int T, int rows, int K, int splits) {
  __shared__ half8 tile[16][33];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int c = lane & 15, h = lane >> 4, rb = blockIdx.x * 8 + warp;
  int nsb = K / 256, sk = blockIdx.z, end = (sk+1)*nsb / splits;
  float8 acc = {};
  for (int sb = sk*nsb / splits; sb < end; ++sb) {
    // Unused columns of a short injection may repeat the last valid token.
    const half8* p = reinterpret_cast<const half8*>(x + sb*256) + lane;
    half8 x0 = p[min(warp, T-1)*(K/8)], x1 = p[min(warp+8, T-1)*(K/8)];
    draft_fast::Fragments f(w[rb*nsb+sb], lane);
    tile[warp][lane] = x0;
    tile[warp+8][lane] = x1;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      draft_fast::visit64<half8>(f.hdr, f.codes[j], j, [&](int u, half8 a) {
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(tile[c][2*u+h], a, acc);
      });
      __builtin_amdgcn_sched_barrier(0);
    }
    if (sb+1 < end) __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int t = h*8 + i;
    if (t < T) y[(sk*T + t)*rows + rb*16 + c] = acc[i];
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
      __syncthreads();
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
      __syncthreads();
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
extern "C" __global__ void draft_rms_bf16(const draft_f32x4* __restrict__ x,
                                          const draft_f32x4* __restrict__ w,
                                          draft_f32x4* __restrict__ y,
                                          draft_bf16x4* __restrict__ tiles, float eps) {
  int t = blockIdx.x, start = t * (H_DIM/4);
  float ss = 0;
  for (int i = threadIdx.x; i < H_DIM/4; i += 256) {
    auto v = x[start+i];
    ss += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
  }
  float inv = rsqrtf(block_reduce_sum_shfl(ss) / float(H_DIM) + eps);
  for (int i = threadIdx.x; i < H_DIM/4; i += 256) {
    auto v = x[start+i] * inv * w[i];
    asm volatile("" : "+v"(v)); // BF16 residual must start from the rounded RMS output
    y[start+i] = v;
    int dst = (i/4)*128 + (i&2)*16 + 2*t + (i&1);
    auto hi = __builtin_convertvector(v, draft_bf16x4);
    tiles[dst] = hi;
    tiles[dst+64] = __builtin_convertvector(v - __builtin_convertvector(hi, draft_f32x4), draft_bf16x4);
  }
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

extern "C" __global__ void draft_conv_add(const float* __restrict__ x, const float* __restrict__ dyn,
                                          const float* __restrict__ base, float* __restrict__ residual) {
  int i = blockIdx.x*256 + threadIdx.x;
  float v = draft_fast::conv<1>(x, dyn, base, i);
  asm volatile("" : "+v"(v)); // preserve the FP32 rounding before residual addition
  residual[i] += v;
}

// Fuse ordered split reduction, head normalization and RoPE. The original
// 128-wide tree ends in a descending XOR reduction within wave zero.
extern "C" __global__ void draft_sum_rope(const float* __restrict__ part,
                                          const float* __restrict__ w, const float* __restrict__ invf,
                                          float* __restrict__ q, _Float16* __restrict__ k,
                                          const int* __restrict__ pos, int heads, int splits) {
  __shared__ float sh[128];
  int tid = threadIdx.x, t = blockIdx.x / heads, i = blockIdx.x*128 + tid;
  float v = draft_fast::sum(part+i, 16*heads*128, splits);
  sh[tid] = v*v;
  __syncthreads();
  if (tid < 64) sh[tid] += sh[tid+64];
  __syncthreads();
  if (tid < 32) {
    float ss = wave32_sum_xor(sh[tid]+sh[tid+32]);
    if (!tid) sh[0] = ss;
  }
  __syncthreads();
  float inv = 1.0f / sqrtf(sh[0]*(1.0f/128.0f)+1e-5f);
  __syncthreads();
  sh[tid] = v*inv*w[tid];
  __syncthreads();
  int p = *pos+t;
  float ang = float(p)*invf[tid&63], c = cosf(ang), sn = sinf(ang), other = sh[tid^64];
  float y = tid >= 64 ? sh[tid]*c + other*sn : sh[tid]*c - other*sn;
  asm volatile("" : "+v"(y));
  if (k) k[(p%2064)*1024 + i%1024] = (_Float16)y;
  else q[i] = y;
}

extern "C" __global__ void draft_sum_store(const float* __restrict__ part, _Float16* __restrict__ v,
                                           const int* __restrict__ pos, int splits) {
  int i = blockIdx.x*256 + threadIdx.x;
  v[((*pos+i/1024)%2064)*1024 + i%1024] = (_Float16)draft_fast::sum(part+i, 16*1024, splits);
}

extern "C" __global__ void draft_sum_silu(const float* __restrict__ gate, const float* __restrict__ up,
                                          _Float16* __restrict__ y, int n, int splits) {
  int i = blockIdx.x*256 + threadIdx.x;
  float g = gate[i], u = draft_fast::sum(up+i, n, splits);
  y[i] = (_Float16)((g / (1.0f + expf(-g))) * u);
}

// One block handles adjacent query heads at the same timestep. Both use the
// same four-key loads, but keep draft_att2's eight ordered chunks per head.
extern "C" __global__ void draft_att_half(const float* __restrict__ q,
                                          const _Float16* __restrict__ K,
                                          const _Float16* __restrict__ V,
                                          _Float16* __restrict__ out, const int* __restrict__ pos0p) {
  int pos = *pos0p, h = (blockIdx.x & 15)*2, t = blockIdx.x >> 4;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int lo = max(0, pos+t-2047), hi = pos+16, chunk = (hi-lo+7) >> 3;
  int j0 = lo + warp*chunk, len = min(chunk, hi-j0);
  const float* qp = q + blockIdx.x*256 + lane*4;
  float qv[2][4] = {{qp[0], qp[1], qp[2], qp[3]},
                    {qp[128], qp[129], qp[130], qp[131]}};
  int koff = (h >> 2)*128 + lane*4;
  float m[2] = {-INFINITY, -INFINITY}, z[2] = {}, y[2][4] = {};
  using half4v = _Float16 __attribute__((ext_vector_type(4)));
  int slot = j0 % 2064;
  for (int j = 0; j < len; j += 4) {
    half4v kp[4], vp[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      // Clamp the tail to a live slot; padded entries never enter softmax.
      int r = slot + min(i, len-j-1);
      int off = (r >= 2064 ? r-2064 : r)*1024 + koff;
      kp[i] = *reinterpret_cast<const half4v*>(K + off);
      vp[i] = *reinterpret_cast<const half4v*>(V + off);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (j+i >= len) break;
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        float s = qv[r][0]*float(kp[i][0]) + qv[r][1]*float(kp[i][1]) +
                  qv[r][2]*float(kp[i][2]) + qv[r][3]*float(kp[i][3]);
        s = wave32_sum_xor(s) * ATTN_SCALE;
        float nm = fmaxf(m[r], s), a = exp2f((m[r]-nm)*LOG2E), b = exp2f((s-nm)*LOG2E);
        z[r] = z[r]*a+b;
        m[r] = nm;
        // Match the single-head ISA: round b*V before fusing y*a + (b*V).
        #pragma unroll
        for (int d = 0; d < 4; ++d) y[r][d] = fmaf(y[r][d], a, b*float(vp[i][d]));
      }
    }
    slot += 4;
    if (slot >= 2064) slot -= 2064;
  }
  __shared__ float sm[2][8], sz[2][8], sy[2][8][128];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    if (!lane) { sm[r][warp] = m[r]; sz[r][warp] = z[r]; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sy[r][warp][lane*4+i] = y[r][i];
  }
  __syncthreads();
  int r = threadIdx.x >> 7, d = threadIdx.x & 127;
  float mm = -INFINITY, zz = 0.f, yy = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) mm = fmaxf(mm, sm[r][i]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float w = exp2f((sm[r][i]-mm)*LOG2E);
    zz += sz[r][i]*w;
    yy += sy[r][i][d]*w;
  }
  out[blockIdx.x*256 + threadIdx.x] = (_Float16)(zz > 0.f ? yy/zz : 0.f);
}
