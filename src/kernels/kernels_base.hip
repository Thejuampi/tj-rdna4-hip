#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
using float4_t = float __attribute__((ext_vector_type(4)));
using vi2i = int __attribute__((ext_vector_type(2)));
using vi8i = int __attribute__((ext_vector_type(8)));

static constexpr int H_DIM = 6656;
static constexpr int Q_DIM = 4096;
static constexpr int KV_DIM = 256;
static constexpr int HEADS = 32;
static constexpr int KVH = 2;
static constexpr int HD = 128;
static constexpr int WIN_LOGICAL = 2048;
static constexpr int PAGE_SHIFT = 8; // 256 tokens/page
static constexpr int PAGE_MASK = (1 << PAGE_SHIFT) - 1;
static constexpr float ATTN_SCALE = 0.08838834764831845f; // 1/sqrt(128)
static constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ int gain50_of(int idx) {
  return idx == 0 ? 31 : idx == 1 ? 43 : idx == 2 ? 56 : 74;
}

__device__ __forceinline__ float load_scale(const _Float16* p, int idx) { return (float)p[idx]; }
__device__ __forceinline__ float load_scale(const float* p, int idx) { return p[idx]; }

__device__ __forceinline__ void build_lut01(uint32_t* lut0, uint32_t* lut1) {
  int tid0 = threadIdx.x;
  if (tid0 < 256) {
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      int idx = tid0 + half * 256;
      {
        int g = idx >> 7;
        int a = idx & 127;
        int g50 = gain50_of(g);
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int d = (a / (j == 0 ? 1 : j == 1 ? 3 : j == 2 ? 9 : 27)) % 3;
          packed |= ((uint32_t)(uint8_t)((d - 1) * g50)) << (8 * j);
        }
        lut0[idx] = packed;
      }
      {
        int g = idx & 3;
        int b = idx >> 2;
        int g50 = gain50_of(g);
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int d = (b / (j == 0 ? 1 : j == 1 ? 3 : j == 2 ? 9 : 27)) % 3;
          packed |= ((uint32_t)(uint8_t)((d - 1) * g50)) << (8 * j);
        }
        lut1[idx] = packed;
      }
    }
  }
}

__device__ __forceinline__ vi2i q4_expand_i8(uint32_t bits) {
  uint32_t lo = (bits & 0xFu) | (((bits >> 4) & 0xFu) << 8) |
                (((bits >> 8) & 0xFu) << 16) | (((bits >> 12) & 0xFu) << 24);
  uint32_t hi = ((bits >> 16) & 0xFu) | (((bits >> 20) & 0xFu) << 8) |
                (((bits >> 24) & 0xFu) << 16) | (((bits >> 28) & 0xFu) << 24);
  lo = ((lo << 1) + 0x71717171u) ^ 0x80808080u;
  hi = ((hi << 1) + 0x71717171u) ^ 0x80808080u;
  return (vi2i){(int)lo, (int)hi};
}

__device__ __forceinline__ float block_reduce_sum(float v, float* sh) {
  int tid = threadIdx.x;
  sh[tid] = v;
  __syncthreads();
  for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  return sh[0];
}

// =========================================================================
// Load-time ternary repack kernels (reused scratch, zero bloat)
// =========================================================================
extern "C" __global__ void repack_ternary(const uint8_t* __restrict__ q3,
                                          uint8_t* __restrict__ q2, int64_t total) {
  int64_t oidx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t base = oidx * 4;
  if (base >= total) return;
  uint32_t out = 0;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    int64_t idx = base + j;
    if (idx < total) {
      int64_t grp = idx / 5;
      int p = (int)(idx - grp * 5);
      int pow3 = (p == 0) ? 1 : (p == 1) ? 3 : (p == 2) ? 9 : (p == 3) ? 27 : 81;
      int code = (q3[grp] / pow3) % 3;
      out |= (uint32_t)code << (2 * j);
    }
  }
  q2[oidx] = (uint8_t)out;
}

extern "C" __global__ void repack_p16(const uint8_t* __restrict__ q2,
                                      const uint8_t* __restrict__ g,
                                      uint8_t* __restrict__ P16, int rows, int K) {
  int nseg = K >> 7;
  int seg = blockIdx.x % nseg;
  int brow = blockIdx.x / nseg;
  int tid = threadIdx.x;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int warp = tid >> 5;
  int row = brow * 128 + warp * 16 + c;
  uint8_t* dst = P16 + ((int64_t)blockIdx.x * 256 + tid) * 16;
  if (row >= rows) return;
  int gcols = K >> 6;
  #pragma unroll
  for (int u = 0; u < 8; u++) {
    int64_t idx = (int64_t)row * K + seg * 128 + u * 16 + h * 8;
    uint32_t chunk = *(const uint16_t*)(q2 + (idx >> 2));
    int c0 = (chunk >> 0) & 3, c1 = (chunk >> 2) & 3, c2 = (chunk >> 4) & 3, c3 = (chunk >> 6) & 3;
    int c4 = (chunk >> 8) & 3, c5 = (chunk >> 10) & 3, c6 = (chunk >> 12) & 3, c7 = (chunk >> 14) & 3;
    int a = c0 + 3 * c1 + 9 * c2 + 27 * c3;
    int b = c4 + 3 * c5 + 9 * c6 + 27 * c7;
    int gi = (g[(int64_t)row * gcols + seg * 2 + (u >> 2)] >> ((u & 3) * 2)) & 3;
    *(uint16_t*)(dst + 2 * u) = (uint16_t)(a | (gi << 7) | (b << 9));
  }
}

// =========================================================================
// Norms, elementwise, RoPE, KV write (paged full + ring sliding)
// =========================================================================
extern "C" __global__ void rms_norm(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ y, int N, float eps, int mode) {
  __shared__ float sh[256];
  int tok = blockIdx.x;
  int tid = threadIdx.x;
  float ss = 0.f;
  const float* xr = x + (int64_t)tok * N;
  for (int i = tid; i < N; i += 256) ss += xr[i] * xr[i];
  float total = block_reduce_sum(ss, sh);
  float inv = 1.0f / sqrtf(total / (float)N + eps);
  float* yr = y + (int64_t)tok * N;
  for (int i = tid; i < N; i += 256) {
    float scale = (mode == 2) ? 1.0f : (mode == 0 ? (1.0f + w[i]) : w[i]);
    yr[i] = xr[i] * inv * scale;
  }
}

extern "C" __global__ void rms_norm_add(float* __restrict__ x,
                                        const float* __restrict__ src,
                                        const float* __restrict__ w,
                                        int N, float eps) {
  __shared__ float sh[256];
  int tok = blockIdx.x;
  int tid = threadIdx.x;
  float ss = 0.f;
  const float* sr = src + (int64_t)tok * N;
  for (int i = tid; i < N; i += 256) ss += sr[i] * sr[i];
  float total = block_reduce_sum(ss, sh);
  float inv = 1.0f / sqrtf(total / (float)N + eps);
  float* xr = x + (int64_t)tok * N;
  for (int i = tid; i < N; i += 256) {
    xr[i] += sr[i] * inv * (1.0f + w[i]);
  }
}

extern "C" __global__ void silu_mul(const float* __restrict__ gate,
                                    const float* __restrict__ up,
                                    float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

extern "C" __global__ void sigmoid_mul(const float* __restrict__ attn,
                                       const float* __restrict__ gate,
                                       float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = gate[i];
    out[i] = attn[i] * (1.0f / (1.0f + expf(-g)));
  }
}

extern "C" __global__ void qk_norm(float* __restrict__ x, int heads, float scale) {
  __shared__ float sh[128];
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  float* v = x + (int64_t)bid * 128;
  sh[tid] = v[tid] * v[tid];
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (tid < stride) sh[tid] += sh[tid + stride];
    __syncthreads();
  }
  float inv = scale / sqrtf(sh[0] * (1.0f / 128.0f) + 1e-5f);
  v[tid] *= inv;
}

extern "C" __global__ void rope(float* __restrict__ q, float* __restrict__ k,
                                const float* __restrict__ invf, const int* pos0p) {
  int pos0 = *pos0p;
  int bid = blockIdx.x;
  int tok = bid / 34;
  int head = bid - tok * 34;
  int d = threadIdx.x;
  if (d >= 64) return;
  float* base = (head < 32) ? (q + (int64_t)tok * Q_DIM + head * HD)
                            : (k + (int64_t)tok * KV_DIM + (head - 32) * HD);
  float ang = (float)(pos0 + tok) * invf[d];
  float c = cosf(ang), s = sinf(ang);
  float v0 = base[d];
  float v1 = base[d + 64];
  base[d] = v0 * c - v1 * s;
  base[d + 64] = v1 * c + v0 * s;
}

// Ring sliding KV write (wphys > 0). grid=T, block=256.
extern "C" __global__ void kv_write_ring(const float* __restrict__ ksrc,
                                         const float* __restrict__ vsrc,
                                         _Float16* __restrict__ kdst,
                                         _Float16* __restrict__ vdst,
                                         const int* pos0p, int wphys) {
  int pos0 = *pos0p;
  int tok = blockIdx.x;
  int d = threadIdx.x;
  int slot = (pos0 + tok) % wphys;
  kdst[(int64_t)slot * KV_DIM + d] = (_Float16)ksrc[(int64_t)tok * KV_DIM + d];
  vdst[(int64_t)slot * KV_DIM + d] = (_Float16)vsrc[(int64_t)tok * KV_DIM + d];
}

// Paged full KV write. K/V pool layout: [total_pages][PAGE_TOKENS=256][KV_DIM=256] fp16.
// page_table[logical_page] -> physical_page. grid=T, block=256.
extern "C" __global__ void kv_write_paged(const float* __restrict__ ksrc,
                                          const float* __restrict__ vsrc,
                                          _Float16* __restrict__ kpool,
                                          _Float16* __restrict__ vpool,
                                          const int* __restrict__ ptable,
                                          const int* pos0p) {
  int pos0 = *pos0p;
  int tok = blockIdx.x;
  int d = threadIdx.x;
  int p = pos0 + tok;
  int lpage = p >> PAGE_SHIFT;
  int off = p & PAGE_MASK;
  int ppage = ptable[lpage];
  int64_t dst = (((int64_t)ppage << PAGE_SHIFT) + off) * KV_DIM + d;
  kpool[dst] = (_Float16)ksrc[(int64_t)tok * KV_DIM + d];
  vpool[dst] = (_Float16)vsrc[(int64_t)tok * KV_DIM + d];
}

// =========================================================================
// Hadamard512 prep & dynamic INT8 activation quantization
// =========================================================================
extern "C" __global__ void prep_hadamard(const float* __restrict__ x,
                                         const float* __restrict__ d,
                                         float* __restrict__ z, int K) {
  __shared__ float a[512];
  int blk = blockIdx.x;
  int per = K >> 9;
  int tok = blk / per;
  int seg = blk - tok * per;
  int base = tok * K + seg * 512 + threadIdx.x;
  a[threadIdx.x] = x[base] * d[seg * 512 + threadIdx.x];
  __syncthreads();
  for (int len = 1; len < 512; len <<= 1) {
    int i = threadIdx.x;
    if (((i / len) & 1) == 0) {
      float u = a[i];
      float v = a[i + len];
      a[i] = u + v;
      a[i + len] = u - v;
    }
    __syncthreads();
  }
  z[base] = a[threadIdx.x] * 0.04419417382415922f;
}

__device__ __forceinline__ void fwht512_quant_store(float4 r, int tid, int tok, int seg,
                                                    int K, int T,
                                                    int8_t* __restrict__ q,
                                                    float* __restrict__ scales) {
  __shared__ float4 a4[128];
  __shared__ float red[4];
  float n0 = r.x + r.y, n1 = r.x - r.y, n2 = r.z + r.w, n3 = r.z - r.w;
  r = {n0, n1, n2, n3};
  n0 = r.x + r.z; n1 = r.y + r.w; n2 = r.x - r.z; n3 = r.y - r.w;
  r = {n0, n1, n2, n3};
  const unsigned long long M = 0xFFFFFFFFull;
  #pragma unroll
  for (int st = 0; st < 3; st++) {
    int sh = 1 << st;
    float4 p;
    p.x = __shfl_xor_sync(M, r.x, sh);
    p.y = __shfl_xor_sync(M, r.y, sh);
    p.z = __shfl_xor_sync(M, r.z, sh);
    p.w = __shfl_xor_sync(M, r.w, sh);
    bool lo = ((tid & sh) == 0);
    r = lo ? float4{r.x + p.x, r.y + p.y, r.z + p.z, r.w + p.w}
           : float4{p.x - r.x, p.y - r.y, p.z - r.z, p.w - r.w};
  }
  a4[tid] = r;
  __syncthreads();
  #pragma unroll
  for (int st = 0; st < 4; st++) {
    int xord = 8 << st;
    int bit = 32 << st;
    if (((tid * 4) & bit) == 0) {
      float4 u = a4[tid];
      float4 v = a4[tid + xord];
      a4[tid] = {u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w};
      a4[tid + xord] = {u.x - v.x, u.y - v.y, u.z - v.z, u.w - v.w};
    }
    __syncthreads();
  }
  float4 v = a4[tid];
  const float isn = 0.04419417382415922f;
  v = {v.x * isn, v.y * isn, v.z * isn, v.w * isn};
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(M, m, off));
  int lane = tid & 31;
  int warp = tid >> 5;
  if (lane == 0) red[warp] = m;
  __syncthreads();
  float gmax = red[warp];
  float sc = gmax * (1.0f / 127.0f);
  if (sc == 0.f) sc = 1.f;
  float inv = 1.0f / sc;
  int c0 = max(-127, min(127, (int)lrintf(v.x * inv)));
  int c1 = max(-127, min(127, (int)lrintf(v.y * inv)));
  int c2 = max(-127, min(127, (int)lrintf(v.z * inv)));
  int c3 = max(-127, min(127, (int)lrintf(v.w * inv)));
  uint32_t packed = (uint32_t)(uint8_t)(int8_t)c0 | ((uint32_t)(uint8_t)(int8_t)c1 << 8) |
                    ((uint32_t)(uint8_t)(int8_t)c2 << 16) | ((uint32_t)(uint8_t)(int8_t)c3 << 24);
  *(uint32_t*)(q + (int64_t)tok * K + seg * 512 + tid * 4) = packed;
  if (lane == 0) scales[(seg * 4 + warp) * T + tok] = sc * 0.02f;
}

extern "C" __global__ void prep_quant_i8b_v2(const float* __restrict__ x,
                                             const float* __restrict__ d,
                                             int8_t* __restrict__ q,
                                             float* __restrict__ scales, int K, int T) {
  int blk = blockIdx.x;
  int per = K >> 9;
  int tok = blk / per;
  int seg = blk - tok * per;
  int tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 xv = *(const float4*)(x + base);
  float4 dv = *(const float4*)(d + seg * 512 + tid * 4);
  fwht512_quant_store({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, tok, seg, K, T, q, scales);
}

extern "C" __global__ void prep_quant_i8b_sig_v2(const float* __restrict__ attn,
                                                 const float* __restrict__ gate,
                                                 const float* __restrict__ d,
                                                 int8_t* __restrict__ q,
                                                 float* __restrict__ scales, int K, int T) {
  int blk = blockIdx.x;
  int per = K >> 9;
  int tok = blk / per;
  int seg = blk - tok * per;
  int tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 av = *(const float4*)(attn + base);
  float4 gv = *(const float4*)(gate + base);
  float4 dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {av.x * (1.0f / (1.0f + expf(-gv.x))) * dv.x,
              av.y * (1.0f / (1.0f + expf(-gv.y))) * dv.y,
              av.z * (1.0f / (1.0f + expf(-gv.z))) * dv.z,
              av.w * (1.0f / (1.0f + expf(-gv.w))) * dv.w};
  fwht512_quant_store(r, tid, tok, seg, K, T, q, scales);
}

extern "C" __global__ void prep_quant_silu_v2(const float* __restrict__ x1,
                                              const float* __restrict__ x2,
                                              const float* __restrict__ d,
                                              int8_t* __restrict__ q,
                                              float* __restrict__ scales, int K, int T) {
  int blk = blockIdx.x;
  int per = K >> 9;
  int tok = blk / per;
  int seg = blk - tok * per;
  int tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 g4 = *(const float4*)(x1 + base);
  float4 u4 = *(const float4*)(x2 + base);
  float4 dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {(g4.x / (1.0f + expf(-g4.x))) * u4.x * dv.x,
              (g4.y / (1.0f + expf(-g4.y))) * u4.y * dv.y,
              (g4.z / (1.0f + expf(-g4.z))) * u4.z * dv.z,
              (g4.w / (1.0f + expf(-g4.w))) * u4.w * dv.w};
  fwht512_quant_store(r, tid, tok, seg, K, T, q, scales);
}

// =========================================================================
// GEMV (T=1) & split-K reduction — templated on ScaleT (_Float16 or float)
// =========================================================================
template <typename ScaleT>
__device__ __forceinline__ void gemv_ternary_p16sk_body(const float* __restrict__ z,
                                                        const uint8_t* __restrict__ P,
                                                        const ScaleT* __restrict__ s,
                                                        float* __restrict__ y,
                                                        int rows, int K, int nsk) {
  int tid = threadIdx.x;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int warp = tid >> 5;
  int row = blockIdx.x * 128 + warp * 16 + c;
  bool rowok = row < rows;
  __shared__ uint32_t lutI0[512];
  __shared__ uint32_t lutI1[512];
  build_lut01(lutI0, lutI1);
  __syncthreads();
  if (!rowok) return;
  int nb128 = K >> 7;
  int segper = (nb128 + nsk - 1) / nsk;
  int seg0 = blockIdx.y * segper;
  int seg1 = min(nb128, seg0 + segper);
  const uint8_t* Pb = P + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  float acc = 0.f;
  for (int seg = seg0; seg < seg1; seg++) {
    uint4 c4 = *(const uint4*)(Pb + (int64_t)seg * 256 * 16);
    uint32_t cw[4] = {c4.x, c4.y, c4.z, c4.w};
    float wsc = load_scale(s, (int64_t)row * nb128 + seg) * 0.02f;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kpos = seg * 128 + u * 16 + h * 8;
      float4 za = *(const float4*)(z + kpos);
      float4 zb = *(const float4*)(z + kpos + 4);
      uint32_t x = (cw[u >> 1] >> ((u & 1) * 16)) & 0xFFFFu;
      uint32_t p0 = lutI0[x & 511u];
      uint32_t p1 = lutI1[x >> 7];
      float ssum = za.x * (float)(int8_t)(p0)
                 + za.y * (float)(int8_t)(p0 >> 8)
                 + za.z * (float)(int8_t)(p0 >> 16)
                 + za.w * (float)(int8_t)(p0 >> 24)
                 + zb.x * (float)(int8_t)(p1)
                 + zb.y * (float)(int8_t)(p1 >> 8)
                 + zb.z * (float)(int8_t)(p1 >> 16)
                 + zb.w * (float)(int8_t)(p1 >> 24);
      acc += ssum * wsc;
    }
  }
  acc += __shfl_xor_sync(0xFFFFFFFFull, acc, 16);
  if (h == 0) y[(int64_t)blockIdx.y * rows + row] = acc;
}

extern "C" __global__ void gemv_ternary_p16sk_f16(const float* z, const uint8_t* P, const _Float16* s, float* y, int rows, int K, int nsk) {
  gemv_ternary_p16sk_body< _Float16 >(z, P, s, y, rows, K, nsk);
}
extern "C" __global__ void gemv_ternary_p16sk_f32(const float* z, const uint8_t* P, const float* s, float* y, int rows, int K, int nsk) {
  gemv_ternary_p16sk_body< float >(z, P, s, y, rows, K, nsk);
}

template <typename ScaleT>
__device__ __forceinline__ void gemv_q4_body(const float* __restrict__ z,
                                             const uint8_t* __restrict__ q,
                                             const ScaleT* __restrict__ s,
                                             float* __restrict__ y, int rows, int K) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  int nb64 = K >> 6;
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  float acc = 0.f;
  uint4 packed = {0, 0, 0, 0};
  if (lane * 32 < K) packed = *(const uint4*)(qrow + lane * 16);
  for (int base = 0; base < K; base += 1024) {
    int kk0 = base + lane * 32;
    int nk0 = kk0 + 1024;
    uint4 nxt = {0, 0, 0, 0};
    if (nk0 < K) nxt = *(const uint4*)(qrow + (nk0 >> 1));
    if (kk0 < K) {
      float sc = load_scale(s, (int64_t)row * nb64 + (kk0 >> 6));
      uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
      #pragma unroll
      for (int w4 = 0; w4 < 4; w4++) {
        uint32_t word = words[w4];
        #pragma unroll
        for (int c8 = 0; c8 < 8; c8++) {
          float code = (float)((word >> (c8 * 4)) & 15u) - 7.5f;
          acc += __ldg(z + kk0 + w4 * 8 + c8) * (code * sc);
        }
      }
    }
    packed = nxt;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFull, acc, off);
  if (lane == 0) y[row] = acc;
}

extern "C" __global__ void gemv_q4_f16(const float* z, const uint8_t* q, const _Float16* s, float* y, int rows, int K) {
  gemv_q4_body< _Float16 >(z, q, s, y, rows, K);
}
extern "C" __global__ void gemv_q4_f32(const float* z, const uint8_t* q, const float* s, float* y, int rows, int K) {
  gemv_q4_body< float >(z, q, s, y, rows, K);
}

extern "C" __global__ void gemv_int8(const float* __restrict__ z,
                                     const int8_t* __restrict__ q,
                                     const float* __restrict__ s,
                                     float* __restrict__ y, int rows, int K) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  int nb64 = K >> 6;
  const int8_t* qrow = q + (int64_t)row * K;
  float acc = 0.f;
  for (int kk = lane * 4; kk < K; kk += 128) {
    float sc = s[(int64_t)row * nb64 + (kk >> 6)];
    int8_t v0 = qrow[kk], v1 = qrow[kk+1], v2 = qrow[kk+2], v3 = qrow[kk+3];
    acc += (z[kk]*v0 + z[kk+1]*v1 + z[kk+2]*v2 + z[kk+3]*v3) * sc;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFull, acc, off);
  if (lane == 0) y[row] = acc;
}

extern "C" __global__ void sum_partials(const float* __restrict__ part,
                                        float* __restrict__ y, int n, int S) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  float4 acc = *(const float4*)(part + i);
  for (int s2 = 1; s2 < S; s2++) {
    float4 v = *(const float4*)(part + (int64_t)s2 * n + i);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  *(float4*)(y + i) = acc;
}

// =========================================================================
// GEMM (T=16, T=256) — templated on ScaleT (_Float16 or float)
// =========================================================================
template <typename ScaleT>
__device__ __forceinline__ void gemm_i8lutb_v16p16sk_body(const int8_t* __restrict__ qa,
                                                          const float* __restrict__ ascales,
                                                          const uint8_t* __restrict__ P,
                                                          const ScaleT* __restrict__ s,
                                                          float* __restrict__ y,
                                                          int T, int rows, int K, int nsk) {
  __shared__ uint32_t lut0[512];
  __shared__ uint32_t lut1[512];
  __shared__ int8_t Bsh[16 * 136];
  __shared__ float assh[16];
  build_lut01(lut0, lut1);
  __syncthreads();
  int tid = threadIdx.x;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int warp = tid >> 5;
  int row = blockIdx.x * 128 + warp * 16 + c;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  int segper = (nb128 + nsk - 1) / nsk;
  int seg0 = (int)blockIdx.z * segper;
  int seg1 = min(nb128, seg0 + segper);
  float8 accf = {};
  const uint8_t* Pb = P + (int64_t)blockIdx.x * nb128 * 256 * 16;
  for (int seg = seg0; seg < seg1; seg++) {
    int kb = seg * 128;
    if (tid < 128) {
      int tok = tid >> 3;
      int kk = (tid & 7) * 16;
      uint4 v = *(const uint4*)(qa + (int64_t)tok * K + kb + kk);
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    if (tid < 16) assh[tid] = ascales[seg * T + tid];
    __syncthreads();
    float wsc = rowok ? load_scale(s, (int64_t)row * nb128 + seg) : 0.f;
    uint4 c4 = rowok ? *(const uint4*)(Pb + (int64_t)seg * 256 * 16 + tid * 16) : (uint4){0, 0, 0, 0};
    uint32_t cw[4] = {c4.x, c4.y, c4.z, c4.w};
    vi8i acci = {};
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kpos = u * 16 + h * 8;
      uint32_t x = (cw[u >> 1] >> ((u & 1) * 16)) & 0xFFFFu;
      vi2i A = {(int)lut0[x & 511u], (int)lut1[x >> 7]};
      vi2i B = *(const vi2i*)&Bsh[c * 136 + kpos];
      acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci, false);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int tok = h * 8 + i;
      accf[i] += (float)acci[i] * (assh[tok] * wsc);
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int tok = h * 8 + i;
      if (tok < T) y[((int64_t)blockIdx.z * T + tok) * rows + row] = accf[i];
    }
  }
}

extern "C" __global__ void gemm_i8lutb_v16p16sk_f16(const int8_t* qa, const float* ascales, const uint8_t* P, const _Float16* s, float* y, int T, int rows, int K, int nsk) {
  gemm_i8lutb_v16p16sk_body< _Float16 >(qa, ascales, P, s, y, T, rows, K, nsk);
}
extern "C" __global__ void gemm_i8lutb_v16p16sk_f32(const int8_t* qa, const float* ascales, const uint8_t* P, const float* s, float* y, int T, int rows, int K, int nsk) {
  gemm_i8lutb_v16p16sk_body< float >(qa, ascales, P, s, y, T, rows, K, nsk);
}

#define FORM_P16(OUTV, XV) do { \
  uint32_t x_ = (XV); \
  (OUTV) = (vi2i){(int)lut0[x_ & 511u], (int)lut1[x_ >> 7]}; \
} while (0)

template <typename ScaleT>
__device__ __forceinline__ void gemm_i8lutb_g7pipe_p16_body(const int8_t* __restrict__ qa,
                                                            const float* __restrict__ ascales,
                                                            const uint8_t* __restrict__ q,
                                                            const ScaleT* __restrict__ s,
                                                            float* __restrict__ y,
                                                            int T, int rows, int K) {
  __shared__ uint32_t lut0[512];
  __shared__ uint32_t lut1[512];
  __shared__ int8_t Bsh[4 * 16 * 136];
  __shared__ float assh[64];
  build_lut01(lut0, lut1);
  __syncthreads();
  int tid = threadIdx.x;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int rowBlock = (int)blockIdx.x;
  int tokBlock = (int)blockIdx.y;
  if (gridDim.y == 1 && (int)gridDim.x > ((rows + 127) >> 7)) {
    int GY = (T + 63) >> 6;
    int GX = (rows + 127) >> 7;
    int index_m = (int)blockIdx.x / GY;
    int index_n = (int)blockIdx.x % GY;
    const int GROUP = 8;
    int group_rows = (index_m < GX - GX % GROUP) ? GROUP : max(1, GX % GROUP);
    int group = index_m / GROUP;
    int local = index_n + (index_m % GROUP) * GY;
    tokBlock = local / group_rows;
    rowBlock = group * GROUP + (local % group_rows);
  }
  int row = rowBlock * 128 + (tid >> 5) * 16 + c;
  int tok0 = tokBlock * 4 * 16;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = (float8){};
  uint32_t bits_cur[8] = {};
  uint32_t bits_nxt[8] = {};
  vi2i A_cur[8];
  vi2i A_nxt[8];
  if (rowok) {
    uint4 c4 = *(const uint4*)(q + (((int64_t)rowBlock * nb128 + 0) * 256 + tid) * 16);
    const uint32_t* cw = (const uint32_t*)&c4;
    #pragma unroll
    for (int u = 0; u < 8; u++) bits_cur[u] = (cw[u >> 1] >> ((u & 1) * 16)) & 0xFFFFu;
  }
  #pragma unroll
  for (int u = 0; u < 8; u++) FORM_P16(A_cur[u], bits_cur[u]);
  for (int kb = 0; kb < K; kb += 128) {
    if (kb + 128 < K && rowok) {
      uint4 c4 = *(const uint4*)(q + (((int64_t)rowBlock * nb128 + ((kb >> 7) + 1)) * 256 + tid) * 16);
      const uint32_t* cw = (const uint32_t*)&c4;
      #pragma unroll
      for (int u = 0; u < 8; u++) bits_nxt[u] = (cw[u >> 1] >> ((u & 1) * 16)) & 0xFFFFu;
    }
    if (tid < 64) {
      int gt2 = tok0 + tid;
      assh[tid] = (gt2 < T) ? ascales[(kb >> 7) * T + gt2] : 0.f;
    }
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256;
      int tok = idx >> 3;
      int kk = (idx & 7) * 16;
      int gt = tok0 + tok;
      uint4 v = {0, 0, 0, 0};
      if (gt < T) v = *(const uint4*)(qa + (int64_t)gt * K + kb + kk);
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    __syncthreads();
    if (kb + 128 < K) {
      #pragma unroll
      for (int u = 0; u < 8; u++) FORM_P16(A_nxt[u], bits_nxt[u]);
    }
    float wsc = rowok ? load_scale(s, (int64_t)row * nb128 + (kb >> 7)) : 0.f;
    vi8i acci[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acci[t] = (vi8i){};
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kpos = u * 16 + h * 8;
      vi2i A = A_cur[u];
      #pragma unroll
      for (int t = 0; t < 4; t++) {
        vi2i B = *(const vi2i*)&Bsh[(t * 16 + c) * 136 + kpos];
        acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      float4 cv0 = *(const float4*)&assh[t * 16 + h * 8];
      float4 cv1 = *(const float4*)&assh[t * 16 + h * 8 + 4];
      accf[t][0] += (float)acci[t][0] * (cv0.x * wsc);
      accf[t][1] += (float)acci[t][1] * (cv0.y * wsc);
      accf[t][2] += (float)acci[t][2] * (cv0.z * wsc);
      accf[t][3] += (float)acci[t][3] * (cv0.w * wsc);
      accf[t][4] += (float)acci[t][4] * (cv1.x * wsc);
      accf[t][5] += (float)acci[t][5] * (cv1.y * wsc);
      accf[t][6] += (float)acci[t][6] * (cv1.z * wsc);
      accf[t][7] += (float)acci[t][7] * (cv1.w * wsc);
    }
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < 8; u++) A_cur[u] = A_nxt[u];
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[(int64_t)tok * rows + row] = accf[t][i];
      }
    }
  }
}

extern "C" __global__ void gemm_i8lutb_g7pipe_p16_f16(const int8_t* qa, const float* ascales, const uint8_t* q, const _Float16* s, float* y, int T, int rows, int K) {
  gemm_i8lutb_g7pipe_p16_body< _Float16 >(qa, ascales, q, s, y, T, rows, K);
}
extern "C" __global__ void gemm_i8lutb_g7pipe_p16_f32(const int8_t* qa, const float* ascales, const uint8_t* q, const float* s, float* y, int T, int rows, int K) {
  gemm_i8lutb_g7pipe_p16_body< float >(qa, ascales, q, s, y, T, rows, K);
}

template <typename ScaleT>
__device__ __forceinline__ void gemm_q4_i8_sk128_body(const int8_t* __restrict__ qa,
                                                      const float* __restrict__ ascales,
                                                      const uint8_t* __restrict__ q,
                                                      const ScaleT* __restrict__ s,
                                                      float* __restrict__ y,
                                                      int T, int rows, int K, int skchunk) {
  __shared__ int8_t Bsh[64 * 136];
  __shared__ float assh[64];
  __shared__ float wssh[128 * 2];
  int tid = threadIdx.x;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int rowloc = (tid >> 5) * 16 + c;
  int row = blockIdx.x * 128 + rowloc;
  int tok0 = blockIdx.y * 64;
  bool rowok = row < rows;
  int nb64 = K >> 6;
  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = (float8){};
  int kb0s = blockIdx.z * skchunk;
  int kb1s = min(K, kb0s + skchunk);
  for (int kb = kb0s; kb < kb1s; kb += 128) {
    if (tid < 64) {
      int gt2 = tok0 + tid;
      assh[tid] = (gt2 < T) ? ascales[(kb >> 7) * T + gt2] : 0.f;
    }
    int grow2 = blockIdx.x * 128 + (tid >> 1);
    wssh[tid] = (grow2 < rows) ? load_scale(s, (int64_t)grow2 * nb64 + (kb >> 6) + (tid & 1)) * 25.0f : 0.f;
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256;
      int tok = idx >> 3;
      int kk = (idx & 7) * 16;
      int gt = tok0 + tok;
      uint4 v = {0, 0, 0, 0};
      if (gt < T) v = *(const uint4*)(qa + (int64_t)gt * K + kb + kk);
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      float wsc = wssh[rowloc * 2 + half];
      vi8i acci[4];
      #pragma unroll
      for (int t = 0; t < 4; t++) acci[t] = (vi8i){};
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int kpos = half * 64 + u * 16 + h * 8;
        vi2i A = {0, 0};
        if (rowok) {
          uint32_t bits = *(const uint32_t*)(q + (int64_t)row * (K >> 1) + ((kb + kpos) >> 1));
          A = q4_expand_i8(bits);
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          vi2i B = *(const vi2i*)&Bsh[(t * 16 + c) * 136 + kpos];
          acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
        }
      }
      #pragma unroll
      for (int t = 0; t < 4; t++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          accf[t][i] += (float)acci[t][i] * (assh[t * 16 + h * 8 + i] * wsc);
        }
      }
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[((int64_t)blockIdx.z * T + tok) * rows + row] = accf[t][i];
      }
    }
  }
}

extern "C" __global__ void gemm_q4_i8_sk128_f16(const int8_t* qa, const float* ascales, const uint8_t* q, const _Float16* s, float* y, int T, int rows, int K, int skchunk) {
  gemm_q4_i8_sk128_body< _Float16 >(qa, ascales, q, s, y, T, rows, K, skchunk);
}
extern "C" __global__ void gemm_q4_i8_sk128_f32(const int8_t* qa, const float* ascales, const uint8_t* q, const float* s, float* y, int T, int rows, int K, int skchunk) {
  gemm_q4_i8_sk128_body< float >(qa, ascales, q, s, y, T, rows, K, skchunk);
}

// =========================================================================
// Exact Paged Attention (0..288K): FP16 WMMA GQA, zero global transpose,
// deterministic split-K merge. Works for both ring sliding & paged full KV!
// =========================================================================
__device__ __forceinline__ int64_t kv_slot_offset(int key, int wphys, const int* __restrict__ ptable) {
  if (wphys > 0) return (int64_t)(key % wphys) * KV_DIM;
  int ppage = ptable[key >> PAGE_SHIFT];
  return (((int64_t)ppage << PAGE_SHIFT) + (key & PAGE_MASK)) * KV_DIM;
}

extern "C" __global__ void attention_paged_gqa_sk(const float* __restrict__ Q,
                                                  const _Float16* __restrict__ Kb,
                                                  const _Float16* __restrict__ Vb,
                                                  const int* __restrict__ ptable,
                                                  float* __restrict__ pacc,
                                                  float* __restrict__ pm,
                                                  float* __restrict__ pl,
                                                  const int* pos0p,
                                                  int T, int wphys, int S) {
  __shared__ _Float16 Psh[8 * 16 * 64];
  int tid = threadIdx.x;
  int warp = (int)blockIdx.x * 8 + (tid >> 5);
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int split = warp % S;
  int tk = warp / S;
  int kv = tk & 1;
  int tok = tk >> 1;
  if (tok >= T) return;
  int hb = kv * 16;
  int pos0 = *pos0p;
  int p = pos0 + tok;
  int lo = (wphys > 0) ? max(0, p - (WIN_LOGICAL - 1)) : 0;
  int hi = p;
  int vis = hi - lo + 1;
  int chunk = (vis + S - 1) / S;
  int clo = lo + split * chunk;
  int chi = min(hi, clo + chunk - 1);
  float8 accO[8];
  #pragma unroll
  for (int d = 0; d < 8; d++) accO[d] = {};
  float m[8];
  float l[8] = {};
  #pragma unroll
  for (int i = 0; i < 8; i++) m[i] = -1e30f;

  if (chi >= clo) {
    half8 Qf[8];
    const float* qrow = Q + (int64_t)tok * Q_DIM + (hb + c) * HD;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kpos = u * 16 + h * 8;
      float4 fa = *(const float4*)(qrow + kpos);
      float4 fb = *(const float4*)(qrow + kpos + 4);
      half8 hv = {(_Float16)fa.x, (_Float16)fa.y, (_Float16)fa.z, (_Float16)fa.w,
                  (_Float16)fb.x, (_Float16)fb.y, (_Float16)fb.z, (_Float16)fb.w};
      Qf[u] = hv;
    }
    const _Float16* Kb_kv = Kb + kv * HD;
    const _Float16* Vb_kv = Vb + kv * HD;
    _Float16* Psh_w = Psh + (tid >> 5) * 16 * 64;
    for (int kb0 = clo & ~63; kb0 <= chi; kb0 += 64) {
      float8 accS[4];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) accS[nt] = {};
      int64_t koff[4];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int key = min(max(kb0 + nt * 16 + c, clo), chi);
        koff[nt] = kv_slot_offset(key, wphys, ptable);
      }
      #pragma unroll
      for (int u = 0; u < 8; u++) {
        int kpos = u * 16 + h * 8;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          half8 Kf = *(const half8*)(Kb_kv + koff[nt] + kpos);
          accS[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf, accS[nt]);
        }
      }
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int key = kb0 + nt * 16 + c;
        bool valid = (key >= clo) && (key <= chi);
        #pragma unroll
        for (int i = 0; i < 8; i++) accS[nt][i] = valid ? accS[nt][i] * ATTN_SCALE : -1e30f;
      }
      float bmax[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        float v = accS[0][i];
        #pragma unroll
        for (int nt = 1; nt < 4; nt++) v = fmaxf(v, accS[nt][i]);
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFull, v, off));
        bmax[i] = v;
      }
      float sf[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        float nm = fmaxf(m[i], bmax[i]);
        sf[i] = exp2f((m[i] - nm) * LOG2E);
        m[i] = nm;
      }
      #pragma unroll
      for (int d = 0; d < 8; d++)
        #pragma unroll
        for (int i = 0; i < 8; i++) accO[d][i] *= sf[i];
      #pragma unroll
      for (int i = 0; i < 8; i++) l[i] *= sf[i];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          float p_ = exp2f((accS[nt][i] - m[i]) * LOG2E);
          float ssum = p_;
          #pragma unroll
          for (int off = 1; off < 16; off <<= 1) ssum += __shfl_xor_sync(0xFFFFFFFFull, ssum, off);
          l[i] += ssum;
          Psh_w[(h * 8 + i) * 64 + nt * 16 + c] = (_Float16)p_;
        }
      }
      __syncwarp();
      #pragma unroll
      for (int kt = 0; kt < 4; kt++) {
        int kpos = kt * 16 + h * 8;
        int64_t voff[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
          int key = min(max(kb0 + kpos + j, clo), chi);
          voff[j] = kv_slot_offset(key, wphys, ptable);
        }
        half8 Pf = *(const half8*)&Psh_w[c * 64 + kpos];
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
          half8 Vf;
          #pragma unroll
          for (int j = 0; j < 8; j++) Vf[j] = Vb_kv[voff[j] + dt * 16 + c];
          accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf, Vf, accO[dt]);
        }
      }
      __syncwarp();
    }
  }
  if (S == 1) {
    float* orow = pacc; // write directly to output buffer when S == 1!
    float* od = orow + (int64_t)tok * Q_DIM + hb * HD;
    #pragma unroll
    for (int d = 0; d < 8; d++)
      #pragma unroll
      for (int i = 0; i < 8; i++)
        od[(h * 8 + i) * HD + d * 16 + c] = (l[i] > 0.f) ? (accO[d][i] / l[i]) : 0.f;
    return;
  }
  float* oa = pacc + ((int64_t)split * T + tok) * Q_DIM + hb * HD;
  #pragma unroll
  for (int d = 0; d < 8; d++)
    #pragma unroll
    for (int i = 0; i < 8; i++)
      oa[(h * 8 + i) * HD + d * 16 + c] = accO[d][i];
  if (c == 0) {
    float* pmw = pm + ((int64_t)split * T + tok) * HEADS + hb;
    float* plw = pl + ((int64_t)split * T + tok) * HEADS + hb;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      pmw[h * 8 + i] = m[i];
      plw[h * 8 + i] = l[i];
    }
  }
}

extern "C" __global__ void attention_merge_gqa(const float* __restrict__ pacc,
                                               const float* __restrict__ pm,
                                               const float* __restrict__ pl,
                                               float* __restrict__ out,
                                               int T, int S) {
  int tok = blockIdx.x >> 5;
  int head = blockIdx.x & 31;
  int d = threadIdx.x;
  float gm = -1e30f;
  for (int s = 0; s < S; s++) {
    gm = fmaxf(gm, pm[((int64_t)s * T + tok) * HEADS + head]);
  }
  float acc = 0.f;
  float den = 0.f;
  for (int s = 0; s < S; s++) {
    int64_t base = ((int64_t)s * T + tok) * HEADS + head;
    float w = exp2f((pm[base] - gm) * LOG2E);
    acc += w * pacc[(((int64_t)s * T + tok) * Q_DIM) + head * HD + d];
    den += w * pl[base];
  }
  out[(int64_t)tok * Q_DIM + head * HD + d] = (den > 0.f) ? (acc / den) : 0.f;
}

extern "C" __global__ void draft_argmax(const float* __restrict__ scores,
                                        int* __restrict__ ids,
                                        float* __restrict__ values, int n) {
  int row = blockIdx.x, l = threadIdx.x;
  const float* sp = scores + (int64_t)row * n;
  float best = -INFINITY;
  int index = -1;
  for (int j = l; j < n; j += 256) {
    float v = sp[j];
    if (v > best) { best = v; index = j; }
  }
  __shared__ float vals[256];
  __shared__ int indices[256];
  vals[l] = best;
  indices[l] = index;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (l < s && (vals[l + s] > vals[l] || (vals[l + s] == vals[l] && indices[l + s] < indices[l]))) {
      vals[l] = vals[l + s];
      indices[l] = indices[l + s];
    }
    __syncthreads();
  }
  if (l == 0) {
    ids[row] = indices[0];
    values[row] = vals[0];
  }
}
