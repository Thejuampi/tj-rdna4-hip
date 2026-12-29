// tj-rdna4-hip: unified RDNA4 (gfx1201) kernel module (zero dead code, zero spills)
// Formats:
//   - Ternary weights: P2PERM (bit-striped 2-bit) + packed uint32_t gs (g16 | s8<<16) + float r[rows]
//     -> hardware v_perm_b32 unpack, ZERO LUT LDS, 100% BIT-EXACT to FP32 scales!
//   - KV cache: K row-major, V NATIVELY TRANSPOSED (full: [page][kv][d][0..255], slide: [kv][d][0..2303])
//     -> ZERO global transpose kernel, ZERO vt scratch, vector K & Vt loads, __syncwarp only!
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
using vu4 = uint32_t __attribute__((ext_vector_type(4)));
using vi2i = int __attribute__((ext_vector_type(2)));
using vi8i = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 ld_nt_u4(const void* p) {
  vu4 v = __builtin_nontemporal_load((const vu4*)p);
  return {v[0], v[1], v[2], v[3]};
}
__device__ __forceinline__ uint32_t ld_nt_u32(const uint32_t* p) {
  return __builtin_nontemporal_load(p);
}

static constexpr int H_DIM = 6656;
static constexpr int Q_DIM = 4096;
static constexpr int KV_DIM = 256;
static constexpr int HEADS = 32;
static constexpr int KVH = 2;
static constexpr int HD = 128;
static constexpr int WIN_LOGICAL = 2048;
static constexpr int PAGE_SHIFT = 8;      // 256 tokens/page (exact multiple of 64!)
static constexpr int PAGE_MASK = 255;
static constexpr int PAGE_TOKENS = 256;
static constexpr float ATTN_SCALE = 0.08838834764831845f; // 1/sqrt(128)
static constexpr float LOG2E = 1.4426950408889634f;
static constexpr float INV_SQRT_512 = 0.04419417382415922f;

extern "C" __constant__ float c_exp2_lut[256] = {};
extern "C" __constant__ uint32_t c_pal_f16_lo[4] = {};
extern "C" __constant__ uint32_t c_pal_f16_hi[4] = {};

__device__ __forceinline__ float load_scale(const _Float16* p, int64_t idx) { return (float)p[idx]; }
__device__ __forceinline__ float load_scale(const float* p, int64_t idx) { return p[idx]; }

__device__ __forceinline__ uint32_t pal_i8_of_g(uint32_t gi) {
  uint32_t g50 = __builtin_amdgcn_perm(0u, 0x4A382B1Fu, gi); // {31,43,56,74}
  return (g50 << 16) | ((256u - g50) & 0xFFu);
}

__device__ __forceinline__ vi2i unpack_p2_i8(uint32_t w, int shift, uint32_t pal) {
  uint32_t s0 = (w >> shift) & 0x03030303u;
  uint32_t s1 = (w >> (shift + 2)) & 0x03030303u;
  return (vi2i){(int)__builtin_amdgcn_perm(0u, pal, s0),
                (int)__builtin_amdgcn_perm(0u, pal, s1)};
}

__device__ __forceinline__ half8 unpack_p2_f16(uint32_t w, int shift, uint32_t gi) {
  uint32_t pl = c_pal_f16_lo[gi];
  uint32_t ph = c_pal_f16_hi[gi];
  uint32_t s0 = (w >> shift) & 0x03030303u;
  uint32_t s1 = (w >> (shift + 2)) & 0x03030303u;
  uint32_t l0 = __builtin_amdgcn_perm(0u, pl, s0);
  uint32_t h0 = __builtin_amdgcn_perm(0u, ph, s0);
  uint32_t l1 = __builtin_amdgcn_perm(0u, pl, s1);
  uint32_t h1 = __builtin_amdgcn_perm(0u, ph, s1);
  uint32_t u0 = __builtin_amdgcn_perm(h0, l0, 0x05010400u);
  uint32_t u1 = __builtin_amdgcn_perm(h0, l0, 0x07030602u);
  uint32_t u2 = __builtin_amdgcn_perm(h1, l1, 0x05010400u);
  uint32_t u3 = __builtin_amdgcn_perm(h1, l1, 0x07030602u);
  uint4 pak = {u0, u1, u2, u3};
  return __builtin_bit_cast(half8, pak);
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
// 1. Load-time ternary repack: base-3 q3 -> q2 -> P2PERM + packed gs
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
      out |= (uint32_t)((q3[grp] / pow3) % 3) << (2 * j);
    }
  }
  q2[oidx] = (uint8_t)out;
}

extern "C" __global__ void repack_p2perm_gs(const uint8_t* __restrict__ q2,
                                            const uint8_t* __restrict__ g,
                                            const uint8_t* __restrict__ s8_in,
                                            uint8_t* __restrict__ P2,
                                            uint32_t* __restrict__ gs_out,
                                            int rows, int K) {
  int nseg = K >> 7;
  int seg = blockIdx.x % nseg;
  int brow = blockIdx.x / nseg;
  int tid = threadIdx.x;
  int lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c;
  int row = brow * 128 + rowloc;
  if (row >= rows) return;
  uint32_t* dst = (uint32_t*)(P2 + ((int64_t)blockIdx.x * 256 + tid) * 16);
  int gcols = K >> 6;
  uint32_t gpack = 0;
  #pragma unroll
  for (int m = 0; m < 4; m++) {
    int u0 = 2 * m, u1 = 2 * m + 1;
    uint32_t ch0 = *(const uint16_t*)(q2 + (((int64_t)row * K + seg * 128 + u0 * 16 + h * 8) >> 2));
    uint32_t ch1 = *(const uint16_t*)(q2 + (((int64_t)row * K + seg * 128 + u1 * 16 + h * 8) >> 2));
    uint32_t w = 0;
    #pragma unroll
    for (int b = 0; b < 4; b++) {
      w |= (((ch0 >> (2 * b)) & 3u) | (((ch0 >> (2 * (b + 4))) & 3u) << 2) |
            (((ch1 >> (2 * b)) & 3u) << 4) | (((ch1 >> (2 * (b + 4))) & 3u) << 6)) << (8 * b);
    }
    dst[m] = w;
    uint32_t gi0 = (g[(int64_t)row * gcols + seg * 2 + (u0 >> 2)] >> ((u0 & 3) * 2)) & 3u;
    uint32_t gi1 = (g[(int64_t)row * gcols + seg * 2 + (u1 >> 2)] >> ((u1 & 3) * 2)) & 3u;
    gpack |= (gi0 << (2 * u0)) | (gi1 << (2 * u1));
  }
  if (h == 0) {
    uint32_t sv = s8_in[(int64_t)row * nseg + seg];
    gs_out[((int64_t)brow * nseg + seg) * 128 + rowloc] = gpack | (sv << 16);
  }
}

// DPP16 row_xmask exchanges bits within each 16-lane row.
template<int CTRL>
__device__ __forceinline__ float pre16_xor(float x) {
  int bits = __builtin_bit_cast(int, x);
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(bits, CTRL, 0xf, 0xf, false));
}

// RMSNorm and draft attention reduce in descending XOR order. Only XOR16
// crosses a DPP row boundary.
__device__ __forceinline__ float wave32_sum_xor(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFull, v, 16);
  v += pre16_xor<0x168>(v);
  v += pre16_xor<0x164>(v);
  v += pre16_xor<0x162>(v);
  v += pre16_xor<0x161>(v);
  return v;
}

// =========================================================================
// 2. Norms, elementwise, fused QK-norm + RoPE + K/native-Vt write
// =========================================================================
__device__ __forceinline__ float block_reduce_sum_shfl(float v) {
  v = wave32_sum_xor(v);
  __shared__ float sh[8];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  float sum = (warp == 0 && lane < 8) ? sh[lane] : 0.f;
  if (warp == 0) {
    sum += pre16_xor<0x164>(sum);
    sum += pre16_xor<0x162>(sum);
    sum += pre16_xor<0x161>(sum);
    if (lane == 0) sh[0] = sum;
  }
  __syncthreads();
  return sh[0];
}

// Vectorized float4 RMSNorm (block=256, warp-shuffle reduce -> 2 barriers vs 8!)
extern "C" __global__ void rms_norm(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    float* __restrict__ y, int N, float eps, int mode) {
  int tok = blockIdx.x, tid = threadIdx.x;
  int N4 = N >> 2;
  const float4* xr4 = (const float4*)(x + (int64_t)tok * N);
  float ss = 0.f;
  for (int i = tid; i < N4; i += 256) {
    float4 v = xr4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  float inv = rsqrtf(block_reduce_sum_shfl(ss) / (float)N + eps);
  float4* yr4 = (float4*)(y + (int64_t)tok * N);
  if (mode == 2) {
    for (int i = tid; i < N4; i += 256) {
      float4 v = xr4[i];
      yr4[i] = {v.x * inv, v.y * inv, v.z * inv, v.w * inv};
    }
  } else if (mode == 0) {
    const float4* wr4 = (const float4*)w;
    for (int i = tid; i < N4; i += 256) {
      float4 v = xr4[i], wv = wr4[i];
      yr4[i] = {v.x * inv * (1.0f + wv.x), v.y * inv * (1.0f + wv.y),
                v.z * inv * (1.0f + wv.z), v.w * inv * (1.0f + wv.w)};
    }
  } else {
    const float4* wr4 = (const float4*)w;
    for (int i = tid; i < N4; i += 256) {
      float4 v = xr4[i], wv = wr4[i];
      yr4[i] = {v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w};
    }
  }
}

extern "C" __global__ void rms_norm_add(float* __restrict__ x,
                                        const float* __restrict__ src,
                                        const float* __restrict__ w,
                                        int N, float eps) {
  int tok = blockIdx.x, tid = threadIdx.x;
  int N4 = N >> 2;
  const float4* sr4 = (const float4*)(src + (int64_t)tok * N);
  float ss = 0.f;
  for (int i = tid; i < N4; i += 256) {
    float4 v = sr4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  float inv = rsqrtf(block_reduce_sum_shfl(ss) / (float)N + eps);
  float4* xr4 = (float4*)(x + (int64_t)tok * N);
  const float4* wr4 = (const float4*)w;
  for (int i = tid; i < N4; i += 256) {
    float4 xv = xr4[i], sv = sr4[i], wv = wr4[i];
    xr4[i] = {xv.x + sv.x * inv * (1.0f + wv.x), xv.y + sv.y * inv * (1.0f + wv.y),
              xv.z + sv.z * inv * (1.0f + wv.z), xv.w + sv.w * inv * (1.0f + wv.w)};
  }
}

extern "C" __global__ void add_into(float* __restrict__ x, const float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

extern "C" __global__ void silu_mul(const float* __restrict__ gate,
                                    const float* __restrict__ up,
                                    float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float g = gate[i]; out[i] = (g / (1.0f + expf(-g))) * up[i]; }
}

extern "C" __global__ void sigmoid_mul(const float* __restrict__ attn,
                                       const float* __restrict__ gate,
                                       float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float g = gate[i]; out[i] = attn[i] * (1.0f / (1.0f + expf(-g))); }
}

// FUSED: qk_norm(Q, K) + optional RoPE + K write + NATIVELY TRANSPOSED Vt write!
// Saves 3 kernel launches per layer (156 launches per forward pass)!
// grid = T * 34, block = 128. head 0..31 -> Q; head 32..33 -> K + V(native Vt).
extern "C" __global__ void qk_norm_rope_kv_write(float* __restrict__ q,
                                                 float* __restrict__ k,
                                                 const float* __restrict__ v,
                                                 _Float16* __restrict__ kpool,
                                                 _Float16* __restrict__ vtp,
                                                 const int* __restrict__ ptable,
                                                 const float* __restrict__ invf,
                                                 const int* __restrict__ pos0p,
                                                 int wphys, int do_rope, float q_scale) {
  __shared__ float sh[128];
  __shared__ float vv[128];
  int bid = blockIdx.x;
  int tok = bid / 34;
  int head = bid - tok * 34;
  int d = threadIdx.x;
  int pos0 = *pos0p;
  int p = pos0 + tok;

  float* ptr = (head < 32) ? (q + (int64_t)tok * Q_DIM + head * HD)
                           : (k + (int64_t)tok * KV_DIM + (head - 32) * HD);
  float val = ptr[d];
  sh[d] = val * val;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) {
    if (d < stride) sh[d] += sh[d + stride];
    __syncthreads();
  }
  float scale = (head < 32) ? q_scale : 1.0f;
  float normed = val * (scale / sqrtf(sh[0] * (1.0f / 128.0f) + 1e-5f));

  if (do_rope == 1) {
    vv[d] = normed;
    __syncthreads();
    float ang = (float)p * invf[d & 63];
    float c = cosf(ang), s = sinf(ang);
    float part = vv[d ^ 64];
    normed = (d >= 64) ? (vv[d] * c + part * s) : (vv[d] * c - part * s);
  } else if (do_rope == 2) {
    vv[d] = normed;
    __syncthreads();
    float ang = (float)p * invf[d >> 1];
    float c = cosf(ang), s = sinf(ang);
    float part = vv[d ^ 1];
    normed = (d & 1) ? (vv[d] * c + part * s) : (vv[d] * c - part * s);
  }

  if (head < 32) {
    ptr[d] = normed;
  } else {
    int kv = head - 32;
    float v_val = v[(int64_t)tok * KV_DIM + kv * HD + d];
    if (wphys > 0) {
      int slot = p % wphys;
      kpool[(int64_t)slot * KV_DIM + kv * HD + d] = (_Float16)normed;
      vtp[((int64_t)kv * HD + d) * wphys + slot] = (_Float16)v_val;
    } else {
      int ppage = ptable[p >> PAGE_SHIFT];
      int off = p & PAGE_MASK;
      kpool[(((int64_t)ppage << PAGE_SHIFT) + off) * KV_DIM + kv * HD + d] = (_Float16)normed;
      vtp[(((int64_t)ppage * 2 + kv) * HD + d) * PAGE_TOKENS + off] = (_Float16)v_val;
    }
  }
}

// Full layers have no RoPE. Keep the same 128-lane RMS summation tree
// for both projection paths and quantize K and V independently per head.
__device__ __forceinline__ float block_max_128(float x) {
  __shared__ float waves[4];
  int d = threadIdx.x;
  #pragma unroll
  for (int off = 16; off; off >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffull, x, off));
  if (!(d & 31)) waves[d >> 5] = x;
  __syncthreads();
  float result = fmaxf(fmaxf(waves[0], waves[1]), fmaxf(waves[2], waves[3]));
  __syncthreads(); // All waves must finish reading before the next reduction.
  return result;
}

__device__ __forceinline__ int8_t quantize_kv_q8(float val, _Float16* scale) {
  float amax = block_max_128(fabsf(val));
  float sc = amax > 0.f ? amax / 127.f : 1.f;
  float inv = amax > 0.f ? 127.f / amax : 0.f;
  if (!threadIdx.x) *scale = (_Float16)sc;
  return (int8_t)max(-127, min(127, (int)rintf(val * inv)));
}

__device__ __forceinline__ void write_full_q8(
    float* q, float val, float v, int8_t* kpool, int8_t* vtp, _Float16* ks, _Float16* vs,
    const int* ptable, const int* pos0p, float q_scale, int tok, int head) {
  __shared__ float sh[HD];
  int d = threadIdx.x;
  sh[d] = val * val;
  __syncthreads();
  for (int stride = HD / 2; stride; stride >>= 1) {
    if (d < stride) sh[d] += sh[d + stride];
    __syncthreads();
  }
  float scale = head < HEADS ? q_scale : 1.f;
  float normed = val * (scale / sqrtf(sh[0] * (1.f / HD) + 1e-5f));
  if (head < HEADS) {
    q[tok * Q_DIM + head * HD + d] = normed;
    return;
  }
  int pos = *pos0p + tok, kv = head - HEADS, off = pos & PAGE_MASK;
  int64_t page = ptable[pos >> PAGE_SHIFT];
  int64_t key = (page * PAGE_TOKENS + off) * KVH + kv;
  int64_t group = page * KVH + kv;
  kpool[key * HD + d] = quantize_kv_q8(normed, ks + key);
  vtp[(group * HD + d) * PAGE_TOKENS + off] =
      quantize_kv_q8(v, vs + group * PAGE_TOKENS + off);
}

extern "C" __global__ void __launch_bounds__(128)
qk_norm_rope_kv_write_q8(float* __restrict__ q, const float* __restrict__ k,
                         const float* __restrict__ v, int8_t* __restrict__ kpool,
                         int8_t* __restrict__ vtp, _Float16* __restrict__ ks,
                         _Float16* __restrict__ vs, const int* __restrict__ ptable,
                         const int* __restrict__ pos0p, float q_scale) {
  int tok = blockIdx.x / 34, head = blockIdx.x % 34, d = threadIdx.x;
  int idx = tok * KV_DIM + (head - HEADS) * HD + d;
  float val = head < HEADS ? q[tok * Q_DIM + head * HD + d] : k[idx];
  write_full_q8(q, val, head < HEADS ? 0.f : v[idx], kpool, vtp, ks, vs,
                ptable, pos0p, q_scale, tok, head);
}

// =========================================================================
// 3. Hadamard512 prep (FP32, FP16, and INT8 quantized)
// =========================================================================
extern "C" __global__ void prep_hadamard(const float* __restrict__ x,
                                         const float* __restrict__ d,
                                         float* __restrict__ z, int K) {
  __shared__ float a[512];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per;
  int base = tok * K + seg * 512 + threadIdx.x;
  a[threadIdx.x] = x[base] * d[seg * 512 + threadIdx.x];
  __syncthreads();
  for (int len = 1; len < 512; len <<= 1) {
    int i = threadIdx.x;
    if (((i / len) & 1) == 0) { float u = a[i], v = a[i + len]; a[i] = u + v; a[i + len] = u - v; }
    __syncthreads();
  }
  z[base] = a[threadIdx.x] * INV_SQRT_512;
}

__device__ __forceinline__ float4 fwht512_reg_sh(float4 r, int tid, float4* a4) {
  float n0 = r.x + r.y, n1 = r.x - r.y, n2 = r.z + r.w, n3 = r.z - r.w;
  r = {n0, n1, n2, n3};
  n0 = r.x + r.z; n1 = r.y + r.w; n2 = r.x - r.z; n3 = r.y - r.w;
  r = {n0, n1, n2, n3};
  const unsigned long long M = 0xFFFFFFFFull;
  #pragma unroll
  for (int st = 0; st < 3; st++) {
    int sh = 1 << st;
    float4 p = {__shfl_xor_sync(M, r.x, sh), __shfl_xor_sync(M, r.y, sh),
                __shfl_xor_sync(M, r.z, sh), __shfl_xor_sync(M, r.w, sh)};
    r = ((tid & sh) == 0) ? float4{r.x + p.x, r.y + p.y, r.z + p.z, r.w + p.w}
                          : float4{p.x - r.x, p.y - r.y, p.z - r.z, p.w - r.w};
  }
  a4[tid] = r;
  __syncthreads();
  #pragma unroll
  for (int st = 0; st < 4; st++) {
    int xord = 8 << st, bit = 32 << st;
    if (((tid * 4) & bit) == 0) {
      float4 u = a4[tid], v = a4[tid + xord];
      a4[tid] = {u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w};
      a4[tid + xord] = {u.x - v.x, u.y - v.y, u.z - v.z, u.w - v.w};
    }
    __syncthreads();
  }
  float4 v = a4[tid];
  return {v.x * INV_SQRT_512, v.y * INV_SQRT_512, v.z * INV_SQRT_512, v.w * INV_SQRT_512};
}

__device__ __forceinline__ void store_f16_4(float4 v, _Float16* dst) {
  union { uint2 u; _Float16 h[4]; } pun;
  pun.h[0] = (_Float16)v.x; pun.h[1] = (_Float16)v.y;
  pun.h[2] = (_Float16)v.z; pun.h[3] = (_Float16)v.w;
  *(uint2*)dst = pun.u;
}

extern "C" __global__ void prep_hadamard_v2(const float* __restrict__ x,
                                            const float* __restrict__ d,
                                            float* __restrict__ z, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 xv = *(const float4*)(x + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  *(float4*)(z + base) = fwht512_reg_sh({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, a4);
}

extern "C" __global__ void prep_hadamard2_v2(const float* __restrict__ x,
                                             const float* __restrict__ d0,
                                             const float* __restrict__ d1,
                                             float* __restrict__ z0,
                                             float* __restrict__ z1, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, which = blk / per, seg = blk - which * per, tid = threadIdx.x;
  int off = seg * 512 + tid * 4;
  const float* dw = which ? d1 : d0;
  float* zw = which ? z1 : z0;
  float4 xv = *(const float4*)(x + off), dv = *(const float4*)(dw + off);
  *(float4*)(zw + off) = fwht512_reg_sh({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, a4);
}

extern "C" __global__ void prep_hadamard4_v2(const float* __restrict__ x,
                                             const float* __restrict__ d0,
                                             const float* __restrict__ d1,
                                             const float* __restrict__ d2,
                                             const float* __restrict__ d3,
                                             float* __restrict__ z0,
                                             float* __restrict__ z1,
                                             float* __restrict__ z2,
                                             float* __restrict__ z3, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, which = blk / per, seg = blk - which * per, tid = threadIdx.x;
  int off = seg * 512 + tid * 4;
  const float* dw = (which == 0) ? d0 : (which == 1) ? d1 : (which == 2) ? d2 : d3;
  float* zw = (which == 0) ? z0 : (which == 1) ? z1 : (which == 2) ? z2 : z3;
  float4 xv = *(const float4*)(x + off), dv = *(const float4*)(dw + off);
  *(float4*)(zw + off) = fwht512_reg_sh({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, a4);
}

extern "C" __global__ void prep_hadamard_sig_v2(const float* __restrict__ attn,
                                                const float* __restrict__ gate,
                                                const float* __restrict__ d,
                                                float* __restrict__ z, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 av = *(const float4*)(attn + base), gv = *(const float4*)(gate + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {av.x / (1.0f + expf(-gv.x)) * dv.x, av.y / (1.0f + expf(-gv.y)) * dv.y,
              av.z / (1.0f + expf(-gv.z)) * dv.z, av.w / (1.0f + expf(-gv.w)) * dv.w};
  *(float4*)(z + base) = fwht512_reg_sh(r, tid, a4);
}

extern "C" __global__ void prep_hadamard_silu_v2(const float* __restrict__ x1,
                                                 const float* __restrict__ x2,
                                                 const float* __restrict__ d,
                                                 float* __restrict__ z, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 g4 = *(const float4*)(x1 + base), u4 = *(const float4*)(x2 + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {(g4.x / (1.0f + expf(-g4.x))) * u4.x * dv.x, (g4.y / (1.0f + expf(-g4.y))) * u4.y * dv.y,
              (g4.z / (1.0f + expf(-g4.z))) * u4.z * dv.z, (g4.w / (1.0f + expf(-g4.w))) * u4.w * dv.w};
  *(float4*)(z + base) = fwht512_reg_sh(r, tid, a4);
}

extern "C" __global__ void prep_hadamard2_f16(const float* __restrict__ x,
                                              const float* __restrict__ d0,
                                              const float* __restrict__ d1,
                                              _Float16* __restrict__ zh0,
                                              _Float16* __restrict__ zh1, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, which = blk / per, seg = blk - which * per, tid = threadIdx.x;
  int off = seg * 512 + tid * 4;
  const float* dw = which ? d1 : d0;
  _Float16* zw = which ? zh1 : zh0;
  float4 xv = *(const float4*)(x + off), dv = *(const float4*)(dw + off);
  store_f16_4(fwht512_reg_sh({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, a4), zw + off);
}

extern "C" __global__ void prep_hadamard_f16(const float* __restrict__ x,
                                             const float* __restrict__ d,
                                             _Float16* __restrict__ zh, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 xv = *(const float4*)(x + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 v = fwht512_reg_sh({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, a4);
  store_f16_4(v, zh + base);
}

extern "C" __global__ void prep_hadamard_sig_f16(const float* __restrict__ attn,
                                                 const float* __restrict__ gate,
                                                 const float* __restrict__ d,
                                                 _Float16* __restrict__ zh, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 av = *(const float4*)(attn + base), gv = *(const float4*)(gate + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {av.x / (1.0f + expf(-gv.x)) * dv.x, av.y / (1.0f + expf(-gv.y)) * dv.y,
              av.z / (1.0f + expf(-gv.z)) * dv.z, av.w / (1.0f + expf(-gv.w)) * dv.w};
  store_f16_4(fwht512_reg_sh(r, tid, a4), zh + base);
}

extern "C" __global__ void prep_hadamard_silu_f16(const float* __restrict__ x1,
                                                  const float* __restrict__ x2,
                                                  const float* __restrict__ d,
                                                  _Float16* __restrict__ zh, int K) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 g4 = *(const float4*)(x1 + base), u4 = *(const float4*)(x2 + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {(g4.x / (1.0f + expf(-g4.x))) * u4.x * dv.x, (g4.y / (1.0f + expf(-g4.y))) * u4.y * dv.y,
              (g4.z / (1.0f + expf(-g4.z))) * u4.z * dv.z, (g4.w / (1.0f + expf(-g4.w))) * u4.w * dv.w};
  store_f16_4(fwht512_reg_sh(r, tid, a4), zh + base);
}

__device__ __forceinline__ void quant_store_i8(float4 v, int tid, int tok, int seg, int K, int T,
                                               int8_t* __restrict__ q, float* __restrict__ scales) {
  __shared__ float red[4];
  const unsigned long long M = 0xFFFFFFFFull;
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(M, m, off));
  int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) red[warp] = m;
  __syncthreads();
  float sc = red[warp] * (1.0f / 127.0f);
  if (sc == 0.f) sc = 1.f;
  float inv = 1.0f / sc;
  int c0 = max(-127, min(127, (int)lrintf(v.x * inv)));
  int c1 = max(-127, min(127, (int)lrintf(v.y * inv)));
  int c2 = max(-127, min(127, (int)lrintf(v.z * inv)));
  int c3 = max(-127, min(127, (int)lrintf(v.w * inv)));
  *(uint32_t*)(q + (int64_t)tok * K + seg * 512 + tid * 4) =
      (uint32_t)(uint8_t)(int8_t)c0 | ((uint32_t)(uint8_t)(int8_t)c1 << 8) |
      ((uint32_t)(uint8_t)(int8_t)c2 << 16) | ((uint32_t)(uint8_t)(int8_t)c3 << 24);
  if (lane == 0) scales[(seg * 4 + warp) * T + tok] = sc * 0.02f;
}

extern "C" __global__ void prep_quant_i8b_v2(const float* __restrict__ x, const float* __restrict__ d,
                                             int8_t* __restrict__ q, float* __restrict__ scales, int K, int T) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 xv = *(const float4*)(x + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  quant_store_i8(fwht512_reg_sh({xv.x * dv.x, xv.y * dv.y, xv.z * dv.z, xv.w * dv.w}, tid, a4), tid, tok, seg, K, T, q, scales);
}

extern "C" __global__ void prep_quant_i8b_sig_v2(const float* __restrict__ attn, const float* __restrict__ gate,
                                                 const float* __restrict__ d, int8_t* __restrict__ q,
                                                 float* __restrict__ scales, int K, int T) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 av = *(const float4*)(attn + base), gv = *(const float4*)(gate + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {av.x / (1.0f + expf(-gv.x)) * dv.x, av.y / (1.0f + expf(-gv.y)) * dv.y,
              av.z / (1.0f + expf(-gv.z)) * dv.z, av.w / (1.0f + expf(-gv.w)) * dv.w};
  quant_store_i8(fwht512_reg_sh(r, tid, a4), tid, tok, seg, K, T, q, scales);
}

extern "C" __global__ void prep_quant_silu_v2(const float* __restrict__ x1, const float* __restrict__ x2,
                                              const float* __restrict__ d, int8_t* __restrict__ q,
                                              float* __restrict__ scales, int K, int T) {
  __shared__ float4 a4[128];
  int blk = blockIdx.x, per = K >> 9, tok = blk / per, seg = blk - tok * per, tid = threadIdx.x;
  int base = tok * K + seg * 512 + tid * 4;
  float4 g4 = *(const float4*)(x1 + base), u4 = *(const float4*)(x2 + base), dv = *(const float4*)(d + seg * 512 + tid * 4);
  float4 r = {(g4.x / (1.0f + expf(-g4.x))) * u4.x * dv.x, (g4.y / (1.0f + expf(-g4.y))) * u4.y * dv.y,
              (g4.z / (1.0f + expf(-g4.z))) * u4.z * dv.z, (g4.w / (1.0f + expf(-g4.w))) * u4.w * dv.w};
  quant_store_i8(fwht512_reg_sh(r, tid, a4), tid, tok, seg, K, T, q, scales);
}

extern "C" __global__ void prep_quant_plain(const float* __restrict__ x, int8_t* __restrict__ q,
                                            float* __restrict__ scales, int K, int T) {
  __shared__ float red[128];
  int per = K >> 7, tok = blockIdx.x / per, seg = blockIdx.x - tok * per, tid = threadIdx.x;
  int idx = tok * K + seg * 128 + tid;
  float v = x[idx];
  red[tid] = fabsf(v);
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]); __syncthreads(); }
  float sc = red[0] * (1.0f / 127.0f);
  if (sc == 0.f) sc = 1.f;
  q[idx] = (int8_t)max(-127, min(127, (int)lrintf(v / sc)));
  if (tid == 0) scales[seg * T + tok] = sc * 0.02f;
}

// =========================================================================
// 4. GEMV (T=1) & split-K reduction — 553 GB/s on RX 9070 XT (exact scales!)
// =========================================================================
// Zero-split-kernel GEMV: 16 rows/CTA x 8 K-splits (1 warp per K-split, deterministic LDS sum).
// Eliminates 312 sum_partials launches + d_part_ roundtrip in decode1!
extern "C" __global__ void __launch_bounds__(256, 4)
gemv_p2_nosk(const float* __restrict__ z,
             const uint8_t* __restrict__ P2,
             const uint32_t* __restrict__ gs,
             const float* __restrict__ rrow,
             float* __restrict__ y, int rows, int K) {
  __shared__ float sh[8][16];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = lane & 15, h = lane >> 4;
  int brow = blockIdx.x >> 3, sub = blockIdx.x & 7;
  int rowloc = sub * 16 + c;
  int row = brow * 128 + rowloc;
  int nb128 = K >> 7;
  int seg0 = (warp * nb128) >> 3, seg1 = ((warp + 1) * nb128) >> 3;
  float acc = 0.f;
  if (row < rows && seg0 < seg1) {
    float rval = rrow[row] * 0.02f;
    const uint8_t* Pb = P2 + (int64_t)brow * nb128 * 4096 + (sub * 32 + lane) * 16;
    const uint32_t* Gsb = gs + (int64_t)brow * nb128 * 128 + rowloc;
    uint4 w_cur = ld_nt_u4(Pb + (int64_t)seg0 * 4096);
    uint32_t gs_cur = ld_nt_u32(Gsb + (int64_t)seg0 * 128);
    for (int seg = seg0; seg < seg1; seg++) {
      uint4 w_nxt = {0, 0, 0, 0}; uint32_t gs_nxt = 0;
      if (seg + 1 < seg1) {
        w_nxt = ld_nt_u4(Pb + (int64_t)(seg + 1) * 4096);
        gs_nxt = ld_nt_u32(Gsb + (int64_t)(seg + 1) * 128);
      }
      float wsc = c_exp2_lut[(gs_cur >> 16) & 0xFFu] * rval;
      uint32_t cw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
      float ss = 0.f;
      #pragma unroll 1
      for (int m = 0; m < 4; m++) {
        uint32_t wm = cw[m];
        #pragma unroll
        for (int sub2 = 0; sub2 < 2; sub2++) {
          int u = m * 2 + sub2;
          int kp = seg * 128 + u * 16 + h * 8;
          float4 za = __ldg((const float4*)(z + kp));
          float4 zb = __ldg((const float4*)(z + kp + 4));
          uint32_t pal = pal_i8_of_g((gs_cur >> (2 * u)) & 3u);
          uint32_t p0 = __builtin_amdgcn_perm(0u, pal, (wm >> (sub2 * 4)) & 0x03030303u);
          uint32_t p1 = __builtin_amdgcn_perm(0u, pal, (wm >> (sub2 * 4 + 2)) & 0x03030303u);
          ss += za.x * (float)(int8_t)p0 + za.y * (float)(int8_t)(p0 >> 8)
              + za.z * (float)(int8_t)(p0 >> 16) + za.w * (float)(int8_t)(p0 >> 24)
              + zb.x * (float)(int8_t)p1 + zb.y * (float)(int8_t)(p1 >> 8)
              + zb.z * (float)(int8_t)(p1 >> 16) + zb.w * (float)(int8_t)(p1 >> 24);
        }
      }
      acc += ss * wsc;
      w_cur = w_nxt; gs_cur = gs_nxt;
    }
  }
  acc += __shfl_xor_sync(0xFFFFFFFFull, acc, 16);
  if (h == 0) sh[warp][c] = acc;
  __syncthreads();
  if (tid < 16) {
    int out_row = brow * 128 + sub * 16 + tid;
    if (out_row < rows) {
      float s = sh[0][tid];
      #pragma unroll
      for (int w = 1; w < 8; w++) s += sh[w][tid];
      y[out_row] = s;
    }
  }
}

using half2v = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float dot_p2_f16z(uint32_t cw, int shift, uint32_t gi, const uint2* zp) {
  uint32_t pl = c_pal_f16_lo[gi], ph = c_pal_f16_hi[gi];
  uint32_t s0 = (cw >> shift) & 0x03030303u;
  uint32_t s1 = (cw >> (shift + 2)) & 0x03030303u;
  uint32_t l0 = __builtin_amdgcn_perm(0u, pl, s0), h0 = __builtin_amdgcn_perm(0u, ph, s0);
  uint32_t l1 = __builtin_amdgcn_perm(0u, pl, s1), h1 = __builtin_amdgcn_perm(0u, ph, s1);
  uint32_t u0 = __builtin_amdgcn_perm(h0, l0, 0x05010400u);
  uint32_t u1 = __builtin_amdgcn_perm(h0, l0, 0x07030602u);
  uint32_t u2 = __builtin_amdgcn_perm(h1, l1, 0x05010400u);
  uint32_t u3 = __builtin_amdgcn_perm(h1, l1, 0x07030602u);
  uint2 za = __ldg(zp), zb = __ldg(zp + 1);
  half2v s = {};
  s += __builtin_bit_cast(half2v, u0) * __builtin_bit_cast(half2v, za.x);
  s += __builtin_bit_cast(half2v, u1) * __builtin_bit_cast(half2v, za.y);
  s += __builtin_bit_cast(half2v, u2) * __builtin_bit_cast(half2v, zb.x);
  s += __builtin_bit_cast(half2v, u3) * __builtin_bit_cast(half2v, zb.y);
  return (float)s[0] + (float)s[1];
}

// 596 GB/s (95.7% GDDR6 ceiling!) half2 NT GEMV matching verify16's exact FP16 palette & inputs!
extern "C" __global__ void __launch_bounds__(256, 4)
gemv_p2_f16z_sk(const _Float16* __restrict__ zh,
                const uint8_t* __restrict__ P2,
                const uint32_t* __restrict__ gs,
                const float* __restrict__ rrow,
                float* __restrict__ y, int rows, int K, int nsk) {
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c, row = blockIdx.x * 128 + rowloc;
  if (row >= rows) return;
  int nb128 = K >> 7;
  int seg0 = (blockIdx.y * nb128) / nsk, seg1 = ((blockIdx.y + 1) * nb128) / nsk;
  if (seg0 >= seg1) { if (h == 0) y[(int64_t)blockIdx.y * rows + row] = 0.f; return; }
  float rval = rrow[row];
  const uint8_t* Pb = P2 + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  const uint32_t* Gsb = gs + (int64_t)blockIdx.x * nb128 * 128 + rowloc;
  float acc = 0.f;
  for (int seg = seg0; seg < seg1; seg++) {
    uint4 w = ld_nt_u4(Pb + (int64_t)seg * 256 * 16);
    uint32_t gsv = ld_nt_u32(Gsb + (int64_t)seg * 128);
    float wsc = c_exp2_lut[(gsv >> 16) & 0xFFu] * rval;
    uint32_t cw[4] = {w.x, w.y, w.z, w.w};
    float ss = 0.f;
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        int kp = seg * 128 + u * 16 + h * 8;
        ss += dot_p2_f16z(cw[m], sub * 4, (gsv >> (2 * u)) & 3u, (const uint2*)(zh + kp));
      }
    }
    acc += ss * wsc;
  }
  acc += __shfl_xor_sync(0xFFFFFFFFull, acc, 16);
  if (h == 0) y[(int64_t)blockIdx.y * rows + row] = acc;
}

extern "C" __global__ void __launch_bounds__(256, 4)
gemv_p2_gs_sk(const float* __restrict__ z,
              const uint8_t* __restrict__ P2,
              const uint32_t* __restrict__ gs,
              const float* __restrict__ rrow,
              float* __restrict__ y, int rows, int K, int nsk) {
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c, row = blockIdx.x * 128 + rowloc;
  if (row >= rows) return;
  int nb128 = K >> 7;
  int seg0 = (blockIdx.y * nb128) / nsk, seg1 = ((blockIdx.y + 1) * nb128) / nsk;
  if (seg0 >= seg1) { if (h == 0) y[(int64_t)blockIdx.y * rows + row] = 0.f; return; }
  float rval = rrow[row] * 0.02f;
  const uint8_t* Pb = P2 + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  const uint32_t* Gsb = gs + (int64_t)blockIdx.x * nb128 * 128 + rowloc;
  uint4 w_cur = ld_nt_u4(Pb + (int64_t)seg0 * 256 * 16);
  uint32_t gs_cur = ld_nt_u32(Gsb + (int64_t)seg0 * 128);
  float acc = 0.f;
  for (int seg = seg0; seg < seg1; seg++) {
    uint4 w_nxt = {0, 0, 0, 0}; uint32_t gs_nxt = 0;
    if (seg + 1 < seg1) {
      w_nxt = ld_nt_u4(Pb + (int64_t)(seg + 1) * 256 * 16);
      gs_nxt = ld_nt_u32(Gsb + (int64_t)(seg + 1) * 128);
    }
    float wsc = c_exp2_lut[(gs_cur >> 16) & 0xFFu] * rval;
    uint32_t cw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    float ss = 0.f;
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        int kp = seg * 128 + u * 16 + h * 8;
        float4 za = __ldg((const float4*)(z + kp));
        float4 zb = __ldg((const float4*)(z + kp + 4));
        uint32_t pal = pal_i8_of_g((gs_cur >> (2 * u)) & 3u);
        uint32_t p0 = __builtin_amdgcn_perm(0u, pal, (cw[m] >> (sub * 4)) & 0x03030303u);
        uint32_t p1 = __builtin_amdgcn_perm(0u, pal, (cw[m] >> (sub * 4 + 2)) & 0x03030303u);
        ss += za.x * (float)(int8_t)p0 + za.y * (float)(int8_t)(p0 >> 8)
            + za.z * (float)(int8_t)(p0 >> 16) + za.w * (float)(int8_t)(p0 >> 24)
            + zb.x * (float)(int8_t)p1 + zb.y * (float)(int8_t)(p1 >> 8)
            + zb.z * (float)(int8_t)(p1 >> 16) + zb.w * (float)(int8_t)(p1 >> 24);
      }
    }
    acc += ss * wsc;
    w_cur = w_nxt; gs_cur = gs_nxt;
  }
  acc += __shfl_xor_sync(0xFFFFFFFFull, acc, 16);
  if (h == 0) y[(int64_t)blockIdx.y * rows + row] = acc;
}

template <typename ScaleT>
__device__ __forceinline__ void gemv_q4_body(const float* __restrict__ z,
                                             const uint8_t* __restrict__ q,
                                             const ScaleT* __restrict__ s,
                                             float* __restrict__ y, int rows, int K) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  int nb64 = K >> 6;
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  float acc = 0.f;
  uint4 packed = {0, 0, 0, 0};
  if (lane * 32 < K) packed = ld_nt_u4(qrow + lane * 16);
  for (int base = 0; base < K; base += 1024) {
    int kk0 = base + lane * 32, nk0 = kk0 + 1024;
    uint4 nxt = (nk0 < K) ? ld_nt_u4(qrow + (nk0 >> 1)) : (uint4){0, 0, 0, 0};
    if (kk0 < K) {
      float sc = load_scale(s, (int64_t)row * nb64 + (kk0 >> 6));
      uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
      float dot = 0.f;
      #pragma unroll
      for (int w4 = 0; w4 < 4; w4++) {
        uint32_t word = words[w4];
        const float4* z4p = (const float4*)(z + kk0 + w4 * 8);
        float4 za = __ldg(z4p);
        float4 zb = __ldg(z4p + 1);
        dot += za.x * ((float)(word & 15u) - 7.5f)
             + za.y * ((float)((word >> 4) & 15u) - 7.5f)
             + za.z * ((float)((word >> 8) & 15u) - 7.5f)
             + za.w * ((float)((word >> 12) & 15u) - 7.5f)
             + zb.x * ((float)((word >> 16) & 15u) - 7.5f)
             + zb.y * ((float)((word >> 20) & 15u) - 7.5f)
             + zb.z * ((float)((word >> 24) & 15u) - 7.5f)
             + zb.w * ((float)((word >> 28) & 15u) - 7.5f);
      }
      acc += dot * sc;
    }
    packed = nxt;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFull, acc, off);
  if (lane == 0) y[row] = acc;
}

template <typename ScaleT>
__device__ __forceinline__ void gemv_q4_sk_body(const float* __restrict__ z,
                                                const uint8_t* __restrict__ q,
                                                const ScaleT* __restrict__ s,
                                                float* __restrict__ y, int rows, int K, int nsk) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp;
  if (row >= rows) return;
  int nb64 = K >> 6;
  int blk_per = (nb64 + nsk - 1) / nsk;
  int b0 = blockIdx.y * blk_per, b1 = min(nb64, b0 + blk_per);
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  float acc = 0.f;
  int k0 = b0 << 6, k1 = b1 << 6;
  for (int base = k0; base < k1; base += 1024) {
    int kk = base + lane * 32;
    if (kk < k1) {
      uint4 packed = *(const uint4*)(qrow + (kk >> 1));
      float sc = load_scale(s, (int64_t)row * nb64 + (kk >> 6));
      uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
      float dot = 0.f;
      #pragma unroll
      for (int w4 = 0; w4 < 4; w4++) {
        uint32_t word = words[w4];
        const float4* z4p = (const float4*)(z + kk + w4 * 8);
        float4 za = __ldg(z4p);
        float4 zb = __ldg(z4p + 1);
        dot += za.x * ((float)(word & 15u) - 7.5f)
             + za.y * ((float)((word >> 4) & 15u) - 7.5f)
             + za.z * ((float)((word >> 8) & 15u) - 7.5f)
             + za.w * ((float)((word >> 12) & 15u) - 7.5f)
             + zb.x * ((float)((word >> 16) & 15u) - 7.5f)
             + zb.y * ((float)((word >> 20) & 15u) - 7.5f)
             + zb.z * ((float)((word >> 24) & 15u) - 7.5f)
             + zb.w * ((float)((word >> 28) & 15u) - 7.5f);
      }
      acc += dot * sc;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFull, acc, off);
  if (lane == 0) y[(int64_t)blockIdx.y * rows + row] = acc;
}

template <typename ScaleT>
__device__ __forceinline__ void gemv_q4_nosk_body(const float* __restrict__ z,
                                                  const uint8_t* __restrict__ q,
                                                  const ScaleT* __restrict__ s,
                                                  float* __restrict__ y, int rows, int K) {
  __shared__ float sh[2][4];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int rm = warp >> 2, ks = warp & 3;
  int row = blockIdx.x * 2 + rm;
  float acc = 0.f;
  if (row < rows) {
    int nb64 = K >> 6;
    int b0 = (ks * nb64) >> 2, b1 = ((ks + 1) * nb64) >> 2;
    int k0 = b0 << 6, k1 = b1 << 6;
    const uint8_t* qrow = q + (int64_t)row * (K >> 1);
    for (int base = k0; base < k1; base += 1024) {
      int kk = base + lane * 32;
      if (kk < k1) {
        uint4 packed = ld_nt_u4(qrow + (kk >> 1));
        float sc = load_scale(s, (int64_t)row * nb64 + (kk >> 6));
        uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        float dot = 0.f;
        #pragma unroll
        for (int w4 = 0; w4 < 4; w4++) {
          uint32_t word = words[w4];
          const float4* z4p = (const float4*)(z + kk + w4 * 8);
          float4 za = __ldg(z4p);
          float4 zb = __ldg(z4p + 1);
          dot += za.x * ((float)(word & 15u) - 7.5f)
               + za.y * ((float)((word >> 4) & 15u) - 7.5f)
               + za.z * ((float)((word >> 8) & 15u) - 7.5f)
               + za.w * ((float)((word >> 12) & 15u) - 7.5f)
               + zb.x * ((float)((word >> 16) & 15u) - 7.5f)
               + zb.y * ((float)((word >> 20) & 15u) - 7.5f)
               + zb.z * ((float)((word >> 24) & 15u) - 7.5f)
               + zb.w * ((float)((word >> 28) & 15u) - 7.5f);
        }
        acc += dot * sc;
      }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFull, acc, off);
  if (lane == 0) sh[rm][ks] = acc;
  __syncthreads();
  if (tid < 2 && blockIdx.x * 2 + tid < rows) {
    y[blockIdx.x * 2 + tid] = sh[tid][0] + sh[tid][1] + sh[tid][2] + sh[tid][3];
  }
}

extern "C" __global__ void gemv_q4_f16(const float* z, const uint8_t* q, const _Float16* s, float* y, int rows, int K) {
  gemv_q4_body<_Float16>(z, q, s, y, rows, K);
}
extern "C" __global__ void gemv_q4_f32(const float* z, const uint8_t* q, const float* s, float* y, int rows, int K) {
  gemv_q4_body<float>(z, q, s, y, rows, K);
}
extern "C" __global__ void gemv_q4_nosk_f16(const float* z, const uint8_t* q, const _Float16* s, float* y, int rows, int K) {
  gemv_q4_nosk_body<_Float16>(z, q, s, y, rows, K);
}
extern "C" __global__ void gemv_q4_nosk_f32(const float* z, const uint8_t* q, const float* s, float* y, int rows, int K) {
  gemv_q4_nosk_body<float>(z, q, s, y, rows, K);
}
extern "C" __global__ void gemv_q4_sk_f16(const float* z, const uint8_t* q, const _Float16* s, float* y, int rows, int K, int nsk) {
  gemv_q4_sk_body<_Float16>(z, q, s, y, rows, K, nsk);
}
extern "C" __global__ void gemv_q4_sk_f32(const float* z, const uint8_t* q, const float* s, float* y, int rows, int K, int nsk) {
  gemv_q4_sk_body<float>(z, q, s, y, rows, K, nsk);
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
// 5. Prefill GEMM T>16: P2PERM DB 4p (83.5 ms 52L, bit-exact s8+r+exp2_lut!)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256, 2)
gemm_p2_db_4p(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
              const uint8_t* __restrict__ P2, const uint32_t* __restrict__ gs,
              const float* __restrict__ rrow, float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[2][64 * 136];
  __shared__ float assh[2][64];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int GY = (T + 63) >> 6, GX = (rows + 127) >> 7;
  int im = (int)blockIdx.x / GY, in = (int)blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr, rowBlock = (im / 8) * 8 + (loc % gr);
  int rowloc = warp * 16 + c, row = rowBlock * 128 + rowloc, tok0 = tokBlock * 64;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float rval = rowok ? rrow[row] : 0.f;

  auto load_b = [&](int seg, int buf) {
    int kb = seg * 128;
    if (tid < 64) { int gt = tok0 + tid; assh[buf][tid] = (gt < T) ? ascales[seg * T + gt] : 0.f; }
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256, tok = idx >> 3, kk = (idx & 7) * 16, gt = tok0 + tok;
      uint4 v = (gt < T) ? *(const uint4*)(qa + (int64_t)gt * K + kb + kk) : (uint4){0, 0, 0, 0};
      *(uint4*)&Bsh[buf][tok * 136 + kk] = v;
    }
  };

  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = {};
  uint4 w_cur = {0, 0, 0, 0}; uint32_t gs_cur = 0;
  if (rowok) {
    w_cur = ld_nt_u4(P2 + (((int64_t)rowBlock * nb128) * 256 + tid) * 16);
    gs_cur = ld_nt_u32(gs + ((int64_t)rowBlock * nb128) * 128 + rowloc);
  }
  load_b(0, 0);
  __syncthreads();

  for (int seg = 0; seg < nb128; seg++) {
    int buf = seg & 1;
    uint4 w = w_cur; uint32_t gsv = gs_cur;
    if (seg + 1 < nb128) {
      load_b(seg + 1, buf ^ 1);
      if (rowok) {
        w_cur = ld_nt_u4(P2 + (((int64_t)rowBlock * nb128 + seg + 1) * 256 + tid) * 16);
        gs_cur = ld_nt_u32(gs + ((int64_t)rowBlock * nb128 + seg + 1) * 128 + rowloc);
      }
    }
    float wsc = rowok ? (c_exp2_lut[(gsv >> 16) & 0xFFu] * rval) : 0.f;
    vi8i ai[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) ai[t] = {};
    uint32_t cw[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        vi2i A = unpack_p2_i8(cw[m], sub * 4, pal_i8_of_g((gsv >> (2 * u)) & 3u));
        int kp = u * 16 + h * 8;
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          vi2i B = *(const vi2i*)&Bsh[buf][(t * 16 + c) * 136 + kp];
          ai[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, ai[t], false);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      float4 cv0 = *(const float4*)&assh[buf][t * 16 + h * 8];
      float4 cv1 = *(const float4*)&assh[buf][t * 16 + h * 8 + 4];
      accf[t][0] += (float)ai[t][0] * (cv0.x * wsc); accf[t][1] += (float)ai[t][1] * (cv0.y * wsc);
      accf[t][2] += (float)ai[t][2] * (cv0.z * wsc); accf[t][3] += (float)ai[t][3] * (cv0.w * wsc);
      accf[t][4] += (float)ai[t][4] * (cv1.x * wsc); accf[t][5] += (float)ai[t][5] * (cv1.y * wsc);
      accf[t][6] += (float)ai[t][6] * (cv1.z * wsc); accf[t][7] += (float)ai[t][7] * (cv1.w * wsc);
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < 4; t++)
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[(int64_t)tok * rows + row] = accf[t][i];
      }
  }
}

// =========================================================================
// 6. Lossless FP16-WMMA Verify16 (T<=16): ZERO INT8 activation quant error!
// =========================================================================
extern "C" __global__ void gemm_f16_v16_p2_gs_sk(const _Float16* __restrict__ zh,
                                                 const uint8_t* __restrict__ P2,
                                                 const uint32_t* __restrict__ gs,
                                                 const float* __restrict__ rrow,
                                                 float* __restrict__ y,
                                                 int T, int rows, int K, int nsk) {
  __shared__ alignas(16) _Float16 Bsh[16 * 136];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c, row = blockIdx.x * 128 + rowloc;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  int seg0 = (int)blockIdx.z * nb128 / nsk, seg1 = ((int)blockIdx.z + 1) * nb128 / nsk;
  float rval = rowok ? rrow[row] : 0.f;
  const uint8_t* Pb = P2 + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  const uint32_t* Gsb = gs + (int64_t)blockIdx.x * nb128 * 128 + rowloc;

  float8 accf = {};
  uint4 w_cur = (rowok && seg0 < seg1) ? ld_nt_u4(Pb + (int64_t)seg0 * 256 * 16) : (uint4){0, 0, 0, 0};
  uint32_t gs_cur = (rowok && seg0 < seg1) ? ld_nt_u32(Gsb + (int64_t)seg0 * 128) : 0;
  for (int seg = seg0; seg < seg1; seg++) {
    int kb = seg * 128, tok = tid >> 4, k8 = (tid & 15) * 8;
    *(uint4*)&Bsh[tok * 136 + k8] = (tok < T) ? *(const uint4*)(zh + (int64_t)tok * K + kb + k8) : (uint4){0, 0, 0, 0};
    __syncthreads();
    uint4 w4 = w_cur;
    uint32_t gsv = gs_cur;
    if (rowok && seg + 1 < seg1) {
      w_cur = ld_nt_u4(Pb + (int64_t)(seg + 1) * 256 * 16);
      gs_cur = ld_nt_u32(Gsb + (int64_t)(seg + 1) * 128);
    }
    float wsc = rowok ? (c_exp2_lut[(gsv >> 16) & 0xFFu] * rval) : 0.f;
    uint32_t cw[4] = {w4.x, w4.y, w4.z, w4.w};
    float8 acc_seg = {};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        half8 A = unpack_p2_f16(cw[m], sub * 4, (gsv >> (2 * u)) & 3u);
        half8 B = *(const half8*)&Bsh[c * 136 + u * 16 + h * 8];
        acc_seg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A, acc_seg);
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) accf[i] += acc_seg[i] * wsc;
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

template <typename ScaleT>
__device__ __forceinline__ void gemm_q4_f16_16_body(const _Float16* __restrict__ zh,
                                                    const uint8_t* __restrict__ q,
                                                    const ScaleT* __restrict__ s,
                                                    float* __restrict__ y,
                                                    int T, int rows, int K) {
  __shared__ alignas(16) _Float16 Bsh[16 * 136];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int row = blockIdx.x * 128 + warp * 16 + c;
  bool rowok = row < rows;
  int nb64 = K >> 6, nb128 = K >> 7;
  float8 accf = {};
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  for (int seg = 0; seg < nb128; seg++) {
    int kb = seg * 128, tok = tid >> 4, k8 = (tid & 15) * 8;
    *(uint4*)&Bsh[tok * 136 + k8] = (tok < T) ? *(const uint4*)(zh + (int64_t)tok * K + kb + k8) : (uint4){0, 0, 0, 0};
    __syncthreads();
    if (rowok) {
      #pragma unroll
      for (int half = 0; half < 2; half++) {
        float wsc = load_scale(s, (int64_t)row * nb64 + seg * 2 + half);
        float8 acc_h = {};
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          int kpos = half * 64 + u * 16 + h * 8;
          uint32_t bits = *(const uint32_t*)(qrow + ((kb + kpos) >> 1));
          half8 A;
          #pragma unroll
          for (int j = 0; j < 8; j++) A[j] = (_Float16)((float)((bits >> (j * 4)) & 15u) - 7.5f);
          half8 B = *(const half8*)&Bsh[c * 136 + half * 64 + u * 16 + h * 8];
          acc_h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A, acc_h);
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) accf[i] += acc_h[i] * wsc;
      }
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int tok = h * 8 + i;
      if (tok < T) y[(int64_t)tok * rows + row] = accf[i];
    }
  }
}

template <typename ScaleT>
__device__ __forceinline__ void gemm_q4_f16_16_sk_body(const _Float16* __restrict__ zh,
                                                       const uint8_t* __restrict__ q,
                                                       const ScaleT* __restrict__ s,
                                                       float* __restrict__ y,
                                                       int T, int rows, int K, int nsk) {
  __shared__ alignas(16) _Float16 Bsh[16 * 136];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int row = blockIdx.x * 128 + warp * 16 + c;
  bool rowok = row < rows;
  int nb64 = K >> 6, nb128 = K >> 7;
  int segper = (nb128 + nsk - 1) / nsk;
  int seg0 = (int)blockIdx.z * segper, seg1 = min(nb128, seg0 + segper);
  float8 accf = {};
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  for (int seg = seg0; seg < seg1; seg++) {
    int kb = seg * 128, tok = tid >> 4, k8 = (tid & 15) * 8;
    *(uint4*)&Bsh[tok * 136 + k8] = (tok < T) ? *(const uint4*)(zh + (int64_t)tok * K + kb + k8) : (uint4){0, 0, 0, 0};
    __syncthreads();
    if (rowok) {
      #pragma unroll
      for (int half = 0; half < 2; half++) {
        float wsc = load_scale(s, (int64_t)row * nb64 + seg * 2 + half);
        float8 acc_h = {};
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          int kpos = half * 64 + u * 16 + h * 8;
          uint32_t bits = *(const uint32_t*)(qrow + ((kb + kpos) >> 1));
          half8 A;
          #pragma unroll
          for (int j = 0; j < 8; j++) A[j] = (_Float16)((float)((bits >> (j * 4)) & 15u) - 7.5f);
          half8 B = *(const half8*)&Bsh[c * 136 + half * 64 + u * 16 + h * 8];
          acc_h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A, acc_h);
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) accf[i] += acc_h[i] * wsc;
      }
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

extern "C" __global__ void gemm_q4_f16_16_f16(const _Float16* zh, const uint8_t* q, const _Float16* s, float* y, int T, int rows, int K) {
  gemm_q4_f16_16_body<_Float16>(zh, q, s, y, T, rows, K);
}
extern "C" __global__ void gemm_q4_f16_16_f32(const _Float16* zh, const uint8_t* q, const float* s, float* y, int T, int rows, int K) {
  gemm_q4_f16_16_body<float>(zh, q, s, y, T, rows, K);
}
extern "C" __global__ void gemm_q4_f16_16_sk_f16(const _Float16* zh, const uint8_t* q, const _Float16* s, float* y, int T, int rows, int K, int nsk) {
  gemm_q4_f16_16_sk_body<_Float16>(zh, q, s, y, T, rows, K, nsk);
}
extern "C" __global__ void gemm_q4_f16_16_sk_f32(const _Float16* zh, const uint8_t* q, const float* s, float* y, int T, int rows, int K, int nsk) {
  gemm_q4_f16_16_sk_body<float>(zh, q, s, y, T, rows, K, nsk);
}

// Q4 i8 GEMM (for T>16 k_proj/v_proj AND DFlash draft inject/propose!)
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
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4;
  int rowloc = (tid >> 5) * 16 + c, row = blockIdx.x * 128 + rowloc, tok0 = blockIdx.y * 64;
  bool rowok = row < rows;
  int nb64 = K >> 6;
  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = {};
  int kb0s = blockIdx.z * skchunk, kb1s = min(K, kb0s + skchunk);
  for (int kb = kb0s; kb < kb1s; kb += 128) {
    if (tid < 64) { int gt = tok0 + tid; assh[tid] = (gt < T) ? ascales[(kb >> 7) * T + gt] : 0.f; }
    int grow2 = blockIdx.x * 128 + (tid >> 1);
    wssh[tid] = (grow2 < rows) ? load_scale(s, (int64_t)grow2 * nb64 + (kb >> 6) + (tid & 1)) * 25.0f : 0.f;
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256, tok = idx >> 3, kk = (idx & 7) * 16, gt = tok0 + tok;
      uint4 v = (gt < T) ? *(const uint4*)(qa + (int64_t)gt * K + kb + kk) : (uint4){0, 0, 0, 0};
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      float wsc = wssh[rowloc * 2 + half];
      vi8i acci[4];
      #pragma unroll
      for (int t = 0; t < 4; t++) acci[t] = {};
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int kpos = half * 64 + u * 16 + h * 8;
        vi2i A = rowok ? q4_expand_i8(*(const uint32_t*)(q + (int64_t)row * (K >> 1) + ((kb + kpos) >> 1))) : (vi2i){0, 0};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          vi2i B = *(const vi2i*)&Bsh[(t * 16 + c) * 136 + kpos];
          acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
        }
      }
      #pragma unroll
      for (int t = 0; t < 4; t++)
        #pragma unroll
        for (int i = 0; i < 8; i++) accf[t][i] += (float)acci[t][i] * (assh[t * 16 + h * 8 + i] * wsc);
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < 4; t++)
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[((int64_t)blockIdx.z * T + tok) * rows + row] = accf[t][i];
      }
  }
}

extern "C" __global__ void gemm_q4_i8_sk128_f16(const int8_t* qa, const float* ascales, const uint8_t* q, const _Float16* s, float* y, int T, int rows, int K, int skchunk) {
  gemm_q4_i8_sk128_body<_Float16>(qa, ascales, q, s, y, T, rows, K, skchunk);
}
extern "C" __global__ void gemm_q4_i8_sk128_f32(const int8_t* qa, const float* ascales, const uint8_t* q, const float* s, float* y, int T, int rows, int K, int skchunk) {
  gemm_q4_i8_sk128_body<float>(qa, ascales, q, s, y, T, rows, K, skchunk);
}

// =========================================================================
// 7. Native-Vt Paged & Ring Attention (T=1, T=16, T=256 — 0..288K!)
// Both PAGE_TOKENS=256 and WINP=2304 are exact multiples of 64, so EVERY
// 64-key tile [kb0, kb0+63] is 100% contiguous in K AND Vt!
// =========================================================================
// Both softmax reductions use ascending XOR order within a 16-lane row.
__device__ __forceinline__ float softmax_row_max(float v) {
  v = fmaxf(v, pre16_xor<0x161>(v));
  v = fmaxf(v, pre16_xor<0x162>(v));
  v = fmaxf(v, pre16_xor<0x164>(v));
  v = fmaxf(v, pre16_xor<0x168>(v));
  return v;
}

__device__ __forceinline__ float softmax_row_sum(float v) {
  v += pre16_xor<0x161>(v);
  v += pre16_xor<0x162>(v);
  v += pre16_xor<0x164>(v);
  v += pre16_xor<0x168>(v);
  return v;
}

// A split owns 16 heads. Zero length marks unused pacc from an earlier replay.
__device__ __forceinline__ void store_empty_attn_split(
    float* pm, float* pl, int split, int T, int tok, int kv) {
  const int lane = threadIdx.x & 31;
  if (lane < 16) {
    const int idx = (split * T + tok) * HEADS + kv * 16 + lane;
    pm[idx] = -1e30f;
    pl[idx] = 0.f;
  }
}

extern "C" __global__ void __launch_bounds__(256, 2)
attention_vt_sk(const float* __restrict__ Q,
                const _Float16* __restrict__ Kb,
                const _Float16* __restrict__ Vtp,
                const int* __restrict__ ptable,
                float* __restrict__ pacc,
                float* __restrict__ pm,
                float* __restrict__ pl,
                const int* __restrict__ pos0p,
                int T, int wphys, int S) {
  __shared__ _Float16 Psh[8 * 16 * 32];
  int tid = threadIdx.x;
  int warp = (int)blockIdx.x * 8 + __builtin_amdgcn_readfirstlane(tid >> 5);
  int lane = tid & 31, c = lane & 15, h = lane >> 4;
  int split = warp % S, tk = warp / S, kv = tk & 1, tok = tk >> 1;
  if (tok >= T) return;
  int hb = kv * 16, pos0 = *pos0p, p = pos0 + tok;
  int lo = (wphys > 0) ? max(0, p - (WIN_LOGICAL - 1)) : 0;
  int hi = p;
  int vis = hi - lo + 1, chunk = (vis + S - 1) / S;
  int clo = lo + split * chunk, chi = min(hi, clo + chunk - 1);
  if (chi < clo && S != 1) {
    store_empty_attn_split(pm, pl, split, T, tok, kv);
    return;
  }

  float8 accO[8];
  #pragma unroll
  for (int d = 0; d < 8; d++) accO[d] = {};
  float m[8], l[8] = {};
  #pragma unroll
  for (int i = 0; i < 8; i++) m[i] = -1e30f;

  if (chi >= clo) {
    const float* qrow = Q + (int64_t)tok * Q_DIM + (hb + c) * HD;
    _Float16* Psh_w = Psh + (tid >> 5) * 16 * 32;
    int vt_stride = (wphys > 0) ? wphys : PAGE_TOKENS;
    for (int kb0 = clo & ~31; kb0 <= chi; kb0 += 32) {
      const _Float16* K_tile;
      const _Float16* Vt_tile;
      if (wphys > 0) {
        int base_off = kb0 % wphys;
        K_tile = Kb + (int64_t)base_off * KV_DIM + kv * HD;
        Vt_tile = Vtp + (int64_t)kv * HD * wphys + base_off;
      } else {
        int ppage = ptable[kb0 >> PAGE_SHIFT];
        int base_off = kb0 & PAGE_MASK;
        K_tile = Kb + (((int64_t)ppage << PAGE_SHIFT) + base_off) * KV_DIM + kv * HD;
        Vt_tile = Vtp + (((int64_t)ppage * 2 + kv) * HD) * PAGE_TOKENS + base_off;
      }

      float8 accS0 = {}, accS1 = {};
      bool full_tile = (kb0 >= clo) && (kb0 + 31 <= chi);
      int off0 = full_tile ? c : (min(max(kb0 + c, clo), chi) - kb0);
      int off1 = full_tile ? (16 + c) : (min(max(kb0 + 16 + c, clo), chi) - kb0);
      // Schedule K and V loads across all eight WMMA steps.
      #pragma unroll
      for (int u = 0; u < 8; u++) {
        int kp = u * 16 + h * 8;
        float4 fa = *(const float4*)(qrow + kp), fb = *(const float4*)(qrow + kp + 4);
        half8 Qf = {(_Float16)fa.x, (_Float16)fa.y, (_Float16)fa.z, (_Float16)fa.w,
                    (_Float16)fb.x, (_Float16)fb.y, (_Float16)fb.z, (_Float16)fb.w};
        half8 Kf0 = *(const half8*)(K_tile + off0 * KV_DIM + kp);
        half8 Kf1 = *(const half8*)(K_tile + off1 * KV_DIM + kp);
        accS0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf, Kf0, accS0);
        accS1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf, Kf1, accS1);
      }
      bool v0 = full_tile || (kb0 + c >= clo && kb0 + c <= chi);
      bool v1 = full_tile || (kb0 + 16 + c >= clo && kb0 + 16 + c <= chi);
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        accS0[i] = v0 ? (accS0[i] * ATTN_SCALE) : -1e30f;
        accS1[i] = v1 ? (accS1[i] * ATTN_SCALE) : -1e30f;
      }

      #pragma unroll
      for (int i = 0; i < 8; i++) {
        float v = softmax_row_max(fmaxf(accS0[i], accS1[i]));
        float nm = fmaxf(m[i], v);
        float sf = (m[i] > -1e29f) ? exp2f((m[i] - nm) * LOG2E) : 0.f;
        m[i] = nm;
        l[i] *= sf;
        #pragma unroll
        for (int d = 0; d < 8; d++) accO[d][i] *= sf;
        float p0 = (v > -1e29f) ? exp2f((accS0[i] - nm) * LOG2E) : 0.f;
        float p1 = (v > -1e29f) ? exp2f((accS1[i] - nm) * LOG2E) : 0.f;
        l[i] += softmax_row_sum(p0 + p1);
        Psh_w[(h * 8 + i) * 32 + c] = (_Float16)p0;
        Psh_w[(h * 8 + i) * 32 + 16 + c] = (_Float16)p1;
        if (i & 1) __builtin_amdgcn_sched_barrier(0);
      }
      __syncwarp();
      half8 Pf0 = *(const half8*)&Psh_w[c * 32 + h * 8];
      half8 Pf1 = *(const half8*)&Psh_w[c * 32 + 16 + h * 8];
      const _Float16* Vt_lane = Vt_tile + (int64_t)c * vt_stride + h * 8;
      #pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        const _Float16* Vt_row = Vt_lane + (int64_t)(dt * 16) * vt_stride;
        half8 V0 = *(const half8*)Vt_row;
        half8 V1 = *(const half8*)(Vt_row + 16);
        accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf0, V0, accO[dt]);
        accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf1, V1, accO[dt]);
      }
      __syncwarp();
    }
  }
  if (S == 1) {
    float* od = pacc + (int64_t)tok * Q_DIM + hb * HD;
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

namespace r3 {
// Keep FP32 rounding and prevent reuse across expressions that have
// different contraction requirements. This emits no GPU instruction.
__device__ __forceinline__ float keep_f32(float v) {
  asm("" : "+v"(v));
  return v;
}
} // namespace r3

#include "longctx_attn.hip"

// Multi-query tiled prefill attention (16 queries x 32 keys per wave).
extern "C" __global__ void __launch_bounds__(256, 2)
attention_vt_pre16(const float* __restrict__ Q,
                   const _Float16* __restrict__ Kb,
                   const _Float16* __restrict__ Vtp,
                   const int* __restrict__ ptable,
                   float* __restrict__ out,
                   const int* __restrict__ pos0p,
                   int T, int wphys) {
  __shared__ _Float16 Psh[8 * 16 * 32];
  int tid = threadIdx.x;
  int w = tid >> 5;
  int lane = tid & 31, c = lane & 15, h = lane >> 4;
  int nt_blocks = (T + 15) >> 4;
  int bid = (int)blockIdx.x;
  int tokBlock = bid % nt_blocks;
  int qk = bid / nt_blocks;
  int hgrp = qk & 1;
  int kv = qk >> 1;
  int tok0 = tokBlock * 16;
  int head = kv * 16 + hgrp * 8 + w;
  int pos0 = *pos0p;
  int lo_blk = (wphys > 0) ? max(0, (pos0 + tok0) - (WIN_LOGICAL - 1)) : 0;
  int hi_blk = pos0 + min(tok0 + 15, T - 1);
  if (hi_blk < lo_blk) return;

  bool qok = (tok0 + c) < T;
  const float* qrow = Q + (int64_t)(tok0 + (qok ? c : 0)) * Q_DIM + head * HD;
  half8 Qf[8] = {};
  if (qok) {
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kp = u * 16 + h * 8;
      float4 fa = *(const float4*)(qrow + kp), fb = *(const float4*)(qrow + kp + 4);
      Qf[u] = {(_Float16)fa.x, (_Float16)fa.y, (_Float16)fa.z, (_Float16)fa.w,
               (_Float16)fb.x, (_Float16)fb.y, (_Float16)fb.z, (_Float16)fb.w};
    }
  }

  float8 accO[8];
  #pragma unroll
  for (int d = 0; d < 8; d++) accO[d] = {};
  float m[8], l[8] = {};
  #pragma unroll
  for (int i = 0; i < 8; i++) m[i] = -1e30f;

  _Float16* Psh_w = Psh + w * 16 * 32;
  int vt_stride = (wphys > 0) ? wphys : PAGE_TOKENS;
  int p_lo_min = (wphys > 0) ? max(0, (pos0 + tok0 + 15) - (WIN_LOGICAL - 1)) : 0;
  int p_hi_min = pos0 + tok0;

  const _Float16* K_page = Kb;
  const _Float16* Vt_page = Vtp;
  for (int kb0 = lo_blk & ~31; kb0 <= hi_blk; kb0 += 32) {
    const _Float16* K_tile;
    const _Float16* Vt_tile;
    if (wphys > 0) {
      int base_off = kb0 % wphys;
      K_tile = Kb + (int64_t)base_off * KV_DIM + kv * HD;
      Vt_tile = Vtp + (int64_t)kv * HD * wphys + base_off;
    } else {
      int base_off = kb0 & PAGE_MASK;
      // Full attention starts at zero and visits every page boundary in order.
      if (base_off == 0) {
        int ppage = ptable[kb0 >> PAGE_SHIFT];
        K_page = Kb + ((int64_t)ppage << PAGE_SHIFT) * KV_DIM + kv * HD;
        Vt_page = Vtp + ((int64_t)ppage * 2 + kv) * HD * PAGE_TOKENS;
      }
      K_tile = K_page + base_off * KV_DIM;
      Vt_tile = Vt_page + base_off;
    }

    float8 accS0 = {}, accS1 = {};
    bool full_tile = (kb0 >= p_lo_min) && (kb0 + 31 <= p_hi_min);
    int off0 = full_tile ? c : (min(max(kb0 + c, lo_blk), hi_blk) - kb0);
    int off1 = full_tile ? (16 + c) : (min(max(kb0 + 16 + c, lo_blk), hi_blk) - kb0);
    // Compiler-only scheduling fences keep the next K/V pair from being loaded
    // before the current pair's WMMAs. They do not synchronize threads.
    #pragma unroll
    for (int pair = 0; pair < 8; pair += 2) {
      #pragma unroll
      for (int u = pair; u < pair + 2; u++) {
        int kp = u * 16 + h * 8;
        half8 Kf0 = *(const half8*)(K_tile + off0 * KV_DIM + kp);
        half8 Kf1 = *(const half8*)(K_tile + off1 * KV_DIM + kp);
        accS0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf0, accS0);
        accS1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf1, accS1);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    if (full_tile) {
      #pragma unroll
      for (int i = 0; i < 8; i++) { accS0[i] *= ATTN_SCALE; accS1[i] *= ATTN_SCALE; }
    } else {
      int key0 = kb0 + c, key1 = kb0 + 16 + c;
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok_i = tok0 + h * 8 + i;
        int p_i = pos0 + min(tok_i, T - 1);
        int lo_i = (wphys > 0) ? max(0, p_i - (WIN_LOGICAL - 1)) : 0;
        int hi_i = (tok_i < T) ? p_i : -1;
        accS0[i] = (key0 >= lo_i && key0 <= hi_i) ? (accS0[i] * ATTN_SCALE) : -1e30f;
        accS1[i] = (key1 >= lo_i && key1 <= hi_i) ? (accS1[i] * ATTN_SCALE) : -1e30f;
      }
    }

    #pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = softmax_row_max(fmaxf(accS0[i], accS1[i]));
      float nm = fmaxf(m[i], v);
      float sf = (m[i] > -1e29f) ? exp2f((m[i] - nm) * LOG2E) : 0.f;
      m[i] = nm;
      l[i] *= sf;
      #pragma unroll
      for (int d = 0; d < 8; d++) accO[d][i] *= sf;
      float p0 = (v > -1e29f) ? exp2f((accS0[i] - nm) * LOG2E) : 0.f;
      float p1 = (v > -1e29f) ? exp2f((accS1[i] - nm) * LOG2E) : 0.f;
      l[i] += softmax_row_sum(p0 + p1);
      Psh_w[(h * 8 + i) * 32 + c] = (_Float16)p0;
      Psh_w[(h * 8 + i) * 32 + 16 + c] = (_Float16)p1;
      if (i & 1) __builtin_amdgcn_sched_barrier(0);
    }
    __syncwarp();
    half8 Pf0 = *(const half8*)&Psh_w[c * 32 + h * 8];
    half8 Pf1 = *(const half8*)&Psh_w[c * 32 + 16 + h * 8];
    // Share one lane offset across all eight rows. The row step is wave-uniform.
    const _Float16* Vt_lane = Vt_tile + (int64_t)c * vt_stride + h * 8;
    #pragma unroll
    for (int pair = 0; pair < 8; pair += 2) {
      #pragma unroll
      for (int dt = pair; dt < pair + 2; dt++) {
        const _Float16* Vt_row = Vt_lane + (int64_t)(dt * 16) * vt_stride;
        half8 V0 = *(const half8*)Vt_row;
        half8 V1 = *(const half8*)(Vt_row + 16);
        accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf0, V0, accO[dt]);
        accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf1, V1, accO[dt]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncwarp();
  }

  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int tok_i = tok0 + h * 8 + i;
    if (tok_i < T) {
      float invl = (l[i] > 0.f) ? (1.0f / l[i]) : 0.f;
      float* od = out + (int64_t)tok_i * Q_DIM + head * HD;
      #pragma unroll
      for (int d = 0; d < 8; d++) od[d * 16 + c] = accO[d][i] * invl;
    }
  }
}

// Identity selectors in the opposite 16-lane row give lane ^ 16.
__device__ __forceinline__ float attn_xor16(float value) {
  const uint32_t x = __builtin_bit_cast(uint32_t, value);
  const uint32_t peer = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
  return __builtin_bit_cast(float, peer);
}

// One wave owns a token and the 16 query heads of one KV group. Multiplying
// K * Q^T and V^T * P^T keeps both probabilities and output in head columns.
template<bool Max>
__device__ __forceinline__ float r3_attn_reduce(float8 a, float8 b) {
  auto combine = [](float x, float y) { return Max ? fmaxf(x, y) : x + y; };
  // Match pre16's (key, key+16) pairs, then its XOR 1, 2, 4, 8 tree.
  float8 v;
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = combine(a[i], b[i]);
  #pragma unroll
  for (int n = 4; n; n >>= 1) {
    #pragma unroll
    for (int i = 0; i < n; ++i) v[i] = combine(v[2*i], v[2*i + 1]);
  }
  return combine(v[0], attn_xor16(v[0]));
}

template<bool Sliding>
__device__ __forceinline__ void r3_attn256(const float* __restrict__ Q,
                                           const _Float16* __restrict__ Kb,
                                           const _Float16* __restrict__ Vtp,
                                           const int* __restrict__ ptable,
                                           float* __restrict__ out,
                                           const int* __restrict__ pos0p) {
  constexpr int ring = 2304;
  constexpr int stride = Sliding ? ring : PAGE_TOKENS;
  static_assert(HD == 128 && KVH == 2 && HEADS == 32 && WIN_LOGICAL == 2048);
  static_assert(PAGE_TOKENS == 256 && ring % 32 == 0);
  const int kv = blockIdx.x & 1;
  const int tok = 8 * (blockIdx.x >> 1) + __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31, c = lane & 15, h = lane >> 4;
  const int head = 16 * kv + c;
  const int hi = *pos0p + tok;
  const int lo = Sliding ? max(0, hi - (WIN_LOGICAL - 1)) : 0;
  const int row = tok * Q_DIM + head * HD + h * 8;
  half8 Qf[8];
  float8 O[8] = {};
  #pragma unroll
  for (int u = 0; u < 8; ++u)
    Qf[u] = __builtin_convertvector(*(const float8*)(Q + row + 16*u), half8);

  float m = -1e30f, l = 0.f;
  const int first = lo & ~31;
  int slot = Sliding ? first % ring : 0;
  int page = 0;
  // A 2048-key window covers 64 aligned tiles or 65 when misaligned.
  for (int kb = first; kb <= hi; kb += 32) {
    const _Float16 *Ktile, *Vtile;
    if constexpr (Sliding) {
      Ktile = Kb + slot * KV_DIM + kv * HD;
      Vtile = Vtp + kv * HD * stride + slot;
      slot += 32;
      if (slot == ring) slot = 0;
    } else {
      const int offset = kb & PAGE_MASK;
      if (offset == 0) page = ptable[kb >> PAGE_SHIFT];
      Ktile = Kb + (((int64_t)page << PAGE_SHIFT) + offset) * KV_DIM + kv * HD;
      Vtile = Vtp + ((int64_t)page * KVH + kv) * HD * stride + offset;
    }

    const bool full = kb >= lo && kb + 31 <= hi;
    const int k0 = full ? c : min(max(kb + c, lo), hi) - kb;
    const int k1 = full ? c + 16 : min(max(kb + c + 16, lo), hi) - kb;
    float8 S0 = {}, S1 = {};
    // Issue four K16 steps at a time without keeping the entire K tile live.
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int col = 16*u + 8*h;
      half8 K0 = *(const half8*)(Ktile + k0 * KV_DIM + col);
      half8 K1 = *(const half8*)(Ktile + k1 * KV_DIM + col);
      S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(K0, Qf[u], S0);
      S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(K1, Qf[u], S1);
      if ((u & 3) == 3) __builtin_amdgcn_sched_barrier(0);
    }

    S0 *= ATTN_SCALE;
    S1 *= ATTN_SCALE;
    using mask8 = short __attribute__((ext_vector_type(8)));
    mask8 valid0 = {}, valid1 = {};
    if (!full) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = kb + 8*h + i;
        valid0[i] = -(key >= lo && key <= hi);
        valid1[i] = -(key + 16 >= lo && key + 16 <= hi);
        if (!valid0[i]) S0[i] = -1e30f;
        if (!valid1[i]) S1[i] = -1e30f;
      }
    }

    const float v = r3_attn_reduce<true>(S0, S1);
    const float nm = fmaxf(m, v);
    const float sf = m > -1e29f ? exp2f((m - nm) * LOG2E) : 0.f;
    m = nm;
    l *= sf;
    #pragma unroll
    for (int d = 0; d < 8; ++d) O[d] *= sf;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      S0[i] = v > -1e29f ? exp2f((S0[i] - nm) * LOG2E) : 0.f;
      S1[i] = v > -1e29f ? exp2f((S1[i] - nm) * LOG2E) : 0.f;
      // Bound the temporaries used by the precise exp2f implementation.
      if (i & 1) __builtin_amdgcn_sched_barrier(0);
    }
    l += r3_attn_reduce<false>(S0, S1);
    const half8 P0 = __builtin_convertvector(S0, half8);
    const half8 P1 = __builtin_convertvector(S1, half8);

    const _Float16* Vlane = Vtile + c * stride + 8*h;
    #pragma unroll
    for (int d = 0; d < 8; d += 2) {
      half8 V0[2], V1[2];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const _Float16* Vrow = Vlane + 16*(d + j) * stride;
        V0[j] = *(const half8*)Vrow;
        V1[j] = *(const half8*)(Vrow + 16);
      }
      if (!full) {
        // A masked zero probability must never multiply a stale NaN in Vt.
        const vu4 mask0 = __builtin_bit_cast(vu4, valid0);
        const vu4 mask1 = __builtin_bit_cast(vu4, valid1);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          V0[j] = __builtin_bit_cast(half8, __builtin_bit_cast(vu4, V0[j]) & mask0);
          V1[j] = __builtin_bit_cast(half8, __builtin_bit_cast(vu4, V1[j]) & mask1);
        }
      }
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        O[d+j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V0[j], P0, O[d+j]);
        O[d+j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V1[j], P1, O[d+j]);
      }
      // Compiler-only fence. Consume this pair before the next masked loads
      // so LLVM cannot hoist all 16 V fragments across the boundary checks.
      asm volatile("" : : "v"(O[d]), "v"(O[d+1]) : "memory");
    }
  }

  const float invl = l > 0.f ? 1.0f / l : 0.f;
  #pragma unroll
  for (int d = 0; d < 8; ++d)
    *(float8*)(out + row + 16*d) = O[d] * invl;
}

extern "C" __global__ void __launch_bounds__(256, 2)
r3_attn_full256(const float* __restrict__ Q, const _Float16* __restrict__ Kb,
                const _Float16* __restrict__ Vtp, const int* __restrict__ ptable,
                float* __restrict__ out, const int* __restrict__ pos0p, int T, int wphys) {
  r3_attn256<false>(Q, Kb, Vtp, ptable, out, pos0p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
r3_attn_slide256(const float* __restrict__ Q, const _Float16* __restrict__ Kb,
                 const _Float16* __restrict__ Vtp, const int* __restrict__ ptable,
                 float* __restrict__ out, const int* __restrict__ pos0p, int T, int wphys) {
  r3_attn256<true>(Q, Kb, Vtp, ptable, out, pos0p);
}

// Full Q8 attention uses the same transposed WMMA as r3_attn256. One
// wave handles a token and its 16 heads, so no probability transpose is needed.
__device__ __forceinline__ half8 load_q8x8(const int8_t* p) {
  return lc::load8<true>(p);
}

__device__ __forceinline__ half8 key_scales_q8(const _Float16* p, int kv) {
  // Eight consecutive keys, interleaved by KV head.
  half8 a = *(const half8*)p, b = *(const half8*)(p + 8);
  return kv ? __builtin_shufflevector(a, b, 1,3,5,7,9,11,13,15)
            : __builtin_shufflevector(a, b, 0,2,4,6,8,10,12,14);
}

// Only the expanded fragments cross wave boundaries. Keep global reads
// independent of the barriers protecting the LDS tile.
__device__ __forceinline__ __attribute__((convergent)) void q8_tile_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Pick the low or high half of each interleaved K scale pair without a branch.
__device__ __forceinline__ half8 q8_scale_pack(const _Float16* p, int kv) {
  const vu4 a = *(const vu4*)p, b = *(const vu4*)(p + 8);
  const uint32_t sel = kv ? 0x07060302u : 0x05040100u;
  const vu4 scales = {__builtin_amdgcn_perm(a[1], a[0], sel),
                      __builtin_amdgcn_perm(a[3], a[2], sel),
                      __builtin_amdgcn_perm(b[1], b[0], sel),
                      __builtin_amdgcn_perm(b[3], b[2], sel)};
  return __builtin_bit_cast(half8, scales);
}

template<bool Split, bool Cooperative = false>
__device__ __forceinline__ void full_attention_q8(
    const float* __restrict__ Q, const int8_t* __restrict__ Kb, const int8_t* __restrict__ Vtp,
    const _Float16* __restrict__ Ks, const _Float16* __restrict__ Vs, const int* __restrict__ ptable,
    float* __restrict__ out, float* __restrict__ pm, float* __restrict__ pl,
    int tok, int kv, int lo, int hi, int split, int T, int prefix = 0) {
  const int c = threadIdx.x & 15, h = (threadIdx.x >> 4) & 1;
  const int head = kv * 16 + c;
  const int row = tok * Q_DIM + head * HD + h * 8;
  half8 Qf[8];
  float8 O[8] = {};
  #pragma unroll
  for (int u = 0; u < 8; ++u)
    Qf[u] = __builtin_convertvector(*(const float8*)(Q + row + 16*u), half8);

  float m = -1e30f, l = 0.f;
  int page = 0;
  if constexpr (Cooperative) {
    static_assert(!Split && HD == 128 && KVH == 2 && KV_DIM == KVH * HD && PAGE_TOKENS == 256);
    // [K or V][WMMA step][16-key half][lane XOR step]. Each store
    // supplies a half8 fragment to the same lane in all eight waves.
    __shared__ half8 tile[2][8][2][32];
    const int tid = threadIdx.x, lane = tid & 31;
    // Eight adjacent threads load a K row. Each wave loads one half
    // of 32 V rows so its 16 V scales can use a single scalar load.
    const int u = tid & 7, d = (tid >> 4) & 7;
    const int half_tile = __builtin_amdgcn_readfirstlane(tid >> 7);
    const int krow = (c & 8) + d + (tid >> 7) * 16, vrow = 16*d + c;
    const int slot = c ^ d;  // Also (krow & 15) ^ u.

    // Loading K also advances the page for this tile's V and scales.
    // Never prefetch beyond the complete workgroup prefix.
    auto load_k = [&](int kb) {
      if (!(kb & PAGE_MASK)) page = ptable[kb >> PAGE_SHIFT];
      const int64_t token = (int64_t)page * PAGE_TOKENS + (kb & PAGE_MASK) + krow;
      return *(const vu4*)(Kb + token * KV_DIM + kv * HD + 16*u);
    };
    vu4 kpack;
    if (prefix) kpack = load_k(0);
    for (int kb = 0; kb < prefix; kb += 32) {
      const int off = kb & PAGE_MASK;
      const int64_t key = ((int64_t)page * PAGE_TOKENS + off) * KVH;
      const int64_t group = (int64_t)page * KVH + kv;
      const vu4 vpack = *(const vu4*)(Vtp + (group * HD + vrow) * PAGE_TOKENS + off + 16*half_tile);
      const half8* vscale = (const half8*)(Vs + group * PAGE_TOKENS + off + 16*half_tile);
      const half8 vs[2] = {vscale[0], vscale[1]};

      const _Float16* kscale = Ks + key + 8*h*KVH;
      const half8 ks0 = q8_scale_pack(kscale, kv);
      const half8 ks1 = q8_scale_pack(kscale + 16*KVH, kv);

      #pragma unroll
      for (int j = 0; j < 2; ++j)
        tile[0][u][krow >> 4][slot + 16*j] = load_q8x8((const int8_t*)&kpack + 8*j);
      q8_tile_barrier();  // Publish K and retire reads of the previous V.

      float8 S0 = {}, S1 = {};
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const half8 K0 = tile[0][i][0][lane ^ i], K1 = tile[0][i][1][lane ^ i];
        S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(K0, Qf[i], S0);
        S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(K1, Qf[i], S1);
        // Limit live LDS operands to two K pairs without a wave barrier.
        if (i & 1) asm volatile("" : : "v"(S0), "v"(S1) : "memory");
      }
      // With K * Q^T each accumulator element owns a different key.
      S0 *= __builtin_convertvector(ks0, float8) * ATTN_SCALE;
      S1 *= __builtin_convertvector(ks1, float8) * ATTN_SCALE;

      #pragma unroll
      for (int j = 0; j < 2; ++j)
        tile[1][d][half_tile][slot + 16*j] = load_q8x8((const int8_t*)&vpack + 8*j) * vs[j];

      // Match the direct loop's reduction tree and FP16 probability rounding.
      const float v = r3_attn_reduce<true>(S0, S1);
      const float nm = fmaxf(m, v);
      const float sf = m > -1e29f ? exp2f((m - nm) * LOG2E) : 0.f;
      m = nm;
      if (kb + 32 < prefix) kpack = load_k(kb + 32);  // Overlap K with softmax and PV.
      if (!__all(sf == 1.f)) [[unlikely]] {
        #pragma unroll
        for (int i = 0; i < 8; ++i) O[i] *= sf;
      }

      // Only complete tiles enter this loop. IEEE minimum/maximum propagate
      // NaNs, so a single invalid argument sends the whole wave to exp2f.
      const float8 x0 = (S0 - nm) * LOG2E, x1 = (S1 - nm) * LOG2E;
      const float xmin = __builtin_reduce_minimum(__builtin_elementwise_minimum(x0, x1));
      const float xmax = __builtin_reduce_maximum(__builtin_elementwise_maximum(x0, x1));
      const int valid = v > -1e29f;
      if (__all(valid & (xmin >= -125.f) & (xmax <= 0.f))) [[likely]] {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          S0[i] = __builtin_amdgcn_exp2f(x0[i]);
          S1[i] = __builtin_amdgcn_exp2f(x1[i]);
        }
      } else {
        // Keep the original expressions, including exp2f's underflow adjustment.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          S0[i] = v > -1e29f ? exp2f((S0[i] - nm) * LOG2E) : 0.f;
          S1[i] = v > -1e29f ? exp2f((S1[i] - nm) * LOG2E) : 0.f;
          if (i & 1) __builtin_amdgcn_sched_barrier(0);
        }
      }
      l = fmaf(l, sf, r3_attn_reduce<false>(S0, S1));
      const half8 P0 = __builtin_convertvector(S0, half8);
      const half8 P1 = __builtin_convertvector(S1, half8);
      q8_tile_barrier();  // Publish V and retire reads of the current K.
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const half8 V0 = tile[1][i][0][lane ^ i], V1 = tile[1][i][1][lane ^ i];
        O[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V0, P0, O[i]);
        O[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V1, P1, O[i]);
        if ((i & 3) == 3) __builtin_amdgcn_sched_barrier(0);
      }
    }
  }

  // The direct loop also handles short contexts and split-K. After a
  // shared prefix, keep its last page until the next page boundary.
  const int first = Cooperative ? prefix : (lo & ~31);
  for (int kb = first; kb <= hi && lo <= hi; kb += 32) {
    int off = kb & PAGE_MASK;
    if ((!Cooperative && kb == first) || !off) page = ptable[kb >> PAGE_SHIFT];
    int64_t key = ((int64_t)page * PAGE_TOKENS + off) * KVH;
    int64_t group = (int64_t)page * KVH + kv;
    const int8_t* Vlane = Vtp + (group * HD + c) * PAGE_TOKENS + off + 8*h;
    lc::word2 packed_v[8][2];
    if constexpr (Split) {
      // Start the V reads before computing scores. Keep bytes packed until PV.
      #pragma unroll
      for (int d = 0; d < 8; ++d) {
        const int8_t* row_v = Vlane + 16*d * PAGE_TOKENS;
        packed_v[d][0] = *reinterpret_cast<const lc::word2*>(row_v);
        packed_v[d][1] = *reinterpret_cast<const lc::word2*>(row_v + 16);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    const int8_t* Ktile = Kb + (key + kv) * HD + c * KV_DIM + 8*h;
    float8 S0 = {}, S1 = {};
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
      half8 K0 = load_q8x8(Ktile + 16*u);
      half8 K1 = load_q8x8(Ktile + 16*KV_DIM + 16*u);
      S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(K0, Qf[u], S0);
      S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(K1, Qf[u], S1);
      // Limit live fragments in prefill. One-token splits have fewer active waves.
      if constexpr (!Split) {
        if (u == 3) asm volatile("" : : "v"(S0), "v"(S1) : "memory");
        if (u & 1) __builtin_amdgcn_sched_barrier(0);
      }
    }

    // With K * Q^T each accumulator element owns a different key.
    const _Float16* kscale = Ks + key + 8*h*KVH;
    S0 *= __builtin_convertvector(key_scales_q8(kscale, kv), float8) * ATTN_SCALE;
    S1 *= __builtin_convertvector(key_scales_q8(kscale + 16*KVH, kv), float8) * ATTN_SCALE;
    const bool full = kb >= lo && kb + 31 <= hi;
    if (!full) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int k = kb + 8*h + i;
        if (k < lo || k > hi) S0[i] = -1e30f;
        if (k + 16 < lo || k + 16 > hi) S1[i] = -1e30f;
      }
    }

    const float v = r3_attn_reduce<true>(S0, S1);
    const float nm = fmaxf(m, v);
    const float sf = m > -1e29f ? exp2f((m - nm) * LOG2E) : 0.f;
    m = nm;
    l *= sf;
    #pragma unroll
    for (int d = 0; d < 8; ++d) O[d] *= sf;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      S0[i] = v > -1e29f ? exp2f((S0[i] - nm) * LOG2E) : 0.f;
      S1[i] = v > -1e29f ? exp2f((S1[i] - nm) * LOG2E) : 0.f;
      // Bound the temporaries used by the precise exp2f implementation.
      if (i & 1) __builtin_amdgcn_sched_barrier(0);
    }
    l += r3_attn_reduce<false>(S0, S1);
    const half8 P0 = __builtin_convertvector(S0, half8);
    const half8 P1 = __builtin_convertvector(S1, half8);

    // Dequantize V before WMMA. Folding these scales into P loses
    // small probabilities when converting to FP16.
    const _Float16* vscale = Vs + group * PAGE_TOKENS + off + 8*h;
    half8 vs0 = *(const half8*)vscale, vs1 = *(const half8*)(vscale + 16);
    if (!full) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int k = kb + 8*h + i;
        if (k < lo || k > hi) vs0[i] = 0;
        if (k + 16 < lo || k + 16 > hi) vs1[i] = 0;
      }
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int8_t* Vrow = Vlane + 16*d * PAGE_TOKENS;
      half8 V0 = (Split ? lc::unpack8(packed_v[d][0]) : load_q8x8(Vrow)) * vs0;
      half8 V1 = (Split ? lc::unpack8(packed_v[d][1]) : load_q8x8(Vrow + 16)) * vs1;
      O[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V0, P0, O[d]);
      O[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(V1, P1, O[d]);
      if (!Split && (d & 1)) __builtin_amdgcn_sched_barrier(0);
    }
  }

  if constexpr (Split) {
    out += (int64_t)split * T * Q_DIM;
    if (!h) {
      int i = (split * T + tok) * HEADS + head;
      pm[i] = m;
      pl[i] = l;
    }
  }
  float invl = l > 0.f ? 1.f / l : 0.f;
  #pragma unroll
  for (int d = 0; d < 8; ++d)
    *(float8*)(out + row + 16*d) = Split ? O[d] : O[d] * invl;
}

extern "C" __global__ void __launch_bounds__(256, 2)
attention_vt_sk_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
                   const _Float16* Ks, const _Float16* Vs, const int* ptable,
                   float* pacc, float* pm, float* pl, const int* pos0p, int T, int S) {
  int wave = blockIdx.x * 8 + __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  // Adjacent waves read both KV heads of the same key rows.
  const int split = (wave >> 1) % S, tok = (wave >> 1) / S, kv = wave & 1;
  if (tok >= T) return;
  int p = *pos0p + tok, chunk = (p + S) / S;
  int lo = split * chunk, hi = min(p, lo + chunk - 1);
  if (lo > hi) {
    store_empty_attn_split(pm, pl, split, T, tok, kv);
    return;
  }
  full_attention_q8<true>(Q, Kb, Vtp, Ks, Vs, ptable, pacc, pm, pl,
                          tok, kv, lo, hi, split, T);
}

extern "C" __global__ void __launch_bounds__(256, 2)
attention_vt_pre16_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
                      const _Float16* Ks, const _Float16* Vs, const int* ptable,
                      float* out, const int* pos0p, int T) {
  int tok = 8 * (blockIdx.x >> 1) + __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  if (tok >= T) return;
  full_attention_q8<false>(Q, Kb, Vtp, Ks, Vs, ptable, out, nullptr, nullptr,
                           tok, blockIdx.x & 1, 0, *pos0p + tok, 0, T);
}

extern "C" __global__ void __launch_bounds__(256, 2)
r3_attn_full256_q8(const float* Q, const int8_t* Kb, const int8_t* Vtp,
                   const _Float16* Ks, const _Float16* Vs, const int* ptable,
                   float* out, const int* pos0p, int T) {
  const int pos = *pos0p, base = 8 * (blockIdx.x >> 1);
  const int tok = base + __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  // Stay on the direct path for the first page. Only complete tiles
  // visible to the earliest query may contain workgroup barriers.
  const int prefix = pos >= PAGE_TOKENS ? (pos + base + 1) & ~31 : 0;
  full_attention_q8<false, true>(Q, Kb, Vtp, Ks, Vs, ptable, out, nullptr, nullptr,
                                 tok, blockIdx.x & 1, 0, pos + tok, 0, T, prefix);
}

template<bool Gated, typename Out>
__device__ __forceinline__ void merge_gqa(const float* __restrict__ pacc,
                                          const float* __restrict__ pm,
                                          const float* __restrict__ pl,
                                          Out* __restrict__ out, int T, int S,
                                          const float* __restrict__ gate) {
  __shared__ float sh_w[128], sh_l[128], wave_max[4];
  __shared__ int wave_end[4];
  const int d = threadIdx.x;
  const int64_t stride = (int64_t)T * HEADS, base = blockIdx.x;
  const int64_t o_base = base * HD + d, o_stride = stride * HD;

  auto store = [&](float value) {
    // Round the attention result before sig_mul_f16's original expression.
    if constexpr (std::is_same_v<Out, _Float16>) value = r3::keep_f32(value);
    if constexpr (Gated) value *= 1.f / (1.f + expf(-gate[o_base]));
    out[o_base] = (Out)value;
  };

  // The 128 threads cover every split. Each wave reports its first empty
  // slot, including lanes beyond S, and the maximum of its 32 scores.
  float m = -1e30f, l = 0.f;
  if (d < S) {
    m = pm[d * stride + base];
    l = pl[d * stride + base];
    sh_l[d] = l;
  }
  const unsigned empty = (unsigned)__ballot(l == 0.f);
  float wm = softmax_row_max(fmaxf(-1e30f, m));
  wm = fmaxf(wm, attn_xor16(wm));
  if (!(d & 31)) {
    wave_end[d >> 5] = empty ? d + __ffs(empty) - 1 : 128;
    wave_max[d >> 5] = wm;
  }
  lc::lds_barrier();
  const int active = __builtin_amdgcn_readfirstlane(
      min(min(wave_end[0], wave_end[1]), min(wave_end[2], wave_end[3])));
  const float gm = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
  if (active == 1 && gm > -1e29f && isfinite(gm)) {
    // The sole weight is exactly one. Keep the +0 and reciprocal rounding.
    const float den = sh_l[0];
    store((0.f + pacc[o_base]) * (den > 0.f ? 1.f / den : 0.f));
    return;
  }

  if (d < active)
    sh_w[d] = m > -1e29f ? exp2f((m - gm) * LOG2E) : 0.f;
  lc::lds_barrier();

  // Broadcast the same LDS pair to each wave. Accumulate both chains in
  // split order, overlapping the denominator FMAs with the pacc loads.
  float den = 0.f, acc = 0.f;
  #pragma unroll 4
  for (int s = 0; s < active; ++s) {
    const float w = sh_w[s];
    den += w * sh_l[s];
    acc += w * pacc[s * o_stride + o_base];
  }
  // The first omitted +0 term also converts a rounded -0 to +0.
  if (active < S) acc += 0.f;
  store(acc * (den > 0.f ? 1.f / den : 0.f));
}

extern "C" __global__ void attention_merge_gqa(const float* pacc, const float* pm, const float* pl,
                                               float* out, int T, int S) {
  merge_gqa<false>(pacc, pm, pl, out, T, S, nullptr);
}

extern "C" __global__ void raw_merge_gate(const float* pacc, const float* pm, const float* pl,
                                          float* out, int T, int S, const float* gate) {
  merge_gqa<true>(pacc, pm, pl, out, T, S, gate);
}

extern "C" __global__ void __launch_bounds__(128)
ver16_merge_gate(const float* pacc, const float* pm, const float* pl,
                 _Float16* out, int T, int S, const float* gate) {
  merge_gqa<true>(pacc, pm, pl, out, T, S, gate);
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

// =========================================================================
// 8. DFlash Draft kernels (capture, conv, norm_rope, store, WMMA attn!)
// =========================================================================
extern "C" __global__ void capture_feat(const float* __restrict__ x,
                                        float* __restrict__ feats, int slot) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int tok = i / H_DIM, col = i - tok * H_DIM;
  feats[(int64_t)tok * (H_DIM * 5) + slot * H_DIM + col] = x[i];
}

extern "C" __global__ void draft_norm_rope(const float* __restrict__ x,
                                           const float* __restrict__ w,
                                           const float* __restrict__ invf,
                                           float* __restrict__ y,
                                           const int* __restrict__ pos0p, int heads) {
  __shared__ float sh[128];
  __shared__ float vv[128];
  int tid = threadIdx.x;
  int tok = blockIdx.x / heads;
  int pos0 = *pos0p;
  const float* xr = x + (int64_t)blockIdx.x * 128;
  float v = xr[tid];
  sh[tid] = v * v;
  __syncthreads();
  for (int stride = 64; stride > 0; stride >>= 1) { if (tid < stride) sh[tid] += sh[tid + stride]; __syncthreads(); }
  float inv = 1.0f / sqrtf(sh[0] * (1.0f / 128.0f) + 1e-5f);
  vv[tid] = v * inv * w[tid];
  __syncthreads();
  float ang = (float)(pos0 + tok) * invf[tid & 63];
  float c = cosf(ang), sn = sinf(ang), part = vv[tid ^ 64];
  y[(int64_t)blockIdx.x * 128 + tid] = (tid >= 64) ? (vv[tid] * c + part * sn) : (vv[tid] * c - part * sn);
}

// DFlash GGUF convolution projections only. Tile both operands in WMMA lane
// order [K/16][half of K tile][row][8]. Keep the BF16 weights verbatim and
// retain extra input precision by also multiplying the BF16 rounding residual.
using draft_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
extern "C" __global__ void draft_bf16_input(const float8* __restrict__ x,
                                            draft_bf16x8* __restrict__ tiles) {
  int i = blockIdx.x * 256 + threadIdx.x; // exactly 16 * 6656 / 8 vectors
  int row = i / (H_DIM / 8), k8 = i % (H_DIM / 8);
  int dst = (k8 >> 1) * 64 + (k8 & 1) * 16 + row;
  float8 v = x[i];
  draft_bf16x8 hi = __builtin_convertvector(v, draft_bf16x8);
  tiles[dst] = hi;
  tiles[dst + 32] = __builtin_convertvector(v - __builtin_convertvector(hi, float8), draft_bf16x8);
}

// 16 tokens x 1664 rows, 13 independent 512-column splits per row.
extern "C" __global__ void draft_bf16_conv_proj(const draft_bf16x8* __restrict__ tiles,
                                               const draft_bf16x8* __restrict__ w,
                                               float* __restrict__ part) {
  int lane = threadIdx.x & 31, rb = blockIdx.x * 8 + (threadIdx.x >> 5);
  int split = blockIdx.z;
  int k0 = split * 32;
  float8 acc = {};
  #pragma unroll 4
  for (int u = k0; u < k0 + 32; u++) {
    draft_bf16x8 a = w[(rb * (H_DIM / 16) + u) * 32 + lane];
    draft_bf16x8 b = tiles[u * 64 + lane], residual = tiles[u * 64 + lane + 32];
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b, a, acc);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(residual, a, acc);
  }
  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int tok = (lane >> 4) * 8 + i, row = rb * 16 + (lane & 15);
    part[(split * 16 + tok) * 1664 + row] = acc[i];
  }
}

extern "C" __global__ void draft_conv(const float* __restrict__ x,
                                      const float* __restrict__ dyn,
                                      const float* __restrict__ base,
                                      float* __restrict__ out, int side) {
  int idx = blockIdx.x * 256 + threadIdx.x;
  int i = idx % H_DIM, t = idx / H_DIM;
  base += side * 13312 + i;
  dyn += t * 1664 + side * 832 + i / 16;
  out[idx] = x[idx] * (base[0] + dyn[0]) + (t ? x[idx - H_DIM] * (base[H_DIM] + dyn[416]) : 0.f);
}

extern "C" __global__ void draft_store(const float* __restrict__ x,
                                       _Float16* __restrict__ buf,
                                       const int* __restrict__ pos0p) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int pos0 = *pos0p;
  buf[((pos0 + i / 1024) % 2064) * 1024 + (i % 1024)] = (_Float16)x[i];
}

// Draft attention v2 (reads *pos0p directly -> 100% HIP-Graph safe!)
// grid = 16 * 32 = 512, block = 256 (8 warps split-K over visible [lo, hi))
extern "C" __global__ void draft_att2(const float* __restrict__ q,
                                      const _Float16* __restrict__ K,
                                      const _Float16* __restrict__ V,
                                      float* __restrict__ out,
                                      const int* __restrict__ pos0p) {
  int pos = *pos0p;
  int h = blockIdx.x & 31, t = blockIdx.x >> 5;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int lo = max(0, pos + t - 2047), hi = pos + 16;
  int span = hi - lo, chunk = (span + 7) >> 3;
  int j0 = lo + warp * chunk, j1 = min(hi, j0 + chunk);
  const float* qp = q + (t * 32 + h) * 128 + lane * 4;
  float qv[4] = {qp[0], qp[1], qp[2], qp[3]};
  int koff = (h >> 2) * 128 + lane * 4;
  float m = -INFINITY, z = 0.f, y[4] = {};
  for (int j = j0; j < j1; j++) {
    int slot = j % 2064;
    union { uint2 u; _Float16 h[4]; } kp, vp;
    kp.u = *(const uint2*)(K + slot * 1024 + koff);
    float s = qv[0] * (float)kp.h[0] + qv[1] * (float)kp.h[1] + qv[2] * (float)kp.h[2] + qv[3] * (float)kp.h[3];
    s = wave32_sum_xor(s);
    s *= ATTN_SCALE;
    float nm = fmaxf(m, s), a = exp2f((m - nm) * LOG2E), b = exp2f((s - nm) * LOG2E);
    z = z * a + b; m = nm;
    vp.u = *(const uint2*)(V + slot * 1024 + koff);
    y[0] = y[0] * a + b * (float)vp.h[0];
    y[1] = y[1] * a + b * (float)vp.h[1];
    y[2] = y[2] * a + b * (float)vp.h[2];
    y[3] = y[3] * a + b * (float)vp.h[3];
  }
  __shared__ float sh_m[8], sh_z[8], sh_y[8][128];
  if (lane == 0) { sh_m[warp] = m; sh_z[warp] = z; }
  #pragma unroll
  for (int i = 0; i < 4; i++) sh_y[warp][lane * 4 + i] = y[i];
  __syncthreads();
  if (threadIdx.x < 128) {
    int d = threadIdx.x;
    float mm = -INFINITY;
    #pragma unroll
    for (int s = 0; s < 8; s++) mm = fmaxf(mm, sh_m[s]);
    float zz = 0.f, yy = 0.f;
    #pragma unroll
    for (int s = 0; s < 8; s++) {
      float w = exp2f((sh_m[s] - mm) * LOG2E);
      zz += sh_z[s] * w;
      yy += sh_y[s][d] * w;
    }
    out[(t * 32 + h) * 128 + d] = (zz > 0.f) ? (yy / zz) : 0.f;
  }
}

extern "C" __global__ void __launch_bounds__(256, 1)
gemm_q4_i8_r128_f32(const int8_t* __restrict__ qa,
                    const float* __restrict__ ascales,
                    const uint8_t* __restrict__ q,
                    const float* __restrict__ s,
                    float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[64 * 136];
  __shared__ float assh[64];
  __shared__ float wssh[128 * 2];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4;
  int rowloc = (tid >> 5) * 16 + c, row = blockIdx.x * 128 + rowloc, tok0 = blockIdx.y * 64;
  bool rowok = row < rows;
  int nb64 = K >> 6;
  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = {};
  for (int kb = 0; kb < K; kb += 128) {
    if (tid < 64) { int gt = tok0 + tid; assh[tid] = (gt < T) ? ascales[(kb >> 7) * T + gt] : 0.f; }
    int grow2 = blockIdx.x * 128 + (tid >> 1);
    wssh[tid] = (grow2 < rows) ? s[(int64_t)grow2 * nb64 + (kb >> 6) + (tid & 1)] * 25.0f : 0.f;
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256, tok = idx >> 3, kk = (idx & 7) * 16, gt = tok0 + tok;
      uint4 v = (gt < T) ? *(const uint4*)(qa + (int64_t)gt * K + kb + kk) : (uint4){0, 0, 0, 0};
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      float wsc = wssh[rowloc * 2 + half];
      vi8i acci[4];
      #pragma unroll
      for (int t = 0; t < 4; t++) acci[t] = {};
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int kpos = half * 64 + u * 16 + h * 8;
        vi2i A = rowok ? q4_expand_i8(*(const uint32_t*)(q + (int64_t)row * (K >> 1) + ((kb + kpos) >> 1))) : (vi2i){0, 0};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          vi2i B = *(const vi2i*)&Bsh[(t * 16 + c) * 136 + kpos];
          acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
        }
      }
      #pragma unroll
      for (int t = 0; t < 4; t++)
        #pragma unroll
        for (int i = 0; i < 8; i++) accf[t][i] += (float)acci[t][i] * (assh[t * 16 + h * 8 + i] * wsc);
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < 4; t++)
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[(int64_t)tok * rows + row] = accf[t][i];
      }
  }
}

extern "C" __global__ void __launch_bounds__(256, 1)
gemm_q4_i8_r128_f16(const int8_t* __restrict__ qa,
                    const float* __restrict__ ascales,
                    const uint8_t* __restrict__ q,
                    const _Float16* __restrict__ s,
                    float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[64 * 136];
  __shared__ float assh[64];
  __shared__ float wssh[128 * 2];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4;
  int rowloc = (tid >> 5) * 16 + c, row = blockIdx.x * 128 + rowloc, tok0 = blockIdx.y * 64;
  bool rowok = row < rows;
  int nb64 = K >> 6;
  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = {};
  for (int kb = 0; kb < K; kb += 128) {
    if (tid < 64) { int gt = tok0 + tid; assh[tid] = (gt < T) ? ascales[(kb >> 7) * T + gt] : 0.f; }
    int grow2 = blockIdx.x * 128 + (tid >> 1);
    wssh[tid] = (grow2 < rows) ? (float)s[(int64_t)grow2 * nb64 + (kb >> 6) + (tid & 1)] * 25.0f : 0.f;
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256, tok = idx >> 3, kk = (idx & 7) * 16, gt = tok0 + tok;
      uint4 v = (gt < T) ? *(const uint4*)(qa + (int64_t)gt * K + kb + kk) : (uint4){0, 0, 0, 0};
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      float wsc = wssh[rowloc * 2 + half];
      vi8i acci[4];
      #pragma unroll
      for (int t = 0; t < 4; t++) acci[t] = {};
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        int kpos = half * 64 + u * 16 + h * 8;
        vi2i A = rowok ? q4_expand_i8(*(const uint32_t*)(q + (int64_t)row * (K >> 1) + ((kb + kpos) >> 1))) : (vi2i){0, 0};
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          vi2i B = *(const vi2i*)&Bsh[(t * 16 + c) * 136 + kpos];
          acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
        }
      }
      #pragma unroll
      for (int t = 0; t < 4; t++)
        #pragma unroll
        for (int i = 0; i < 8; i++) accf[t][i] += (float)acci[t][i] * (assh[t * 16 + h * 8 + i] * wsc);
    }
    __syncthreads();
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < 4; t++)
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[(int64_t)tok * rows + row] = accf[t][i];
      }
  }
}

#include "ggml_kernels.hip"
#include "prefill_fused.hip"
#include "draft_fast.hip"
#include "raw_decode.hip"
