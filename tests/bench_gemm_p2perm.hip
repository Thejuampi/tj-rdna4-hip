// Standalone verification + interleaved benchmark for P2PERM ternary prefill GEMM (gfx1201)
// Compares:
//   - P16_f32 (current baseline layout, exact FP32 scales)
//   - P2PERM_128x64_s8 (low-VGPR, v_perm_b32 unpack, ZERO LUT LDS, exact s8+r+exp2_lut)
//   - P2PERM_128x64_db (same + register prefetch uint4 weight)
//   - P2PERM_256x64_s8 (2 row-tiles/warp sharing Bsh loads)
//   - P2PERM_128x128_s8 (4 row-warps x 2 tok-warps, 2x weight reuse!)
//   - P2PERM_128x64_tt8 (1 row-tile x 8 tok-tiles = 128 tokens/block!)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>

using vi2i = int __attribute__((ext_vector_type(2)));
using vi8i = int __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__constant__ float c_exp2_lut[256];

__device__ __forceinline__ int gain50_of(int idx) {
  return idx == 0 ? 31 : idx == 1 ? 43 : idx == 2 ? 56 : 74;
}

__device__ __forceinline__ uint32_t pal_of_g(uint32_t gi) {
  uint32_t g50 = __builtin_amdgcn_perm(0u, 0x4A382B1Fu, gi);
  return (g50 << 16) | ((256u - g50) & 0xFFu);
}

__device__ __forceinline__ vi2i unpack_p2_u(uint32_t w, int shift, uint32_t pal) {
  uint32_t s0 = (w >> shift) & 0x03030303u;
  uint32_t s1 = (w >> (shift + 2)) & 0x03030303u;
  return (vi2i){(int)__builtin_amdgcn_perm(0u, pal, s0),
                (int)__builtin_amdgcn_perm(0u, pal, s1)};
}

// =========================================================================
// Repack helpers from synthetic q2 [rows, K/4] + g [rows, K/64]
// =========================================================================
__global__ void repack_p16_k(const uint8_t* q2, const uint8_t* g, uint8_t* P16, int rows, int K) {
  int nseg = K >> 7;
  int seg = blockIdx.x % nseg;
  int brow = blockIdx.x / nseg;
  int tid = threadIdx.x;
  int lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int row = brow * 128 + warp * 16 + c;
  if (row >= rows) return;
  uint8_t* dst = P16 + ((int64_t)blockIdx.x * 256 + tid) * 16;
  int gcols = K >> 6;
  #pragma unroll
  for (int u = 0; u < 8; u++) {
    int64_t idx = (int64_t)row * K + seg * 128 + u * 16 + h * 8;
    uint32_t chunk = *(const uint16_t*)(q2 + (idx >> 2));
    int c0=(chunk>>0)&3, c1=(chunk>>2)&3, c2=(chunk>>4)&3, c3=(chunk>>6)&3;
    int c4=(chunk>>8)&3, c5=(chunk>>10)&3, c6=(chunk>>12)&3, c7=(chunk>>14)&3;
    int a = c0 + 3*c1 + 9*c2 + 27*c3;
    int b = c4 + 3*c5 + 9*c6 + 27*c7;
    int gi = (g[(int64_t)row * gcols + seg * 2 + (u >> 2)] >> ((u & 3) * 2)) & 3;
    *(uint16_t*)(dst + 2*u) = (uint16_t)(a | (gi << 7) | (b << 9));
  }
}

__global__ void repack_p2perm_k(const uint8_t* q2, const uint8_t* g,
                                uint8_t* P2, uint16_t* g16_out,
                                const uint8_t* s8_in, uint8_t* s8_out,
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
    int64_t idx0 = (int64_t)row * K + seg * 128 + u0 * 16 + h * 8;
    int64_t idx1 = (int64_t)row * K + seg * 128 + u1 * 16 + h * 8;
    uint32_t ch0 = *(const uint16_t*)(q2 + (idx0 >> 2));
    uint32_t ch1 = *(const uint16_t*)(q2 + (idx1 >> 2));
    uint32_t w = 0;
    #pragma unroll
    for (int b = 0; b < 4; b++) {
      uint32_t t0 = (ch0 >> (2 * b)) & 3u;
      uint32_t t1 = (ch0 >> (2 * (b + 4))) & 3u;
      uint32_t t2 = (ch1 >> (2 * b)) & 3u;
      uint32_t t3 = (ch1 >> (2 * (b + 4))) & 3u;
      uint32_t byte = t0 | (t1 << 2) | (t2 << 4) | (t3 << 6);
      w |= (byte << (8 * b));
    }
    dst[m] = w;
    uint32_t gi0 = (g[(int64_t)row * gcols + seg * 2 + (u0 >> 2)] >> ((u0 & 3) * 2)) & 3u;
    uint32_t gi1 = (g[(int64_t)row * gcols + seg * 2 + (u1 >> 2)] >> ((u1 & 3) * 2)) & 3u;
    gpack |= (gi0 << (2 * u0)) | (gi1 << (2 * u1));
  }
  if (h == 0) {
    int64_t meta_idx = ((int64_t)brow * nseg + seg) * 128 + rowloc;
    g16_out[meta_idx] = (uint16_t)gpack;
    s8_out[meta_idx] = s8_in[(int64_t)row * nseg + seg];
  }
}

// =========================================================================
// Baseline: P16 g7pipe_p16 (exact FP32 scales)
// =========================================================================
__device__ __forceinline__ void build_lut01(uint32_t* lut0, uint32_t* lut1) {
  int tid0 = threadIdx.x;
  if (tid0 < 256) {
    #pragma unroll
    for (int half = 0; half < 2; half++) {
      int idx = tid0 + half * 256;
      { int g=idx>>7, a=idx&127, g50=gain50_of(g); uint32_t p=0;
        #pragma unroll
        for (int j=0;j<4;j++){int d=(a/(j==0?1:j==1?3:j==2?9:27))%3; p|=((uint32_t)(uint8_t)((d-1)*g50))<<(8*j);}
        lut0[idx]=p; }
      { int g=idx&3, b=idx>>2, g50=gain50_of(g); uint32_t p=0;
        #pragma unroll
        for (int j=0;j<4;j++){int d=(b/(j==0?1:j==1?3:j==2?9:27))%3; p|=((uint32_t)(uint8_t)((d-1)*g50))<<(8*j);}
        lut1[idx]=p; }
    }
  }
}

__global__ void gemm_p16_base(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
                              const uint8_t* __restrict__ q, const float* __restrict__ s,
                              float* __restrict__ y, int T, int rows, int K) {
  __shared__ uint32_t lut0[512], lut1[512];
  __shared__ int8_t Bsh[64 * 136];
  __shared__ float assh[64];
  build_lut01(lut0, lut1);
  __syncthreads();
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4;
  int GY = (T + 63) >> 6, GX = (rows + 127) >> 7;
  int im = blockIdx.x / GY, in = blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr, rowBlock = (im / 8) * 8 + (loc % gr);
  int row = rowBlock * 128 + (tid >> 5) * 16 + c;
  int tok0 = tokBlock * 64;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float8 accf[4];
  #pragma unroll
  for (int t=0;t<4;t++) accf[t] = {};
  uint32_t bc[8]={}, bn[8]={};
  vi2i Ac[8], An[8];
  if (rowok) {
    uint4 c4 = *(const uint4*)(q + (((int64_t)rowBlock * nb128) * 256 + tid) * 16);
    const uint32_t* cw = (const uint32_t*)&c4;
    #pragma unroll
    for (int u=0;u<8;u++) bc[u] = (cw[u>>1] >> ((u&1)*16)) & 0xFFFFu;
  }
  #pragma unroll
  for (int u=0;u<8;u++) Ac[u] = {(int)lut0[bc[u]&511u], (int)lut1[bc[u]>>7]};
  for (int kb=0; kb<K; kb+=128) {
    if (kb+128<K && rowok) {
      uint4 c4 = *(const uint4*)(q + (((int64_t)rowBlock * nb128 + (kb>>7) + 1) * 256 + tid) * 16);
      const uint32_t* cw = (const uint32_t*)&c4;
      #pragma unroll
      for (int u=0;u<8;u++) bn[u] = (cw[u>>1] >> ((u&1)*16)) & 0xFFFFu;
    }
    if (tid < 64) { int gt=tok0+tid; assh[tid] = (gt<T) ? ascales[(kb>>7)*T+gt] : 0.f; }
    #pragma unroll
    for (int it=0;it<2;it++) {
      int idx=tid+it*256, tok=idx>>3, kk=(idx&7)*16, gt=tok0+tok;
      uint4 v={0,0,0,0};
      if (gt<T) v = *(const uint4*)(qa + (int64_t)gt*K + kb + kk);
      *(uint4*)&Bsh[tok*136+kk] = v;
    }
    __syncthreads();
    if (kb+128<K) {
      #pragma unroll
      for (int u=0;u<8;u++) An[u] = {(int)lut0[bn[u]&511u], (int)lut1[bn[u]>>7]};
    }
    float wsc = rowok ? s[(int64_t)row*nb128+(kb>>7)] : 0.f;
    vi8i acci[4];
    #pragma unroll
    for (int t=0;t<4;t++) acci[t] = {};
    #pragma unroll
    for (int u=0;u<8;u++) {
      int kp = u*16 + h*8;
      #pragma unroll
      for (int t=0;t<4;t++) {
        vi2i B = *(const vi2i*)&Bsh[(t*16+c)*136+kp];
        acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, Ac[u], acci[t], false);
      }
    }
    #pragma unroll
    for (int t=0;t<4;t++) {
      float4 cv0=*(const float4*)&assh[t*16+h*8], cv1=*(const float4*)&assh[t*16+h*8+4];
      accf[t][0]+=acci[t][0]*(cv0.x*wsc); accf[t][1]+=acci[t][1]*(cv0.y*wsc);
      accf[t][2]+=acci[t][2]*(cv0.z*wsc); accf[t][3]+=acci[t][3]*(cv0.w*wsc);
      accf[t][4]+=acci[t][4]*(cv1.x*wsc); accf[t][5]+=acci[t][5]*(cv1.y*wsc);
      accf[t][6]+=acci[t][6]*(cv1.z*wsc); accf[t][7]+=acci[t][7]*(cv1.w*wsc);
    }
    __syncthreads();
    #pragma unroll
    for (int u=0;u<8;u++) Ac[u] = An[u];
  }
  if (rowok) {
    #pragma unroll
    for (int t=0;t<4;t++)
      #pragma unroll
      for (int i=0;i<8;i++) {
        int tok = tok0 + t*16 + h*8 + i;
        if (tok < T) y[(int64_t)tok*rows + row] = accf[t][i];
      }
  }
}

// =========================================================================
// Variant 1: P2PERM 128x64 (low VGPR, ZERO LUT LDS, exact s8+r+exp2_lut)
// =========================================================================
template <int SUBT, int OCC = 2>
__global__ void __launch_bounds__(256, OCC)
gemm_p2perm_t(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
              const uint8_t* __restrict__ P2, const uint16_t* __restrict__ g16,
              const uint8_t* __restrict__ s8, const float* __restrict__ rrow,
              float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[SUBT * 16 * 136];
  __shared__ float assh[SUBT * 16];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int GY = (T + SUBT*16 - 1) / (SUBT*16), GX = (rows + 127) >> 7;
  int im = blockIdx.x / GY, in = blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr, rowBlock = (im / 8) * 8 + (loc % gr);
  int rowloc = warp * 16 + c;
  int row = rowBlock * 128 + rowloc;
  int tok0 = tokBlock * SUBT * 16;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float rval = rowok ? rrow[row] : 0.f;

  float8 accf[SUBT];
  #pragma unroll
  for (int t = 0; t < SUBT; t++) accf[t] = {};

  uint4 w_cur = {0, 0, 0, 0};
  uint32_t g_cur = 0;
  uint8_t s_cur = 0;
  if (rowok) {
    w_cur = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128) * 256 + tid) * 16);
    int64_t mi = ((int64_t)rowBlock * nb128) * 128 + rowloc;
    g_cur = g16[mi];
    s_cur = s8[mi];
  }

  for (int seg = 0; seg < nb128; seg++) {
    int kb = seg * 128;
    if (tid < SUBT * 16) {
      int gt = tok0 + tid;
      assh[tid] = (gt < T) ? ascales[seg * T + gt] : 0.f;
    }
    #pragma unroll
    for (int it = 0; it < SUBT / 2; it++) {
      int idx = tid + it * 256;
      int tok = idx >> 3;
      int kk = (idx & 7) * 16;
      int gt = tok0 + tok;
      uint4 v = {0, 0, 0, 0};
      if (gt < T) v = *(const uint4*)(qa + (int64_t)gt * K + kb + kk);
      *(uint4*)&Bsh[tok * 136 + kk] = v;
    }
    __syncthreads();

    uint4 w_nxt = {0, 0, 0, 0};
    uint32_t g_nxt = 0;
    uint8_t s_nxt = 0;
    if (seg + 1 < nb128 && rowok) {
      w_nxt = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128 + seg + 1) * 256 + tid) * 16);
      int64_t mi = ((int64_t)rowBlock * nb128 + seg + 1) * 128 + rowloc;
      g_nxt = g16[mi];
      s_nxt = s8[mi];
    }

    float wsc = rowok ? (c_exp2_lut[s_cur] * rval) : 0.f;
    vi8i acci[SUBT];
    #pragma unroll
    for (int t = 0; t < SUBT; t++) acci[t] = {};

    uint32_t cw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        uint32_t pal = pal_of_g((g_cur >> (2 * u)) & 3u);
        vi2i A = unpack_p2_u(cw[m], sub * 4, pal);
        int kp = u * 16 + h * 8;
        #pragma unroll
        for (int t = 0; t < SUBT; t++) {
          vi2i B = *(const vi2i*)&Bsh[(t * 16 + c) * 136 + kp];
          acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < SUBT; t++) {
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
    w_cur = w_nxt;
    g_cur = g_nxt;
    s_cur = s_nxt;
  }
  if (rowok) {
    #pragma unroll
    for (int t = 0; t < SUBT; t++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[(int64_t)tok * rows + row] = accf[t][i];
      }
    }
  }
}

// Variant 2: P2PERM 128x64 with DOUBLE-BUFFERED Bsh (1 sync per segment!)
__global__ void __launch_bounds__(256, 2)
gemm_p2perm_db(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
               const uint8_t* __restrict__ P2, const uint16_t* __restrict__ g16,
               const uint8_t* __restrict__ s8, const float* __restrict__ rrow,
               float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[2][64 * 136];
  __shared__ float assh[2][64];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int GY = (T + 63) >> 6, GX = (rows + 127) >> 7;
  int im = blockIdx.x / GY, in = blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr, rowBlock = (im / 8) * 8 + (loc % gr);
  int rowloc = warp * 16 + c;
  int row = rowBlock * 128 + rowloc;
  int tok0 = tokBlock * 64;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float rval = rowok ? rrow[row] : 0.f;

  auto load_b = [&](int seg, int buf) {
    int kb = seg * 128;
    if (tid < 64) { int gt = tok0 + tid; assh[buf][tid] = (gt < T) ? ascales[seg * T + gt] : 0.f; }
    #pragma unroll
    for (int it = 0; it < 2; it++) {
      int idx = tid + it * 256, tok = idx >> 3, kk = (idx & 7) * 16, gt = tok0 + tok;
      uint4 v = {0, 0, 0, 0};
      if (gt < T) v = *(const uint4*)(qa + (int64_t)gt * K + kb + kk);
      *(uint4*)&Bsh[buf][tok * 136 + kk] = v;
    }
  };

  float8 accf[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) accf[t] = {};
  uint4 w_cur = {0, 0, 0, 0}; uint32_t g_cur = 0; uint8_t s_cur = 0;
  if (rowok) {
    w_cur = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128) * 256 + tid) * 16);
    int64_t mi = ((int64_t)rowBlock * nb128) * 128 + rowloc;
    g_cur = g16[mi]; s_cur = s8[mi];
  }
  load_b(0, 0);
  __syncthreads();

  for (int seg = 0; seg < nb128; seg++) {
    int buf = seg & 1;
    int nbuf = buf ^ 1;
    uint4 w_nxt = {0, 0, 0, 0}; uint32_t g_nxt = 0; uint8_t s_nxt = 0;
    if (seg + 1 < nb128) {
      load_b(seg + 1, nbuf);
      if (rowok) {
        w_nxt = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128 + seg + 1) * 256 + tid) * 16);
        int64_t mi = ((int64_t)rowBlock * nb128 + seg + 1) * 128 + rowloc;
        g_nxt = g16[mi]; s_nxt = s8[mi];
      }
    }
    float wsc = rowok ? (c_exp2_lut[s_cur] * rval) : 0.f;
    vi8i acci[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acci[t] = {};
    uint32_t cw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        uint32_t pal = pal_of_g((g_cur >> (2 * u)) & 3u);
        vi2i A = unpack_p2_u(cw[m], sub * 4, pal);
        int kp = u * 16 + h * 8;
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          vi2i B = *(const vi2i*)&Bsh[buf][(t * 16 + c) * 136 + kp];
          acci[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, acci[t], false);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      float4 cv0 = *(const float4*)&assh[buf][t * 16 + h * 8];
      float4 cv1 = *(const float4*)&assh[buf][t * 16 + h * 8 + 4];
      accf[t][0] += (float)acci[t][0] * (cv0.x * wsc); accf[t][1] += (float)acci[t][1] * (cv0.y * wsc);
      accf[t][2] += (float)acci[t][2] * (cv0.z * wsc); accf[t][3] += (float)acci[t][3] * (cv0.w * wsc);
      accf[t][4] += (float)acci[t][4] * (cv1.x * wsc); accf[t][5] += (float)acci[t][5] * (cv1.y * wsc);
      accf[t][6] += (float)acci[t][6] * (cv1.z * wsc); accf[t][7] += (float)acci[t][7] * (cv1.w * wsc);
    }
    __syncthreads();
    w_cur = w_nxt; g_cur = g_nxt; s_cur = s_nxt;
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

// Variant 3: P2PERM 256x64 (2 row-blocks per CTA -> 2x Bsh reuse across rows!)
__global__ void __launch_bounds__(256, 1)
gemm_p2perm_256x64(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
                   const uint8_t* __restrict__ P2, const uint16_t* __restrict__ g16,
                   const uint8_t* __restrict__ s8, const float* __restrict__ rrow,
                   float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[64 * 136];
  __shared__ float assh[64];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int GY = (T + 63) >> 6;
  int rb0 = (int)blockIdx.x * 2;
  int rb1 = rb0 + 1;
  int tokBlock = (int)blockIdx.y;
  int rowloc = warp * 16 + c;
  int row0 = rb0 * 128 + rowloc;
  int row1 = rb1 * 128 + rowloc;
  int tok0 = tokBlock * 64;
  bool ok0 = row0 < rows, ok1 = row1 < rows;
  int nb128 = K >> 7;
  float r0 = ok0 ? rrow[row0] : 0.f, r1 = ok1 ? rrow[row1] : 0.f;
  float8 accf0[4], accf1[4];
  #pragma unroll
  for (int t=0;t<4;t++) { accf0[t]={}; accf1[t]={}; }
  for (int seg=0; seg<nb128; seg++) {
    int kb = seg * 128;
    if (tid < 64) { int gt=tok0+tid; assh[tid]=(gt<T)?ascales[seg*T+gt]:0.f; }
    #pragma unroll
    for (int it=0;it<2;it++) {
      int idx=tid+it*256, tok=idx>>3, kk=(idx&7)*16, gt=tok0+tok;
      uint4 v={0,0,0,0};
      if (gt<T) v = *(const uint4*)(qa + (int64_t)gt*K + kb + kk);
      *(uint4*)&Bsh[tok*136+kk] = v;
    }
    __syncthreads();
    uint4 w0 = ok0 ? *(const uint4*)(P2 + (((int64_t)rb0*nb128+seg)*256+tid)*16) : (uint4){0,0,0,0};
    uint4 w1 = ok1 ? *(const uint4*)(P2 + (((int64_t)rb1*nb128+seg)*256+tid)*16) : (uint4){0,0,0,0};
    int64_t mi0 = ((int64_t)rb0*nb128+seg)*128+rowloc;
    int64_t mi1 = ((int64_t)rb1*nb128+seg)*128+rowloc;
    uint32_t g0 = ok0 ? g16[mi0] : 0, g1 = ok1 ? g16[mi1] : 0;
    float wsc0 = ok0 ? (c_exp2_lut[s8[mi0]]*r0) : 0.f;
    float wsc1 = ok1 ? (c_exp2_lut[s8[mi1]]*r1) : 0.f;
    vi8i ai0[4], ai1[4];
    #pragma unroll
    for (int t=0;t<4;t++) { ai0[t]={}; ai1[t]={}; }
    uint32_t cw0[4]={w0.x,w0.y,w0.z,w0.w}, cw1[4]={w1.x,w1.y,w1.z,w1.w};
    #pragma unroll
    for (int m=0;m<4;m++) {
      #pragma unroll
      for (int sub=0;sub<2;sub++) {
        int u=m*2+sub, kp=u*16+h*8;
        vi2i A0 = unpack_p2_u(cw0[m], sub*4, pal_of_g((g0>>(2*u))&3u));
        vi2i A1 = unpack_p2_u(cw1[m], sub*4, pal_of_g((g1>>(2*u))&3u));
        #pragma unroll
        for (int t=0;t<4;t++) {
          vi2i B = *(const vi2i*)&Bsh[(t*16+c)*136+kp];
          ai0[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A0, ai0[t], false);
          ai1[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A1, ai1[t], false);
        }
      }
    }
    #pragma unroll
    for (int t=0;t<4;t++) {
      float4 cv0=*(const float4*)&assh[t*16+h*8], cv1=*(const float4*)&assh[t*16+h*8+4];
      accf0[t][0]+=ai0[t][0]*(cv0.x*wsc0); accf0[t][1]+=ai0[t][1]*(cv0.y*wsc0);
      accf0[t][2]+=ai0[t][2]*(cv0.z*wsc0); accf0[t][3]+=ai0[t][3]*(cv0.w*wsc0);
      accf0[t][4]+=ai0[t][4]*(cv1.x*wsc0); accf0[t][5]+=ai0[t][5]*(cv1.y*wsc0);
      accf0[t][6]+=ai0[t][6]*(cv1.z*wsc0); accf0[t][7]+=ai0[t][7]*(cv1.w*wsc0);
      accf1[t][0]+=ai1[t][0]*(cv0.x*wsc1); accf1[t][1]+=ai1[t][1]*(cv0.y*wsc1);
      accf1[t][2]+=ai1[t][2]*(cv0.z*wsc1); accf1[t][3]+=ai1[t][3]*(cv0.w*wsc1);
      accf1[t][4]+=ai1[t][4]*(cv1.x*wsc1); accf1[t][5]+=ai1[t][5]*(cv1.y*wsc1);
      accf1[t][6]+=ai1[t][6]*(cv1.z*wsc1); accf1[t][7]+=ai1[t][7]*(cv1.w*wsc1);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int t=0;t<4;t++)
    #pragma unroll
    for (int i=0;i<8;i++) {
      int tok = tok0+t*16+h*8+i;
      if (tok<T) {
        if (ok0) y[(int64_t)tok*rows+row0] = accf0[t][i];
        if (ok1) y[(int64_t)tok*rows+row1] = accf1[t][i];
      }
    }
}

struct Shape { const char* name; int rows; int K; int count; };

int main() {
  std::vector<float> hlut(256);
  for (int i = 0; i < 256; i++) hlut[i] = std::exp2((i - 128.0f) / 24.0f);
  CK(hipMemcpyToSymbol(c_exp2_lut, hlut.data(), 256 * 4));

  Shape shapes[4] = {
    {"q/g (4096x6656)",   4096,  6656, 2},
    {"o   (6656x4096)",   6656,  4096, 1},
    {"g/u (19968x6656)", 19968,  6656, 2},
    {"dn  (6656x19968)",  6656, 19968, 1},
  };
  int T = 256;
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

  double tot_base = 0, tot_p2_o2 = 0, tot_p2_o1 = 0, tot_db = 0, tot_256 = 0, tot_tt8 = 0;
  for (auto& sh : shapes) {
    int rows = sh.rows, K = sh.K, nseg = K / 128, nblock = (rows + 127) / 128;
    size_t n_q2 = (size_t)rows * K / 4;
    size_t n_g = (size_t)rows * K / 64;
    std::vector<uint8_t> hq2(n_q2), hg(n_g), hs8((size_t)rows * nseg);
    std::vector<float> hr(rows), hsf32((size_t)rows * nseg);
    for (size_t i=0;i<n_q2;i++) hq2[i] = (uint8_t)(((i*3)%3) | (((i*5+1)%3)<<2) | (((i*7+2)%3)<<4) | (((i*11)%3)<<6));
    for (size_t i=0;i<n_g;i++) hg[i] = (uint8_t)((i*73)&0xFF);
    for (int r=0;r<rows;r++) { hr[r] = 0.02f + 0.001f*(r%17); for (int c=0;c<nseg;c++) { uint8_t v = 110 + (r+c)%35; hs8[(size_t)r*nseg+c]=v; hsf32[(size_t)r*nseg+c]=hlut[v]*hr[r]; } }
    std::vector<int8_t> hqa((size_t)T*K);
    std::vector<float> hasc((size_t)nseg*T);
    for (size_t i=0;i<hqa.size();i++) hqa[i] = (int8_t)((int)(i*37%255)-127);
    for (size_t i=0;i<hasc.size();i++) hasc[i] = 0.001f * (1 + (i%11));

    uint8_t *dq2, *dg, *dP16, *dP2, *ds8_in, *ds8_out; uint16_t* dg16;
    float *dr, *dsf32, *dasc, *dy_ref, *dy; int8_t* dqa;
    size_t pbytes = (size_t)nblock * nseg * 256 * 16;
    CK(hipMalloc(&dq2, n_q2)); CK(hipMalloc(&dg, n_g));
    CK(hipMalloc(&dP16, pbytes)); CK(hipMalloc(&dP2, pbytes));
    CK(hipMalloc(&dg16, (size_t)nblock*nseg*128*2));
    CK(hipMalloc(&ds8_in, hs8.size())); CK(hipMalloc(&ds8_out, (size_t)nblock*nseg*128));
    CK(hipMalloc(&dr, rows*4)); CK(hipMalloc(&dsf32, hsf32.size()*4));
    CK(hipMalloc(&dqa, hqa.size())); CK(hipMalloc(&dasc, hasc.size()*4));
    CK(hipMalloc(&dy_ref, (size_t)T*rows*4)); CK(hipMalloc(&dy, (size_t)T*rows*4));
    CK(hipMemcpy(dq2, hq2.data(), n_q2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dg, hg.data(), n_g, hipMemcpyHostToDevice));
    CK(hipMemcpy(ds8_in, hs8.data(), hs8.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dr, hr.data(), rows*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dsf32, hsf32.data(), hsf32.size()*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dqa, hqa.data(), hqa.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(dasc, hasc.data(), hasc.size()*4, hipMemcpyHostToDevice));

    repack_p16_k<<<nblock*nseg, 256>>>(dq2, dg, dP16, rows, K);
    repack_p2perm_k<<<nblock*nseg, 256>>>(dq2, dg, dP2, dg16, ds8_in, ds8_out, rows, K);
    CK(hipDeviceSynchronize());

    int gx = (rows + 127) / 128, gy4 = (T + 63) / 64, gy8 = (T + 127) / 128;
    std::vector<float> href((size_t)T*rows), hout((size_t)T*rows);
    gemm_p16_base<<<gx*gy4, 256>>>(dqa, dasc, dP16, dsf32, dy_ref, T, rows, K);
    CK(hipMemcpy(href.data(), dy_ref, href.size()*4, hipMemcpyDeviceToHost));

    auto bench = [&](const char* tag, auto fn) -> double {
      fn(); CK(hipMemcpy(hout.data(), dy, hout.size()*4, hipMemcpyDeviceToHost));
      double md = 0; for (size_t i=0;i<href.size();i++) md = fmax(md, fabs(href[i]-hout[i]));
      if (md > 1e-4) { std::printf("  MISMATCH %s %s maxdiff=%.3e\n", sh.name, tag, md); std::exit(2); }
      int reps = 16;
      fn(); CK(hipDeviceSynchronize());
      CK(hipEventRecord(e0)); for (int r=0;r<reps;r++) fn(); CK(hipEventRecord(e1));
      CK(hipEventSynchronize(e1)); float ms=0; CK(hipEventElapsedTime(&ms, e0, e1));
      return ms / reps;
    };

    double mb = bench("p16", [&](){ gemm_p16_base<<<gx*gy4, 256>>>(dqa, dasc, dP16, dsf32, dy, T, rows, K); });
    double m2 = bench("p2_o2", [&](){ gemm_p2perm_t<4,2><<<gx*gy4, 256>>>(dqa, dasc, dP2, dg16, ds8_out, dr, dy, T, rows, K); });
    double m1 = bench("p2_o1", [&](){ gemm_p2perm_t<4,1><<<gx*gy4, 256>>>(dqa, dasc, dP2, dg16, ds8_out, dr, dy, T, rows, K); });
    double mdb= bench("p2_db", [&](){ gemm_p2perm_db<<<gx*gy4, 256>>>(dqa, dasc, dP2, dg16, ds8_out, dr, dy, T, rows, K); });
    double m25= bench("p2_256", [&](){ gemm_p2perm_256x64<<<dim3((gx+1)/2, gy4), 256>>>(dqa, dasc, dP2, dg16, ds8_out, dr, dy, T, rows, K); });
    double m8 = bench("p2_tt8", [&](){ gemm_p2perm_t<8,1><<<gx*gy8, 256>>>(dqa, dasc, dP2, dg16, ds8_out, dr, dy, T, rows, K); });
    double tops = (2.0 * T * rows * K) / 1e9;
    std::printf("%-17s | base %.3f (%.0f) | o2 %.3f (%.0f, %.2fx) | o1 %.3f (%.2fx) | db %.3f (%.2fx) | 256 %.3f (%.2fx) | tt8 %.3f (%.2fx)\n",
                sh.name, mb, tops/mb, m2, tops/m2, mb/m2, m1, mb/m1, mdb, mb/mdb, m25, mb/m25, m8, mb/m8);
    tot_base += mb * sh.count; tot_p2_o2 += m2 * sh.count; tot_p2_o1 += m1 * sh.count;
    tot_db += mdb * sh.count; tot_256 += m25 * sh.count; tot_tt8 += m8 * sh.count;
    hipFree(dq2); hipFree(dg); hipFree(dP16); hipFree(dP2); hipFree(dg16);
    hipFree(ds8_in); hipFree(ds8_out); hipFree(dr); hipFree(dsf32); hipFree(dqa); hipFree(dasc);
    hipFree(dy_ref); hipFree(dy);
  }
  double model_ms = 52.0;
  std::printf("52-LAYER EST (ms) | base %.1f | p2_o2 %.1f (%.2fx) | p2_o1 %.1f (%.2fx) | db %.1f (%.2fx) | 256 %.1f (%.2fx) | tt8 %.1f (%.2fx)\n",
              tot_base*model_ms, tot_p2_o2*model_ms, tot_base/tot_p2_o2,
              tot_p2_o1*model_ms, tot_base/tot_p2_o1, tot_db*model_ms, tot_base/tot_db,
              tot_256*model_ms, tot_base/tot_256, tot_tt8*model_ms, tot_base/tot_tt8);
  return 0;
}
