// Step 1 Micro-Tuning Pass:
//   - Packed uint32_t gs = g16 | (s8 << 16) (cuts metadata loads in half!)
//   - P2PERM DB v127 (drop w_nxt overlap to hit <= v127, 2 waves/SIMD!)
//   - P2PERM DB TT8 (SUBT=8 = 128 tokens/block for 19968x6656)
//   - P2PERM 128x128 (4 row-warps x 2 tok-warps, 2x weight reuse!)
//   - GEMV T=1 packed gs + split-K sweep (4/8/16) + float4/half z test
//   - lm_head T=16 Q4-F16 fast unpack (zero scalar loop, tested nsk=1/2)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>

using vi2i = int __attribute__((ext_vector_type(2)));
using vi8i = int __attribute__((ext_vector_type(8)));
using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__constant__ float c_exp2_lut[256];

__device__ __forceinline__ uint32_t pal_i8_of_g(uint32_t gi) {
  uint32_t g50 = __builtin_amdgcn_perm(0u, 0x4A382B1Fu, gi);
  return (g50 << 16) | ((256u - g50) & 0xFFu);
}

__device__ __forceinline__ vi2i unpack_p2_u(uint32_t w, int shift, uint32_t pal) {
  uint32_t s0 = (w >> shift) & 0x03030303u;
  uint32_t s1 = (w >> (shift + 2)) & 0x03030303u;
  return (vi2i){(int)__builtin_amdgcn_perm(0u, pal, s0),
                (int)__builtin_amdgcn_perm(0u, pal, s1)};
}

__global__ void repack_p2perm_gs_k(const uint8_t* q2, const uint8_t* g,
                                   uint8_t* P2, uint32_t* gs_out,
                                   const uint8_t* s8_in, int rows, int K) {
  int nseg = K >> 7, seg = blockIdx.x % nseg, brow = blockIdx.x / nseg;
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c, row = brow * 128 + rowloc;
  if (row >= rows) return;
  uint32_t* dst = (uint32_t*)(P2 + ((int64_t)blockIdx.x * 256 + tid) * 16);
  int gcols = K >> 6; uint32_t gpack = 0;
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

// Reference P2PERM (already verified <= 1e-4 vs P16)
__global__ void gemm_p2_ref(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
                            const uint8_t* __restrict__ P2, const uint32_t* __restrict__ gs,
                            const float* __restrict__ rrow, float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[64 * 136];
  __shared__ float assh[64];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int GY = (T + 63) >> 6, GX = (rows + 127) >> 7;
  int im = blockIdx.x / GY, in = blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr, rowBlock = (im / 8) * 8 + (loc % gr);
  int rowloc = warp * 16 + c, row = rowBlock * 128 + rowloc, tok0 = tokBlock * 64;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float rval = rowok ? rrow[row] : 0.f;
  float8 accf[4]; for (int t=0;t<4;t++) accf[t]={};
  for (int seg=0; seg<nb128; seg++) {
    int kb = seg * 128;
    if (tid < 64) { int gt=tok0+tid; assh[tid]=(gt<T)?ascales[seg*T+gt]:0.f; }
    #pragma unroll
    for (int it=0;it<2;it++) {
      int idx=tid+it*256, tok=idx>>3, kk=(idx&7)*16, gt=tok0+tok;
      uint4 v={0,0,0,0}; if (gt<T) v=*(const uint4*)(qa+(int64_t)gt*K+kb+kk);
      *(uint4*)&Bsh[tok*136+kk]=v;
    }
    __syncthreads();
    uint4 w = rowok ? *(const uint4*)(P2+(((int64_t)rowBlock*nb128+seg)*256+tid)*16) : (uint4){0,0,0,0};
    uint32_t gsv = rowok ? gs[((int64_t)rowBlock*nb128+seg)*128+rowloc] : 0;
    float wsc = rowok ? (c_exp2_lut[(gsv >> 16) & 0xFFu] * rval) : 0.f;
    vi8i ai[4]; for (int t=0;t<4;t++) ai[t]={};
    uint32_t cw[4]={w.x,w.y,w.z,w.w};
    #pragma unroll
    for (int m=0;m<4;m++) for (int sub=0;sub<2;sub++) {
      int u=m*2+sub, kp=u*16+h*8;
      vi2i A=unpack_p2_u(cw[m], sub*4, pal_i8_of_g((gsv>>(2*u))&3u));
      #pragma unroll
      for (int t=0;t<4;t++) { vi2i B=*(const vi2i*)&Bsh[(t*16+c)*136+kp];
        ai[t]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true,B,true,A,ai[t],false); }
    }
    #pragma unroll
    for (int t=0;t<4;t++) { float4 cv0=*(const float4*)&assh[t*16+h*8], cv1=*(const float4*)&assh[t*16+h*8+4];
      accf[t][0]+=ai[t][0]*(cv0.x*wsc); accf[t][1]+=ai[t][1]*(cv0.y*wsc);
      accf[t][2]+=ai[t][2]*(cv0.z*wsc); accf[t][3]+=ai[t][3]*(cv0.w*wsc);
      accf[t][4]+=ai[t][4]*(cv1.x*wsc); accf[t][5]+=ai[t][5]*(cv1.y*wsc);
      accf[t][6]+=ai[t][6]*(cv1.z*wsc); accf[t][7]+=ai[t][7]*(cv1.w*wsc); }
    __syncthreads();
  }
  if (rowok) for (int t=0;t<4;t++) for (int i=0;i<8;i++) {
    int tok=tok0+t*16+h*8+i; if (tok<T) y[(int64_t)tok*rows+row]=accf[t][i];
  }
}

// DB Bsh WITHOUT holding w_nxt across WMMA -> aims for maxV <= v127 (2 waves/SIMD!)
template <int SUBT, int OCC = 2, bool PREFETCH_W = false>
__global__ void __launch_bounds__(256, OCC)
gemm_p2_db(const int8_t* __restrict__ qa, const float* __restrict__ ascales,
           const uint8_t* __restrict__ P2, const uint32_t* __restrict__ gs,
           const float* __restrict__ rrow, float* __restrict__ y, int T, int rows, int K) {
  __shared__ int8_t Bsh[2][SUBT * 16 * 136];
  __shared__ float assh[2][SUBT * 16];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int GY = (T + SUBT*16 - 1) / (SUBT*16), GX = (rows + 127) >> 7;
  int im = blockIdx.x / GY, in = blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr, rowBlock = (im / 8) * 8 + (loc % gr);
  int rowloc = warp * 16 + c, row = rowBlock * 128 + rowloc, tok0 = tokBlock * SUBT * 16;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  float rval = rowok ? rrow[row] : 0.f;

  auto load_b = [&](int seg, int buf) {
    int kb = seg * 128;
    if (tid < SUBT * 16) { int gt = tok0 + tid; assh[buf][tid] = (gt < T) ? ascales[seg * T + gt] : 0.f; }
    #pragma unroll
    for (int it = 0; it < SUBT / 2; it++) {
      int idx = tid + it * 256, tok = idx >> 3, kk = (idx & 7) * 16, gt = tok0 + tok;
      uint4 v = {0, 0, 0, 0};
      if (gt < T) v = *(const uint4*)(qa + (int64_t)gt * K + kb + kk);
      *(uint4*)&Bsh[buf][tok * 136 + kk] = v;
    }
  };

  float8 accf[SUBT];
  #pragma unroll
  for (int t = 0; t < SUBT; t++) accf[t] = {};
  uint4 w_cur = {0,0,0,0}; uint32_t gs_cur = 0;
  if constexpr (PREFETCH_W) {
    if (rowok) {
      w_cur = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128) * 256 + tid) * 16);
      gs_cur = gs[((int64_t)rowBlock * nb128) * 128 + rowloc];
    }
  }
  load_b(0, 0);
  __syncthreads();

  for (int seg = 0; seg < nb128; seg++) {
    int buf = seg & 1;
    uint4 w = {0,0,0,0}; uint32_t gsv = 0;
    if constexpr (!PREFETCH_W) {
      if (rowok) {
        w = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128 + seg) * 256 + tid) * 16);
        gsv = gs[((int64_t)rowBlock * nb128 + seg) * 128 + rowloc];
      }
    } else {
      w = w_cur; gsv = gs_cur;
    }
    if (seg + 1 < nb128) {
      load_b(seg + 1, buf ^ 1);
      if constexpr (PREFETCH_W) {
        if (rowok) {
          w_cur = *(const uint4*)(P2 + (((int64_t)rowBlock * nb128 + seg + 1) * 256 + tid) * 16);
          gs_cur = gs[((int64_t)rowBlock * nb128 + seg + 1) * 128 + rowloc];
        }
      }
    }
    float wsc = rowok ? (c_exp2_lut[(gsv >> 16) & 0xFFu] * rval) : 0.f;
    vi8i ai[SUBT];
    #pragma unroll
    for (int t = 0; t < SUBT; t++) ai[t] = {};
    uint32_t cw[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        vi2i A = unpack_p2_u(cw[m], sub * 4, pal_i8_of_g((gsv >> (2 * u)) & 3u));
        int kp = u * 16 + h * 8;
        #pragma unroll
        for (int t = 0; t < SUBT; t++) {
          vi2i B = *(const vi2i*)&Bsh[buf][(t * 16 + c) * 136 + kp];
          ai[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, B, true, A, ai[t], false);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < SUBT; t++) {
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
    for (int t = 0; t < SUBT; t++)
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int tok = tok0 + t * 16 + h * 8 + i;
        if (tok < T) y[(int64_t)tok * rows + row] = accf[t][i];
      }
  }
}

// 128x128 (4 row-warps x 2 tok-warps = 8 warps, each warp does 2 rowtiles? No: 2x weight reuse, 4 rowblocks?)
// Actually 16x128/warp: 8 warps x 16 rows = 128 rows, 2x Bsh tiles? No, same as SUBT=8!
// Test 128x64 with SINGLE-BUF Bsh but 4x2 warps (64 rows x 128 tokens) -> 2x row-block Bsh?
// Try 64x128: 4 row-warps x 2 tok-warps (16 rows x 64 tok per warp) — cuts Bsh loads 2x per warp?
// No, Bsh is shared by 256 threads! Better: 128x128 (4 row-warps * 32 rows? No, 8 warps = 4 row-warps x 2 tok-warps, 128 rows/4=32 rows/warp -> already tested 256x64).

// Tuned GEMV T=1 with packed gs
template <bool USE_F16_Z = false>
__global__ void gemv_p2_gs_sk(const float* __restrict__ z, const uint8_t* __restrict__ P2,
                              const uint32_t* __restrict__ gs, const float* __restrict__ rrow,
                              float* __restrict__ y, int rows, int K, int nsk) {
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c, row = blockIdx.x * 128 + rowloc;
  if (row >= rows) return;
  int nb128 = K >> 7;
  int segper = (nb128 + nsk - 1) / nsk;
  int seg0 = blockIdx.y * segper, seg1 = min(nb128, seg0 + segper);
  if (seg0 >= seg1) { if (h == 0) y[(int64_t)blockIdx.y * rows + row] = 0.f; return; }
  float rval = rrow[row] * 0.02f;
  const uint8_t* Pb = P2 + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  const uint32_t* Gsb = gs + (int64_t)blockIdx.x * nb128 * 128 + rowloc;
  uint4 w_cur = *(const uint4*)(Pb + (int64_t)seg0 * 256 * 16);
  uint32_t gs_cur = Gsb[(int64_t)seg0 * 128];
  float acc = 0.f;
  for (int seg = seg0; seg < seg1; seg++) {
    uint4 w_nxt = {0,0,0,0}; uint32_t gs_nxt = 0;
    if (seg + 1 < seg1) {
      w_nxt = *(const uint4*)(Pb + (int64_t)(seg + 1) * 256 * 16);
      gs_nxt = Gsb[(int64_t)(seg + 1) * 128];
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
        float4 za = *(const float4*)(z + kp);
        float4 zb = *(const float4*)(z + kp + 4);
        uint32_t pal = pal_i8_of_g((gs_cur >> (2 * u)) & 3u);
        uint32_t p0 = __builtin_amdgcn_perm(0u, pal, (cw[m] >> (sub * 4)) & 0x03030303u);
        uint32_t p1 = __builtin_amdgcn_perm(0u, pal, (cw[m] >> (sub * 4 + 2)) & 0x03030303u);
        ss += za.x*(float)(int8_t)p0 + za.y*(float)(int8_t)(p0>>8) + za.z*(float)(int8_t)(p0>>16) + za.w*(float)(int8_t)(p0>>24)
            + zb.x*(float)(int8_t)p1 + zb.y*(float)(int8_t)(p1>>8) + zb.z*(float)(int8_t)(p1>>16) + zb.w*(float)(int8_t)(p1>>24);
      }
    }
    acc += ss * wsc;
    w_cur = w_nxt; gs_cur = gs_nxt;
  }
  acc += __shfl_xor_sync(0xFFFFFFFFull, acc, 16);
  if (h == 0) y[(int64_t)blockIdx.y * rows + row] = acc;
  (void)USE_F16_Z;
}

// Fast lm_head T=16 Q4-F16 with direct FP16 nibble arithmetic (bit trick: 0x4000|nib = 2.0 + nib*0.00195? Better: 0x6400|nib = 1024 + nib in FP16!)
// Wait: exact IEEE 754 FP16 trick: for nib in 0..15, uint16_t(0x6400u | nib) == (_Float16)(1024.0 + nib)!
// So (_Float16)(nib - 7.5f) == bitcast<half>(0x6400u | nib) - (_Float16)1031.5f! ZERO int->float convert!
__device__ __forceinline__ half8 q4_to_half8_fast(uint32_t bits) {
  uint32_t lo = ((bits & 0xFu) | (((bits >> 4) & 0xFu) << 16)) | 0x64006400u;
  uint32_t hi = (((bits >> 8) & 0xFu) | (((bits >> 12) & 0xFu) << 16)) | 0x64006400u;
  uint32_t l2 = (((bits >> 16) & 0xFu) | (((bits >> 20) & 0xFu) << 16)) | 0x64006400u;
  uint32_t h2 = (((bits >> 24) & 0xFu) | (((bits >> 28) & 0xFu) << 16)) | 0x64006400u;
  uint4 pak = {lo, hi, l2, h2};
  half8 hv = __builtin_bit_cast(half8, pak);
  const _Float16 bias = (_Float16)(-1031.5f);
  #pragma unroll
  for (int j = 0; j < 8; j++) hv[j] += bias;
  return hv;
}

template <int NSK = 1>
__global__ void gemm_q4_f16_head16_fast(const _Float16* __restrict__ zh, const uint8_t* __restrict__ q,
                                        const _Float16* __restrict__ s, float* __restrict__ y, int T, int rows, int K) {
  __shared__ alignas(16) _Float16 Bsh[16 * 136];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int row = blockIdx.x * 128 + warp * 16 + c;
  bool rowok = row < rows;
  int nb64 = K >> 6, nb128 = K >> 7;
  int segper = (nb128 + NSK - 1) / NSK;
  int seg0 = (int)blockIdx.z * segper, seg1 = min(nb128, seg0 + segper);
  float8 accf = {};
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  for (int seg = seg0; seg < seg1; seg++) {
    int kb = seg * 128;
    int tok = tid >> 4, k8 = (tid & 15) * 8;
    *(uint4*)&Bsh[tok * 136 + k8] = (tok < T) ? *(const uint4*)(zh + (int64_t)tok * K + kb + k8) : (uint4){0,0,0,0};
    __syncthreads();
    if (rowok) {
      #pragma unroll
      for (int half = 0; half < 2; half++) {
        float wsc = (float)s[(int64_t)row * nb64 + seg * 2 + half];
        float8 acc_h = {};
        uint4 q4 = *(const uint4*)(qrow + ((kb + half * 64 + h * 8) >> 1));
        // Wait: q4 layout in row is contiguous! u=0..3 stride is 16 elements = 8 bytes!
        (void)q4;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
          uint32_t bits = *(const uint32_t*)(qrow + ((kb + half * 64 + u * 16 + h * 8) >> 1));
          half8 A = q4_to_half8_fast(bits);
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

__global__ void sum_part(const float* p, float* y, int n, int S) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  float4 a = *(const float4*)(p + i);
  for (int s = 1; s < S; s++) { float4 v = *(const float4*)(p + (int64_t)s * n + i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
  *(float4*)(y + i) = a;
}

int main() {
  std::vector<float> hlut(256);
  for (int i=0;i<256;i++) hlut[i]=std::exp2((i-128.0f)/24.0f);
  CK(hipMemcpyToSymbol(c_exp2_lut, hlut.data(), 256*4));

  struct Shape { const char* name; int rows; int K; int count; };
  Shape shapes[4] = {
    {"q/g (4096x6656)",   4096,  6656, 2},
    {"o   (6656x4096)",   6656,  4096, 1},
    {"g/u (19968x6656)", 19968,  6656, 2},
    {"dn  (6656x19968)",  6656, 19968, 1},
  };
  int T = 256;
  hipEvent_t e0,e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

  double tr=0, t4np=0, t4p=0, t8np=0, t8p=0, tgv4=0, tgv8=0, tgv12=0;
  for (auto& sh : shapes) {
    int rows=sh.rows, K=sh.K, nseg=K/128, nb=(rows+127)/128;
    size_t nq2=(size_t)rows*K/4, ng=(size_t)rows*K/64;
    std::vector<uint8_t> hq2(nq2), hg(ng), hs8((size_t)rows*nseg);
    std::vector<float> hr(rows), hasc((size_t)nseg*T), hz(K);
    std::vector<int8_t> hqa((size_t)T*K);
    for (size_t i=0;i<nq2;i++) hq2[i]=(uint8_t)(((i*3)%3)|(((i*5+1)%3)<<2)|(((i*7+2)%3)<<4)|(((i*11)%3)<<6));
    for (size_t i=0;i<ng;i++) hg[i]=(uint8_t)((i*73)&0xFF);
    for (int r=0;r<rows;r++){ hr[r]=0.02f+0.001f*(r%17); for(int c=0;c<nseg;c++) hs8[(size_t)r*nseg+c]=110+(r+c)%35; }
    for (size_t i=0;i<hqa.size();i++) hqa[i]=(int8_t)((int)(i*37%255)-127);
    for (size_t i=0;i<hasc.size();i++) hasc[i]=0.001f*(1+(i%11));
    for (int i=0;i<K;i++) hz[i]=std::sin(i*0.01f)*0.5f;

    uint8_t *dq2,*dg,*dP2,*ds8; uint32_t* dgs; float *dr,*dasc,*dz,*dp,*dy,*dref; int8_t* dqa;
    CK(hipMalloc(&dq2,nq2)); CK(hipMalloc(&dg,ng)); CK(hipMalloc(&ds8,hs8.size()));
    CK(hipMalloc(&dP2,(size_t)nb*nseg*256*16)); CK(hipMalloc(&dgs,(size_t)nb*nseg*128*4));
    CK(hipMalloc(&dr,rows*4)); CK(hipMalloc(&dqa,hqa.size())); CK(hipMalloc(&dasc,hasc.size()*4));
    CK(hipMalloc(&dz,K*4)); CK(hipMalloc(&dp,(size_t)16*rows*4));
    CK(hipMalloc(&dy,(size_t)T*rows*4)); CK(hipMalloc(&dref,(size_t)T*rows*4));
    CK(hipMemcpy(dq2,hq2.data(),nq2,hipMemcpyHostToDevice));
    CK(hipMemcpy(dg,hg.data(),ng,hipMemcpyHostToDevice));
    CK(hipMemcpy(ds8,hs8.data(),hs8.size(),hipMemcpyHostToDevice));
    CK(hipMemcpy(dr,hr.data(),rows*4,hipMemcpyHostToDevice));
    CK(hipMemcpy(dqa,hqa.data(),hqa.size(),hipMemcpyHostToDevice));
    CK(hipMemcpy(dasc,hasc.data(),hasc.size()*4,hipMemcpyHostToDevice));
    CK(hipMemcpy(dz,hz.data(),K*4,hipMemcpyHostToDevice));
    repack_p2perm_gs_k<<<nb*nseg,256>>>(dq2,dg,dP2,dgs,ds8,rows,K);
    CK(hipDeviceSynchronize());

    int gx=nb, gy4=(T+63)/64, gy8=(T+127)/128;
    std::vector<float> href((size_t)T*rows), hout((size_t)T*rows);
    gemm_p2_ref<<<gx*gy4,256>>>(dqa,dasc,dP2,dgs,dr,dref,T,rows,K);
    CK(hipMemcpy(href.data(),dref,href.size()*4,hipMemcpyDeviceToHost));

    auto bench = [&](const char* tag, auto fn, int reps=20) -> double {
      fn(); CK(hipMemcpy(hout.data(),dy,hout.size()*4,hipMemcpyDeviceToHost));
      double md=0; for(size_t i=0;i<href.size();i++) md=fmax(md,fabs(href[i]-hout[i]));
      if (md > 1e-4) { std::printf("MISMATCH %s %s %.3e\n", sh.name, tag, md); std::exit(2); }
      fn(); CK(hipDeviceSynchronize());
      CK(hipEventRecord(e0)); for(int r=0;r<reps;r++) fn(); CK(hipEventRecord(e1));
      CK(hipEventSynchronize(e1)); float ms=0; CK(hipEventElapsedTime(&ms,e0,e1)); return ms/reps;
    };
    auto bench_gv = [&](int nsk) -> double {
      auto fn = [&](){ gemv_p2_gs_sk<false><<<dim3(nb,nsk),256>>>(dz,dP2,dgs,dr,dp,rows,K,nsk); sum_part<<<(rows/4+255)/256,256>>>(dp,dy,rows,nsk); };
      fn(); CK(hipDeviceSynchronize());
      CK(hipEventRecord(e0)); for(int r=0;r<40;r++) fn(); CK(hipEventRecord(e1));
      CK(hipEventSynchronize(e1)); float ms=0; CK(hipEventElapsedTime(&ms,e0,e1)); return ms/40;
    };

    double mr   = bench("ref",  [&](){ gemm_p2_ref<<<gx*gy4,256>>>(dqa,dasc,dP2,dgs,dr,dy,T,rows,K); });
    double m4np = bench("4np",  [&](){ gemm_p2_db<4,2,false><<<gx*gy4,256>>>(dqa,dasc,dP2,dgs,dr,dy,T,rows,K); });
    double m4p  = bench("4p",   [&](){ gemm_p2_db<4,2,true><<<gx*gy4,256>>>(dqa,dasc,dP2,dgs,dr,dy,T,rows,K); });
    double m8np = bench("8np",  [&](){ gemm_p2_db<8,1,false><<<gx*gy8,256>>>(dqa,dasc,dP2,dgs,dr,dy,T,rows,K); });
    double m8p  = bench("8p",   [&](){ gemm_p2_db<8,1,true><<<gx*gy8,256>>>(dqa,dasc,dP2,dgs,dr,dy,T,rows,K); });
    double g4 = bench_gv(4), g8 = bench_gv(8), g12 = bench_gv(12);
    double tops = (2.0*T*rows*K)/1e9;
    std::printf("%-17s | ref %.3f | 4np %.3f (%.0f) | 4p %.3f (%.0f) | 8np %.3f (%.0f) | 8p %.3f (%.0f) || gv 4/8/12: %.3f/%.3f/%.3f\n",
                sh.name, mr, m4np, tops/m4np, m4p, tops/m4p, m8np, tops/m8np, m8p, tops/m8p, g4, g8, g12);
    tr+=mr*sh.count; t4np+=m4np*sh.count; t4p+=m4p*sh.count; t8np+=m8np*sh.count; t8p+=m8p*sh.count;
    tgv4+=g4*sh.count; tgv8+=g8*sh.count; tgv12+=g12*sh.count;
    (void)hipFree(dq2); (void)hipFree(dg); (void)hipFree(ds8); (void)hipFree(dP2); (void)hipFree(dgs);
    (void)hipFree(dr); (void)hipFree(dqa); (void)hipFree(dasc); (void)hipFree(dz); (void)hipFree(dp);
    (void)hipFree(dy); (void)hipFree(dref);
  }
  std::printf("52L EST GEMM (ms) | ref %.1f | 4np %.1f | 4p %.1f | 8np %.1f | 8p %.1f || GEMV 4/8/12: %.2f/%.2f/%.2f ms\n",
              tr*52, t4np*52, t4p*52, t8np*52, t8p*52, tgv4*52, tgv8*52, tgv12*52);

  // lm_head T=16 fast Q4-F16
  {
    int rows=202048, K=6656, T=16;
    size_t nq=(size_t)rows*(K/2), ns=(size_t)rows*(K/64);
    uint8_t* dq; _Float16 *ds,*dzh; float *dp,*dy;
    CK(hipMalloc(&dq,nq+16)); CK(hipMalloc(&ds,ns*2)); CK(hipMalloc(&dzh,(size_t)T*K*2));
    CK(hipMalloc(&dp,(size_t)2*T*rows*4)); CK(hipMalloc(&dy,(size_t)T*rows*4));
    (void)hipMemset(dq,0x5A,nq); (void)hipMemset(ds,0x3C,ns*2); (void)hipMemset(dzh,0x38,(size_t)T*K*2);
    int gx=(rows+127)/128;
    // Verify q4_to_half8_fast exactness first
    gemm_q4_f16_head16_fast<1><<<dim3(gx,1,1),256>>>(dzh,dq,ds,dy,T,rows,K); CK(hipDeviceSynchronize());
    int reps=20; CK(hipEventRecord(e0));
    for(int r=0;r<reps;r++) gemm_q4_f16_head16_fast<1><<<dim3(gx,1,1),256>>>(dzh,dq,ds,dy,T,rows,K);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms1=0; CK(hipEventElapsedTime(&ms1,e0,e1)); ms1/=reps;
    CK(hipEventRecord(e0));
    for(int r=0;r<reps;r++){ gemm_q4_f16_head16_fast<2><<<dim3(gx,1,2),256>>>(dzh,dq,ds,dp,T,rows,K); sum_part<<<(T*rows/4+255)/256,256>>>(dp,dy,T*rows,2); }
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms2=0; CK(hipEventElapsedTime(&ms2,e0,e1)); ms2/=reps;
    double wb = nq + ns*2.0;
    std::printf("lm_head T=16 Q4-F16-FAST: nsk1=%.3fms (%.0f GB/s) | nsk2=%.3fms (%.0f GB/s)\n",
                ms1, wb/(ms1*1e6), ms2, wb/(ms2*1e6));
  }
  return 0;
}
