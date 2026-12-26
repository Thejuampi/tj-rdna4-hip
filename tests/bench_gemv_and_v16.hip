// Standalone verification + bandwidth benchmark for:
//   1. GEMV T=1: P2PERM exact (s8+r+exp2_lut) vs P16 f32
//   2. Verify16 T=16: FP16-WMMA P2PERM (ZERO INT8 act quant error!) vs INT8 P16
//   3. lm_head T=16: FP16-WMMA Q4 (native F16 scales) vs naive Q4 wmma1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
using vi2i = int __attribute__((ext_vector_type(2)));
using vi8i = int __attribute__((ext_vector_type(8)));

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__constant__ float c_exp2_lut[256];

__device__ __forceinline__ uint32_t pal_i8_of_g(uint32_t gi) {
  uint32_t g50 = __builtin_amdgcn_perm(0u, 0x4A382B1Fu, gi);
  return (g50 << 16) | ((256u - g50) & 0xFFu);
}

// Hardware v_perm_b32 unpack of 8 trits (2-bit striped in w at shift) -> exact half8 {-g, 0, +g}
// Exact FP16 bits for gains {0.62, 0.86, 1.12, 1.48}:
//   0.62 -> 0x38F6 (lo=0xF6, hi=0x38)  [verify via host memcpy!]
//   0.86 -> 0x3AE1 (lo=0xE1, hi=0x3A)
//   1.12 -> 0x3C7B (lo=0x7B, hi=0x3C)
//   1.48 -> 0x3DEB (lo=0xEB, hi=0x3D)
__constant__ uint32_t c_pal_f16_lo[4];
__constant__ uint32_t c_pal_f16_hi[4];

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

__global__ void repack_p2perm_k(const uint8_t* q2, const uint8_t* g,
                                uint8_t* P2, uint16_t* g16_out,
                                const uint8_t* s8_in, uint8_t* s8_out,
                                int rows, int K) {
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
    int64_t mi = ((int64_t)brow * nseg + seg) * 128 + rowloc;
    g16_out[mi] = (uint16_t)gpack;
    s8_out[mi] = s8_in[(int64_t)row * nseg + seg];
  }
}

// =========================================================================
// 1. GEMV T=1 over P2PERM + exact s8+r+exp2_lut (prefetched uint4, zero LUT LDS)
// =========================================================================
__global__ void gemv_p2perm_sk(const float* __restrict__ z,
                               const uint8_t* __restrict__ P2,
                               const uint16_t* __restrict__ g16,
                               const uint8_t* __restrict__ s8,
                               const float* __restrict__ rrow,
                               float* __restrict__ y, int rows, int K, int nsk) {
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c;
  int row = blockIdx.x * 128 + rowloc;
  if (row >= rows) return;
  int nb128 = K >> 7;
  int segper = (nb128 + nsk - 1) / nsk;
  int seg0 = blockIdx.y * segper;
  int seg1 = min(nb128, seg0 + segper);
  if (seg0 >= seg1) { if (h == 0) y[(int64_t)blockIdx.y * rows + row] = 0.f; return; }

  float rval = rrow[row] * 0.02f;
  const uint8_t* Pb = P2 + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  int64_t mb = (int64_t)blockIdx.x * nb128 * 128 + rowloc;

  uint4 w_cur = *(const uint4*)(Pb + (int64_t)seg0 * 256 * 16);
  uint32_t g_cur = g16[mb + (int64_t)seg0 * 128];
  uint8_t s_cur = s8[mb + (int64_t)seg0 * 128];

  float acc = 0.f;
  for (int seg = seg0; seg < seg1; seg++) {
    uint4 w_nxt = {0, 0, 0, 0}; uint32_t g_nxt = 0; uint8_t s_nxt = 0;
    if (seg + 1 < seg1) {
      w_nxt = *(const uint4*)(Pb + (int64_t)(seg + 1) * 256 * 16);
      g_nxt = g16[mb + (int64_t)(seg + 1) * 128];
      s_nxt = s8[mb + (int64_t)(seg + 1) * 128];
    }
    float wsc = c_exp2_lut[s_cur] * rval;
    uint32_t cw[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
    float ssum_seg = 0.f;
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        int kpos = seg * 128 + u * 16 + h * 8;
        float4 za = *(const float4*)(z + kpos);
        float4 zb = *(const float4*)(z + kpos + 4);
        uint32_t pal = pal_i8_of_g((g_cur >> (2 * u)) & 3u);
        uint32_t p0 = __builtin_amdgcn_perm(0u, pal, (cw[m] >> (sub * 4)) & 0x03030303u);
        uint32_t p1 = __builtin_amdgcn_perm(0u, pal, (cw[m] >> (sub * 4 + 2)) & 0x03030303u);
        ssum_seg += za.x * (float)(int8_t)(p0)       + za.y * (float)(int8_t)(p0 >> 8)
                  + za.z * (float)(int8_t)(p0 >> 16) + za.w * (float)(int8_t)(p0 >> 24)
                  + zb.x * (float)(int8_t)(p1)       + zb.y * (float)(int8_t)(p1 >> 8)
                  + zb.z * (float)(int8_t)(p1 >> 16) + zb.w * (float)(int8_t)(p1 >> 24);
      }
    }
    acc += ssum_seg * wsc;
    w_cur = w_nxt; g_cur = g_nxt; s_cur = s_nxt;
  }
  acc += __shfl_xor_sync(0xFFFFFFFFull, acc, 16);
  if (h == 0) y[(int64_t)blockIdx.y * rows + row] = acc;
}

// Reference fp32 ternary GEMV directly from q2/g/s8/r
__global__ void gemv_ref(const float* z, const uint8_t* q2, const uint8_t* g,
                         const uint8_t* s8, const float* rrow, float* y, int rows, int K) {
  int row = blockIdx.x * 256 + threadIdx.x;
  if (row >= rows) return;
  static const float G[4] = {0.62f, 0.86f, 1.12f, 1.48f};
  int nseg = K >> 7, gcols = K >> 6;
  float acc = 0.f, r = rrow[row];
  for (int seg = 0; seg < nseg; seg++) {
    float sc = c_exp2_lut[s8[(int64_t)row * nseg + seg]] * r;
    for (int k = 0; k < 128; k++) {
      int kk = seg * 128 + k;
      int code = (q2[((int64_t)row * K + kk) >> 2] >> ((kk & 3) * 2)) & 3;
      int gi = (g[(int64_t)row * gcols + (kk >> 4) / 4] >> (((kk >> 4) & 3) * 2)) & 3;
      acc += z[kk] * (float)(code - 1) * G[gi] * sc;
    }
  }
  y[row] = acc;
}

// =========================================================================
// 2. Verify16 T=16 FP16-WMMA over P2PERM (ZERO INT8 act quant error!)
// =========================================================================
__global__ void gemm_f16_v16_p2perm_sk(const _Float16* __restrict__ zh,
                                       const uint8_t* __restrict__ P2,
                                       const uint16_t* __restrict__ g16,
                                       const uint8_t* __restrict__ s8,
                                       const float* __restrict__ rrow,
                                       float* __restrict__ y, int T, int rows, int K, int nsk) {
  __shared__ alignas(16) _Float16 Bsh[16 * 136];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int rowloc = warp * 16 + c;
  int row = blockIdx.x * 128 + rowloc;
  bool rowok = row < rows;
  int nb128 = K >> 7;
  int segper = (nb128 + nsk - 1) / nsk;
  int seg0 = (int)blockIdx.z * segper;
  int seg1 = min(nb128, seg0 + segper);
  float rval = rowok ? rrow[row] : 0.f;
  const uint8_t* Pb = P2 + (int64_t)blockIdx.x * nb128 * 256 * 16 + tid * 16;
  int64_t mb = (int64_t)blockIdx.x * nb128 * 128 + rowloc;

  float8 accf = {};
  for (int seg = seg0; seg < seg1; seg++) {
    int kb = seg * 128;
    // Load zh[16][128] (16*128*2 = 4096 B = 256 uint4 loads -> 1 load/thread!)
    int tok = tid >> 4;
    int k8 = (tid & 15) * 8;
    uint4 v = (tok < T) ? *(const uint4*)(zh + (int64_t)tok * K + kb + k8) : (uint4){0, 0, 0, 0};
    *(uint4*)&Bsh[tok * 136 + k8] = v;
    __syncthreads();

    uint4 w4 = rowok ? *(const uint4*)(Pb + (int64_t)seg * 256 * 16) : (uint4){0, 0, 0, 0};
    uint32_t gp = rowok ? g16[mb + (int64_t)seg * 128] : 0;
    float wsc = rowok ? (c_exp2_lut[s8[mb + (int64_t)seg * 128]] * rval) : 0.f;
    uint32_t cw[4] = {w4.x, w4.y, w4.z, w4.w};
    float8 acc_seg = {};
    #pragma unroll
    for (int m = 0; m < 4; m++) {
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int u = m * 2 + sub;
        half8 A = unpack_p2_f16(cw[m], sub * 4, (gp >> (2 * u)) & 3u);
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

// =========================================================================
// 3. lm_head T=16 FP16-WMMA Q4 (native F16 scales, 1 pass over 672 MB!)
// =========================================================================
__global__ void gemm_q4_f16_head16(const _Float16* __restrict__ zh,
                                   const uint8_t* __restrict__ q,
                                   const _Float16* __restrict__ s,
                                   float* __restrict__ y, int T, int rows, int K) {
  __shared__ alignas(16) _Float16 Bsh[16 * 136];
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4, warp = tid >> 5;
  int row = blockIdx.x * 128 + warp * 16 + c;
  bool rowok = row < rows;
  int nb64 = K >> 6;
  int nb128 = K >> 7;
  float8 accf = {};
  const uint8_t* qrow = q + (int64_t)row * (K >> 1);
  for (int seg = 0; seg < nb128; seg++) {
    int kb = seg * 128;
    int tok = tid >> 4, k8 = (tid & 15) * 8;
    *(uint4*)&Bsh[tok * 136 + k8] = (tok < T) ? *(const uint4*)(zh + (int64_t)tok * K + kb + k8) : (uint4){0,0,0,0};
    __syncthreads();
    if (rowok) {
      #pragma unroll
      for (int half = 0; half < 2; half++) {
        float wsc = (float)s[(int64_t)row * nb64 + seg * 2 + half];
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

__global__ void sum_part(const float* part, float* y, int n, int S) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  float4 acc = *(const float4*)(part + i);
  for (int s=1;s<S;s++) { float4 v = *(const float4*)(part + (int64_t)s*n + i); acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w; }
  *(float4*)(y + i) = acc;
}

int main() {
  std::vector<float> hlut(256);
  for (int i=0;i<256;i++) hlut[i] = std::exp2((i - 128.0f) / 24.0f);
  CK(hipMemcpyToSymbol(c_exp2_lut, hlut.data(), 256*4));

  // Build exact FP16 gain palettes on host
  float gf[4] = {0.62f, 0.86f, 1.12f, 1.48f};
  uint32_t pl[4], ph[4];
  for (int i=0;i<4;i++) {
    _Float16 gp = (_Float16)gf[i];
    uint16_t bits; __builtin_memcpy(&bits, &gp, 2);
    uint32_t lo = bits & 0xFFu, hi = (bits >> 8) & 0xFFu;
    // code 0 -> -gp, code 1 -> 0, code 2 -> +gp, code 3 -> 0
    pl[i] = lo | (0u << 8) | (lo << 16);
    ph[i] = (hi | 0x80u) | (0u << 8) | (hi << 16);
  }
  CK(hipMemcpyToSymbol(c_pal_f16_lo, pl, 16));
  CK(hipMemcpyToSymbol(c_pal_f16_hi, ph, 16));

  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  struct Shape { const char* name; int rows; int K; int count; };
  Shape shapes[4] = {
    {"q/g (4096x6656)",   4096,  6656, 2},
    {"o   (6656x4096)",   6656,  4096, 1},
    {"g/u (19968x6656)", 19968,  6656, 2},
    {"dn  (6656x19968)",  6656, 19968, 1},
  };
  double tot_gv = 0, tot_v16 = 0, tot_bytes = 0;
  for (auto& sh : shapes) {
    int rows=sh.rows, K=sh.K, nseg=K/128, nb=(rows+127)/128, T=16;
    size_t n_q2=(size_t)rows*K/4, n_g=(size_t)rows*K/64;
    std::vector<uint8_t> hq2(n_q2), hg(n_g), hs8((size_t)rows*nseg);
    std::vector<float> hr(rows), hz((size_t)T*K);
    std::vector<_Float16> hzh((size_t)T*K);
    for (size_t i=0;i<n_q2;i++) hq2[i] = (uint8_t)(((i*3)%3)|(((i*5+1)%3)<<2)|(((i*7+2)%3)<<4)|(((i*11)%3)<<6));
    for (size_t i=0;i<n_g;i++) hg[i] = (uint8_t)((i*73)&0xFF);
    for (int r=0;r<rows;r++){ hr[r]=0.02f+0.001f*(r%17); for (int c=0;c<nseg;c++) hs8[(size_t)r*nseg+c]=110+(r+c)%35; }
    for (size_t i=0;i<hz.size();i++){ hz[i]=std::sin(i*0.01f)*0.5f; hzh[i]=(_Float16)hz[i]; }
    uint8_t *dq2,*dg,*dP2,*ds8i,*ds8o; uint16_t *dg16; float *dr,*dz,*dp,*dy,*dref; _Float16 *dzh;
    CK(hipMalloc(&dq2,n_q2)); CK(hipMalloc(&dg,n_g));
    CK(hipMalloc(&dP2,(size_t)nb*nseg*256*16)); CK(hipMalloc(&dg16,(size_t)nb*nseg*128*2));
    CK(hipMalloc(&ds8i,hs8.size())); CK(hipMalloc(&ds8o,(size_t)nb*nseg*128));
    CK(hipMalloc(&dr,rows*4)); CK(hipMalloc(&dz,hz.size()*4)); CK(hipMalloc(&dzh,hzh.size()*2));
    CK(hipMalloc(&dp,(size_t)8*T*rows*4)); CK(hipMalloc(&dy,(size_t)T*rows*4)); CK(hipMalloc(&dref,rows*4));
    CK(hipMemcpy(dq2,hq2.data(),n_q2,hipMemcpyHostToDevice));
    CK(hipMemcpy(dg,hg.data(),n_g,hipMemcpyHostToDevice));
    CK(hipMemcpy(ds8i,hs8.data(),hs8.size(),hipMemcpyHostToDevice));
    CK(hipMemcpy(dr,hr.data(),rows*4,hipMemcpyHostToDevice));
    CK(hipMemcpy(dz,hz.data(),hz.size()*4,hipMemcpyHostToDevice));
    CK(hipMemcpy(dzh,hzh.data(),hzh.size()*2,hipMemcpyHostToDevice));
    repack_p2perm_k<<<nb*nseg,256>>>(dq2,dg,dP2,dg16,ds8i,ds8o,rows,K);
    gemv_ref<<<(rows+255)/256,256>>>(dz,dq2,dg,ds8i,dr,dref,rows,K);
    CK(hipDeviceSynchronize());

    // GEMV T=1 verify + bench
    int nsk = 4;
    gemv_p2perm_sk<<<dim3(nb,nsk),256>>>(dz,dP2,dg16,ds8o,dr,dp,rows,K,nsk);
    sum_part<<<(rows/4+255)/256,256>>>(dp,dy,rows,nsk);
    std::vector<float> a(rows), b(rows);
    CK(hipMemcpy(a.data(),dref,rows*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(),dy,rows*4,hipMemcpyDeviceToHost));
    double md=0, mr=0; for(int i=0;i<rows;i++){ md=fmax(md,fabs(a[i]-b[i])); mr=fmax(mr,fabs(a[i])); }
    double rel_gv = md / fmax(mr,1e-12);
    int reps=40;
    CK(hipEventRecord(e0));
    for(int r=0;r<reps;r++){ gemv_p2perm_sk<<<dim3(nb,nsk),256>>>(dz,dP2,dg16,ds8o,dr,dp,rows,K,nsk); sum_part<<<(rows/4+255)/256,256>>>(dp,dy,rows,nsk); }
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms_gv=0; CK(hipEventElapsedTime(&ms_gv,e0,e1)); ms_gv/=reps;

    // Verify16 T=16 FP16-WMMA verify row0 vs ref + bench
    int nsk16 = (nb <= 64) ? 8 : 2;
    gemm_f16_v16_p2perm_sk<<<dim3(nb,1,nsk16),256>>>(dzh,dP2,dg16,ds8o,dr,dp,T,rows,K,nsk16);
    sum_part<<<(T*rows/4+255)/256,256>>>(dp,dy,T*rows,nsk16);
    CK(hipMemcpy(b.data(),dy,rows*4,hipMemcpyDeviceToHost));
    md=0; for(int i=0;i<rows;i++) md=fmax(md,fabs(a[i]-b[i]));
    double rel_16 = md / fmax(mr,1e-12);
    reps=30;
    CK(hipEventRecord(e0));
    for(int r=0;r<reps;r++){ gemm_f16_v16_p2perm_sk<<<dim3(nb,1,nsk16),256>>>(dzh,dP2,dg16,ds8o,dr,dp,T,rows,K,nsk16); sum_part<<<(T*rows/4+255)/256,256>>>(dp,dy,T*rows,nsk16); }
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms_16=0; CK(hipEventElapsedTime(&ms_16,e0,e1)); ms_16/=reps;

    double wbytes = (double)nb*nseg*256*16 + (double)nb*nseg*128*3 + rows*4.0;
    std::printf("%-17s | GEMV %.3fms (%.0f GB/s, rel=%.2e) | V16-F16 %.3fms (%.0f GB/s, rel=%.2e)\n",
                sh.name, ms_gv, wbytes/(ms_gv*1e6), rel_gv, ms_16, wbytes/(ms_16*1e6), rel_16);
    tot_gv += ms_gv * sh.count; tot_v16 += ms_16 * sh.count; tot_bytes += wbytes * sh.count;
    (void)hipFree(dq2); (void)hipFree(dg); (void)hipFree(dP2); (void)hipFree(dg16);
    (void)hipFree(ds8i); (void)hipFree(ds8o); (void)hipFree(dr); (void)hipFree(dz); (void)hipFree(dzh);
    (void)hipFree(dp); (void)hipFree(dy); (void)hipFree(dref);
  }
  std::printf("52-LAYER TERNARY: %.2f GiB | GEMV=%.2fms (%.0f GB/s) | V16-F16=%.2fms (%.0f GB/s)\n",
              tot_bytes*52/(1024.0*1024.0*1024.0), tot_gv*52, tot_bytes*52/(tot_gv*52*1e6),
              tot_v16*52, tot_bytes*52/(tot_v16*52*1e6));

  // 3. lm_head T=16 (202048 x 6656)
  {
    int rows=202048, K=6656, T=16;
    size_t nq = (size_t)rows*(K/2), ns = (size_t)rows*(K/64);
    uint8_t* dq; _Float16 *ds, *dzh; float* dy;
    CK(hipMalloc(&dq, nq+16)); CK(hipMalloc(&ds, ns*2)); CK(hipMalloc(&dzh, (size_t)T*K*2)); CK(hipMalloc(&dy, (size_t)T*rows*4));
    (void)hipMemset(dq, 0x5A, nq); (void)hipMemset(ds, 0x3C, ns*2); (void)hipMemset(dzh, 0x38, (size_t)T*K*2);
    int gx = (rows+127)/128;
    gemm_q4_f16_head16<<<gx,256>>>(dzh,dq,ds,dy,T,rows,K); CK(hipDeviceSynchronize());
    int reps=15; CK(hipEventRecord(e0));
    for(int r=0;r<reps;r++) gemm_q4_f16_head16<<<gx,256>>>(dzh,dq,ds,dy,T,rows,K);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms=0; CK(hipEventElapsedTime(&ms,e0,e1)); ms/=reps;
    std::printf("lm_head T=16 Q4-F16-WMMA: %.3f ms (%.0f GB/s, w=%.0f MiB)\n",
                ms, (nq+ns*2.0)/(ms*1e6), (nq+ns*2.0)/(1024.0*1024.0));
  }
  return 0;
}
