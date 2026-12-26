// Standalone verification + benchmark for Shared-KV FlashAttention-2 (prefill T=256)
// and Shared-KV FlashDecoding (verify T=16, decode T=1) over Paged Full KV + Ring Sliding KV.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));

static constexpr int Q_DIM = 4096;
static constexpr int KV_DIM = 256;
static constexpr int HEADS = 32;
static constexpr int HD = 128;
static constexpr int WIN_LOGICAL = 2048;
static constexpr int PAGE_SHIFT = 8;
static constexpr int PAGE_MASK = 255;
static constexpr float ATTN_SCALE = 0.08838834764831845f;
static constexpr float LOG2E = 1.4426950408889634f;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__device__ __forceinline__ int64_t kv_off(int key, int wphys, const int* __restrict__ ptable) {
  if (wphys > 0) return (int64_t)(key % wphys) * KV_DIM;
  int ppage = ptable[key >> PAGE_SHIFT];
  return (((int64_t)ppage << PAGE_SHIFT) + (key & PAGE_MASK)) * KV_DIM;
}

// =========================================================================
// Reference kernel (exact copy of kernels_base.hip attention_paged_gqa_sk)
// =========================================================================
__global__ void attn_ref_sk(const float* __restrict__ Q,
                            const _Float16* __restrict__ Kb,
                            const _Float16* __restrict__ Vb,
                            const int* __restrict__ ptable,
                            float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
                            const int* pos0p, int T, int wphys, int S) {
  __shared__ _Float16 Psh[8 * 16 * 64];
  int tid = threadIdx.x;
  int warp = (int)blockIdx.x * 8 + (tid >> 5);
  int lane = tid & 31, c = lane & 15, h = lane >> 4;
  int split = warp % S, tk = warp / S, kv = tk & 1, tok = tk >> 1;
  if (tok >= T) return;
  int hb = kv * 16, pos0 = *pos0p, p = pos0 + tok;
  int lo = (wphys > 0) ? max(0, p - (WIN_LOGICAL - 1)) : 0, hi = p;
  int vis = hi - lo + 1, chunk = (vis + S - 1) / S;
  int clo = lo + split * chunk, chi = min(hi, clo + chunk - 1);
  float8 accO[8]; for (int d=0;d<8;d++) accO[d]={};
  float m[8], l[8]={}; for (int i=0;i<8;i++) m[i]=-1e30f;
  if (chi >= clo) {
    half8 Qf[8];
    const float* qrow = Q + (int64_t)tok * Q_DIM + (hb + c) * HD;
    #pragma unroll
    for (int u=0;u<8;u++) {
      int kp=u*16+h*8; float4 fa=*(const float4*)(qrow+kp), fb=*(const float4*)(qrow+kp+4);
      Qf[u] = {(_Float16)fa.x,(_Float16)fa.y,(_Float16)fa.z,(_Float16)fa.w,
               (_Float16)fb.x,(_Float16)fb.y,(_Float16)fb.z,(_Float16)fb.w};
    }
    const _Float16 *Kb_kv = Kb + kv*HD, *Vb_kv = Vb + kv*HD;
    _Float16* Psh_w = Psh + (tid>>5)*16*64;
    for (int kb0 = clo & ~63; kb0 <= chi; kb0 += 64) {
      float8 accS[4]; for (int nt=0;nt<4;nt++) accS[nt]={};
      int64_t koff[4];
      for (int nt=0;nt<4;nt++) koff[nt] = kv_off(min(max(kb0+nt*16+c,clo),chi), wphys, ptable);
      #pragma unroll
      for (int u=0;u<8;u++) {
        int kp=u*16+h*8;
        #pragma unroll
        for (int nt=0;nt<4;nt++) {
          half8 Kf = *(const half8*)(Kb_kv + koff[nt] + kp);
          accS[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf, accS[nt]);
        }
      }
      for (int nt=0;nt<4;nt++) {
        int key = kb0+nt*16+c; bool valid = (key>=clo)&&(key<=chi);
        for (int i=0;i<8;i++) accS[nt][i] = valid ? accS[nt][i]*ATTN_SCALE : -1e30f;
      }
      float bmax[8];
      for (int i=0;i<8;i++) {
        float v = fmaxf(fmaxf(accS[0][i],accS[1][i]),fmaxf(accS[2][i],accS[3][i]));
        for (int off=1;off<16;off<<=1) v=fmaxf(v,__shfl_xor_sync(0xFFFFFFFFull,v,off));
        bmax[i]=v;
      }
      float sf[8];
      for (int i=0;i<8;i++){ float nm=fmaxf(m[i],bmax[i]); sf[i]=exp2f((m[i]-nm)*LOG2E); m[i]=nm; l[i]*=sf[i]; }
      for (int d=0;d<8;d++) for (int i=0;i<8;i++) accO[d][i]*=sf[i];
      for (int nt=0;nt<4;nt++) for (int i=0;i<8;i++){
        float p_=exp2f((accS[nt][i]-m[i])*LOG2E), ss=p_;
        for (int off=1;off<16;off<<=1) ss+=__shfl_xor_sync(0xFFFFFFFFull,ss,off);
        l[i]+=ss; Psh_w[(h*8+i)*64+nt*16+c]=(_Float16)p_;
      }
      __syncwarp();
      for (int kt=0;kt<4;kt++) {
        int kp=kt*16+h*8; int64_t voff[8];
        for (int j=0;j<8;j++) voff[j]=kv_off(min(max(kb0+kp+j,clo),chi),wphys,ptable);
        half8 Pf = *(const half8*)&Psh_w[c*64+kp];
        for (int dt=0;dt<8;dt++) {
          half8 Vf; for (int j=0;j<8;j++) Vf[j]=Vb_kv[voff[j]+dt*16+c];
          accO[dt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf,Vf,accO[dt]);
        }
      }
      __syncwarp();
    }
  }
  if (S == 1) {
    float* od = pacc + (int64_t)tok*Q_DIM + hb*HD;
    for (int d=0;d<8;d++) for (int i=0;i<8;i++) od[(h*8+i)*HD+d*16+c]=(l[i]>0.f)?accO[d][i]/l[i]:0.f;
    return;
  }
  float* oa = pacc + ((int64_t)split*T+tok)*Q_DIM + hb*HD;
  for (int d=0;d<8;d++) for (int i=0;i<8;i++) oa[(h*8+i)*HD+d*16+c]=accO[d][i];
  if (c==0) {
    float *pmw=pm+((int64_t)split*T+tok)*HEADS+hb, *plw=pl+((int64_t)split*T+tok)*HEADS+hb;
    for (int i=0;i<8;i++){ pmw[h*8+i]=m[i]; plw[h*8+i]=l[i]; }
  }
}

__global__ void attn_merge(const float* __restrict__ pacc, const float* __restrict__ pm,
                           const float* __restrict__ pl, float* __restrict__ out, int T, int S) {
  int tok = blockIdx.x >> 5, head = blockIdx.x & 31, d = threadIdx.x;
  float gm = -1e30f;
  for (int s=0;s<S;s++) gm = fmaxf(gm, pm[((int64_t)s*T+tok)*HEADS+head]);
  float acc=0.f, den=0.f;
  for (int s=0;s<S;s++){
    int64_t b = ((int64_t)s*T+tok)*HEADS+head;
    float w = exp2f((pm[b]-gm)*LOG2E);
    acc += w * pacc[((int64_t)s*T+tok)*Q_DIM + head*HD + d];
    den += w * pl[b];
  }
  out[(int64_t)tok*Q_DIM + head*HD + d] = (den>0.f)?(acc/den):0.f;
}

// =========================================================================
// Shared-KV FlashAttention-2 / FlashDecoding (ZERO global transpose!)
// One CTA (8 warps = 256 threads) = 8 query tokens x 1 KV head x 1 split!
// Shared memory: kv_sh[128 * 72] (18 KB, shared K[64][128] & Vt[128][72])
//              + Psh[8 * 16 * 64] (16 KB) = 34 KB total!
// Grid: (num_tok_blocks * 2, S) where num_tok_blocks = ceil(T / 8).
// Works for T=16 (num_tok_blocks=2, S=16..32) AND T=256 (num_tok_blocks=32, S=1..4)!
// =========================================================================
template <int BC = 64>
__global__ void attn_flash_shared_kv(const float* __restrict__ Q,
                                     const _Float16* __restrict__ Kb,
                                     const _Float16* __restrict__ Vb,
                                     const int* __restrict__ ptable,
                                     float* __restrict__ pacc,
                                     float* __restrict__ pm,
                                     float* __restrict__ pl,
                                     const int* pos0p, int T, int wphys, int S) {
  static constexpr int VT_STRIDE = BC + 8; // 72 halves (144 B, 16B aligned) for BC=64
  __shared__ alignas(16) _Float16 kv_sh[HD * VT_STRIDE];
  __shared__ alignas(16) _Float16 Psh[8 * 16 * BC];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int split = (int)blockIdx.y;
  int bid = (int)blockIdx.x;
  int kv = bid & 1;
  int tb = bid >> 1;
  int tok0 = tb * 8;
  int tok = tok0 + warp;
  bool tok_valid = (tok < T);
  int hb = kv * 16;
  int pos0 = *pos0p;

  // CTA covers tokens [tok0, tok_hi_cta]
  int tok_hi_cta = min(T - 1, tok0 + 7);
  int p_min = pos0 + tok0;
  int p_max = pos0 + tok_hi_cta;
  int cta_lo = (wphys > 0) ? max(0, p_min - (WIN_LOGICAL - 1)) : 0;
  int cta_hi = p_max;
  int vis = cta_hi - cta_lo + 1;
  int chunk = (vis + S - 1) / S;
  int clo = cta_lo + split * chunk;
  int chi = min(cta_hi, clo + chunk - 1);

  int p = pos0 + tok;
  int tok_lo = (wphys > 0) ? max(0, p - (WIN_LOGICAL - 1)) : 0;
  int tok_hi = p;
  int my_lo = max(clo, tok_lo);
  int my_hi = min(chi, tok_hi);

  half8 Qf[8];
  if (tok_valid) {
    const float* qrow = Q + (int64_t)tok * Q_DIM + (hb + c) * HD;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kp = u * 16 + h * 8;
      float4 fa = *(const float4*)(qrow + kp);
      float4 fb = *(const float4*)(qrow + kp + 4);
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

  const _Float16* Kb_kv = Kb + kv * HD;
  const _Float16* Vb_kv = Vb + kv * HD;
  _Float16* Psh_w = Psh + warp * 16 * BC;

  if (chi >= clo) {
    int k_start = clo & ~(BC - 1);
    for (int kb0 = k_start; kb0 <= chi; kb0 += BC) {
      // Cooperative load K[BC][128] into kv_sh (also prefetch V[BC][128] into registers!)
      // 64 * 128 / 8 = 1024 uint4 loads = 4 per thread (BC=64).
      static constexpr int N_VEC = (BC * HD) / 8;
      static constexpr int ITERS = N_VEC / 256;
      uint4 vreg[ITERS];
      #pragma unroll
      for (int it = 0; it < ITERS; it++) {
        int idx = tid + it * 256;
        int k = idx >> 4;
        int d8 = (idx & 15) * 8;
        int key = kb0 + k;
        bool valid_k = (key >= clo && key <= chi);
        uint4 kv4 = {0, 0, 0, 0};
        uint4 vv4 = {0, 0, 0, 0};
        if (valid_k) {
          int64_t off = kv_off(key, wphys, ptable);
          kv4 = *(const uint4*)(Kb_kv + off + d8);
          vv4 = *(const uint4*)(Vb_kv + off + d8);
        }
        *(uint4*)&kv_sh[k * HD + d8] = kv4;
        vreg[it] = vv4;
      }
      __syncthreads();

      // Only warps whose token overlaps [kb0, kb0+BC-1] compute QK+softmax
      bool warp_active = tok_valid && (my_hi >= my_lo) && (kb0 <= my_hi) && (kb0 + BC - 1 >= my_lo);
      if (warp_active) {
        static constexpr int NT = BC / 16;
        float8 accS[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) accS[nt] = {};
        #pragma unroll
        for (int u = 0; u < 8; u++) {
          int kp = u * 16 + h * 8;
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            half8 Kf = *(const half8*)&kv_sh[(nt * 16 + c) * HD + kp];
            accS[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf, accS[nt]);
          }
        }
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          int key = kb0 + nt * 16 + c;
          bool valid = (key >= my_lo) && (key <= my_hi);
          #pragma unroll
          for (int i = 0; i < 8; i++) accS[nt][i] = valid ? accS[nt][i] * ATTN_SCALE : -1e30f;
        }
        float bmax[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          float v = accS[0][i];
          #pragma unroll
          for (int nt = 1; nt < NT; nt++) v = fmaxf(v, accS[nt][i]);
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
          l[i] *= sf[i];
        }
        #pragma unroll
        for (int d = 0; d < 8; d++)
          #pragma unroll
          for (int i = 0; i < 8; i++) accO[d][i] *= sf[i];
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            float p_ = exp2f((accS[nt][i] - m[i]) * LOG2E);
            float ss = p_;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xFFFFFFFFull, ss, off);
            l[i] += ss;
            Psh_w[(h * 8 + i) * BC + nt * 16 + c] = (_Float16)p_;
          }
        }
      }
      __syncthreads();

      // Transpose prefetched V from registers into kv_sh as Vt[128][VT_STRIDE]!
      #pragma unroll
      for (int it = 0; it < ITERS; it++) {
        int idx = tid + it * 256;
        int k = idx >> 4;
        int d8 = (idx & 15) * 8;
        union { uint4 u; _Float16 hv[8]; } pun;
        pun.u = vreg[it];
        #pragma unroll
        for (int j = 0; j < 8; j++) kv_sh[(d8 + j) * VT_STRIDE + k] = pun.hv[j];
      }
      __syncthreads();

      if (warp_active) {
        static constexpr int NT = BC / 16;
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
          #pragma unroll
          for (int kt = 0; kt < NT; kt++) {
            int kp = kt * 16 + h * 8;
            half8 Pf = *(const half8*)&Psh_w[c * BC + kp];
            half8 Vf = *(const half8*)&kv_sh[(dt * 16 + c) * VT_STRIDE + kp];
            accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf, Vf, accO[dt]);
          }
        }
      }
      __syncthreads();
    }
  }

  if (!tok_valid) return;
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

// =========================================================================
// Shared-KV FlashDecoding for T=1 (single token, 16 Q heads/KV head via WMMA)
// Grid: (2, S)  (kv=0..1, split=0..S-1). Block: 4 warps = 128 threads!
// Each warp handles 16 of 64 keys per iteration (so all 4 warps run in parallel!).
// Actually even simpler: 1 warp per sub-split? Use 8 warps x 16 keys = 128 keys/iter?
// Wait: we already do S splits in gridDim.y! So 1 warp/split = 2*S warps, or 4 warps/CTA
// sharing K/V? No, for T=1 there is only ONE Q token, so split K across the 8 warps
// directly (zero LDS needed for K/V reuse across tokens!).
// Use warp-parallel K/V with exact same online softmax + half8 loads + LDS merge!
// =========================================================================
__global__ void attn_decode_t1_paged(const float* __restrict__ Q,
                                     const _Float16* __restrict__ Kb,
                                     const _Float16* __restrict__ Vb,
                                     const int* __restrict__ ptable,
                                     float* __restrict__ pacc,
                                     float* __restrict__ pm,
                                     float* __restrict__ pl,
                                     const int* pos0p, int wphys, int S) {
  // 256 threads = 8 warps, each block = (kv, split).
  // Actually 16 Q heads per kv: assign 2 heads per warp? Or 1 warp handles 16 Q heads x 1/8 of chunk!
  __shared__ _Float16 Vt_sh[8][16 * 16]; // 16 keys x 16? No: just Psh[8*16*16] + direct half8 dot
  // Better: 16 heads, 16 threads? For T=1 each Q head dot K[key] reads K ONCE for all 16 Q heads!
  // Let each thread hold 8 dims of all 16 Q heads (too many regs)? No!
  // Use 1 warp (32 lanes) -> lane l owns dims 4l..4l+3 (128 dims total!)
  // For each key: load K[4] and V[4] ONCE into regs, multiply by ALL 16 Q heads (16 FMAs? 64 FMAs = free, BW bound!)
  int tid = threadIdx.x;
  int warp = tid >> 5;   // 0..7
  int lane = tid & 31;   // 0..31 -> dims lane*4 .. lane*4+3
  int kv = (int)blockIdx.x;
  int split = (int)blockIdx.y;
  int hb = kv * 16;
  int pos0 = *pos0p;
  int lo = (wphys > 0) ? max(0, pos0 - (WIN_LOGICAL - 1)) : 0;
  int hi = pos0;
  int vis = hi - lo + 1;
  int chunk = (vis + S - 1) / S;
  int clo = lo + split * chunk;
  int chi = min(hi, clo + chunk - 1);

  int total_sub = chi - clo + 1;
  int sub = (total_sub + 7) >> 3;
  int klo = clo + warp * sub;
  int khi = min(chi, klo + sub - 1);

  // Load 16 Q heads (4 floats per head = 64 floats? Put Q in shared memory for 0 reg bloat!)
  __shared__ float Qsh[16][128];
  for (int i = tid; i < 16 * 128; i += 256) {
    int qh = i >> 7, d = i & 127;
    Qsh[qh][d] = Q[(hb + qh) * HD + d] * ATTN_SCALE;
  }
  __syncthreads();
  (void)Vt_sh;

  float m[16], l[16], o[16][4];
  #pragma unroll
  for (int qh = 0; qh < 16; qh++) {
    m[qh] = -1e30f; l[qh] = 0.f;
    o[qh][0] = o[qh][1] = o[qh][2] = o[qh][3] = 0.f;
  }
  const _Float16* Kb_kv = Kb + kv * HD;
  const _Float16* Vb_kv = Vb + kv * HD;
  for (int key = klo; key <= khi; key++) {
    int64_t off = kv_off(key, wphys, ptable) + lane * 4;
    union { uint2 u; _Float16 h[4]; } kp, vp;
    kp.u = *(const uint2*)(Kb_kv + off);
    vp.u = *(const uint2*)(Vb_kv + off);
    float k0 = (float)kp.h[0], k1 = (float)kp.h[1], k2 = (float)kp.h[2], k3 = (float)kp.h[3];
    float v0 = (float)vp.h[0], v1 = (float)vp.h[1], v2 = (float)vp.h[2], v3 = (float)vp.h[3];
    #pragma unroll
    for (int qh = 0; qh < 16; qh++) {
      float s = Qsh[qh][lane*4+0]*k0 + Qsh[qh][lane*4+1]*k1 + Qsh[qh][lane*4+2]*k2 + Qsh[qh][lane*4+3]*k3;
      #pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) s += __shfl_xor_sync(0xFFFFFFFFull, s, sh);
      float nm = fmaxf(m[qh], s);
      float sf = exp2f((m[qh] - nm) * LOG2E);
      float w = exp2f((s - nm) * LOG2E);
      m[qh] = nm;
      l[qh] = l[qh] * sf + w;
      o[qh][0] = o[qh][0] * sf + w * v0;
      o[qh][1] = o[qh][1] * sf + w * v1;
      o[qh][2] = o[qh][2] * sf + w * v2;
      o[qh][3] = o[qh][3] * sf + w * v3;
    }
  }
  // Merge the 8 warps inside shared memory!
  __shared__ float sm[8][16], sl[8][16];
  __shared__ float so[8][16][4];
  // Merge head by head to keep LDS tiny
  for (int qh = 0; qh < 16; qh++) {
    if (lane == 0) { sm[warp][qh] = m[qh]; sl[warp][qh] = l[qh]; }
  }
  __syncthreads();
  float* oa = pacc + (int64_t)split * Q_DIM + hb * HD;
  float* pmw = pm + (int64_t)split * HEADS + hb;
  float* plw = pl + (int64_t)split * HEADS + hb;
  for (int qh = 0; qh < 16; qh++) {
    float gm = -1e30f;
    for (int w = 0; w < 8; w++) gm = fmaxf(gm, sm[w][qh]);
    float wt = exp2f((m[qh] - gm) * LOG2E);
    // Reduce o[qh][0..3] across warps via sh_o
    __shared__ float sh_o[8][128];
    sh_o[warp][lane*4+0] = o[qh][0] * wt;
    sh_o[warp][lane*4+1] = o[qh][1] * wt;
    sh_o[warp][lane*4+2] = o[qh][2] * wt;
    sh_o[warp][lane*4+3] = o[qh][3] * wt;
    __syncthreads();
    if (warp == 0) {
      float den = 0.f;
      for (int w = 0; w < 8; w++) den += sl[w][qh] * exp2f((sm[w][qh] - gm) * LOG2E);
      if (lane == 0) { pmw[qh] = gm; plw[qh] = den; }
      for (int j = 0; j < 4; j++) {
        float acc = 0.f;
        for (int w = 0; w < 8; w++) acc += sh_o[w][lane*4+j];
        oa[qh * HD + lane*4 + j] = acc;
      }
    }
    __syncthreads();
  }
  (void)so;
}

int main() {
  const int MAX_KEYS = 81920 + 256;
  const int NUM_PAGES = (MAX_KEYS + 255) / 256;
  std::vector<int> hpt(NUM_PAGES);
  for (int i = 0; i < NUM_PAGES; i++) hpt[i] = i; // could permute to stress paging!
  for (int i = 0; i < NUM_PAGES - 1; i += 2) std::swap(hpt[i], hpt[i + 1]); // scrambled page table!

  std::vector<float> hQ(256 * Q_DIM);
  std::vector<_Float16> hK((size_t)NUM_PAGES * 256 * KV_DIM), hV((size_t)NUM_PAGES * 256 * KV_DIM);
  for (size_t i=0;i<hQ.size();i++) hQ[i] = std::sin(i * 0.013f) * 2.0f;
  for (size_t i=0;i<hK.size();i++) hK[i] = (_Float16)(std::cos(i * 0.007f) * 1.0f);
  for (size_t i=0;i<hV.size();i++) hV[i] = (_Float16)(std::sin(i * 0.011f) * 1.0f);

  float *dQ, *dpacc, *dpm, *dpl, *dref, *dout;
  _Float16 *dK, *dV;
  int *dpt, *dpos;
  CK(hipMalloc(&dQ, hQ.size()*4));
  CK(hipMalloc(&dK, hK.size()*2));
  CK(hipMalloc(&dV, hV.size()*2));
  CK(hipMalloc(&dpt, hpt.size()*4));
  CK(hipMalloc(&dpos, 4));
  CK(hipMalloc(&dpacc, (size_t)32 * 256 * Q_DIM * 4));
  CK(hipMalloc(&dpm, (size_t)32 * 256 * HEADS * 4));
  CK(hipMalloc(&dpl, (size_t)32 * 256 * HEADS * 4));
  CK(hipMalloc(&dref, 256 * Q_DIM * 4));
  CK(hipMalloc(&dout, 256 * Q_DIM * 4));
  CK(hipMemcpy(dQ, hQ.data(), hQ.size()*4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dK, hK.data(), hK.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dV, hV.data(), hV.size()*2, hipMemcpyHostToDevice));
  CK(hipMemcpy(dpt, hpt.data(), hpt.size()*4, hipMemcpyHostToDevice));

  hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

  auto time_fn = [&](auto fn, int reps) -> double {
    fn(); CK(hipDeviceSynchronize());
    CK(hipEventRecord(e0)); for (int r=0;r<reps;r++) fn(); CK(hipEventRecord(e1));
    CK(hipEventSynchronize(e1)); float ms=0; CK(hipEventElapsedTime(&ms, e0, e1));
    return ms / reps;
  };
  auto max_rel = [&](int T) -> double {
    std::vector<float> a(T*Q_DIM), b(T*Q_DIM);
    CK(hipMemcpy(a.data(), dref, T*Q_DIM*4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(), dout, T*Q_DIM*4, hipMemcpyDeviceToHost));
    double mx = 0, ma = 0;
    for (int i=0;i<T*Q_DIM;i++) { double d=fabs(a[i]-b[i]); ma=fmax(ma,d); mx=fmax(mx, fabs(a[i])); }
    return ma / fmax(mx, 1e-12);
  };

  // Prefill T=256 (13 full layers + 39 sliding)
  for (int pos0 : {0, 8000, 32768, 81920}) {
    CK(hipMemcpy(dpos, &pos0, 4, hipMemcpyHostToDevice));
    int T = 256, wphys = 0, S1 = 1;
    double mr = time_fn([&](){ attn_ref_sk<<<(T*2+7)/8,256>>>(dQ,dK,dV,dpt,dref,dpm,dpl,dpos,T,wphys,S1); }, 3);
    double ms1 = time_fn([&](){ attn_flash_shared_kv<64><<<dim3((T/8)*2, 1),256>>>(dQ,dK,dV,dpt,dout,dpm,dpl,dpos,T,wphys,1); }, 5);
    double rel1 = max_rel(T);
    double ms2 = time_fn([&](){
      attn_flash_shared_kv<64><<<dim3((T/8)*2, 2),256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,T,wphys,2);
      attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dout,T,2);
    }, 5);
    double rel2 = max_rel(T);
    std::printf("[PREFILL T=256 FULL pos=%6d] ref=%.3fms | sharedS1=%.3fms (%.2fx, rel=%.2e) | sharedS2=%.3fms (%.2fx, rel=%.2e) | 13L=%.1fms\n",
                pos0, mr, ms1, mr/ms1, rel1, ms2, mr/ms2, rel2, 13.0*std::min(ms1,ms2));
  }
  // Verify T=16 (full layers)
  for (int pos0 : {2048, 8000, 32768, 81920}) {
    CK(hipMemcpy(dpos, &pos0, 4, hipMemcpyHostToDevice));
    int T = 16, wphys = 0;
    double mr = time_fn([&](){
      attn_ref_sk<<<(T*2*32+7)/8,256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,T,wphys,32);
      attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dref,T,32);
    }, 5);
    double ms16 = time_fn([&](){
      attn_flash_shared_kv<64><<<dim3((T/8)*2, 16),256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,T,wphys,16);
      attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dout,T,16);
    }, 10);
    double rel16 = max_rel(T);
    double ms32 = time_fn([&](){
      attn_flash_shared_kv<64><<<dim3((T/8)*2, 32),256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,T,wphys,32);
      attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dout,T,32);
    }, 10);
    double rel32 = max_rel(T);
    std::printf("[VERIFY  T=16  FULL pos=%6d] ref=%.3fms | sharedS16=%.3fms (%.2fx, rel=%.2e) | sharedS32=%.3fms (%.2fx, rel=%.2e) | 13L=%.1fms\n",
                pos0, mr, ms16, mr/ms16, rel16, ms32, mr/ms32, rel32, 13.0*std::min(ms16,ms32));
  }
  // Decode T=1 (full layers)
  for (int pos0 : {2048, 8000, 32768, 81920}) {
    CK(hipMemcpy(dpos, &pos0, 4, hipMemcpyHostToDevice));
    int T = 1, wphys = 0;
    double mr = time_fn([&](){
      attn_ref_sk<<<(T*2*32+7)/8,256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,T,wphys,32);
      attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dref,T,32);
    }, 10);
    double mt1 = time_fn([&](){
      attn_decode_t1_paged<<<dim3(2, 32),256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,wphys,32);
      attn_merge<<<HEADS,128>>>(dpacc,dpm,dpl,dout,1,32);
    }, 15);
    double relt1 = max_rel(1);
    std::printf("[DECODE  T=1   FULL pos=%6d] ref=%.3fms | gqa1_S32=%.3fms (%.2fx, rel=%.2e) | 13L=%.2fms\n",
                pos0, mr, mt1, mr/mt1, relt1, 13.0*mt1);
  }
  return 0;
}
