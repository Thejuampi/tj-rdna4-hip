// Benchmark & verify NATIVELY TRANSPOSED paged V layout:
//   full_k: [num_pages][PAGE_TOKENS=256][KV_DIM=256] fp16
//   full_v: [num_pages][KVH=2][HD=128][PAGE_TOKENS=256] fp16  <-- Vt stored natively!
// ZERO global vt scratch buffer, ZERO kv_transpose_vt2 kernel, ZERO inter-warp barriers!
// Single half8 coalesced load for K AND single half8 coalesced load for Vt!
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
static constexpr int PAGE_SHIFT = 8; // 256 tokens/page
static constexpr int PAGE_MASK = 255;
static constexpr float ATTN_SCALE = 0.08838834764831845f;
static constexpr float LOG2E = 1.4426950408889634f;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__global__ void attn_ref_sk(const float* __restrict__ Q, const _Float16* __restrict__ Kb,
                            const _Float16* __restrict__ Vb, const int* __restrict__ ptable,
                            float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
                            const int* pos0p, int T, int S) {
  __shared__ _Float16 Psh[8 * 16 * 64];
  int tid = threadIdx.x, warp = (int)blockIdx.x * 8 + (tid >> 5);
  int lane = tid & 31, c = lane & 15, h = lane >> 4;
  int split = warp % S, tk = warp / S, kv = tk & 1, tok = tk >> 1;
  if (tok >= T) return;
  int hb = kv * 16, pos0 = *pos0p, p = pos0 + tok;
  int lo = 0, hi = p, vis = hi - lo + 1, chunk = (vis + S - 1) / S;
  int clo = lo + split * chunk, chi = min(hi, clo + chunk - 1);
  float8 accO[8]; for (int d=0;d<8;d++) accO[d]={};
  float m[8], l[8]={}; for (int i=0;i<8;i++) m[i]=-1e30f;
  if (chi >= clo) {
    half8 Qf[8];
    const float* qrow = Q + (int64_t)tok*Q_DIM + (hb+c)*HD;
    #pragma unroll
    for (int u=0;u<8;u++) { int kp=u*16+h*8; float4 fa=*(const float4*)(qrow+kp), fb=*(const float4*)(qrow+kp+4);
      Qf[u]={(_Float16)fa.x,(_Float16)fa.y,(_Float16)fa.z,(_Float16)fa.w,(_Float16)fb.x,(_Float16)fb.y,(_Float16)fb.z,(_Float16)fb.w}; }
    const _Float16 *Kb_kv = Kb + kv*HD, *Vb_kv = Vb + kv*HD;
    _Float16* Psh_w = Psh + (tid>>5)*16*64;
    for (int kb0 = clo & ~63; kb0 <= chi; kb0 += 64) {
      float8 accS[4]; for (int nt=0;nt<4;nt++) accS[nt]={};
      int64_t koff[4];
      for (int nt=0;nt<4;nt++){ int key=min(max(kb0+nt*16+c,clo),chi); koff[nt]=(((int64_t)ptable[key>>8]<<8)+(key&255))*KV_DIM; }
      #pragma unroll
      for (int u=0;u<8;u++){ int kp=u*16+h*8;
        #pragma unroll
        for (int nt=0;nt<4;nt++){ half8 Kf=*(const half8*)(Kb_kv+koff[nt]+kp); accS[nt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u],Kf,accS[nt]); } }
      for (int nt=0;nt<4;nt++){ int key=kb0+nt*16+c; bool v=(key>=clo)&&(key<=chi); for (int i=0;i<8;i++) accS[nt][i]=v?accS[nt][i]*ATTN_SCALE:-1e30f; }
      float bmax[8]; for (int i=0;i<8;i++){ float v=fmaxf(fmaxf(accS[0][i],accS[1][i]),fmaxf(accS[2][i],accS[3][i]));
        for (int off=1;off<16;off<<=1) v=fmaxf(v,__shfl_xor_sync(0xFFFFFFFFull,v,off)); bmax[i]=v; }
      float sf[8]; for (int i=0;i<8;i++){ float nm=fmaxf(m[i],bmax[i]); sf[i]=exp2f((m[i]-nm)*LOG2E); m[i]=nm; l[i]*=sf[i]; }
      for (int d=0;d<8;d++) for (int i=0;i<8;i++) accO[d][i]*=sf[i];
      for (int nt=0;nt<4;nt++) for (int i=0;i<8;i++){ float p_=exp2f((accS[nt][i]-m[i])*LOG2E), ss=p_;
        for (int off=1;off<16;off<<=1) ss+=__shfl_xor_sync(0xFFFFFFFFull,ss,off); l[i]+=ss; Psh_w[(h*8+i)*64+nt*16+c]=(_Float16)p_; }
      __syncwarp();
      for (int kt=0;kt<4;kt++){ int kp=kt*16+h*8; int64_t voff[8];
        for (int j=0;j<8;j++){ int key=min(max(kb0+kp+j,clo),chi); voff[j]=(((int64_t)ptable[key>>8]<<8)+(key&255))*KV_DIM; }
        half8 Pf=*(const half8*)&Psh_w[c*64+kp];
        for (int dt=0;dt<8;dt++){ half8 Vf; for (int j=0;j<8;j++) Vf[j]=Vb_kv[voff[j]+dt*16+c];
          accO[dt]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf,Vf,accO[dt]); } }
      __syncwarp();
    }
  }
  if (S==1){ float* od=pacc+(int64_t)tok*Q_DIM+hb*HD;
    for (int d=0;d<8;d++) for (int i=0;i<8;i++) od[(h*8+i)*HD+d*16+c]=(l[i]>0.f)?accO[d][i]/l[i]:0.f; return; }
  float* oa=pacc+((int64_t)split*T+tok)*Q_DIM+hb*HD;
  for (int d=0;d<8;d++) for (int i=0;i<8;i++) oa[(h*8+i)*HD+d*16+c]=accO[d][i];
  if (c==0){ float *pmw=pm+((int64_t)split*T+tok)*HEADS+hb, *plw=pl+((int64_t)split*T+tok)*HEADS+hb;
    for (int i=0;i<8;i++){ pmw[h*8+i]=m[i]; plw[h*8+i]=l[i]; } }
}

// NATIVELY TRANSPOSED V PAGE: Vt_pool[ppage][kv][dim][off_0_255]
// Zero inter-warp barriers (__syncwarp only!), single half8 K load, single half8 Vt load!
// Note: when a split crosses a 256-token page boundary, kb0 is 64-aligned so EVERY 64-key
// tile [kb0, kb0+63] lies 100% INSIDE A SINGLE 256-TOKEN PAGE! (1 ptable lookup per 64 keys!)
__global__ void attn_paged_vt_sk(const float* __restrict__ Q,
                                 const _Float16* __restrict__ Kb,
                                 const _Float16* __restrict__ Vtp,
                                 const int* __restrict__ ptable,
                                 float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
                                 const int* pos0p, int T, int S) {
  __shared__ _Float16 Psh[8 * 16 * 64];
  int tid = threadIdx.x;
  int warp = (int)blockIdx.x * 8 + (tid >> 5);
  int lane = tid & 31, c = lane & 15, h = lane >> 4;
  int split = warp % S, tk = warp / S, kv = tk & 1, tok = tk >> 1;
  if (tok >= T) return;
  int hb = kv * 16, pos0 = *pos0p, p = pos0 + tok;
  int lo = 0, hi = p, vis = hi - lo + 1, chunk = (vis + S - 1) / S;
  int clo = lo + split * chunk, chi = min(hi, clo + chunk - 1);

  float8 accO[8];
  #pragma unroll
  for (int d = 0; d < 8; d++) accO[d] = {};
  float m[8], l[8] = {};
  #pragma unroll
  for (int i = 0; i < 8; i++) m[i] = -1e30f;

  if (chi >= clo) {
    half8 Qf[8];
    const float* qrow = Q + (int64_t)tok * Q_DIM + (hb + c) * HD;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      int kp = u * 16 + h * 8;
      float4 fa = *(const float4*)(qrow + kp), fb = *(const float4*)(qrow + kp + 4);
      Qf[u] = {(_Float16)fa.x, (_Float16)fa.y, (_Float16)fa.z, (_Float16)fa.w,
               (_Float16)fb.x, (_Float16)fb.y, (_Float16)fb.z, (_Float16)fb.w};
    }
    _Float16* Psh_w = Psh + (tid >> 5) * 16 * 64;
    for (int kb0 = clo & ~63; kb0 <= chi; kb0 += 64) {
      // Because PAGE=256 is a multiple of 64, ALL 64 keys [kb0, kb0+63] share ONE physical page!
      int ppage = ptable[kb0 >> PAGE_SHIFT];
      int page_off = kb0 & PAGE_MASK; // 0, 64, 128, or 192
      const _Float16* K_tile = Kb + (((int64_t)ppage << PAGE_SHIFT) + page_off) * KV_DIM + kv * HD;
      const _Float16* Vt_tile = Vtp + (((int64_t)ppage * 2 + kv) * HD) * 256 + page_off;

      float8 accS[4];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) accS[nt] = {};
      bool full_tile = (kb0 >= clo) && (kb0 + 63 <= chi);
      if (full_tile) {
        #pragma unroll
        for (int u = 0; u < 8; u++) {
          int kp = u * 16 + h * 8;
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            half8 Kf = *(const half8*)(K_tile + (nt * 16 + c) * KV_DIM + kp);
            accS[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf, accS[nt]);
          }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
          #pragma unroll
          for (int i = 0; i < 8; i++) accS[nt][i] *= ATTN_SCALE;
      } else {
        int off_c[4];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          int key = min(max(kb0 + nt * 16 + c, clo), chi);
          off_c[nt] = (key & PAGE_MASK) - page_off;
        }
        #pragma unroll
        for (int u = 0; u < 8; u++) {
          int kp = u * 16 + h * 8;
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            half8 Kf = *(const half8*)(K_tile + off_c[nt] * KV_DIM + kp);
            accS[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Qf[u], Kf, accS[nt]);
          }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          int key = kb0 + nt * 16 + c;
          bool v = (key >= clo) && (key <= chi);
          #pragma unroll
          for (int i = 0; i < 8; i++) accS[nt][i] = v ? accS[nt][i] * ATTN_SCALE : -1e30f;
        }
      }

      float bmax[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        float v = fmaxf(fmaxf(accS[0][i], accS[1][i]), fmaxf(accS[2][i], accS[3][i]));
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
      for (int nt = 0; nt < 4; nt++)
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          float p_ = exp2f((accS[nt][i] - m[i]) * LOG2E);
          float ss = p_;
          #pragma unroll
          for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xFFFFFFFFull, ss, off);
          l[i] += ss;
          Psh_w[(h * 8 + i) * 64 + nt * 16 + c] = (_Float16)p_;
        }
      __syncwarp();
      // PV: SINGLE coalesced half8 load directly from native Vt page! (ZERO global transpose!)
      #pragma unroll
      for (int dt = 0; dt < 8; dt++) {
        const _Float16* Vt_row = Vt_tile + (dt * 16 + c) * 256;
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
          int kp = kt * 16 + h * 8;
          half8 Pf = *(const half8*)&Psh_w[c * 64 + kp];
          half8 Vf = *(const half8*)(Vt_row + kp);
          accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Pf, Vf, accO[dt]);
        }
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

__global__ void attn_merge(const float* pacc, const float* pm, const float* pl, float* out, int T, int S) {
  int tok = blockIdx.x >> 5, head = blockIdx.x & 31, d = threadIdx.x;
  float gm = -1e30f;
  for (int s=0;s<S;s++) gm = fmaxf(gm, pm[((int64_t)s*T+tok)*HEADS+head]);
  float acc=0.f, den=0.f;
  for (int s=0;s<S;s++){ int64_t b=((int64_t)s*T+tok)*HEADS+head; float w=exp2f((pm[b]-gm)*LOG2E);
    acc+=w*pacc[((int64_t)s*T+tok)*Q_DIM+head*HD+d]; den+=w*pl[b]; }
  out[(int64_t)tok*Q_DIM+head*HD+d] = (den>0.f)?acc/den:0.f;
}

int main() {
  const int MAX_KEYS = 81920 + 256;
  const int NP = (MAX_KEYS + 255) / 256;
  std::vector<int> hpt(NP);
  for (int i=0;i<NP;i++) hpt[i]=i;
  for (int i=0;i<NP-1;i+=2) std::swap(hpt[i], hpt[i+1]);

  std::vector<float> hQ(256*Q_DIM);
  std::vector<_Float16> hK((size_t)NP*256*KV_DIM), hV((size_t)NP*256*KV_DIM), hVt((size_t)NP*2*HD*256);
  for (size_t i=0;i<hQ.size();i++) hQ[i] = std::sin(i*0.013f)*2.f;
  for (int pp=0;pp<NP;pp++) for (int t=0;t<256;t++) for (int kv=0;kv<2;kv++) for (int d=0;d<128;d++) {
    int64_t idx = (((int64_t)pp*256+t)*2+kv)*128+d;
    _Float16 kv_v = (_Float16)(std::cos(idx*0.007f));
    _Float16 vv_v = (_Float16)(std::sin(idx*0.011f));
    hK[idx] = kv_v; hV[idx] = vv_v;
    hVt[(((int64_t)pp*2+kv)*HD+d)*256 + t] = vv_v;
  }

  float *dQ,*dpacc,*dpm,*dpl,*dref,*dout; _Float16 *dK,*dV,*dVt; int *dpt,*dpos;
  CK(hipMalloc(&dQ,hQ.size()*4)); CK(hipMalloc(&dK,hK.size()*2)); CK(hipMalloc(&dV,hV.size()*2)); CK(hipMalloc(&dVt,hVt.size()*2));
  CK(hipMalloc(&dpt,hpt.size()*4)); CK(hipMalloc(&dpos,4));
  CK(hipMalloc(&dpacc,(size_t)32*256*Q_DIM*4)); CK(hipMalloc(&dpm,(size_t)32*256*HEADS*4)); CK(hipMalloc(&dpl,(size_t)32*256*HEADS*4));
  CK(hipMalloc(&dref,256*Q_DIM*4)); CK(hipMalloc(&dout,256*Q_DIM*4));
  CK(hipMemcpy(dQ,hQ.data(),hQ.size()*4,hipMemcpyHostToDevice));
  CK(hipMemcpy(dK,hK.data(),hK.size()*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dV,hV.data(),hV.size()*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dVt,hVt.data(),hVt.size()*2,hipMemcpyHostToDevice));
  CK(hipMemcpy(dpt,hpt.data(),hpt.size()*4,hipMemcpyHostToDevice));

  hipEvent_t e0,e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  auto time_fn = [&](auto fn, int reps) -> double {
    fn(); CK(hipDeviceSynchronize());
    CK(hipEventRecord(e0)); for (int r=0;r<reps;r++) fn(); CK(hipEventRecord(e1));
    CK(hipEventSynchronize(e1)); float ms=0; CK(hipEventElapsedTime(&ms,e0,e1)); return ms/reps;
  };
  auto max_rel = [&](int T) -> double {
    std::vector<float> a(T*Q_DIM), b(T*Q_DIM);
    CK(hipMemcpy(a.data(),dref,T*Q_DIM*4,hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(),dout,T*Q_DIM*4,hipMemcpyDeviceToHost));
    double mx=0, ma=0; for (int i=0;i<T*Q_DIM;i++){ ma=fmax(ma,fabs(a[i]-b[i])); mx=fmax(mx,fabs(a[i])); }
    return ma/fmax(mx,1e-12);
  };

  std::printf("=== NATIVELY TRANSPOSED PAGED V (ZERO global transpose, ZERO vt scratch!) ===\n");
  for (int pos0 : {0, 8000, 32768, 81920}) {
    CK(hipMemcpy(dpos,&pos0,4,hipMemcpyHostToDevice));
    int T=256;
    double mr = time_fn([&](){ attn_ref_sk<<<(T*2+7)/8,256>>>(dQ,dK,dV,dpt,dref,dpm,dpl,dpos,T,1); }, 3);
    double mvt = time_fn([&](){ attn_paged_vt_sk<<<(T*2+7)/8,256>>>(dQ,dK,dVt,dpt,dout,dpm,dpl,dpos,T,1); }, 5);
    double rel = max_rel(T);
    std::printf("[PREFILL T=256 pos=%6d] ref=%.3fms | nativeVt=%.3fms (%.2fx, rel=%.2e) | 13L=%.1fms (vs ref %.1fms)\n",
                pos0, mr, mvt, mr/mvt, rel, 13.0*mvt, 13.0*mr);
  }
  for (int pos0 : {2048, 8000, 32768, 81920}) {
    CK(hipMemcpy(dpos,&pos0,4,hipMemcpyHostToDevice));
    int T=16;
    double mr = time_fn([&](){ attn_ref_sk<<<(T*2*32+7)/8,256>>>(dQ,dK,dV,dpt,dpacc,dpm,dpl,dpos,T,32); attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dref,T,32); }, 5);
    double mvt = time_fn([&](){ attn_paged_vt_sk<<<(T*2*32+7)/8,256>>>(dQ,dK,dVt,dpt,dpacc,dpm,dpl,dpos,T,32); attn_merge<<<T*HEADS,128>>>(dpacc,dpm,dpl,dout,T,32); }, 10);
    double rel = max_rel(T);
    std::printf("[VERIFY  T=16  pos=%6d] ref=%.3fms | nativeVt=%.3fms (%.2fx, rel=%.2e) | 13L=%.1fms (vs ref %.1fms)\n",
                pos0, mr, mvt, mr/mvt, rel, 13.0*mvt, 13.0*mr);
  }
  return 0;
}
