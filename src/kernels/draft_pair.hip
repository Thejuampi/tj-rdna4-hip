// Two independent 16-token tiles. Keep each slot's entire set of planes
// contiguous so the original finish, convolution and attention can run
// unchanged, including their token-zero and end-of-block boundaries.
namespace draft_pair {
using namespace draft_fast;
struct Acc { float8 a, b; };
struct Bank { Tile a, b; };

__device__ __forceinline__ void accumulate(const Bank& bank, const Fragments& f,
                                           int c, int h, Acc& acc) {
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    visit64<half8>(f.hdr, f.codes[j], j, [&](int u, half8 weight) {
      int k = 8*j + col(c, 2*(u&3)+h);
      acc.a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank.a[c][k], weight, acc.a);
      acc.b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank.b[c][k], weight, acc.b);
      if (u & 1) __builtin_amdgcn_sched_barrier(0);
    });
  }
}

template<bool Ffn>
__device__ __forceinline__ Acc partition(const half8* x, const Group* w, const Group* up,
    int rb, int nsb, int begin, int end, Acc& u, Bank (&tile)[2]) {
  int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  Acc g{};
  #pragma unroll 1
  for (int sb = begin; sb < end; ++sb) {
    auto& bank = tile[sb & 1];
    Fragments f(w[rb*nsb+sb], lane);
    stage(bank.a, x + sb*32, nsb*32, lane, wave);
    stage(bank.b, x + sb*32 + 16*nsb*32, nsb*32, lane, wave);
    lc::lds_barrier();
    accumulate(bank, f, lane&15, lane>>4, g);
    if constexpr (Ffn) {
      Fragments fu(up[rb*nsb+sb], lane);
      accumulate(bank, fu, lane&15, lane>>4, u);
    }
  }
  return g;
}

__device__ __forceinline__ void project(const half8* x, const Group* w, float* y, int slot_stride,
                                         int rb0, int rows, int nsb, int begin, int end) {
  __shared__ Bank tile[2];
  int rb = rb0 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  Acc unused{};
  Acc sum = partition<false>(x, w, nullptr, rb, nsb, begin, end, unused, tile);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int j = ((lane>>4)*8+i)*rows + rb*16 + (lane&15);
    y[j] = sum.a[i];
    y[slot_stride+j] = sum.b[i];
  }
}
} // namespace draft_pair

extern "C" __global__ void draft_qkv32_pair(const half8* x, const draft_fast::Group* q,
    const draft_fast::Group* k, const draft_fast::Group* v, float* parts) {
  auto p = draft_fast::qkv_span(blockIdx.x);
  draft_pair::project(x, p.matrix == 0 ? q : p.matrix == 1 ? k : v, parts+p.plane,
                      8*draft_fast::nq + 52*draft_fast::nk, p.rb0, p.rows, 26, p.begin, p.end);
}

extern "C" __global__ void draft_out32_pair(const half8* x, const draft_fast::Group* w,
                                             float* parts, unsigned nsb) {
  unsigned s = blockIdx.z;
  draft_pair::project(x, w, parts+s*16*H_DIM, 8*16*H_DIM, blockIdx.x*8, H_DIM, nsb,
                      s*nsb/8, (s+1)*nsb/8);
}

extern "C" __global__ void draft_gate_up32_pair(const half8* x, const draft_fast::Group* gate,
    const draft_fast::Group* up, _Float16* y) {
  using namespace draft_pair;
  __shared__ Bank tile[2];
  int rb = blockIdx.x*8 + (threadIdx.x>>5), lane = threadIdx.x&31;
  Acc u0{}, u1{};
  Acc g0 = partition<true>(x, gate, up, rb, 26, 0, 13, u0, tile);
  Acc g1 = partition<true>(x, gate, up, rb, 26, 13, 26, u1, tile);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int j = ((lane>>4)*8+i)*r6::ffn_dim + rb*16 + (lane&15);
    auto silu = [](float g, float u) { return (_Float16)((g/(1.0f + expf(-g))) * u); };
    y[j] = silu(g0.a[i]+g1.a[i], u0.a[i]+u1.a[i]);
    y[16*r6::ffn_dim+j] = silu(g0.b[i]+g1.b[i], u0.b[i]+u1.b[i]);
  }
}

// Reuse the exact draft IQ4_XS unpacking, suppressing both anchor stores.
extern "C" __global__ void draft_head_iq4_xs_pair(const half8* x, const uint16_t* w, float* logits) {
  using namespace draft_pair;
  __shared__ Bank tile[2];
  __shared__ half2v lut[256];
  int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int c = lane & 15, h = lane >> 4, rb = blockIdx.x*8 + wave;
  int row = rb*16+c;
  const uint16_t* base = w + min(rb, vocab/16-1)*26*(68*16);
  lut[threadIdx.x] = iq_pair(threadIdx.x);
  Acc acc{};
  #pragma unroll 1
  for (int sb = 0; sb < 26; ++sb) {
    auto& bank = tile[sb & 1];
    const uint16_t* p = base + sb*(68*16);
    IQHeader hdr = iq_header(p, c);
    uint16_t words[8][4];
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) words[ib][j] = p[(4+ib*8+h*4+j)*16+c];
    }
    auto load = [&](Tile& t, const half8* src) {
      t[wave][col(wave,lane)] = src[max(wave,1)*(H_DIM/8)];
      t[wave+8][col(wave+8,lane)] = src[(wave+8)*(H_DIM/8)];
    };
    load(bank.a, x + sb*32 + lane);
    load(bank.b, x + sb*32 + lane + 16*(H_DIM/8));
    lc::lds_barrier();
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
      half8 lo, hi;
      iq32(words[ib], hdr, ib, lut, lo, hi);
      auto step = [&](int k, half8 a) {
        int j = (ib/2)*8 + col(c, (ib&1)*4+h+k);
        acc.a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank.a[c][j], a, acc.a);
        acc.b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(bank.b[c][j], a, acc.b);
      };
      step(0, lo);
      step(2, hi);
      if (ib & 1) __builtin_amdgcn_sched_barrier(0);
    }
  }
  if (row < vocab) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int t = h*8+i;
      if (t) {
        logits[t*vocab+row] = acc.a[i];
        logits[(16+t)*vocab+row] = acc.b[i];
      }
    }
  }
}

// Each BF16 high/residual pair must be accumulated in that order.
extern "C" __global__ void draft_bf16_conv_pair(const draft_bf16x8* __restrict__ tiles,
                                                const draft_bf16x8* __restrict__ w,
                                                float* __restrict__ part) {
  int lane = threadIdx.x & 31, rb = blockIdx.x*8 + (threadIdx.x >> 5);
  int split = blockIdx.z, k0 = split*32;
  float8 acc[2] = {};
  #pragma unroll 4
  for (int u = k0; u < k0+32; ++u) {
    auto a = w[(rb*(H_DIM/16) + u)*32 + lane];
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      auto* b = tiles + s*2*16*(H_DIM/8) + u*64 + lane;
      acc[s] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b[0], a, acc[s]);
      acc[s] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b[32], a, acc[s]);
    }
  }
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int t = s*16 + (lane>>4)*8 + i;
      part[(split*32+t)*1664 + rb*16 + (lane&15)] = acc[s][i];
    }
  }
}

// The two independent partial arrays are contiguous, while the pick arrays
// leave their anchor rows unused. Finish both reductions in one grid.
extern "C" __global__ void draft_pick_final_pair(const raw_pick::Pick* parts,
                                                 int* ids, float* values) {
  int row = blockIdx.y*16 + blockIdx.x + 1;
  int offset = (blockIdx.y*15 + blockIdx.x)*draft_fast::picks;
  raw_pick::Pick p{};
  if (threadIdx.x < draft_fast::picks) p = parts[offset+threadIdx.x];
  raw_pick::reduce<true>(p, nullptr, ids+row, values+row);
}
