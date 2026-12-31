// CPU lane replay for the GGUF DFlash proposal. Host fmaf and libm model
// the same ordered operations on both sides, not the hardware WMMA units.
#include "gguf_reader.h"
#include "kernels/draft_inject.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using std::min;
using std::max;
using namespace rdna4;
using half = _Float16;
using half2v = half __attribute__((ext_vector_type(2)));
using half8 = half __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
using vu4 = uint32_t __attribute__((ext_vector_type(4)));
using draft_f32x4 = float __attribute__((ext_vector_type(4)));
using float4 = draft_f32x4;
struct uint2 { uint32_t x, y; };
struct Dim { int x, y, z; } threadIdx{}, blockIdx{};
constexpr int H_DIM = 6656, Q_DIM = 4096;
constexpr float ATTN_SCALE = 0.08838834764831845f, LOG2E = 1.4426950408889634f;
constexpr float guard = -223344.f;
#define CHECK(c) do { if (!(c)) throw std::runtime_error(std::to_string(__LINE__) + ": " #c); } while (0)

template<class T> void same(T a, T b) {
  if (std::memcmp(&a, &b, sizeof a)) {
    std::fprintf(stderr, "mismatch %a vs %a, block %d,%d,%d thread %d\n",
                 double(a), double(b), blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x);
    throw std::runtime_error("bit mismatch");
  }
}

uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
  uint64_t source = (uint64_t(hi)<<32) | lo;
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) out |= uint32_t((source >> (8*((sel >> (8*i)) & 7))) & 255) << (8*i);
  return out;
}
half2v half_fma(half2v a, half2v b, half2v c) {
  return {half(fmaf(a[0], b[0], c[0])), half(fmaf(a[1], b[1], c[1]))};
}

float dots[8][516][32], merged[16*Q_DIM];
int calls[8], call, pass;
float cpu_dot(float v) {
  int wave = threadIdx.x/32, lane = threadIdx.x%32;
  CHECK(call < 516);
  float* a = dots[wave][call++];
  if (!pass) a[lane] = v;
  return pass ? a[0] : 0.f;
}

// Record both K8 halves of every output row, then consume the complete
// K16 tile. Check *every* activation fragment against the plain input
// before using its token-transposed copy for vectorized CPU fma.
constexpr int max_k = 19968;
alignas(32) half operands[2][128][max_k], activation[32*max_k];
float8 columns[max_k][4];
int start_k, width;
bool head, paired, dual;
int active_rows = 16;
float8 cpu_wmma(half8 a, half8 b, float8 acc) {
  int t = threadIdx.x & 15, side = (threadIdx.x/16)&1, row = (threadIdx.x/32)*16 + t;
  // The fused gate/up visits both weights for each K256.
  int step = dual ? call/2 : call, slot = dual ? call%2 : 0;
  int matrix = paired ? (step/16)&1 : 0;
  int k0 = start_k + 16*(paired ? (step/32)*16 + step%16 : step), k = k0 + side*8;
  ++call;
  CHECK(k0+16 <= width);
  if (!pass) {
    std::memcpy(&operands[matrix][row][k], &b, sizeof b);
    return acc;
  }
  CHECK(!std::memcmp(&a, activation + 16*slot*width + (head ? max(1,t) : min(t,active_rows-1))*width + k, sizeof a));
  CHECK(!std::memcmp(&b, &operands[matrix][row][k], sizeof b));
  for (int i = k0; i < k0+16; ++i) {
    float8 mul = float(operands[matrix][row][i]);
    acc = __builtin_elementwise_fma(columns[i][slot*2+side], mul, acc);
  }
  return acc;
}

namespace r6 { constexpr int ffn_dim = 19968; }
float wave32_sum_xor(float v) {
  static float lanes[32]{};
  lanes[threadIdx.x%32] = v;
  float a[32];
  std::copy_n(lanes, 32, a);
  for (int n = 16; n; n /= 2) for (int i = 0; i < n; ++i) a[i] += a[i+n];
  return a[0];
}
namespace lc { void lds_barrier() {} }
namespace r3 { float keep_f32(float v) { return v; } }
#define __shared__ static
#define __device__
#define __global__
#define __launch_bounds__(...)
#define __forceinline__ inline
#define __builtin_amdgcn_readfirstlane(x) (x)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_perm perm
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 cpu_wmma
#define __builtin_nontemporal_load(x) (*(x))
#define __builtin_elementwise_fma half_fma
#define __builtin_amdgcn_exp2f exp2f
#define __all(x) (x)
// Distinct high/residual markers check both BF16 streams and their order.
using draft_bf16x8 = half8;
float8 bf16_step(half8 x, half8 w, float8 acc) {
  int slot = (call/2)%2, u = blockIdx.z*32 + call/4;
  int lane = threadIdx.x&31, rb = blockIdx.x*8 + (threadIdx.x>>5);
  for (int i = 0; i < 8; ++i) {
    same(x[i], half((u*64 + lane + 32*(call%2) + 7*i)%997 + slot*1000));
    same(w[i], half((rb*416*32 + u*32 + lane + i)%991));
    acc[i] += float(x[i])+float(w[i]);
  }
  ++call;
  return acc;
}
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 bf16_step
#include "draft_replay.inc"
#undef __builtin_elementwise_fma

// Emulate the shared raw_pick first-winner wave ballots over ascending IDs.
namespace raw_pick {
template<bool Final> void reduce(Pick p, Pick* parts, int* ids, float* values) {
  static Pick waves[8];
  int wave = threadIdx.x/32;
  if (threadIdx.x%32 == 0) waves[wave] = {};
  waves[wave].visit(p.score, p.id);
  if (threadIdx.x != 255) return;
  Pick top{};
  for (auto x : waves) top.visit(x.score, x.id);
  if constexpr (Final) { *ids = top.id; *values = top.score; }
  else parts[blockIdx.x] = top;
}
}

namespace {
using namespace draft_fast;
std::mt19937 rng(96731);
float sample() { return (int(rng()%65536)-32768) / 32768.f; }
using Halves = std::vector<half>;
using Floats = std::vector<float>;

// Independent one-head reference, logical positions, no tiling or fast
// exponent path. Contractions follow the unmodified gfx1201 disassembly.
void attention_ref(int pos, int t, int h, const float* q, const half* keys, const half* vals, float* out) {
  int begin = max(0, pos+t-2047), end = pos+16, chunk = (end-begin+7)/8;
  float y[8][128]{}, m[8], z[8]{}, peak = -INFINITY;
  for (int w = 0; w < 8; ++w) {
    m[w] = -INFINITY;
    for (int j = begin+w*chunk; j < min(end, begin+(w+1)*chunk); ++j) {
      int offset = (j%2064)*1024 + (h/4)*128;
      float s[32];
      for (int i = 0; i < 128; i += 4) {
        const half* a = keys+offset+i;
        float v = q[i+1]*a[1];
        v = fmaf(q[i], a[0], v);
        v = fmaf(q[i+2], a[2], v);
        s[i/4] = fmaf(q[i+3], a[3], v);
      }
      for (int n = 16; n; n /= 2) for (int i = 0; i < n; ++i) s[i] += s[i+n];
      float nm = fmaxf(m[w], s[0]*ATTN_SCALE);
      float a = exp2f((m[w]-nm)*LOG2E), b = exp2f(fmaf(s[0], ATTN_SCALE, -nm)*LOG2E);
      z[w] = fmaf(z[w], a, b);
      m[w] = nm;
      for (int i = 0; i < 128; ++i) y[w][i] = fmaf(y[w][i], a, b*vals[offset+i]);
    }
    peak = fmaxf(peak, m[w]);
  }
  for (int i = 0; i < 128; ++i) {
    float sum = 0, weight = 0;
    for (int w = 0; w < 8; ++w) {
      float f = exp2f((m[w]-peak)*LOG2E);
      sum = fmaf(y[w][i], f, sum);
      weight = fmaf(z[w], f, weight);
    }
    out[i] = sum/weight;
  }
}

Halves attention(int pos, int groups = 256) {
  Floats q(16*Q_DIM);
  Halves k(2064*1024), v(k.size()), result(q.size());
  for (auto& x : q) x = 2.f*sample();
  for (auto& x : k) x = half(sample());
  for (auto& x : v) x = half(sample());
  // Stress underflow, tied scores, growing maxima and the ring seam.
  for (int i = 0; i < 128; ++i) {
    q[i] = 1.f;
    q[i+128] = 0.f;
    for (int j = 0; j < 8; ++j) k[j*1024+i] = half((j%2 ? -12 : j)*2);
  }
  for (blockIdx.x = 0; blockIdx.x < groups; ++blockIdx.x) {
    // Gather the per-lane dots, populate shared state, then merge it.
    for (pass = 0; pass < 3; ++pass) {
      for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
        call = 0;
        draft_att_half(q.data(), k.data(), v.data(), result.data(), &pos);
        int w = threadIdx.x/32;
        if (!pass && threadIdx.x%32 == 0) calls[w] = call;
        CHECK(call == calls[w]);
      }
      if (!pass) {
        for (int w = 0; w < 8; ++w) for (int j = 0; j < calls[w]; ++j) {
          float* a = dots[w][j];
          for (int n : {16,8,4,2,1}) for (int i = 0; i < n; ++i) a[i] += a[i+n];
        }
      }
    }
    for (int r = 0; r < 2; ++r) {
      int row = 2*blockIdx.x+r, idx = row*128;
      float ref[128];
      attention_ref(pos, row/32, row%32, q.data()+idx, k.data(), v.data(), ref);
      for (int i = 0; i < 128; ++i) {
        same(ref[i], merged[idx+i]);
        same(half(ref[i]), result[idx+i]);
      }
    }
  }
  std::printf("PASS attention pos=%d: %d FP32 and half outputs, 0 bit differences\n", pos, groups*256);
  return result;
}

void prepare(const Halves& x, int K, bool lm = false) {
  head = lm;
  width = K;
  for (int t = 0; t < 16; ++t) for (int k = 0; k < K; ++k) {
    auto a = x[t*Q_DIM + k%Q_DIM];
    activation[t*K+k] = a;
    columns[k][t/8][t%8] = float(a);
  }
  if (head) for (int k = 0; k < K; ++k) columns[k][0][0] = columns[k][0][1];
}

template<class Launch> void run_tile(int first, int end, Launch launch, bool prime = false) {
  start_k = first*256;
  // Prime the head's lookup table before the first serial lane reads it.
  for (int p = prime ? -1 : 0; p < 2; ++p) {
    pass = p > 0;
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
      call = 0;
      launch();
      CHECK(call == (end-first)*16*(paired ? 2 : 1)*(dual ? 2 : 1));
    }
  }
}

float half_at(const uint8_t* p) {
  half h;
  std::memcpy(&h, p, sizeof h);
  return float(h);
}
void decode_q4(const uint8_t* p, half* dst) {
  float d = half_at(p), m = half_at(p+2);
  auto s = p+4;
  for (int g = 0; g < 8; ++g) {
    int sc = g < 4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    int mn = g < 4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    for (int i = 0; i < 32; ++i) {
      int code = (p[16 + (g/2)*32+i] >> ((g&1)*4)) & 15;
      dst[g*32+i] = half(d*sc*code - m*mn);
    }
  }
}
void decode_iq(const uint8_t* p, half* dst) {
  constexpr int table[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
  for (int g = 0; g < 8; ++g) {
    int low = (p[4+g/2] >> ((g%2)*4))&15, high = (p[2+g/4] >> ((g%4)*2))&3;
    float d = half_at(p)*(low+16*high-32);
    for (int i = 0; i < 16; ++i) {
      int v = p[8+g*16+i];
      dst[g*32+i] = half(d*table[v&15]);
      dst[g*32+i+16] = half(d*table[v>>4]);
    }
  }
}

void check_tile(const GgufTensor& t, int row0, int first, int end, const float* actual, int matrix = 0, float* expected = nullptr) {
  int rows = int(t.dims.at(1));
  half ref[max_k];
  int block_bytes = head ? 136 : 144;
  for (int r = 0; r < min(128, rows-row0); ++r) {
    for (int j = first; j < end; ++j) {
      auto p = t.data + ((row0+r)*(width/256)+j)*block_bytes;
      if (head) decode_iq(p, ref+j*256);
      else decode_q4(p, ref+j*256);
    }
    CHECK(!std::memcmp(ref+first*256, operands[matrix][r]+first*256, (end-first)*256*sizeof(half)));
    float8 sum[2]{};
    for (int k = first*256; k < end*256; ++k) {
      float8 w = float(ref[k]);
      for (int s = 0; s < 2; ++s) sum[s] = __builtin_elementwise_fma(w, columns[k][s], sum[s]);
    }
    for (int i = head ? 1 : 0; i < active_rows; ++i) {
      int idx = i*rows+row0+r;
      if (expected) expected[idx] = sum[i/8][i%8];
      else same(actual[idx], float(sum[i/8][i%8]));
    }
  }
}

std::vector<Group> repack(const GgufTensor& t) {
  std::vector<Group> packed(t.nbytes/sizeof(Group));
  int nsb = int(t.dims[0])/256;
  for (blockIdx.x = 0; blockIdx.x < int(packed.size())/8; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
      draft_repack_q4_k(reinterpret_cast<const vu4*>(t.data), packed.data(), nsb, int(packed.size()));
  return packed;
}

void projections(const GgufFile& model, const Halves& x, int pos) {
  const auto* input = reinterpret_cast<const half8*>(activation);
  const char* names[] = {"attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down"};
  constexpr int splits[] = {8,26,26,8,2,2,8};
  constexpr int offset[] = {0,8*16*4096,8*16*4096+26*16*1024,0,0,2*16*19968,0};
  for (int b = 0; b < 672; ++b) {
    auto span = qkv_span(b);
    int m = b < 256 ? 0 : b < 464 ? 1 : 2;
    int rows = m ? 1024 : 4096, tile = b - (m == 0 ? 0 : m == 1 ? 256 : 464);
    int sk = tile/(rows/128);
    CHECK(span.matrix == m && span.rows == rows && span.rb0 == tile%(rows/128)*8);
    CHECK(span.begin == sk*26/splits[m] && span.end == (sk+1)*26/splits[m]);
    CHECK(span.plane == offset[m]+sk*16*rows);
  }
  Floats parts(16*(8*4096+52*1024), guard);
  int planes = 0;
  for (int l = 0; l < 5; ++l) for (int m = 0; m < 7; ++m) {
    const auto& t = model.require("blk." + std::to_string(l) + "." + names[m] + ".weight");
    CHECK(t.type == GGML_TYPE_Q4_K);
    int rows = int(t.dims.at(1)), K = int(t.dims.at(0)), nsb = K/256;
    prepare(x, K);
    // Walk every row and K split, not just the two edges of a plane.
    if (m == 5) continue; // already checked alongside gate
    auto packed = repack(t);
    if (m == 4) {
      const auto& u = model.require("blk." + std::to_string(l) + ".ffn_up.weight");
      auto up = repack(u);
      Halves act(16*rows);
      paired = true;
      for (int r = 0; r < rows; r += 128) {
        blockIdx = {r/128, 0, 0};
        run_tile(0, nsb, [&] { draft_gate_up16(input, packed.data(), up.data(), act.data()); });
        for (int j = 0; j < 4; ++j) {
          int first = (j%2)*13;
          check_tile(j < 2 ? t : u, r, first, first+13, nullptr, j/2, parts.data()+j*16*rows);
          ++planes;
        }
      }
      paired = false;
      for (int i = 0, n = 16*rows; i < n; ++i) {
        float g = parts[i]+parts[n+i], v = parts[2*n+i]+parts[3*n+i];
        same(act[i], half((g/(1.f+expf(-g)))*v));
      }
      continue;
    }
    for (int row0 = 0; row0 < rows; row0 += 128) {
      for (int s = 0; s < splits[m]; ++s) {
        int first = s*nsb/splits[m], end = (s+1)*nsb/splits[m];
        auto dst = parts.data()+offset[m]+s*16*rows;
        for (int i = 0; i < 16; ++i) std::fill_n(dst+i*rows+row0, 128, guard);
        blockIdx = {row0/128, 0, s};
        const Group* w = packed.data();
        if (m < 3) {
          blockIdx.x += (m == 0 ? 0 : m == 1 ? 256 : 464) + s*(rows/128);
          run_tile(first, end, [&] {
            draft_qkv16(input, m == 0 ? w : nullptr, m == 1 ? w : nullptr, m == 2 ? w : nullptr, parts.data());
          });
        } else {
          run_tile(first, end, [&] { draft_out16(input, w, parts.data(), nsb); });
        }
        check_tile(t, row0, first, end, dst);
        ++planes;
      }
    }
    if (m == 6) std::printf("Checked all seven Q4_K matrices at layer %d, pos=%d\n", l, pos);
  }
  std::printf("PASS Q4_K pos=%d: 35 tensors, %d split tiles, 0 operand or FP32 differences\n", pos, planes);
}

void injection(const GgufFile& draft, const Halves& x) {
  prepare(x, H_DIM);
  InjectBindings b{};
  std::vector<Group> weights[10];
  const GgufTensor* tensors[10];
  Floats norm(5*128), invf(64);
  for (auto& v : norm) v = sample();
  for (auto& v : invf) v = sample();
  constexpr int ring = 2064*1024;
  constexpr half sentinel = -5432;
  Halves rings(10*ring, sentinel), expected(rings);
  for (int m = 0; m < 10; ++m) {
    tensors[m] = &draft.require("blk." + std::to_string(m%5) + (m < 5 ? ".attn_k.weight" : ".attn_v.weight"));
    weights[m] = repack(*tensors[m]);
    b.weight[m] = reinterpret_cast<const uint8_t*>(weights[m].data());
    b.ring[m] = rings.data()+m*ring;
    if (m < 5) b.k_norm[m] = norm.data()+m*128;
  }
  static_assert(10*26*nk*sizeof(float) == 17039360 && 16*H_DIM*sizeof(half) == 212992);
  Floats parts(10*26*nk);
  for (int T = 2; T <= 16; ++T) {
    active_rows = T;
    std::fill(parts.begin(), parts.end(), guard);
    for (int m = 0; m < 10; ++m) for (int sk = 0; sk < 26; ++sk) {
      float* dst = parts.data() + (m*26+sk)*nk;
      for (int r = 0; r < 1024; r += 128) {
        blockIdx = {r/128, sk, m};
        run_tile(sk, sk+1, [&] { draft_inject_kv16(activation, b, parts.data(), T); });
        check_tile(*tensors[m], r, sk, sk+1, dst);
      }
      for (int j = T*1024; j < nk; ++j) same(dst[j], guard);
    }
    for (int pos : {175, 2063, 294896}) {
      std::fill(rings.begin(), rings.end(), sentinel);
      std::fill(expected.begin(), expected.end(), sentinel);
      for (int m = 0; m < 10; ++m) for (int t = 0; t < T; ++t) for (int h = 0; h < 8; ++h) {
        blockIdx = {m*8+h, t, 0};
        // Complete LDS squares, wave reduction and normalized rows before consuming RoPE.
        for (int stage = 0; stage < 4; ++stage)
          for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
            draft_inject_finish(parts.data(), b, invf.data(), &pos, T);
        float v[128], sq[128];
        for (int i = 0; i < 128; ++i) {
          int off = m*26*nk + t*1024 + h*128+i;
          v[i] = parts[off];
          for (int j = 1; j < 26; ++j) v[i] += parts[off+j*nk];
          sq[i] = v[i]*v[i];
        }
        for (int n = 64; n; n /= 2) for (int i = 0; i < n; ++i) sq[i] += sq[i+n];
        float inv = 1.f / sqrtf(sq[0]/128.f + 1e-5f);
        if (m < 5) for (int i = 0; i < 128; ++i) v[i] = v[i]*inv*norm[m*128+i];
        for (int i = 0; i < 128; ++i) {
          float angle = float(pos+t)*invf[i%64];
          float tap = v[i^64]*sinf(angle);
          float y = m >= 5 ? v[i] : i >= 64 ? v[i]*cosf(angle)+tap : v[i]*cosf(angle)-tap;
          expected[m*ring + ((pos+t)%2064)*1024 + h*128+i] = half(y);
        }
      }
      CHECK(!std::memcmp(rings.data(), expected.data(), rings.size()*sizeof(half)));
    }
  }
  active_rows = 16;
  std::puts("PASS grouped injection T=2..16, 10 matrices x 26 splits, full rings including wrap and guards");
}

void pick(Floats& logits, bool edges) {
  int ids[16]{};
  float values[16]{};
  ids[0] = -71;
  values[0] = guard;
  if (edges) {
    std::fill(logits.begin()+vocab, logits.end(), -INFINITY);
    for (int t = 1; t <= 15; ++t) {
      float* p = logits.data()+t*vocab;
      p[0] = NAN;
      if (t == 1) continue;
      p[vocab-1] = 0.f;
      if (t > 2) p[1024] = -0.f;
      if (t > 3) p[1023] = 0.f;
      if (t > 4) p[t] = p[1025] = INFINITY;
    }
  }
  std::vector<raw_pick::Pick> tmp(15*picks);
  for (blockIdx.y = 0; blockIdx.y < 15; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < picks; ++blockIdx.x)
      for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
        draft_pick_blocks(reinterpret_cast<float4*>(logits.data()), tmp.data());
  for (blockIdx.x = 0; blockIdx.x < 15; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
      draft_pick_final(tmp.data(), ids, values);
  CHECK(ids[0] == -71 && values[0] == guard);
  // Reverse the second lane's rows so an accidental slot-zero read fails.
  tmp.resize(30*picks);
  for (int r = 0; r < 15; ++r)
    std::copy_n(tmp.data()+r*picks, picks, tmp.data()+(29-r)*picks);
  int pair_ids[32]{};
  float pair_values[32]{};
  pair_ids[0] = pair_ids[16] = -71;
  for (int s : {0,1}) for (int r = 0; r < 15; ++r) {
    blockIdx = {r,s,0};
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
      draft_pick_final_pair(tmp.data(), pair_ids, pair_values);
    same(pair_ids[s*16+r+1], ids[s ? 15-r : r+1]);
    same(pair_values[s*16+r+1], values[s ? 15-r : r+1]);
  }
  CHECK(pair_ids[0] == -71 && pair_ids[16] == -71);
  for (int t = 1; t <= 15; ++t) {
    float best = -INFINITY;
    int id = -1;
    for (int i = 0; i < vocab; ++i) {
      float v = logits[t*vocab+i];
      if (v > best) { best = v; id = i; }
    }
    same(id, ids[t]);
    same(best, values[t]);
  }
}

void pair_bf16() {
  std::vector<half8> tiles(2*416*64), w(104*416*32);
  for (int j = 0; j < int(tiles.size()); ++j)
    for (int i = 0; i < 8; ++i) tiles[j][i] = (j%(416*64)+7*i)%997 + (j/(416*64))*1000;
  for (int j = 0; j < int(w.size()); ++j)
    for (int i = 0; i < 8; ++i) w[j][i] = (j+i)%991;
  Floats out(13*32*1664, guard);
  for (int z = 0; z < 13; ++z) for (int x = 0; x < 13; ++x) {
    blockIdx = {x,0,z};
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
      call = 0;
      draft_bf16_conv_pair(tiles.data(), w.data(), out.data());
      CHECK(call == 128);
    }
  }
  for (int z = 0; z < 13; ++z) for (int i = 0; i < 16*1664; ++i) {
    int j = z*32*1664+i;
    CHECK(out[j] > 0 && out[j+16*1664] == out[j]+64000);
  }
  std::puts("PASS paired BF16 high/residual order and all 13 split planes");
}

// Replay each paired launch and both original kernels on distinct operands.
// The shim checks every WMMA fragment, lane, partition and destination bit.
void pair_tiles(const GgufFile& draft, const uint16_t* packed, const Halves& a, const Halves& b) {
  auto* input = reinterpret_cast<const half8*>(activation);
  auto compare = [&](int K, int first, int end, int stride, bool iq, auto single, auto both) {
    using Value = decltype(single(input, nullptr));
    std::vector<Value> ref(2*stride, Value(-7)), got(ref);
    for (int s : {1,0}) {
      prepare(s ? b : a, K, iq);
      run_tile(first, end, [&] { single(input, ref.data()+s*stride); }, iq);
      if (s) {
        std::copy_n(activation, 16*K, activation+16*K);
        for (int k = 0; k < K; ++k) {
          columns[k][2] = columns[k][0]; columns[k][3] = columns[k][1];
        }
      }
    }
    dual = true;
    run_tile(first, end, [&] { both(input, got.data()); }, iq);
    dual = false;
    CHECK(!std::memcmp(ref.data(), got.data(), got.size()*sizeof(Value)));
    CHECK(std::memcmp(ref.data(), ref.data()+stride, stride*sizeof(Value)));
  };
  auto get = [&](const char* n) { return repack(draft.require(std::string("blk.0.")+n+".weight")); };
  auto q = get("attn_q"), k = get("attn_k"), v = get("attn_v");
  for (int block : {0, 31, 32, 95, 128, 255, 256, 463, 464, 671}) {
    blockIdx = {block,0,0};
    auto p = qkv_span(block);
    compare(H_DIM, p.begin, p.end, 8*nq+52*nk, false,
      [&](auto x, float* y){ draft_qkv16(x,q.data(),k.data(),v.data(),y); return 0.f; },
      [&](auto x, float* y){ draft_qkv32_pair(x,q.data(),k.data(),v.data(),y); });
  }
  for (int nsb : {16,78}) {
    auto w = get(nsb == 16 ? "attn_output" : "ffn_down");
    for (int s = 0; s < 8; ++s) {
      blockIdx = {s%2 ? 51 : 0,0,s};
      compare(nsb*256, s*nsb/8, (s+1)*nsb/8, 8*16*H_DIM, false,
        [&](auto x, float* y){ draft_out16(x,w.data(),y,nsb); return 0.f; },
        [&](auto x, float* y){ draft_out32_pair(x,w.data(),y,nsb); });
    }
  }
  auto g = get("ffn_gate"), u = get("ffn_up");
  paired = true;
  for (int block : {0, 155}) {
    blockIdx = {block,0,0};
    compare(H_DIM, 0, 26, 16*19968, false,
      [&](auto x, half* y){ draft_gate_up16(x,g.data(),u.data(),y); return half{}; },
      [&](auto x, half* y){ draft_gate_up32_pair(x,g.data(),u.data(),y); });
  }
  paired = false;
  for (int block : {0, vocab/128}) {
    blockIdx = {block,0,0};
    compare(H_DIM, 0, 26, 16*vocab, true,
      [&](auto x, float* y){ draft_head_iq4_xs(x,packed,y); return 0.f; },
      [&](auto x, float* y){ draft_head_iq4_xs_pair(x,packed,y); });
  }
  std::puts("PASS dual QKV, O/down, gate/up and IQ4_XS tiles vs two independent launches");
}

void vocabulary(const GgufTensor& weights, const uint16_t* packed, const Halves& x, int pos) {
  prepare(x, H_DIM, true);
  Floats logits(16*vocab+128, guard);
  for (int row = 0; row < vocab; row += 128) {
    blockIdx = {row/128,0,0};
    run_tile(0, 26, [&] {
      draft_head_iq4_xs(reinterpret_cast<const half8*>(activation), packed, logits.data());
    }, row == 0);
    check_tile(weights, row, 0, 26, logits.data());
  }
  for (int i = 0; i < vocab; ++i) same(logits[i], guard);
  for (int i = 16*vocab; i < int(logits.size()); ++i) same(logits[i], guard);
  pick(logits, false);
  pick(logits, true);
  std::printf("PASS IQ4_XS pos=%d: %d CPU logits, 0 bit differences, 15/15 IDs, ties and tail\n", pos, 15*vocab);
}
} // namespace

int main(int argc, char** argv) {
  try {
    CHECK(argc == 3);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    GgufFile teacher, draft;
    std::string err;
    if (!teacher.open(argv[1], &err) || !draft.open(argv[2], &err)) throw std::runtime_error(err);
    const auto& w = teacher.require("output.weight");
    CHECK(w.type == GGML_TYPE_IQ4_XS && w.dims.at(0) == H_DIM && w.dims.at(1) == draft_fast::vocab);
    for (int pos : {1,9,24,249,2032,2040,2063,16384,81920,145408}) attention(pos, 16);
    auto cold = attention(0), warm = attention(2048);
    injection(draft, cold);
    projections(draft, cold, 0);
    projections(draft, warm, 2048);
    // No GPU loader. Transpose the on-disk IQ4_XS words to teacher r16.
    std::vector<uint16_t> packed(w.nbytes/2);
    const auto* raw = reinterpret_cast<const uint16_t*>(w.data);
    for (int r = 0; r < draft_fast::vocab; r += 16)
      for (int j = 0; j < 26*68; ++j)
        for (int c = 0; c < 16; ++c) packed[r*26*68+j*16+c] = raw[(r+c)*26*68+j];
    pair_bf16();
    pair_tiles(draft, packed.data(), cold, warm);
    vocabulary(w, packed.data(), cold, 0);
    vocabulary(w, packed.data(), warm, 2048);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
