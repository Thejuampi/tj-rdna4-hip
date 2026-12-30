// CPU lane replay for the production decode kernels extracted in test_decode_cpu.py.
// WMMA uses a common ordered FP32 FMA model on both sides. This checks operands,
// layout, masks, split order and arithmetic, not hardware rounding or scheduling.
#include <numeric>
#include <random>
#include "decode_host.h"

constexpr int HD = 128, HEADS = 32, KVH = 2, Q_DIM = 4096, KV_DIM = 256;
constexpr int PAGE_TOKENS = 256, PAGE_SHIFT = 8, PAGE_MASK = 255, WIN_LOGICAL = 2048;
constexpr int ring = 2304, max_pos = 145408;
constexpr float ATTN_SCALE = 0.08838834764831845f, LOG2E = 1.4426950408889634f, qs = 3.87f;
using Half = _Float16;
namespace lc { void lds_barrier() {} }
#define __syncthreads() CHECK(false)
#define __all(x) (x)
float __builtin_amdgcn_exp2f(float x) {
  CHECK(x >= -125 && x <= 0);
  return exp2f(x);
}

// Four sweeps resolve all wave dependencies without any reference-side data.
// 0 records Q/K, 1 computes QK and local peaks, 2 records probabilities,
// V and local sums, 3 performs PV and writes final split results.
struct Tile {
  struct Op { half8 a[32], b[32]; } ops[32];
  float8 qk[2][32];
  float reduce[2][32];
};
thread_local std::vector<Tile> tiles;
thread_local int pass = -1, op, exchange;
float8 __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(half8 a, half8 b, float8 acc) {
  const int lane = threadIdx.x & 31, i = op % 32;
  auto& t = tiles.at(op++ / 32);
  auto& data = t.ops[i];
  bool qk = i < 16;
  if (pass == (qk ? 0 : 2)) {
    data.a[lane] = a;
    data.b[lane] = b;
  }
  if (qk && pass > 1) return t.qk[i & 1][lane];
  if (pass != (qk ? 1 : 3)) return {};
  for (int j = 0; j < 8; ++j) {
    int row = 8 * (lane >> 4) + j, col = lane & 15;
    float sum = acc[j];
    for (int k = 0; k < 16; ++k) {
      int half = k & 8 ? 16 : 0;
      sum = std::fma(float(data.a[half + row][k & 7]), float(data.b[half + col][k & 7]), sum);
    }
    acc[j] = sum;
  }
  if (i == 14 || i == 15) t.qk[i & 1][lane] = acc;
  return acc;
}

// Replay until the ordered shuffles, ballots and LDS exchanges have
// propagated to peers. Delta performs five shuffles per rank, in parallel.
thread_local float lanes[40][256];
thread_local unsigned votes[40][8];
float shuffle(float x, int mask) {
  CHECK(exchange < 40);
  float* reg = lanes[exchange++];
  reg[threadIdx.x] = x;
  return reg[threadIdx.x ^ mask];
}
template<int Ctrl> float pre16_xor(float x) { return shuffle(x, Ctrl - 0x160); }
float attn_xor16(float x) {
  if (pass < 0) return shuffle(x, 16);
  int lane = threadIdx.x & 31, stage = exchange++ % 2;
  float* local = tiles.at(op / 32).reduce[stage];
  if (pass == stage + 1) local[lane] = x;
  return pass > stage + 1 ? local[lane ^ 16] : 0.f;
}
unsigned __ballot(bool condition) {
  CHECK(exchange < 40);
  auto& m = votes[exchange++][threadIdx.x >> 5];
  unsigned bit = 1u << (threadIdx.x & 31);
  m = condition ? m | bit : m & ~bit;
  return m;
}
int __ffs(unsigned b) { return b ? 1 + std::countr_zero(b) : 0; }

#include "decode.inc"

template<class F> void group(int block, int width, F run) {
  blockIdx.x = block;
  blockDim.x = width;
  pass = -1;
  for (int round = 0; round < 20; ++round)
    for (threadIdx.x = 0; threadIdx.x < width; ++threadIdx.x) {
      exchange = 0;
      run();
    }
}

struct Cache {
  std::vector<int> pt;
  std::vector<int8_t> k, v;
  std::vector<Half> ks, vs, sk, sv;
  alignas(64) float q[Q_DIM];
  Cache() : pt(max_pos/256 + 1), k(pt.size()*256*256), v(k.size()),
            ks(pt.size()*256*2), vs(ks.size()), sk(256*ring), sv(sk.size()) {
    std::mt19937 rng(0x1201);
    std::iota(pt.begin(), pt.end(), 0);
    std::shuffle(pt.begin(), pt.end(), rng);
    for (auto& b : k) b = int8_t(rng());
    for (auto& b : v) b = int8_t(rng());
    for (auto& s : ks) s = Half(float(rng() % 128) / 8192);
    for (auto& s : vs) s = Half(float(rng() % 512) / 32768);
    for (auto& s : sk) s = Half((int(rng() % 2048) - 1024) / 1024.f);
    for (auto& s : sv) s = Half((int(rng() % 2048) - 1024) / 1024.f);
    for (auto& x : q) x = (int(rng() % 2048) - 1024) / 512.f;
    for (int d = 0; d < HD; ++d) q[d] *= 192; // also exercise exp2 underflow
  }
};

template<bool Q8> void attention_test(const Cache& data, int pos) {
  constexpr int S = Q8 ? 128 : 32;
  std::vector<float8> output(S * Q_DIM / 8);
  float* acc = reinterpret_cast<float*>(output.data());
  std::fill_n(acc, S*Q_DIM, -777.f);
  std::vector<float> m(S*HEADS, NAN), l(S*HEADS, NAN);
  const int first = Q8 ? 0 : max(0, pos - 2047);
  const int chunk = (pos + 1 - first + S - 1) / S;
  parallel_for(2 * S, [&](int wave) {
    const int kv = Q8 ? wave % 2 : wave / S, split = Q8 ? wave / 2 : wave % S;
    int lo = first + split * chunk, hi = min(pos + 1, lo + chunk);
    int count = lo >= hi ? 0 : (hi - 1)/32 - lo/32 + 1;
    tiles.resize(count);
    blockIdx.x = wave / 8;
    for (pass = 0; pass < 4; ++pass) {
      for (int lane = 0; lane < 32; ++lane) {
        threadIdx.x = (wave % 8) * 32 + lane;
        op = exchange = 0;
        if constexpr (Q8)
          lc_attn_dec1_q8(data.q, data.k.data(), data.v.data(), data.ks.data(), data.vs.data(),
                          data.pt.data(), acc, m.data(), l.data(), &pos);
        else
          lc_attn_dec1_slide(data.q, data.sk.data(), data.sv.data(), acc, m.data(), l.data(), &pos);
        CHECK(op == 32 * count && exchange == 2 * count);
      }
    }
    // Independent scalar version of the original attention_vt_sk[_q8].
    // Logical keys drive physical addresses. The split tree combines
    // i with i+16 first, then XOR 1,2,4,8, as in the original lane layout.
    for (int head = kv*16; head < kv*16 + 16; ++head) {
      int index = split * HEADS + head;
      float ma = -1e30f, len = 0, out[HD]{};
      for (int tile = lo/32; tile < lo/32 + count; ++tile) {
        float p[32], peak = -1e30f;
        for (int j = 0; j < 32; ++j) {
          int key = tile * 32 + j;
          p[j] = -1e30f;
          if (key < lo || key >= hi) continue;
          int slot = Q8 ? data.pt.at(key / 256) * 256 + key % 256 : key % ring;
          int offset = (slot*2 + kv)*HD;
          float dot = 0;
          for (int d = 0; d < HD; ++d) {
            float k = Q8 ? float(data.k[offset+d]) : float(data.sk[offset+d]);
            dot = std::fma(float(Half(data.q[head*HD+d])), k, dot);
          }
          p[j] = dot * (Q8 ? float(data.ks[slot*2+kv])*ATTN_SCALE : ATTN_SCALE);
          peak = max(peak, p[j]);
        }
        float nm = max(ma, peak);
        float scale = ma > -1e29f ? exp2f((ma - nm)*LOG2E) : 0.f;
        ma = nm;
        for (float& o : out) o *= scale;
        float partial[16];
        for (float& a : p) a = exp2f((a - nm)*LOG2E);
        for (int j = 0; j < 16; ++j) partial[j] = p[j] + p[j+16];
        for (int stride = 1; stride <= 8; stride *= 2)
          for (int j = 0; j < 16; j += 2*stride) partial[j] += partial[j+stride];
        len = std::fma(len, scale, partial[0]);
        for (int j = 0; j < 32; ++j) {
          int key = tile*32 + j;
          bool valid = key >= lo && key < hi;
          int page = Q8 ? data.pt.at(key / 256) : 0;
          int group = 2*page + kv;
          int off = key % (Q8 ? 256 : ring);
          for (int d = 0; d < HD; ++d) {
            float v = 0;
            if (valid) {
              if constexpr (Q8)
                v = float(Half(float(data.v[(group*HD+d)*256+off]) * float(data.vs[group*256+off])));
              else v = float(data.sv[(kv*HD+d)*ring+off]);
            }
            out[d] = std::fma(float(Half(p[j])), v, out[d]);
          }
        }
      }
      same(m[index], ma);
      same(l[index], len);
      for (int d = 0; d < HD; ++d) same(acc[index*HD+d], count ? out[d] : -777.f);
    }
  });
}
// Reuse the same data in the packed256 and verify16 producer layouts.
// The input partials are multiples of 2^-10, so combining them in pairs
// to make 13 planes is exact. Poison every token except the tested one.
struct BatchInputs {
  int tv, tp, start16, start256;
  std::vector<float> ver, pre, query, gate;
  BatchInputs(int pos, const std::vector<float>& parts)
      : tv(min(15, pos)), tp(min(255, pos)), start16(pos-tv), start256(pos-tp),
        ver(16*parts.size(), NAN), pre(26*r3::plane, NAN), query(256*Q_DIM, NAN), gate(16*Q_DIM, NAN) {
    int base = 0;
    for (int width : {Q_DIM, KV_DIM, KV_DIM, Q_DIM}) {
      int n = width == Q_DIM ? 4 : 26;
      for (int s = 0; s < n; ++s)
        std::copy_n(parts.data() + base + s*width, width, ver.data() + 16*base + (16*s + tv)*width);
      base += n*width;
    }
    for (int s = 0; s < 26; ++s)
      for (int j = 0; j < KV_DIM; ++j) {
        const int i = 4*Q_DIM + 2*s*KV_DIM + j;
        pre[s*r3::plane + tp*KV_DIM + j] = parts[i] + parts[i+KV_DIM];
      }
  }

  template<class F> void run(bool verify, const std::vector<float>& q, const std::vector<float>& want,
                             const std::vector<float>& expected_gate, F writer) {
    const int t = verify ? tv : tp;
    std::fill(query.begin(), query.end(), NAN);
    std::fill(gate.begin(), gate.end(), NAN);
    for (int head = 0; head < HEADS+KVH; ++head)
      group(t*34+head, HD, [&] {
        int i = head*HD + threadIdx.x;
        if (!verify && head < HEADS) query[t*Q_DIM+i] = q[i];
        writer();
      });
    for (int i = 0; i < Q_DIM; ++i) {
      same(query[t*Q_DIM+i], want[i]);
      if (verify) same(gate[t*Q_DIM+i], expected_gate[i]);
    }
  }
};

// Independent, ordered split sums and stride-64..1 RMS tree.
void writer_test(int pos) {
  std::mt19937 rng(1201 + pos);
  std::vector<float> parts(8*Q_DIM + 52*KV_DIM);
  for (auto& v : parts) v = (int(rng() % 2049) - 1024) / 1024.f;
  // A zero head exercises the scale=1 convention, including unoccupied slots.
  if (pos == 0)
    for (int s = 0; s < 52; ++s)
      std::fill_n(parts.data() + 4*Q_DIM + s*KV_DIM, HD, 0.f);
  auto sum = [&](int base, int n, int splits) {
    std::vector<float> result(n);
    for (int i = 0; i < n; ++i) {
      result[i] = parts[base+i];
      for (int s = 1; s < splits; ++s) result[i] += parts[base+i+s*n];
    }
    return result;
  };
  auto q = sum(0, Q_DIM, 4), k = sum(4*Q_DIM, KV_DIM, 26);
  auto v = sum(4*Q_DIM+26*KV_DIM, KV_DIM, 26), gate = sum(4*Q_DIM+52*KV_DIM, Q_DIM, 4);
  BatchInputs batch(pos, parts);
  std::vector<int> pt(pos / 256 + 1, -1);
  pt.back() = 2;
  int offset = pos % 256, slot = 512 + offset;
  float freq[64];
  for (int i = 0; i < 64; ++i) freq[i] = float(std::pow(500000., -2.*i/128.));
  std::vector<float> nq(Q_DIM), nk(KV_DIM), got(Q_DIM), g(Q_DIM);
  for (int h = 0; h < 34; ++h) {
    const float* row = h < HEADS ? q.data()+h*HD : k.data()+(h-HEADS)*HD;
    float* dst = h < HEADS ? nq.data()+h*HD : nk.data()+(h-HEADS)*HD;
    float sh[HD];
    for (int i = 0; i < HD; ++i) sh[i] = row[i]*row[i];
    for (int n = 64; n; n >>= 1)
      for (int j = 0; j < n; ++j) sh[j] += sh[j+n];
    float norm = (h < HEADS ? qs : 1.f) / sqrtf(sh[0] / 128.f + 1e-5f);
    for (int i = 0; i < HD; ++i) dst[i] = row[i] * norm;
  }

  for (int mode : {0, 1, 2, 3}) {
    std::fill(got.begin(), got.end(), NAN);
    std::fill(g.begin(), g.end(), NAN);
    const bool fused = mode == 3;
    int stride = mode == 0 ? 0 : ring;
    std::vector<Half> keys(KV_DIM*ring, Half(-999)), values(keys);
    for (int h = 0; h < (fused ? 42 : 34); ++h) {
      group(h, HD, [&] {
        if (fused) {
          raw_input_slide(parts.data(), got.data(), g.data(), keys.data(), values.data(), freq, &pos, qs);
        } else {
          int i = h*HD+threadIdx.x;
          if (h < HEADS) got[i] = q[i];
          qk_norm_rope_kv_write(got.data(), k.data(), v.data(), keys.data(), values.data(),
                               pt.data(), freq, &pos, stride, mode, qs);
        }
      });
    }
    auto rotate = [&](const std::vector<float>& a, int i) {
      if (!mode) return a[i];
      int mask = mode == 1 ? 64 : 1;
      float angle = float(pos) * freq[mode == 1 ? i % 64 : (i % HD) / 2];
      float ca = a[i] * cosf(angle), sn = a[i ^ mask] * sinf(angle);
      return i & mask ? ca + sn : ca - sn;
    };
    for (int i = 0; i < Q_DIM; ++i) {
      same(got[i], rotate(nq, i));
      if (fused) same(g[i], gate[i]);
    }
    if (fused) for (bool verify : {false, true}) {
      std::vector<Half> bk(keys.size(), Half(-999)), bv(bk);
      batch.run(verify, q, got, gate, [&] {
        if (verify)
          ver16_qk_write(batch.ver.data(), batch.query.data(), batch.gate.data(), bk.data(), bv.data(),
                         freq, &batch.start16, ring, qs);
        else
          r3_qk_write256(batch.query.data(), batch.pre.data(), bk.data(), bv.data(), pt.data(),
                         freq, &batch.start256, ring, qs);
      });
      CHECK(std::memcmp(keys.data(), bk.data(), keys.size()*sizeof(Half)) == 0);
      CHECK(std::memcmp(values.data(), bv.data(), values.size()*sizeof(Half)) == 0);
    }
    for (int i = 0; i < KV_DIM; ++i) {
      int ki = (stride ? pos % ring : slot) * KV_DIM + i;
      int vi = stride ? i*ring + pos%ring : (2*KV_DIM+i)*256 + offset;
      same(float(keys[ki]), float(Half(rotate(nk, i))));
      same(float(values[vi]), float(Half(v[i])));
      keys[ki] = values[vi] = Half(-999);
    }
    for (Half x : keys) CHECK(x == Half(-999));
    for (Half x : values) CHECK(x == Half(-999));
  }

  for (bool fused : {false, true}) {
    std::fill(got.begin(), got.end(), NAN);
    std::fill(g.begin(), g.end(), NAN);
    std::vector<int8_t> keys(3*256*KV_DIM, -128), values(keys);
    std::vector<Half> ks(3*256*2, Half(-1)), vs(ks);
    for (int h = 0; h < (fused ? 42 : 34); ++h) {
      group(h, HD, [&] {
        if (fused) {
          raw_input_full(parts.data(), got.data(), g.data(), keys.data(), values.data(), ks.data(),
                         vs.data(), pt.data(), &pos, qs);
        } else {
          int i = h*HD+threadIdx.x;
          if (h < HEADS) got[i] = q[i];
          qk_norm_rope_kv_write_q8(got.data(), k.data(), v.data(), keys.data(), values.data(),
                                   ks.data(), vs.data(), pt.data(), &pos, qs);
        }
      });
    }
    for (int i = 0; i < Q_DIM; ++i) {
      same(got[i], nq[i]);
      if (fused) same(g[i], gate[i]);
    }
    if (fused) for (bool verify : {false, true}) {
      std::vector<int8_t> bk(keys.size(), -128), bv(bk);
      std::vector<Half> bks(ks.size(), Half(-1)), bvs(bks);
      batch.run(verify, q, got, gate, [&] {
        if (verify)
          ver16_qk_write_q8(batch.ver.data(), batch.query.data(), batch.gate.data(), bk.data(), bv.data(),
                            bks.data(), bvs.data(), pt.data(), &batch.start16, qs);
        else
          r3_qk_write256_q8(batch.query.data(), batch.pre.data(), bk.data(), bv.data(),
                             bks.data(), bvs.data(), pt.data(), &batch.start256, qs);
      });
      CHECK(keys == bk && values == bv && ks == bks && vs == bvs);
    }
    for (bool value : {false, true}) {
      auto& cache = value ? values : keys;
      auto& scales = value ? vs : ks;
      for (int h = 0; h < KVH; ++h) {
        const float* row = (value ? v : nk).data() + h*HD;
        float peak = 0;
        for (int i = 0; i < HD; ++i) peak = max(peak, fabsf(row[i]));
        int index = value ? (4 + h)*256 + offset : slot*2+h;
        same(float(scales[index]), float(Half(peak ? peak / 127.f : 1.f)));
        scales[index] = Half(-1);
        float inv = peak ? 127.f / peak : 0.f;
        for (int i = 0; i < HD; ++i) {
          int addr = value ? ((4+h)*HD+i)*256 + offset : (slot*2+h)*HD+i;
          CHECK(cache[addr] == std::clamp(int(std::nearbyint(row[i]*inv)), -127, 127));
          cache[addr] = -128;
        }
      }
      for (auto x : cache) CHECK(x == -128);
      for (auto x : scales) CHECK(x == Half(-1));
    }
  }
}

// W1-A reduces each wave in descending XOR order. The RMS and delta
// kernels then combine the eight wave leaders in different orders.
float block_reference(std::array<float, 256> v, bool serial) {
  float sums[8];
  for (int w = 0; w < 8; ++w) {
    auto* x = v.data() + w*32;
    for (int stride = 16; stride; stride /= 2)
      for (int j = 0; j < stride; ++j) x[j] += x[j+stride];
    sums[w] = x[0];
  }
  if (serial) return std::accumulate(sums, sums + 8, 0.f);
  for (int stride = 4; stride; stride /= 2)
    for (int j = 0; j < stride; ++j) sums[j] += sums[j+stride];
  return sums[0];
}

void reduction_test() {
  std::mt19937 rng(0x9070);
  auto sample = [&] { return (int(rng() >> 8) - 8388608) / 8388608.f; };
  for (int test = 0; test < 64; ++test) {
    std::array<float, 256> data, result;
    for (float& x : data) x = std::ldexp(fabsf(sample()), int(rng()%32)-16);
    group(0, 256, [&] {
      int tid = threadIdx.x;
      result[tid] = block_reduce_sum_shfl(data[tid]);
    });
    float expected = block_reference(data, false);
    for (float x : result) same(x, expected);
  }
  std::puts("PASS RMS block reduction");
}

// Run the production HIP body on CPU lanes. Independent matrix shapes and
// poisoned neighboring tokens catch swapped factors and wrong row strides.
void weight_delta_test() {
  std::mt19937 rng(0x5745);
  auto sample = [&] { return (int(rng() >> 8) - 8388608) / 8388608.f; };
  struct Target { int rows, k; };
  constexpr Target targets[] = {{6656, 4096}, {6656, 19968}, {4096, 6656}};
  int cases = 0;
  for (auto [rows, k] : targets) for (int layout = 0; layout <= 3; ++layout) {
    if (layout == 0 && rows == Q_DIM) continue; // attn_gate is residual-only
    const int n = layout ? k : rows;
    const int t = layout == 3 ? 255 : layout == 2 ? 15 : layout == 0 ? 1 : 0;
    std::vector<float> src(n), base(rows), out((t+2)*rows, NAN);
    std::vector<Half> packed(layout == 3 ? k*256 : layout == 2 ? k*(t+1) : 0, Half(NAN));
    for (float& x : base) x = sample();
    for (int i = 0; i < n; ++i) {
      src[i] = layout == 0 ? base[i] : sample();
      if (layout >= 2) {
        // Each 16x16 input tile has two consecutive 16x8 half-tiles.
        int tile = (i/16)*16 + t/16;
        int addr = 256*tile + 128*((i/8)%2) + 8*(t%16) + i%8;
        src[i] = float(packed[layout == 2 ? t*k+i : addr] = Half(src[i]));
      }
    }
    const void* input = layout < 2 ? (const void*)src.data() : (const void*)packed.data();
    for (int rank = 1; rank <= 8; ++rank) {
      const int values = rank * (rows + (layout ? k : 0));
      std::vector<float> blob(8 + values/2);
      auto* left = reinterpret_cast<Half*>(blob.data() + 8);
      auto* right = layout ? left + rows*rank : left;
      for (int i = 0; i < values; ++i) left[i] = Half(sample() / 64);
      std::vector<float> expected = base;
      for (int r = 0; r < rank; ++r) {
        blob[r] = sample();
        std::array<float, 256> lanes{};
        for (int i = 0; i < n; ++i)
          lanes[i%256] = std::fma(float(right[r*n+i]), src[i], lanes[i%256]);
        float coeff = blob[r] * block_reference(lanes, true);
        for (int i = 0; i < rows; ++i)
          expected[i] = std::fma(float(left[r*rows+i]), coeff, expected[i]);
      }
      group(t, 256, [&] {
        for (int i = threadIdx.x; i < rows; i += 256) out[t*rows+i] = base[i];
        weight_delta(out.data(), input, blob.data(), rank, k, layout, rows);
      });
      for (int i = 0; i < rows; ++i) same(out[t*rows+i], expected[i]);
      for (int i = 0; i < t*rows; ++i) CHECK(std::isnan(out[i]));
      for (int i = (t+1)*rows; i < (t+2)*rows; ++i) CHECK(std::isnan(out[i]));
      ++cases;
    }
  }
  CHECK(cases == 88);
  std::puts("PASS weight_delta: 88 bitwise cases, O/down projection, O/down/gate residual, ranks 1..8");
}

void argmax_test() {
  for (int n : {1, 3, 4, 31, 127, 1023, 1024, 1025, 202048}) {
    std::vector<float> data(n, -INFINITY);
    std::vector<raw_pick::Pick> parts((n+1023)/1024);
    auto check = [&] {
      int want = -1, id = -2;
      float top = -INFINITY, result = NAN;
      for (int i = 0; i < n; ++i)
        if (data[i] > top) { top = data[i]; want = i; }
      for (int i = 0; i < int(parts.size()); ++i)
        group(i, 256, [&] { raw_pick_blocks(data.data(), parts.data(), n); });
      group(0, 256, [&] { raw_pick_final(parts.data(), &id, &result, int(parts.size())); });
      CHECK(id == want && std::bit_cast<uint32_t>(top) == std::bit_cast<uint32_t>(result));
    };
    check();
    std::fill(data.begin(), data.end(), NAN);
    check();
    data.back() = 23.f;
    check();
    data[n/2] = 23.f;
    check();
    data.back() = INFINITY;
    data[n/3] = INFINITY;
    check();
    std::fill(data.begin(), data.end(), -1.f);
    data.back() = 0.f;
    data[n/4] = -0.f;
    check();
    if (n > 1024) {
      data[1023] = data[1024] = 100.f;
      data[0] = NAN;
      check();
    }
  }
  std::puts("PASS argmax, full vocabulary, tails, ties, infinities, NaNs and signed zero");
}

int main() {
  Cache data;
  for (int pos : {0, 1, 30, 31, 32, 127, 128, 254, 255, 256, 257, 2040, 2047, 2048,
                  2303, 2304, 2305, 4607, 4608, 16384, 81920, 145408}) {
    writer_test(pos);
    // A stale NaN in the final tile must not escape through a zero probability.
    int slot = (pos + 1) % ring;
    int i = (data.pt[(pos + 1)/256]*2)*256 + (pos+1)%256;
    Half old_v = data.sv[slot], old_s = data.vs[i];
    data.sv[slot] = data.vs[i] = Half(NAN);
    attention_test<true>(data, pos);
    attention_test<false>(data, pos);
    data.sv[slot] = old_v;
    data.vs[i] = old_s;
    std::printf("PASS pos=%d Q8/slide, all split m/l/O, T=1/16/256 Q/K/V, scales, RoPE 0/1/2, guards\n", pos);
  }
  argmax_test();
  reduction_test();
  weight_delta_test();
}
