// CPU-only model. Clang -O3 -march=native -std=c++20 -ffp-contract=off.
// No HIP headers or runtime. Matrices use 16-term FP32 FMA steps with half
// inputs. The internal reduction of a gfx12 matrix core and the last bit
// of device exp2f require separate hardware validation.
#include "../src/kernels/prefill_wmma_layout.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <thread>
#include <vector>

namespace {
namespace pf = prefill_wmma;
constexpr int widths[] = {17, 32, 63, 256};
constexpr int positions[] = {0, 17, 2040, 16384, 81920, 145408};
constexpr float log2e = 1.4426950408889634f;
constexpr float nan_f = std::numeric_limits<float>::quiet_NaN();
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); std::abort(); } } while (0)

void ranges() {
  // Check every tail, every alignment of the last tile and page, a ring
  // wrap, both sides of saturation, and the last legal 288K position.
  for (int t = 17; t <= 256; ++t) {
    const int count = pf::splits(t);
    CHECK(t*count <= pf::scratch_rows && count <= 32);
    for (int i = 0; i < 256; ++i) {
      for (int pos : {i, 1793+i, 2048+i, 81920+i, 294912-t}) {
        for (int base = 0; base < t; base += 16) {
          const int last = pos + std::min(t, base+16);
          const auto ring = pf::range<true>(pos, base, t, 0, 1);
          CHECK(ring.first == (std::max(0, pos+base-2047) & ~31));
          CHECK(ring.stop == ((last+31) & ~31));
          // The alignment prefix can alias newly written tokens. It is masked.
          CHECK(pos+t-std::max(0, pos+base-2047) <= 2304);
          int cursor = 0;
          for (int s = 0; s < count; ++s) {
            const auto r = pf::range<false>(pos, base, t, s, count);
            CHECK(r.first == cursor && r.stop >= r.first && !(r.stop & 31));
            CHECK(r.first < last || r.first == r.stop);
            CHECK(r.stop <= ((pos+t+255) & ~255));
            if (s && r.first == r.stop) CHECK(cursor >= last);
            cursor = r.stop;
          }
          CHECK(cursor == ((last+31) & ~31));
        }
      }
    }
  }
  // Replay all 512 stores and the exact two-half-wave fragment reads.
  int k[32][16]{}, v[128][4]{};
  for (int tid = 0; tid < 512; ++tid) {
    k[tid/16][pf::kpack(tid/16, tid%16)] = 1+tid;
    v[tid/4][pf::vpack(tid/4, tid%4)] = 1+tid;
  }
  for (int u = 0; u < 8; ++u) for (int h = 0; h < 2; ++h) {
    int kb = 0, vb = 0;
    for (int c = 0; c < 16; ++c) {
      const int offset = pf::kpack(c, 2*u+h);
      kb |= 1 << offset;
      vb |= 1 << ((4*c + pf::vpack(c, h)) % 16);
      for (int j : {0, 1}) {
        CHECK(k[16*j+c][offset] == 1 + (16*j+c)*16 + 2*u+h);
        CHECK(v[16*u+c][pf::vpack(c, h+2*j)] == 1 + (16*u+c)*4 + h+2*j);
      }
    }
    CHECK(kb == 65535 && vb == 65535);
  }
  std::puts("PASS all widths/alignments, ordered splits, ring/page bounds and all LDS fragments");
}

struct Stats {
  double ss = 0;
  uint64_t n = 0;
  float peak = 0, min_mass = 1;
  void add(float a, float b) {
    CHECK(std::isfinite(a) && std::isfinite(b));
    float e = std::abs(a-b);
    peak = std::max(peak, e);
    ss += double(e)*e;
    ++n;
  }
  void merge(const Stats& s) {
    n += s.n;
    ss += s.ss;
    peak = std::max(peak, s.peak);
    min_mass = std::min(min_mass, s.min_mass);
  }
  double rms() const { return std::sqrt(ss/n); }
};

struct Rng {
  uint32_t state;
  float uniform() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(state >> 8) * 0x1p-24f;
  }
  // Centered sum of 12 uniforms, unit variance, deterministic across threads.
  float sample() {
    float a = -6.f;
    for (int i = 0; i < 12; ++i) a += uniform();
    return a;
  }
};
inline float half(float x) { return float((_Float16)x); }

template<int D> void normalize(float (&x)[D], float scale) {
  float squares[D];
  for (int d = 0; d < D; ++d) squares[d] = x[d]*x[d];
  for (int n = D/2; n; n /= 2)
    for (int d = 0; d < n; ++d) squares[d] += squares[d+n];
  float inv = scale / std::sqrt(squares[0]/D + 1e-5f);
  for (float& f : x) f *= inv;
}

template<int D> struct alignas(64) Tile {
  float k[D][32], v[32][D], scale[32];
};

// Independent logical FP32 operands and physically permuted fragment tiles.
// Only one KV head is retained at once. Check raw plane offsets against the
// writer formula before compacting that head to avoid allocating a model.
template<int D, bool Sliding>
struct Data {
  static constexpr int heads = D == 128 ? 32 : 16, kvh = D == 128 ? 2 : 8;
  static constexpr int stride = Sliding ? 2304 : 256;
  static constexpr float inv_d = D == 128 ? 0.08838834764831845f : 0.0625f;
  static constexpr float gain = D == 128 ? 3.87f : 1.f;
  int pos, kv, needle, first, pages;
  bool q8;
  std::vector<int> pt;
  std::vector<Tile<D>> ref, frag;
  std::vector<int8_t> vt;
  std::vector<_Float16> vs;
  float target[D];

  int index(int key) const {
    if constexpr (Sliding) return (key % 2304) / 32;
    return pt[key/256]*8 + (key%256)/32;
  }
  float value(int key, int d) const {
    const int pg = Sliding ? 0 : pt.at(key/256);
    pf::TileAddress<D, kvh, stride> addr{pg, key % stride, kv};
    // Drop only other KV heads from the physical offsets.
    const int64_t skip = int64_t(pg*(kvh-1) + kv)*stride;
    return float(vt.at(addr.v(d, 0) - skip*D)) * float(vs.at(addr.vs(0) - skip));
  }
  Data(int p, int group, bool quant, int spike) :
      pos(p), kv(group), needle(spike), first(Sliding ? std::max(0, p-2047) & ~31 : 0),
      pages((p+256+255)/256), q8(quant), pt(pages),
      ref((p+256+31-first)/32), frag(Sliding ? 2304/32 : pages*8),
      vt(q8 ? frag.size()*32*D : 0), vs(q8 ? frag.size()*32 : 0) {
    for (int i = 0; i < pages; ++i) pt[i] = pages-1-i;
    Rng rng{0x534dd317u + 197u*kv + 3011u*D + 11u*p};
    for (int b = first; b < p+256; b += 32) {
      const int phys = Sliding ? 0 : pt[b/256], slot = b % stride;
      pf::TileAddress<D, kvh, stride> addr{phys, slot, kv};
      auto& a = ref[(b-first)/32];
      auto& f = frag[index(b)];
      for (int j = 0; j < 32; ++j) {
        const int key = b+j;
        const int flat = Sliding ? key % 2304 : pt[key/256]*256 + key%256;
        const int group_id = phys*kvh + kv;
        CHECK(addr.ks(j) == flat*kvh + kv);
        CHECK(addr.vs(j) == group_id*stride + key%stride);
        float k[D], v[D];
        for (int d = 0; d < D; ++d) {
          k[d] = rng.sample();
          v[d] = rng.sample();
        }
        normalize(k, 1.f);
        if (key == needle) std::copy_n(k, D, target);
        float ka = 0, va = 0;
        for (int d = 0; d < D; ++d) {
          ka = std::max(ka, std::abs(k[d]));
          va = std::max(va, std::abs(v[d]));
        }
        float ks = ka > 0 ? half(ka/127.f) : 1.f, sv = va > 0 ? half(va/127.f) : 1.f;
        // A wrapped, aligned last tile can share slots with the first.
        // Padding past the final token must leave those live slots intact.
        if (Sliding && b-first >= 2304 && key >= p+256) {
          for (int d = 0; d < D; ++d) a.k[d][j] = a.v[j][d] = 0.f;
          continue;
        }
        f.scale[j] = (q8 ? ks : 1.f) * inv_d;
        if (q8) vs[flat] = (_Float16)sv;
        for (int d = 0; d < D; ++d) {
          CHECK(addr.k(j,d) == (flat*kvh+kv)*D+d);
          CHECK(addr.v(d,j) == (group_id*D+d)*stride+key%stride);
          if (key < std::max(0, Sliding ? p-2047 : 0) || key >= p+256) {
            f.k[d][j] = f.v[j][d] = nan_f;
            a.k[d][j] = a.v[j][d] = 0;
          } else if (q8) {
            float ik = std::clamp(std::nearbyint(k[d]*(ka > 0 ? 127.f/ka : 0.f)), -127.f, 127.f);
            float iv = std::clamp(std::nearbyint(v[d]*(va > 0 ? 127.f/va : 0.f)), -127.f, 127.f);
            a.k[d][j] = ik*ks;
            a.v[j][d] = iv*sv;
            vt[(phys*D+d)*stride + key%stride] = int8_t(iv);
            f.k[d][j] = ik;
            f.v[j][d] = half(value(key,d));
          } else {
            a.k[d][j] = f.k[d][j] = half(k[d]);
            a.v[j][d] = f.v[j][d] = half(v[d]);
          }
        }
      }
    }
  }
};

// FMA on eight independent matrix columns. Each dot sees its input in
// increasing order, including across successive 16-wide fragments.
template<int K, int N>
void product(const float (&x)[16][K], const float (&y)[K][N], float (&z)[16][N]) {
  for (int r = 0; r < 16; r += 4) for (int c = 0; c < N; c += 16) {
    __m256 acc[4][2];
    for (int j = 0; j < 4; ++j) for (int i = 0; i < 2; ++i)
      acc[j][i] = _mm256_loadu_ps(z[r+j]+c+8*i);
    for (int u = 0; u < K; u += 16) {
      #pragma clang loop unroll_count(2)
      for (int a = u; a < u+16; ++a) {
        __m256 y0 = _mm256_loadu_ps(y[a]+c), y1 = _mm256_loadu_ps(y[a]+c+8);
        for (int j = 0; j < 4; ++j) {
          __m256 b = _mm256_set1_ps(x[r+j][a]);
          acc[j][0] = _mm256_fmadd_ps(b, y0, acc[j][0]);
          acc[j][1] = _mm256_fmadd_ps(b, y1, acc[j][1]);
        }
      }
    }
    for (int j = 0; j < 4; ++j) for (int i = 0; i < 2; ++i)
      _mm256_storeu_ps(z[r+j]+c+8*i, acc[j][i]);
  }
}

float sum32(const float* a) {
  float s[16];
  for (int i = 0; i < 16; ++i) s[i] = a[i]+a[i+16];
  for (int n = 8; n; n /= 2)
    for (int i = 0; i < n; ++i) s[i] = s[2*i]+s[2*i+1];
  return s[0];
}

void arithmetic() {
  // Independently check the CPU matrix helper and the denominator tree.
  float q[16][128], k[128][32], a[16][32]{};
  Rng rng{0x74696c65u};
  for (auto& row : q) for (float& x : row) x = rng.sample();
  for (auto& row : k) for (float& x : row) x = rng.sample();
  product(q, k, a);
  for (int r = 0; r < 16; ++r) for (int j = 0; j < 32; ++j) {
    float dot = 0;
    for (int d = 0; d < 128; ++d) dot = std::fma(q[r][d], k[d][j], dot);
    CHECK(dot == a[r][j]);
  }
  for (int j = 0; j < 32; ++j) {
    float unit[32]{};
    unit[j] = 1;
    CHECK(sum32(unit) == 1.f);
  }
  CHECK(half(1.f) == 1.f && half(0x1p-14f) == 0x1p-14f);
  CHECK(half(0x1p-24f) == 0x1p-24f && half(0x1p-25f) == 0.f);
  // Two opposite unit keys, with V=+1 and -1. Both queries round to
  // the same half vector even though their FP32 outputs differ in sign.
  float x[256], dot = 0, rounded = 0;
  for (int i = 0; i < 256; ++i) x[i] = i%2 ? 0.99985f : 1.00015f;
  normalize(x, 1.f);
  for (int i = 0; i < 256; ++i) {
    float key = i%2 ? -1.f : 1.f;
    dot += x[i]*key;
    rounded += half(x[i])*key;
  }
  CHECK(rounded == 0.f && std::tanh(dot/16) > 5e-4f);
  std::printf("PASS FP32 dot, reduction, probability casts. Two-key HD=256 rounding example err=%.10g\n",
              std::tanh(dot/16));
}

template<int D> struct Part {
  float out[16][D]{}, m[16], l[16]{};
  int best[16]{};
  Part() { std::fill_n(m, 16, -1e30f); }
};

// Reference uses global max, expf, original FP32 Q, FP32 dequantization
// and a two-pass softmax. It never sees the split plan or the physical tiles.
template<int D, bool Sliding>
float reference(const Data<D, Sliding>& data, const float (&q)[16][D], int base,
                int n, float (&out)[16][D]) {
  const int p = data.pos+base;
  const int first = Sliding ? std::max(0, p-2047) & ~31 : 0;
  const int size = (p+n-first+31)/32;
  struct Scores { float s[16][32]; };
  std::vector<Scores> logits(size);
  float m[16], den[16]{}, top[16]{};
  std::fill_n(m,16,-INFINITY);
  for (int b = 0; b < size; ++b) {
    auto& s = logits[b].s;
    const int start = first+32*b;
    product(q, data.ref[(start-data.first)/32].k, s);
    for (int r = 0; r < n; ++r) {
      float maxval = m[r];
      for (int i = 0; i < 32; ++i) {
        const int key = start+i;
        s[r][i] = key <= p+r && (!Sliding || key > p+r-2048)
                    ? s[r][i]*data.inv_d : -INFINITY;
        maxval = std::max(maxval, s[r][i]);
      }
      m[r] = maxval;
    }
  }
  for (int b = 0; b < size; ++b) {
    auto& prob = logits[b].s;
    const int start = first+32*b;
    for (int r = 0; r < n; ++r) {
      float sum = 0;
      for (int i = 0; i < 32; ++i) {
        float val = std::exp(prob[r][i]-m[r]);
        prob[r][i] = val;
        sum += val;
        if (start+i == data.needle) top[r] = val;
      }
      den[r] += sum;
    }
    product(prob, data.ref[(start-data.first)/32].v, out);
  }
  float mass = 1;
  for (int r = 0; r < n; ++r) {
    for (int d = 0; d < D; ++d) out[r][d] /= den[r];
    if (data.needle >= 0) mass = std::min(mass, top[r]/den[r]);
  }
  return mass;
}

template<int D, bool Sliding>
void tiled(const Data<D, Sliding>& data, const float (&q)[16][D], int base, int t,
           int count, float (&out)[16][D], bool correct = true) {
  const int n = std::min(16, t-base);
  std::vector<Part<D>> parts(count);
  for (int s = 0; s < count; ++s) {
    const auto range = pf::range<Sliding>(data.pos, base, t, s, count);
    auto& part = parts[s];
    int slot = range.first % 2304, page = -1;
    for (int b = range.first; b < range.stop; b += 32) {
      if constexpr (!Sliding) {
        if (b == range.first || !(b & 255)) page = data.pt.at(b>>8);
        slot = b & 255;
      }
      const int tile = Sliding ? slot/32 : page*8+slot/32;
      CHECK(tile == data.index(b));
      const auto& f = data.frag.at(tile);
      if constexpr (Sliding) slot = slot+32 == 2304 ? 0 : slot+32;
      float a[16][32]{};
      product(q, f.k, a);
      for (int r = 0; r < 16; ++r) {
        const int end = data.pos + base+r + 1, lo = Sliding ? pf::lower(end) : 0;
        if (r >= n || b >= end || b+32 <= lo) {
          std::fill_n(a[r], 32, 0.f);
          continue;
        }
        float m = part.m[r], nm = m;
        for (int i = 0; i < 32; ++i) {
          a[r][i] = b+i >= lo && b+i < end ? a[r][i]*f.scale[i] : -1e30f;
          nm = std::max(nm, a[r][i]);
        }
        float alpha = m > -1e29f ? std::exp2((m-nm)*log2e) : 0.f;
        part.m[r] = nm;
        if (alpha != 1.f) for (float& x : part.out[r]) x *= alpha;
        for (float& x : a[r]) x = std::exp2((x-nm)*log2e);
        part.l[r] = std::fma(part.l[r], alpha, sum32(a[r]));
        if (data.q8 && alpha != 1.f) {
          int hit[2]{};
          for (int h = 0; h < 2; ++h) for (int i = 0; i < 8; ++i) {
            int k = 8*h+i;
            if (a[r][k] == 1.f) hit[h] = k;
            if (a[r][k+16] == 1.f) hit[h] = k+16;
          }
          part.best[r] = b + std::max(hit[0],hit[1]);
        }
        if (data.needle >= b && data.needle < b+32) {
          const float spike = a[r][data.needle-b];
          CHECK(spike == 1.f && half(spike) == spike);
        }
        for (float& x : a[r]) x = half(x);
      }
      // Stale slots are poisoned, including partial pages. Per-row masking
      // also suppresses any 0 * NaN at a causal or sliding boundary.
      const int left = Sliding ? pf::lower(data.pos+base+n) : 0;
      if (b >= left && b+32 <= data.pos+base+1) product(a, f.v, part.out);
      else for (int r = 0; r < n; ++r) {
        const int end = data.pos+base+r+1;
        for (int i = 0; i < 32; ++i) {
          if (b+i >= end || (Sliding && b+i < pf::lower(end))) continue;
          for (int d = 0; d < D; ++d)
            part.out[r][d] = std::fma(a[r][i], f.v[i][d], part.out[r][d]);
        }
      }
    }
    if (data.q8 && correct) for (int r = 0; r < n; ++r) {
      if (part.l[r] < 1.f || part.l[r] >= 2.f) continue;
      const int k = part.best[r];
      CHECK(k <= data.pos+base+r && (!Sliding || k > data.pos+base+r-2048));
      for (int d = 0; d < D; ++d) {
        const float v = data.value(k,d);
        part.out[r][d] += v-half(v);
      }
    }
  }
  for (int r = 0; r < n; ++r) {
    float gm = -1e30f, den = 0;
    for (auto& part : parts) gm = std::max(gm, part.m[r]);
    bool empty = false;
    for (auto& part : parts) {
      if (part.l[r] == 0) { empty = true; continue; }
      CHECK(!empty);
      const float w = std::exp2((part.m[r]-gm)*log2e);
      den = std::fma(w, part.l[r], den);
      for (int d = 0; d < D; ++d) out[r][d] = std::fma(w, part.out[r][d], out[r][d]);
    }
    CHECK(den >= 1.f);
    for (float& x : out[r]) x *= 1.f/den;
  }
}

struct Metrics {
  Stats fp, unsplit, drift;
  void merge(const Metrics& o) {
    fp.merge(o.fp); unsplit.merge(o.unsplit); drift.merge(o.drift);
  }
};
template<int D, bool Sliding>
Metrics compare(const Data<D, Sliding>& data, int head, int base, int t) {
  int n = std::min(16, t-base);
  Rng rng{0x63f4db5u + 577u*head + 11u*base + 313u*data.pos};
  float q[16][D]{}, qh[16][D]{}, ref[16][D]{}, y[16][D]{}, old[16][D]{};
  for (int r = 0; r < n; ++r) {
    for (int d = 0; d < D; ++d)
      q[r][d] = data.needle < 0 ? rng.sample() : data.target[d]+0.01f*rng.sample();
    normalize(q[r], data.gain);
    for (int d = 0; d < D; ++d) qh[r][d] = half(q[r][d]);
  }
  Metrics m;
  m.fp.min_mass = reference(data, q, base, n, ref);
  tiled(data, qh, base, t, Sliding ? 1 : pf::splits(t), y);
  tiled(data, qh, base, t, 1, old, false);
  for (int r = 0; r < n; ++r) for (int d = 0; d < D; ++d) {
    m.fp.add(y[r][d], ref[r][d]);
    m.unsplit.add(old[r][d], ref[r][d]);
    m.drift.add(y[r][d], old[r][d]);
  }
  return m;
}

template<int D, bool Sliding>
Metrics sweep(int pos, bool q8, int needle = -1) {
  using A = Data<D, Sliding>;
  constexpr int group = A::heads/A::kvh;
  std::array<Metrics, 4> by_width;
  for (int kv = 0; kv < (needle < 0 ? A::kvh : 1); ++kv) {
    const A data(pos,kv,q8,needle);
    struct Job { int wi, head, base; };
    std::vector<Job> jobs;
    for (int wi = 3; wi >= (needle < 0 ? 0 : 3); --wi)
      for (int h = 0; h < (needle < 0 ? group : 1); ++h)
        for (int b = 0; b < widths[wi]; b += 16) jobs.push_back({wi, group*kv+h, b});
    std::vector<Metrics> result(jobs.size());
    std::atomic<size_t> next{};
    auto work = [&]() {
      for (size_t i; (i = next++) < jobs.size();) {
        const auto [w,h,b] = jobs[i];
        result[i] = compare(data, h, b, widths[w]);
      }
    };
    std::vector<std::thread> pool;
    const unsigned nt = std::clamp(std::thread::hardware_concurrency(), 1u, 12u);
    for (unsigned i = 1; i < nt; ++i) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
    for (size_t i = 0; i < jobs.size(); ++i) by_width[jobs[i].wi].merge(result[i]);
  }
  Metrics total;
  for (int wi = 0; wi < 4; ++wi) {
    auto& m = by_width[wi];
    if (!m.fp.n) continue;
    CHECK(m.fp.n == uint64_t(widths[wi]) * D * (needle < 0 ? A::heads : 1));
    total.merge(m);
    std::printf("HD=%d %s %s pos=%d T=%d n=%llu max=%.10g rms=%.10g", D,
                Sliding ? "ring" : "full", q8 ? "q8" : "f16", pos, widths[wi],
                (unsigned long long)m.fp.n, m.fp.peak, m.fp.rms());
    if (needle >= 0) std::printf(" needle=%d min_mass=%.9g", needle, m.fp.min_mass);
    std::printf(" unsplit_max=%.10g unsplit_rms=%.10g change_max=%.10g change_rms=%.10g",
                m.unsplit.peak, m.unsplit.rms(), m.drift.peak, m.drift.rms());
    std::puts("");
    std::fflush(stdout);
  }
  return total;
}

template<int D> bool spikes() {
  bool ok = true;
  for (int at : {40960, 40000, 72704}) for (bool q8 : {true, false}) {
    auto m = sweep<D, false>(at == 72704 ? 145408 : 81920, q8, at);
    ok &= m.fp.min_mass > 0.95f && m.fp.peak < 5e-4f;
  }
  return ok;
}
template<int D, bool Sliding> void matrix(Stats& all) {
  for (bool q8 : {true, false}) {
    Metrics total;
    for (int pos : positions) total.merge(sweep<D, Sliding>(pos, q8));
    const auto& s = total.fp;
    std::printf("TOTAL HD=%d %s %s n=%llu max=%.10g rms=%.10g unsplit_max=%.10g unsplit_rms=%.10g\n", D,
                Sliding ? "ring" : "full", q8 ? "q8" : "f16",
                (unsigned long long)s.n, s.peak, s.rms(), total.unsplit.peak, total.unsplit.rms());
    // The production sliding path retains exactly the unsplit operand order.
    if (Sliding && !q8) CHECK(total.drift.peak == 0.f);
    if (D == 128 && !Sliding && q8) CHECK(s.rms() <= total.unsplit.rms());
    all.merge(s);
  }
}
} // namespace

int main(int argc, char** argv) {
  const bool only_needles = argc == 2 && std::strcmp(argv[1], "--needles-only") == 0;
  CHECK(argc == 1 || only_needles);
  ranges();
  arithmetic();
  bool ok = spikes<128>();
  ok &= spikes<256>();
  if (!only_needles) {
    Stats all;
    matrix<128,true>(all);
    matrix<256,true>(all);
    matrix<128,false>(all);
    matrix<256,false>(all);
    std::printf("ALL 192 cases n=%llu max=%.10g rms=%.10g\n",
                (unsigned long long)all.n, all.peak, all.rms());
  }
  std::printf("%s CPU prefill model, 12 needle cases (max < 5e-4, mass > 0.95)\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
