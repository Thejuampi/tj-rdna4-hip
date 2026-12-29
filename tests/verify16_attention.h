// CPU attention model. Compare the real staging and exp guard against a
// direct per-token split implementation, then an independent, unsplit
// FP64 softmax. Matrix products use ordered host FMAs, not GPU emulation.
namespace attention_cpu {
constexpr int ctx = 294912, ring = 2304, nq = 16 * 32;
using Half = _Float16;
// The MSVC standard library packs std::array at 8-byte alignment.
struct alignas(32) Vec {
  float8 v[16];
  float8& operator[](int i) { return v[i]; }
  const float8& operator[](int i) const { return v[i]; }
  float8* begin() { return v; }
  float8* end() { return v+16; }
};
using Scores = std::array<float, 32>;
struct alignas(32) State { Vec out{}; float m = -1e30f, l = 0; };
struct Exact { double out[128]{}, den = 0; };
struct Tile { Vec k[32], v[32], unrounded[32]; float scale[32], ks[32]; };

unsigned random_word(unsigned& x) {
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  return x;
}

template<bool Sliding>
v16::Range reference_range(int p, int s) {
  const int length = Sliding ? std::min(p+1, 2048) : p+1;
  const int n = (length + 31) >> 5, start = p + 1 - length;
  return {start + s*n, std::min(start + (s+1)*n, p+1)};
}

template<bool Sliding> void schedules() {
  // Test the endpoints of all 16 waves for every legal initial position.
  for (int pos = 0; pos <= ctx-16; ++pos) for (int s = 0; s < 32; ++s) {
    auto b = v16::tiles<Sliding>(pos, s);
    for (int t = 0; t < 16; ++t) {
      auto r = reference_range<Sliding>(pos+t, s), a = v16::range<Sliding>(pos+t, s);
      require(a.lo == r.lo && a.end == r.end, "wrong split boundary");
      require(b.first <= r.lo && b.stop >= r.end, "tile union omits a key");
      require(b.interior >= r.lo && b.limit <= r.end, "interior violates causal mask");
      if (!t) require(b.first == r.lo && b.limit == (r.end & ~31), "bad first wave");
      if (t == 15) require(b.stop == r.end && b.interior == ((r.lo+31)&~31), "bad last wave");
    }
  }
}

struct Cache {
  std::vector<int8_t> k, v;
  std::vector<Half> ks, vs, sk, sv;
  std::vector<int> pages;
  int first, stop;
  Cache(int pos, bool slide) : first(slide ? std::max(0, pos-2047) : 0), stop(pos+16) {
    const int n = (stop + 255) / 256;
    if (slide) {
      sk.assign(ring * 256, NAN);
      sv.assign(ring * 256, NAN);
    } else {
      k.resize(n * 256 * 256); v.resize(k.size());
      ks.assign(n * 512, NAN); vs.assign(ks.size(), NAN);
      // Reverse physical page order and rotate through page zero.
      for (int i = 0; i < n; ++i) pages.push_back((n + n/2 - i) % n);
    }
    for (int p = first; p < stop; ++p) for (int h = 0; h < 2; ++h) {
      unsigned seed = 1 + 2*p + h;
      int slot = slide ? p % ring : pages[p/256]*256+p%256;
      int g = 2*(slot/256)+h;
      if (!slide) {
        ks[slot*2+h] = Half((220 + random_word(seed)%900) / 65536.f);
        vs[g*256+p%256] = Half((180 + random_word(seed)%320) / 262144.f);
      }
      for (int d = 0; d < 128; ++d) {
        int a = int(random_word(seed) % 255)-127, b = int(random_word(seed) % 255)-127;
        if (slide) {
          sk[slot * 256 + 128*h + d] = Half(a/64.f);
          sv[(128*h + d)*ring + slot] = Half(b/1024.f);
        } else {
          k[slot * 256 + 128*h + d] = int8_t(a);
          v[(g*128 + d)*256 + p%256] = int8_t(b);
        }
      }
    }
  }
};

struct Bank { half8 k[512], v[512]; float scale[32]; };

template<bool Sliding>
void stage(const Cache& cache, int kb, int kv, int page, Bank& bank, Tile& a, Tile& b) {
  for (int tid = 0; tid < 512; ++tid) {
    lc::PackedTile packed{};
    if constexpr (Sliding) {
      lc::stage_tile<true>(tid, packed, cache.sk.data() + (kb%ring)*256 + kv*128,
          cache.sv.data() + kv*128*ring + kb%ring, bank.k, bank.v, nullptr);
    } else {
      lc::load_tile(packed, tid, kb, page, kv, cache.k.data(), cache.v.data(), cache.ks.data(), cache.vs.data());
      lc::stage_tile<false>(tid, packed, nullptr, nullptr, bank.k, bank.v, bank.scale);
    }
  }
  // Read each WMMA fragment through the consumer address, independently
  // decode the raw logical key, and check the complete 32 x 128 tile.
  for (int j = 0; j < 32; ++j) {
    int p = kb+j;
    int slot = Sliding ? p%ring : cache.pages.at(p/256)*256 + p%256;
    int group = (slot/256)*2 + kv;
    b.ks[j] = Sliding ? 1.f : float(cache.ks[slot*2+kv]);
    b.scale[j] = b.ks[j] * ATTN_SCALE;
    a.scale[j] = Sliding ? ATTN_SCALE : bank.scale[j];
    bool valid = p >= cache.first && p < cache.stop;
    if (valid) require(a.scale[j] == b.scale[j], "key factor mismatch");
    for (int u = 0; u < 16; ++u) {
      a.k[j][u] = __builtin_convertvector(bank.k[v16::kfrag(j, u)], float8);
      for (int i = 0; i < 8; ++i) {
        const int d = 8*u+i;
        a.v[j][u][i] = float(bank.v[v16::vfrag(d, j/8)][j%8]);
        if (!valid) continue; // includes poisoned padding and unwritten ring slots
        float k = Sliding ? float(cache.sk[slot*256 + kv*128+d]) : float(cache.k[slot*256 + kv*128+d]);
        float v = Sliding ? float(cache.sv[(kv*128+d)*ring+slot]) :
            cache.v[(group*128+d)*256 + p%256] * float(cache.vs[group*256 + p%256]);
        b.k[j][u][i] = k;
        b.v[j][u][i] = float(Half(v));
        b.unrounded[j][u][i] = v;
        require(a.k[j][u][i] == k && a.v[j][u][i] == float(Half(v)), "bad LDS or page address");
      }
    }
  }
}

// Q is a multiple of 2^-8 with |numerator| <= 1024. Every K is int8
// or an int8 times 2^-6. Even the sum of absolute integer products fits
// in 24 bits, so QK here is exact, independent of WMMA reassociation.
float dot(const Vec& q, const Vec& k) {
  float8 x{};
  for (int u = 0; u < 16; ++u) x += q[u] * k[u];
  return ((x[0]+x[1])+(x[2]+x[3])) + ((x[4]+x[5])+(x[6]+x[7]));
}

template<bool Candidate> float sum32(const Scores& p) {
  if constexpr (Candidate) {
    auto half = [&](int j) {
      float v[8];
      for (int i = 0; i < 8; ++i) v[i] = p[j+i]+p[16+j+i];
      return ((v[0]+v[1])+(v[2]+v[3])) + ((v[4]+v[5])+(v[6]+v[7]));
    };
    return half(0) + half(8);
  } else {
    float x[16];
    for (int i = 0; i < 16; ++i) x[i] = p[i] + p[i+16];
    for (int off = 1; off < 16; off *= 2)
      for (int i = 0; i < 16; i += 2*off) x[i] += x[i+off];
    return x[0];
  }
}

template<bool Candidate>
void consume(State& state, Exact& exact, const Vec& q, const Tile& tile,
             int kb, v16::Range r, bool interior) {
  if (r.lo >= r.end || kb >= r.end || kb + 32 <= r.lo) return;
  Scores scores;
  float nm = state.m;
  for (int j = 0; j < 32; ++j) {
    bool valid = interior || (kb+j >= r.lo && kb+j < r.end);
    if (!valid) { scores[j] = -1e30f; continue; }
    const float product = dot(q, tile.k[j]);
    scores[j] = product * tile.scale[j];
    nm = std::max(nm, scores[j]);
    if constexpr (!Candidate) {
      // No FP16 V rounding, no probability rounding and no split softmax.
      double w = std::exp(double(product) * tile.ks[j] / std::sqrt(128.0));
      exact.den += w;
      for (int d = 0; d < 128; ++d)
        exact.out[d] += w * double(tile.unrounded[j][d/8][d%8]);
    }
  }
  float sf;
  if (Candidate && interior) {
    float8 a[2], b[2];
    std::memcpy(a, scores.data(), sizeof a);
    std::memcpy(b, scores.data()+16, sizeof b);
    sf = lc::verify_exp(a[0], b[0], state.m, nm);
    require(sf == lc::verify_exp(a[1], b[1], state.m, nm), "rescale mismatch");
    std::memcpy(scores.data(), a, sizeof a);
    std::memcpy(scores.data()+16, b, sizeof b);
  } else {
    sf = state.m > -1e29f ? std::exp2((state.m - nm)*LOG2E) : 0.f;
    for (float& x : scores) x = std::exp2((x - nm)*LOG2E);
  }
  state.m = nm;
  state.l = std::fma(state.l, sf, sum32<Candidate>(scores));
  if (!Candidate || sf != 1.f) for (auto& z : state.out) z *= sf;
  for (int j = 0; j < 32; ++j) {
    if (!interior && (kb+j < r.lo || kb+j >= r.end)) {
      require(scores[j] == 0.f, "nonzero masked probability");
      continue; // zero probability AND zero V, even if the stale slot is NaN
    }
    float8 prob = float(Half(scores[j])) + float8{};
    for (int u = 0; u < 16; ++u)
      state.out[u] = __builtin_elementwise_fma(tile.v[j][u], prob, state.out[u]);
  }
}

Vec merge(const State* splits, int row) {
  float m = -1e30f, den = 0;
  Vec out{};
  int active = 0;
  while (active < 32 && splits[active*nq+row].l != 0.f) ++active;
  for (int s = active; s < 32; ++s) require(splits[s*nq+row].l == 0.f, "noncontiguous splits");
  for (int s = 0; s < active; ++s) m = std::max(m, splits[s*nq+row].m);
  for (int s = 0; s < 32; ++s) {
    auto& z = splits[s*nq+row];
    if (z.l == 0) continue;
    const float w = std::exp2((z.m-m)*LOG2E);
    den = std::fma(w, z.l, den);
    for (int u = 0; u < 16; ++u)
      out[u] = __builtin_elementwise_fma(z.out[u], w + float8{}, out[u]);
  }
  require(den > 0.f, "empty merged attention");
  for (auto& v : out) {
    if (active < 32) v += 0.f;
    v *= 1.f / den;
  }
  return out;
}

template<bool Sliding> void attention(int pos) {
  Cache cache(pos, Sliding);
  std::vector<Vec> queries(nq);
  unsigned seed = 0x1201u + pos;
  for (auto& q : queries) for (auto& x : q)
    for (int i = 0; i < 8; ++i) x[i] = (int(random_word(seed)%2048)-1024) / 256.f;
  std::vector<State> candidate(nq*32), baseline(nq*32);
  std::vector<Exact> exact(nq*32);
  parallel(64, [&](int id) {
    const int s = id % 32, kv = id / 32;
    const auto b = v16::tiles<Sliding>(pos,s);
    if (b.first >= b.stop) return;
    Bank banks[2];
    Tile a, ref;
    int page = -1;
    for (int kb = b.first & ~31; kb < b.stop; kb += 32) {
      bool interior = !Sliding && kb >= b.interior && kb < b.limit;
      if (!Sliding && (!interior || kb == b.interior || kb%256 == 0))
        page = cache.pages.at(kb/256);
      stage<Sliding>(cache, kb, kv, page, banks[(kb/32)&1], a, ref);
      for (int t = 0; t < 16; ++t) {
        auto r = v16::range<Sliding>(pos+t, s);
        auto original = reference_range<Sliding>(pos+t, s);
        for (int c = 0; c < 16; ++c) {
          int row = t*32 + kv*16 + c, index = s*nq+row;
          consume<true>(candidate[index], exact[index], queries[row], a, kb, r, interior);
          consume<false>(baseline[index], exact[index], queries[row], ref, kb, original, false);
        }
      }
    }
  });
  double peak = 0;
  for (int i = 0; i < nq; ++i) {
    Vec result = merge(candidate.data(), i), old = merge(baseline.data(), i);
    double den = 0, sums[128]{};
    for (int s = 0; s < 32; ++s) {
      const int idx = s*nq + i;
      const State& a = candidate[idx];
      const State& b = baseline[idx];
      require(a.m == b.m && a.l == b.l && !std::memcmp(&a.out, &b.out, sizeof a.out), "split mismatch");
      den += exact[idx].den;
      for (int d = 0; d < 128; ++d) sums[d] += exact[idx].out[d];
    }
    require(!std::memcmp(&old, &result, sizeof result), "merged bits differ");
    for (int d = 0; d < 128; ++d) {
      double diff = std::abs(result[d/8][d%8] - sums[d]/den);
      require(std::isfinite(diff), "NaN from stale tile");
      peak = std::max(peak, diff);
    }
  }
  std::printf("%-5s pos=%6d 65536 outputs, baseline bit differences=0, max abs vs FP64=%.9g\n",
              Sliding ? "slide" : "Q8", pos, peak);
  std::fflush(stdout);
  require(peak < 1e-4, "attention exceeds FP64 tolerance");
}
} // namespace attention_cpu

void test_attention() {
  using namespace attention_cpu;
  schedules<false>();
  schedules<true>();
  std::puts("PASS all 294897 positions x 16 tokens x 32 splits x 2 layouts");
  std::fflush(stdout);
  for (int pos : {0, 25, 249, 2040, 2296, 16377, 16384, 81920, 145408, 145433, 294896}) {
    attention<false>(pos);
    attention<true>(pos);
  }
}
