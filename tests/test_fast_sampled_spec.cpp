// CPU only. Replay the two HIP selection passes, then use the engine's
// target-first loop and sampler. The oracle always sees the whole vocabulary.
#include "sampler.h"
#include "tree_policy.h"
#include "suffix_draft.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
using namespace rdna4;
using IDs = std::vector<int>;
using Floats = std::vector<float>;
using topk::Entry;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)
static_assert(VOCAB == 202048 && topk::width == 128 && topk::rows == 16);

SamplerParams params(double t, uint64_t seed, int k = 64) {
  return {.temp=t, .top_p=0.95, .min_p=0.05, .top_k=k, .seed=seed, .has_seed=true};
}

// Same stripe addressing, padding, radix walk, rank and scatter predicate.
// Serialize the atomics in reverse thread order so output is not ID-sorted.
template<int N, bool Final, class Load>
void block(int valid, Load load, Entry* out, float* excluded = nullptr) {
  constexpr int lanes = topk::threads, items = (N + lanes - 1) / lanes;
  std::array<uint64_t, items * lanes> keys{};
  for (int i = 0; i < valid; ++i) {
    const Entry e = load(i);
    keys[i] = topk::key(e.raw, e.id);
  }
  auto histogram = [&](topk::Cut cut, int shift, unsigned rank) -> topk::Bucket {
    unsigned bins[8][257]{};
    for (size_t i = 0; i < keys.size(); ++i)
      if (cut.matches(keys[i])) ++bins[i & 7][(keys[i] >> shift) & 255];
    unsigned above = 0;
    for (unsigned tid = 0; tid < lanes; ++tid) {
      const unsigned digit = 255 - tid;
      unsigned count = 0;
      for (auto& stripe : bins) count += stripe[digit];
      if (above < rank && rank <= above + count) return {digit, above, count};
      above += count;
    }
    throw std::runtime_error("radix rank lost");
  };
  const auto cut = topk::select(histogram);
  int matches = 0, dst = 0;
  for (int tid = lanes - 1; tid >= 0; --tid) {
    unsigned selected = 0;
    for (int j = 0; j < items; ++j) {
      const int i = tid + j * lanes;
      if (cut.matches(keys[i])) {
        CHECK(i < valid);
        ++matches;
        if constexpr (Final) *excluded = load(i).raw;
      }
      if (cut.take(keys[i], Final)) selected |= 1u << j;
    }
    while (selected) {
      const int i = tid + std::countr_zero(selected) * lanes;
      CHECK(i < valid && dst < topk::keep - int(Final));
      out[dst++] = load(i);
      selected &= selected - 1;
    }
  }
  CHECK(matches == 1 && dst == topk::keep - int(Final));
}

void extract(const float* raw, topk::Batch& batch, int r) {
  std::array<Entry, topk::tiles * topk::keep> parts;
  for (int t = 0; t < topk::tiles; ++t) {
    const int base = t * topk::tile;
    block<topk::tile, false>(std::min(topk::tile, VOCAB - base),
      [&](int i) { return Entry{raw[base+i], base+i}; }, parts.data() + t * topk::keep);
  }
  std::array<Entry, topk::width> winners;
  block<topk::tiles * topk::keep, true>(int(parts.size()), [&](int i) { return parts[i]; },
                                       winners.data(), &batch.row[r].excluded);
  for (int i = 0; i < topk::width; ++i) batch.row[r].store(i, winners[i]);

  // Independent comparison, without the radix key or its tie logic.
  IDs ids(VOCAB);
  std::iota(ids.begin(), ids.end(), 0);
  auto better = [&](int a, int b) {
    if (std::isnan(raw[a]) != std::isnan(raw[b])) return std::isnan(raw[a]);
    if (raw[a] > raw[b]) return true;
    if (raw[b] > raw[a]) return false;
    return a < b;
  };
  std::partial_sort(ids.begin(), ids.begin() + topk::keep, ids.end(), better);
  auto bits = [](float v) { return std::bit_cast<uint32_t>(v); };
  CHECK(bits(batch.row[r].excluded) == bits(raw[ids[topk::width]]));
  std::sort(ids.begin(), ids.begin() + topk::width);
  std::array<int, topk::width> got;
  for (int i = 0; i < topk::width; ++i) {
    auto e = batch.row[r].load(i);
    CHECK(bits(e.raw) == bits(raw[e.id]));
    got[i] = e.id;
  }
  std::sort(got.begin(), got.end());
  CHECK(std::equal(got.begin(), got.end(), ids.begin()));
}

void reference_logits(const float* raw, float* capped) {
  for (int i = 0; i < VOCAB; ++i)
    capped[i] = 20.0f * std::tanh(raw[i] * 0.19611613513818404f / 20.0f);
}

struct Trace {
  Sampler sequential, live;
  IDs expected_history, resident;
  int anchor = 17;
  std::array<int, 16> expected{};
  std::array<std::mt19937_64, 16> states;
  explicit Trace(SamplerParams p) : sequential(p), live(p) {
    // Exercise both sides of the rolling 2048-token penalty window.
    for (int i = 0; i < 2351; ++i) resident.push_back((i*37) % 251);
    expected_history = resident;
    expected_history.push_back(anchor);
  }
  void reference(int row, const float* capped, const IDs* allowed) {
    expected[row] = sequential.pick(capped, VOCAB, expected_history, allowed);
    expected_history.push_back(expected[row]);
    states[row] = sequential.rng_state();
  }
  void round(int number, int reach, const topk::Batch* compact, float* full,
             const std::array<IDs, 16>* masks = nullptr) {
    DraftProposal draft;
    const bool bonus = reach == 16 || number % 3 == 1;
    const bool cancel = !bonus && number % 3 == 2;
    draft.size = bonus ? reach - 1 : 15;
    std::copy_n(expected.begin(), std::min(reach, 15), draft.ids.begin());
    if (!bonus && !cancel) draft.ids[reach-1] = (expected[reach-1] + 1) % VOCAB;
    int draws = 0, emits = 0, reads = 0;
    const int committed = commit_target_first(draft, [&](int r) {
      CHECK(r == draws++ && r < reach); // no work past the first invalid row
      resident.push_back(r ? draft.ids[r-1] : anchor);
      const IDs* allowed = masks ? &(*masks)[r] : nullptr;
      const int tok = live.sample_row(compact, r, resident, allowed, [&](int row) {
        CHECK(full && row == reads++);
        return full + row * VOCAB;
      });
      CHECK(live.rng_state() == states[r]);
      return tok;
    }, [&](int tok) {
      CHECK(tok == expected[emits++]);
      anchor = tok;
      return !cancel || emits < reach;
    });
    CHECK(committed == reach && draws == reach && emits == reach);
    CHECK(reads == (compact ? 0 : reach));
    CHECK(expected_history.size() == resident.size() + 1 && expected_history.back() == anchor);
    CHECK(std::equal(resident.begin(), resident.end(), expected_history.begin()));
    CHECK(live.rng_state() == sequential.rng_state());
  }
};

void compact_traces() {
  std::mt19937_64 random(0xe241);
  Trace traces[] = {Trace(params(0.35, 17)), Trace(params(0.7, 101)), Trace(params(1.0, 17))};
  topk::Batch batch{};
  Floats raw(VOCAB), capped(VOCAB);
  int steps = 0;
  for (int n = 0; steps < 2048; ++n) {
    const int reach = std::min(1 + n % 16, 2048 - steps);
    for (int r = 0; r < reach; ++r, ++steps) {
      for (float& x : raw) x = float(int(random() & 0xfffff) - 524288) / 32768.f;
      // Alternate dense rows and sparse, partly tied leaders. Some rounds
      // put all global winners in the final, short tile.
      if (steps % 3 != 0) {
        const int base = int(random() % VOCAB);
        for (int i = 0; i < 160; ++i) {
          const int id = steps % 3 == 1 ? (base + 7907*i) % VOCAB : VOCAB - 1 - i;
          raw[id] = 55.f - float(i / 3) * 0.70f;
        }
      }
      extract(raw.data(), batch, r);
      reference_logits(raw.data(), capped.data());
      for (auto& trace : traces) trace.reference(r, capped.data(), nullptr);
    }
    for (auto& trace : traces) trace.round(n, reach, &batch, nullptr);
  }
  std::printf("PASS %d raw top-128 sets + rank 129, %d compact ID and MT19937-64 comparisons, zero full reads\n",
              steps, 3*steps);
}

void penalty_traces() {
  auto p = params(0.7, 101);
  p.penalty = 1.21;
  p.frequency = 0.16;
  p.presence = 0.37;
  CHECK(!p.can_use_top128(nullptr));
  Trace trace(p);
  Floats raw(16 * VOCAB), capped(VOCAB);
  std::array<IDs, 16> masks;
  std::mt19937 random(46);
  int steps = 0;
  for (int n = 0; steps < 1088; ++n) {
    const int reach = 1 + n % 16;
    for (int r = 0; r < reach; ++r, ++steps) {
      float* row = raw.data() + r * VOCAB;
      std::fill_n(row, VOCAB, -55.f);
      // The unmasked top 128 are forbidden. Include negative scores, live
      // history, duplicate and invalid mask IDs, and many viable alternatives.
      std::fill_n(row + 800, 128, 88.f);
      auto& mask = masks[r];
      mask = {-1, VOCAB, 13, 13, trace.expected_history.back()};
      for (int i = 0; i < 251; ++i) {
        row[i] = float(int(random() % 120) - 50) / 10.f;
        if ((i + steps) % 3) mask.push_back(i);
      }
      row[trace.expected_history.back()] = 9.0f;
      reference_logits(row, capped.data());
      trace.reference(r, capped.data(), &mask);
    }
    trace.round(n, reach, nullptr, raw.data(), &masks);
  }
  std::printf("PASS %d masked, penalized ID and MT19937-64 comparisons, only reached rows sampled\n", steps);
}

void nucleus_sums() {
  constexpr int row = 9;
  topk::Batch batch{};
  Floats raw(VOCAB), capped(VOCAB);
  for (double t : {0.6, 0.7, 0.8, 1.0}) {
    auto p = params(t, 101, 0);
    p.min_p = 0;
    auto prepare = [&] {
      extract(raw.data(), batch, row);
      reference_logits(raw.data(), capped.data());
      const double peak = *std::max_element(capped.begin(), capped.end());
      double sum = 0;
      for (float x : capped) sum += std::exp((x - peak) / t);
      return sum;
    };
    // Observe try_top128's -1 at the full-row callback, before any RNG draw.
    auto check = [&](double total, bool fallback, int draws = 1) {
      Sampler live(p), oracle(p);
      for (int n = 0; n < draws; ++n) {
        int reads = 0;
        Floats copy;
        const int got = live.sample_row(&batch, row, {}, nullptr, [&](int r) {
          CHECK(r == row && ++reads == 1 && live.rng_state() == oracle.rng_state());
          copy = raw;
          return copy.data();
        }, -1, total);
        CHECK(reads == int(fallback));
        CHECK(got == oracle.pick(capped.data(), VOCAB, {}));
        CHECK(live.rng_state() == oracle.rng_state());
      }
    };
    auto raw_weight = [t](double w) {
      return float(std::atanh(t * std::log(w) / SOFTCAP) * SOFTCAP / SOFTMULT);
    };

    // Rank 129 has weight .001, but only a small part of the tail is that heavy.
    std::fill(raw.begin(), raw.end(), -1000.f);
    std::fill_n(raw.begin(), 200, raw_weight(0.001));
    for (int i = 0; i < 10; ++i) raw[VOCAB - 1 - 997*i] = 0.f;
    const double exact = prepare();
    check(-1.0, true);
    check(exact, false, 32);
    check(std::numeric_limits<double>::quiet_NaN(), true);
    batch.row[row].raw[7] = std::numeric_limits<float>::quiet_NaN();
    check(exact, true);

    // The first token carries 95% of the mass, within the GPU error interval.
    std::fill(raw.begin(), raw.end(), -1000.f);
    raw[0] = 0.f;
    std::fill_n(raw.begin() + 1, 256, raw_weight(1.0 / (19 * 256)));
    const double boundary = prepare();
    CHECK(1 / (boundary * 0.999) > p.top_p && 1 / (boundary * 1.001) < p.top_p);
    check(boundary, true);

    // Both mass bounds select rank 128, tied with the first omitted token.
    std::fill(raw.begin(), raw.end(), -1000.f);
    std::fill_n(raw.begin(), 134, 0.f);
    const double tied = prepare();
    CHECK(127 / (tied * 0.999) < p.top_p && 128 / (tied * 1.001) > p.top_p);
    CHECK(batch.row[row].excluded == 0.f);
    check(tied, true);
  }
  std::puts("PASS top-p GPU sums at 4 temperatures, 128 exact ID/RNG comparisons, wide tail, boundary, NaN and tie fallbacks");
}

void boundaries() {
  Floats raw(VOCAB, -50.f), capped(VOCAB);
  topk::Batch batch{};
  auto check = [&](SamplerParams p, const IDs* mask, bool need_full, int avoid = -1) {
    extract(raw.data(), batch, 0);
    reference_logits(raw.data(), capped.data());
    const IDs history{42, 42, 123, 13, 0};
    Sampler a(p), b(p);
    const int expected = a.pick(capped.data(), VOCAB, history, mask, avoid);
    int reads = 0;
    Floats copy = raw;
    const int got = b.sample_row(&batch, 0, history, mask, [&](int row) {
      CHECK(row == 0 && ++reads == 1 && b.rng_state() == std::mt19937_64(p.seed));
      return copy.data();
    }, avoid);
    CHECK(got == expected && a.rng_state() == b.rng_state() && reads == int(need_full));
  };
  auto p = params(1, 101);
  for (int i = 0; i < 260; ++i) raw[VOCAB-1-i] = 48.f - i * 0.25f;
  const IDs empty, mask{13, 0, 42, 42, -1, VOCAB};
  CHECK(!p.can_use_top128(&empty) && !p.can_use_top128(&mask));
  // A late constraint with no valid IDs must fail just as it does on decode1.
  extract(raw.data(), batch, 0);
  const IDs invalid{-1, VOCAB};
  for (const auto* denied : {&empty, &invalid}) {
    Sampler live(p);
    const auto before = live.rng_state();
    Floats copy = raw;
    bool rejected = false;
    try {
      live.sample_row(&batch, 0, {}, denied, [&](int) { return copy.data(); });
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    CHECK(rejected && live.rng_state() == before);
  }
  check(p, nullptr, true, VOCAB-1);
  check(p, &mask, true); // a constraint appeared after compact readback
  for (int k : {0, 1, 63, 64, 127, 128, 129, VOCAB}) {
    p.top_k = k;
    CHECK(p.can_use_top128(nullptr));
    check(p, nullptr, false); // top_p=0.95 / min_p=0.05 proves top-128 exact even for top_k=0 or >128
  }
  {
    auto u = params(1.0, 101, 0);
    u.top_p = 1.0;
    u.min_p = 0.0;
    CHECK(!u.can_use_top128(nullptr));
    check(u, nullptr, true);

    // OpenAI-style top_p only (top_k=0, min_p=0): exact fast path when rank-129
    // tail bound proves the nucleus cannot change, exact fallback otherwise.
    u.top_p = 0.95;
    CHECK(u.can_use_top128(nullptr));
    check(u, nullptr, true); // saturated tanh tail here has >4% upper bound -> must fall back

    Floats saved = raw;
    std::fill(raw.begin(), raw.end(), -30.f);
    for (int i = 0; i < 200; ++i) raw[VOCAB - 1 - i] = 20.f - i * 0.4f;
    u.temp = 0.6;
    check(u, nullptr, false); // sharp realistic distribution -> exact top-128 fast path (0 full reads)

    for (int i = 0; i < 300; ++i) raw[i] = 20.f;
    check(u, nullptr, true); // flat distribution (>128 tied tokens) -> exact fallback
    raw = std::move(saved);
  }
  p = params(0.35, 17);
  for (auto field : {&SamplerParams::penalty, &SamplerParams::frequency, &SamplerParams::presence}) {
    auto q = p;
    q.*field = field == &SamplerParams::penalty ? 0.8 : -2.0;
    CHECK(!q.can_use_top128(nullptr));
    check(q, nullptr, true);
  }
  p.temp = 0;
  p.penalty = 1.25;
  check(p, nullptr, true);
  p = params(0.7, 17);
  for (int i = 0; i < VOCAB; ++i) raw[i] = i & 1 ? -0.f : 0.f;
  check(p, nullptr, true);
  for (int i = 0; i < VOCAB; ++i) raw[i] = 2000.f + i * 0.01f;
  check(p, nullptr, true); // distinct raw logits collapse after FP32 tanh
  p.top_k = 128;
  check(p, nullptr, true);
  std::fill(raw.begin(), raw.end(), -std::numeric_limits<float>::infinity());
  raw.back() = std::numeric_limits<float>::infinity();
  check(p, nullptr, true);
  raw[203] = std::numeric_limits<float>::quiet_NaN();
  check(p, nullptr, true);
  std::puts("PASS K boundaries, single penalties, avoid, late mask, signed zeros, saturation, infinities and NaN");
}

void tree_distribution(bool conditional) {
  topk::Batch draft{};
  for (int d = 1; d <= 15; ++d)
    for (int j = 0; j < 128; ++j)
      draft.row[d].store(127-j, {-0.6f*j, j});
  SampleTree tree;
  const auto sampling = params(0.7, 117);
  if (conditional)
    TreePolicy::expand<16>(tree, draft, 999, 253, {sampling, nullptr, 16},
                           [](std::span<const int>) { return DraftProposal{}; });
  else tree.build(draft, 999, 253, 0.7);
  CHECK(!tree.layout.depth[0] && !tree.layout.path[0]);
  CHECK(tree.child(0, 0) > 0 && tree.child(0, 1) > 0 && tree.child(0, VOCAB-1) == -1);
  for (int i = 1; i < 16; ++i) {
    const int d = tree.layout.depth[i], parent = tree.parent[i];
    CHECK(parent < i && d == tree.layout.depth[parent]+1);
    CHECK(tree.child(parent, tree.token[i]) == i);
    CHECK(tree.layout.path[i] == (tree.layout.path[parent] | (uint64_t(i) << (4*d))));
  }

  // Exhaustively push target mass through the production walk, including
  // all misses, every sibling and each leaf. A callback can stop on a hit.
  std::vector<double> p(VOCAB), mass(VOCAB);
  for (int i = 0; i < VOCAB; ++i) p[i] = 1.0 / (i+1);
  const double sum = std::accumulate(p.begin(), p.end(), 0.0);
  for (double& x : p) x /= sum;
  double error = 0;
  for (int node = 0; node < 16; ++node) {
    std::fill(mass.begin(),mass.end(),0);
    const int depth = tree.layout.depth[node];
    for (int x = 0; x < VOCAB; ++x) {
      int step = 0;
      auto result = tree.walk([&](int row) {
        CHECK(row == int((tree.layout.path[node] >> (4*step)) & 15));
        if (step == depth) return x;
        return tree.token[(tree.layout.path[node] >> (4*(step+1))) & 15];
      }, [&](int id) {
        if (step++ < depth) return true;
        mass[id] += p[(x + node) % VOCAB];
        return false;
      });
      CHECK(result.last == node && result.rows == depth+1);
      CHECK(result.final_match == (tree.child(node,x) >= 0));
    }
    for (int x = 0; x < VOCAB; ++x)
      error = std::max(error, std::abs(mass[x] - p[(x + node) % VOCAB]));
  }
  CHECK(error == 0.0);

  // Also compare non-degenerate compact and full draws at every physical
  // row. Reconstruct its own history, including all off-spine ancestors.
  Sampler compact_sampler(sampling), full_sampler(sampling);
  Floats logits(VOCAB), full_scores(VOCAB);
  topk::Batch compact{};
  for (int node = 0; node < 16; ++node) {
    IDs history;
    for (int d = 0; d <= tree.layout.depth[node]; ++d)
      history.push_back(tree.token[(tree.layout.path[node] >> (4*d)) & 15]);
    std::fill(logits.begin(), logits.end(), -40.f);
    for (int j = 0; j < 160; ++j) logits[(node*137 + j*97) % VOCAB] = 24.f - 0.12f*j;
    extract(logits.data(), compact, node);
    reference_logits(logits.data(), full_scores.data());
    const int expected = full_sampler.pick(full_scores.data(), VOCAB, history);
    const int actual = compact_sampler.sample_row(&compact, node, history, nullptr, [](int) -> float* {
      throw std::runtime_error("unexpected full read");
    });
    CHECK(actual == expected && compact_sampler.rng_state() == full_sampler.rng_state());
  }

  // Steer the target onto a non-spine child, then miss or cancel.
  // Compare every draw to an independent full-vocabulary sampler.
  for (bool cancel : {false, true}) {
    Sampler live(sampling), oracle(sampling);
    Floats raw(VOCAB), capped(VOCAB);
    IDs history{999};
    topk::Batch target{};
    int draws = 0;
    auto result = tree.walk([&](int row) {
      CHECK(row == (draws ? tree.child(0, 1) : 0));
      std::fill(raw.begin(), raw.end(), -80.f);
      const int desired = draws ? VOCAB-1 : 1;
      raw[desired] = 80;
      for (int j = 0; j < 127; ++j) raw[500+j] = 1.f - j*0.1f;
      extract(raw.data(), target, row);
      reference_logits(raw.data(), capped.data());
      int expected = oracle.pick(capped.data(), VOCAB, history);
      int actual = live.sample_row(&target, row, history, nullptr, [&](int) -> float* {
        throw std::runtime_error("unexpected full read");
      });
      CHECK(actual == desired && actual == expected && live.rng_state() == oracle.rng_state());
      ++draws;
      history.push_back(actual);
      return actual;
    }, [&](int) { return !cancel; });
    CHECK(result.rows == draws && draws == (cancel ? 1 : 2) && result.final_match == cancel);
  }

  // Joint law of two draws with different conditional distributions,
  // including second draws outside the tree after a root miss.
  constexpr int N = 200000, bins = 4;
  int counts[bins][bins]{};
  SamplerParams sp{.temp=0.7, .seed=117, .has_seed=true};
  Sampler sampler(sp), oracle(sp);
  float scores[bins+1][bins]{};
  double prob[bins+1][bins]{};
  for (int r = 0; r <= bins; ++r) {
    double z = 0;
    for (int j = 0; j < bins; ++j) {
      scores[r][j] = -0.27f * ((j+r) % bins);
      z += prob[r][j] = std::exp(scores[r][j] / sp.temp);
    }
    for (double& w : prob[r]) w /= z;
  }
  // Keep one high-mass token outside the root's children.
  for (int j = 1; j < 16; ++j) if (tree.token[j] == 2) tree.token[j] = VOCAB-1;
  int misses = 0;
  for (int i = 0; i < N; ++i) {
    int a = -1, b = -1;
    const auto r = tree.walk([&](int row) {
      return sampler.pick(scores[row ? tree.token[row]+1 : 0],bins,{});
    }, [&](int id) {
      if (a < 0) { a = id; return true; }
      b = id;
      return false;
    });
    if (r.rows == 1) {
      CHECK(b < 0);
      ++misses;
      b = sampler.pick(scores[a+1],bins,{});
    }
    CHECK(a == oracle.pick(scores[0], bins, {}));
    CHECK(b == oracle.pick(scores[a+1], bins, {}));
    CHECK(sampler.rng_state() == oracle.rng_state());
    ++counts[a][b];
  }
  CHECK(misses > 0 && misses < N);
  double chi = 0;
  for (int a = 0; a < bins; ++a) for (int b = 0; b < bins; ++b) {
    const double expected = N * prob[0][a] * prob[a+1][b];
    chi += std::pow(counts[a][b] - expected, 2) / expected;
  }
  CHECK(chi < 37.70); // 15 df, 0.1% upper tail
  std::printf("PASS %s marginals 16 x %d max error %.1f, joint chi-square %.5f (15 df, N=%d, misses=%d)\n",
              conditional ? "conditional" : "v2", VOCAB, error, chi, N, misses);
}
} // namespace

int main() {
  try {
    tree_distribution(false);
    tree_distribution(true);
    boundaries();
    nucleus_sums();
    compact_traces();
    penalty_traces();
    std::puts("PASS CPU-only fast sampled speculation");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
  }
}
