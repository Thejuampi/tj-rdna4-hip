#pragma once

#include "sample_tree.h"
#include "selector.h"
#include "suffix_draft.h"

namespace rdna4 {

// Use a Schmitt-trigger EMA of committed tokens to keep greedy trees active
// during low acceptance (e.g. <self> reasoning) without flapping on isolated
// lucky bursts, while stepping aside on sustained high linear runs.
// Mode: 0 = adaptive EMA, 1 = always on, -1 = always off.
class GreedyTreePolicy {
  double ema_ = 7.0;
  bool active_ = false;
  int mode_ = 0;
  static constexpr double kOnThreshold = 6.0;
  static constexpr double kOffThreshold = 9.0;
  static constexpr double kAlpha = 0.25;
public:
  explicit GreedyTreePolicy(int mode = 0) : mode_(mode) {}
  void reset() { ema_ = 7.0; active_ = false; }
  bool use_tree() const { return mode_ > 0 || (mode_ == 0 && active_); }
  void observe(int committed) {
    ema_ = (1.0 - kAlpha) * ema_ + kAlpha * double(committed);
    if (!active_ && ema_ < kOnThreshold) active_ = true;
    else if (active_ && ema_ >= kOffThreshold) active_ = false;
  }
  double ema() const { return ema_; }
};

struct TreePolicyContext {
  const SamplerParams& sampling;
  const SuffixDraft* suffix;
  int remaining; // draws left, including the miss or bonus
  double greedy_temp = 1.0;
  selector::SelectorView selector{};
  double sel_temp = 1.5;
  double sel_age_decay = 1.0;
  double sel_temp_sampled = 2.5;
};

// Scores buy verification rows only. The sampler never sees these estimates.
struct TreePolicy {
  static auto query(const SuffixDraft* suffix, int min_match = 8) {
    // Avoid walking an unbounded chain of suffix links on degenerate runs.
    if (suffix && suffix->longest_match() > 512) suffix = nullptr;
    return [suffix, min_match](std::span<const int> path) {
      return suffix ? suffix->continuation_after(path, 1, min_match) : DraftProposal{};
    };
  }

  static void build(SampleTree& out, const topk::Batch& draft, int anchor, int pos,
                    const TreePolicyContext& ctx) {
    expand<16>(out, draft, anchor, pos, ctx, query(ctx.suffix));
  }

  static void build(SampleTree& out, const selector::SelectorView& sel, int anchor, int pos,
                    const TreePolicyContext& ctx) {
    static const topk::Batch empty{};
    TreePolicyContext sctx = ctx;
    sctx.selector = sel;
    // W3 held-out greedy selector replay: 1199 vs 1179 tokens / 296 rounds.
    const int min_match = sel.active() && ctx.sampling.temp == 0 ? 6 : 8;
    expand<16>(out, empty, anchor, pos, sctx, query(ctx.suffix, min_match));
  }

  // The offline 32-node shape shares the frontier but has no nibble paths.
  // A query is injectable so the standalone distribution test can run
  // without linking the tokenizer or the suffix index.
  template<int N, class Tree, class Query>
  static void expand(Tree& out, const topk::Batch& draft, int anchor, int pos,
                     const TreePolicyContext& ctx, Query continuation) {
    static_assert(N == 16 || N == 32);
    const auto& p = ctx.sampling;
    const bool greedy = (p.temp == 0.0);
    if constexpr (N == 16) {
      if (!ctx.selector.active() &&
          ((!greedy && !(p.temp > 0 && p.temp <= 2 && p.top_p > 0 && p.top_p <= 1 &&
                         p.min_p >= 0 && p.min_p <= 1 && p.top_k >= 0 && p.top_k <= topk::width))
           || p.has_penalties())) {
        out.build(draft, anchor, pos, p.temp > 0 ? p.temp : 1);
        return;
      }
    }
    const double eff_temp = greedy ? (ctx.greedy_temp > 0 ? ctx.greedy_temp : 1.0) : p.temp;
    out = {};
    out.layout.pos = pos;
    out.token[0] = anchor;

    // Estimate each parallel marginal once, lazily. Same normalization for
    // both widths, so the first 15 expansions are directly comparable.
    struct Choice { int id; double mass; };
    struct Row { Choice choices[31]; int size; };
    const bool use_sel = ctx.selector.active();
    Row rows[15]{};
    Row node_rows[N]{};
    auto prepare_sel = [&](int node, int d) {
      auto& row = node_rows[node];
      row.size = 0;
      float scores[selector::kTopK];
      int ids[selector::kTopK];
      ctx.selector.score_depth(d, out.token[node], scores, ids);
      int order[selector::kTopK];
      for (int j = 0; j < selector::kTopK; ++j) order[j] = j;
      std::sort(order, order + selector::kTopK, [&](int a, int b) {
        return topk::key(scores[a], ids[a]) > topk::key(scores[b], ids[b]);
      });
      const double peak = scores[order[0]];
      const double sel_t = greedy ? (ctx.sel_temp > 0 ? ctx.sel_temp : 1.5)
                                  : (p.temp * (ctx.sel_temp_sampled > 0 ? ctx.sel_temp_sampled : 2.5));
      double sum = 0;
      const int max_choices = std::min(selector::kTopK, greedy ? 15 : selector::kTopK);
      for (int j = 0; j < max_choices; ++j) {
        const int idx = order[j];
        const int id = ids[idx];
        const double sc = scores[idx];
        if (id < 0 || id >= VOCAB || !std::isfinite(sc) || !std::isfinite(peak)) continue;
        const double w = std::exp((sc - peak) / sel_t);
        row.choices[row.size++] = {id, w};
        sum += w;
      }
      if (sum > 0) {
        double cumulative = 0, adjusted = 0;
        for (int j = 0; j < row.size; ++j) {
          auto& w = row.choices[j].mass;
          const bool tail = !greedy &&
              ((p.top_k && j >= p.top_k) || cumulative >= p.top_p * sum || w < p.min_p);
          cumulative += w;
          if (tail) w *= 0.16;
          adjusted += w;
        }
        if (adjusted > 0)
          for (int j = 0; j < row.size; ++j) row.choices[j].mass /= adjusted;
      }
    };
    auto prepare = [&](int d) {
      auto& row = rows[d];
      const auto& src = draft.row[d+1];
      // topk::key leaves eight low bits free. Carry the scatter index
      // through selection instead of comparing floats repeatedly.
      // A fixed tournament keeps selection branchless on shuffled rows.
      constexpr int width = topk::width;
      uint64_t keys[2*width];
      for (int j = 0; j < topk::width; ++j) {
        auto e = src.load(j);
        keys[width+j] = (topk::key(e.raw, e.id) & ~uint64_t(255)) | j;
      }
      for (int i = width-1; i > 0; --i) keys[i] = std::max(keys[2*i], keys[2*i+1]);
      const double peak = src.raw[keys[1] & 255];
      double sum = 0;
      const int max_choices = greedy ? 15 : 31;
      for (int j = 0; j < max_choices; ++j) {
        const int winner = keys[1] & 255;
        auto e = src.load(winner);
        keys[width+winner] = 0;
        for (int i = (width+winner)/2; i; i /= 2) keys[i] = std::max(keys[2*i], keys[2*i+1]);
        if (e.id >= VOCAB || !std::isfinite(e.raw) || !std::isfinite(peak)) continue;
        const double w = std::exp((e.raw - peak) / (1.5 * eff_temp)) / (greedy ? 1.0 : (1 + 0.035*j));
        row.choices[row.size++] = {e.id, w};
        sum += w;
      }
      // Soft cutoffs: rank disagreement with the target is possible.
      // Greedy mode ignores sampling top_k/top_p/min_p cutoffs.
      double cumulative = 0, adjusted = 0;
      for (int j = 0; j < row.size; ++j) {
        auto& w = row.choices[j].mass;
        const bool tail = !greedy &&
            ((p.top_k && j >= p.top_k) || cumulative >= p.top_p * sum || w < p.min_p);
        cumulative += w;
        if (tail) w *= 0.16;
        adjusted += w;
      }
      for (int j = 0; j < row.size; ++j) row.choices[j].mass /= adjusted;
    };

    // Each parent has two sorted sources: one unanimous SAM edge and
    // the descending neural ranks. Fold overlapping evidence into one edge.
    struct Frontier {
      int age = 0, rank = 0, sam = -1, next = -1;
      double reach = 0, neural = 0, bonus = 0, score = -1;
    } f[N];
    auto row_for = [&](int node, int d) -> const Row& {
      return use_sel ? node_rows[node] : rows[d];
    };
    auto advance = [&](int node, int used) {
      auto& b = f[node];
      b.score = -1;
      const int d = out.layout.depth[node];
      if (ctx.remaining <= d+1 || is_stop_token(out.token[node])) return;
      auto seen = [&](int id) {
        for (int j = node+1; j < used; ++j)
          if (out.parent[j] == node && out.token[j] == id) return true;
        return false;
      };
      if (b.sam >= 0 && !seen(b.sam)) {
        b.next = b.sam;
        b.score = b.bonus;
      }
      if (d >= 15) return;
      const auto& row = row_for(node, d);
      while (b.rank < row.size) {
        const auto& c = row.choices[b.rank];
        if (c.id == b.sam || is_stop_token(c.id) || seen(c.id)) { ++b.rank; continue; }
        if (b.neural*c.mass > b.score) {
          b.score = b.neural*c.mass;
          b.next = c.id;
        }
        break;
      }
    };
    auto start = [&](int node) {
      const int d = out.layout.depth[node];
      if (ctx.remaining <= d+1 || is_stop_token(out.token[node])) return;
      if (d < 15) {
        if (use_sel) prepare_sel(node, d);
        else if (!rows[d].size) prepare(d);
      }
      auto& b = f[node];
      int path[N];
      for (int j = node; j; j = out.parent[j]) path[out.layout.depth[j]-1] = out.token[j];
      const auto tail = continuation(std::span<const int>(path, d));
      // Priors, pending held-out calibration. A parallel row loses
      // predictive power with every step since the first off-spine token.
      // Trace calibration on 2,094 greedy rounds showed off-spine top-1 stays
      // well-calibrated by softmax(1.5) alone without age or depth decay.
      constexpr double alignment[] = {1, 0.55, 0.34, 0.22, 0.14};
      if (use_sel) {
        const double decay = ctx.sel_age_decay < 1.0 && b.age > 0
            ? std::pow(ctx.sel_age_decay, double(std::min(b.age, 4))) : 1.0;
        b.neural = b.reach * decay;
      } else {
        b.neural = greedy ? b.reach : b.reach * alignment[std::min(b.age, 4)] / (1 + 0.012*d);
      }
      if (tail.size && tail.ids[0] >= 0 && tail.ids[0] < VOCAB && !is_stop_token(tail.ids[0])) {
        b.sam = tail.ids[0];
        const double trust = tail.match >= 12 ? 0.86 : 0.70;
        b.bonus = b.reach * trust;
        b.neural *= 1 - trust;
        if (d < 15) {
          const auto& row = row_for(node, d);
          for (int j = 0; j < row.size; ++j)
            if (row.choices[j].id == b.sam) {
              b.bonus += b.neural * row.choices[j].mass;
              break;
            }
        }
      }
      advance(node, node+1);
    };

    f[0].reach = 1;
    start(0);
    int padding = 0;
    for (int i = 1; i < N; ++i) {
      int at = 0;
      for (int j = 1; j < i; ++j) if (f[j].score > f[at].score) at = j;
      const int d = out.layout.depth[at]+1;
      out.parent[i] = at;
      out.layout.depth[i] = d;
      if constexpr (N == 16) out.layout.path[i] = out.layout.path[at] | (uint64_t(i) << (4*d));
      if (f[at].score < 0) {
        // Fixed-width verifier still needs valid, distinct input IDs.
        for (int j = 1; j < i; ++j)
          if (!out.parent[j] && out.token[j] == padding) { ++padding; j = 0; }
        out.token[i] = padding++;
        continue;
      }
      out.token[i] = f[at].next;
      f[i].reach = f[at].score;
      const auto& prow = row_for(at, d - 1);
      f[i].age = f[at].age ? f[at].age + 1 :
          int(d > 15 || !prow.size || out.token[i] != prow.choices[0].id);
      if (i+1 < N) {
        advance(at, i+1);
        start(i);
      }
    }
  }
};

// Local little-endian shadow format. One segment ends at a stop, rewind
// or request end. Header, prompt IDs, emitted IDs, then compact rounds.
namespace tree_trace {
inline constexpr uint32_t magic = 0x31525454; // TTR1
struct Header {
  uint32_t tag;
  int prompt, emitted, rounds, top_k, conditional, max_new, truncated;
  double temp, top_p, min_p;
};
struct Round {
  int pos, remaining, route_tokens, committed;
  double elapsed_ms;
  topk::Batch draft;
};
static_assert(sizeof(Header) == 56 && sizeof(Round) == 24 + sizeof(topk::Batch));
} // namespace tree_trace

namespace sel_trace {
inline constexpr uint32_t magic = 0x32525454; // TTR2
struct Header {
  uint32_t tag;
  int prompt, emitted, rounds, top_k, conditional, max_new, truncated;
  double temp, top_p, min_p;
};
struct Round {
  int pos, remaining, route_tokens, committed;
  double elapsed_ms;
  selector::SelectorBatch batch;
};
static_assert(sizeof(Header) == 56 && sizeof(Round) == 32 + sizeof(selector::SelectorBatch));
} // namespace sel_trace

} // namespace rdna4
