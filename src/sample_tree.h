#pragma once

#include "kernels/verify_tree.h"
#include "sampler.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace rdna4 {

inline VerifyPosition linear_position(int pos) {
  VerifyPosition v{pos, {}, {}};
  for (int i = 1; i < 16; ++i) {
    v.depth[i] = i;
    v.path[i] = v.path[i-1] | (uint64_t(i) << (4*i));
  }
  return v;
}

// A node's output scores the next token. Only children of the reached
// node can continue the round. Draft scores never enter the target draw.
struct SampleTree {
  VerifyPosition layout{};
  int parent[16]{};
  int token[16]{};

  int child(int node, int id) const {
    for (int j = node+1; j < 16; ++j)
      if (parent[j] == node && token[j] == id) return j;
    return -1;
  }

  bool is_linear() const {
    for (int i = 1; i < 16; ++i)
      if (parent[i] != i - 1) return false;
    return true;
  }

  struct Result { int rows, last; bool final_match; };

  template<class Pick, class Emit>
  Result walk(Pick pick, Emit emit) const {
    int node = 0;
    for (;;) {
      const int next = pick(node);
      const int match = child(node, next);
      // The emitted token remains pending, even when a callback stops on a hit.
      if (!emit(next) || match < 0) return {layout.depth[node]+1, node, match >= 0};
      node = match;
    }
  }

  // Best-first expansion of the parallel draft marginals. One live sibling
  // per parent is sufficient because siblings are ranked in decreasing order.
  void build(const topk::Batch& draft, int anchor, int pos, double temperature) {
    // Broaden coverage at ambiguous rows. Raw logits already have small
    // margins, so applying the target's 0.196 scale here loses long paths.
    const double draft_temp = 1.5 * temperature;
    constexpr int width = 15;
    struct Choice { int id; double weight; };
    Choice choices[15][width];
    for (int d = 0; d < 15; ++d) {
      std::array<topk::Entry, topk::width> row;
      for (int i = 0; i < topk::width; ++i) row[i] = draft.row[d+1].load(i);
      std::partial_sort(row.begin(), row.begin()+width, row.end(), [](auto a, auto b) {
        return topk::key(a.raw, a.id) > topk::key(b.raw, b.id);
      });
      double sum = 0;
      for (int j = 0; j < width; ++j) {
        const double gap = double(row[j].raw) - row[0].raw;
        const double w = j == 0 ? 1 : std::isfinite(gap) ? std::exp(gap / draft_temp) : 0;
        choices[d][j] = {row[j].id, w};
        sum += w;
      }
      for (auto& c : choices[d]) c.weight /= sum;
    }
    token[0] = anchor;
    layout.pos = pos;
    double reach[16] = {1};
    int rank[16]{};
    for (int i = 1; i < 16; ++i) {
      double best = -1;
      int at = 0;
      for (int j = 0; j < i; ++j) {
        const auto c = choices[layout.depth[j]][rank[j]];
        const double score = reach[j] * c.weight;
        if (score > best) { best = score; at = j; }
      }
      const int d = layout.depth[at] + 1;
      parent[i] = at;
      token[i] = choices[d-1][rank[at]++].id;
      layout.depth[i] = d;
      layout.path[i] = layout.path[at] | (uint64_t(i) << (4*d));
      reach[i] = best;
    }
  }
};

} // namespace rdna4
