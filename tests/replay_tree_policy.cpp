// CPU-only paired shadow replay. Capture with --spec-sample=reject and
// RDNA4_TREE_TRACE=<private file>. Each prefix uses the recorded continuation,
// including later rounds after a miss. Never borrow logits from a sibling.
#include "tree_policy.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>

namespace {
using namespace rdna4;
using namespace tree_trace;
using IDs = std::vector<int>;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)

struct Wide {
  struct { int pos, depth[32]; } layout;
  int parent[32], token[32];
};

template<class Tree>
void validate(const Tree& t, int pos, int anchor) {
  CHECK(t.layout.pos == pos && !t.layout.depth[0] && t.token[0] == anchor);
  for (int i = 1; i < int(std::size(t.token)); ++i) {
    const int p = t.parent[i], d = t.layout.depth[i];
    CHECK(p >= 0 && p < i && d == t.layout.depth[p]+1);
    CHECK(t.token[i] >= 0 && t.token[i] < VOCAB);
    for (int j = 1; j < i; ++j) CHECK(t.parent[j] != p || t.token[j] != t.token[i]);
    if constexpr (std::is_same_v<Tree, SampleTree>)
      CHECK(t.layout.path[i] == (t.layout.path[p] | (uint64_t(i) << (4*d))));
  }
}

template<class Tree>
int coverage(const Tree& t, std::span<const int> target, int rem, bool truncated) {
  int at = 0, n = 0;
  for (int id : target) {
    ++n;
    if (n == rem || is_stop_token(id)) return n;
    int child = at+1;
    while (child < int(std::size(t.token)) && (t.parent[child] != at || t.token[child] != id)) ++child;
    if (child == int(std::size(t.token))) return n;
    at = child;
  }
  // A raw decode follows this segment and the next WMMA draw is unknown.
  return truncated ? 0 : n;
}

struct Totals {
  int rounds = 0, censored = 0;
  double tokens[3]{}, ms[3]{};
  void add(const std::array<int,3>& n, int pos, double elapsed, bool conditional) {
    if (!n[0] || !n[1] || !n[2]) { ++censored; return; }
    ++rounds;
    auto price = [k = std::min(142., pos/1024.)](double a, double b, double c) {
      return k <= 80 ? a + (b-a)*k/80 : b + (c-b)*(k-80)/62;
    };
    const double narrow = price(22.76,25.97,27.93), wide = price(29.02,35.15,39.08);
    // A recorded host round includes proposal, readback, sampling, callbacks
    // and injection enqueue. Otherwise use the design's cycle priors.
    const double base = elapsed > 0 ? elapsed - (conditional ? 0.03 : 0)
                                    : narrow + price(4.8,5.4,5.5) + 0.5;
    ms[0] += base;
    ms[1] += base + 0.03;
    ms[2] += base + 0.03 + wide - narrow + 0.5;
    for (int i = 0; i < 3; ++i) tokens[i] += n[i];
  }
  void report(const char* label, const char* const names[3] = nullptr) const {
    static const char* const default_names[3] = {"v2", "conditional", "shadow32"};
    const char* const* labels = names ? names : default_names;
    std::printf("%s, %d paired rounds, %d censored before raw decode\n", label, rounds, censored);
    CHECK(rounds > 0);
    for (int i = 0; i < 3; ++i)
      std::printf("  %-12s %.5f emitted/round, %.3f ms/round, %.2f projected tok/s\n",
                  labels[i], tokens[i]/rounds, ms[i]/rounds, tokens[i]*1000/ms[i]);
  }
};

int linear_coverage(const topk::Batch& batch, std::span<const int> target, int rem, bool truncated) {
  int n = 0;
  for (int id : target) {
    ++n;
    if (n == rem || is_stop_token(id) || n > 15) return n;
    const auto& row = batch.row[n];
    auto best = row.load(0);
    uint64_t best_key = topk::key(best.raw, best.id);
    for (int j = 1; j < topk::width; ++j) {
      const auto e = row.load(j);
      const uint64_t k = topk::key(e.raw, e.id);
      if (k > best_key) { best = e; best_key = k; }
    }
    if (id != best.id) return n;
  }
  return truncated ? 0 : n;
}

std::array<int,3> evaluate(const topk::Batch& batch, int anchor, int pos,
                           TreePolicyContext ctx, std::span<const int> target, bool truncated = false) {
  SampleTree v2, candidate;
  Wide wide;
  v2.build(batch, anchor, pos, ctx.sampling.temp);
  TreePolicy::build(candidate, batch, anchor, pos, ctx);
  TreePolicy::expand<32>(wide, batch, anchor, pos, ctx, TreePolicy::query(ctx.suffix));
  validate(v2, pos, anchor);
  validate(candidate, pos, anchor);
  validate(wide, pos, anchor);
  return {coverage(v2, target, ctx.remaining, truncated),
          coverage(candidate, target, ctx.remaining, truncated),
          coverage(wide, target, ctx.remaining, truncated)};
}

void replay(const char* path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file);
  Totals totals;
  Totals greedy_totals;
  constexpr double temps[] = {0.35, 0.50, 0.65, 0.80, 1.00};
  double sweep_tokens[5]{};
  double sweep_ms[5]{};
  int sweep_rounds = 0;
  bool saw_greedy = false;
  while (file.peek() != EOF) {
    Header h;
    CHECK(file.read(reinterpret_cast<char*>(&h), sizeof(h)));
    CHECK(h.tag == magic && h.prompt > 0 && h.max_new > 0 && h.prompt <= SuffixDraft::max_tokens &&
          h.max_new <= SuffixDraft::max_tokens - h.prompt && h.emitted <= h.max_new &&
          h.rounds > 0 && h.rounds < h.emitted && h.temp >= 0 && h.temp <= 10);
    const bool greedy = (h.temp == 0.0);
    if (greedy) saw_greedy = true;
    IDs ids(h.prompt+h.emitted);
    CHECK(file.read(reinterpret_cast<char*>(ids.data()), ids.size()*sizeof(int)));
    SamplerParams p{.temp=h.temp, .top_p=h.top_p, .min_p=h.min_p, .top_k=h.top_k};
    SuffixDraft suffix;
    int indexed = 0, start = -1, previous = h.prompt;
    for (int i = 0; i < h.rounds; ++i) {
      Round r;
      CHECK(file.read(reinterpret_cast<char*>(&r), sizeof(r)));
      CHECK(r.pos >= previous && r.pos < int(ids.size())-1 && r.committed >= 1 && r.committed <= 16);
      CHECK(r.remaining == h.max_new-(r.pos-h.prompt+1) && r.remaining >= 2);
      CHECK(r.route_tokens >= 0 && r.route_tokens <= r.pos-h.prompt+1);
      CHECK(std::isfinite(r.elapsed_ms) && r.elapsed_ms >= 0);
      previous = r.pos + r.committed;
      const int context = h.prompt + r.route_tokens;
      if (start != context) {
        start = indexed = context;
        suffix.reset(std::span(ids).first(context), h.max_new-r.route_tokens);
      }
      while (indexed <= r.pos) suffix.append(ids[indexed++]);
      const auto target = std::span(ids).subspan(r.pos+1);
      const TreePolicyContext ctx{p, context <= r.pos ? &suffix : nullptr, r.remaining};
      if (greedy) {
        SampleTree v2, candidate;
        v2.build(r.draft, ids[r.pos], r.pos, 1.0);
        TreePolicy::build(candidate, r.draft, ids[r.pos], r.pos, ctx);
        validate(v2, r.pos, ids[r.pos]);
        validate(candidate, r.pos, ids[r.pos]);
        const int lin = linear_coverage(r.draft, target, r.remaining, h.truncated);
        const int old_v2 = coverage(v2, target, r.remaining, h.truncated);
        const int cand = coverage(candidate, target, r.remaining, h.truncated);
        CHECK((h.conditional ? cand : old_v2) == r.committed);
        greedy_totals.add({lin, old_v2, cand}, r.pos, r.elapsed_ms, h.conditional);
        if (lin && old_v2 && cand) {
          ++sweep_rounds;
          for (int k = 0; k < 5; ++k) {
            SampleTree sw;
            TreePolicy::build(sw, r.draft, ids[r.pos], r.pos, {p, ctx.suffix, r.remaining, temps[k]});
            sweep_tokens[k] += coverage(sw, target, r.remaining, h.truncated);
            sweep_ms[k] += r.elapsed_ms > 0 ? r.elapsed_ms : 34.0;
          }
        }
      } else {
        const auto n = evaluate(r.draft, ids[r.pos], r.pos, ctx, target, h.truncated);
        // A mismatch here indicates a broken trace or policy drift.
        CHECK(n[!!h.conditional] == r.committed);
        totals.add(n, r.pos, r.elapsed_ms, h.conditional);
      }
    }
  }
  CHECK(file.eof());
  if (totals.rounds) totals.report(path);
  if (saw_greedy) {
    static const char* const gnames[3] = {"linear", "v2(t=1.0)", "candidate"};
    greedy_totals.report("Greedy trace", gnames);
    if (sweep_rounds) {
      std::puts("Greedy temperature sweep:");
      for (int k = 0; k < 5; ++k)
        std::printf("  temp=%.2f %.5f emitted/round, %.2f projected tok/s\n",
                    temps[k], sweep_tokens[k]/sweep_rounds, sweep_tokens[k]*1000/sweep_ms[k]);
    }
  }
}

topk::Batch fixture(float gap) {
  topk::Batch b{};
  for (int d = 1; d <= 15; ++d) for (int j = 0; j < 128; ++j)
    b.row[d].store(127-j, {-gap*j, 100*d+j});
  return b;
}

void synthetic() {
  SamplerParams p{.temp=0.7, .top_p=0.95, .top_k=64};
  const auto b = fixture(0.65f);
  Totals totals;
  const int anchor = 77;
  for (int pos : {0,175,249,255,2043,2063,2299,16377,81920,145408,294896}) {
    for (int rem : {2,3,4,16,32}) {
      SampleTree t;
      TreePolicy::build(t,b,anchor,pos,{p,nullptr,rem});
      validate(t,pos,anchor);
      for (int d : t.layout.depth) CHECK(d < rem);
      CHECK(t.child(0,101) > 0 && t.child(0,9999) < 0);
      for (const auto& target : {IDs{101,9999}, IDs{101}, IDs{9999}, IDs{100,STOP_EOS,300}}) {
        const auto n = evaluate(b,anchor,pos,{p,nullptr,rem},target);
        for (int count : n) CHECK(count == std::min(2,int(target.size())));
        totals.add(n,pos,0,false);
      }
      CHECK(!coverage(t,IDs{100},rem,true));
    }
  }

  // A branch diverging on row one completes an eight-token suffix.
  // Its unanimous next ID lies outside the neural candidates at depth two.
  for (int branch : {100,101}) {
    IDs prompt{11,12,13,14,15,16,anchor,branch};
    IDs target{branch};
    for (int i = 0; i < 32; ++i) target.push_back(7000+i);
    prompt.insert(prompt.end(),target.begin()+1,target.end());
    prompt.push_back(99);
    SuffixDraft suffix;
    suffix.reset(prompt,64);
    for (int i = 0; i < 7; ++i) suffix.append(prompt[i]);
    auto n = evaluate(b,anchor,47,{p,&suffix,32},target);
    CHECK(n[0] == 2 && n[1] > 2 && n[2] >= n[1]);
    totals.add(n,47,0,false);
  }

  // A confident spine can only cross row 15 via supported SAM tails.
  auto sharp = fixture(50);
  IDs path;
  for (int i = 1; i <= 32; ++i) path.push_back(100*i);
  SuffixDraft sam;
  sam.reset(path,40);
  sam.append(anchor);
  auto n = evaluate(sharp,anchor,32,{p,&sam,32},path);
  CHECK(n[0] == 16 && n[1] == 16 && n[2] == 32);
  CHECK(evaluate(sharp,anchor,32,{p,nullptr,32},path)[2] == 16);
  totals.add(n,32,0,false);

  // Greedy TreePolicy must run conditional expansion with SAM branch fusion,
  // detect linear spines on sharp logits, and keep GreedyTreePolicy active on
  // low acceptance while yielding on sustained high acceptance.
  {
    SamplerParams gp{.temp=0.0, .top_p=0.95, .top_k=0};
    for (int branch : {100, 101}) {
      IDs prompt{11,12,13,14,15,16,anchor,branch};
      IDs target{branch};
      for (int i = 0; i < 16; ++i) target.push_back(8000+i);
      prompt.insert(prompt.end(), target.begin()+1, target.end());
      prompt.push_back(99);
      SuffixDraft suffix;
      suffix.reset(prompt, 64);
      for (int i = 0; i < 7; ++i) suffix.append(prompt[i]);
      SampleTree gt, v2g;
      TreePolicy::build(gt, b, anchor, 47, {gp, &suffix, 32, 0.65});
      v2g.build(b, anchor, 47, 1.0);
      validate(gt, 47, anchor);
      CHECK(coverage(v2g, target, 32, false) == 2 && coverage(gt, target, 32, false) > 2);
    }
    SampleTree sharp_greedy;
    TreePolicy::build(sharp_greedy, sharp, anchor, 32, {gp, nullptr, 32, 0.65});
    validate(sharp_greedy, 32, anchor);
    CHECK(sharp_greedy.is_linear());

    GreedyTreePolicy adaptive(0), forced_on(1), forced_off(-1);
    CHECK(!adaptive.use_tree() && forced_on.use_tree() && !forced_off.use_tree());
    adaptive.observe(1);
    CHECK(adaptive.use_tree());
    for (int c : {2, 3, 4, 2, 3, 4}) {
      adaptive.observe(c);
      CHECK(adaptive.use_tree());
    }
    adaptive.observe(16);
    CHECK(adaptive.use_tree());
    for (int i = 0; i < 12; ++i) adaptive.observe(10);
    CHECK(!adaptive.use_tree() && forced_on.use_tree() && !forced_off.use_tree());
    // Strong alternating rounds keep trees off (zero overhead on code/edit).
    adaptive.reset();
    CHECK(!adaptive.use_tree());
    for (int c : {6, 16, 1, 4}) {
      adaptive.observe(c);
      CHECK(!adaptive.use_tree());
    }
  }

  auto bad = b;
  bad.row[1].store(126, {0,100});
  bad.row[1].store(125, {0,STOP_EOT});
  bad.row[1].store(124, {0,VOCAB});
  SampleTree t;
  TreePolicy::build(t,bad,anchor,0,{p,nullptr,16});
  validate(t,0,anchor);
  CHECK(t.child(0,STOP_EOT) < 0);
  auto unsupported = p;
  unsupported.penalty = 1.1;
  TreePolicy::build(t,b,anchor,0,{unsupported,nullptr,16});
  SampleTree v2;
  v2.build(b,anchor,0,p.temp);
  CHECK(std::equal(t.token,t.token+16,v2.token) && std::equal(t.parent,t.parent+16,v2.parent));

  std::mt19937 rng(311);
  std::vector<topk::Batch> batches(128);
  for (auto& batch : batches) {
    batch = fixture(0.1f + (rng()%100)*0.05f);
    for (auto& row : batch.row) for (int j = 0; j < 128; ++j) {
      const int k = rng()%128;
      const auto e = row.load(k);
      row.store(k,row.load(j));
      row.store(j,e);
    }
    p.top_k = std::array{0,1,64,128,129}[rng()%5];
    p.top_p = (rng()%100+1)/100.;
    p.min_p = (rng()%20)/100.;
    p.temp = (rng()%100+1)/80.;
    const auto a = evaluate(batch,anchor,32,{p,&sam,32},path);
    CHECK(a == evaluate(batch,anchor,32,{p,&sam,32},path));
  }
  totals.report("Synthetic fixtures only");
  p = {.temp=0.7, .top_p=0.95, .top_k=64};
  constexpr int runs = 4096;
  int checksum = 0;
  const auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < runs; ++i) {
    TreePolicy::build(t,batches[i%128],anchor,32,{p,&sam,32});
    checksum += t.token[15];
  }
  const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
  std::printf("Conditional build mean %.5f ms (%d shuffled batches, checksum %d)\n",ms/runs,runs,checksum);

  // Verify incremental SuffixDraft prompt-prefix reuse matches fresh reset().
  {
    IDs base_p{1,2,3,4,5,2,3,4,6,7,2,3,4,5,8,9,2,3,4,5,6,7};
    IDs ext_p = base_p;
    ext_p.insert(ext_p.end(), {2,3,4,5,8,9,10,11,2,3});
    IDs too_big_p = ext_p;
    too_big_p.insert(too_big_p.end(), 20, 42);
    SuffixDraft cached, reused, fresh;
    cached.prepare_cached_prompt(base_p, 64, nullptr, 128);
    CHECK(cached.try_extend_prompt(base_p, 64, nullptr, reused));
    fresh.reset(base_p, 64, nullptr);
    CHECK(reused.longest_match() == fresh.longest_match());
    CHECK(!cached.try_extend_prompt(too_big_p, 64, nullptr, reused));
    CHECK(cached.try_extend_prompt(ext_p, 64, nullptr, reused));
    fresh.reset(ext_p, 64, nullptr);
    CHECK(reused.longest_match() == fresh.longest_match());
    for (int tok : {9, 10, 11}) { reused.append(tok); fresh.append(tok); }
    auto pr = reused.propose(), pf = fresh.propose();
    CHECK(pr.route == pf.route && pr.size == pf.size && pr.match == pf.match &&
          pr.support == pf.support && pr.total == pf.total &&
          std::equal(pr.ids.begin(), pr.ids.begin() + pr.size, pf.ids.begin()));
    // Diverged or shorter prompt must be rejected.
    IDs bad_p = ext_p;
    bad_p[5] = 999;
    CHECK(!cached.try_extend_prompt(bad_p, 64, nullptr, reused));
    CHECK(!cached.try_extend_prompt(base_p, 64, nullptr, reused));
    // Mixed-image out-of-vocab placeholder safety (without tokenizer).
    IDs mixed_p{1, 2, -1, 3, 4, 2, 3, 4};
    SuffixDraft mix_s;
    mix_s.reset(mixed_p, 16, nullptr);
    mix_s.append(2);
    mix_s.append(3);
    mix_s.append(4);
    (void)mix_s.propose();
    // Gate verify32 priors updated to measured RX 9070 XT timings.
    SpeculationGate g0(0), g80(80 * 1024);
    DraftProposal wide{};
    wide.route = DraftRoute::Edit;
    wide.size = 31;
    CHECK(g0.width(wide, 64) == 32 && g80.width(wide, 64) == 32);
  }

  // Verify SelectorView + TreePolicy conditional branching: sibling depth-1
  // nodes must select different depth-2 children when prev/next favor distinct
  // transitions.
  {
    auto f32_to_bf16 = [](float f) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      return static_cast<uint16_t>(u >> 16);
    };
    std::vector<uint16_t> prev(size_t(VOCAB) * selector::kRank, 0);
    std::vector<uint16_t> next(size_t(VOCAB) * selector::kRank, 0);
    selector::SelectorBatch sb{};
    for (int d = 0; d < selector::kRows; ++d) {
      sb.hidden[d][0] = 1.0f;
      sb.hidden[d][1] = 1.0f;
      for (int k = 0; k < selector::kTopK; ++k) {
        sb.top[d][k] = {10.0f - 0.1f * k, 100 * (d + 1) + k};
      }
    }
    // Depth 0 (anchor -> {100, 101}): keep 100 and 101 close so both branch.
    sb.top[0][0] = {10.0f, 100};
    sb.top[0][1] = {9.95f, 101};
    // Depth 1: token 100 activates dim 0 -> boosts 205; token 101 activates dim 1 -> boosts 207.
    prev[size_t(100) * selector::kRank + 0] = f32_to_bf16(4.0f);
    prev[size_t(101) * selector::kRank + 1] = f32_to_bf16(4.0f);
    next[size_t(205) * selector::kRank + 0] = f32_to_bf16(4.0f);
    next[size_t(207) * selector::kRank + 1] = f32_to_bf16(4.0f);
    selector::SelectorView sv{prev.data(), next.data(), &sb};
    int lin[selector::kRows]{};
    sv.decode_linear(anchor, lin);
    CHECK(lin[0] == 100 && lin[1] == 205);
    SampleTree st;
    SamplerParams gp{.temp = 0.0, .top_p = 0.95, .top_k = 0};
    TreePolicy::build(st, sv, anchor, 64, {gp, nullptr, 32, 1.0, sv, 1.0});
    validate(st, 64, anchor);
    const int n100 = st.child(0, 100);
    const int n101 = st.child(0, 101);
    CHECK(n100 > 0 && n101 > 0);
    CHECK(st.child(n100, 205) > 0 && st.child(n101, 207) > 0);
    CHECK(st.child(n100, 207) < 0 && st.child(n101, 205) < 0);
  }
}
} // namespace

int main(int argc, char** argv) {
  try {
    synthetic();
    for (int i = 1; i < argc; ++i) replay(argv[i]);
    std::puts("PASS CPU tree policy replay");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
  }
}
