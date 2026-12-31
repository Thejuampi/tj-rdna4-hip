// Real owner, allocator, generation stacks, gate and sampling code. Only HIP
// and the frozen BatchGpu adapter are replaced by deterministic CPU outputs.
#define RDNA4_BATCH_REPLAY
#include "test_prefix_replay.cpp"

namespace {
struct Oracle {
  PairInput input{};
  int pairs = 0, proposals = 0, gathers = 0, invalidations = 0;
  int stops[2]{};
  int commit[2]{}, offset[2]{}, fail_lane = -1;
  topk::Batch scores{};
} oracle;

namespace rdna4 {
#if __has_include("batch_gpu.inl")
struct BatchGpu::Cache {};
#endif
BatchGpu::BatchGpu(Engine& e) : eng_(e) {}
BatchGpu::~BatchGpu() = default;
void BatchGpu::invalidate(uint64_t) { ++oracle.invalidations; }
void BatchGpu::submit_pair(const PairInput& p) {
  CHECK(p.slots[0].slide_k != p.slots[1].slide_k);
  CHECK(p.slots[0].binding_generation == eng_.kv_.generation);
  CHECK(p.slots[1].binding_generation == eng_.kv_.generation);
  for (int l=0;l<13;++l) CHECK(p.slots[0].pages[l] != p.slots[1].pages[l]);
  oracle.input = p;
  ++oracle.pairs;
}
void BatchGpu::propose(const SlotDeviceView&, int, int, int* out) {
  for (int j=0;j<15;++j) out[j] = j+2;
}
bool BatchGpu::propose_pair(const PairInput& input, int out[2][15]) {
  for (int i : {0,1}) propose(input.slots[i],input.ids[i*16],input.positions[i].pos,out[i]);
  ++oracle.proposals;
  return true;
}
void BatchGpu::read_picks(int* out) {
  for (int i=0;i<32;++i) out[i] = i%16 + 2;
  for (int i : {0,1}) if (oracle.stops[i]) out[16*i+oracle.stops[i]-1] = STOP_EOM;
}
void BatchGpu::read_top128(int first, topk::Batch& out) {
  CHECK(first == 0 || first == 16);
  out = oracle.scores;
}
void BatchGpu::read_logits(int, float*) { CHECK(false); }
void BatchGpu::commit_tree(const SlotDeviceView& view, int p, int first, uint64_t path, int n) {
  CHECK(first == 0 || first == 16);
  CHECK(view.slide_k == oracle.input.slots[first/16].slide_k);
  CHECK(p == oracle.input.positions[first/16].pos);
  CHECK(n > 1 && path);
  ++oracle.gathers;
}
void BatchGpu::inject(const SlotDeviceView& view, int p, int n, int first) {
  const int i = view.slide_k == eng_.kv_.view(1).slide_k;
  if (first == 16 && oracle.fail_lane == i) throw std::runtime_error("injected lane failure");
  CHECK(n > 0 && p >= 0);
  oracle.commit[i] = n;
  oracle.offset[i] = first;
}
} // namespace rdna4

struct Owner : Fixture {
  EngineBatchBackend* b;
  SlotTicket t[2];
  topk::Batch tree_scores{};
  Owner(bool draft = true, bool warm_primary = false) : Fixture(draft) {
    wide();
    e.cfg_.max_slots = 2;
    e.cfg_.draft_path = draft ? "fixture-draft" : "";
    e.cfg_.spec_sample = SpecSample::Reject;
    e.h_top128_ = &tree_scores;
    if (warm_primary) {
      e.kv_.cap_pages = 20; // Two ten-page reservations without physical growth.
      buffers(17, e.kv_.cap_pages * PAGE_TOKENS);
      e.cfg_.context_cache_mib = 256;
      e.cfg_.use_graphs = true;
      e.ensure_graphs();
    }
    e.init_batch();
    b = static_cast<EngineBatchBackend*>(e.batch_backend());
    simulated_memory.dxgi_ok = simulated_memory.hip_luid_matched = true;
    simulated_memory.vram_local_budget = 3ull<<30;
    simulated_memory.vram_nonlocal_budget = 2ull<<30;
    CHECK(!e.kv_.shared);
    t[0] = grant(1);
    CHECK(!e.kv_.shared->secondary.slide_k);
    if (warm_primary) return;
    t[1] = grant(2);
    CHECK(e.kv_.shared->secondary.slide_k && bool(e.kv_.shared->secondary.draft_k[0]) == draft);
    CHECK(b->admit(3,{128,32}).status == AdmitStatus::Wait);
  }
  SlotTicket grant(int id, TurnDemand demand = {2048,256,64}) {
    auto r = b->admit(id,demand);
    CHECK(r.status == AdmitStatus::Granted);
    return r.ticket;
  }
  GenRequest req(int n, int limit = 24) {
    GenRequest r;
    r.prompt_ids.assign(n, 47);
    r.max_new = limit;
    r.external = false;
    return r;
  }
  StepResult step(int mask = 3, bool errors = false) {
    auto r = b->step(uint8_t(mask));
    for (auto& c : r.completed) if (c.failure && !errors) std::rethrow_exception(c.failure);
    return r;
  }
  void prefill(int i, GenRequest r) {
    b->start_round(t[i],std::move(r));
    do { CHECK(step(1<<i).kind == StepKind::Prefill); } while (b->slots[i].phase == Phase::Prefill);
  }
  ~Owner() { e.shutdown(); }
};

void hot_turns(bool pair) {
  Owner f(pair, true);
  auto& primary = f.b->slots[0];
  auto& pages = f.e.kv_.shared->pages;
  const auto graphs = primary.graphs;
  CHECK(graphs.dec && graphs.ver && graphs.pre);
  const auto generation = f.e.kv_.generation;
  auto first = f.req(pair ? 296 : 313, pair ? 18 : 1);
  first.external = true;
  if (pair) {
    f.prefill(0, first);
    f.t[1] = f.grant(2);
    f.prefill(1, f.req(23, 17));
    auto both = f.step();
    CHECK(both.kind == StepKind::PairedVerify && both.completed.size() == 1);
    CHECK(both.completed[0].ticket.slot == 1 && primary.fiber);
    const auto invalidations = oracle.invalidations;
    const auto destroys = graph_destroys;
    f.b->release(f.t[1]);
    CHECK(f.e.kv_.shared->secondary.slide_k && !pages[1].reserved);
    CHECK(oracle.invalidations == invalidations && graph_destroys == destroys);
    CHECK(f.b->slots[1].graphs.dec && f.b->slots[1].graphs.pre && f.b->slots[1].graphs.ver);
  } else {
    f.b->start_round(f.t[0], first);
  }
  auto finish_primary = [&] {
    for (;;) {
      auto step = f.step(1);
      CHECK(step.advanced_mask == 1);
      if (!step.completed.empty()) return step.completed[0].result.cached_tokens;
    }
  };
  CHECK(finish_primary() == 0);
  CHECK(primary.pos == 313 && primary.resident.size() == 313 && primary.checkpoint.aligned_pos == 256);
  const auto ids = primary.resident;
  const auto map = pages[0].map;
  const auto captures = graph_captures, destroys = graph_destroys, uploads = sliding_uploads;
  f.b->release(f.t[0]);
  CHECK(primary.resident == ids && pages[0].map == map && map.size() == 10);
  CHECK(f.e.kv_.generation == generation && primary.graphs.dec == graphs.dec &&
        primary.graphs.ver == graphs.ver && primary.graphs.pre == graphs.pre);
  GenRequest next;
  next.max_new = 1;
  next.external = true;
  next.prompt_ids = ids;
  next.prompt_ids.push_back(42);
  const int invalidations = oracle.invalidations;
  f.t[0] = f.grant(3, {314,1});
  CHECK(pages[0].reserved == 2 && pages[0].map == IDs(map.begin(), map.begin()+2));
  CHECK(pages.available() == pages.capacity()-2);
  f.b->start_round(f.t[0], next);
  CHECK(finish_primary() == 313);
  f.b->release(f.t[0]);
  CHECK(graph_captures == captures && graph_destroys == destroys && sliding_uploads == uploads);
  CHECK(f.e.inactive_.empty() && oracle.invalidations == invalidations);

  // Positive control: the old idle fence really does force a RAM restore
  // and a fresh decode/verify/prefill capture on the same continuation.
  f.b->drain();
  CHECK(!pages.reserved() && primary.resident.empty() && !f.e.kv_.shared->secondary.slide_k &&
        graph_destroys == destroys + (pair ? 6 : 3));
  f.t[0] = f.grant(4);
  f.b->start_round(f.t[0], next);
  CHECK(finish_primary() == 256);
  CHECK(graph_captures == captures + 3 && sliding_uploads == uploads + 2);
  f.b->release(f.t[0]);

  // Moving the shared full KV planes still invalidates primary bindings.
  if (!pair) {
    f.t[0] = f.grant(5, {5200,1});
    CHECK(f.e.kv_.generation > generation && graph_destroys == destroys + 6);
    CHECK(!primary.graphs.dec && !primary.graphs.ver && !primary.graphs.pre);
    f.b->release(f.t[0]);
  }
}

void all_commits() {
  Owner f;
  const int prompt[2] = {248,253};
  for (int a=1;a<=16;++a) for (int b=1;b<=16;++b) {
    const int counts[] = {a,b};
    int emitted[2]{};
    for (int i : {0,1}) {
      auto r = f.req(prompt[i],17);
      oracle.stops[i] = counts[i];
      r.on_token = [&,i](int tok) {
        ++emitted[i];
        CHECK(tok == (emitted[i] == counts[i]+1 ? STOP_EOM : emitted[i]));
        return true;
      };
      f.prefill(i,std::move(r));
    }
    const auto both = f.step();
    CHECK(both.kind == StepKind::PairedVerify && both.advanced_mask == 3 && both.completed.size() == 2);
    for (int i : {0,1}) {
      auto& s = f.b->slots[i];
      const auto& result = both.completed[i].result;
      CHECK(result.out_ids.size() == size_t(counts[i]+1) && result.spec_accepted == counts[i]-1);
      CHECK(oracle.input.positions[i].pos == prompt[i]);
      CHECK(oracle.commit[i] == counts[i] && oracle.offset[i] == i*16);
      CHECK(s.pos == prompt[i]+counts[i] && int(s.resident.size()) == s.pos);
      CHECK(s.target.end == prompt[i]+16 && s.draft.end == prompt[i]+16);
      CHECK(std::equal(result.out_ids.begin(), result.out_ids.end()-1, s.resident.begin()+prompt[i]));
    }
  }
  CHECK(oracle.pairs == 256 && oracle.proposals == 256);
  oracle.stops[0] = oracle.stops[1] = 0;
  // A failure after the first lane committed cannot roll back that lane.
  for (int i : {0,1}) f.prefill(i,f.req(prompt[i],17));
  oracle.fail_lane = 1;
  auto fault = f.step(3,true);
  oracle.fail_lane = -1;
  CHECK(fault.completed.size() == 2 && !fault.completed[0].failure && fault.completed[1].failure);
  CHECK(f.b->slots[0].pos == prompt[0]+16 && f.b->slots[1].resident.empty());
}

void mixed_rng() {
  for (int sampled : {0,1}) {
    Owner f;
    for (int r=0;r<16;++r) {
      for (int j=0;j<128;++j) {
        f.tree_scores.row[r].store(j,{j<2 ? 12.f-0.03f*j : -float(j+30), j+2});
        oracle.scores.row[r].store(j,{j<2 ? 11.f-0.02f*j : -float(j+30), j<2 ? 3-j : j+2});
      }
      oracle.scores.row[r].excluded = -200.f;
    }
    const IDs first{1};
    auto req = f.req(255,30);
    req.allowed_fn = [&](const IDs& out) -> const IDs* { return out.empty() ? &first : nullptr; };
    req.sampler = {.temp=0.7,.top_k=2,.seed=123,.has_seed=true};
    Sampler reference(req.sampler);
    std::vector<float> logits(VOCAB);
    CHECK(reference.pick(logits.data(),VOCAB,req.prompt_ids,&first) == 1);
    int draws = 0;
    req.on_token = [&](int tok) {
      if (draws++) {
        const auto expected = reference.sample_row(&oracle.scores,0,{},nullptr,[&](int) {
          CHECK(false); return logits.data();
        });
        CHECK(tok == expected);
      }
      CHECK(f.b->slots[sampled].decode->sampler.rng_state() == reference.rng_state());
      return true;
    };
    const int proposals_before = oracle.proposals;
    f.prefill(sampled,req);
    f.prefill(1-sampled,f.req(249,17));
    auto result = f.step();
    CHECK(result.kind == StepKind::PairedVerify && oracle.input.tree_mask == (1<<sampled));
    CHECK(oracle.proposals == proposals_before + 1);
    CHECK(draws >= 2);
    auto state = f.b->slots[sampled].decode->sampler.rng_state();
    f.b->release(f.t[1-sampled]);
    CHECK(state == f.b->slots[sampled].decode->sampler.rng_state());
  }
  {
    Owner f;
    for (int r=0;r<16;++r) {
      for (int j=0;j<128;++j)
        oracle.scores.row[r].store(j,{j<2 ? 11.f-0.02f*j : -float(j+30), j<2 ? 3-j : j+2});
      oracle.scores.row[r].excluded = -200.f;
    }
    const int proposals_before = oracle.proposals;
    for (int i : {0,1}) {
      auto req = f.req(249 + 6*i, 30);
      req.sampler = {.temp=0.7,.top_k=2,.seed=uint64_t(123+i),.has_seed=true};
      f.prefill(i, req);
    }
    auto result = f.step();
    CHECK(result.kind == StepKind::PairedVerify && oracle.input.tree_mask == 3);
    CHECK(oracle.proposals == proposals_before + 1);
  }
  CHECK(oracle.gathers > 0);
}

void pressure_and_pins() {
  {
    Owner f;
    for (int i : {0,1}) f.prefill(i,f.req(23));
    const int pairs = oracle.pairs;
    simulated_memory.vram_nonlocal_usage = kMaxNonLocalVramBytes;
    const auto failed = f.step(3,true);
    CHECK(failed.completed.size() == 2 && failed.completed[0].failure && failed.completed[1].failure);
    CHECK(!f.e.draft_ && !f.e.kv_.shared->secondary.draft_k[0] && oracle.pairs == pairs);
    CHECK(f.b->slots[0].resident.empty() && f.b->slots[1].resident.empty());
  }
  {
    CacheDir tmp;
    Owner f(false);
    f.disk(tmp.path,512,17,8192);
    auto& e = f.e;
    PrefixSnapshot snap;
    snap.aligned_pos = 256;
    snap.prefix_ids.assign(256,47);
    snap.full = std::make_unique<uint8_t[]>(snap.full_bytes());
    e.kv_.save_sliding_to_host(snap.slide_k,snap.slide_v);
    e.inactive_.push_front(std::move(snap));
    auto r = f.req(300);
    r.external = true;
    f.b->start_round(f.t[0],std::move(r));
    CHECK(f.step(1).kind == StepKind::Prefill);
    auto& pages = e.kv_.shared->pages;
    CHECK(pages[0].pins == 1 && f.b->slots[0].pos == 0);
    const auto other = pages[1].map;
    f.b->cancel(f.t[0]);
    f.b->release(f.t[0]);
    CHECK(!pages[0].pins && pages[0].map.empty() && pages[1].map == other);
    CHECK(!f.b->slots[0].checkpoint.full && f.b->slots[0].resident.empty());
  }
}

void lifecycle() {
  Owner f(false);
  f.e.cfg_.use_spec = false;
  auto a = f.req(16,80), b = f.req(1024,80);
  int emitted = 0;
  a.on_token = [&](int) { ++emitted; return true; };
  f.prefill(0,a);
  f.b->start_round(f.t[1],b);
  CHECK(f.step(0).kind == StepKind::Waiting);
  for (int k=1;k<=4;++k) {
    CHECK(f.step().advanced_mask == 1);
    CHECK(f.step().advanced_mask == 1);
    auto pre = f.step();
    CHECK(pre.advanced_mask == 2 && pre.kind == StepKind::Prefill);
    CHECK(f.b->slots[1].pos == k*256 && emitted == 1+2*k);
  }
  auto peer = f.e.kv_.shared->pages[1].map;
  f.b->cancel(f.t[0]);
  CHECK(f.step(2).completed.size() == 1);
  f.b->release(f.t[0]);
  CHECK(peer == f.e.kv_.shared->pages[1].map);
  auto next = f.grant(3);
  CHECK(next.slot == 0 && next.incarnation != f.t[0].incarnation);
  f.b->cancel(f.t[0]); // stale cancellation
  CHECK(!f.b->slots[0].cancelled);
  CHECK(f.step(2).advanced_mask == 2 && f.b->slots[1].pos == 1025);
  f.b->release(f.t[1]);
  CHECK(!f.e.kv_.shared->secondary.slide_k && !f.e.kv_.shared->pages[1].reserved);
  bool rejected = false;
  try { f.b->start_round(next,f.req(2300,200)); } catch (const std::length_error&) { rejected = true; }
  CHECK(rejected);
  f.b->start_round(next,f.req(32,1));
  CHECK(f.step().completed.size() == 1);
  f.b->release(next);
  next = f.grant(4);
  f.b->start_round(next,f.req(32,1));
  CHECK(f.step().completed.at(0).result.cached_tokens == 31);
  f.b->drain();
  CHECK(!f.e.kv_.shared->pages.reserved() && !f.e.kv_.shared->secondary.slide_k);
  auto after = f.b->admit(5,{10,1});
  CHECK(after.status == AdmitStatus::Granted);
  f.b->release(after.ticket);
}

void rewind_and_parity() {
  Owner f(false);
  f.e.cfg_.use_spec = false;
  auto a = f.req(16,43);
  int rewinds = 0;
  const IDs allowed{1,2};
  a.published_tokens = []{return size_t(7);};
  a.on_rewind = [&](size_t n) { CHECK(n==7); ++rewinds; };
  a.allowed_fn = [&](const IDs&)-> const IDs* {return &allowed;};
  f.prefill(0,a);
  f.prefill(1,f.req(30,10));
  const auto peer = f.b->slots[1].resident;
  for (int n=0;n<40 && !rewinds;++n) f.step(1);
  CHECK(rewinds == 1 && f.b->slots[1].resident == peer);
  f.b->release(f.t[0]);
  auto r = f.step(2);
  while (r.completed.empty()) r=f.step(2);
  Fixture solo;
  CHECK(!solo.e.batch_backend() && solo.e.cfg_.max_slots == 1);
  solo.wide();
  solo.e.cfg_.use_spec = false;
  auto same = solo.run(IDs(30,47),false,10);
  CHECK(same.out_ids == r.completed[0].result.out_ids);
  CHECK(solo.e.estimate_gguf_workspace(256)+256 == f.e.estimate_gguf_workspace(256));
  f.b->release(f.t[1]);
  auto seeded = f.req(24,16);
  seeded.allowed_fn = [&](const IDs&) -> const IDs* { return &allowed; };
  seeded.sampler = {.temp=0.8,.top_k=2,.seed=71,.has_seed=true};
  CHECK(f.e.generate(seeded).out_ids == solo.e.generate(seeded).out_ids);
}
}
int main() {
  try {
    all_commits();
    hot_turns(false);
    hot_turns(true);
    std::puts("PASS solo and paired-to-solo: cached 313, 0 graph recaptures, 0 RAM restores (drained control: 256, 3, 1)");
    mixed_rng();
    lifecycle();
    pressure_and_pins();
    rewind_and_parity();
    CHECK(simulated_planes.empty());
    std::puts("PASS 256 paired commits, mixed trees and reached RNG states, fault, pressure, pinned cancellation, fairness, cancellation, rewind, hot reuse, B=1 parity");
  } catch (const std::exception& ex) { std::fprintf(stderr,"FAIL %s\n",ex.what()); return 1; }
}
