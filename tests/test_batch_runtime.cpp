// Real owner, allocator, generation stacks, gate and sampling code. Only HIP
// and the frozen BatchGpu adapter are replaced by deterministic CPU outputs.
#define RDNA4_BATCH_REPLAY
#include "test_prefix_replay.cpp"

namespace {
struct Oracle {
  PairInput input{};
  int pairs = 0, proposals = 0, gathers = 0, invalidations = 0, neural = 0;
  int stops[2]{};
  int weak_lane = -1;
  int commit[2]{}, offset[2]{}, fail_lane = -1;
  topk::Batch scores{};
} oracle;

namespace rdna4 {
void DFlashDraft::bind_primary(SlotDeviceView& slot) const {
  slot.draft_k = kvK_;
  slot.draft_v = kvV_;
}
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
void BatchGpu::propose_async(const SlotDeviceView& s, int a, int p) {
  int scratch[15];
  propose(s, a, p, scratch);
}
void BatchGpu::propose(const SlotDeviceView&, int, int, int* out) {
  ++oracle.neural;
  for (int j=0;j<15;++j) out[j] = j+2;
}
bool BatchGpu::propose_selector(const SlotDeviceView&, int, int, selector::SelectorBatch&) { return false; }
bool BatchGpu::propose_pair(const PairInput& input, int out[2][15]) {
  for (int i : {0,1}) propose(input.slots[i],input.ids[i*16],input.positions[i].pos,out[i]);
  if (oracle.weak_lane >= 0) {
    const int peer = 1-oracle.weak_lane;
    for (int& token : out[peer]) token += input.positions[peer].pos - 250;
  }
  ++oracle.proposals;
  return true;
}
void BatchGpu::read_picks(int* out) {
  for (int i=0;i<32;++i) out[i] = i%16 + 2;
  if (oracle.weak_lane >= 0) {
    const int lane = oracle.weak_lane;
    for (int i=0;i<16;++i) out[16*(1-lane)+i] += oracle.input.positions[1-lane].pos - 250;
    // Miss the linear draft in this lane. On its second round take
    // a sibling in the greedy tree, then stop on the verified child.
    for (int i=0; i<16; ++i)
      out[16*lane+i] = i ? STOP_EOM : oracle.input.positions[lane].pos - 250 + 20;
  }
  for (int i : {0,1}) if (oracle.stops[i]) out[16*i+oracle.stops[i]-1] = STOP_EOM;
}
void BatchGpu::read_top128(int first, topk::Batch& out, double temp, double* out_exp_sum) {
  CHECK(first == 0 || first == 16);
  CHECK((temp > 0.0) == (out_exp_sum != nullptr));
  if (out_exp_sum) std::fill_n(out_exp_sum, topk::rows, -1.0);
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
  std::vector<_Float16> draft_planes;
  Owner(bool draft = true, bool warm_primary = false, int capacity = 20) : Fixture(draft) {
    wide();
    e.cfg_.max_slots = 2;
    e.cfg_.draft_path = draft ? "fixture-draft" : "";
    e.cfg_.spec_sample = SpecSample::Reject;
    e.h_top128_ = &tree_scores;
    if (warm_primary) {
      e.kv_.cap_pages = capacity;
      buffers(17, e.kv_.cap_pages * PAGE_TOKENS);
      if (draft) {
        draft_planes.resize(2 * disk_kv::draft_layers * disk_kv::draft_words);
        auto* plane = draft_planes.data();
        for (auto* rings : {&e.draft_->kvK_, &e.draft_->kvV_}) for (auto& ring : *rings) {
          ring = plane;
          plane += disk_kv::draft_words;
        }
      }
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
  GenResult finish(int i) {
    for (;;) {
      auto r = step(1 << i);
      CHECK(r.advanced_mask == (1 << i));
      if (!r.completed.empty()) return std::move(r.completed.front().result);
    }
  }
  ~Owner() { e.shutdown(); }
};

GenRequest image_request(int count) {
  auto image = std::make_shared<ProjectedImage>();
  image->width = H;
  image->rows = 1;
  image->raw_bytes = {7};
  image->fp32.assign(H, 0.5f);
  GenRequest r;
  r.prompt_ids = {3, kImageRow, 4};
  r.image_spans.push_back({1, 1, 0, image});
  r.max_new = count;
  return r;
}

void vision_draft_protection() {
  // An image on the synchronous batch API must carry the same protection
  // as the HTTP request, even when admission rejects it before start_round.
  for (bool direct : {false, true}) {
    Owner f(true, true);
    f.b->release(f.t[0]);
    auto r = image_request(1);
    auto* draft = f.e.draft_.get();
    simulated_memory.vram_local_usage = simulated_memory.vram_local_budget - (250ull << 20);
    if (direct) {
      bool rejected = false;
      try { (void)f.e.generate(r); }
      catch (const std::runtime_error& ex) {
        rejected = std::string_view(ex.what()) == "insufficient WDDM headroom for turn";
      }
      CHECK(rejected);
    } else {
      auto d = TurnDemand::for_prompt(r.prompt_ids, r.image_spans, 1, 0, false);
      CHECK(d.exclusive && d.protect_draft && !d.prompt_data);
      CHECK(f.b->admit(3, d).status == AdmitStatus::Rejected);
    }
    CHECK(draft && f.e.draft_.get() == draft && f.e.draft_reload_after_ms_ == 0);
  }

  enum class Scenario { Admission, Slow, SlowUnderPressure };
  for (auto scenario : {Scenario::Admission, Scenario::Slow, Scenario::SlowUnderPressure}) {
    Fixture f(true);
    f.wide();
    f.e.cfg_.spec_sample = SpecSample::Reject;
    simulated_memory.dxgi_ok = true;
    simulated_memory.vram_local_budget = 4ull << 30;
    auto* draft = f.e.draft_.get();
    const auto low = simulated_memory.vram_local_budget - (250ull << 20);
    const bool slow = scenario != Scenario::Admission;
    auto r = image_request(slow ? 3 : 1);
    auto refused = [&](auto&& call) {
      try { call(); }
      catch (const std::runtime_error& ex) {
        return std::string_view(ex.what()).find("DFlash resident") != std::string_view::npos;
      }
      return false;
    };
    if (slow) {
      const IDs allowed{2};
      int emitted = 0;
      r.sampler.temp = 0;
      r.allowed_fn = [&](const IDs&) { return &allowed; };
      r.on_token = [&](int) {
        if (++emitted < 3) replay_clock.next_sync_ms = 53;
        if (scenario == Scenario::SlowUnderPressure && emitted == 2) simulated_memory.vram_local_usage = low;
        return true;
      };
      if (scenario == Scenario::SlowUnderPressure) {
        CHECK(refused([&] { f.e.generate(r); }) && emitted == 2);
        CHECK(f.e.resident_ids_.empty() && f.e.resident_spans_.empty());
        simulated_memory.vram_local_usage = 0;
        CHECK(f.run({3, 4}, true).out_ids.size() == 1);
      } else {
        const auto g = f.e.generate(r);
        CHECK(g.decode_ms == 106 && emitted == 3 && g.out_ids == IDs(3, 2));
      }
    } else {
      const IDs prefix(313, 3);
      f.run(prefix, true);
      const auto pos = f.e.pos_;
      const auto ids = f.e.resident_ids_;
      const auto generation = f.e.kv_.generation;
      simulated_memory.vram_local_usage = low;
      CHECK(refused([&] { f.e.generate(r); }));
      CHECK(refused([&] { f.e.prepare_kv(f.e.kv_.cap_pages * PAGE_TOKENS + 1, false, true); }));
      CHECK(f.e.pos_ == pos && !ids.empty() && f.e.resident_ids_ == ids);
      CHECK(f.e.kv_.generation == generation);
      simulated_memory.vram_local_usage = 0;
      CHECK(f.run(prefix, true).cached_tokens == 312);
    }
    CHECK(draft && f.e.draft_.get() == draft && f.e.draft_reload_after_ms_ == 0);
  }
}

void vision_offload() {
  Owner f(true, true);
  auto& w = f.e.weights_;
  auto& layer = w.layers.front();
  for (auto* m : {&layer.g_mlp_gate, &layer.g_mlp_up, &w.g_head}) {
    void* p = nullptr;
    CHECK(allocate_plane(&p, 80) == hipSuccess);
    w.gpu_allocs.push_back(p);
    m->data = static_cast<uint8_t*>(p);
    m->allocation_bytes = 80;
    std::memset(p, int(w.gpu_allocs.size()), 80);
  }
  auto* head = w.g_head.data;
  CHECK(w.plan_offload(81) == 160);
  bool busy = false;
  try { f.e.park_for_vision(160); } catch (const std::logic_error&) { busy = true; }
  CHECK(busy && w.parked.empty());
  f.b->start_round(f.t[0], f.req(313, 1));
  f.finish(0);
  f.b->release(f.t[0]);
  auto& slot = f.b->slots[0];
  const auto ids = slot.resident;
  const auto map = f.e.kv_.shared->pages[0].map;
  const auto generation = f.e.kv_.generation;
  auto* draft = f.e.draft_.get();
  f.e.park_for_vision(160);
  CHECK(!slot.graphs.dec && !layer.g_mlp_gate.data && !layer.g_mlp_up.data && w.g_head.data == head);
  CHECK(!w.gpu_allocs[0] && !w.gpu_allocs[1] && w.parked.size() == 2);
  fail_after = 1;
  bool failed = false;
  try { f.e.restore_after_vision(); } catch (const std::runtime_error&) { failed = true; }
  fail_after = -1;
  CHECK(failed && w.parked.size() == 1);
  f.e.restore_after_vision();
  CHECK(w.parked.empty() && draft == f.e.draft_.get() && w.g_head.data == head);
  CHECK(layer.g_mlp_gate.data == w.gpu_allocs[0] && layer.g_mlp_up.data == w.gpu_allocs[1]);
  for (int i = 0; i < 80; ++i) CHECK(layer.g_mlp_gate.data[i] == 1 && layer.g_mlp_up.data[i] == 2);
  CHECK(slot.resident == ids && !ids.empty() && map == f.e.kv_.shared->pages[0].map);
  CHECK(generation == f.e.kv_.generation);
}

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

void greedy_pair() {
  for (int weak : {0, 1}) {
    Owner f;
    oracle.weak_lane = weak;
    for (auto& row : oracle.scores.row)
      for (int j=0;j<128;++j) row.store(j,{j<2 ? 10.f-j*0.01f : -float(j), 20+j});
    const int before = oracle.gathers;
    for (int i : {0,1}) f.prefill(i,f.req(250,90));
    for (int step=0;step<2;++step) {
      auto result = f.step();
      CHECK(result.kind == StepKind::PairedVerify);
      CHECK(oracle.input.tree_mask == (step == 1 ? 1<<weak : 0));
      if (step < 1) CHECK(result.completed.empty());
      else {
        CHECK(result.completed.size() == 1 && oracle.gathers == before+1);
        const auto& gen = result.completed[0].result;
        CHECK(gen.greedy_tree_rounds == 1 && gen.out_ids == IDs({1,20,21,STOP_EOM}));
        auto& slot = f.b->slots[weak];
        CHECK(slot.pos == 253 && oracle.commit[weak] == 2);
        CHECK(std::equal(gen.out_ids.begin(),gen.out_ids.end()-1,slot.resident.begin()+250));
      }
    }
    oracle.weak_lane = -1;
  }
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

void admission_faults() {
  for (int fault : {0,1,2}) {
    Owner f(false,true);
    auto& s = f.b->slots[0];
    auto& kv = f.e.kv_;
    auto& pages = kv.shared->pages;
    auto first = f.req(512,1);
    first.external = true;
    f.b->release(f.t[0]);
    CHECK(f.e.generate(first).out_ids.size() == 1);
    const auto ids = s.resident, map = pages[0].map;
    CHECK(s.pos == 512 && s.checkpoint.aligned_pos == 512 && s.replay_anchor.aligned_pos == 256);
    const auto before = pool_trims;
    hold_replaced = true;
    release_on_trim = fault != 1;
    if (fault == 2) fail_after = 3;
    auto a = f.b->admit(3,{5300,65536});
    fail_after = -1;
    hold_replaced = false;
    release_on_trim = true;
    simulated_memory.vram_local_usage = 0;
    CHECK(pool_trims > before && kv.full_k[0][0] == 17);
    if (!fault) {
      CHECK(a.status == AdmitStatus::Granted && s.horizon == 70836);
      f.b->release(a.ticket);
    } else {
      CHECK(a.status == AdmitStatus::Rejected && pages[0].map == map && pages[0].reserved == int(map.size()));
      if (fault == 1) CHECK(a.error == "pressure after KV allocation");
    }
    CHECK(s.resident == ids && s.pos == 512 && s.checkpoint.aligned_pos == 512);
    CHECK(s.replay_anchor.aligned_pos == 256 && s.last_prompt == 512 && s.target.end == 512);
    first.prompt_ids.push_back(42);
    CHECK(f.e.generate(first).cached_tokens == 512);
  }
}

void post_grow_pressure() {
  for (bool extension : {false, true}) {
    Owner f(true, true);
    auto& kv = f.e.kv_;
    auto& s = f.b->slots[0];
    f.b->release(f.t[0]);
    if (extension) f.t[0] = f.grant(3, {240,65536});
    const auto old = kv.shared->pages[0].map;
    const int capacity = kv.cap_pages;
    // The copy of a replaced plane fills LOCAL. Only destroying the
    // resident draft relieves pressure, even after a pool trim.
    hold_replaced = release_on_draft_free = true;
    release_on_trim = false;
    if (!extension) f.t[0] = f.grant(3, {5300,1});
    else f.b->start_round(f.t[0], f.req(5300,1));
    hold_replaced = release_on_draft_free = false;
    release_on_trim = true;
    CHECK(kv.cap_pages > capacity && !f.e.draft_ && !s.draft_on);
    CHECK(!s.device.draft_k[0] && s.device.binding_generation == kv.generation);
    CHECK(!simulated_memory.vram_local_usage && kv.full_k[0][0] == 17);
    const auto& map = kv.shared->pages[0].map;
    CHECK(map.size() >= 21 && std::equal(old.begin(), old.end(), map.begin()));
    if (!extension) f.b->start_round(f.t[0], f.req(5300,1));
    CHECK(f.finish(0).out_ids.size() == 1 && s.pos == 5300);
  }
  // A paired attempt must leave its peer's draft intact. Persistent
  // solo pressure must still roll back even when shedding is allowed.
  for (int mode : {0,1,2,3}) {
    const bool strict = mode == 1, pair = mode == 2, image = mode == 3;
    Owner f(true, true);
    if (!pair) f.b->release(f.t[0]);
    const auto old = f.e.kv_.shared->pages[0].map;
    f.e.cfg_.strict_memory = strict;
    hold_replaced = true;
    release_on_trim = false;
    const auto a = f.b->admit(3,{5300,1,0,image,nullptr,0,image});
    hold_replaced = false;
    release_on_trim = true;
    simulated_memory.vram_local_usage = 0;
    CHECK(a.status == (pair ? AdmitStatus::Wait : AdmitStatus::Rejected));
    CHECK(a.error == "pressure after KV allocation");
    CHECK(bool(f.e.draft_) == (strict || pair || image) && f.e.kv_.shared->pages[0].map == old);
    CHECK(f.e.kv_.shared->pages[1].map.empty());
  }
}

void reload_backoff() {
  CacheDir tmp;
  Owner f(true, true);
  f.b->release(f.t[0]);
  auto& e = f.e;
  e.cfg_.draft_path = (tmp.path / "fixture-draft").string();
  // Minimal GGUF for the real estimator. The replay loader supplies the weights.
  {
    std::ofstream out(e.cfg_.draft_path, std::ios::binary);
    auto put = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto str = [&](std::string_view v) { put(uint64_t(v.size())); out << v; };
    out << "GGUF"; put(3u); put(1ull); put(1ull);
    str("general.architecture"); put(8u); str("dflash");
    str("weight"); put(1u); put(1ull); put(uint32_t(GGML_TYPE_F32)); put(0ull);
    out.seekp(128); put(1.f);
    CHECK(out.good());
  }
  const auto charge = estimate_draft_vram_bytes(e.cfg_.draft_path, e.cfg_.max_t);
  auto& m = simulated_memory;
  m.vram_local_budget = 2ull << 30; // Below both legacy 2.25 GiB gates.
  m.vram_nonlocal_usage = kMaxNonLocalVramBytes;
  const int initial = draft_loads;
  f.b->shed("replay spike");
  auto before_deadline = [&](int seconds) {
    const int loads = draft_loads;
    replay_clock.now += seconds * 1000 - 1;
    f.b->reload_at_boundary();
    CHECK(!e.draft_ && draft_loads == loads);
    ++replay_clock.now;
  };
  before_deadline(10);
  ++m.vram_nonlocal_usage;
  f.b->reload_at_boundary();
  CHECK(!e.draft_ && draft_loads == initial);
  --m.vram_nonlocal_usage;
  m.vram_local_usage = m.vram_local_budget - charge - kBatchRuntimeAllowance - kVramSafetyReserveBytes;
  f.b->reload_at_boundary();
  CHECK(!e.draft_ && draft_loads == initial);
  // A second metadata read would now fail. Pool trim supplies the missing headroom.
  std::ofstream(e.cfg_.draft_path, std::ios::trunc) << "invalid";
  hold_replaced = true;
  auto t = f.grant(3);
  hold_replaced = false;
  CHECK(e.has_draft() && draft_loads == initial+1 && !m.vram_local_usage);
  f.b->release(t);
  f.b->shed("replay recurrence");
  before_deadline(30);
  pressure_on_draft_load = release_on_draft_free = true;
  for (int attempt : {2,3}) {
    f.b->reload_at_boundary();
    CHECK(!e.draft_ && draft_loads == initial+attempt && !m.vram_local_usage);
    before_deadline(60);
  }
  pressure_on_draft_load = release_on_draft_free = false;
  f.b->reload_at_boundary();
  CHECK(e.has_draft() && draft_loads == initial+4);
  replay_clock.now += 60000;
  f.b->shed("replay after stable residency");
  before_deadline(10);
  f.b->reload_at_boundary();
  CHECK(e.has_draft() && draft_loads == initial+5);
}

void recover_short_context() {
  // Scale the 215K -> short-chat switch to 20 physical pages. Report any
  // saving only after the last CPU buffer actually changes ownership.
  enum Case { Cold, Hot, StaleLocal, NonLocal, Partial };
  for (auto which : {Cold, Hot, StaleLocal, NonLocal, Partial}) {
    Owner f(true,true);
    auto& kv = f.e.kv_;
    auto& pages = kv.shared->pages;
    auto& s = f.b->slots[0];
    f.b->shed("long context");
    auto first = f.req(2304,1);
    first.external = true;
    f.b->start_round(f.t[0],first);
    CHECK(f.finish(0).out_ids.size() == 1 && s.pos == 2304);
    f.b->release(f.t[0]);
    const auto old = pages[0].map;
    const auto epoch = kv.generation;
    const int loads = draft_loads, proposals = oracle.neural;
    replay_clock.now += 10000;
    constexpr uint64_t charge = 512ull << 20;
    f.b->draft_charge = charge;
    const bool hot = which == Hot;
    const uint64_t gap = (hot ? 7 : 14) * KVPool::bytes_per_page_all();
    memory_script.measure = [&] {
      auto m = simulated_memory;
      m.vram_local_usage = m.vram_local_budget - charge - kBatchRuntimeAllowance - kVramSafetyReserveBytes + gap;
      m.vram_nonlocal_usage = kMaxNonLocalVramBytes;
      if (simulated_planes.contains(kv.full_vs.back())) {
        if (which != StaleLocal) m.vram_local_usage -= gap + 1;
        if (which == NonLocal) ++m.vram_nonlocal_usage;
      }
      return m;
    };
    auto r = f.req(hot ? 2305 : 300, 5);
    r.external = true;
    if (!hot) r.prompt_ids[0] = 11;
    f.t[0] = f.grant(3,{uint32_t(r.prompt_ids.size()),5});
    CHECK(s.pos == 2304 && s.checkpoint.aligned_pos == 2304);
    CHECK(std::equal(old.begin(),old.begin()+9,pages[0].map.begin()));
    if (hot) {
      CHECK(kv.cap_pages == 10 && f.e.has_draft() && s.draft.end == 2304 + WINP);
      CHECK(f.b->slots[0].device.binding_generation == kv.generation && kv.generation > epoch);
      f.b->start_round(f.t[0],r);
      CHECK(f.finish(0).cached_tokens == 2304 && oracle.neural == proposals);
      CHECK(kv.full_k[12][9*65536-1] == 17 && kv.full_v[0][0] == 17);
      memory_script = {};
      f.b->release(f.t[0]);
      const int before = s.pos;
      r.prompt_ids = s.resident;
      r.prompt_ids.resize(before + WIN, 47);
      f.picks[0] = 42; // Unseen anchor, no local copy candidate.
      CHECK(f.e.generate(r).cached_tokens == before && oracle.neural > proposals);
      continue;
    }
    CHECK(!f.e.has_draft() && kv.cap_pages == 20 && draft_loads == loads);
    if (which == Partial) fail_after = 3;
    f.b->start_round(f.t[0],r);
    // Archive spans multiple suspensions with the old pages pinned.
    do {
      CHECK(f.step(1).kind == StepKind::Prefill);
      if (pages[0].pins) CHECK(kv.cap_pages == 20 && !f.e.has_draft());
    } while (pages[0].pins);
    fail_after = -1;
    CHECK(!f.e.inactive_.empty() && f.e.inactive_.front().aligned_pos == 2304);
    CHECK(f.e.inactive_.front().full[9*KVPool::bytes_per_page_all()-1] == 17);
    CHECK(kv.cap_pages == 2 && pages.capacity() == 2 && pages[0].map == IDs({0,1}));
    CHECK(kv.generation > epoch && s.device.binding_generation == kv.generation);
    CHECK(bool(f.e.draft_) == (which == Cold) && draft_loads == loads + (which == Cold));
    memory_script = {};
    const auto out = f.finish(0);
    CHECK(!out.cached_tokens && out.out_ids == IDs(5,1));
    CHECK((oracle.neural > proposals) == (which == Cold));
  }
}

void long_decode() {
  Owner f(false,true);
  f.b->release(f.t[0]);
  f.e.cfg_.context_cache_mib = 0;
  f.e.cfg_.use_spec = false;
  auto& kv = f.e.kv_;
  auto& pages = kv.shared->pages;
  f.t[0] = f.grant(3,{240,65536,512});
  CHECK(pages[0].reserved == 18 && kv.cap_pages == 20);
  const auto original = pages[0].map;
  const auto generation = kv.generation;
  auto req = f.req(240,65536);
  std::mt19937 random(73);
  int emitted = 0;
  req.on_token = [&](int) {
    ++emitted;
    f.picks[0] = 1 + random() % 60;
    return true;
  };
  f.b->start_round(f.t[0], std::move(req));
  auto gen = f.finish(0);
  CHECK(emitted == 65536 && gen.out_ids.size() == 65536 && !gen.escapes);
  CHECK(kv.generation >= generation + 3 && f.b->slots[0].pos == 65775);
  CHECK(pages[0].reserved == 258 && pages.reserved_physical() == 258);
  CHECK(std::equal(original.begin(),original.end(),pages[0].map.begin()));
  // An internal header can jump beyond the previous window in a single round.
  f.b->start_round(f.t[0], f.req(66287,1));
  CHECK(f.finish(0).out_ids.size() == 1 && pages[0].reserved == 260);
}

MemStats over_cap() {
  auto m = simulated_memory;
  m.vram_nonlocal_usage = kMaxNonLocalVramBytes + 1;
  return m;
}

void check_refusal(const StepResult& r, std::string_view message) {
  CHECK(r.kind == StepKind::Finished && r.advanced_mask == 1 && r.completed.size() == 1);
  CHECK(r.completed[0].failure);
  try { std::rethrow_exception(r.completed[0].failure); }
  catch (const std::runtime_error& ex) { CHECK(ex.what() == message); }
}

void launch_recovery() {
  for (bool shed : {false, true}) {
    Owner f(shed, true);
    f.prefill(0, f.req(512, 2));
    auto recovered = simulated_memory;
    recovered.vram_nonlocal_usage = kMaxNonLocalVramBytes;
    memory_script.samples = {over_cap(), over_cap(), recovered};
    const int trims = pool_trims;
    auto r = f.step(1);
    CHECK(r.completed.size() == 1 && r.completed[0].result.out_ids.size() == 2);
    CHECK(!f.e.draft_ && memory_script.queries == 3);
    // Shedding trims once internally. The post-shed sample must trim again.
    CHECK(pool_trims - trims == (shed ? 3 : 2));
    CHECK(memory_script.waits == (shed ? 0 : 1));
    CHECK(memory_script.queries_at_wait == (shed ? 0u : 2u));
  }
}

void clean_pressure_retry() {
  enum Boundary { BeforeStart, Decode, DecodeWithDraft };
  for (auto boundary : {BeforeStart, Decode, DecodeWithDraft}) {
    const bool draft = boundary != Decode;
    Owner f(draft, true);
    auto& s = f.b->slots[0];
    auto& pages = f.e.kv_.shared->pages;
    auto req = f.req(512, 2);
    req.external = true;
    if (boundary == BeforeStart) {
      req.max_new = 1;
      f.b->start_round(f.t[0], req);
      CHECK(f.finish(0).out_ids.size() == 1);
      f.b->release(f.t[0]);
      f.t[0] = f.grant(3);
      f.b->start_round(f.t[0], f.req(513, 2));
      CHECK(!s.started);
    } else {
      f.prefill(0, req);
      CHECK(s.phase == Phase::Decode);
    }
    const auto map = pages[0].map;
    const auto* checkpoint = s.checkpoint.slide_k.data();
    const auto* anchor = s.replay_anchor.slide_k.data();
    const int target_end = s.target.end, draft_end = s.draft.end;
    auto intact = [&] {
      CHECK(s.pos == 512 && s.immutable_pos == 512 && s.resident == req.prompt_ids);
      CHECK(s.checkpoint.aligned_pos == 512 && s.checkpoint.slide_k.data() == checkpoint);
      CHECK(s.replay_anchor.aligned_pos == 256 && s.replay_anchor.slide_k.data() == anchor);
      CHECK(s.checkpoint.valid_windows() && s.replay_anchor.valid_windows());
      CHECK(pages[0].map == map && s.target.end == target_end && s.draft.end == draft_end);
    };
    intact();
    memory_script.samples.assign(draft ? 4 : 3, over_cap());
    const int launches = replay_launches;
    const auto writes = target_writes.size();
    auto refused = f.step(1, true);
    check_refusal(refused, "WDDM pressure stops launch");
    CHECK(replay_launches == launches && target_writes.size() == writes);
    CHECK(memory_script.waits == 1 && memory_script.queries_at_wait + 1 == memory_script.samples.size());
    CHECK(memory_script.queries == memory_script.samples.size());
    CHECK(s.clean_stop && s.pressure_stop && !s.cancelled && !s.fiber);
    CHECK(s.started == (boundary != BeforeStart));
    intact();
    memory_script = {};
    f.b->cancel(f.t[0]); // Scheduler retires failed rounds with cancellation.
    f.b->release(f.t[0]);
    CHECK(!s.clean_stop && !s.pressure_stop);
    intact();
    req.prompt_ids.push_back(42);
    CHECK(f.e.generate(req).cached_tokens == 512);
  }
}

void extension_refusal() {
  for (bool partial : {false, true}) {
    Owner f(false, true);
    f.b->release(f.t[0]);
    f.t[0] = f.grant(3, {240, 65536});
    auto& s = f.b->slots[0];
    auto& pages = f.e.kv_.shared->pages;
    const auto map = pages[0].map;
    const int edge = int(map.size()) * PAGE_TOKENS - 32;
    f.prefill(0, f.req(edge, 3));
    CHECK(f.step(1).completed.empty() && s.phase == Phase::Decode && s.pos == edge + 1);
    const auto ids = s.resident;
    const int launches = replay_launches;
    if (partial) fail_after = 3;
    else memory_script.samples = {simulated_memory, over_cap()};
    auto r = f.step(1, true);
    fail_after = -1;
    CHECK(r.completed.size() == 1 && r.completed[0].failure && replay_launches == launches);
    if (!partial) {
      check_refusal(r, "insufficient WDDM headroom for KV extension");
      CHECK(s.clean_stop && memory_script.queries == 2);
    }
    memory_script = {};
    f.b->cancel(f.t[0]);
    f.b->release(f.t[0]);
    if (partial) CHECK(!s.pos && s.resident.empty() && pages[0].map.empty());
    else CHECK(s.pos == edge + 1 && s.resident == ids && pages[0].map == map);
  }
}

void clean_client_stops() {
  for (bool prefill : {true,false}) for (bool through_step : {true,false}) {
    Owner f(true,true);
    auto& s = f.b->slots[0];
    auto& pages = f.e.kv_.shared->pages;
    auto req = f.req(512,1);
    req.external = true;
    f.b->start_round(f.t[0],req);
    CHECK(f.finish(0).out_ids.size() == 1);
    f.b->release(f.t[0]);
    f.t[0] = f.grant(2,{4608,24});
    req.max_new = 24;
    if (prefill) req.prompt_ids.resize(4608,46);
    else req.prompt_ids.push_back(46);
    if (prefill) {
      f.b->start_round(f.t[0],req);
      for (int i=1;i<=3;++i) {
        CHECK(f.step(1).kind == StepKind::Prefill);
        CHECK(s.pos == 512+256*i && s.phase == Phase::Prefill);
      }
    } else {
      f.prefill(0,req);
      CHECK(f.step(1).completed.empty() && s.phase == Phase::Decode && s.pos > 513);
    }
    const auto ids = s.resident, map = pages[0].map;
    const auto end = s.target.end, draft = s.draft.end;
    const auto* checkpoint = s.checkpoint.slide_k.data();
    const auto* anchor = s.replay_anchor.slide_k.data();
    const int launches = replay_launches;
    f.b->cancel(f.t[0]);
    if (through_step) CHECK(f.step(0).completed.size() == 1);
    f.b->release(f.t[0]);
    CHECK(!s.fiber && !s.failure && !s.decode && !s.ticket.incarnation && replay_launches == launches);
    CHECK(s.resident == ids && size_t(s.pos) == ids.size() && pages[0].map == map);
    CHECK(s.target.end == end && s.draft.end == (prefill ? s.pos+WINP : draft));
    CHECK(s.checkpoint.aligned_pos == 512 && s.checkpoint.slide_k.data() == checkpoint);
    CHECK(s.replay_anchor.aligned_pos == 256 && s.replay_anchor.slide_k.data() == anchor);
    CHECK(s.checkpoint.valid_windows() && s.replay_anchor.valid_windows());
    req.prompt_ids = ids;
    req.prompt_ids.push_back(45);
    req.max_new = 1;
    CHECK(f.e.generate(req).cached_tokens == int(ids.size()));
  }
}

void concurrent_client_stops() {
  for (int lane : {0,1}) for (bool prefill : {true,false}) {
    Owner f(!prefill,true);
    auto& pages = f.e.kv_.shared->pages;
    auto& s = f.b->slots[lane];
    auto& peer = f.b->slots[1-lane];
    auto req = f.req(prefill ? 1025 : 513,24);
    req.external = true;
    if (prefill) {
      f.t[1] = f.grant(2);
      f.prefill(1-lane,f.req(33,3));
      f.b->start_round(f.t[lane],req);
      CHECK(f.step(1<<lane).kind == StepKind::Prefill && s.pos == 256);
      CHECK(f.step(1<<lane).kind == StepKind::Prefill && s.pos == 512);
    } else {
      f.prefill(0,req);
      f.t[1] = f.grant(2,{513,24,0,false,req.prompt_ids.data(),req.prompt_ids.size()});
      f.prefill(1,req);
      CHECK(pages.shared_pages() == 2);
      CHECK(f.step().kind == StepKind::PairedVerify && s.phase == Phase::Decode && !s.paired);
    }
    const auto map = pages[1-lane].map, ids = peer.resident;
    const int high = peer.target.end;
    f.b->cancel(f.t[lane]);
    f.b->release(f.t[lane]);
    CHECK(!s.fiber && !s.failure && !s.pos && pages[lane].map.empty() && !pages.shared_pages());
    CHECK(pages[1-lane].map == map && peer.resident == ids && peer.target.end == high);
    CHECK(f.e.inactive_.size() == 1);
    const auto& snap = f.e.inactive_.front();
    CHECK(snap.full && snap.valid_windows() && snap.aligned_pos == 512 && snap.prefix_ids == IDs(512,47));
    // Retry while the other fiber is still suspended, using the detached mirror.
    f.t[lane] = f.grant(3);
    req.max_new = 1;
    f.b->start_round(f.t[lane],req);
    CHECK(f.finish(lane).cached_tokens == 512 && peer.resident == ids && pages[1-lane].map == map);
    f.b->release(f.t[lane]);
    CHECK(f.finish(1-lane).out_ids.size() == (prefill ? 3u : 24u));
    f.b->release(f.t[1-lane]);
  }
}

void cancelled_after_reload_rewind() {
  Owner f(true,true,32);
  f.b->release(f.t[0]);
  auto req = f.req(3840,1);
  CHECK(f.e.generate(req).cached_tokens == 0);
  auto& s = f.b->slots[0];
  // TLC staleCancelDraft: reload at 4104, then rewind to the 3840
  // checkpoint. Only the target window has been restored.
  s.target = {3840+WINP-WIN};
  s.draft = {4104+WINP};
  f.t[0] = f.grant(3,{7168,24});
  req.prompt_ids.resize(7168,47);
  f.b->start_round(f.t[0],req);
  CHECK(f.step(1).kind == StepKind::Prefill && s.pos == 4096);
  f.b->cancel(f.t[0]);
  f.b->release(f.t[0]);
  CHECK(s.draft.end == 4096+WINP && !s.draft.retains(6143,WIN,WINP));
  req.prompt_ids.resize(6144);
  req.max_new = 3;
  const int proposals = oracle.neural;
  CHECK(f.e.generate(req).cached_tokens == 4096 && oracle.neural > proposals);
}

void unsafe_client_stops() {
  enum Cause { Verify, CancelFence, ReleaseFence };
  for (auto cause : {Verify,CancelFence,ReleaseFence}) {
    Owner f(true,true);
    auto& s = f.b->slots[0];
    auto req = f.req(512);
    req.external = true;
    f.prefill(0,req);
    if (cause == Verify) {
      OwnerFiber owner;
      f.b->resume(s,owner);
      CHECK(s.phase == Phase::Proposal);
      f.b->resume(s,owner);
      CHECK(s.phase == Phase::Verify && s.draft.end > s.pos);
    }
    f.b->cancel(f.t[0]);
    fail_next_fence = cause == CancelFence;
    auto step = f.step(0,true);
    CHECK(step.completed.size() == 1 && bool(step.completed[0].failure) == (cause == CancelFence));
    if (cause == ReleaseFence) {
      fail_next_fence = true;
      bool failed = false;
      try { f.b->release(f.t[0]); } catch (const std::runtime_error&) { failed = true; }
      CHECK(failed && s.failure && s.ticket.incarnation && !s.checkpoint.aligned_pos);
    }
    f.b->release(f.t[0]);
    CHECK(!fail_next_fence && !s.pos && !s.fiber && s.resident.empty() && !s.immutable_pos);
    CHECK(!s.checkpoint.aligned_pos && !s.replay_anchor.aligned_pos && f.e.inactive_.empty());
    CHECK(f.e.kv_.shared->pages[0].map.empty());
  }
}

void destructive_stops() {
  enum Cause { WriteFault, MidPrefill, Recovery };
  for (auto cause : {WriteFault, MidPrefill, Recovery}) {
    Owner f(false, true);
    auto& s = f.b->slots[0];
    auto req = f.req(512, 2);
    req.external = true;
    if (cause == MidPrefill) {
      f.b->start_round(f.t[0], req);
      CHECK(f.step(1).kind == StepKind::Prefill && s.started && s.phase == Phase::Prefill);
      simulated_memory = over_cap();
    } else if (cause == Recovery) {
      f.e.cfg_.use_spec = false;
      req.max_new = 80;
      f.prefill(0, req);
      // Stop at the cycle detector's yield before the owner resumes the rewind.
      OwnerFiber owner;
      while (s.fiber && s.phase != Phase::Recovery) f.b->resume(s, owner);
      CHECK(s.phase == Phase::Recovery);
      simulated_memory = over_cap();
    } else {
      f.prefill(0, req);
      fail_next_launch = true;
    }
    auto r = f.step(1, true);
    CHECK(r.completed.size() == 1 && r.completed[0].failure);
    CHECK(!fail_next_launch && !s.clean_stop && !s.pos && s.resident.empty());
    f.b->cancel(f.t[0]);
    f.b->release(f.t[0]);
    CHECK(!s.checkpoint.aligned_pos && !s.replay_anchor.aligned_pos && !s.immutable_pos);
    CHECK(f.e.inactive_.empty());
    CHECK(f.e.kv_.shared->pages[0].map.empty());
  }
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

TurnDemand demand_for(const GenRequest& r, uint32_t budget = 256) {
  return {uint32_t(r.prompt_ids.size()), budget, 0, false, r.prompt_ids.data(), r.prompt_ids.size()};
}

void grow_cow() {
  Owner f(true,true,12);
  auto& pages = f.e.kv_.shared->pages;
  auto donor = f.req(2048,17);
  donor.external = true;
  f.prefill(0,donor);
  const auto map = pages[0].map;
  auto req = f.req(2059,1);
  f.t[1] = f.grant(2,demand_for(req,65536));
  CHECK(pages.shared_pages() == 8 && pages[1].reserved == 25);
  const auto before = pages[1].map;
  f.b->start_round(f.t[1],req);
  CHECK(f.finish(1).cached_tokens == 2048);
  req.prompt_ids.resize(6390,47);
  f.b->start_round(f.t[1],req);
  CHECK(pages[1].reserved == 42 && pages.reserved_physical() == 44);
  CHECK(pages[0].map == map && std::equal(before.begin(),before.end(),pages[1].map.begin()));
  CHECK(f.finish(1).cached_tokens == 2059 && pages.shared_pages() == 8);
  f.b->release(f.t[1]);
  CHECK(!pages.shared_pages() && pages[0].map == map && f.b->slots[0].pos == 2048);
}

void live_cow(bool donor_first) {
  // R0 = R1 = 10, H = 8. Any double charging forces physical growth.
  Owner f(true, true, 12);
  auto& kv = f.e.kv_;
  auto& pages = kv.shared->pages;
  auto& a = f.b->slots[0];
  auto& b = f.b->slots[1];
  const bool d2d = donor_first;
  f.e.cfg_.use_spec = d2d;
  auto donor = f.req(d2d ? 2053 : 2303, d2d ? 17 : 12);
  donor.external = true;
  f.prefill(0, donor);
  CHECK(a.immutable_pos == 2048 && a.checkpoint.valid_windows());
  if (!d2d) {
    // Decode past both wrap thresholds. The newest snapshot includes
    // generated rows, only the earlier prompt anchor is shareable.
    f.step(1);
    f.step(1);
    CHECK(a.pos == 2305 && a.checkpoint.aligned_pos == 2304);
    CHECK(a.immutable_pos == 2048 && a.replay_anchor.aligned_pos == 2048);
  }
  auto& snap = d2d ? a.checkpoint : a.replay_anchor;
  const size_t slide_bytes = 2 * disk_kv::slide_words, draft_bytes = 2 * disk_kv::draft_words;
  // Distinguish physical rings from their snapshots, including K/V and layer order.
  std::memset(a.device.slide_k, 21, slide_bytes);
  std::memset(a.device.slide_v, 22, slide_bytes);
  for (int l = 0; l < 5; ++l) {
    std::memset(a.device.draft_k[l], 30+l, draft_bytes);
    std::memset(a.device.draft_v[l], 40+l, draft_bytes);
  }
  auto req = f.req(2059, d2d ? 18 : 4);
  req.external = true;
  req.prompt_ids[2048] = 45;
  const auto original = pages[0].map;
  const int uploads = sliding_uploads;
  if (d2d) {
    fail_ring_copy = ring_copies + 3;
    CHECK(f.b->admit(2, demand_for(req)).status == AdmitStatus::Wait);
    fail_ring_copy = -1;
    CHECK(!pages.shared_pages() && pages[0].map == original && !pages[1].reserved);
    CHECK(!b.pos && !b.immutable_pos && b.resident.empty() && !b.checkpoint.aligned_pos);
    CHECK(!kv.shared->secondary.slide_k && !kv.shared->bound && a.immutable_pos == 2048);
  }
  const int copies = ring_copies;
  f.t[1] = f.grant(3, demand_for(req));
  CHECK(kv.cap_pages == 12 && pages.reserved() == 20 && pages.reserved_physical() == 12);
  CHECK(pages.shared_pages() == 8 && !pages.available() && pages[0].map == original);
  for (int j = 0; j < 10; ++j) CHECK((pages[0].map[j] == pages[1].map[j]) == (j < 8));
  CHECK(b.pos == 2048 && b.immutable_pos == 2048 && b.resident == snap.prefix_ids);
  CHECK(!b.checkpoint.full && b.checkpoint.valid_windows() && b.checkpoint.slide_k == snap.slide_k);
  CHECK(b.target.end == (d2d ? a.target.end : 2048 + 256));
  CHECK(b.draft.end == (d2d ? a.draft.end : 2048 + (WINP - WIN)));
  CHECK(ring_copies - copies == (d2d ? 12 : 0) && sliding_uploads - uploads == (d2d ? 0 : 2));
  auto check_plane = [&](auto* dst, auto* src, const auto& host, size_t bytes) {
    CHECK(dst != src && !std::memcmp(dst, d2d ? static_cast<const void*>(src) : host.data(), bytes));
  };
  check_plane(b.device.slide_k, a.device.slide_k, snap.slide_k, slide_bytes);
  check_plane(b.device.slide_v, a.device.slide_v, snap.slide_v, slide_bytes);
  for (int l = 0; l < 5; ++l) {
    check_plane(b.device.draft_k[l], a.device.draft_k[l], snap.draft_k[l], draft_bytes);
    check_plane(b.device.draft_v[l], a.device.draft_v[l], snap.draft_v[l], draft_bytes);
  }
  const auto map = pages[1].map;
  for (bool truncate : {false, true}) {
    auto bad = req;
    if (truncate) bad.prompt_ids.resize(2048);
    else bad.prompt_ids[2047]++;
    bool refused = false;
    try { f.b->start_round(f.t[1], std::move(bad)); }
    catch (const std::invalid_argument& ex) {
      refused = std::string_view(ex.what()) == "round prompt diverges inside shared CoW prefix";
    }
    CHECK(refused && !b.fiber && b.pos == 2048 && b.immutable_pos == 2048);
    CHECK(b.resident == snap.prefix_ids && pages[1].map == map && pages.shared_pages() == 8);
  }
  f.prefill(1, req);
  CHECK(b.pos == 2059 && b.resident == req.prompt_ids);
  GenResult result;
  if (donor_first) {
    auto pair = f.step();
    CHECK(pair.kind == StepKind::PairedVerify && pair.completed.size() == 1);
    CHECK(pair.completed.front().ticket.slot == 0 && b.fiber);
    f.b->release(f.t[0]);
    CHECK(!a.immutable_pos && !pages.shared_pages() && pages[1].map == map);
    result = f.finish(1);
    f.b->release(f.t[1]);
  } else {
    result = f.finish(1);
    f.b->release(f.t[1]);
    CHECK(!b.immutable_pos && !pages.shared_pages() && pages[0].map == original);
    CHECK(f.finish(0).out_ids == IDs(donor.max_new, 1));
    f.b->release(f.t[0]);
  }
  CHECK(result.cached_tokens == 2048);
  f.b->drain();
  CHECK(!pages.allocated() && !pages.reserved());

  Fixture solo(true);
  solo.wide();
  solo.e.cfg_.use_spec = d2d;
  sequential_proposal = true;
  // Match the paired adapter's staged picks, then its single raw step.
  int emitted = 0;
  req.on_token = [&](int) {
    if (++emitted == 1) for (int j = 0; j < 16; ++j) solo.picks[j] = j+2;
    if (emitted == 17) solo.picks[0] = 1;
    return true;
  };
  if (!d2d) req.on_token = {};
  auto expected = solo.e.generate(req);
  CHECK(expected.cached_tokens == 0 && result.out_ids == expected.out_ids);
  CHECK(result.spec_accepted == expected.spec_accepted);
}

void shared_recovery() {
  Owner f(false, true);
  auto& e = f.e;
  auto& pages = e.kv_.shared->pages;
  auto& a = f.b->slots[0];
  auto& b = f.b->slots[1];
  f.embedding.resize(512 * H);
  e.weights_.embed.bf16 = f.embedding.data();
  auto donor = f.req(2048, 2);
  donor.external = true;
  f.prefill(0, donor);
  CHECK(a.immutable_pos == 2048 && a.replay_anchor.aligned_pos == 1792);

  // The second copy of a 300-token period trips the 256-gram detector.
  // Speculative rows beyond the committed end force a real target restore.
  auto req = f.req(2331, 590);
  req.external = true;
  int emitted = 0, rewinds = 0;
  req.on_token = [&](int) {
    if (rewinds) return false;
    ++emitted;
    for (int j = 0; j < 32; ++j) f.picks[j] = (emitted + j) % 300 + 1;
    return true;
  };
  req.on_rewind = [&](size_t keep) {
    CHECK(keep == 300 && emitted == 556);
    CHECK(e.ckpt_.aligned_pos == 2048 && !e.target_writes_.retains(e.pos_, WIN, WINP));
    ++rewinds;
  };
  f.t[1] = f.grant(2, demand_for(req, req.max_new));
  CHECK(pages.shared_pages() == 8 && b.pos == 2048); // longest eligible snapshot
  const auto donor_ids = a.resident;
  const auto donor_map = pages[0].map;
  auto& incoming = e.inactive_.emplace_front();
  incoming.aligned_pos = 2304;
  incoming.prefix_ids.assign(2304, 47);
  incoming.full = std::make_unique<uint8_t[]>(incoming.full_bytes());
  e.kv_.save_sliding_to_host(incoming.slide_k, incoming.slide_v);
  auto blocked = [](auto write) {
    try { write(); }
    catch (const std::logic_error& ex) { CHECK(std::string_view(ex.what()) == "shared KV write"); return; }
    CHECK(false);
  };
  target_writes.clear();
  for (int lane : {0, 1}) {
    e.kv_.bind(lane);
    blocked([&] { e.forward_prompt_slice(req.prompt_ids.data(), {}, 2047, 2); });
    blocked([&] { e.decode1(1, 0); });
    blocked([&] { e.verify16(req.prompt_ids.data(), 2047, f.picks); });
    blocked([&] { e.verify32(req.prompt_ids.data(), 2040, f.picks); });
    blocked([&] { e.transfer_full_prefix(incoming, true); });
    CHECK(!pages[lane].pins && target_writes.empty());
  }
  e.kv_.bind(0);
  const int uploads = sliding_uploads;
  f.prefill(1, req);
  CHECK(e.inactive_.size() == 1 && b.immutable_pos == 2304 && b.replay_anchor.aligned_pos == 2048);
  auto result = f.finish(1);
  CHECK(rewinds == 1 && result.escapes == 1 && result.cached_tokens == 2048);
  CHECK(sliding_uploads == uploads + 2 && pages.shared_pages() == 8);
  CHECK(a.resident == donor_ids && pages[0].map == donor_map);
  int from_floor = 0;
  for (auto [pos, count] : target_writes) {
    CHECK(pos >= 2048 && count > 0);
    if (pos == 2048) ++from_floor;
  }
  CHECK(from_floor == 2); // original prefill and recovery replay
  CHECK(!b.immutable_pos); // token callback stopped the round
  f.b->release(f.t[1]);
  f.b->cancel(f.t[0]);
  CHECK(!a.immutable_pos);
  f.b->release(f.t[0]);
}

void reverse_cow() {
  Owner f(true, true);
  auto& pages = f.e.kv_.shared->pages;
  auto& donor = f.b->slots[1];
  auto& borrower = f.b->slots[0];
  f.t[1] = f.grant(2);
  f.b->release(f.t[0]);
  auto r = f.req(2070, 2);
  r.external = true;
  f.prefill(1, r);
  // Simulate a donor whose draft was reloaded after prefill.
  donor.draft = {donor.pos + WINP};
  CHECK(!donor.draft.retains(2048, WIN, WINP));
  const auto d = demand_for(r);
  pages.pin(1);
  CHECK(!f.b->matching_prefix(donor, d));
  pages.unpin(1);
  r.prompt_ids[0]++;
  CHECK(!f.b->matching_prefix(donor, d));
  r.prompt_ids[0]--;
  // A target-only host snapshot needs permission to warm a fresh draft.
  donor.checkpoint.draft_k.clear();
  donor.checkpoint.draft_v.clear();
  f.e.cfg_.strict_memory = true;
  CHECK(!f.b->matching_prefix(donor, d));
  f.e.cfg_.strict_memory = false;
  f.t[0] = f.grant(3, d);
  CHECK(!f.t[0].slot && pages.shared_pages() == 8 && borrower.target.end == donor.target.end);
  CHECK(borrower.draft.end == 2048 + WINP);
  f.prefill(0, r);
  CHECK(f.finish(0).cached_tokens == 2048);
  f.b->release(f.t[0]);
  CHECK(!pages.shared_pages() && f.finish(1).out_ids == IDs(2,1));
  f.b->release(f.t[1]);
}

void paired_write_guard(int lane) {
  Owner f(true, true);
  auto r = f.req(261, 17);
  r.external = true;
  f.prefill(0, r);
  f.t[1] = f.grant(2, demand_for(r));
  f.prefill(1, r);
  CHECK(f.e.kv_.shared->pages.shared_pages() == 1);
  // Corrupt one prepared descriptor. Neither half may reach the adapter.
  {
    OwnerFiber owner;
    for (auto& s : f.b->slots) {
      f.b->resume(s, owner);
      CHECK(s.phase == Phase::Proposal);
      f.b->resume(s, owner);
      CHECK(s.phase == Phase::Verify && s.width == 16);
    }
  }
  f.b->slots[lane].position.pos = 255;
  const int before = oracle.pairs;
  auto failed = f.step(3, true);
  CHECK(oracle.pairs == before && failed.completed.size() == 2);
  for (const auto& c : failed.completed) {
    CHECK(c.failure && !f.b->slots[c.ticket.slot].immutable_pos);
    try { std::rethrow_exception(c.failure); }
    catch (const std::logic_error& ex) { CHECK(std::string_view(ex.what()) == "shared KV write"); }
  }
}
}
int main() {
  try {
    all_commits();
    vision_offload();
    vision_draft_protection();
    std::puts("PASS vision DFlash retention on direct and scheduled admission, solo pressure and watchdog");
    hot_turns(false);
    hot_turns(true);
    std::puts("PASS solo and paired-to-solo: cached 313, 0 graph recaptures, 0 RAM restores (drained control: 256, 3, 1)");
    mixed_rng();
    greedy_pair();
    lifecycle();
    pressure_and_pins();
    launch_recovery();
    clean_pressure_retry();
    extension_refusal();
    clean_client_stops();
    concurrent_client_stops();
    cancelled_after_reload_rewind();
    unsafe_client_stops();
    std::puts("PASS clean client cancellation, immediate hot retry, shared and secondary archive isolation");
    destructive_stops();
    std::puts("PASS pre-launch trim, shed and bounded retry, zero-launch refusal, cached 512, extension denial, partial growth, write fault and cancellation");
    admission_faults();
    post_grow_pressure();
    std::puts("PASS solo post-grow admission and extension, persistent pressure rollback, strict and paired guards");
    reload_backoff();
    std::puts("PASS trimmed cached reload, 10/30/60/60 second backoff and stable reset");
    recover_short_context();
    std::puts("PASS short-chat DFlash proposal after archive, hot KV retained, stale LOCAL, NON_LOCAL and partial shrink");
    long_decode();
    std::puts("PASS trimmed and persistent pressure, partial growth rollback, hot retry and 65536-token decode");
    rewind_and_parity();
    grow_cow();
    live_cow(true);
    live_cow(false);
    std::puts("PASS CoW D2D/H2D rings, rollback, exact capacity, divergent retries, both retirement orders and B=1 parity");
    shared_recovery();
    reverse_cow();
    for (int lane : {0,1}) paired_write_guard(lane);
    std::puts("PASS CoW longest snapshot, write protection, cache isolation, wrapped cycle replay and cancellation");
    CHECK(simulated_planes.empty());
    std::puts("PASS 256 paired commits, mixed trees and reached RNG states, fault, pressure, pinned cancellation, fairness, cancellation, rewind, hot reuse, B=1 parity");
  } catch (const std::exception& ex) { std::fprintf(stderr,"FAIL %s\n",ex.what()); return 1; }
}
