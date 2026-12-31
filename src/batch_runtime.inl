// Included inside namespace rdna4. Windows fibers keep the exact synchronous
// sampler, suffix index, gate, cycle recovery and pending anchor on separate
// stacks. Only the owner resumes them. No GPU worker threads or shared RNG.
// Every suspension is either scratch-free, or consumed inside the same step.
enum class Phase { Prefill, Decode, Proposal, Verify, Raw, Recovery, Walked, Done };

struct RoundDecode {
  Sampler sampler;
  std::unique_ptr<Sampler> escape_sampler;
  SuffixDraft suffix;
  SpeculationGate gate;
  int pending_anchor = 0;
  int escape_steps = 0;
  size_t route_tokens = 0, indexed = 0;
  RoundDecode(const SamplerParams& params, int prompt) : sampler(params), gate(prompt) {}
};

struct SequenceState {
  Engine& e;
  const int lane;
  SlotTicket ticket{};
  int horizon = 0;
  bool exclusive = false, cancelled = false;
  int pos = 0, last_prompt = 0;
  std::vector<int> resident;
  std::vector<ImageSpan> spans;
  RingWrites target, draft;
  PrefixSnapshot checkpoint, replay_anchor;
  SlotDeviceView device{};
  GenRequest request;
  std::shared_ptr<DiskKVCache::Lookup> lookup;
  GenResult result;
  SpeculationStats stats;
  std::optional<RoundDecode> decode;
  std::exception_ptr failure;
  void* fiber = nullptr;
  void* caller = nullptr;
  Phase phase = Phase::Done;
  int width = 0;
  bool tree = false, paired = false, proposed = false;
  int ids[32]{}, picks[16]{}, proposal[15]{};
  VerifyPosition position{};
  topk::Batch top{};
  BatchGpu* gpu = nullptr;
  bool draft_on = false;
  // Graphs bind slot-local addresses. Swap the complete cache on entry.
  struct Graphs {
    uint64_t epoch = UINT64_MAX;
    hipGraphExec_t dec{}, ver{}, tree{}, wide{}, pre{};
  } graphs;

  SequenceState(Engine& engine, int index) : e(engine), lane(index) {}
  void exchange() {
    using std::swap;
    swap(pos, e.pos_);
    swap(last_prompt, e.last_prompt_);
    swap(resident, e.resident_ids_);
    swap(spans, e.resident_spans_);
    swap(target, e.target_writes_);
    swap(draft, e.draft_writes_);
    swap(checkpoint, e.ckpt_);
    swap(replay_anchor, e.replay_anchor_);
    swap(graphs.epoch, e.graph_kv_gen_);
    swap(graphs.dec, e.graph_dec1_);
    swap(graphs.ver, e.graph_ver16_);
    swap(graphs.tree, e.graph_ver16_tree_);
    swap(graphs.wide, e.graph_ver32_);
    swap(graphs.pre, e.graph_pre256_);
  }
  struct Cancelled {};
  void yield(Phase next) {
    phase = next;
    SwitchToFiber(caller);
    if (cancelled) throw Cancelled{};
  }
  static void WINAPI run(void* arg) {
    auto& s = *static_cast<SequenceState*>(arg);
    try {
      if (!s.cancelled) s.result = s.e.generate_impl<true>(s.request, &s);
    } catch (Cancelled&) {
      // Stack unwinding invalidates partial writes through InvalidateOnError.
    } catch (...) {
      s.failure = std::current_exception();
    }
    s.draft_on = false;
    s.decode.reset();
    s.phase = Phase::Done;
    SwitchToFiber(s.caller);
  }
  void inject(int base, int rows, int offset = 0) {
    if (gpu) gpu->inject(device, base, rows, offset + (paired ? lane * 16 : 0));
    else e.draft_->inject(e, base, rows, offset);
  }
  void draft_snapshot(PrefixSnapshot& s, bool restore) {
    if (!lane) {
      if (restore) e.draft_->restore_kv_from_host(s.draft_k, s.draft_v);
      else e.draft_->save_kv_to_host(s.draft_k, s.draft_v);
      return;
    }
    auto copy = [&](auto& host, const auto& rings) {
      if (!restore) host.resize(rings.size());
      for (size_t i = 0; i < rings.size(); ++i) {
        constexpr size_t bytes = disk_kv::draft_words * 2;
        if (restore) CK_HIP(hipMemcpy(rings[i], host[i].data(), bytes, hipMemcpyHostToDevice));
        else {
          host[i].resize(disk_kv::draft_words);
          CK_HIP(hipMemcpy(host[i].data(), rings[i], bytes, hipMemcpyDeviceToHost));
        }
      }
    };
    copy(s.draft_k, device.draft_k);
    copy(s.draft_v, device.draft_v);
  }
};

void Engine::yield_transfer() { running_->yield(Phase::Prefill); }

#if defined(RDNA4_HAS_MEMORY_ADMISSION) || defined(RDNA4_BATCH_REPLAY)
// A step may be called from either a normal thread or an existing owner fiber.
// Convert back before returning control. Never delete a suspended C++ stack
// until it has resumed to unwind its automatic objects.
struct OwnerFiber {
  bool converted = !IsThreadAFiber();
  void* handle = converted ? ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH) : GetCurrentFiber();
  OwnerFiber() { if (!handle) throw std::runtime_error("cannot enter batch owner fiber"); }
  ~OwnerFiber() { if (converted) ConvertFiberToThread(); }
};

class EngineBatchBackend final : public BatchBackend {
  Engine& e;
  KVPool& kv;
  SequenceState slots[2];
  uint64_t epoch, serial = 0;
  int turn = 0, decodes = 0;
  bool draining = false;
  static inline std::atomic<uint64_t> epochs{0};
#ifdef RDNA4_BATCH_GPU_AVAILABLE
  BatchGpu adapter;
#endif
  BatchGpu* gpu = nullptr;
  bool live(int i) const { return slots[i].ticket.incarnation != 0; }
  bool valid(SlotTicket t) const {
    return t.slot < 2 && live(t.slot) && t.model_epoch == epoch &&
           t.incarnation == slots[t.slot].ticket.incarnation && t.request_id == slots[t.slot].ticket.request_id;
  }
  void refresh() {
    for (auto& s : slots) s.device = kv.view(s.lane);
#if defined(RDNA4_BATCH_GPU_AVAILABLE) && !defined(RDNA4_BATCH_REPLAY)
    if (e.draft_) e.draft_->bind_primary(slots[0].device);
#endif
  }
  void destroy_slot_graphs(SequenceState& s) {
    s.exchange();
    e.destroy_graphs();
    s.exchange();
  }
  void drop_secondary() {
    if (!kv.shared || !kv.shared->secondary.slide_k) return;
    destroy_slot_graphs(slots[1]);
    if (gpu) gpu->invalidate(kv.generation);
    kv.free_secondary();
    refresh();
    trim_default_pool();
  }
  bool secondary_warm() const {
    return kv.shared && kv.shared->secondary.slide_k &&
           (!e.has_draft() || kv.shared->secondary.draft_k[0]);
  }
  void invalidate() {
    CK_HIP(hipStreamSynchronize(e.stream_));
    for (auto& s : slots) destroy_slot_graphs(s);
    if (gpu) gpu->invalidate(kv.generation + 1);
  }
  void shed() {
    invalidate();
    kv.free_secondary(true);
    e.shed_draft();
    for (auto& s : slots) {
      s.draft_on = false;
      s.draft = {s.pos + WIN + 16};
      for (auto* snap : {&s.checkpoint, &s.replay_anchor}) {
        snap->draft_k.clear();
        snap->draft_v.clear();
      }
    }
    refresh();
  }
  void reload_at_boundary() {
    if (e.cfg_.strict_memory || e.draft_ || e.cfg_.draft_path.empty() ||
        now_ms() < e.draft_reload_after_ms_) return;
    const auto m = query_mem_stats();
    if (!draft_fits(m) || !batch_resident(m, false, kBatchRuntimeAllowance)) return;
    try {
      const auto charge = estimate_draft_vram_bytes(e.cfg_.draft_path, e.cfg_.max_t);
      if (charge > UINT64_MAX - kBatchRuntimeAllowance ||
          !batch_resident(m, false, charge + kBatchRuntimeAllowance)) return;
    } catch (const std::exception&) { return; } // Optional reload only.
    invalidate();
    slots[0].exchange();
    try { e.maybe_reload_draft(); }
    catch (...) {
      slots[0].exchange();
      shed();
      return;
    }
    slots[0].exchange();
    if (!e.draft_) return;
    ++kv.generation;
    for (auto& s : slots) s.draft = {s.pos + WIN + 16};
    if (!batch_resident(query_mem_stats(), false)) shed();
  }
  void resume(SequenceState& s, OwnerFiber& owner) {
    s.caller = owner.handle;
    kv.bind(s.lane);
    s.exchange();
    e.running_ = &s;
    SwitchToFiber(s.fiber);
    e.running_ = nullptr;
    s.exchange();
    kv.bind(0);
    if (s.phase == Phase::Done) {
      DeleteFiber(s.fiber);
      s.fiber = nullptr;
      s.request = {};
      s.lookup.reset();
    }
  }
  void archive(SequenceState& s) {
    kv.bind(s.lane);
    s.exchange();
    try { e.archive_prefix(); }
    catch (...) { s.exchange(); kv.bind(0); throw; }
    e.reset();
    e.forget_live_checkpoint();
    s.exchange();
    kv.bind(0);
  }
  PairInput input() const {
    PairInput p;
    for (const auto& s : slots) {
      std::copy_n(s.ids, 16, p.ids.begin() + 16 * s.lane);
      p.positions[s.lane] = s.position;
      p.slots[s.lane] = s.device;
      if (s.tree) p.tree_mask |= 1 << s.lane;
    }
    return p;
  }
  void complete(SequenceState& s, StepResult& r) {
    r.advanced_mask |= 1 << s.lane;
    if (!s.fiber) r.completed.push_back({s.ticket, std::move(s.result), s.failure});
  }
  void abort(SequenceState& s, OwnerFiber& owner, std::exception_ptr error = {}) {
    s.cancelled = true;
    if (s.fiber) resume(s, owner);
    if (error) s.failure = error;
  }

public:
  explicit EngineBatchBackend(Engine& engine)
      : e(engine), kv(e.kv_), slots{{engine, 0}, {engine, 1}}, epoch(++epochs)
#ifdef RDNA4_BATCH_GPU_AVAILABLE
      , adapter(engine)
#endif
  {
#ifdef RDNA4_BATCH_GPU_AVAILABLE
    gpu = &adapter;
#endif
    for (auto& s : slots) s.gpu = gpu;
    // Take ownership of the primary resident state and its warmed graphs.
    slots[0].exchange();
  }

  Admission admit(uint64_t id, const TurnDemand& d) override {
    RecoverHip recover;
    if (draining) return {AdmitStatus::Rejected, {}, "model draining"};
    for (auto& s : slots) if (live(s.lane) && s.ticket.request_id == id)
      return {AdmitStatus::Rejected, {}, "duplicate active request"};
    if (live(0) && live(1)) return {};
    const int i = live(0) ? 1 : 0;
    auto& s = slots[i];
    auto& peer = slots[1-i];
    const bool pair = live(1-i);
    const bool sec_warm = secondary_warm();
    BatchBudget b{e.cfg_.max_ctx, kv.cap_pages, pair ? kv.shared->pages[1-i].reserved : 0,
                  uint64_t(peer.horizon), peer.exclusive, i == 1 && !sec_warm, e.has_draft()};
    auto plan = plan_turn(query_mem_stats(), b, d);
    if (!plan.pages) return {AdmitStatus::Rejected, {}, "invalid turn demand"};
    if (pair && plan.status == AdmitStatus::RequiresSolo) return {plan.status, {}, {}};
    if (plan.status != AdmitStatus::Granted) {
      if (!pair && kv.shared && kv.shared->secondary.slide_k) {
        CK_HIP(hipStreamSynchronize(e.stream_));
        drop_secondary();
      }
      plan = plan_turn(trim_and_query_vram(e.stream_), b, d);
      if (!pair && plan.status != AdmitStatus::Granted && e.draft_ && !e.cfg_.strict_memory) {
        shed();
        b.draft = false;
        plan = plan_turn(query_mem_stats(), b, d);
      }
    }
    if (plan.status != AdmitStatus::Granted)
      return {plan.status, {}, pair ? "" : "insufficient WDDM headroom for turn"};
    if (!kv.shared) kv.shared = std::make_unique<KVPool::Shared>(kv.cap_pages);
    auto& pages = kv.shared->pages;
    try {
      CK_HIP(hipStreamSynchronize(e.stream_));
      if (pages[i].reserved > plan.pages) {
        // A smaller output budget need not evict an exact resident prefix.
        if (s.pos <= int64_t(plan.pages) * PAGE_TOKENS) pages.trim(i, plan.pages);
        else {
          archive(s);
          pages.retire(i);
        }
      }
      if (plan.target > kv.cap_pages) invalidate();
      kv.grow_physical(plan.target);
      if (i && !secondary_warm()) {
        if (kv.shared->secondary.slide_k) drop_secondary();
        kv.allocate_secondary(e.has_draft());
      }
      if (!pages.reserve(i, plan.pages)) throw std::logic_error("KV reservation unavailable");
      pages.map(i, plan.pages);
      kv.upload_map(i);
      if (!pair) reload_at_boundary();
      refresh();
      if (!batch_resident(query_mem_stats(), pair)) throw std::runtime_error("pressure after KV allocation");
    } catch (const std::exception& ex) {
      s.resident.clear();
      s.spans.clear();
      s.checkpoint = {}; s.replay_anchor = {};
      s.pos = s.last_prompt = 0;
      pages.retire(i);
      if (i) drop_secondary();
      refresh();
      trim_default_pool();
      return {pair ? AdmitStatus::Wait : AdmitStatus::Rejected, {}, ex.what()};
    }
    s.ticket = {epoch, id, ++serial, uint8_t(i)};
    s.horizon = plan.end;
    s.exclusive = d.exclusive;
    s.cancelled = false;
    s.failure = {};
    return {AdmitStatus::Granted, s.ticket, {}};
  }

  void start_round(SlotTicket t, GenRequest req) override {
    if (!valid(t)) throw std::invalid_argument("stale slot ticket");
    auto& s = slots[t.slot];
    if (s.fiber || s.cancelled || s.failure || draining) throw std::logic_error("slot unavailable");
    if ((!req.image_spans.empty() && !s.exclusive) || req.max_new <= 0 ||
        req.prompt_ids.empty() || req.prompt_ids.size() >= size_t(e.cfg_.max_ctx) ||
        std::min<uint64_t>(e.cfg_.max_ctx, req.prompt_ids.size() + uint64_t(req.max_new)) > uint64_t(s.horizon))
      throw std::length_error("round exceeds admitted turn");
    s.request = std::move(req);
    s.result = {};
    s.failure = {};
    s.stats = {};
    s.phase = Phase::Prefill;
    s.paired = s.proposed = false;
    s.fiber = CreateFiberEx(0, 2 << 20, FIBER_FLAG_FLOAT_SWITCH, SequenceState::run, &s);
    if (!s.fiber) throw std::bad_alloc();
  }

  StepResult step(uint8_t eligible) override {
    StepResult r;
    r.completed.reserve(2);
    RecoverHip recover;
    OwnerFiber owner;
    unsigned mask = 0;
    for (auto& s : slots) if (s.fiber) {
      if (s.cancelled) { abort(s, owner); complete(s, r); }
      else mask |= eligible & (1u << s.lane);
    }
    if (!r.completed.empty()) { r.kind = StepKind::Finished; return r; }
    if (!mask) return r;
    try {
      const bool pair = live(0) && live(1);
      if (!batch_resident(query_mem_stats(), pair)) {
        if (!pair && kv.shared && kv.shared->secondary.slide_k) {
          CK_HIP(hipStreamSynchronize(e.stream_));
          drop_secondary();
        }
        if (!batch_resident(trim_and_query_vram(e.stream_), pair) && e.draft_ && !e.cfg_.strict_memory) shed();
        if (!batch_resident(query_mem_stats(), pair)) throw std::runtime_error("WDDM pressure stops launch");
      }
      int i = mask == 3 ? turn : (mask == 1 ? 0 : 1);
      const bool pre0 = slots[0].phase == Phase::Prefill, pre1 = slots[1].phase == Phase::Prefill;
      if (mask == 3 && pre0 != pre1) {
        const int pre = pre0 ? 0 : 1;
        i = decodes >= 2 ? pre : 1-pre;
      }
      // Check only on scheduler events. With no runnable peer the fiber
      // sleeps on the worker completion event instead of spinning.
      if (mask == 3 && slots[i].lookup && !slots[i].lookup->ready.load() &&
          !slots[1-i].lookup) i = 1-i;
      auto& chosen = slots[i];
      turn = 1-i;
      if (chosen.phase == Phase::Prefill) {
        decodes = 0;
        r.kind = StepKind::Prefill;
        resume(chosen, owner);
      } else {
        decodes = std::min(2, decodes + 1);
        // Prepare both plans before submitting either target. Raw and wide
        // plans stay on their own stack until their next eligible turn.
        const bool together = mask == 3 && !pre0 && !pre1 && gpu && e.can_verify32();
        for (auto& s : slots) if ((together || i == s.lane) && s.phase == Phase::Decode)
          resume(s, owner);
        if (together && slots[0].phase == Phase::Proposal && slots[1].phase == Phase::Proposal &&
            e.draft_) {
          int ids[2][15];
          if (gpu->propose_pair(input(), ids)) for (auto& s : slots) {
            std::copy_n(ids[s.lane], 15, s.proposal);
            if (s.tree) gpu->read_top128(s.lane * 16, s.top);
            s.proposed = true;
          }
        }
        for (auto& s : slots) if ((together || i == s.lane) && s.phase == Phase::Proposal)
          resume(s, owner);
        auto narrow = [](auto& s) { return s.phase == Phase::Verify && s.width == 16; };
        if (together && narrow(slots[0]) && narrow(slots[1])) {
          auto p = input();
          gpu->submit_pair(p);
          int picks[32];
          gpu->read_picks(picks);
          for (auto& s : slots) {
            s.target.record(s.pos + 16);
            s.paired = true;
            std::copy_n(picks + 16*s.lane, 16, s.picks);
            resume(s, owner);
          }
          // Both walks finish before injection can reuse logit scratch.
          for (auto& s : slots) {
            if (s.phase == Phase::Walked) resume(s, owner);
            s.paired = false;
            complete(s, r);
          }
          r.kind = StepKind::PairedVerify;
          CK_HIP(hipStreamSynchronize(e.stream_));
          return r;
        }
        auto& other = slots[1-i];
        if (together && !other.fiber) complete(other, r);
        r.kind = chosen.phase == Phase::Recovery ? StepKind::Recovery : StepKind::Decode;
        if (chosen.fiber) resume(chosen, owner);
      }
      CK_HIP(hipStreamSynchronize(e.stream_));
      complete(chosen, r);
    } catch (...) {
      auto error = std::current_exception();
      (void)hipStreamSynchronize(e.stream_);
      r = {StepKind::Finished};
      for (auto& s : slots) if (s.fiber || (mask & (1u << s.lane))) {
        abort(s, owner, error);
        complete(s, r);
      }
    }
    return r;
  }

  SpeculationStats stats_for(int lane) const { return slots[lane].stats; }

  void cancel(SlotTicket t) noexcept override {
    if (valid(t)) slots[t.slot].cancelled = true;
  }
  void release(SlotTicket t) override {
    if (!valid(t)) throw std::invalid_argument("stale slot release");
    RecoverHip recover;
    auto& s = slots[t.slot];
    if (s.fiber) { OwnerFiber owner; abort(s, owner); }
    CK_HIP(hipStreamSynchronize(e.stream_));
    // A lone primary may remain hot. Secondary KV pages always retire on
    // release, while secondary rings & paired graphs stay warm across clean
    // turns and are reclaimed immediately on drain, fault, cancel or VRAM pressure.
    if (t.slot || live(1) || draining || s.cancelled || s.failure) {
      if (s.failure || s.cancelled) {
        s.checkpoint = {}; s.replay_anchor = {};
      }
      archive(s);
      kv.shared->pages.retire(t.slot);
      if (t.slot && (draining || s.cancelled || s.failure)) drop_secondary();
    }
    s.ticket = {};
    s.horizon = 0;
    s.exclusive = false;
  }
  void drain() override {
    if (draining) return;
    draining = true;
    RecoverHip recover;
    // Unwind every stack and release its transfer pins even if a subsequent
    // device fence fails. Never destroy a suspended stack with live locals.
    if (slots[0].fiber || slots[1].fiber) {
      OwnerFiber owner;
      for (auto& s : slots) if (s.fiber) abort(s, owner);
    }
    for (auto& s : slots) if (live(s.lane)) release(s.ticket);
    if (kv.shared && kv.shared->pages[0].reserved) {
      archive(slots[0]);
      kv.shared->pages.retire(0);
    }
    drop_secondary();
    invalidate();
    if (e.disk_cache_) e.disk_cache_->drain_io();
    draining = false;
  }
};

void Engine::init_batch() {
  batch_ = std::make_unique<EngineBatchBackend>(*this);
}

#else
// Standalone single-lane replay translation units omit memory_admission.cpp.
void Engine::init_batch() { throw std::logic_error("batching requires memory admission"); }
#endif
