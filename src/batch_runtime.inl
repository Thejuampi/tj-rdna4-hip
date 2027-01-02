// Included inside namespace rdna4. Windows fibers keep the exact synchronous
// sampler, suffix index, gate, cycle recovery and pending anchor on separate
// stacks. Only the owner resumes them. No GPU worker threads or shared RNG.
// Every suspension is either scratch-free, or consumed inside the same step.
enum class Phase { Prefill, Decode, Proposal, Verify, Raw, Recovery, Walked, Done, Cold };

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
  int cold_pages = 0; // Smaller admitted window, usable only after archiving the outgoing prefix.
  bool exclusive = false, cancelled = false, started = false;
  bool protect_draft = false;
  bool pressure_stop = false, clean_stop = false;
  bool client_stop = false;
  int pos = 0, last_prompt = 0;
  int immutable_pos = 0; // Published prefill boundary, never advanced by decode.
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
  double top_exp_sum[16]{};
  selector::SelectorBatch sel_batch{};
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
  // Lookup and pinned transfers also use Prefill. Only a completed slice
  // or a published decode may return to the cancellation fence.
  [[nodiscard]] bool yield_committed(Phase next) {
    phase = next;
    SwitchToFiber(caller);
    if (cancelled && !client_stop) throw Cancelled{};
    return !client_stop;
  }
  static void WINAPI run(void* arg) {
    auto& s = *static_cast<SequenceState*>(arg);
    try {
      if (!s.cancelled && !s.pressure_stop) {
        s.started = true;
        s.result = s.e.generate_impl<true>(s.request, &s);
      }
    } catch (Cancelled&) {
      // Stack unwinding invalidates partial writes through InvalidateOnError.
      s.client_stop = false;
    } catch (...) {
      s.failure = std::current_exception();
    }
    if (s.cancelled || s.failure || (!s.pressure_stop && s.result.out_ids.empty())) s.immutable_pos = 0;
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
#ifndef RDNA4_BATCH_REPLAY
static void wait_pressure_retry() { Sleep(20); }
#endif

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
  std::optional<uint64_t> draft_charge; // Draft path and max_t are fixed for this model epoch.
  enum class ReloadBlock { None, Telemetry, NonLocal, Local };
  ReloadBlock reported_reload_block = ReloadBlock::None;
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
#ifdef RDNA4_BATCH_GPU_AVAILABLE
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
  void shed(const char* reason, const MemStats& m = query_mem_stats()) {
    reported_reload_block = ReloadBlock::None;
    std::fprintf(stderr, "[VRAM-GUARD] shed DFlashDraft reason=%s LOCAL=%.4f/%.4f GiB NON_LOCAL=%.4f/%.4f GiB "
                 "pos=%d,%d pages=%d nonlocal_bytes=%llu\n",
                 reason, m.vram_local_usage / kGiB, m.vram_local_budget / kGiB,
                 m.vram_nonlocal_usage / kGiB, m.vram_nonlocal_budget / kGiB,
                 slots[0].pos, slots[1].pos, kv.cap_pages,
                 static_cast<unsigned long long>(m.vram_nonlocal_usage));
    invalidate();
    kv.free_secondary(true);
    e.shed_draft();
    for (auto& s : slots) {
      s.draft_on = false;
      s.draft = {s.pos + WINP};
      // Host snapshots remain valid for a reload of this model epoch.
    }
    refresh();
  }
  bool launch_resident(const SequenceState& s, bool pair) {
    auto m = query_mem_stats();
    if (batch_resident(m, pair)) return true;
    if (!live(1) && kv.shared && kv.shared->secondary.slide_k) {
      CK_HIP(hipStreamSynchronize(e.stream_));
      drop_secondary();
    }
    m = trim_and_query_vram(e.stream_);
    if (batch_resident(m, pair)) return true;
    if (e.can_shed_draft(s.protect_draft)) {
      shed("pressure before launch", m);
      m = trim_and_query_vram(e.stream_);
      if (batch_resident(m, pair)) return true;
    }
    wait_pressure_retry();
    m = trim_and_query_vram(e.stream_);
    if (batch_resident(m, pair)) return true;
    std::fprintf(stderr, "[VRAM-GUARD] stop reason=%s slot=%d phase=%d pos=%d pair=%d draft=%d "
                 "local=%.3f/%.3fGiB nonlocal=%.3f/%.3fGiB cap=%llu dxgi=%d luid=%d retries=%d\n",
                 "WDDM pressure stops launch", s.lane, int(s.phase), s.pos, pair, bool(e.draft_),
                 m.vram_local_usage / kGiB, m.vram_local_budget / kGiB,
                 m.vram_nonlocal_usage / kGiB, m.vram_nonlocal_budget / kGiB,
                 static_cast<unsigned long long>(kMaxNonLocalVramBytes), m.dxgi_ok, m.hip_luid_matched, 1);
    return false;
  }
  bool resident_after_trim(bool pair, bool protect_draft, const char* reason) {
    if (batch_resident(trim_and_query_vram(e.stream_), pair)) return true;
    if (pair || !e.can_shed_draft(protect_draft)) return false;
    shed(reason);
    return batch_resident(trim_and_query_vram(e.stream_), pair);
  }
  // Solo owner, fenced, with the complete hot prefix and lookahead mapped.
  // Keep physical IDs stable. A fragmented map can limit the reclaimable tail.
  void reclaim_for_reload(MemStats& m, uint64_t charge) {
    if (!batch_resident(m, false, kBatchRuntimeAllowance)) return;
    if (kv.shared->secondary.slide_k) {
      drop_secondary();
      m = query_mem_stats();
      if (batch_resident(m, false, charge)) return;
    }
    const auto& pages = kv.shared->pages;
    if (pages[0].pins || pages[1].reserved || pages[1].pins) return;
    int keep = std::max(1, pages[0].reserved);
    for (int p : pages[0].map) keep = std::max(keep, p + 1);
    const auto& planes = kv.shared->plane_pages;
    const int largest = *std::max_element(planes.begin(), planes.end());
    if (largest <= keep) return;
    // Even a fully reclaimed tail must plausibly cover the deficit. This
    // optimistic bound is NEVER used for admission. The copy needs one new
    // plane at a time, while the old one is still resident.
    auto projected = m;
    const uint64_t saving = uint64_t(largest - keep) * KVPool::bytes_per_page_all();
    projected.vram_local_usage -= std::min(saving, projected.vram_local_usage);
    const uint64_t peak = uint64_t(keep) * PAGE_TOKENS * KV_DIM + 8192 + kBatchRuntimeAllowance;
    if (!batch_resident(projected, false, charge) || !batch_resident(m, false, peak)) return;
    invalidate();
    bool complete;
    try { complete = kv.shrink_physical(keep); }
    catch (...) { refresh(); trim_default_pool(); throw; }
    refresh();
    m = trim_and_query_vram(e.stream_);
    std::fprintf(stderr, "[VRAM-GUARD] KV reclaim for DFlash pages=%d->%d complete=%d LOCAL=%.4f/%.4f GiB NON_LOCAL=%.4f GiB\n",
                 largest, keep, complete, m.vram_local_usage / kGiB, m.vram_local_budget / kGiB,
                 m.vram_nonlocal_usage / kGiB);
  }
  void reload_at_boundary() {
    if (live(1) || e.cfg_.strict_memory || e.draft_ || e.cfg_.draft_path.empty() ||
        now_ms() < e.draft_reload_after_ms_) return;
    auto m = trim_and_query_vram(e.stream_);
    try {
      if (!draft_charge) draft_charge = estimate_draft_vram_bytes(e.cfg_.draft_path, e.cfg_.max_t);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[VRAM-GUARD] draft estimate failed: %s\n", ex.what());
      e.defer_draft_reload();
      return;
    }
    if (*draft_charge > UINT64_MAX - kBatchRuntimeAllowance) return;
    const auto charge = *draft_charge + kBatchRuntimeAllowance;
    if (!batch_resident(m, false, charge)) reclaim_for_reload(m, charge);
    if (!batch_resident(m, false, charge)) {
      const auto limit = std::min(m.vram_nonlocal_budget, kMaxNonLocalVramBytes);
      const auto block = !m.dxgi_ok || !m.hip_luid_matched ? ReloadBlock::Telemetry :
                         m.vram_nonlocal_usage > limit ? ReloadBlock::NonLocal : ReloadBlock::Local;
      if (reported_reload_block != block) {
        const char* reason = block == ReloadBlock::Telemetry ? "telemetry" :
                             block == ReloadBlock::NonLocal ? "NON_LOCAL" : "LOCAL";
        std::fprintf(stderr, "[VRAM-GUARD] DFlash reload deferred reason=%s pages=%d "
                     "LOCAL=%.4f/%.4f GiB need=%.4f GiB NON_LOCAL=%llu/%llu bytes\n",
                     reason, kv.cap_pages, m.vram_local_usage / kGiB, m.vram_local_budget / kGiB,
                     charge / kGiB + kVramSafetyReserveBytes / kGiB,
                     static_cast<unsigned long long>(m.vram_nonlocal_usage), static_cast<unsigned long long>(limit));
        reported_reload_block = block;
      }
      return;
    }
    invalidate();
    slots[0].exchange();
    try { e.reload_admitted_draft(); }
    catch (...) {
      slots[0].exchange();
      shed("draft reload failed");
      return;
    }
    slots[0].exchange();
    if (!e.draft_) return;
    ++kv.generation;
    for (auto& s : slots) s.draft = {s.pos + WINP};
    if (!batch_resident(query_mem_stats(), false) && !batch_resident(trim_and_query_vram(e.stream_), false))
      shed("pressure after draft reload");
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
    s.immutable_pos = 0;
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
    // Only cancel(ticket) requests a transport stop. A bare release, drain
    // or owner-side fault must unwind even at a nominal Decode boundary.
    s.client_stop = s.cancelled && !error && !s.failure && !draining && !s.paired &&
                    s.request.image_spans.empty() && !kv.shared->pages[s.lane].pins;
    s.cancelled = true;
    s.immutable_pos = 0;
    if (s.fiber) resume(s, owner);
    if (error) s.failure = error;
  }

  // Solo primary only, before generation or at a fenced Decode suspension.
  // Attach the refusal after the fiber returns so it isn't a KV write fault.
  void clean_pressure_stop(SequenceState& s, OwnerFiber& owner, StepResult& r,
                           RingWrites prior_draft, std::exception_ptr error) {
    s.pressure_stop = true;
    resume(s, owner);
    if (!s.failure) {
      // Shedding freed the device rings. Reload always resets their validity.
      s.draft = prior_draft;
      s.clean_stop = true;
      s.failure = error;
    }
    complete(s, r);
    r.kind = StepKind::Finished;
  }

  void rollback_admission(SequenceState& s, int previous) {
    (void)hipStreamSynchronize(e.stream_);
    kv.bind(0); // A failed host restore can leave the secondary bound.
    if (kv.shared) {
      // Only a cold, empty destination can enter copy_prefix. All other
      // mutations append to the map, so even a partial upload preserves
      // every old physical ID and the original live windows.
      auto& pages = kv.shared->pages;
      if (previous) {
        pages.trim(s.lane, previous);
      } else {
        s.pressure_stop = s.clean_stop = false;
        s.resident.clear();
        s.spans.clear();
        s.checkpoint = {}; s.replay_anchor = {};
        s.target = s.draft = {};
        s.pos = s.last_prompt = s.immutable_pos = 0;
        pages.retire(s.lane);
        if (s.lane) drop_secondary();
      }
      refresh();
    }
    trim_default_pool();
  }

  // Owner only, before entering a new round or resuming Decode. A proposal,
  // verify (including both lanes), raw step or recovery can now run to its
  // next Decode boundary without moving any bindings under a running fiber.
  // False means a planning refusal before any growth or mapping. Exceptions
  // (including partial growth and upload failures) are never clean stops.
  bool ensure_window(SequenceState& s, int at) {
    auto& pages = kv.shared->pages;
    const int i = s.lane;
    const int need = std::min(e.cfg_.max_ctx, at + 32);
    if (int64_t(pages[i].map.size()) * PAGE_TOKENS >= need) return true;
    if (at >= s.horizon || pages[i].pins) throw std::logic_error("invalid KV extension");
    const bool pair = live(1-i);
    const auto& peer = slots[1-i];
    BatchBudget budget{e.cfg_.max_ctx, kv.cap_pages, pair ? pages[1-i].reserved : 0,
                       uint64_t(peer.horizon), peer.exclusive, false, e.has_draft()};
    budget.shared_pages = pages[i].shared;
    const TurnDemand remaining{uint32_t(at), uint32_t(s.horizon - at)};
    auto plan = plan_turn(trim_and_query_vram(e.stream_), budget, remaining);
    if (plan.status != AdmitStatus::Granted && !live(1) && kv.shared->secondary.slide_k) {
      drop_secondary();
      plan = plan_turn(query_mem_stats(), budget, remaining);
    }
    if (plan.status != AdmitStatus::Granted && e.can_shed_draft(s.protect_draft)) {
      shed("KV extension plan");
      budget.draft = false;
      plan = plan_turn(query_mem_stats(), budget, remaining);
    }
    if (plan.status != AdmitStatus::Granted) return false;
    if (plan.target > kv.cap_pages) {
      invalidate();
      try { kv.grow_physical(plan.target); }
      catch (...) { refresh(); trim_default_pool(); throw; }
      refresh();
      if (!resident_after_trim(pair, s.protect_draft, "pressure after KV extension"))
        throw std::runtime_error("pressure after KV extension");
    }
    if (!pages.reserve(i, plan.pages)) throw std::logic_error("KV extension unavailable");
    pages.map(i, plan.pages);
    kv.upload_map(i);
    return true;
  }

  const PrefixSnapshot* matching_prefix(const SequenceState& peer, const TurnDemand& d) const {
    if (d.exclusive || !d.prompt_data || d.prompt_len <= size_t(PAGE_TOKENS) || !kv.shared ||
        peer.phase == Phase::Prefill || peer.phase == Phase::Recovery || peer.phase == Phase::Done ||
        peer.cancelled || peer.failure || !peer.spans.empty()) return nullptr;
    const auto& donor = kv.shared->pages[peer.lane];
    if (donor.pins || donor.retiring) return nullptr;
    const bool allow_warmup = (e.cfg_.context_cache_mib > 0 || e.disk_cache_) &&
                              !e.cfg_.strict_memory && !e.cfg_.cold_prefix_only;
    const PrefixSnapshot* best = nullptr;
    for (auto* snap : {&peer.checkpoint, &peer.replay_anchor}) {
      const int n = snap->aligned_pos;
      if (n <= 0 || n % PAGE_TOKENS || size_t(n) >= d.prompt_len ||
          n > peer.immutable_pos || n > peer.pos || n / PAGE_TOKENS > int(donor.map.size()) ||
          (best && n <= best->aligned_pos) || !snap->valid_windows() || !snap->image_spans.empty() ||
          snap->prefix_ids.size() != size_t(n) ||
          !std::equal(snap->prefix_ids.begin(), snap->prefix_ids.end(), d.prompt_data)) continue;
      if (e.has_draft() && !peer.draft.retains(n, WIN, WINP) &&
          snap->draft_k.empty() && !allow_warmup) continue;
      best = snap;
    }
    return best;
  }

  void copy_prefix(SequenceState& s, const SequenceState& peer, const PrefixSnapshot& snap) {
    const int n = snap.aligned_pos;
    // Only the windows are private. Never clone the optional full-page mirror.
    PrefixSnapshot copy{n, snap.prefix_ids, {}, snap.slide_k, snap.slide_v,
                        snap.draft_k, snap.draft_v, snap.replayable, nullptr};
    const auto& dst = s.device;
    const auto& src = peer.device;
    const bool slide_live = peer.target.retains(n, WIN, WINP) && dst.slide_k && src.slide_k;
    if (slide_live) {
      constexpr size_t bytes = size_t(SLIDE_LAYERS) * WINP * KV_DIM * sizeof(_Float16);
      CK_HIP(hipMemcpyAsync(dst.slide_k, src.slide_k, bytes, hipMemcpyDeviceToDevice, e.stream_));
      CK_HIP(hipMemcpyAsync(dst.slide_v, src.slide_v, bytes, hipMemcpyDeviceToDevice, e.stream_));
      s.target = peer.target;
    } else {
      kv.bind(s.lane);
      kv.restore_sliding_from_host(snap.slide_k, snap.slide_v);
      kv.bind(0);
      s.target = {n + (WINP - WIN)};
    }
    if (e.has_draft()) {
      if (peer.draft.retains(n, WIN, WINP) && dst.draft_k[0] && src.draft_k[0]) {
        constexpr size_t bytes = disk_kv::draft_words * 2;
        for (size_t l = 0; l < disk_kv::draft_layers; ++l) {
          CK_HIP(hipMemcpyAsync(dst.draft_k[l], src.draft_k[l], bytes, hipMemcpyDeviceToDevice, e.stream_));
          CK_HIP(hipMemcpyAsync(dst.draft_v[l], src.draft_v[l], bytes, hipMemcpyDeviceToDevice, e.stream_));
        }
        s.draft = peer.draft;
      } else if (!copy.draft_k.empty()) {
        s.draft_snapshot(copy, true);
        s.draft = {n + (WINP - WIN)};
      } else {
        s.draft = {n + WINP};
      }
    }
    CK_HIP(hipStreamSynchronize(e.stream_));
    s.resident = snap.prefix_ids;
    s.checkpoint = std::move(copy);
    s.pos = s.immutable_pos = n;
#ifndef RDNA4_BATCH_REPLAY
    std::fprintf(stderr, "[COW] slot=%d shared %d tok (%d pages, %.1f MiB saved) from slot=%d (%s)\n",
                 s.lane, n, n / PAGE_TOKENS, snap.full_bytes() / 1048576.0, peer.lane,
                 slide_live ? "D2D" : "H2D");
#endif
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

  void invalidate_for_vision() override {
    if (live(0) || live(1) || draining) throw std::logic_error("Decoder busy");
    std::printf("[VISION] retaining KV pos=%d,%d pages=%d generation=%llu draft=%d\n",
                slots[0].pos, slots[1].pos, kv.cap_pages, (unsigned long long)kv.generation, e.has_draft());
    invalidate();
  }

  Admission admit(uint64_t id, const TurnDemand& d) override {
    RecoverHip recover;
    e.restore_after_vision();
    if (draining) return {AdmitStatus::Rejected, {}, "model draining"};
    for (auto& s : slots) if (live(s.lane) && s.ticket.request_id == id)
      return {AdmitStatus::Rejected, {}, "duplicate active request"};
    if (live(0) && live(1)) return {};
    const int i = live(0) ? 1 : 0;
    auto& s = slots[i];
    auto& peer = slots[1-i];
    const bool pair = live(1-i);
    int previous = kv.shared ? int(kv.shared->pages[i].map.size()) : 0;
    TurnPlan plan;
    try {
      const auto* snap = pair ? matching_prefix(peer, d) : nullptr;
      const int shared_pages = snap ? snap->aligned_pos / PAGE_TOKENS : 0;
      BatchBudget b{e.cfg_.max_ctx, kv.cap_pages, pair ? kv.shared->pages[1-i].reserved : 0,
                    uint64_t(peer.horizon), peer.exclusive, i == 1 && !secondary_warm(), e.has_draft()};
      b.shared_pages = shared_pages;
      plan = plan_turn(query_mem_stats(), b, d);
      if (!plan.pages) return {AdmitStatus::Rejected, {}, "invalid turn demand"};
      if (pair && plan.status == AdmitStatus::RequiresSolo) return {plan.status, {}, {}};
      if (plan.status != AdmitStatus::Granted) {
        if (!pair && kv.shared && kv.shared->secondary.slide_k) {
          CK_HIP(hipStreamSynchronize(e.stream_));
          drop_secondary();
        }
        plan = plan_turn(trim_and_query_vram(e.stream_), b, d);
        if (!pair && plan.status != AdmitStatus::Granted && e.can_shed_draft(d.protect_draft)) {
          shed("KV admission plan");
          b.draft = false;
          plan = plan_turn(query_mem_stats(), b, d);
        }
      }
      if (plan.status != AdmitStatus::Granted)
        return {plan.status, {}, pair ? "" : "insufficient WDDM headroom for turn"};
      if (!kv.shared) kv.shared = std::make_unique<KVPool::Shared>(kv.cap_pages);
      auto& pages = kv.shared->pages;
      CK_HIP(hipStreamSynchronize(e.stream_));
      if (plan.target > kv.cap_pages) {
        invalidate();
        kv.grow_physical(plan.target);
        // Release retired planes before secondary allocation or draft reload.
        trim_default_pool();
      }
      if (i && !secondary_warm()) {
        if (kv.shared->secondary.slide_k) drop_secondary();
        kv.allocate_secondary(e.has_draft());
      }
      if (plan.pages > previous) {
        const bool reserved = shared_pages ? pages.reserve_and_share(i, 1-i, plan.pages, shared_pages)
                                           : pages.reserve(i, plan.pages);
        if (!reserved) throw std::logic_error("KV reservation unavailable");
        pages.map(i, plan.pages);
        kv.upload_map(i);
      }
      // Until generate_impl has archived a cold miss, every old live row
      // must remain addressable. Unused lookahead can be released now.
      const int keep = std::max(plan.pages, (s.pos + PAGE_TOKENS - 1) / PAGE_TOKENS);
      if (!pair && previous > keep && !e.draft_ && !e.cfg_.draft_path.empty() && !e.cfg_.strict_memory) {
        pages.trim(i, keep);
        previous = keep; // Rollback must not re-extend released lookahead.
      }
      if (!pair) reload_at_boundary();
      refresh();
      if (!batch_resident(query_mem_stats(), pair) &&
          !resident_after_trim(pair, d.protect_draft, "pressure after KV allocation"))
        throw std::runtime_error("pressure after KV allocation");
      if (snap) copy_prefix(s, peer, *snap);
      if (previous > keep) pages.trim(i, keep);
      s.cold_pages = !pair && keep > plan.pages && !e.draft_ && !e.cfg_.strict_memory &&
                     !e.cfg_.draft_path.empty() ? plan.pages : 0;
    } catch (const std::exception& ex) {
      rollback_admission(s, previous);
      return {pair ? AdmitStatus::Wait : AdmitStatus::Rejected, {}, ex.what()};
    } catch (...) {
      rollback_admission(s, previous);
      throw;
    }
    s.ticket = {epoch, id, ++serial, uint8_t(i)};
    s.horizon = plan.end;
    s.exclusive = d.exclusive;
    s.protect_draft = d.protect_draft;
    s.cancelled = s.started = s.client_stop = false;
    s.pressure_stop = s.clean_stop = false;
    s.failure = {};
    return {AdmitStatus::Granted, s.ticket, {}};
  }

  void start_round(SlotTicket t, GenRequest req) override {
    if (!valid(t)) throw std::invalid_argument("stale slot ticket");
    auto& s = slots[t.slot];
    if (s.fiber || s.cancelled || s.failure || draining) throw std::logic_error("slot unavailable");
    const size_t shared = kv.shared ? size_t(kv.shared->pages[t.slot].shared) * PAGE_TOKENS : 0;
    if (shared && (req.prompt_ids.size() <= shared || s.resident.size() < shared ||
                   !std::equal(s.resident.begin(), s.resident.begin() + shared, req.prompt_ids.begin())))
      throw std::invalid_argument("round prompt diverges inside shared CoW prefix");
    if ((!req.image_spans.empty() && !s.exclusive) || req.max_new <= 0 ||
        req.prompt_ids.empty() || req.prompt_ids.size() >= size_t(e.cfg_.max_ctx) ||
        std::min<uint64_t>(e.cfg_.max_ctx, req.prompt_ids.size() + uint64_t(req.max_new)) > uint64_t(s.horizon))
      throw std::length_error("round exceeds admitted turn");
    RecoverHip recover;
    s.pressure_stop = s.clean_stop = false;
    // A later round can add an image to an exclusive turn. Never downgrade
    // the protection when a subsequent round carries only feedback.
    s.protect_draft |= !req.image_spans.empty();
    // Inserted feedback can cross a page.
    if (!ensure_window(s, int(req.prompt_ids.size())))
      throw std::runtime_error("insufficient WDDM headroom for KV extension");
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
      const auto prior_draft = chosen.draft;
      if (!launch_resident(chosen, pair)) {
        std::runtime_error error("WDDM pressure stops launch");
        if (!pair && !i && (!chosen.started || chosen.phase == Phase::Decode)) {
          clean_pressure_stop(chosen, owner, r, prior_draft, std::make_exception_ptr(error));
          return r;
        }
        throw error;
      }
      turn = 1-i;
      if (chosen.phase == Phase::Prefill) {
        decodes = 0;
        r.kind = StepKind::Prefill;
        resume(chosen, owner);
        if (chosen.phase == Phase::Cold) {
          // The outgoing chat is now archived and reset. Reclaim before
          // the first new prefill slice, so it can populate the draft ring.
          chosen.phase = Phase::Prefill;
          if (!pair && !i) {
            kv.shared->pages.trim(0, chosen.cold_pages);
            reload_at_boundary();
            refresh();
          }
          chosen.cold_pages = 0;
        }
      } else {
        decodes = std::min(2, decodes + 1);
        // Prepare both plans before submitting either target. Raw and wide
        // plans stay on their own stack until their next eligible turn.
        const bool together = mask == 3 && !pre0 && !pre1 && gpu && e.can_verify32();
        for (auto& s : slots) if ((together || i == s.lane) && s.phase == Phase::Decode) {
          try {
            if (ensure_window(s, s.pos)) continue;
            std::runtime_error error("insufficient WDDM headroom for KV extension");
            if (pair || s.lane) throw error;
            clean_pressure_stop(s, owner, r, prior_draft, std::make_exception_ptr(error));
            return r;
          } catch (...) {
            // Unwind only this lane and let its peer recheck pressure next step.
            abort(s, owner, std::current_exception());
            complete(s, r);
            r.kind = StepKind::Finished;
            return r;
          }
        }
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
          for (int lane : {0, 1}) e.assert_kv_writable(p.positions[lane].pos, 16, lane);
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
    if (valid(t)) {
      auto& s = slots[t.slot];
      // The transport can also close after a callback ended the round.
      if (!s.cancelled && !s.fiber && !s.failure) s.client_stop = true;
      s.cancelled = true;
      if (!s.clean_stop) s.immutable_pos = 0;
    }
  }
  void release(SlotTicket t) override {
    if (!valid(t)) throw std::invalid_argument("stale slot release");
    RecoverHip recover;
    auto& s = slots[t.slot];
    if (s.fiber) { OwnerFiber owner; abort(s, owner); }
    try { CK_HIP(hipStreamSynchronize(e.stream_)); }
    catch (...) {
      // Keep the mapping leased until a successful fence. A subsequent
      // drain/release must never archive rows from this failed stream.
      s.failure = std::current_exception();
      s.clean_stop = s.client_stop = false;
      s.immutable_pos = 0;
      s.checkpoint = {}; s.replay_anchor = {};
      throw;
    }
    // A lone primary may remain hot. Secondary KV pages always retire on
    // release, while secondary rings & paired graphs stay warm across clean
    // turns and are reclaimed immediately on drain, fault, cancel or VRAM pressure.
    // A refused round or pre-launch cancellation never wrote the hot KV.
    const bool fault = s.failure && !s.clean_stop;
    const bool discard = fault || (s.started && s.cancelled && !s.clean_stop && !s.client_stop);
    if (t.slot || live(1) || draining || discard || kv.shared->pages[t.slot].shared) {
      if (discard) {
        s.checkpoint = {}; s.replay_anchor = {};
      }
      // With a peer, detach only validated snapshots while the full pages
      // are still mapped. Never keep a secondary or shared mapping hot.
      archive(s);
      kv.shared->pages.retire(t.slot);
      if (t.slot && (draining || s.cancelled || s.failure)) drop_secondary();
    }
    s.ticket = {};
    s.pressure_stop = s.clean_stop = false;
    s.horizon = 0;
    s.exclusive = false;
    s.protect_draft = false;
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
