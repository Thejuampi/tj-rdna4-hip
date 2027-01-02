// Include once after Engine::DeviceDelta and the GGUF dispatch helpers in engine.cpp.
#pragma once
#include "batch_gpu.h"
#include "draft.h"
#include <utility>

namespace rdna4 {
namespace batch_detail {
struct Graph {
  hipGraphExec_t exec = nullptr;
  Graph() = default;
  Graph(const Graph&) = delete;
  ~Graph() { reset(); }
  void reset() {
    if (exec) (void)hipGraphExecDestroy(std::exchange(exec, nullptr));
  }

  // Capture records launches only. Never warm up against a live prefix.
  template<class F>
  void run(bool enabled, hipStream_t& stream, hipStream_t capture, F body) {
    if (!enabled) return body();
    if (!exec && hipStreamBeginCapture(capture, hipStreamCaptureModeRelaxed) == hipSuccess) {
      hipGraph_t g = nullptr;
      auto saved = std::exchange(stream, capture);
      try {
        body();
      } catch (...) {
        stream = saved;
        (void)hipStreamEndCapture(capture, &g);
        if (g) (void)hipGraphDestroy(g);
        throw;
      }
      stream = saved;
      if (hipStreamEndCapture(capture, &g) == hipSuccess && g) {
        hipGraphExec_t candidate = nullptr;
        if (hipGraphInstantiate(&candidate, g, nullptr, nullptr, 0) == hipSuccess)
          exec = candidate;
      }
      if (g) (void)hipGraphDestroy(g);
    }
    if (exec) CK_HIP(hipGraphLaunch(exec, stream));
    else body(); // A failed capture never submitted the writes.
  }
};

inline bool same(const SlotDeviceView& a, const SlotDeviceView& b) {
  return a.binding_generation == b.binding_generation && a.pages == b.pages &&
         a.slide_k == b.slide_k && a.slide_v == b.slide_v &&
         a.draft_k == b.draft_k && a.draft_v == b.draft_v;
}
inline bool rings(const SlotDeviceView& s) {
  for (int i = 0; i < 5; ++i) if (!s.draft_k[i] || !s.draft_v[i]) return false;
  return true;
}
inline bool target(const SlotDeviceView& s) {
  return s.slide_k && s.slide_v && std::all_of(s.pages.begin(), s.pages.end(), [](auto p){ return p; });
}
inline bool half(int first) { return first == 0 || first == 16; }

// The two anchor uploads and positions occupy the first 2*H+2 floats.
// Use a fixed pinned address for graph replay, independent of h2d_slot_.
inline void* pair_readback(float* staging) {
  static_assert(2 * sizeof(selector::SelectorBatch) <= (32 - 3) * H * sizeof(float));
  return staging + 3*H;
}
} // namespace batch_detail

struct BatchGpu::Cache {
  using Graph = batch_detail::Graph;
  struct Lane {
    SlotDeviceView view{};
    Graph propose, propose_sel, inject[2][16], prefill;
    void reset() {
      propose.reset();
      propose_sel.reset();
      prefill.reset();
      for (auto& group : inject) for (auto& g : group) g.reset();
      view = {};
    }
  };
  Lane lanes[2];
  int next = 0;
  Lane& lane(const SlotDeviceView& slot) {
    for (auto& l : lanes) if (batch_detail::same(l.view, slot)) return l;
    auto& l = lanes[next];
    next ^= 1;
    l.reset();
    l.view = slot;
    return l;
  }

  Graph target[4], pair;
  std::array<SlotDeviceView,2> bound{};
  uint64_t kv_generation = UINT64_MAX;
  const void *arena = nullptr, *features = nullptr, *draft = nullptr, *delta = nullptr;
  int group = -1;
  bool resolved = false;
  void bind(const PairInput& input) {
    if (batch_detail::same(bound[0], input.slots[0]) && batch_detail::same(bound[1], input.slots[1])) return;
    for (auto& g : target) g.reset();
    pair.reset();
    bound = input.slots;
  }
};

BatchGpu::BatchGpu(Engine& e) : eng_(e), cache_(std::make_unique<Cache>()) {}
BatchGpu::~BatchGpu() = default;

// Explicit invalidation is unconditional, including address reuse after a
// release/reload. The next submissions supply the new per-slot generations.
void BatchGpu::invalidate(uint64_t) {
  for (auto& g : cache_->target) g.reset();
  cache_->pair.reset();
  for (auto& l : cache_->lanes) l.reset();
  cache_->bound = {};
  cache_->resolved = false;
}

void BatchGpu::refresh() {
  auto& c = *cache_;
  auto& e = eng_;
  int group = e.draft() ? e.draft()->inject_group_ : -1;
  if (c.kv_generation != e.kv_.generation || c.arena != e.d_arena_ ||
      c.features != e.d_draft_feats_ || c.draft != e.draft() || c.group != group ||
      c.delta != e.delta_.get()) {
    invalidate(e.kv_.generation);
    c.kv_generation = e.kv_.generation;
    c.arena = e.d_arena_;
    c.features = e.d_draft_feats_;
    c.draft = e.draft();
    c.group = group;
    c.delta = e.delta_.get();
  }
  // Resolve the concrete model's entry points without executing a warmup
  // or resolving module symbols inside a stream capture.
  if (!e.cfg_.use_graphs || c.resolved) return;
  auto resolve = [&](const char* prefix, const GgufWeight& w) {
    auto name = std::string(prefix) + ggml_kernel_suffix(w.type);
    e.get_fn(name.c_str());
  };
  if (e.can_verify32()) {
    for (auto name : {"rms_norm", "f32_to_f16_plain", "ver32_kv_q8_0",
                      "batch2_qk_write_slide", "batch2_qk_write_q8", "lc_attn_ver16_q8",
                      "lc_attn_ver16_slide", "tree_attn_ver16_q8", "tree_attn_ver16_slide",
                      "ver16_merge_gate", "ver32_norm_delta", "ver32_norm_split4",
                      "rms_norm_add", "sum_partials", "capture_feat", "raw_pick_blocks",
                      "raw_pick_final"}) e.get_fn(name);
    for (auto& l : e.weights_.layers) {
      for (auto w : {&l.g_q, &l.g_gate, &l.g_o, &l.g_mlp_down}) resolve("ggml_gemm_v32_full_", *w);
      if (l.g_k.type != GGML_TYPE_Q8_0 || l.g_v.type != GGML_TYPE_Q8_0) {
        resolve("ggml_gemm_v32_full_", l.g_k);
        resolve("ggml_gemm_v32_full_", l.g_v);
      }
      resolve("ver32_ffn_gate_", l.g_mlp_gate);
      resolve("ver32_ffn_up_", l.g_mlp_up);
    }
    resolve("ggml_gemm_v32_full_", e.weights_.g_head);
    // load_weight_delta resolves its own module at load time.
  }
  if (e.has_draft()) {
    for (auto name : {"rms_norm", "sum_partials", "f32_to_f16_plain", "draft_gemv_q4_k",
                      "draft_gemm_v16_q4_k", "draft_gemm_pre64_q4_k", "draft_sum_rope",
                      "draft_sum_store", "draft_inject_kv16", "draft_inject_finish",
                      "draft_rms_bf16", "draft_bf16_conv_proj", "draft_bf16_sum13",
                      "draft_conv_half", "draft_sum_conv_add", "draft_out16", "draft_qkv16",
                      "draft_qkv_finish", "draft_att_half", "draft_gate_up16", "draft_head_rms",
                      "draft_head_iq4_xs", "draft_pick_blocks", "draft_pick_final",
                      "draft_bf16_conv_pair", "draft_qkv32_pair", "draft_out32_pair",
                      "draft_gate_up32_pair", "draft_head_iq4_xs_pair", "draft_pick_final_pair"})
      e.get_fn(name);
    if (e.draft()->has_selector() && e.draft()->fast_head(e)) {
      for (auto name : {"draft_selector_hidden", "draft_top16_tiles", "draft_top16_rows"})
        e.get_fn(name);
    }
    if (e.draft()->fc_.format == DraftLinear::NpzQ4) {
      for (auto name : {"gemv_q4_f32", "prep_quant_plain", "gemm_q4_i8_sk128_f32",
                        "gemm_q4_i8_r128_f32", "draft_conv", "add_into", "draft_norm_rope",
                        "draft_store", "draft_att2", "silu_mul"}) e.get_fn(name);
    }
    if (!e.draft()->fast_head(e)) {
      e.get_fn("draft_argmax");
      if (e.weights_.is_gguf) {
        auto& head = e.weights_.g_head;
        resolve(head.type == GGML_TYPE_IQ4_XS || head.rows % 128 == 0 ?
                "ggml_gemm_v16_full_" : "ggml_gemm_v16_sk_", head);
      } else {
        e.get_fn("prep_hadamard_f16");
        e.get_fn(e.weights_.head.f16_s ? "gemm_q4_f16_16_f16" : "gemm_q4_f16_16_f32");
      }
    }
  }
  c.resolved = true;
}

void BatchGpu::submit_pair(const PairInput& input) {
  auto& e = eng_;
  if (!e.can_verify32() || input.tree_mask > 3 || !batch_detail::target(input.slots[0]) ||
      !batch_detail::target(input.slots[1]) || input.slots[0].slide_k == input.slots[1].slide_k ||
      input.slots[0].slide_v == input.slots[1].slide_v)
    throw std::invalid_argument("paired verify requires two independent GGUF slots");
  for (int f = 0; f < FULL_LAYERS; ++f)
    if (input.slots[0].pages[f] == input.slots[1].pages[f])
      throw std::invalid_argument("paired verify requires independent page tables");
  VerifyBatch2Position pos{};
  for (int s = 0; s < 2; ++s) {
    auto& p = pos.lane[s].value;
    p = input.positions[s];
    if (p.pos < 0 || p.pos > e.max_ctx()-16) throw std::out_of_range("verify position");
    for (int i = 0; i < 16; ++i) {
      if (!(input.tree_mask & (1<<s))) p.depth[i] = i;
      else if (p.depth[i] < 0 || p.depth[i] > i) throw std::invalid_argument("invalid tree depth");
      int id = input.ids[16*s+i];
      if (id < 0 || id >= VOCAB) throw std::out_of_range("verify token");
    }
  }
  refresh();
  cache_->bind(input);
  // The Phase 0 layout puts the aligned pick-ID slot at +256. Its first
  // write (raw_pick_final) follows the last position read. Also compatible
  // with a dedicated 512-byte position slot after integration. Stage in
  // the unused tail of the same fenced pinned embedding buffer.
  static_assert(sizeof(pos) == 512 && sizeof(VerifyLanePosition) == 256);
  const int b = e.h2d_slot_ & 1;
  e.h2d_slot_ ^= 1;
  e.wait_h2d(b);
  auto* host = e.h_eraw_[b];
  e.weights_.embed.embed_rows(input.ids.data(), 32, host);
  std::memcpy(host + 32*H, &pos, sizeof(pos));
  CK_HIP(hipMemcpyAsync(e.d_pos_, host + 32*H, sizeof(pos), hipMemcpyHostToDevice, e.stream_));
  CK_HIP(hipMemcpyAsync(e.d_eraw_, host, 32*H*sizeof(float), hipMemcpyHostToDevice, e.stream_));
  e.record_h2d(b);
  cache_->target[input.tree_mask].run(e.cfg_.use_graphs, e.stream_, e.cap_stream_,
                                     [&] { verify_body(input); });
}

void BatchGpu::verify_body(const PairInput& input) {
  auto& e = eng_;
  auto& w = e.weights_;
  constexpr int T = 32;
  static_assert(Q_SPLITS == 4 && KV_SPLITS == 26 && FFN_SPLITS == 2);
  static_assert(gguf_splits(H, Q_DIM) == 4 && gguf_splits(H, INTER) == 4);
  int h = H, mode = 2, group = 16, splits = 32, ring = WINP;
  float eps = RMS_EPS, peps = POST_NORM_EPS, scale = Q_SCALE;
  auto launch = [&](const char* name, int grid, int block, void** args) {
    e.launch_kernel(name, grid, 1, 1, block, args);
  };
  void* embed[] = {&e.d_eraw_, &w.final_norm, &e.d_x_, &h, &eps, &mode};
  launch("rms_norm", T, 256, embed);
  mode = 0;
  auto& first = w.layers[0];
  void* norm[] = {&e.d_x_, &first.input_ln, &e.d_h_, &h, &eps, &mode};
  launch("rms_norm", T, 256, norm);
  e.prepare_gguf_input(e.d_h_, T, H, {&first.g_q, &first.g_k, &first.g_v, &first.g_gate});
  auto* ffn = reinterpret_cast<_Float16*>(e.d_m2_);
  auto* k = e.d_part_ + Q_SPLITS*T*Q_DIM;
  auto* v = k + KV_SPLITS*T*KV_DIM;
  auto* gate = v + KV_SPLITS*T*KV_DIM;
  for (int li = 0; li < LAYERS; ++li) {
    auto& l = w.layers[li];
    e.launch_gguf_splitk(l.g_q, e.d_h_, e.d_part_, T, Q_SPLITS, 2);
    if (l.g_k.type == GGML_TYPE_Q8_0 && l.g_v.type == GGML_TYPE_Q8_0) {
      void* args[] = {&e.d_zh_, &l.g_k.data, &l.g_v.data, &k, &v};
      e.launch_kernel("ver32_kv_q8_0", KV_DIM/64, 1, KV_SPLITS, 256, args);
    } else {
      e.launch_gguf_splitk(l.g_k, e.d_h_, k, T, KV_SPLITS, 3);
      e.launch_gguf_splitk(l.g_v, e.d_h_, v, T, KV_SPLITS, 3);
    }
    e.launch_gguf_splitk(l.g_gate, e.d_h_, gate, T, Q_SPLITS, 2);

    const bool full = is_full_layer(li);
    const int f = full ? full_layer_idx(li) : 0;
    const int offset = full ? 0 : slide_layer_idx(li)*WINP*KV_DIM;
    auto* kb = e.kv_.full_k[f];
    auto* vb = e.kv_.full_v[f];
    auto* ks = e.kv_.full_ks[f];
    auto* vs = e.kv_.full_vs[f];
    int* pages[] = {input.slots[0].pages[f], input.slots[1].pages[f]};
    _Float16* sk[] = {input.slots[0].slide_k + offset, input.slots[1].slide_k + offset};
    _Float16* sv[] = {input.slots[0].slide_v + offset, input.slots[1].slide_v + offset};
    if (full) {
      void* args[] = {&e.d_part_, &e.d_qbuf_, &e.d_gatebuf_, &kb, &vb, &ks, &vs,
                      &pages[0], &pages[1], &e.d_pos_, &scale};
      launch("batch2_qk_write_q8", T*34, HD, args);
    } else {
      void* args[] = {&e.d_part_, &e.d_qbuf_, &e.d_gatebuf_, &sk[0], &sv[0], &sk[1], &sv[1],
                      &w.invf, &e.d_pos_, &ring, &scale};
      launch("batch2_qk_write_slide", T*34, HD, args);
    }
    if (e.delta_) e.apply_weight_delta(li, DELTA_ATTN_GATE, T, e.d_gatebuf_, e.d_h_, nullptr);
    for (int s = 0; s < 2; ++s) {
      auto* q = e.d_qbuf_ + s*16*Q_DIM;
      auto* pos = e.d_pos_ + s*(sizeof(VerifyLanePosition)/sizeof(int));
      bool tree = input.tree_mask & (1<<s);
      if (full) {
        void* args[] = {&q, &kb, &vb, &ks, &vs, &pages[s], &e.d_attn_acc_, &e.d_attn_m_, &e.d_attn_l_, &pos};
        launch(tree ? "tree_attn_ver16_q8" : "lc_attn_ver16_q8", KVH*splits, 512, args);
      } else {
        void* args[] = {&q, &sk[s], &sv[s], &e.d_attn_acc_, &e.d_attn_m_, &e.d_attn_l_, &pos};
        launch(tree ? "tree_attn_ver16_slide" : "lc_attn_ver16_slide", KVH*splits, 512, args);
      }
      auto* g = e.d_gatebuf_ + s*16*Q_DIM;
      auto* out = e.d_zh_ + s*16*Q_DIM;
      void* merge[] = {&e.d_attn_acc_, &e.d_attn_m_, &e.d_attn_l_, &out, &group, &splits, &g};
      launch("ver16_merge_gate", group*HEADS, HD, merge);
    }

    // The original packed input remains live until the residual delta has
    // consumed it. Only the fused norm may replace it with the next input.
    auto project = [&](int branch, const GgufWeight& weight, float* y, float* post,
                       float* pre, _Float16* out) {
      const bool last = branch == DELTA_DOWN && li+1 == LAYERS;
      if (last || (e.delta_ && e.delta_->has_slot(li, branch))) {
        if (e.delta_ && e.delta_->has_slot(li, branch)) {
          e.launch_gguf_splitk(weight, nullptr, e.d_part_, T, 4, 2);
          e.apply_weight_delta_split4(li, branch, T, y, e.d_part_, nullptr, nullptr);
        } else {
          e.run_gguf_linear(weight, nullptr, y, T, true, 2, nullptr, true);
        }
        if (!last) {
          void* args[] = {&e.d_x_, &y, &post, &pre, &out};
          launch("ver32_norm_delta", T, 256, args);
        } else {
          void* args[] = {&e.d_x_, &y, &post, &h, &peps};
          launch("rms_norm_add", T, 256, args);
        }
      } else {
        e.launch_gguf_splitk(weight, nullptr, e.d_part_, T, 4, 2);
        void* args[] = {&e.d_x_, &e.d_part_, &post, &pre, &out};
        launch("ver32_norm_split4", T, 256, args);
      }
    };
    project(DELTA_O, l.g_o, e.d_obuf_, l.post_attn_ln, l.pre_ffn_ln, ffn);
    // GLMDLT01 only targets O, down and attention gate. Neither FFN
    // producer can have a delta, as required by the local split epilogue.
    static_assert(DELTA_SHAPES.size() == 3);
    char name[64];
    std::snprintf(name, sizeof name, "ver32_ffn_gate_%s", ggml_kernel_suffix(l.g_mlp_gate.type));
    void* ag[] = {&ffn, &l.g_mlp_gate.data, &e.d_m1_};
    launch(name, INTER/128, 256, ag);
    std::snprintf(name, sizeof name, "ver32_ffn_up_%s", ggml_kernel_suffix(l.g_mlp_up.type));
    void* au[] = {&ffn, &l.g_mlp_up.data, &e.d_m1_, &e.d_zh_};
    launch(name, INTER/128, 256, au);
    project(DELTA_DOWN, l.g_mlp_down, e.d_downbuf_, l.post_ffn_ln,
            li+1 < LAYERS ? w.layers[li+1].input_ln : nullptr, e.d_zh_);
    if (e.d_draft_feats_ && li%12 == 1) {
      int tap = li/12;
      void* args[] = {&e.d_x_, &e.d_draft_feats_, &tap};
      launch("capture_feat", T*H/256, 256, args);
    }
  }
  e.run_verify_head(T);
}

void BatchGpu::commit_tree(const SlotDeviceView& slot, int base, int first, uint64_t path, int rows) {
  if (!batch_detail::target(slot) || !batch_detail::half(first) || rows < 1 || rows > 16 ||
      base < 0 || base > eng_.max_ctx()-16) throw std::invalid_argument("invalid tree commit");
  int prev = -1;
  for (int i = 0; i < rows; ++i) {
    int row = (path >> (4*i)) & 15;
    if ((!i && row) || row <= prev) throw std::invalid_argument("invalid tree path");
    prev = row;
  }
  VerifyCache cache{};
  cache.slide_k = slot.slide_k;
  cache.slide_v = slot.slide_v;
  cache.features = eng_.d_draft_feats_ ? eng_.d_draft_feats_ + first*5*H : nullptr;
  for (int f = 0; f < FULL_LAYERS; ++f) {
    cache.k[f] = eng_.kv_.full_k[f];
    cache.v[f] = eng_.kv_.full_v[f];
    cache.ks[f] = eng_.kv_.full_ks[f];
    cache.vs[f] = eng_.kv_.full_vs[f];
    cache.pages[f] = slot.pages[f];
  }
  void* args[] = {&cache, &base, &path, &rows};
  eng_.launch_kernel("tree_commit", LAYERS + (cache.features ? 5*H/KV_DIM : 0), 1, 1, KV_DIM, args);
}

void BatchGpu::read_picks(int out[32]) { eng_.read_verify(32, out, nullptr); }

void BatchGpu::read_top128(int first, topk::Batch& out, double temp, double* out_exp_sum) {
  if (!batch_detail::half(first)) throw std::out_of_range("top128 half");
  auto* logits = eng_.d_logits_batch_ + first*VOCAB;
  eng_.read_top128_into(logits, out, temp, out_exp_sum);
}

void BatchGpu::read_logits(int row, float* dst) {
  if (row < 0 || row >= 32 || !dst) throw std::out_of_range("paired logit row");
  CK_HIP(hipMemcpyAsync(dst, eng_.d_logits_batch_ + row*VOCAB, VOCAB*sizeof(float),
                        hipMemcpyDeviceToHost, eng_.stream_));
  CK_HIP(hipStreamSynchronize(eng_.stream_));
}

void BatchGpu::inject(const SlotDeviceView& slot, int pos, int rows, int first) {
  auto& e = eng_;
  auto* d = e.draft();
  if (!rows) return;
  if (!d || !d->ready() || !batch_detail::rings(slot) || !batch_detail::half(first) ||
      rows < 0 || rows > d->maxt_-first || pos < 0 || pos > e.max_ctx()-rows)
    throw std::invalid_argument("invalid draft injection");
  refresh();
  const int b = d->h2d_slot_ & 1;
  d->h2d_slot_ ^= 1;
  CK_HIP(hipEventSynchronize(d->ev_h2d_[b]));
  *d->h_pos_[b] = pos;
  CK_HIP(hipMemcpyAsync(d->d_pos_, d->h_pos_[b], sizeof(int), hipMemcpyHostToDevice, e.stream_));
  CK_HIP(hipEventRecord(d->ev_h2d_[b], e.stream_));
  auto body = [&] { d->run_inject_body(e, rows, &slot, first); };
  if (rows > 16 && rows != d->maxt_) return body();
  auto& lane = cache_->lane(slot);
  auto& graph = rows <= 16 ? lane.inject[first/16][rows-1] : lane.prefill;
  graph.run(e.cfg_.use_graphs, e.stream_, e.cap_stream_, body);
}

void BatchGpu::propose_async(const SlotDeviceView& slot, int anchor, int pos) {
  auto& e = eng_;
  auto* d = e.draft();
  if (!d || !d->ready() || !batch_detail::rings(slot) || pos < 0 || pos > e.max_ctx()-16 ||
      anchor < 0 || anchor >= VOCAB) throw std::invalid_argument("invalid draft proposal");
  refresh();
  auto* host = d->h_proposal_;
  e.weights_.embed.embed_rows(&anchor, 1, host->anchor);
  host->pos = pos;
  CK_HIP(hipMemcpyAsync(d->d_pos_, &host->pos, sizeof(int), hipMemcpyHostToDevice, e.stream_));
  CK_HIP(hipMemcpyAsync(d->d_dx_, host->anchor, H*sizeof(float), hipMemcpyHostToDevice, e.stream_));
  CK_HIP(hipMemcpyAsync(d->d_dx_ + H, d->mask_rows_ + H, 15*H*sizeof(float), hipMemcpyDeviceToDevice, e.stream_));
  cache_->lane(slot).propose.run(e.cfg_.use_graphs, e.stream_, e.cap_stream_,
                                 [&] { d->run_propose_body(e, false, &slot); });
}

void BatchGpu::propose(const SlotDeviceView& slot, int anchor, int pos, int out[15]) {
  auto& e = eng_;
  auto* d = e.draft();
  if (d && d->has_selector() && d->fast_head(e)) {
    selector::SelectorBatch batch{};
    if (propose_selector(slot, anchor, pos, batch)) {
      d->selector_view(&batch).decode_linear(anchor, out);
      return;
    }
  }
  propose_async(slot, anchor, pos);
  auto* host = d->h_proposal_;
  CK_HIP(hipMemcpyAsync(host->picks, e.d_pick_ids_ + 1, sizeof(host->picks), hipMemcpyDeviceToHost, e.stream_));
  CK_HIP(hipStreamSynchronize(e.stream_));
  std::memcpy(out, host->picks, sizeof(host->picks));
}

bool BatchGpu::propose_selector(const SlotDeviceView& slot, int anchor, int pos,
                                 selector::SelectorBatch& out) {
  auto& e = eng_;
  auto* d = e.draft();
  if (!d || !d->has_selector() || !d->fast_head(e) || !d->h_selector_ ||
      !batch_detail::rings(slot) || pos < 0 || pos > e.max_ctx() - 16 ||
      anchor < 0 || anchor >= VOCAB)
    return false;
  refresh();
  auto* host = d->h_proposal_;
  e.weights_.embed.embed_rows(&anchor, 1, host->anchor);
  host->pos = pos;
  CK_HIP(hipMemcpyAsync(d->d_pos_, &host->pos, sizeof(int), hipMemcpyHostToDevice, e.stream_));
  CK_HIP(hipMemcpyAsync(d->d_dx_, host->anchor, H * sizeof(float), hipMemcpyHostToDevice, e.stream_));
  CK_HIP(hipMemcpyAsync(d->d_dx_ + H, d->mask_rows_ + H, size_t(15) * H * sizeof(float),
                        hipMemcpyDeviceToDevice, e.stream_));
  cache_->lane(slot).propose_sel.run(e.cfg_.use_graphs, e.stream_, e.cap_stream_,
                                     [&] { d->run_propose_selector_body(e, &slot); });
  constexpr size_t sel_off = (selector::kPartials * sizeof(topk::Entry) + 15) & ~size_t(15);
  auto* sel_dev = reinterpret_cast<selector::SelectorBatch*>(reinterpret_cast<uint8_t*>(d->d_part_) + sel_off);
  CK_HIP(hipMemcpyAsync(d->h_selector_, sel_dev, sizeof(selector::SelectorBatch),
                        hipMemcpyDeviceToHost, e.stream_));
  CK_HIP(hipStreamSynchronize(e.stream_));
  std::memcpy(&out, d->h_selector_, sizeof(out));
  return true;
}

bool BatchGpu::propose_pair(const PairInput& input, int out[2][15]) {
  auto& e = eng_;
  auto* d = e.draft();
  char mode[16]{};
  size_t size = 0;
  if (getenv_s(&size, mode, sizeof mode, "TJ_DFLASH_PROPOSE_PAIR") ||
      (size && !std::strcmp(mode, "0")) || !d || !d->ready() || !d->fast_head(e) ||
      !e.can_verify32() || d->maxt_ < 32 || !d->d_half_ || !out) return false;
  int anchors[2] = {input.ids[0], input.ids[16]};
  int pos[2] = {input.positions[0].pos, input.positions[1].pos};
  for (int s = 0; s < 2; ++s) {
    if (!batch_detail::rings(input.slots[s]) || anchors[s] < 0 || anchors[s] >= VOCAB ||
        pos[s] < 0 || pos[s] > e.max_ctx()-16) return false;
  }
  for (int i = 0; i < 5; ++i)
    if (input.slots[0].draft_k[i] == input.slots[1].draft_k[i] ||
        input.slots[0].draft_v[i] == input.slots[1].draft_v[i]) return false;
  refresh();
  cache_->bind(input);
  int b = e.h2d_slot_ & 1;
  e.h2d_slot_ ^= 1;
  e.wait_h2d(b);
  auto* host = e.h_eraw_[b];
  e.weights_.embed.embed_rows(anchors, 2, host);
  std::memcpy(host + 2*H, pos, sizeof(pos));
  CK_HIP(hipMemcpyAsync(d->d_pos_, host + 2*H, sizeof(pos), hipMemcpyHostToDevice, e.stream_));
  for (int s = 0; s < 2; ++s) {
    auto* x = e.d_x_ + s*16*H;
    CK_HIP(hipMemcpyAsync(x, host + s*H, H*sizeof(float), hipMemcpyHostToDevice, e.stream_));
    CK_HIP(hipMemcpyAsync(x+H, d->mask_rows_+H, 15*H*sizeof(float), hipMemcpyDeviceToDevice, e.stream_));
  }
  e.record_h2d(b);
  cache_->pair.run(e.cfg_.use_graphs, e.stream_, e.cap_stream_, [&] { proposal_body(input); });
  if (!d->has_selector())
    CK_HIP(hipMemcpyAsync(e.h_pick_ids_, e.d_pick_ids_, 32*sizeof(int), hipMemcpyDeviceToHost, e.stream_));
  CK_HIP(hipStreamSynchronize(e.stream_));
  if (d->has_selector()) {
    selector::SelectorBatch batch[2];
    std::memcpy(batch, batch_detail::pair_readback(e.h_eraw_[0]), sizeof(batch));
    for (int s = 0; s < 2; ++s) d->selector_view(&batch[s]).decode_linear(anchors[s], out[s]);
  } else {
    for (int s = 0; s < 2; ++s) std::memcpy(out[s], e.h_pick_ids_ + s*16 + 1, 15*sizeof(int));
  }
  return true;
}

void BatchGpu::proposal_body(const PairInput& input) {
  auto& e = eng_;
  auto& d = *e.draft();
  // Target scratch is idle for this entire stream interval. No writes to
  // captured features. The original 16-row finish kernels consume one
  // contiguous set of split planes at a time, including across ring wraps.
  constexpr int qkv = 16*(8*Q_DIM + 52*1024), out_plane = 8*16*H;
  static_assert(2*qkv <= 32*VOCAB && 2*out_plane <= 8*16*INTER);
  static_assert(32*1664*13 <= 8*16*INTER && 1664 <= H);
  static_assert(32*(H+INTER) <= 32*5*H && 2*32*H <= 32*5*H);
  auto* parts = e.d_part_;
  auto* logits = e.d_logits_batch_;
  auto* half = d.d_half_;
  auto* dyn = e.d_obuf_;
  float eps = RMS_EPS;
  auto conv_in = [&](float* norm, DraftLinear& proj, float* base) {
    for (int s = 0; s < 2; ++s) {
      auto* x = e.d_x_ + s*16*H;
      auto* u = e.d_h_ + s*16*H;
      auto* tiles = half + s*2*16*H;
      void* args[] = {&x, &norm, &u, &tiles, &eps};
      e.launch_kernel("draft_rms_bf16", 16, 1, 1, 256, args);
    }
    void* conv[] = {&half, &proj.data, &parts};
    e.launch_kernel("draft_bf16_conv_pair", 1664/128, 1, 13, 256, conv);
    int n = 32*1664;
    void* sum[] = {&parts, &dyn, &n};
    e.launch_kernel("draft_bf16_sum13", n/256, 1, 1, 256, sum);
    for (int s = 0; s < 2; ++s) {
      auto* u = e.d_h_ + s*16*H;
      auto* co = dyn + s*16*1664;
      auto* xh = half + s*16*H;
      void* args[] = {&u, &co, &base, &xh};
      e.launch_kernel("draft_conv_half", 16*H/256, 1, 1, 256, args);
    }
  };
  auto conv_out = [&](DraftLinear& proj, _Float16* xh, float* base) {
    unsigned nsb = proj.K/256;
    void* args[] = {&xh, &proj.data, &parts, &nsb};
    e.launch_kernel("draft_out32_pair", H/128, 1, 8, 256, args);
    for (int s = 0; s < 2; ++s) {
      auto* p = parts + s*out_plane;
      auto* co = dyn + s*16*1664;
      auto* x = e.d_x_ + s*16*H;
      void* add[] = {&p, &co, &base, &x};
      e.launch_kernel("draft_sum_conv_add", H/256, 4, 1, 256, add);
    }
  };
  for (int i = 0; i < 5; ++i) {
    auto& l = d.layers_[i];
    conv_in(l.attn_norm, l.attn_conv_proj, l.attn_conv_base);
    void* qkv_args[] = {&half, &l.q.data, &l.k.data, &l.v.data, &logits};
    e.launch_kernel("draft_qkv32_pair", 32*8 + 2*8*26, 1, 1, 256, qkv_args);
    for (int s = 0; s < 2; ++s) {
      auto* p = logits + s*qkv;
      auto* q = e.d_qbuf_ + s*16*Q_DIM;
      auto* k = input.slots[s].draft_k[i];
      auto* v = input.slots[s].draft_v[i];
      auto* pos = d.d_pos_ + s;
      auto* out = half + s*16*Q_DIM;
      void* finish[] = {&p, &l.attn_q_norm, &l.attn_k_norm, &d.invf_, &q, &k, &v, &pos};
      e.launch_kernel("draft_qkv_finish", 48, 16, 1, 128, finish);
      void* att[] = {&q, &k, &v, &out, &pos};
      e.launch_kernel("draft_att_half", 256, 1, 1, 256, att);
    }
    conv_out(l.o, half, l.attn_conv_base);
    conv_in(l.ffn_norm, l.ffn_conv_proj, l.ffn_conv_base);
    auto* act = half + 32*H;
    void* gate_up[] = {&half, &l.gate.data, &l.up.data, &act};
    e.launch_kernel("draft_gate_up32_pair", INTER/128, 1, 1, 256, gate_up);
    conv_out(l.down, act, l.ffn_conv_base);
  }
  for (int s = 0; s < 2; ++s) {
    auto* x = e.d_x_ + s*16*H;
    auto* xh = half + s*16*H;
    void* norm[] = {&x, &d.output_norm_, &xh, &eps};
    e.launch_kernel("draft_head_rms", 15, 1, 1, 256, norm);
  }
  void* head[] = {&half, &e.weights_.g_head.data, &logits};
  e.launch_kernel("draft_head_iq4_xs_pair", (VOCAB+127)/128, 1, 1, 256, head);
  if (d.has_selector()) {
    // Both lanes share tile scratch in stream order. Keep both results
    // past the partials and preserve logits for a subsequent tree read.
    constexpr size_t offset = (selector::kPartials * sizeof(topk::Entry) + 15) & ~size_t(15);
    static_assert(offset + 2*sizeof(selector::SelectorBatch) <= 8*16*INTER*sizeof(float));
    auto* partial = reinterpret_cast<topk::Entry*>(parts);
    auto* batch = reinterpret_cast<selector::SelectorBatch*>(reinterpret_cast<uint8_t*>(parts) + offset);
    for (int s = 0; s < 2; ++s) {
      auto* xh = half + s*16*H;
      auto* hidden = &batch[s].hidden[0][0];
      void* proj[] = {&xh, &d.d_sel_hidden_, &hidden};
      e.launch_kernel("draft_selector_hidden", selector::kRank, 1, 1, 256, proj);
      auto* raw = logits + (s*16 + 1)*VOCAB; // row zero is the anchor
      void* tiles[] = {&raw, &partial};
      e.launch_kernel("draft_top16_tiles", topk::tiles, selector::kRows, 1, topk::threads, tiles);
      auto* top = &batch[s].top[0][0];
      void* rows[] = {&partial, &top};
      e.launch_kernel("draft_top16_rows", 1, selector::kRows, 1, topk::threads, rows);
    }
    CK_HIP(hipMemcpyAsync(batch_detail::pair_readback(e.h_eraw_[0]), batch, 2*sizeof(*batch),
                          hipMemcpyDeviceToHost, e.stream_));
    return;
  }
  for (int s = 0; s < 2; ++s) {
    auto* raw = logits + s*16*VOCAB;
    constexpr int blocks_per_row = (VOCAB+1023)/1024;
    auto* partial = parts + s*15*blocks_per_row*2; // raw_pick::Pick is two words
    void* blocks[] = {&raw, &partial};
    e.launch_kernel("draft_pick_blocks", blocks_per_row, 15, 1, 256, blocks);
  }
  void* final[] = {&parts, &e.d_pick_ids_, &e.d_pick_vals_};
  e.launch_kernel("draft_pick_final_pair", 15, 2, 1, 256, final);
}
} // namespace rdna4
