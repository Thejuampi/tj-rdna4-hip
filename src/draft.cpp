#include "draft.h"
#include "kernels/draft_inject.h"
#include "npz_reader.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <utility>

namespace rdna4 {

namespace {
template<class F>
hipGraphExec_t capture_draft(hipStream_t st, F fn) {
  hipGraph_t g = nullptr;
  hipGraphExec_t exec = nullptr;
  CK_HIP(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
  try {
    fn();
  } catch (...) {
    if (hipStreamEndCapture(st, &g) == hipSuccess && g) (void)hipGraphDestroy(g);
    throw;
  }
  CK_HIP(hipStreamEndCapture(st, &g));
  const auto status = hipGraphInstantiate(&exec, g, nullptr, nullptr, 0);
  (void)hipGraphDestroy(g);
  CK_HIP(status);
  return exec;
}

int inject_group_size() {
  char mode[16]{};
  size_t size = 0;
  if (!getenv_s(&size, mode, sizeof mode, "TJ_DFLASH_GROUPED_INJECT")) {
    if (!std::strcmp(mode, "0")) return 0;
    if (!std::strcmp(mode, "5")) return 5;
    if (!std::strcmp(mode, "10")) return 10;
  }
  return 5;
}

topk::Batch* compact_output(float* part) {
  return reinterpret_cast<topk::Batch*>(reinterpret_cast<topk::Entry*>(part) + topk::partials);
}

selector::SelectorBatch* selector_output(float* part) {
  constexpr size_t offset = (selector::kPartials * sizeof(topk::Entry) + 15) & ~size_t(15);
  return reinterpret_cast<selector::SelectorBatch*>(reinterpret_cast<uint8_t*>(part) + offset);
}

int k_slot(int K) {
  if (K == 4096) return 0;
  if (K == 6656) return 1;
  if (K == 19968) return 2;
  return 3; // 33280
}

void* galloc(size_t bytes, std::vector<void*>& tracked) {
  void* p = nullptr;
  CK_HIP(hipMalloc(&p, std::max<size_t>(bytes, 16)));
  tracked.push_back(p);
  return p;
}

float* upload_arr_f32(const NpzFile& npz, const std::string& key, std::vector<void*>& tracked) {
  NpyArray arr;
  std::string err;
  if (!npz.read_array(key, arr, &err)) {
    std::fprintf(stderr, "draft missing key %s: %s\n", key.c_str(), err.c_str());
    std::exit(1);
  }
  float* d = static_cast<float*>(galloc(arr.data.size(), tracked));
  CK_HIP(hipMemcpy(d, arr.data.data(), arr.data.size(), hipMemcpyHostToDevice));
  return d;
}

DraftLinear upload_q4(const NpzFile& npz, const std::string& key, std::vector<void*>& tracked) {
  NpyArray aq, as;
  std::string err;
  if (!npz.read_array(key + "__q", aq, &err) || !npz.read_array(key + "__s", as, &err)) {
    std::fprintf(stderr, "draft missing q4 %s: %s\n", key.c_str(), err.c_str());
    std::exit(1);
  }
  DraftLinear w;
  w.rows = static_cast<int>(aq.shape[0]);
  w.K = static_cast<int>(aq.shape[1]) * 2;
  w.data = static_cast<uint8_t*>(galloc(aq.data.size() + 16, tracked));
  CK_HIP(hipMemset(w.data, 0, aq.data.size() + 16));
  CK_HIP(hipMemcpy(w.data, aq.data.data(), aq.data.size(), hipMemcpyHostToDevice));
  w.scales = static_cast<float*>(galloc(as.data.size(), tracked));
  CK_HIP(hipMemcpy(w.scales, as.data.data(), as.data.size(), hipMemcpyHostToDevice));
  return w;
}

// Copy the original BF16 bits into the order read by draft_bf16_conv_proj.
// A wave consumes one 16x16 tile, eight adjacent columns per lane.
void pack_conv_proj(const GgufTensor& t, std::vector<uint16_t>& packed) {
  packed.resize(t.nbytes / sizeof(uint16_t));
  const auto* src = reinterpret_cast<const uint16_t*>(t.data);
  uint16_t* dst = packed.data();
  for (int r = 0; r < 1664; r += 16) {
    for (int k = 0; k < H; k += 8) {
      for (int c = 0; c < 16; c++, dst += 8) {
        std::memcpy(dst, src + (r + c) * H + k, 8 * sizeof(uint16_t));
      }
    }
  }
}
} // namespace

DFlashDraft::~DFlashDraft() { free_all(); }

void DFlashDraft::upload_mask(const void* row) {
  std::vector<float> rows(16 * H);
  for (int r = 0; r < 16; r++) std::memcpy(rows.data() + r * H, row, H * sizeof(float));
  mask_rows_ = static_cast<float*>(galloc(rows.size() * sizeof(float), gpu_allocs_));
  CK_HIP(hipMemcpy(mask_rows_, rows.data(), rows.size() * sizeof(float), hipMemcpyHostToDevice));
}

bool DFlashDraft::load_npz(const std::string& path, std::string* err) {
  NpzFile npz;
  if (!npz.open(path, err)) return false;

  fc_ = upload_q4(npz, "fc", gpu_allocs_);
  enc_norm_ = upload_arr_f32(npz, "enc.output_norm", gpu_allocs_);
  output_norm_ = upload_arr_f32(npz, "output_norm", gpu_allocs_);

  {
    NpyArray mr;
    if (!npz.read_array("mask_row", mr, err)) return false;
    upload_mask(mr.data.data());
  }

  for (int i = 0; i < 5; i++) {
    std::string p = "blk." + std::to_string(i) + ".";
    DraftLayer& L = layers_[i];
    L.attn_norm = upload_arr_f32(npz, p + "attn_norm", gpu_allocs_);
    L.ffn_norm = upload_arr_f32(npz, p + "ffn_norm", gpu_allocs_);
    L.attn_q_norm = upload_arr_f32(npz, p + "attn_q_norm", gpu_allocs_);
    L.attn_k_norm = upload_arr_f32(npz, p + "attn_k_norm", gpu_allocs_);
    L.attn_conv_base = upload_arr_f32(npz, p + "attn_conv_base", gpu_allocs_);
    L.ffn_conv_base = upload_arr_f32(npz, p + "ffn_conv_base", gpu_allocs_);
    L.attn_conv_proj = upload_q4(npz, p + "attn_conv_proj", gpu_allocs_);
    L.ffn_conv_proj = upload_q4(npz, p + "ffn_conv_proj", gpu_allocs_);
    L.q = upload_q4(npz, p + "attn_q", gpu_allocs_);
    L.k = upload_q4(npz, p + "attn_k", gpu_allocs_);
    L.v = upload_q4(npz, p + "attn_v", gpu_allocs_);
    L.o = upload_q4(npz, p + "attn_output", gpu_allocs_);
    L.gate = upload_q4(npz, p + "ffn_gate", gpu_allocs_);
    L.up = upload_q4(npz, p + "ffn_up", gpu_allocs_);
    L.down = upload_q4(npz, p + "ffn_down", gpu_allocs_);
  }
  return true;
}

bool DFlashDraft::load_gguf(Engine& eng, const std::string& path, std::string* err) {
  GgufFile file;
  if (!file.open(path, err)) return false;
  auto fail = [&](const std::string& why) {
    if (err) *err = "DFlash GGUF: " + why;
    return false;
  };
  if (maxt_ < 16) return fail("max_t must accommodate a 16-token proposal");
  const auto* arch = file.get_str("general.architecture");
  if (!arch || *arch != "dflash") return fail("expected general.architecture=dflash");
  const std::pair<const char*, uint32_t> expected[] = {
    {"block_count", 5}, {"block_size", 16}, {"embedding_length", H}, {"feed_forward_length", INTER},
    {"attention.head_count", HEADS}, {"attention.head_count_kv", 8}, {"attention.key_length", HD},
    {"attention.value_length", HD}, {"attention.sliding_window", WIN},
    {"conv_kernel_size", 2}, {"conv_group_size", 16},
  };
  for (auto [suffix, value] : expected) {
    std::string key = std::string("dflash.") + suffix;
    uint32_t actual;
    if (!file.get_u32(key, actual) || actual != value) return fail("missing or incompatible " + key);
  }
  float theta, eps;
  if (!file.get_f32("dflash.rope.freq_base", theta) || theta != ROPE_THETA ||
      !file.get_f32("dflash.attention.layer_norm_rms_epsilon", eps) || eps != RMS_EPS)
    return fail("incompatible RoPE base or RMS epsilon");
  uint32_t mask_id;
  if (!file.get_u32("tokenizer.ggml.mask_token_id", mask_id) || mask_id >= VOCAB)
    return fail("missing or invalid tokenizer.ggml.mask_token_id");

  // Validate the complete layout before allocating or queueing any copies.
  // GGML dimensions are innermost first, with optional trailing singleton axes.
  struct Binding {
    const GgufTensor* tensor;
    DraftLinear* linear;
    float** fp32;
  };
  std::vector<Binding> bindings;
  auto bind = [&](const std::string& name, uint32_t type, int k, int rows, int planes,
                  DraftLinear* linear, float** fp32) {
    const auto* t = file.find(name);
    if (!t) return fail("missing " + name);
    const int dims[] = {k, rows, planes, 1};
    bool valid = t->dims.size() <= 4 && t->type == type;
    for (size_t d = 0; d < 4; d++)
      valid &= (d < t->dims.size() ? t->dims[d] : 1) == dims[d];
    if (!valid) return fail("wrong shape or type for " + name + " (expected " +
                            ggml_type_info(type).name + " " + std::to_string(k) + " x " +
                            std::to_string(rows) + " x " + std::to_string(planes) + ")");
    bindings.push_back({t, linear, fp32});
    return true;
  };
  auto linear = [&](DraftLinear& w, const std::string& name, int k, int rows, uint32_t type = GGML_TYPE_Q4_K) {
    return bind(name + ".weight", type, k, rows, 1, &w, nullptr);
  };
  auto norm = [&](float*& w, const std::string& name, int n = H) {
    return bind(name + ".weight", GGML_TYPE_F32, n, 1, 1, nullptr, &w);
  };
  // target_layers [2,14,26,38,50] are hidden-state numbers, i.e. outputs
  // of zero-based teacher blocks [1,13,25,37,49] in CAP_SLOTS order.
  if (!linear(fc_, "fc", 5 * H, H) || !norm(enc_norm_, "enc.output_norm") ||
      !norm(output_norm_, "output_norm")) return false;
  for (int i = 0; i < 5; i++) {
    const std::string p = "blk." + std::to_string(i) + ".";
    DraftLayer& l = layers_[i];
    if (!norm(l.attn_norm, p + "attn_norm") || !norm(l.ffn_norm, p + "ffn_norm") ||
        !norm(l.attn_q_norm, p + "attn_q_norm", HD) || !norm(l.attn_k_norm, p + "attn_k_norm", HD) ||
        !bind(p + "attn_conv_base", GGML_TYPE_F32, H, 2, 2, nullptr, &l.attn_conv_base) ||
        !bind(p + "ffn_conv_base", GGML_TYPE_F32, H, 2, 2, nullptr, &l.ffn_conv_base) ||
        !linear(l.attn_conv_proj, p + "attn_conv_proj", H, 1664, GGML_TYPE_BF16) ||
        !linear(l.ffn_conv_proj, p + "ffn_conv_proj", H, 1664, GGML_TYPE_BF16) ||
        !linear(l.q, p + "attn_q", H, Q_DIM) || !linear(l.k, p + "attn_k", H, 1024) ||
        !linear(l.v, p + "attn_v", H, 1024) || !linear(l.o, p + "attn_output", Q_DIM, H) ||
        !linear(l.gate, p + "ffn_gate", H, INTER) || !linear(l.up, p + "ffn_up", H, INTER) ||
        !linear(l.down, p + "ffn_down", INTER, H)) return false;
  }

  // Optional DFlash-2 conditional Markov selector lattice.
  // Keep predecessor/successor tables in host RAM (0 B VRAM / NON_LOCAL)
  // and upload only selector_hidden.weight (~3.25 MiB) to GPU.
  const GgufTensor* t_sel_h = file.find("selector_hidden.weight");
  const GgufTensor* t_sel_p = file.find("selector_predecessor.weight");
  const GgufTensor* t_sel_n = file.find("selector_successor.weight");
  const bool has_any_sel = t_sel_h || t_sel_p || t_sel_n;
  if (has_any_sel) {
    if (!t_sel_h || !t_sel_p || !t_sel_n)
      return fail("partial DFlash selector tensors; expected hidden, predecessor and successor");
    uint32_t sel_rank = 0, sel_topk = 0;
    if (!file.get_u32("dflash.selector_rank", sel_rank) || sel_rank != selector::kRank ||
        !file.get_u32("dflash.selector_top_k", sel_topk) || sel_topk != selector::kTopK)
      return fail("incompatible dflash.selector_rank or dflash.selector_top_k (expected 256 / 16)");
    auto check_sel = [&](const GgufTensor* t, uint64_t d0, uint64_t d1, const char* nm) {
      bool ok = t->type == GGML_TYPE_BF16 && t->dims.size() >= 2 &&
                t->dims[0] == d0 && t->dims[1] == d1 &&
                t->nbytes == d0 * d1 * sizeof(uint16_t);
      for (size_t d = 2; d < t->dims.size(); ++d) ok &= t->dims[d] == 1;
      if (!ok) return fail(std::string("wrong shape or type for ") + nm);
      return true;
    };
    if (!check_sel(t_sel_h, H, selector::kRank, "selector_hidden.weight") ||
        !check_sel(t_sel_p, selector::kRank, VOCAB, "selector_predecessor.weight") ||
        !check_sel(t_sel_n, selector::kRank, VOCAB, "selector_successor.weight"))
      return false;
    d_sel_hidden_ = static_cast<uint16_t*>(galloc(t_sel_h->nbytes, gpu_allocs_));
    CK_HIP(hipMemcpy(d_sel_hidden_, t_sel_h->data, t_sel_h->nbytes, hipMemcpyHostToDevice));
    sel_prev_.resize(size_t(VOCAB) * selector::kRank);
    sel_next_.resize(size_t(VOCAB) * selector::kRank);
    std::memcpy(sel_prev_.data(), t_sel_p->data, t_sel_p->nbytes);
    std::memcpy(sel_next_.data(), t_sel_n->data, t_sel_n->nbytes);
    std::printf("[DRAFT] DFlash-2 conditional selector loaded (hidden=3.25 MiB GPU, prev+next=197.31 MiB RAM)\n");
  }

  std::vector<float> mask(H);
  int token = static_cast<int>(mask_id);
  eng.weights().embed.embed_rows(&token, 1, mask.data());
  upload_mask(mask.data());

  // Borrow the not-yet-live capture buffer for whole 16-row groups. The
  // stream orders each copy after the preceding repack, even across tensors.
  const size_t staging_bytes = size_t(maxt_) * 5 * H * sizeof(float);
  d_feats_ = static_cast<float*>(galloc(staging_bytes, gpu_allocs_));
  std::vector<uint16_t> packed;
  for (auto [t, w, fp32] : bindings) {
    if (fp32) {
      // Norms are direct multipliers. Bases are [side][tap][channel].
      *fp32 = static_cast<float*>(galloc(t->nbytes, gpu_allocs_));
      CK_HIP(hipMemcpy(*fp32, t->data, t->nbytes, hipMemcpyHostToDevice));
      continue;
    }
    w->rows = static_cast<int>(t->dims[1]);
    w->K = static_cast<int>(t->dims[0]);
    w->data = static_cast<uint8_t*>(galloc(t->nbytes, gpu_allocs_));
    w->scales = nullptr;
    if (t->type == GGML_TYPE_BF16) {
      w->format = DraftLinear::BF16;
      pack_conv_proj(*t, packed);
      CK_HIP(hipMemcpy(w->data, packed.data(), t->nbytes, hipMemcpyHostToDevice));
      continue;
    }
    // Native Q4_K, including the original scale/min bits. Q and K already
    // use the split-half row order consumed by draft_norm_rope.
    w->format = DraftLinear::Q4_K;
    int nsb = w->K / 256;
    size_t stride = t->nbytes / w->rows;
    int chunk = static_cast<int>(staging_bytes / stride) & ~15;
    for (int r = 0; r < w->rows; r += chunk) {
      int rows = std::min(chunk, w->rows - r);
      size_t bytes = rows * stride;
      uint8_t* dst = w->data + r * stride;
      CK_HIP(hipMemcpyAsync(d_feats_, t->data + r * stride, bytes, hipMemcpyHostToDevice, eng.stream()));
      int groups = (rows / 16) * nsb;
      void* args[] = {&d_feats_, &dst, &nsb, &groups};
      eng.launch_kernel("draft_repack_q4_k", (groups + 7) / 8, 1, 1, 256, args);
    }
  }
  // Do not feed packed weight bytes to the graph warmup on reload.
  CK_HIP(hipMemsetAsync(d_feats_, 0, staging_bytes, eng.stream()));
  CK_HIP(hipStreamSynchronize(eng.stream())); // finish reading the mmap before it closes
  return true;
}

bool DFlashDraft::load(Engine& eng, const std::string& path, std::string* err) {
  free_all();
  double t0 = now_ms();
  maxt_ = eng.config().max_t;
  inject_group_ = inject_group_size();
  char magic[4];
  if (!std::ifstream(path, std::ios::binary).read(magic, sizeof(magic))) {
    if (err) *err = "Cannot read draft header: " + path;
    return false;
  }
  const bool gguf = std::memcmp(magic, "GGUF", 4) == 0;
  if (!(gguf ? load_gguf(eng, path, err) : load_npz(path, err))) {
    free_all();
    return false;
  }

  constexpr size_t ring_bytes = size_t(WINP) * 1024 * sizeof(_Float16);
  for (int i = 0; i < 5; i++) {
    kvK_[i] = static_cast< _Float16* >(galloc(ring_bytes, gpu_allocs_));
    kvV_[i] = static_cast< _Float16* >(galloc(ring_bytes, gpu_allocs_));
    CK_HIP(hipMemset(kvK_[i], 0, ring_bytes));
    CK_HIP(hipMemset(kvV_[i], 0, ring_bytes));
  }
  std::vector<float> h_invf(64);
  for (int i = 0; i < 64; i++) h_invf[i] = static_cast<float>(std::pow(double(ROPE_THETA), -double(i) / 64.0));
  invf_ = static_cast<float*>(galloc(64 * 4, gpu_allocs_));
  CK_HIP(hipMemcpy(invf_, h_invf.data(), 64 * 4, hipMemcpyHostToDevice));

  static const int KS[4] = {4096, 6656, 19968, 33280};
  const bool borrow = gguf && maxt_ == DEFAULT_MAXT;
  if (gguf) {
    // On the owner stream, injection follows the target walk and precedes
    // the next embedding upload. Leave x, logits and both feature halves
    // intact. Only injection uses the full zh + h span (see workspace_layout).
    d_half_ = borrow ? eng.d_zh_ :
        static_cast<_Float16*>(galloc(size_t(maxt_) * 5 * H * sizeof(_Float16), gpu_allocs_));
  } else {
    d_feats_ = static_cast<float*>(galloc((size_t)maxt_ * 33280 * 4, gpu_allocs_));
    for (int i = 0; i < 4; i++) {
      d_qa_[i] = static_cast<int8_t*>(galloc((size_t)maxt_ * KS[i], gpu_allocs_));
      d_asc_[i] = static_cast<float*>(galloc((size_t)(KS[i] / 128) * maxt_ * 4, gpu_allocs_));
    }
  }
  auto fb = [&](size_t n, size_t m) { return static_cast<float*>(galloc(n * m * 4, gpu_allocs_)); };
  d_dx_ = fb(16, H); d_du_ = fb(16, H); d_dd_ = fb(16, 1664);
  // On the proposal stream, conv_in finishes reading du before Q is
  // written, attention consumes Q before the next conv_in, and the
  // fallback head runs last. All three graph bindings stay fixed.
  static_assert(Q_DIM <= H);
  d_dq_ = d_du_;
  d_dz_ = d_du_;
  auto npz_tmp = [&](int n) { return gguf ? nullptr : fb(16, n); };
  d_dout_ = npz_tmp(H); d_dm1_ = npz_tmp(INTER);
  d_da_ = npz_tmp(4096);
  d_du2_ = npz_tmp(H); d_dco_ = npz_tmp(H);
  d_dkn_ = npz_tmp(1024); d_dk_ = npz_tmp(1024); d_dv_ = npz_tmp(1024);
  d_dm2_ = npz_tmp(INTER); d_dact_ = npz_tmp(INTER);
  d_denc_ = borrow ? eng.d_eraw_ : fb(maxt_, H);
  d_dencn_ = borrow ? eng.d_obuf_ : fb(maxt_, H);
  if (!gguf) {
    d_dkraw_ = fb(maxt_, 1024); d_dknI_ = fb(maxt_, 1024); d_dvraw_ = fb(maxt_, 1024);
  }
  // Encoder K/V use 26 splits at T<=16, else 4.
  static_assert(4 * INTER >= 8 * H && 4 * INTER >= 26 * 1024);
  part_bytes_ = (gguf ? std::max(4 * 16 * INTER, 4 * maxt_ * 1024) : 39 * 16 * H) * sizeof(float);
  d_part_ = borrow ? eng.d_part_ : static_cast<float*>(galloc(part_bytes_, gpu_allocs_));
  d_pos_ = static_cast<int*>(galloc(4 * sizeof(int), gpu_allocs_));
  d_prop_pos_ = d_pos_ + 2; // first two words reserved for BatchGpu

  for (int s = 0; s < 2; s++) {
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_pos_[s]), sizeof(int), hipHostMallocDefault));
    CK_HIP(hipEventCreateWithFlags(&ev_h2d_[s], hipEventDisableTiming));
    CK_HIP(hipEventRecord(ev_h2d_[s], eng.stream()));
    CK_HIP(hipEventCreateWithFlags(&ev_proposal_[s], hipEventDisableTiming));
  }
  CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_proposal_), 3 * sizeof(ProposalStaging), hipHostMallocDefault));
  if (d_sel_hidden_) {
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_selector_), sizeof(selector::SelectorBatch), hipHostMallocDefault));
  }

  eng.set_draft_feats(d_feats_);
  if (eng.config().use_graphs) {
    eng.ensure_graphs();
    ensure_graphs(eng);
  }
  ready_ = true;
  std::printf("[DRAFT] DFlash 5-block draft loaded in %.2fs (graphs %s)\n",
              (now_ms() - t0) / 1000.0, graph_propose_ ? "on" : "off");
  print_mem_stats("after-draft");
  return true;
}

void DFlashDraft::destroy_graphs() {
  auto destroy = [](hipGraphExec_t& exec) {
    if (exec) (void)hipGraphExecDestroy(std::exchange(exec, nullptr));
  };
  destroy(graph_propose_);
  destroy(graph_propose_tree_);
  destroy(graph_propose_sel_);
  tree_output_ = nullptr;
  for (auto& exec : graph_inject_) destroy(exec);
  destroy(graph_inject_max_);
}

void DFlashDraft::bind_primary(SlotDeviceView& slot) const {
  slot.draft_k = kvK_;
  slot.draft_v = kvV_;
}

bool DFlashDraft::bind_secondary(SlotDeviceView& slot) {
  if (!ready_) return false;
  constexpr size_t plane = size_t(WINP) * 1024;
  constexpr size_t bytes = 10 * plane * sizeof(_Float16);
  static_assert(bytes == 47185920);
  if (!secondary_) {
    void* ptr = nullptr;
    if (hipMalloc(&ptr, bytes) != hipSuccess) return false;
    if (hipMemset(ptr, 0, bytes) != hipSuccess) {
      (void)hipFree(ptr);
      return false;
    }
    secondary_ = static_cast<_Float16*>(ptr);
  }
  for (int i = 0; i < 5; ++i) {
    slot.draft_k[i] = secondary_ + i*plane;
    slot.draft_v[i] = secondary_ + (5+i)*plane;
  }
  return true;
}

void DFlashDraft::release_secondary() {
  if (secondary_) (void)hipFree(std::exchange(secondary_, nullptr));
}

void DFlashDraft::free_all() {
  destroy_graphs();
  release_secondary();
  for (void* p : gpu_allocs_) { if (p) (void)hipFree(p); }
  gpu_allocs_.clear();
  for (int s = 0; s < 2; s++) {
    if (ev_h2d_[s]) { (void)hipEventDestroy(ev_h2d_[s]); ev_h2d_[s] = nullptr; }
    if (ev_proposal_[s]) { (void)hipEventDestroy(ev_proposal_[s]); ev_proposal_[s] = nullptr; }
    if (h_pos_[s]) { (void)hipHostFree(h_pos_[s]); h_pos_[s] = nullptr; }
  }
  if (h_proposal_) { (void)hipHostFree(h_proposal_); h_proposal_ = nullptr; }
  if (h_selector_) { (void)hipHostFree(h_selector_); h_selector_ = nullptr; }
  sel_prev_.clear();
  sel_prev_.shrink_to_fit();
  sel_next_.clear();
  sel_next_.shrink_to_fit();
  d_sel_hidden_ = nullptr;
  d_feats_ = nullptr;
  d_denc_ = d_dencn_ = nullptr;
  d_pos_ = d_prop_pos_ = nullptr;
  d_half_ = nullptr;
  d_part_ = nullptr;
  part_bytes_ = 0;
  ready_ = false;
}

void DFlashDraft::run_npz_gemm(Engine& eng, const DraftLinear& w, float* out, int T) {
  int ks = k_slot(w.K), K = w.K, rows = w.rows;
  uint8_t* data = w.data;
  float* scales = w.scales;
  if (T == 16 && rows <= 6656) {
    int nsk = (K + 511) / 512;
    if ((int64_t)nsk * T * rows <= 39ll * 16 * 6656) {
      int skchunk = 512, total = T * rows;
      void* ag[] = {&d_qa_[ks], &d_asc_[ks], &data, &scales, &d_part_, &T, &rows, &K, &skchunk};
      eng.launch_kernel("gemm_q4_i8_sk128_f32", (rows + 127) / 128, 1, nsk, 256, ag);
      void* as[] = {&d_part_, &out, &total, &nsk};
      eng.launch_kernel("sum_partials", (total / 4 + 255) / 256, 1, 1, 256, as);
      return;
    }
  }
  void* ag[] = {&d_qa_[ks], &d_asc_[ks], &data, &scales, &out, &T, &rows, &K};
  eng.launch_kernel("gemm_q4_i8_r128_f32", (rows + 127) / 128, (T + 63) / 64, 1, 256, ag);
}

int DFlashDraft::run_gguf_linear(Engine& eng, const DraftLinear& w, float* xin, float* out,
                                 int T, bool prepared) {
  int K = w.K, rows = w.rows, splits;
  uint8_t* data = w.data;
  if (w.format == DraftLinear::BF16) {
    // Only the two 16-token convolution projections per block use BF16.
    splits = H / 512;
    // draft_rms_bf16 also emits the BF16 residual tiles.
    void* ag[] = {&d_half_, &data, &d_part_};
    eng.launch_kernel("draft_bf16_conv_proj", rows / 128, 1, splits, 256, ag);
  } else {
    // Small KV projections need more independent work than the wide FFN.
    // For T>16 only fc and the encoder K/V projections are used.
    if (T > 16) splits = rows == 1024 ? 4 : 1;
    else splits = rows == 1024 ? K / 256 : rows > H ? 2 : 8;
    float* dst = splits == 1 ? out : d_part_;
    if (T == 1) {
      void* ag[] = {&xin, &data, &dst, &rows, &K, &splits};
      eng.launch_kernel("draft_gemv_q4_k", rows / 128, splits, 1, 256, ag);
    } else {
      if (!prepared) {
        int n = T * K;
        void* ap[] = {&xin, &d_half_, &n};
        eng.launch_kernel("f32_to_f16_plain", (n + 255) / 256, 1, 1, 256, ap);
      }
      void* ag[] = {&d_half_, &data, &dst, &T, &rows, &K, &splits};
      if (T <= 16)
        eng.launch_kernel("draft_gemm_v16_q4_k", rows / 128, 1, splits, 256, ag);
      else
        eng.launch_kernel("draft_gemm_pre64_q4_k", rows / 64, splits, (T + 255) / 256, 256, ag);
    }
  }
  if (out && splits > 1) {
    int total = T * rows;
    void* args[] = {&d_part_, &out, &total, &splits};
    if (w.format == DraftLinear::BF16)
      eng.launch_kernel("draft_bf16_sum13", total / 256, 1, 1, 256, args);
    else
      eng.launch_kernel("sum_partials", (total / 4 + 255) / 256, 1, 1, 256, args);
  }
  return splits;
}

void DFlashDraft::run_lin(Engine& eng, const DraftLinear& w, float* xin, float* out, int T, bool prepared) {
  if (w.format != DraftLinear::NpzQ4) {
    run_gguf_linear(eng, w, xin, out, T, prepared);
    return;
  }
  int K = w.K;
  if (T == 1) {
    int rows = w.rows;
    uint8_t* data = w.data;
    float* scales = w.scales;
    void* args[] = {&xin, &data, &scales, &out, &rows, &K};
    eng.launch_kernel("gemv_q4_f32", (rows + 7) / 8, 1, 1, 256, args);
    return;
  }
  if (!prepared) {
    int ks = k_slot(K);
    void* ap[] = {&xin, &d_qa_[ks], &d_asc_[ks], &K, &T};
    eng.launch_kernel("prep_quant_plain", T * (K >> 7), 1, 1, 128, ap);
  }
  run_npz_gemm(eng, w, out, T);
}

void DFlashDraft::run_rms(Engine& eng, float* x, float* w, float* y, int T) {
  int hdim = H, mode1 = 1;
  float eps = RMS_EPS;
  void* args[] = {&x, &w, &y, &hdim, &eps, &mode1};
  eng.launch_kernel("rms_norm", T, 1, 1, 256, args);
}

// Injection writes the exact T rows starting at *d_pos_.
// Consume K before V reuses d_part_. Both read the same encoder/conv input.
void DFlashDraft::run_gguf_kv(Engine& eng, int i, int T, float* input, bool prepared, const SlotDeviceView* slot) {
  auto keys = slot ? slot->draft_k : kvK_;
  auto values = slot ? slot->draft_v : kvV_;
  auto& L = layers_[i];
  int h8 = 8;
  float* no_q = nullptr;
  int sk = run_gguf_linear(eng, L.k, input, nullptr, T, prepared);
  void* ak[] = {&d_part_, &L.attn_k_norm, &invf_, &no_q, &keys[i], &d_pos_, &h8, &sk};
  eng.launch_kernel("draft_sum_rope", T * 8, 1, 1, 128, ak);
  int sv = run_gguf_linear(eng, L.v, input, nullptr, T, true);
  void* av[] = {&d_part_, &values[i], &d_pos_, &sv};
  eng.launch_kernel("draft_sum_store", T * 4, 1, 1, 256, av);
}

void DFlashDraft::run_inject_body(Engine& eng, int T, const SlotDeviceView* slot, int first) {
  auto keys = slot ? slot->draft_k : kvK_;
  auto values = slot ? slot->draft_v : kvV_;
  run_lin(eng, fc_, first ? d_feats_ + first*5*H : d_feats_, d_denc_, T);
  run_rms(eng, d_denc_, enc_norm_, d_dencn_, T);
  constexpr size_t partial_bytes = 10 * 26 * 16 * 1024 * sizeof(float);
  static_assert(partial_bytes == 256 * 5 * H * sizeof(_Float16) && partial_bytes == 17039360);
  if (fc_.format == DraftLinear::Q4_K && T >= 2 && T <= 16 && inject_group_ &&
      size_t(maxt_) * 5 * H * sizeof(_Float16) >= partial_bytes) {
    // RMS has consumed d_denc_. FC has consumed d_half_. The same stream
    // retires each finish before the next group or proposal reuses its planes.
    auto* input = reinterpret_cast<_Float16*>(d_denc_);
    auto* partial = reinterpret_cast<float*>(d_half_);
    int n = T * H;
    void* prep[] = {&d_dencn_, &input, &n};
    eng.launch_kernel("f32_to_f16_plain", n / 256, 1, 1, 256, prep);
    for (int first = 0; first < 10; first += inject_group_) {
      InjectBindings b{};
      for (int j = 0; j < inject_group_; ++j) {
        int m = first+j, layer = m%5;
        auto& l = layers_[layer];
        b.weight[j] = m < 5 ? l.k.data : l.v.data;
        b.ring[j] = m < 5 ? keys[layer] : values[layer];
        if (m < 5) b.k_norm[j] = l.attn_k_norm;
      }
      void* project[] = {&input, &b, &partial, &T};
      eng.launch_kernel("draft_inject_kv16", 8, 26, inject_group_, 256, project);
      void* finish[] = {&partial, &b, &invf_, &d_pos_, &T};
      eng.launch_kernel("draft_inject_finish", 8 * inject_group_, T, 1, 128, finish);
    }
    return;
  }
  // All ten K/V projections share one prepared encoder input. GEMV reads FP32 directly.
  for (int i = 0; i < 5; i++) {
    if (fc_.format == DraftLinear::Q4_K) {
      run_gguf_kv(eng, i, T, d_dencn_, i != 0, slot);
      continue;
    }
    DraftLayer& L = layers_[i];
    int h8 = 8;
    run_lin(eng, L.k, d_dencn_, d_dkraw_, T, i != 0);
    void* ar[] = {&d_dkraw_, &L.attn_k_norm, &invf_, &d_dknI_, &d_pos_, &h8};
    eng.launch_kernel("draft_norm_rope", T * 8, 1, 1, 128, ar);
    void* ask[] = {&d_dknI_, &keys[i], &d_pos_};
    eng.launch_kernel("draft_store", T * 4, 1, 1, 256, ask);
    run_lin(eng, L.v, d_dencn_, d_dvraw_, T, true);
    void* asv[] = {&d_dvraw_, &values[i], &d_pos_};
    eng.launch_kernel("draft_store", T * 4, 1, 1, 256, asv);
  }
}

bool DFlashDraft::fast_head(Engine& eng) const {
  const auto& head = eng.weights().g_head;
  return fc_.format == DraftLinear::Q4_K && eng.weights().is_gguf &&
         head.type == GGML_TYPE_IQ4_XS && head.rows == VOCAB && head.K == H;
}

void DFlashDraft::run_propose_body(Engine& eng, bool tree, const SlotDeviceView* slot) {
  run_propose_head(eng, tree ? ProposeHead::Top128 : ProposeHead::Argmax, slot);
}

void DFlashDraft::run_propose_selector_body(Engine& eng, const SlotDeviceView* slot) {
  run_propose_head(eng, ProposeHead::Selector, slot);
}

void DFlashDraft::run_propose_head(Engine& eng, ProposeHead head_mode, const SlotDeviceView* slot) {
  int* pos = slot ? d_pos_ : d_prop_pos_;
  auto keys = slot ? slot->draft_k : kvK_;
  auto values = slot ? slot->draft_v : kvV_;
  const bool gguf = fc_.format == DraftLinear::Q4_K;
  // The teacher's 16-row logits arena is idle until the proposal head.
  // Borrow it for Q8/K26/V26 planes without growing the draft workspace.
  static_assert(8*Q_DIM + 2*26*1024 <= VOCAB);
  static_assert(H == 6656 && INTER == 19968 && Q_DIM == 4096 && VOCAB == 202048);
  float* logits = eng.d_logits_batch();
  int conv_grid = (16 * H + 255) / 256;
  int side0 = 0, side1 = 1, h32 = 32, h8 = 8, n_xh = 16 * H, n_act = 16 * INTER;

  auto conv_in = [&](float* norm, const DraftLinear& proj, float* base, bool direct_mask = false) {
    if (gguf) {
      float eps = RMS_EPS;
      if (direct_mask) {
        void* ar[] = {&d_dx_, &mask_rows_, &norm, &d_du_, &d_half_, &eps};
        eng.launch_kernel("draft_rms_bf16_layer0", 16, 1, 1, 256, ar);
      } else {
        void* ar[] = {&d_dx_, &norm, &d_du_, &d_half_, &eps};
        eng.launch_kernel("draft_rms_bf16", 16, 1, 1, 256, ar);
      }
      run_gguf_linear(eng, proj, nullptr, d_dd_, 16, true);
      void* ac[] = {&d_du_, &d_dd_, &base, &d_half_};
      eng.launch_kernel("draft_conv_half", conv_grid, 1, 1, 256, ac);
    } else {
      run_rms(eng, d_dx_, norm, d_du_, 16);
      run_lin(eng, proj, d_du_, d_dd_, 16);
      void* ac[] = {&d_du_, &d_dd_, &base, &d_du2_, &side0};
      eng.launch_kernel("draft_conv", conv_grid, 1, 1, 256, ac);
    }
  };
  auto conv_out = [&](float* base) {
    if (gguf) {
      void* ac[] = {&d_part_, &d_dd_, &base, &d_dx_};
      eng.launch_kernel("draft_sum_conv_add", H / 256, 4, 1, 256, ac);
    } else {
      void* ac[] = {&d_dout_, &d_dd_, &base, &d_dco_, &side1};
      eng.launch_kernel("draft_conv", conv_grid, 1, 1, 256, ac);
      void* aa[] = {&d_dx_, &d_dco_, &n_xh};
      eng.launch_kernel("add_into", conv_grid, 1, 1, 256, aa);
    }
  };
  auto output_parts = [&](const DraftLinear& proj, _Float16* input) {
    unsigned nsb = proj.K / 256;
    auto* data = proj.data;
    void* args[] = {&input, &data, &d_part_, &nsb};
    eng.launch_kernel("draft_out16", H / 128, 1, 8, 256, args);
  };

  for (int i = 0; i < 5; i++) {
    DraftLayer& L = layers_[i];
    conv_in(L.attn_norm, L.attn_conv_proj, L.attn_conv_base, !slot && i == 0);
    if (gguf) {
      // Same split boundaries, one grid and one ordered Q/K/V consumer.
      void* ag[] = {&d_half_, &L.q.data, &L.k.data, &L.v.data, &logits};
      eng.launch_kernel("draft_qkv16", 32*8 + 2*8*26, 1, 1, 256, ag);
      void* af[] = {&logits, &L.attn_q_norm, &L.attn_k_norm, &invf_, &d_dq_, &keys[i], &values[i], &pos};
      eng.launch_kernel("draft_qkv_finish", 48, 16, 1, 128, af);
    } else {
      run_lin(eng, L.q, d_du2_, d_dq_, 16);
      void* arq[] = {&d_dq_, &L.attn_q_norm, &invf_, &d_dq_, &pos, &h32};
      eng.launch_kernel("draft_norm_rope", 16 * 32, 1, 1, 128, arq);
      run_lin(eng, L.k, d_du2_, d_dk_, 16);
      void* ark[] = {&d_dk_, &L.attn_k_norm, &invf_, &d_dkn_, &pos, &h8};
      eng.launch_kernel("draft_norm_rope", 16 * 8, 1, 1, 128, ark);
      void* ask[] = {&d_dkn_, &keys[i], &pos};
      eng.launch_kernel("draft_store", 64, 1, 1, 256, ask);
      run_lin(eng, L.v, d_du2_, d_dv_, 16);
      void* asv[] = {&d_dv_, &values[i], &pos};
      eng.launch_kernel("draft_store", 64, 1, 1, 256, asv);
    }
    void* aat[] = {&d_dq_, &keys[i], &values[i], gguf ? (void*)&d_half_ : (void*)&d_da_, &pos};
    eng.launch_kernel(gguf ? "draft_att_half" : "draft_att2", gguf ? 256 : 512, 1, 1, 256, aat);
    if (gguf) output_parts(L.o, d_half_);
    else run_lin(eng, L.o, d_da_, d_dout_, 16);
    conv_out(L.attn_conv_base);

    conv_in(L.ffn_norm, L.ffn_conv_proj, L.ffn_conv_base);
    if (gguf) {
      // The encoder arena holds at least 16 rows of 5*H. Place the FFN
      // activation after the 16*H input so the two ranges are disjoint.
      static_assert(H + INTER <= 5*H);
      auto* act = d_half_ + n_xh;
      void* ag[] = {&d_half_, &L.gate.data, &L.up.data, &act};
      eng.launch_kernel("draft_gate_up16", INTER / 128, 1, 1, 256, ag);
      output_parts(L.down, act);
    } else {
      run_lin(eng, L.gate, d_du2_, d_dm1_, 16);
      run_lin(eng, L.up, d_du2_, d_dm2_, 16);
      void* asil[] = {&d_dm1_, &d_dm2_, &d_dact_, &n_act};
      eng.launch_kernel("silu_mul", (n_act + 255) / 256, 1, 1, 256, asil);
      run_lin(eng, L.down, d_dact_, d_dout_, 16);
    }
    conv_out(L.ffn_conv_base);
  }

  int* d_pids = eng.d_pick_ids();
  float* d_pvals = eng.d_pick_vals();
  const auto& head = eng.weights().g_head;
  if (fast_head(eng)) {
    float eps = RMS_EPS;
    void* an[] = {&d_dx_, &output_norm_, &d_half_, &eps};
    eng.launch_kernel("draft_head_rms", 15, 1, 1, 256, an);
    if (head_mode == ProposeHead::Selector) {
      constexpr size_t sel_off = (selector::kPartials * sizeof(topk::Entry) + 15) & ~size_t(15);
      static_assert(sel_off + sizeof(selector::SelectorBatch) <= 4 * 16 * INTER * sizeof(float));
      auto* parts = reinterpret_cast<topk::Entry*>(d_part_);
      auto* sel_dev = selector_output(d_part_);
      float* hidden_out = &sel_dev->hidden[0][0];
      void* ahid[] = {&d_half_, &d_sel_hidden_, &hidden_out};
      eng.launch_kernel("draft_selector_hidden", selector::kRank, 1, 1, 256, ahid);
      auto* data = head.data;
      void* ah[] = {&d_half_, &data, &logits};
      eng.launch_kernel("draft_head_iq4_xs", (VOCAB+127)/128, 1, 1, 256, ah);
      auto* raw = logits + VOCAB;
      void* tiles[] = {&raw, &parts};
      eng.launch_kernel("draft_top16_tiles", topk::tiles, selector::kRows, 1, topk::threads, tiles);
      topk::Entry* top_out = &sel_dev->top[0][0];
      void* rows[] = {&parts, &top_out};
      eng.launch_kernel("draft_top16_rows", 1, selector::kRows, 1, topk::threads, rows);
      return;
    }
    auto* data = head.data;
    void* ah[] = {&d_half_, &data, &logits};
    eng.launch_kernel("draft_head_iq4_xs", (VOCAB+127)/128, 1, 1, 256, ah);
    if (head_mode == ProposeHead::Top128) {
      auto* raw = logits + VOCAB;
      auto* parts = reinterpret_cast<topk::Entry*>(d_part_);
      auto* out = compact_output(d_part_);
      void* tiles[] = {&raw, &parts};
      eng.launch_kernel("sample_top128_tiles", topk::tiles, 15, 1, topk::threads, tiles);
      void* rows[] = {&parts, &out};
      eng.launch_kernel("sample_top128_rows", 1, 15, 1, topk::threads, rows);
      return;
    }
    // Preserve logits[1..15] for --draft-sweep. The final down planes are dead.
    void* ab[] = {&logits, &d_part_};
    eng.launch_kernel("draft_pick_blocks", (VOCAB+1023)/1024, 15, 1, 256, ab);
    void* ap[] = {&d_part_, &d_pids, &d_pvals};
    eng.launch_kernel("draft_pick_final", 15, 1, 1, 256, ap);
  } else {
    run_rms(eng, d_dx_, output_norm_, d_dz_, 16);
    eng.run_lm_head_t16(d_dz_);
    int vocab = VOCAB;
    void* am[] = {&logits, &d_pids, &d_pvals, &vocab};
    eng.launch_kernel("draft_argmax", 16, 1, 1, 256, am);
  }
}

void DFlashDraft::ensure_graphs(Engine& eng) {
  if (graph_propose_) return;
  hipStream_t st = eng.stream();
  CK_HIP(hipMemsetAsync(d_pos_, 0, 4 * sizeof(int), st));
  CK_HIP(hipMemcpyAsync(d_dx_, mask_rows_, 16 * H * sizeof(float), hipMemcpyDeviceToDevice, st));
  CK_HIP(hipStreamSynchronize(st));

  // All draft launches use the engine's current non-default stream.
  // Widths 2..15 share the 16-row GGUF handles. NPZ uses its prefill
  // GEMM for these widths, so prime it even when max_t == 16.
  run_inject_body(eng, 1);
  if (fc_.format == DraftLinear::NpzQ4) run_inject_body(eng, 2);
  run_inject_body(eng, 16);
  if (maxt_ > 16) run_inject_body(eng, maxt_);
  run_propose_body(eng);
  if (d_sel_hidden_ && fast_head(eng)) run_propose_selector_body(eng);
  CK_HIP(hipStreamSynchronize(st));

  // Ring stores must stop exactly at the committed prefix, including wraps.
  for (int t = 1; t <= 16; ++t)
    graph_inject_[t - 1] = capture_draft(st, [&, t]() { run_inject_body(eng, t); });
  if (maxt_ > 16) graph_inject_max_ = capture_draft(st, [&]() { run_inject_body(eng, maxt_); });
  graph_propose_ = capture_draft(st, [&]() { run_propose_body(eng); });
  if (d_sel_hidden_ && fast_head(eng)) {
    graph_propose_sel_ = capture_draft(st, [&]() { run_selector_copy(eng); });
  }
}

void DFlashDraft::inject(Engine& eng, int p0, int T, int feature_row) {
  if (!ready_ || T <= 0) return;
  hipStream_t st = eng.stream();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  CK_HIP(hipEventSynchronize(ev_h2d_[slot]));
  *h_pos_[slot] = p0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], 4, hipMemcpyHostToDevice, st));
  CK_HIP(hipEventRecord(ev_h2d_[slot], st));
  if (feature_row) {
    // Graphs bind the FC input to row zero. On the same stream the first
    // injection has consumed [0,16) before we reuse it for the disjoint tail.
    constexpr size_t stride = 5 * H;
    CK_HIP(hipMemcpyAsync(d_feats_, d_feats_ + feature_row * stride, T * stride * sizeof(float),
                          hipMemcpyDeviceToDevice, st));
  }
  auto graph = T <= 16 ? graph_inject_[T - 1] : T == maxt_ ? graph_inject_max_ : nullptr;
  if (graph) CK_HIP(hipGraphLaunch(graph, st));
  else run_inject_body(eng, T);
}

void DFlashDraft::upload_proposal(Engine& eng, int anchor_tok, int pos, ProposalStaging& host) {
  hipStream_t st = eng.stream();
  eng.weights().embed.embed_rows(&anchor_tok, 1, host.anchor);
  host.pos = pos;
  CK_HIP(hipMemcpyAsync(d_prop_pos_, &host.pos, sizeof(int), hipMemcpyHostToDevice, st));
  CK_HIP(hipMemcpyAsync(d_dx_, host.anchor, sizeof(host.anchor), hipMemcpyHostToDevice, st));
  if (fc_.format != DraftLinear::Q4_K)
    CK_HIP(hipMemcpyAsync(d_dx_ + H, mask_rows_ + H, 15 * H * sizeof(float), hipMemcpyDeviceToDevice, st));
}

void DFlashDraft::propose_async(Engine& eng, int anchor_tok, int pos) {
  hipStream_t st = eng.stream();
  const int slot = proposal_slot_;
  proposal_slot_ ^= 1;
  // Only wait on reuse of this staging slot, never on injection or compute.
  CK_HIP(hipEventSynchronize(ev_proposal_[slot]));
  upload_proposal(eng, anchor_tok, pos, h_proposal_[1 + slot]);
  CK_HIP(hipEventRecord(ev_proposal_[slot], st));
  if (graph_propose_) CK_HIP(hipGraphLaunch(graph_propose_, st));
  else run_propose_body(eng);
}

void DFlashDraft::propose(Engine& eng, int anchor_tok, int pos, int out15[15]) {
  if (has_selector() && fast_head(eng)) {
    const auto* batch = propose_selector(eng, anchor_tok, pos);
    selector_view(batch).decode_linear(anchor_tok, out15);
    return;
  }
  hipStream_t st = eng.stream();
  propose_async(eng, anchor_tok, pos);
  CK_HIP(hipMemcpyAsync(h_proposal_->picks, eng.d_pick_ids() + 1, 15 * sizeof(int), hipMemcpyDeviceToHost, st));
  CK_HIP(hipStreamSynchronize(st));
  std::memcpy(out15, h_proposal_->picks, 15 * sizeof(int));
}

void DFlashDraft::run_selector_copy(Engine& eng) {
  run_propose_selector_body(eng);
  CK_HIP(hipMemcpyAsync(h_selector_, selector_output(d_part_), sizeof(*h_selector_),
                        hipMemcpyDeviceToHost, eng.stream()));
}

const selector::SelectorBatch* DFlashDraft::propose_selector(Engine& eng, int anchor_tok, int pos) {
  hipStream_t st = eng.stream();
  upload_proposal(eng, anchor_tok, pos, *h_proposal_);
  if (graph_propose_sel_) CK_HIP(hipGraphLaunch(graph_propose_sel_, st));
  else run_selector_copy(eng);
  CK_HIP(hipStreamSynchronize(st));
  return h_selector_;
}

bool DFlashDraft::propose_tree(Engine& eng, int anchor_tok, int pos, topk::Batch* pinned_out) {
  constexpr size_t required = topk::partials * sizeof(topk::Entry) + sizeof(topk::Batch);
  static_assert(required == 840000 && 15 * sizeof(topk::Row) == 13500);
  if (!ready_ || !pinned_out || !fast_head(eng) || !d_part_ || part_bytes_ < required ||
      !eng.d_logits_batch()) return false;

  hipStream_t st = eng.stream();
  auto body = [&] {
    run_propose_body(eng, true);
    CK_HIP(hipMemcpyAsync(&pinned_out->row[1], compact_output(d_part_), 15 * sizeof(topk::Row),
                          hipMemcpyDeviceToHost, st));
  };
  // The engine allocates its pinned batch lazily. Bind the D2H node only
  // once its address is known and recapture if the caller changes it.
  if (eng.config().use_graphs && (!graph_propose_tree_ || tree_output_ != pinned_out)) {
    if (graph_propose_tree_) CK_HIP(hipGraphExecDestroy(std::exchange(graph_propose_tree_, nullptr)));
    graph_propose_tree_ = capture_draft(st, body);
    tree_output_ = pinned_out;
  }
  upload_proposal(eng, anchor_tok, pos, *h_proposal_);
  if (eng.config().use_graphs) CK_HIP(hipGraphLaunch(graph_propose_tree_, st));
  else body();
  CK_HIP(hipStreamSynchronize(st));
  return true;
}

void DFlashDraft::save_kv_to_host(std::vector<std::vector<uint16_t>>& dk, std::vector<std::vector<uint16_t>>& dv) const {
  dk.resize(5); dv.resize(5);
  constexpr size_t elems = size_t(WINP) * 1024;
  for (int i = 0; i < 5; i++) {
    dk[i].resize(elems); dv[i].resize(elems);
    CK_HIP(hipMemcpy(dk[i].data(), kvK_[i], elems * 2, hipMemcpyDeviceToHost));
    CK_HIP(hipMemcpy(dv[i].data(), kvV_[i], elems * 2, hipMemcpyDeviceToHost));
  }
}

void DFlashDraft::restore_kv_from_host(const std::vector<std::vector<uint16_t>>& dk, const std::vector<std::vector<uint16_t>>& dv) {
  constexpr size_t elems = size_t(WINP) * 1024;
  for (int i = 0; i < 5; i++) {
    CK_HIP(hipMemcpy(kvK_[i], dk[i].data(), elems * 2, hipMemcpyHostToDevice));
    CK_HIP(hipMemcpy(kvV_[i], dv[i].data(), elems * 2, hipMemcpyHostToDevice));
  }
}

} // namespace rdna4
