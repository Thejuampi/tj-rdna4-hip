#include "draft.h"
#include "npz_reader.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace rdna4 {

namespace {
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

  // selector_{hidden,predecessor,successor} implement a learned vocabulary
  // shortlist. The full teacher lm_head + argmax already scores every token.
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

  for (int i = 0; i < 5; i++) {
    kvK_[i] = static_cast< _Float16* >(galloc(2064ull * 1024 * 2, gpu_allocs_));
    kvV_[i] = static_cast< _Float16* >(galloc(2064ull * 1024 * 2, gpu_allocs_));
    CK_HIP(hipMemset(kvK_[i], 0, 2064ull * 1024 * 2));
    CK_HIP(hipMemset(kvV_[i], 0, 2064ull * 1024 * 2));
  }
  std::vector<float> h_invf(64);
  for (int i = 0; i < 64; i++) h_invf[i] = static_cast<float>(std::pow(double(ROPE_THETA), -double(i) / 64.0));
  invf_ = static_cast<float*>(galloc(64 * 4, gpu_allocs_));
  CK_HIP(hipMemcpy(invf_, h_invf.data(), 64 * 4, hipMemcpyHostToDevice));

  static const int KS[4] = {4096, 6656, 19968, 33280};
  if (gguf) {
    d_half_ = static_cast<_Float16*>(galloc(size_t(maxt_) * 5 * H * sizeof(_Float16), gpu_allocs_));
  } else {
    d_feats_ = static_cast<float*>(galloc((size_t)maxt_ * 33280 * 4, gpu_allocs_));
    for (int i = 0; i < 4; i++) {
      d_qa_[i] = static_cast<int8_t*>(galloc((size_t)maxt_ * KS[i], gpu_allocs_));
      d_asc_[i] = static_cast<float*>(galloc((size_t)(KS[i] / 128) * maxt_ * 4, gpu_allocs_));
    }
  }
  auto fb = [&](size_t n, size_t m) { return static_cast<float*>(galloc(n * m * 4, gpu_allocs_)); };
  d_dx_ = fb(16, H); d_du_ = fb(16, H); d_dd_ = fb(16, 1664);
  d_dq_ = fb(16, 4096); d_dout_ = fb(16, H);
  d_dm1_ = fb(16, INTER); d_dz_ = fb(16, H);
  auto npz_tmp = [&](int n) { return gguf ? nullptr : fb(16, n); };
  d_da_ = npz_tmp(4096);
  d_du2_ = npz_tmp(H); d_dco_ = npz_tmp(H);
  d_dkn_ = npz_tmp(1024); d_dk_ = npz_tmp(1024); d_dv_ = npz_tmp(1024);
  d_dm2_ = npz_tmp(INTER); d_dact_ = npz_tmp(INTER);
  d_denc_ = fb(maxt_, H); d_dencn_ = fb(maxt_, H);
  d_dkraw_ = fb(maxt_, 1024); d_dknI_ = fb(maxt_, 1024); d_dvraw_ = fb(maxt_, 1024);
  // GGUF maxima are 8 splits of [16,H] and 4 splits of [max_t,1024].
  d_part_ = gguf ? fb(std::max(8 * 16 * H, 4 * maxt_ * 1024), 1) : fb(39 * 16, H);
  d_pos_ = static_cast<int*>(galloc(16, gpu_allocs_));

  for (int s = 0; s < 2; s++) {
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_pos_[s]), sizeof(int), hipHostMallocDefault));
    CK_HIP(hipEventCreateWithFlags(&ev_h2d_[s], hipEventDisableTiming));
    CK_HIP(hipEventRecord(ev_h2d_[s], eng.stream()));
  }
  CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_proposal_), sizeof(ProposalStaging), hipHostMallocDefault));

  eng.set_draft_feats(d_feats_);
  if (eng.config().use_graphs) eng.ensure_graphs();
  ready_ = true;
  ensure_graphs(eng);
  std::printf("[DRAFT] DFlash 5-block draft loaded + graphed in %.2fs\n", (now_ms() - t0) / 1000.0);
  print_mem_stats("after-draft");
  return true;
}

void DFlashDraft::destroy_graphs() {
  if (graph_propose_) { (void)hipGraphExecDestroy(graph_propose_); graph_propose_ = nullptr; }
  if (graph_inj1_)    { (void)hipGraphExecDestroy(graph_inj1_);    graph_inj1_    = nullptr; }
  if (graph_inj16_)   { (void)hipGraphExecDestroy(graph_inj16_);   graph_inj16_   = nullptr; }
  if (graph_inj256_)  { (void)hipGraphExecDestroy(graph_inj256_);  graph_inj256_  = nullptr; }
}

void DFlashDraft::free_all() {
  destroy_graphs();
  for (void* p : gpu_allocs_) { if (p) (void)hipFree(p); }
  gpu_allocs_.clear();
  for (int s = 0; s < 2; s++) {
    if (ev_h2d_[s]) { (void)hipEventDestroy(ev_h2d_[s]); ev_h2d_[s] = nullptr; }
    if (h_pos_[s]) { (void)hipHostFree(h_pos_[s]); h_pos_[s] = nullptr; }
  }
  if (h_proposal_) { (void)hipHostFree(h_proposal_); h_proposal_ = nullptr; }
  d_feats_ = nullptr;
  d_half_ = nullptr;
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
  if (out != d_part_ && splits > 1) {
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

void DFlashDraft::run_inject_body(Engine& eng, int T) {
  run_lin(eng, fc_, d_feats_, d_denc_, T);
  run_rms(eng, d_denc_, enc_norm_, d_dencn_, T);
  // All ten K/V projections share one prepared encoder input. GEMV reads FP32 directly.
  for (int i = 0; i < 5; i++) {
    DraftLayer& L = layers_[i];
    int h8 = 8;
    run_lin(eng, L.k, d_dencn_, d_dkraw_, T, i != 0);
    void* ar[] = {&d_dkraw_, &L.attn_k_norm, &invf_, &d_dknI_, &d_pos_, &h8};
    eng.launch_kernel("draft_norm_rope", T * 8, 1, 1, 128, ar);
    void* ask[] = {&d_dknI_, &kvK_[i], &d_pos_};
    eng.launch_kernel("draft_store", T * 4, 1, 1, 256, ask);
    run_lin(eng, L.v, d_dencn_, d_dvraw_, T, true);
    void* asv[] = {&d_dvraw_, &kvV_[i], &d_pos_};
    eng.launch_kernel("draft_store", T * 4, 1, 1, 256, asv);
  }
}

void DFlashDraft::run_propose_body(Engine& eng) {
  const bool gguf = fc_.format == DraftLinear::Q4_K;
  int conv_grid = (16 * H + 255) / 256;
  int side0 = 0, side1 = 1, h32 = 32, h8 = 8, n_xh = 16 * H, n_act = 16 * INTER;

  auto conv_in = [&](float* norm, const DraftLinear& proj, float* base) {
    if (gguf) {
      float eps = RMS_EPS;
      void* ar[] = {&d_dx_, &norm, &d_du_, &d_half_, &eps};
      eng.launch_kernel("draft_rms_bf16", 16, 1, 1, 256, ar);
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
      void* ac[] = {&d_dout_, &d_dd_, &base, &d_dx_};
      eng.launch_kernel("draft_conv_add", conv_grid, 1, 1, 256, ac);
    } else {
      void* ac[] = {&d_dout_, &d_dd_, &base, &d_dco_, &side1};
      eng.launch_kernel("draft_conv", conv_grid, 1, 1, 256, ac);
      void* aa[] = {&d_dx_, &d_dco_, &n_xh};
      eng.launch_kernel("add_into", conv_grid, 1, 1, 256, aa);
    }
  };
  auto parts = [&](const DraftLinear& proj) {
    return run_gguf_linear(eng, proj, nullptr, d_part_, 16, true);
  };

  for (int i = 0; i < 5; i++) {
    DraftLayer& L = layers_[i];
    conv_in(L.attn_norm, L.attn_conv_proj, L.attn_conv_base);
    if (gguf) {
      // Q/K/V share the converted convolution output. Consume each partial
      // buffer before the following projection overwrites it.
      _Float16* no_k = nullptr;
      float* no_q = nullptr;
      int sq = parts(L.q);
      void* aq[] = {&d_part_, &L.attn_q_norm, &invf_, &d_dq_, &no_k, &d_pos_, &h32, &sq};
      eng.launch_kernel("draft_sum_rope", 16 * 32, 1, 1, 128, aq);
      int sk = parts(L.k);
      void* ak[] = {&d_part_, &L.attn_k_norm, &invf_, &no_q, &kvK_[i], &d_pos_, &h8, &sk};
      eng.launch_kernel("draft_sum_rope", 16 * 8, 1, 1, 128, ak);
      int sv = parts(L.v);
      void* av[] = {&d_part_, &kvV_[i], &d_pos_, &sv};
      eng.launch_kernel("draft_sum_store", 64, 1, 1, 256, av);
    } else {
      run_lin(eng, L.q, d_du2_, d_dq_, 16);
      void* arq[] = {&d_dq_, &L.attn_q_norm, &invf_, &d_dq_, &d_pos_, &h32};
      eng.launch_kernel("draft_norm_rope", 16 * 32, 1, 1, 128, arq);
      run_lin(eng, L.k, d_du2_, d_dk_, 16);
      void* ark[] = {&d_dk_, &L.attn_k_norm, &invf_, &d_dkn_, &d_pos_, &h8};
      eng.launch_kernel("draft_norm_rope", 16 * 8, 1, 1, 128, ark);
      void* ask[] = {&d_dkn_, &kvK_[i], &d_pos_};
      eng.launch_kernel("draft_store", 64, 1, 1, 256, ask);
      run_lin(eng, L.v, d_du2_, d_dv_, 16);
      void* asv[] = {&d_dv_, &kvV_[i], &d_pos_};
      eng.launch_kernel("draft_store", 64, 1, 1, 256, asv);
    }
    void* aat[] = {&d_dq_, &kvK_[i], &kvV_[i], gguf ? (void*)&d_half_ : (void*)&d_da_, &d_pos_};
    eng.launch_kernel(gguf ? "draft_att_half" : "draft_att2", gguf ? 256 : 512, 1, 1, 256, aat);
    run_lin(eng, L.o, d_da_, d_dout_, 16, gguf);
    conv_out(L.attn_conv_base);

    conv_in(L.ffn_norm, L.ffn_conv_proj, L.ffn_conv_base);
    run_lin(eng, L.gate, d_du2_, d_dm1_, 16, gguf);
    if (gguf) {
      int su = parts(L.up);
      void* asil[] = {&d_dm1_, &d_part_, &d_half_, &n_act, &su};
      eng.launch_kernel("draft_sum_silu", n_act / 256, 1, 1, 256, asil);
      run_lin(eng, L.down, nullptr, d_dout_, 16, true);
    } else {
      run_lin(eng, L.up, d_du2_, d_dm2_, 16);
      void* asil[] = {&d_dm1_, &d_dm2_, &d_dact_, &n_act};
      eng.launch_kernel("silu_mul", (n_act + 255) / 256, 1, 1, 256, asil);
      run_lin(eng, L.down, d_dact_, d_dout_, 16);
    }
    conv_out(L.ffn_conv_base);
  }

  run_rms(eng, d_dx_, output_norm_, d_dz_, 16);
  // Teacher lm_head via fast FP16-WMMA (supports both ternary Q4 and GGUF models!)
  int vocab = VOCAB;
  eng.run_lm_head_t16(d_dz_);
  float* d_lb = eng.d_logits_batch();
  int* d_pids = eng.d_pick_ids();
  float* d_pvals = eng.d_pick_vals();
  void* am[] = {&d_lb, &d_pids, &d_pvals, &vocab};
  eng.launch_kernel("draft_argmax", 16, 1, 1, 256, am);
}

void DFlashDraft::ensure_graphs(Engine& eng) {
  if (graph_propose_) return;
  hipStream_t st = eng.stream();
  int zero = 0;
  CK_HIP(hipMemcpyAsync(d_pos_, &zero, 4, hipMemcpyHostToDevice, st));
  CK_HIP(hipMemcpyAsync(d_dx_, mask_rows_, 16 * H * sizeof(float), hipMemcpyDeviceToDevice, st));
  CK_HIP(hipStreamSynchronize(st));

  // All draft launches use the engine's current non-default stream.
  auto capture = [&](auto fn) -> hipGraphExec_t {
    hipGraph_t g = nullptr;
    hipGraphExec_t exec = nullptr;
    CK_HIP(hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed));
    fn();
    CK_HIP(hipStreamEndCapture(st, &g));
    CK_HIP(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CK_HIP(hipGraphDestroy(g));
    return exec;
  };
  // Warm up kernel handles first
  run_inject_body(eng, 1);
  run_inject_body(eng, 16);
  run_inject_body(eng, maxt_);
  run_propose_body(eng);
  CK_HIP(hipStreamSynchronize(st));

  graph_inj1_    = capture([&]() { run_inject_body(eng, 1); });
  graph_inj16_   = capture([&]() { run_inject_body(eng, 16); });
  graph_inj256_  = capture([&]() { run_inject_body(eng, maxt_); });
  graph_propose_ = capture([&]() { run_propose_body(eng); });
}

void DFlashDraft::inject(Engine& eng, int p0, int T) {
  if (!ready_ || T <= 0) return;
  hipStream_t st = eng.stream();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  CK_HIP(hipEventSynchronize(ev_h2d_[slot]));
  *h_pos_[slot] = p0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], 4, hipMemcpyHostToDevice, st));
  CK_HIP(hipEventRecord(ev_h2d_[slot], st));
  if (T == 1 && graph_inj1_) CK_HIP(hipGraphLaunch(graph_inj1_, st));
  else if (T == 16 && graph_inj16_) CK_HIP(hipGraphLaunch(graph_inj16_, st));
  else if (T == maxt_ && graph_inj256_) CK_HIP(hipGraphLaunch(graph_inj256_, st));
  else run_inject_body(eng, T);
}

void DFlashDraft::propose(Engine& eng, int anchor_tok, int pos, int out15[15]) {
  hipStream_t st = eng.stream();
  // Dedicated pinned staging is safe to reuse after the previous result copy.
  // This lets us enqueue behind an in-flight injection without waiting on it.
  eng.weights().embed.embed_rows(&anchor_tok, 1, h_proposal_->anchor);
  h_proposal_->pos = pos;
  CK_HIP(hipMemcpyAsync(d_pos_, &h_proposal_->pos, sizeof(int), hipMemcpyHostToDevice, st));
  CK_HIP(hipMemcpyAsync(d_dx_, h_proposal_->anchor, H * sizeof(float), hipMemcpyHostToDevice, st));
  CK_HIP(hipMemcpyAsync(d_dx_ + H, mask_rows_ + H, (size_t)15 * H * 4, hipMemcpyDeviceToDevice, st));
  CK_HIP(hipGraphLaunch(graph_propose_, st));
  CK_HIP(hipMemcpyAsync(h_proposal_->picks, eng.d_pick_ids() + 1, 15 * sizeof(int), hipMemcpyDeviceToHost, st));
  CK_HIP(hipStreamSynchronize(st));
  std::memcpy(out15, h_proposal_->picks, 15 * sizeof(int));
}

void DFlashDraft::save_kv_to_host(std::vector<std::vector<uint16_t>>& dk, std::vector<std::vector<uint16_t>>& dv) const {
  dk.resize(5); dv.resize(5);
  size_t elems = 2064ull * 1024;
  for (int i = 0; i < 5; i++) {
    dk[i].resize(elems); dv[i].resize(elems);
    CK_HIP(hipMemcpy(dk[i].data(), kvK_[i], elems * 2, hipMemcpyDeviceToHost));
    CK_HIP(hipMemcpy(dv[i].data(), kvV_[i], elems * 2, hipMemcpyDeviceToHost));
  }
}

void DFlashDraft::restore_kv_from_host(const std::vector<std::vector<uint16_t>>& dk, const std::vector<std::vector<uint16_t>>& dv) {
  size_t elems = 2064ull * 1024;
  for (int i = 0; i < 5; i++) {
    CK_HIP(hipMemcpy(kvK_[i], dk[i].data(), elems * 2, hipMemcpyHostToDevice));
    CK_HIP(hipMemcpy(kvV_[i], dv[i].data(), elems * 2, hipMemcpyHostToDevice));
  }
}

} // namespace rdna4
