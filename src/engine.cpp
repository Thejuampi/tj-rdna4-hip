#include "engine.h"
#include "draft.h"
#include "sampler.h"
#include "weight_delta.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace rdna4 {
namespace {

struct PrefillEvent {
  hipEvent_t handle = nullptr;
  ~PrefillEvent() {
    if (handle) (void)hipEventDestroy(handle);
  }
};

// Identical split boundaries for decode GEMV and the small-batch WMMA path.
constexpr int gguf_splits(int rows, int K) {
  int gx = (rows + 127) / 128;
  return (gx <= 4) ? std::min(K >> 8, 26) : (gx <= 64) ? 4 : (gx <= 160) ? 2 : 1;
}

constexpr int Q_SPLITS = gguf_splits(Q_DIM, H);
constexpr int KV_SPLITS = gguf_splits(KV_DIM, H);
constexpr int FFN_SPLITS = gguf_splits(INTER, H);
static_assert(Q_SPLITS == 4 && KV_SPLITS == 26 && FFN_SPLITS == 2);
static_assert(INTER == 19968 && INTER % 256 == 0);

} // namespace

struct Engine::DeviceDelta {
  DeltaSlots slots{};
  bool residual = false;
  uint8_t* data = nullptr;
  hipModule_t module = nullptr;
  ~DeviceDelta() {
    if (data) (void)hipFree(data);
    if (module) (void)hipModuleUnload(module);
  }
};

bool Engine::load_weight_delta(std::string* err) {
  try {
    if (!weights_.is_gguf) throw std::runtime_error("weight deltas require the Base GGUF");
    auto host = read_weight_delta(cfg_.weight_delta_path, cfg_.model_dir);
    auto dev = std::make_unique<DeviceDelta>();
    dev->slots = host.slots;
    dev->residual = host.residual;
    auto check = [](hipError_t e, const char* op) {
      if (e != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(e));
    };
    const auto module = std::filesystem::path(cfg_.hsaco_path).parent_path() / "weight_delta.hsaco";
    check(hipModuleLoad(&dev->module, module.string().c_str()), "loading weight_delta.hsaco");
    hipFunction_t fn = nullptr;
    check(hipModuleGetFunction(&fn, dev->module, "weight_delta"), "resolving weight_delta");
    check(hipMalloc(reinterpret_cast<void**>(&dev->data), host.payload.size()), "allocating factors");
    check(hipMemcpy(dev->data, host.payload.data(), host.payload.size(), hipMemcpyHostToDevice),
          "uploading factors");
    fn_cache_.emplace("weight_delta", fn);
    delta_ = std::move(dev);
    std::printf("[WEIGHT-DELTA] %s (%s, %zu bytes)\n", cfg_.weight_delta_path.c_str(),
                delta_->residual ? "residual" : "projection", host.payload.size());
    return true;
  } catch (const std::exception& e) {
    if (err) *err = "weight delta " + cfg_.weight_delta_path + ": " + e.what();
    return false;
  }
}

Engine::Engine() = default;
Engine::~Engine() { shutdown(); }

bool Engine::init(const EngineConfig& cfg, std::string* err) {
  cfg_ = cfg;
  CK_HIP(hipInit(0));
  CK_HIP(hipSetDevice(0));
  CK_HIP(hipStreamCreate(&stream_));
  CK_HIP(hipStreamCreateWithFlags(&cap_stream_, hipStreamNonBlocking));

  hipError_t e = hipModuleLoad(&mod_, cfg_.hsaco_path.c_str());
  if (e != hipSuccess) {
    if (err) *err = "hipModuleLoad failed for " + cfg_.hsaco_path + ": " + hipGetErrorString(e);
    return false;
  }

  if (!weights_.load(cfg_.model_dir, mod_, cfg_.fp32_q4_scales, err)) {
    return false;
  }
  if (!cfg_.weight_delta_path.empty() && !load_weight_delta(err)) return false;

  alloc_workspace();
  kv_.init(cfg_.max_ctx, cfg_.initial_kv_tokens);
  reset();
  if (!cfg_.draft_path.empty()) {
    draft_ = std::make_unique<DFlashDraft>();
    if (!draft_->load(*this, cfg_.draft_path, err)) {
      draft_.reset();
      return false;
    }
  } else if (cfg_.use_graphs) {
    ensure_graphs();
  }
  print_mem_stats("engine-ready");
  return true;
}

void Engine::shutdown() {
  if (delta_ && stream_) (void)hipStreamSynchronize(stream_);
  destroy_graphs();
  d_draft_feats_ = nullptr;
  draft_.reset();
  delta_.reset();
  graphs_warmed_ = false;
  clear_prefix_ckpt();
  kv_.free_all();
  free_workspace();
  weights_.free_all();
  fn_cache_.clear();
  if (mod_) { (void)hipModuleUnload(mod_); mod_ = nullptr; }
  if (cap_stream_) { (void)hipStreamDestroy(cap_stream_); cap_stream_ = nullptr; }
  if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
}

void Engine::alloc_workspace() {
  const int M = cfg_.max_t;
  const bool gguf = weights_.is_gguf;
  const int S_ATTN = 32;
  const int S_GEMM = 8;

  size_t off = 0;
  auto reserve = [&](size_t bytes) {
    size_t cur = off;
    off += align_up(bytes, 256);
    return cur;
  };

  size_t o_eraw     = reserve((size_t)M * H * 4);
  size_t o_x        = reserve((size_t)M * H * 4);
  size_t o_h        = reserve((size_t)M * H * 4);
  size_t o_obuf     = reserve((size_t)M * H * 4);
  // Post-attention consumes obuf before the FFN writes downbuf.
  size_t o_downbuf  = gguf ? o_obuf : reserve((size_t)M * H * 4);
  size_t o_xnorm    = reserve((size_t)(gguf ? 16 : M) * H * 4);
  size_t o_qbuf     = reserve((size_t)M * Q_DIM * 4);
  size_t o_gatebuf  = reserve((size_t)M * Q_DIM * 4);
  size_t o_attnbuf  = reserve((size_t)M * Q_DIM * 4);
  size_t o_gatedbuf = reserve((size_t)(gguf ? 1 : M) * Q_DIM * 4);
  size_t o_kbuf     = reserve((size_t)M * KV_DIM * 4);
  size_t o_vbuf     = reserve((size_t)M * KV_DIM * 4);
  size_t o_m1       = reserve((size_t)M * INTER * 4);
  size_t o_m2       = reserve((size_t)M * INTER * 4);
  size_t o_act      = reserve((size_t)(gguf ? 1 : M) * INTER * 4);
  size_t o_z        = gguf ? 0 : reserve((size_t)M * INTER * 4);
  size_t o_zh       = reserve((size_t)M * INTER * 2);
  size_t o_qa       = gguf ? 0 : reserve((size_t)M * INTER * 1);
  size_t o_asc      = gguf ? 0 : reserve((size_t)(INTER / 128) * M * 4);
  // The two groups reuse the same arena, with at most 16 tokens in either.
  static_assert(2 * (Q_SPLITS * Q_DIM + KV_SPLITS * KV_DIM) <= S_GEMM * INTER);
  static_assert(2 * FFN_SPLITS * INTER <= S_GEMM * INTER);
  size_t part_floats = std::max<size_t>((size_t)S_GEMM * 16 * INTER, (size_t)16 * M * KV_DIM);
  size_t o_part     = reserve(part_floats * 4);
  size_t o_aacc     = reserve((size_t)S_ATTN * 16 * Q_DIM * 4);
  size_t o_am       = reserve((size_t)S_ATTN * 16 * HEADS * 4);
  size_t o_al       = reserve((size_t)S_ATTN * 16 * HEADS * 4);
  // The target and draft heads run outside the layer loop, after m1 dies.
  size_t o_logits   = gguf && (size_t)M * INTER >= 16ull * VOCAB
                        ? o_m1 : reserve((size_t)16 * VOCAB * 4);
  size_t o_pos      = reserve(16);
  size_t o_pid      = reserve(16 * 4);
  size_t o_pval     = reserve(16 * 4);

  arena_bytes_ = off;
  CK_HIP(hipMalloc(reinterpret_cast<void**>(&d_arena_), arena_bytes_));
  auto ptr = [&](size_t o) { return d_arena_ + o; };
  d_wslab_        = nullptr;
  d_eraw_         = reinterpret_cast<float*>(ptr(o_eraw));
  d_x_            = reinterpret_cast<float*>(ptr(o_x));
  d_h_            = reinterpret_cast<float*>(ptr(o_h));
  d_obuf_         = reinterpret_cast<float*>(ptr(o_obuf));
  d_downbuf_      = reinterpret_cast<float*>(ptr(o_downbuf));
  d_xnorm_        = reinterpret_cast<float*>(ptr(o_xnorm));
  d_qbuf_         = reinterpret_cast<float*>(ptr(o_qbuf));
  d_gatebuf_      = reinterpret_cast<float*>(ptr(o_gatebuf));
  d_attnbuf_      = reinterpret_cast<float*>(ptr(o_attnbuf));
  d_gatedbuf_     = reinterpret_cast<float*>(ptr(o_gatedbuf));
  d_kbuf_         = reinterpret_cast<float*>(ptr(o_kbuf));
  d_vbuf_         = reinterpret_cast<float*>(ptr(o_vbuf));
  d_m1_           = reinterpret_cast<float*>(ptr(o_m1));
  d_m2_           = reinterpret_cast<float*>(ptr(o_m2));
  d_act_          = reinterpret_cast<float*>(ptr(o_act));
  d_z_            = gguf ? nullptr : reinterpret_cast<float*>(ptr(o_z));
  d_zh_           = reinterpret_cast< _Float16* >(ptr(o_zh));
  d_qa_           = gguf ? nullptr : reinterpret_cast<int8_t*>(ptr(o_qa));
  d_asc_          = gguf ? nullptr : reinterpret_cast<float*>(ptr(o_asc));
  d_part_         = reinterpret_cast<float*>(ptr(o_part));
  d_attn_acc_     = reinterpret_cast<float*>(ptr(o_aacc));
  d_attn_m_       = reinterpret_cast<float*>(ptr(o_am));
  d_attn_l_       = reinterpret_cast<float*>(ptr(o_al));
  d_logits_batch_ = reinterpret_cast<float*>(ptr(o_logits));
  d_pos_          = reinterpret_cast<int*>(ptr(o_pos));
  d_pick_ids_     = reinterpret_cast<int*>(ptr(o_pid));
  d_pick_vals_    = reinterpret_cast<float*>(ptr(o_pval));

  for (int s = 0; s < 2; s++) {
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_eraw_[s]), (size_t)M * H * 4, hipHostMallocDefault));
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_pos_[s]), sizeof(int), hipHostMallocDefault));
    CK_HIP(hipEventCreateWithFlags(&ev_h2d_[s], hipEventDisableTiming));
    CK_HIP(hipEventRecord(ev_h2d_[s], stream_));
  }
  CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_pick_ids_), 16 * sizeof(int), hipHostMallocDefault));
  std::printf("[ARENA] unified GPU workspace = %.1f MiB (MAXT=%d)\n", arena_bytes_ / (1024.0 * 1024.0), M);
}

void Engine::free_workspace() {
  if (d_arena_) { (void)hipFree(d_arena_); d_arena_ = nullptr; }
  for (int s = 0; s < 2; s++) {
    if (ev_h2d_[s]) { (void)hipEventDestroy(ev_h2d_[s]); ev_h2d_[s] = nullptr; }
    if (h_eraw_[s]) { (void)hipHostFree(h_eraw_[s]); h_eraw_[s] = nullptr; }
    if (h_pos_[s])  { (void)hipHostFree(h_pos_[s]);  h_pos_[s]  = nullptr; }
  }
  if (h_pick_ids_) { (void)hipHostFree(h_pick_ids_); h_pick_ids_ = nullptr; }
}

hipFunction_t Engine::get_fn(const char* name) {
  auto it = fn_cache_.find(name);
  if (it != fn_cache_.end()) return it->second;
  hipFunction_t fn = nullptr;
  CK_HIP(hipModuleGetFunction(&fn, mod_, name));
  fn_cache_.emplace(name, fn);
  return fn;
}

void Engine::launch_kernel(const char* name, int gx, int gy, int gz, int bx, void** args, hipStream_t st) {
  CK_HIP(hipModuleLaunchKernel(get_fn(name), gx, gy, gz, bx, 1, 1, 0, st ? st : stream_, args, nullptr));
}

void Engine::launch_timed(int bucket, const char* name, int gx, int gy, int gz, int bx, void** args) {
  if (!prof_) {
    launch_kernel(name, gx, gy, gz, bx, args);
    return;
  }
  CK_HIP(hipEventRecord(prof_->ev0, stream_));
  launch_kernel(name, gx, gy, gz, bx, args);
  CK_HIP(hipEventRecord(prof_->ev1, stream_));
  CK_HIP(hipEventSynchronize(prof_->ev1));
  float dt = 0.f;
  CK_HIP(hipEventElapsedTime(&dt, prof_->ev0, prof_->ev1));
  prof_->ms[bucket] += dt;
  prof_->calls[bucket]++;
}

void Engine::reset() {
  pos_ = 0;
  resident_ids_.clear();
  ngram4_.clear();
  ngram_indexed_ = 0;
}

void Engine::set_draft_feats(float* d_feats_buf) {
  if (d_draft_feats_ != d_feats_buf) {
    d_draft_feats_ = d_feats_buf;
    destroy_graphs();
  }
}

void Engine::wait_h2d(int slot) { CK_HIP(hipEventSynchronize(ev_h2d_[slot])); }
void Engine::record_h2d(int slot) { CK_HIP(hipEventRecord(ev_h2d_[slot], stream_)); }

void Engine::upload_pos(int pos0, int slot) {
  *h_pos_[slot] = pos0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], sizeof(int), hipMemcpyHostToDevice, stream_));
}

void Engine::embed_to_gpu(const int* ids, int T, float* d_dst) {
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(ids, T, h_eraw_[slot]);
  CK_HIP(hipMemcpyAsync(d_dst, h_eraw_[slot], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);
}

void Engine::destroy_graphs() {
  if (graph_dec1_)   { (void)hipGraphExecDestroy(graph_dec1_);   graph_dec1_   = nullptr; }
  if (graph_ver16_)  { (void)hipGraphExecDestroy(graph_ver16_);  graph_ver16_  = nullptr; }
  if (graph_pre256_) { (void)hipGraphExecDestroy(graph_pre256_); graph_pre256_ = nullptr; }
  graph_kv_gen_ = UINT64_MAX;
}

void Engine::ensure_graphs() {
  if (!cfg_.use_graphs) return;
  if (graph_dec1_ && graph_ver16_ && graph_pre256_ && graph_kv_gen_ == kv_.generation) return;
  destroy_graphs();

  hipStream_t saved = stream_;
  if (!graphs_warmed_) {
    // Warm up lazily cached functions only once at pos_ == 0 (never overwrite live KV!)
    int dummy_pos = 0;
    CK_HIP(hipMemsetAsync(d_eraw_, 0, (size_t)cfg_.max_t * H * 4, saved));
    CK_HIP(hipMemcpyAsync(d_pos_, &dummy_pos, sizeof(int), hipMemcpyHostToDevice, saved));
    CK_HIP(hipStreamSynchronize(saved));
    run_forward_body(1, true); run_head_t1(1);
    run_forward_body(16, true); run_head_t16();
    run_forward_body(cfg_.max_t, false);
    CK_HIP(hipStreamSynchronize(saved));
    graphs_warmed_ = true;
  }
  if (d_draft_feats_) {
    (void)get_fn("capture_feat");
  }

  auto capture = [&](auto fn) -> hipGraphExec_t {
    hipGraph_t g = nullptr;
    hipGraphExec_t exec = nullptr;
    stream_ = cap_stream_;
    CK_HIP(hipStreamBeginCapture(cap_stream_, hipStreamCaptureModeRelaxed));
    fn();
    CK_HIP(hipStreamEndCapture(cap_stream_, &g));
    stream_ = saved;
    CK_HIP(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));
    CK_HIP(hipGraphDestroy(g));
    return exec;
  };

  graph_dec1_   = capture([&]() { run_forward_body(1, true); run_head_t1(1); });
  graph_ver16_  = capture([&]() { run_forward_body(16, true); run_head_t16(); });
  graph_pre256_ = capture([&]() { run_forward_body(cfg_.max_t, false); });
  graph_kv_gen_ = kv_.generation;
  std::printf("[GRAPHS] captured decode(1) + verify(16, FP16-WMMA) + prefill(%d)\n", cfg_.max_t);
  std::fflush(stdout);
}

// =========================================================================
// Linear dispatches:
//   - T == 1:    P2PERM exact GEMV (nsk=8, 553 GB/s!)
//   - T <= 16:   LOSSLESS FP16-WMMA (P2PERM / Q4 -> ZERO INT8 act quant error!)
//   - T > 16:    P2PERM DB 4p INT8-WMMA (83.5 ms 52L, bit-exact s8+r+exp2_lut!)
// =========================================================================
void Engine::run_linear(const TernaryWeight& w, float* xin, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&xin, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_f16", K >> 9, 1, 1, 128, ah);
    int nsk = 8, gx = (rows + 127) / 128;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &rows, &K, &nsk};
    launch_timed(2, "gemv_p2_f16z_sk", gx, nsk, 1, 256, ag);
    void* as[] = {&d_part_, &out, &rows, &nsk};
    launch_timed(8, "sum_partials", (rows / 4 + 255) / 256, 1, 1, 256, as);
    return;
  }
  if (T <= 16) {
    void* ap[] = {&xin, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_f16", T * (K >> 9), 1, 1, 128, ap);
    int gx = (rows + 127) / 128;
    int nsk = (gx <= 64) ? 8 : 2;
    int total_out = T * rows;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &T, &rows, &K, &nsk};
    launch_timed(2, "gemm_f16_v16_p2_gs_sk", gx, 1, nsk, 256, ag);
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    return;
  }
  void* ap[] = {&xin, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_i8b_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                const_cast<float**>(&w.r), &out, &T, &rows, &K};
  launch_timed(2, "gemm_p2_db_4p", gx * gy, 1, 1, 256, ag);
}

void Engine::run_linear_q(const QuantWeight& w, float* xin, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&xin, const_cast<float**>(&w.d), &d_z_, &K};
    launch_timed(1, "prep_hadamard_v2", K >> 9, 1, 1, 128, ah);
    if (rows <= 512 && K >= 1024) {
      const char* fn = w.f16_s ? "gemv_q4_nosk_f16" : "gemv_q4_nosk_f32";
      void* ag[] = {&d_z_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &out, &rows, &K};
      launch_timed(3, fn, (rows + 1) / 2, 1, 1, 256, ag);
    } else {
      const char* fn = w.f16_s ? "gemv_q4_f16" : "gemv_q4_f32";
      void* ag[] = {&d_z_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &out, &rows, &K};
      launch_timed(3, fn, (rows + 7) / 8, 1, 1, 256, ag);
    }
    return;
  }
  if (T <= 16) {
    // LOSSLESS FP16-WMMA for k_proj/v_proj at verify16 (split-K saturates all 32 WGPs!)
    void* ap[] = {&xin, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_f16", T * (K >> 9), 1, 1, 128, ap);
    if (rows <= 512 && K >= 2048) {
      int nsk = 26;
      int total_out = T * rows;
      const char* fn = w.f16_s ? "gemm_q4_f16_16_sk_f16" : "gemm_q4_f16_16_sk_f32";
      void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &d_part_, &T, &rows, &K, &nsk};
      launch_timed(3, fn, (rows + 127) / 128, 1, nsk, 256, ag);
      void* as[] = {&d_part_, &out, &total_out, &nsk};
      launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    } else {
      const char* fn = w.f16_s ? "gemm_q4_f16_16_f16" : "gemm_q4_f16_16_f32";
      void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &out, &T, &rows, &K};
      launch_timed(3, fn, (rows + 127) / 128, 1, 1, 256, ag);
    }
    return;
  }
  const char* fn_sk = w.f16_s ? "gemm_q4_i8_sk128_f16" : "gemm_q4_i8_sk128_f32";
  void* ap[] = {&xin, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_i8b_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  int skchunk = 512;
  int nsk = (K + skchunk - 1) / skchunk;
  int total_out = T * rows;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.q), const_cast<void**>(&w.s), &d_part_, &T, &rows, &K, &skchunk};
  launch_timed(3, fn_sk, gx, gy, nsk, 256, ag);
  void* as[] = {&d_part_, &out, &total_out, &nsk};
  launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
}

void Engine::run_o_proj(const TernaryWeight& w, float* attn, float* gate, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&attn, &gate, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_sig_f16", K >> 9, 1, 1, 128, ah);
    int nsk = 8, gx = (rows + 127) / 128;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &rows, &K, &nsk};
    launch_timed(2, "gemv_p2_f16z_sk", gx, nsk, 1, 256, ag);
    void* as[] = {&d_part_, &out, &rows, &nsk};
    launch_timed(8, "sum_partials", (rows / 4 + 255) / 256, 1, 1, 256, as);
    return;
  }
  if (T <= 16) {
    void* ap[] = {&attn, &gate, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_sig_f16", T * (K >> 9), 1, 1, 128, ap);
    int gx = (rows + 127) / 128;
    int nsk = (gx <= 64) ? 8 : 2;
    int total_out = T * rows;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &T, &rows, &K, &nsk};
    launch_timed(2, "gemm_f16_v16_p2_gs_sk", gx, 1, nsk, 256, ag);
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    return;
  }
  void* ap[] = {&attn, &gate, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_i8b_sig_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                const_cast<float**>(&w.r), &out, &T, &rows, &K};
  launch_timed(2, "gemm_p2_db_4p", gx * gy, 1, 1, 256, ag);
}

void Engine::run_linear_silu_down(const TernaryWeight& w, float* m1, float* m2, float* out, int T) {
  int K = w.K, rows = w.rows;
  if (T == 1) {
    void* ah[] = {&m1, &m2, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_silu_f16", K >> 9, 1, 1, 128, ah);
    int nsk = 8, gx = (rows + 127) / 128;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &rows, &K, &nsk};
    launch_timed(2, "gemv_p2_f16z_sk", gx, nsk, 1, 256, ag);
    void* as[] = {&d_part_, &out, &rows, &nsk};
    launch_timed(8, "sum_partials", (rows / 4 + 255) / 256, 1, 1, 256, as);
    return;
  }
  if (T <= 16) {
    void* ap[] = {&m1, &m2, const_cast<float**>(&w.d), &d_zh_, &K};
    launch_timed(1, "prep_hadamard_silu_f16", T * (K >> 9), 1, 1, 128, ap);
    int gx = (rows + 127) / 128;
    int nsk = (gx <= 64) ? 8 : 2;
    int total_out = T * rows;
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                  const_cast<float**>(&w.r), &d_part_, &T, &rows, &K, &nsk};
    launch_timed(2, "gemm_f16_v16_p2_gs_sk", gx, 1, nsk, 256, ag);
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    return;
  }
  void* ap[] = {&m1, &m2, const_cast<float**>(&w.d), &d_qa_, &d_asc_, &K, &T};
  launch_timed(1, "prep_quant_silu_v2", T * (K >> 9), 1, 1, 128, ap);
  int gx = (rows + 127) / 128;
  int gy = (T + 63) / 64;
  void* ag[] = {&d_qa_, &d_asc_, const_cast<uint8_t**>(&w.p2), const_cast<uint32_t**>(&w.gs),
                const_cast<float**>(&w.r), &out, &T, &rows, &K};
  launch_timed(2, "gemm_p2_db_4p", gx * gy, 1, 1, 256, ag);
}

static const char* ggml_kernel_suffix(uint32_t type) {
  switch (type) {
    case GGML_TYPE_Q8_0:    return "Q8_0";
    case GGML_TYPE_Q2_0:    return "Q2_0";
    case GGML_TYPE_Q2_K:    return "Q2_K";
    case GGML_TYPE_Q3_K:    return "Q3_K";
    case GGML_TYPE_Q4_K:    return "Q4_K";
    case GGML_TYPE_Q5_K:    return "Q5_K";
    case GGML_TYPE_Q6_K:    return "Q6_K";
    case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
    case GGML_TYPE_IQ2_XS:  return "IQ2_XS";
    case GGML_TYPE_IQ2_S:   return "IQ2_S";
    case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
    case GGML_TYPE_IQ3_S:   return "IQ3_S";
    case GGML_TYPE_IQ1_S:   return "IQ1_S";
    case GGML_TYPE_IQ1_M:   return "IQ1_M";
    case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
    default:
      std::fprintf(stderr, "Unsupported GGML quant type %u in kernel dispatch\n", type);
      std::exit(1);
  }
}

struct GgufPre64 {
  int gx, gy, nsk;
  bool direct;
};

static constexpr GgufPre64 gguf_pre64(const GgufWeight& w, int T, int max_t) {
  int gx = (w.rows + 63) / 64;
  int gy = (T + 255) / 256;
  int nsb = w.K >> 8;
  int nsk = (gx <= 8 && T <= max_t) ? std::min(nsb, 13) : 1;
  bool direct = T == 256 && nsk == 1 && (w.rows & 63) == 0 && w.K > 0 && (w.K & 255) == 0;
  return {gx, gy, nsk, direct};
}

// The row-major layout, when needed, always starts at d_zh_. A mixed group
// (e.g. Q/gate and split-K K/V) gets both layouts from one conversion.
const _Float16* Engine::prepare_gguf_input(const float* xin, int T, int K,
                                           std::initializer_list<const GgufWeight*> consumers) {
  if (T == 1) return nullptr;
  int n = T * K;
  if (T == 256) {
    bool need_packed = false, need_plain = false;
    for (const auto* w : consumers) {
      if (w->K != K) { need_packed = false; break; }
      if (gguf_pre64(*w, T, cfg_.max_t).direct) need_packed = true;
      else need_plain = true;
    }
    if (need_packed && (size_t)n * (need_plain ? 2 : 1) <= (size_t)cfg_.max_t * INTER) {
      _Float16* plain = need_plain ? d_zh_ : nullptr;
      _Float16* packed = need_plain ? d_zh_ + n : d_zh_;
      void* ac[] = {&xin, &packed, &plain, &n};
      launch_timed(1, "f32_to_f16_packed256", n / (256 * 8), 1, 1, 256, ac);
      return packed;
    }
  }
  void* ac[] = {&xin, &d_zh_, &n};
  launch_timed(1, "f32_to_f16_plain", (n + 255) / 256, 1, 1, 256, ac);
  return nullptr;
}

void Engine::launch_gguf_splitk(const GgufWeight& w, float* xin, float* dst, int T, int nsk, int bucket) {
  int K = w.K, rows = w.rows, gx = (rows + 127) / 128;
  const char* suf = ggml_kernel_suffix(w.type);
  char kname[64];
  if (T == 1) {
    std::snprintf(kname, sizeof(kname), "ggml_gemv_sk_%s", suf);
    void* ag[] = {&xin, const_cast<uint8_t**>(&w.data), &dst, &rows, &K, &nsk};
    // Change only the number of rows per workgroup. Each dot product
    // still uses the same wave lanes and split boundaries.
    if (!delta_ && !d_draft_feats_ && (rows == H || rows == INTER))
      launch_timed(bucket, kname, (rows + 63) / 64, nsk, 1, 128, ag);
    else
      launch_timed(bucket, kname, gx, nsk, 1, 256, ag);
  } else {
    std::snprintf(kname, sizeof(kname), "ggml_gemm_v16_sk_%s", suf);
    void* ag[] = {&d_zh_, const_cast<uint8_t**>(&w.data), &dst, &T, &rows, &K, &nsk};
    launch_timed(bucket, kname, gx, 1, nsk, 256, ag);
  }
}

void Engine::run_gguf_linear(const GgufWeight& w, float* xin, float* out, int T, bool x_already_f16,
                             int bucket, const _Float16* packed256) {
  int K = w.K, rows = w.rows;
  if (T > 1 && !x_already_f16) packed256 = prepare_gguf_input(xin, T, K, {&w});

  if (T <= 16) {
    int nsk = gguf_splits(rows, K);
    launch_gguf_splitk(w, xin, nsk > 1 ? d_part_ : out, T, nsk, bucket);
    if (nsk > 1) {
      int total_out = T * rows;
      void* as[] = {&d_part_, &out, &total_out, &nsk};
      launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
    }
    return;
  }

  const char* suf = ggml_kernel_suffix(w.type);
  char kname[64];
  // Prefill T > 16: cooperative 64x256 WMMA (1x weight read & 1x dequant across all 256 tokens!)
  auto [gx, gy, nsk, direct] = gguf_pre64(w, T, cfg_.max_t);
  bool use_packed = direct && packed256;
  const _Float16* xh = use_packed ? packed256 : d_zh_;
  std::snprintf(kname, sizeof(kname), use_packed ? "ggml_gemm_pre64_direct_%s" : "ggml_gemm_pre64_%s", suf);
  float* dst = (nsk > 1) ? d_part_ : out;
  void* ag[] = {&xh, const_cast<uint8_t**>(&w.data), &dst, &T, &rows, &K, &nsk};
  launch_timed(bucket, kname, gx * gy, nsk, 1, 256, ag);
  if (nsk > 1) {
    int total_out = T * rows;
    void* as[] = {&d_part_, &out, &total_out, &nsk};
    launch_timed(8, "sum_partials", ((total_out / 4) + 255) / 256, 1, 1, 256, as);
  }
}

void Engine::apply_weight_delta(int layer, int branch, int T, float* y, const float* x,
                                const _Float16* packed) {
  const auto& slot = delta_->slots[layer][branch];
  if (!slot.rank) return;
  int rank = slot.rank, k = branch ? INTER : Q_DIM;
  int layout = !delta_->residual ? 0 : T == 1 ? 1 : packed ? 3 : 2;
  const void* input = T == 1 ? static_cast<const void*>(x) :
                               static_cast<const void*>(packed ? packed : d_zh_);
  const auto* gains = reinterpret_cast<const float*>(delta_->data + slot.offset);
  void* args[] = {&y, &input, &gains, &rank, &k, &layout};
  launch_timed(12, "weight_delta", T, 1, 1, 256, args);
}

void Engine::run_forward_body(int T, bool with_head) {
  // One choice outside the layer loop. The unpatched graph has no delta nodes.
  if (delta_) run_forward_impl<true>(T, with_head);
  else run_forward_impl<false>(T, with_head);
}

template<bool Patched>
void Engine::run_forward_impl(int T, bool with_head) {
  int hdim = H, mode2 = 2, mode0 = 0;
  float eps = RMS_EPS, peps = POST_NORM_EPS, qs = Q_SCALE;
  void* ae[] = {&d_eraw_, &weights_.final_norm, &d_x_, &hdim, &eps, &mode2};
  launch_timed(0, "rms_norm", T, 1, 1, 256, ae);

  static const int CAP_SLOTS[LAYERS] = {
    -1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
     4,-1,-1
  };

  // A fused FFN boundary produces the next layer's input. Decide for the
  // entire chain before replacing any FP32 d_h_ producer.
  auto direct = [&](const GgufWeight& w, int rows, int k) {
    return w.rows == rows && w.K == k && gguf_pre64(w, T, cfg_.max_t).direct;
  };
  auto split_q8 = [&](const GgufWeight& w) {
    return w.type == GGML_TYPE_Q8_0 && w.rows == 256 && w.K == 6656 &&
           gguf_pre64(w, T, cfg_.max_t).nsk == 13;
  };
  const bool packed_chain = weights_.is_gguf && T == 256 && cfg_.max_t == 256 &&
      LAYERS == 52 && H == 6656 && Q_DIM == 4096 && KV_DIM == 256 && INTER == 19968 &&
      std::all_of(weights_.layers.begin(), weights_.layers.end(), [&](const LayerWeights& L) {
        return direct(L.g_q, Q_DIM, H) && direct(L.g_gate, Q_DIM, H) && direct(L.g_o, H, Q_DIM) &&
               direct(L.g_mlp_gate, INTER, H) && direct(L.g_mlp_up, INTER, H) &&
               direct(L.g_mlp_down, H, INTER) && split_q8(L.g_k) && split_q8(L.g_v);
      });
  // Prefill tails can also have 1 or 16 tokens. Keep them and GLMDLT01 on
  // the original projection sequence. Only group the fixed split-K shapes.
  const bool grouped = !Patched && with_head && weights_.is_gguf && (T == 1 || T == 16) &&
      std::all_of(weights_.layers.begin(), weights_.layers.end(), [](const LayerWeights& L) {
        auto shape = [](const GgufWeight& w, int rows) { return w.rows == rows && w.K == H; };
        return shape(L.g_q, Q_DIM) && shape(L.g_k, KV_DIM) && shape(L.g_v, KV_DIM) &&
               shape(L.g_gate, Q_DIM) && shape(L.g_mlp_gate, INTER) && shape(L.g_mlp_up, INTER);
      });
  // The base model's one-token graph can carry the next normalized input
  // in d_h_. Keep prefill tails, verification, and the patch path separate.
  static_assert(gguf_splits(H, Q_DIM) == 4 && gguf_splits(H, INTER) == 4);
  const bool raw = grouped && T == 1 && !d_draft_feats_ &&
      std::all_of(weights_.layers.begin(), weights_.layers.end(), [](const LayerWeights& L) {
        return L.g_o.rows == H && L.g_o.K == Q_DIM && L.g_mlp_down.rows == H && L.g_mlp_down.K == INTER;
      });
  auto finish_projection = [&](const GgufWeight& w, float* x, const float* post, const float* pre) {
    // Both partial producers from this branch have finished before d_part_ is reused.
    launch_gguf_splitk(w, x, d_part_, 1, 4, 2);
    void* args[] = {&d_x_, &d_part_, &post, &pre, &d_h_};
    launch_timed(0, "raw_norm_split4", 1, 1, 1, 256, args);
  };
  // Set false for the norm-only A/B. Only the original K/V need plain FP16.
  constexpr bool pair_q8_kv = true;
  const bool paired_kv = packed_chain && pair_q8_kv;
  _Float16* attn_plain = packed_chain && !paired_kv ? d_zh_ : nullptr;
  _Float16* attn_packed = attn_plain ? d_zh_ + T * H : d_zh_;
  float* linear_input = packed_chain ? nullptr : d_h_;
  // The GEMM still reads its packed input from d_zh_. Reuse its FP32 output slot.
  auto gated_gemm = [&](const char* op, const GgufWeight& w, const _Float16* input,
                        const float* other, float* slot) {
    int rows = w.rows, K = w.K;
    auto* out = reinterpret_cast<_Float16*>(slot);
    char name[64];
    std::snprintf(name, sizeof(name), "ggml_gemm_pre64_direct_%s_%s", op, ggml_kernel_suffix(w.type));
    void* args[] = {&input, const_cast<uint8_t**>(&w.data), &other, &out, &rows, &K};
    launch_timed(2, name, rows / 64, 1, 1, 256, args);
    return out;
  };
  auto add_norm_pack = [&](float* src, const float* post, const float* pre,
                           _Float16* packed, _Float16* plain) {
    void* args[] = {&d_x_, &src, &post, &pre, &packed, &plain};
    launch_timed(0, "r3_add_norm_pack256", T, 1, 1, 256, args);
  };
  if (packed_chain) {
    void* args[] = {&d_x_, &weights_.layers[0].input_ln, &attn_packed, &attn_plain};
    launch_timed(0, "r3_norm_pack256", T, 1, 1, 256, args);
  }

  for (int li = 0; li < LAYERS; li++) {
    const LayerWeights& L = weights_.layers[li];
    // Pass exactly the gated activation consumed by the GGUF projection, including
    // fused packed256 slots. Apply after any split-K reduction and before post-RMS.
    auto project = [&](int branch, const GgufWeight& w, float* x, float* y,
                       const _Float16* packed = nullptr) {
      run_gguf_linear(w, x, y, T, T > 1, 2, packed);
      if constexpr (Patched) apply_weight_delta(li, branch, T, y, x, packed);
    };
    if (!packed_chain && (!raw || li == 0)) {
      void* an1[] = {&d_x_, const_cast<float**>(&L.input_ln), &d_h_, &hdim, &eps, &mode0};
      launch_timed(0, "rms_norm", T, 1, 1, 256, an1);
    }

    if (grouped) {
      prepare_gguf_input(d_h_, T, H, {&L.g_q, &L.g_k, &L.g_v, &L.g_gate});
      float* q = d_part_;
      float* k = q + Q_SPLITS * T * Q_DIM;
      float* v = k + KV_SPLITS * T * KV_DIM;
      float* gate = v + KV_SPLITS * T * KV_DIM;
      launch_gguf_splitk(L.g_q, d_h_, q, T, Q_SPLITS, 2);
      launch_gguf_splitk(L.g_k, d_h_, k, T, KV_SPLITS, 3);
      launch_gguf_splitk(L.g_v, d_h_, v, T, KV_SPLITS, 3);
      launch_gguf_splitk(L.g_gate, d_h_, gate, T, Q_SPLITS, 2);
      void* args[] = {&q, &k, &v, &gate, &d_qbuf_, &d_kbuf_, &d_vbuf_, &d_gatebuf_};
      launch_timed(8, "ggml_sum_qkvg", (KV_DIM + Q_DIM / 4) / 64, 2, T, 64, args);
    } else if (weights_.is_gguf) {
      const auto* packed = packed_chain ? attn_packed :
          prepare_gguf_input(d_h_, T, H, {&L.g_q, &L.g_k, &L.g_v, &L.g_gate});
      run_gguf_linear(L.g_q, linear_input, d_qbuf_, T, T > 1, 2, packed);
      if (paired_kv) {
        // d_h_ is now free for exactly 2 * 13 * 256 * 256 FP32 partials.
        void* akv[] = {&attn_packed, const_cast<uint8_t**>(&L.g_k.data),
                       const_cast<uint8_t**>(&L.g_v.data), &d_h_};
        launch_timed(3, "r3_q8_kv256", 8, 13, 1, 256, akv);
      } else {
        run_gguf_linear(L.g_k, linear_input, d_kbuf_, T, T > 1, 3, packed);
        run_gguf_linear(L.g_v, linear_input, d_vbuf_, T, T > 1, 3, packed);
      }
      if (!packed_chain) run_gguf_linear(L.g_gate, linear_input, d_gatebuf_, T, T > 1, 2, packed);
    } else if (T == 1) {
      _Float16* zh0 = d_zh_;
      _Float16* zh1 = d_zh_ + H;
      float* z1 = d_z_;
      float* z2 = d_z_ + H;
      void* ap2h[] = {&d_h_, const_cast<float**>(&L.q_proj.d), const_cast<float**>(&L.gate_proj.d),
                      &zh0, &zh1, &hdim};
      launch_timed(1, "prep_hadamard2_f16", 2 * (H >> 9), 1, 1, 128, ap2h);
      void* ap2f[] = {&d_h_, const_cast<float**>(&L.k_proj.d), const_cast<float**>(&L.v_proj.d),
                      &z1, &z2, &hdim};
      launch_timed(1, "prep_hadamard2_v2", 2 * (H >> 9), 1, 1, 128, ap2f);
      int nsk = 8;
      int qr = L.q_proj.rows, kr = L.k_proj.rows, vr = L.v_proj.rows, gr = L.gate_proj.rows;
      void* aq[] = {&zh0, const_cast<uint8_t**>(&L.q_proj.p2), const_cast<uint32_t**>(&L.q_proj.gs),
                    const_cast<float**>(&L.q_proj.r), &d_part_, &qr, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (qr + 127) / 128, nsk, 1, 256, aq);
      void* asq[] = {&d_part_, &d_qbuf_, &qr, &nsk};
      launch_timed(8, "sum_partials", (qr / 4 + 255) / 256, 1, 1, 256, asq);
      const char* fn_k = L.k_proj.f16_s ? "gemv_q4_nosk_f16" : "gemv_q4_nosk_f32";
      void* ak[] = {&z1, const_cast<uint8_t**>(&L.k_proj.q), const_cast<void**>(&L.k_proj.s), &d_kbuf_, &kr, &hdim};
      launch_timed(3, fn_k, (kr + 1) / 2, 1, 1, 256, ak);
      const char* fn_v = L.v_proj.f16_s ? "gemv_q4_nosk_f16" : "gemv_q4_nosk_f32";
      void* av[] = {&z2, const_cast<uint8_t**>(&L.v_proj.q), const_cast<void**>(&L.v_proj.s), &d_vbuf_, &vr, &hdim};
      launch_timed(3, fn_v, (vr + 1) / 2, 1, 1, 256, av);
      void* agt[] = {&zh1, const_cast<uint8_t**>(&L.gate_proj.p2), const_cast<uint32_t**>(&L.gate_proj.gs),
                     const_cast<float**>(&L.gate_proj.r), &d_part_, &gr, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (gr + 127) / 128, nsk, 1, 256, agt);
      void* asg[] = {&d_part_, &d_gatebuf_, &gr, &nsk};
      launch_timed(8, "sum_partials", (gr / 4 + 255) / 256, 1, 1, 256, asg);
    } else {
      run_linear(L.q_proj, d_h_, d_qbuf_, T);
      run_linear_q(L.k_proj, d_h_, d_kbuf_, T);
      run_linear_q(L.v_proj, d_h_, d_vbuf_, T);
      run_linear(L.gate_proj, d_h_, d_gatebuf_, T);
    }

    bool full = is_full_layer(li);
    int S = (T == 1 && full) ? 128 : 32;
    if (full) {
      int fi = full_layer_idx(li);
      auto* kb = kv_.full_k[fi];
      auto* vb = kv_.full_v[fi];
      auto* ks = kv_.full_ks[fi];
      auto* vs = kv_.full_vs[fi];
      int* ptable = kv_.d_ptable[fi];
      if (paired_kv) {
        void* aqr[] = {&d_qbuf_, &d_h_, &kb, &vb, &ks, &vs, &ptable, &d_pos_, &qs};
        launch_timed(4, "r3_qk_write256_q8", T * 34, 1, 1, 128, aqr);
      } else {
        void* aqr[] = {&d_qbuf_, &d_kbuf_, &d_vbuf_, &kb, &vb, &ks, &vs, &ptable, &d_pos_, &qs};
        launch_timed(4, "qk_norm_rope_kv_write_q8", T * 34, 1, 1, 128, aqr);
      }
      if (T > 16) {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &d_attnbuf_, &d_pos_, &T};
        if (weights_.is_gguf && T == 256)
          launch_timed(6, "r3_attn_full256_q8", 64, 1, 1, 256, aa);
        else
          launch_timed(6, "attention_vt_pre16_q8", ((T + 15) >> 4) * 4, 1, 1, 256, aa);
      } else if (weights_.is_gguf && T == 16) {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_};
        launch_timed(6, "lc_attn_ver16_q8", 2 * S * 2, 1, 1, 256, aa);
      } else {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ks, &vs, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_, &T, &S};
        launch_timed(6, "attention_vt_sk_q8", (T * 2 * S + 7) / 8, 1, 1, 256, aa);
      }
    } else {
      int wphys = WINP, do_rope = weights_.is_gguf ? 2 : 1;
      auto* kb = kv_.slide_k[slide_layer_idx(li)];
      auto* vb = kv_.slide_v[slide_layer_idx(li)];
      int* ptable = nullptr;
      if (paired_kv) {
        void* aqr[] = {&d_qbuf_, &d_h_, &kb, &vb, &ptable, &weights_.invf, &d_pos_, &wphys, &qs};
        launch_timed(4, "r3_qk_write256", T * 34, 1, 1, 128, aqr);
      } else {
        void* aqr[] = {&d_qbuf_, &d_kbuf_, &d_vbuf_, &kb, &vb, &ptable, &weights_.invf, &d_pos_, &wphys, &do_rope, &qs};
        launch_timed(4, "qk_norm_rope_kv_write", T * 34, 1, 1, 128, aqr);
      }
      if (T > 16) {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ptable, &d_attnbuf_, &d_pos_, &T, &wphys};
        if (weights_.is_gguf && T == 256 && wphys == 2304)
          launch_timed(5, "r3_attn_slide256", 64, 1, 1, 256, aa);
        else
          launch_timed(5, "attention_vt_pre16", ((T + 15) >> 4) * 4, 1, 1, 256, aa);
      } else {
        void* aa[] = {&d_qbuf_, &kb, &vb, &ptable, &d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_pos_, &T, &wphys, &S};
        launch_timed(5, "attention_vt_sk", (T * 2 * S + 7) / 8, 1, 1, 256, aa);
      }
    }
    if (raw) {
      void* am[] = {&d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_gatedbuf_, &T, &S, &d_gatebuf_};
      launch_timed(7, "raw_merge_gate", HEADS, 1, 1, 128, am);
    } else if (T <= 16) {
      void* am[] = {&d_attn_acc_, &d_attn_m_, &d_attn_l_, &d_attnbuf_, &T, &S};
      launch_timed(7, "attention_merge_gqa", T * HEADS, 1, 1, 128, am);
    }

    if (raw) {
      finish_projection(L.g_o, d_gatedbuf_, L.post_attn_ln, L.pre_ffn_ln);
    } else if (weights_.is_gguf) {
      int nq = T * Q_DIM;
      if (T == 1) {
        void* asig[] = {&d_attnbuf_, &d_gatebuf_, &d_gatedbuf_, &nq};
        launch_timed(1, "sigmoid_mul", (nq + 255) / 256, 1, 1, 256, asig);
        project(0, L.g_o, d_gatedbuf_, d_obuf_);
      } else if (packed_chain) {
        // Q/K/V and attention leave attn_packed intact until the gate consumes it here.
        auto* gated = gated_gemm("sig", L.g_gate, attn_packed, d_attnbuf_, d_gatebuf_);
        project(0, L.g_o, nullptr, d_obuf_, gated);
      } else {
        bool pack = L.g_o.K == Q_DIM && gguf_pre64(L.g_o, T, cfg_.max_t).direct;
        void* asig[] = {&d_attnbuf_, &d_gatebuf_, &d_zh_, &nq};
        launch_timed(1, pack ? "sig_mul_f16_packed256" : "sig_mul_f16",
                     pack ? nq / (256 * 8) : (nq + 255) / 256, 1, 1, 256, asig);
        project(0, L.g_o, nullptr, d_obuf_, pack ? d_zh_ : nullptr);
      }
    } else {
      run_o_proj(L.o_proj, d_attnbuf_, d_gatebuf_, d_obuf_, T);
    }
    if (packed_chain) {
      add_norm_pack(d_obuf_, L.post_attn_ln, L.pre_ffn_ln, d_zh_, nullptr);
    } else if (!raw) {
      void* apa[] = {&d_x_, &d_obuf_, const_cast<float**>(&L.post_attn_ln), &hdim, &peps};
      launch_timed(0, "rms_norm_add", T, 1, 1, 256, apa);
      void* an2[] = {&d_x_, const_cast<float**>(&L.pre_ffn_ln), &d_h_, &hdim, &eps, &mode0};
      launch_timed(0, "rms_norm", T, 1, 1, 256, an2);
    }
    if (grouped) {
      prepare_gguf_input(d_h_, T, H, {&L.g_mlp_gate, &L.g_mlp_up});
      float* up = d_part_ + FFN_SPLITS * T * INTER;
      launch_gguf_splitk(L.g_mlp_gate, d_h_, d_part_, T, FFN_SPLITS, 2);
      launch_gguf_splitk(L.g_mlp_up, d_h_, up, T, FFN_SPLITS, 2);
      // The two producers have finished reading d_zh_ before verify overwrites it.
      void* act = T == 1 ? static_cast<void*>(d_act_) : static_cast<void*>(d_zh_);
      void* args[] = {&d_part_, &act};
      launch_timed(1, T == 1 ? "ggml_sum_silu_f32" : "ggml_sum_silu_f16",
                   T * INTER / 256, 1, 1, 256, args);
      if (raw && li + 1 < LAYERS)
        finish_projection(L.g_mlp_down, d_act_, L.post_ffn_ln, weights_.layers[li + 1].input_ln);
      else
        project(1, L.g_mlp_down, T == 1 ? d_act_ : nullptr, d_downbuf_);
    } else if (weights_.is_gguf) {
      const auto* packed = packed_chain ? d_zh_ :
          prepare_gguf_input(d_h_, T, H, {&L.g_mlp_gate, &L.g_mlp_up});
      run_gguf_linear(L.g_mlp_gate, linear_input, d_m1_, T, T > 1, 2, packed);
      const bool fuse = packed && direct(L.g_mlp_up, INTER, H) && direct(L.g_mlp_down, H, INTER);
      if (!fuse) run_gguf_linear(L.g_mlp_up, linear_input, d_m2_, T, T > 1, 2, packed);
      int nm = T * INTER;
      if (T == 1) {
        void* asil[] = {&d_m1_, &d_m2_, &d_act_, &nm};
        launch_timed(1, "silu_mul", (nm + 255) / 256, 1, 1, 256, asil);
        project(1, L.g_mlp_down, d_act_, d_downbuf_);
      } else if (fuse) {
        auto* act = gated_gemm("silu", L.g_mlp_up, packed, d_m1_, d_m2_);
        project(1, L.g_mlp_down, nullptr, d_downbuf_, act);
      } else {
        bool pack = L.g_mlp_down.K == INTER && gguf_pre64(L.g_mlp_down, T, cfg_.max_t).direct;
        void* asil[] = {&d_m1_, &d_m2_, &d_zh_, &nm};
        launch_timed(1, pack ? "silu_mul_f16_packed256" : "silu_mul_f16",
                     pack ? nm / (256 * 8) : (nm + 255) / 256, 1, 1, 256, asil);
        project(1, L.g_mlp_down, nullptr, d_downbuf_, pack ? d_zh_ : nullptr);
      }
    } else if (T == 1) {
      _Float16* zh0 = d_zh_;
      _Float16* zh1 = d_zh_ + H;
      void* ap2[] = {&d_h_, const_cast<float**>(&L.mlp_gate.d), const_cast<float**>(&L.mlp_up.d),
                     &zh0, &zh1, &hdim};
      launch_timed(1, "prep_hadamard2_f16", 2 * (H >> 9), 1, 1, 128, ap2);
      int nsk = 8;
      int mr = L.mlp_gate.rows, ur = L.mlp_up.rows;
      void* amg[] = {&zh0, const_cast<uint8_t**>(&L.mlp_gate.p2), const_cast<uint32_t**>(&L.mlp_gate.gs),
                     const_cast<float**>(&L.mlp_gate.r), &d_part_, &mr, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (mr + 127) / 128, nsk, 1, 256, amg);
      void* asmg[] = {&d_part_, &d_m1_, &mr, &nsk};
      launch_timed(8, "sum_partials", (mr / 4 + 255) / 256, 1, 1, 256, asmg);
      void* amu[] = {&zh1, const_cast<uint8_t**>(&L.mlp_up.p2), const_cast<uint32_t**>(&L.mlp_up.gs),
                     const_cast<float**>(&L.mlp_up.r), &d_part_, &ur, &hdim, &nsk};
      launch_timed(2, "gemv_p2_f16z_sk", (ur + 127) / 128, nsk, 1, 256, amu);
      void* asmu[] = {&d_part_, &d_m2_, &ur, &nsk};
      launch_timed(8, "sum_partials", (ur / 4 + 255) / 256, 1, 1, 256, asmu);
      run_linear_silu_down(L.mlp_down, d_m1_, d_m2_, d_downbuf_, 1);
    } else {
      run_linear(L.mlp_gate, d_h_, d_m1_, T);
      run_linear(L.mlp_up, d_h_, d_m2_, T);
      run_linear_silu_down(L.mlp_down, d_m1_, d_m2_, d_downbuf_, T);
    }
    if (packed_chain && li + 1 < LAYERS) {
      add_norm_pack(d_downbuf_, L.post_ffn_ln, weights_.layers[li + 1].input_ln,
                    attn_packed, attn_plain);
    } else if (!raw || li + 1 == LAYERS) {
      void* apf[] = {&d_x_, &d_downbuf_, const_cast<float**>(&L.post_ffn_ln), &hdim, &peps};
      launch_timed(0, "rms_norm_add", T, 1, 1, 256, apf);
    }

    if (d_draft_feats_ && CAP_SLOTS[li] >= 0) {
      int slot = CAP_SLOTS[li];
      void* ac[] = {&d_x_, &d_draft_feats_, &slot};
      launch_timed(12, "capture_feat", (T * H + 255) / 256, 1, 1, 256, ac);
    }
  }
}

void Engine::run_lm_head_t16(float* d_in_normed) {
  int hdim = H, vocab = VOCAB, T = 16;
  if (weights_.is_gguf) {
    run_gguf_linear(weights_.g_head, d_in_normed, d_logits_batch_, 16, false, 9);
  } else {
    void* ap[] = {&d_in_normed, &weights_.head.d, &d_zh_, &hdim};
    launch_timed(1, "prep_hadamard_f16", T * (H >> 9), 1, 1, 128, ap);
    const char* fn = weights_.head.f16_s ? "gemm_q4_f16_16_f16" : "gemm_q4_f16_16_f32";
    void* ag[] = {&d_zh_, &weights_.head.q, &weights_.head.s, &d_logits_batch_, &T, &vocab, &hdim};
    launch_timed(9, fn, (VOCAB + 127) / 128, 1, 1, 256, ag);
  }
}

void Engine::run_head_t1(int T) {
  int hdim = H, mode1 = 1, vocab = VOCAB;
  float eps = RMS_EPS;
  // Prefill may pass T > 16. Only its last row feeds this head.
  float* input = d_x_ + (int64_t)(T - 1) * H;
  float* last = d_xnorm_;
  void* an[] = {&input, &weights_.final_norm, &last, &hdim, &eps, &mode1};
  launch_timed(0, "rms_norm", 1, 1, 1, 256, an);
  if (weights_.is_gguf) {
    run_gguf_linear(weights_.g_head, last, d_logits_batch_, 1, false, 9);
  } else {
    void* ah[] = {&last, &weights_.head.d, &d_z_, &hdim};
    launch_timed(1, "prep_hadamard_v2", H >> 9, 1, 1, 128, ah);
    const char* fn = weights_.head.f16_s ? "gemv_q4_f16" : "gemv_q4_f32";
    void* ag[] = {&d_z_, &weights_.head.q, &weights_.head.s, &d_logits_batch_, &vocab, &hdim};
    launch_timed(9, fn, (VOCAB + 7) / 8, 1, 1, 256, ag);
  }
  void* am[] = {&d_logits_batch_, &d_pick_ids_, &d_pick_vals_, &vocab};
  if (T == 1 && weights_.is_gguf && !delta_ && !d_draft_feats_) {
    // The projection scratch is dead. Keep the full logits intact for callers.
    constexpr int groups = (VOCAB + 1023) / 1024;
    static_assert(groups <= 256);
    int blocks = groups;
    void* first[] = {&d_logits_batch_, &d_part_, &vocab};
    launch_timed(10, "raw_pick_blocks", blocks, 1, 1, 256, first);
    void* last_pick[] = {&d_part_, &d_pick_ids_, &d_pick_vals_, &blocks};
    launch_timed(10, "raw_pick_final", 1, 1, 1, 256, last_pick);
  } else {
    launch_timed(10, "draft_argmax", 1, 1, 1, 256, am);
  }
}

void Engine::run_head_t16() {
  int hdim = H, mode1 = 1, vocab = VOCAB, T = 16;
  float eps = RMS_EPS;
  void* an[] = {&d_x_, &weights_.final_norm, &d_xnorm_, &hdim, &eps, &mode1};
  launch_timed(0, "rms_norm", T, 1, 1, 256, an);
  run_lm_head_t16(d_xnorm_);
  void* am[] = {&d_logits_batch_, &d_pick_ids_, &d_pick_vals_, &vocab};
  launch_timed(10, "draft_argmax", 16, 1, 1, 256, am);
}

void Engine::forward_tokens(const int* ids, int T, int pos0) {
  bool grew = kv_.ensure_tokens(pos0 + T);
  if (cfg_.use_graphs && (grew || !graph_dec1_ || !graph_ver16_ || !graph_pre256_)) ensure_graphs();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(ids, T, h_eraw_[slot]);
  *h_pos_[slot] = pos0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], sizeof(int), hipMemcpyHostToDevice, stream_));
  CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[slot], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);

  if (cfg_.use_graphs && T == cfg_.max_t && graph_pre256_) {
    CK_HIP(hipGraphLaunch(graph_pre256_, stream_));
  } else {
    run_forward_body(T, false);
  }
}

int Engine::decode1(int tok, int pos0, float* h_logits_out) {
  bool grew = kv_.ensure_tokens(pos0 + 1);
  if (cfg_.use_graphs && (grew || !graph_dec1_ || !graph_ver16_ || !graph_pre256_)) ensure_graphs();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(&tok, 1, h_eraw_[slot]);
  *h_pos_[slot] = pos0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], sizeof(int), hipMemcpyHostToDevice, stream_));
  CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[slot], (size_t)H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);

  if (cfg_.use_graphs && graph_dec1_) {
    CK_HIP(hipGraphLaunch(graph_dec1_, stream_));
  } else {
    run_forward_body(1, true);
    run_head_t1(1);
  }
  if (h_logits_out) {
    CK_HIP(hipMemcpyAsync(h_logits_out, d_logits_batch_, (size_t)VOCAB * 4, hipMemcpyDeviceToHost, stream_));
  }
  CK_HIP(hipMemcpyAsync(h_pick_ids_, d_pick_ids_, sizeof(int), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  return h_pick_ids_[0];
}

void Engine::verify16(const int* ids16, int pos0, int* h_picks, float* h_logits_out) {
  bool grew = kv_.ensure_tokens(pos0 + 16);
  if (cfg_.use_graphs && (grew || !graph_dec1_ || !graph_ver16_ || !graph_pre256_)) ensure_graphs();
  int slot = h2d_slot_ & 1;
  h2d_slot_ ^= 1;
  wait_h2d(slot);
  weights_.embed.embed_rows(ids16, 16, h_eraw_[slot]);
  *h_pos_[slot] = pos0;
  CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[slot], sizeof(int), hipMemcpyHostToDevice, stream_));
  CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[slot], (size_t)16 * H * 4, hipMemcpyHostToDevice, stream_));
  record_h2d(slot);

  if (cfg_.use_graphs && graph_ver16_) {
    CK_HIP(hipGraphLaunch(graph_ver16_, stream_));
  } else {
    run_forward_body(16, true);
    run_head_t16();
  }
  if (h_logits_out) {
    CK_HIP(hipMemcpyAsync(h_logits_out, d_logits_batch_, (size_t)16 * VOCAB * 4, hipMemcpyDeviceToHost, stream_));
  }
  CK_HIP(hipMemcpyAsync(h_pick_ids_, d_pick_ids_, 16 * sizeof(int), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  std::memcpy(h_picks, h_pick_ids_, 16 * sizeof(int));
}

void Engine::profile_at(int pos0) {
  static const char* BNAME[ProfileBuckets::N] = {
    "rms_norm", "prep", "tern_gemm", "q4_kv", "qk_rope_kv", "attn_slide",
    "attn_full", "attn_merge", "sum_partials", "lm_head", "argmax", "h2d_embed", "other"
  };
  kv_.ensure_tokens(pos0 + cfg_.max_t + 32);
  std::vector<int> dummy(cfg_.max_t, 954);
  if (pos0 > 0) {
    if (cfg_.use_graphs) ensure_graphs();
    int p = 0;
    while (p < pos0) {
      int seg = std::min(cfg_.max_t, pos0 - p);
      forward_tokens(dummy.data(), seg, p);
      p += seg;
    }
    CK_HIP(hipStreamSynchronize(stream_));
  }
  ProfileBuckets pb;
  CK_HIP(hipEventCreate(&pb.ev0));
  CK_HIP(hipEventCreate(&pb.ev1));
  prof_ = &pb;

  auto run_mode = [&](const char* tag, int T, bool with_head) {
    pb.reset();
    double t0 = now_ms();
    weights_.embed.embed_rows(dummy.data(), T, h_eraw_[0]);
    *h_pos_[0] = pos0;
    CK_HIP(hipMemcpyAsync(d_pos_, h_pos_[0], sizeof(int), hipMemcpyHostToDevice, stream_));
    CK_HIP(hipMemcpyAsync(d_eraw_, h_eraw_[0], (size_t)T * H * 4, hipMemcpyHostToDevice, stream_));
    CK_HIP(hipStreamSynchronize(stream_));
    pb.ms[11] += now_ms() - t0; pb.calls[11] = 1;
    run_forward_body(T, with_head);
    if (with_head) {
      if (T == 1) run_head_t1(1);
      else if (T == 16) run_head_t16();
    }
    double sum = 0.0;
    std::printf("\n=== PROFILE %s @ pos=%d ===\n", tag, pos0);
    for (int i = 0; i < ProfileBuckets::N; i++) {
      if (pb.calls[i] == 0) continue;
      sum += pb.ms[i];
      std::printf("  %-13s: %7.3f ms (%4d calls, %6.2f us/call)\n",
                  BNAME[i], pb.ms[i], pb.calls[i], pb.ms[i] * 1000.0 / pb.calls[i]);
    }
    std::printf("  TOTAL SUM    : %7.3f ms (eager per-kernel timed)\n", sum);
    std::fflush(stdout);
  };

  run_mode("decode1", 1, true);
  run_mode("verify16", 16, true);
  run_mode("prefill256", cfg_.max_t, false);

  prof_ = nullptr;
  CK_HIP(hipEventDestroy(pb.ev0));
  CK_HIP(hipEventDestroy(pb.ev1));
}

void Engine::compute_logits_last(int T, float* h_logits, bool raw) {
  run_head_t1(T);
  CK_HIP(hipMemcpyAsync(h_logits, d_logits_batch_, (size_t)VOCAB * 4, hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  if (!raw) {
    for (int i = 0; i < VOCAB; i++) {
      h_logits[i] = SOFTCAP * std::tanh(h_logits[i] * SOFTMULT / SOFTCAP);
    }
  }
}

int Engine::argmax_last(int T) {
  run_head_t1(T);
  CK_HIP(hipMemcpyAsync(h_pick_ids_, d_pick_ids_, sizeof(int), hipMemcpyDeviceToHost, stream_));
  CK_HIP(hipStreamSynchronize(stream_));
  return h_pick_ids_[0];
}

uint64_t Engine::hash4(int a, int b, int c, int d) {
  uint64_t h = 0x9e3779b97f4a7c15ull;
  auto mix = [&](uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  };
  mix(static_cast<uint64_t>(a));
  mix(static_cast<uint64_t>(b));
  mix(static_cast<uint64_t>(c));
  mix(static_cast<uint64_t>(d));
  return h;
}

void Engine::index_ngrams_up_to(int len) {
  // Index all 4-grams starting at i where i + 3 < len (all strictly inside resident_ids_).
  while (ngram_indexed_ + 3 < len) {
    int i = ngram_indexed_;
    ngram4_[hash4(resident_ids_[i], resident_ids_[i + 1], resident_ids_[i + 2], resident_ids_[i + 3])] = i;
    ngram_indexed_++;
  }
}

bool Engine::lookup_draft(int anchor, int out15[15], int min_match) {
  const int N = static_cast<int>(resident_ids_.size());
  if (N < 3) return false;
  index_ngrams_up_to(N);
  auto hist = [&](int idx) -> int { return idx < N ? resident_ids_[idx] : anchor; };
  uint64_t h = hash4(hist(N - 3), hist(N - 2), hist(N - 1), anchor);
  auto it = ngram4_.find(h);
  if (it == ngram4_.end()) return false;
  int m0 = it->second;
  if (m0 < 0 || m0 + 4 > N) return false;
  if (hist(m0) != hist(N - 3) || hist(m0 + 1) != hist(N - 2) ||
      hist(m0 + 2) != hist(N - 1) || hist(m0 + 3) != anchor) {
    return false;
  }
  int mlen = 4;
  while (mlen < 16 && m0 - (mlen - 3) >= 0 && N - mlen >= 0 &&
         hist(m0 - (mlen - 3)) == hist(N - mlen)) {
    mlen++;
  }
  if (mlen < min_match) return false;
  int src = m0 + 4;
  int span = (N + 1) - src;
  if (span <= 0) return false;
  for (int j = 0; j < 15; j++) {
    out15[j] = hist(src + (j % span));
  }
  return true;
}

void Engine::bench_draft(int pos0) {
  if (!draft_ || !draft_->ready()) {
    std::printf("[BENCH-DRAFT] no draft loaded\n");
    return;
  }
  kv_.ensure_tokens(pos0 + 64);
  if (cfg_.use_graphs) ensure_graphs();
  std::vector<int> dummy(cfg_.max_t, 954);
  int p = 0;
  while (p < pos0) {
    int seg = std::min(cfg_.max_t, pos0 - p);
    forward_tokens(dummy.data(), seg, p);
    draft_->inject(*this, p, seg);
    p += seg;
  }
  CK_HIP(hipStreamSynchronize(stream_));
  int cand[15];
  draft_->propose(*this, 954, p, cand);
  double t0 = now_ms();
  int nrep = 20;
  for (int i = 0; i < nrep; i++) draft_->propose(*this, 954, p, cand);
  double prop_ms = (now_ms() - t0) / nrep;
  // Also measure inject(16) and inject(256)
  draft_->inject(*this, p, 16);
  CK_HIP(hipStreamSynchronize(stream_));
  t0 = now_ms();
  for (int i = 0; i < nrep; i++) draft_->inject(*this, p, 16);
  CK_HIP(hipStreamSynchronize(stream_));
  double inj16_ms = (now_ms() - t0) / nrep;
  draft_->inject(*this, p, cfg_.max_t);
  CK_HIP(hipStreamSynchronize(stream_));
  t0 = now_ms();
  for (int i = 0; i < 10; i++) draft_->inject(*this, p, cfg_.max_t);
  CK_HIP(hipStreamSynchronize(stream_));
  double inj256_ms = (now_ms() - t0) / 10;
  int picks[16];
  int ids16[16]; ids16[0] = 954; std::memcpy(ids16 + 1, cand, 15 * sizeof(int));
  verify16(ids16, p, picks);
  t0 = now_ms();
  for (int i = 0; i < 10; i++) verify16(ids16, p, picks);
  double ver_ms = (now_ms() - t0) / 10;
  std::printf("[BENCH-DRAFT pos=%6d] propose15=%.2fms | inject16=%.2fms | inject256=%.2fms | verify16=%.2fms | cycle(prop+ver+inj)=%.2fms\n",
              p, prop_ms, inj16_ms, inj256_ms, ver_ms, prop_ms + ver_ms + inj16_ms);
  print_mem_stats("bench-draft");
  std::fflush(stdout);
}

void Engine::check_vram_pressure(int needed_tokens) {
  if (!draft_ || !draft_->ready()) return;
  int new_pages = kv_.grow_target_pages(needed_tokens);
  bool will_grow = new_pages > kv_.cap_pages;
  size_t extra_bytes = will_grow ? static_cast<size_t>(new_pages - kv_.cap_pages) * KVPool::bytes_per_page_all() : 0;
  MemStats ms = query_mem_stats();
  if (!ms.dxgi_ok) return;
  int64_t headroom = static_cast<int64_t>(ms.vram_local_budget) - static_cast<int64_t>(ms.vram_local_usage);
  bool spilling = ms.vram_nonlocal_usage > (160ull << 20);
  bool tight = headroom < static_cast<int64_t>(extra_bytes + (640ull << 20));
  if (!spilling && !tight) return;
  CK_HIP(hipStreamSynchronize(stream_));
  set_draft_feats(nullptr);
  draft_.reset();
  ckpt_.draft_k.clear();
  ckpt_.draft_v.clear();
  {
    hipMemPool_t pool = nullptr;
    if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool) (void)hipMemPoolTrimTo(pool, 0);
  }
  if (cfg_.use_graphs) ensure_graphs();
  std::printf("[VRAM-GUARD] shed DFlashDraft to avoid WDDM PCIe spill (ctx=%d, headroom=%.2f GiB, nonlocal=%.2f GiB, need=%.2f GiB); prompt-lookup stays active\n",
              needed_tokens, headroom / 1073741824.0, ms.vram_nonlocal_usage / 1073741824.0, extra_bytes / 1073741824.0);
  print_mem_stats("after-shed-draft");
}

void Engine::maybe_reload_draft(int prompt_tokens) {
  if (cfg_.draft_path.empty() || draft_ || prompt_tokens >= 48000) return;
  MemStats ms = query_mem_stats();
  if (!ms.dxgi_ok) return;
  int64_t headroom = static_cast<int64_t>(ms.vram_local_budget) - static_cast<int64_t>(ms.vram_local_usage);
  if (ms.vram_nonlocal_usage >= (256ull << 20) || headroom < (2700ll << 20)) return;
  draft_ = std::make_unique<DFlashDraft>();
  std::string err;
  if (!draft_->load(*this, cfg_.draft_path, &err)) {
    std::fprintf(stderr, "[VRAM-GUARD] draft reload failed: %s\n", err.c_str());
    set_draft_feats(nullptr);
    draft_.reset();
    if (cfg_.use_graphs) ensure_graphs();
    return;
  }
  std::printf("[VRAM-GUARD] reloaded DFlashDraft\n");
  std::fflush(stdout);
}

GenResult Engine::generate(const GenRequest& req) {
  GenResult res;
  const std::vector<int>& prompt = req.prompt_ids;
  const int P = static_cast<int>(prompt.size());
  res.prompt_tokens = P;
  if (P <= 0 || req.max_new <= 0) return res;
  const int max_new = std::min(req.max_new, cfg_.max_ctx - P);
  if (max_new <= 0) return res;

  bool draft_on = (draft_ && draft_->ready());
  const int max_rewind = draft_on ? 16 : (WINP - WIN);

  // Level 1: Hot resident KV reuse (exact within ring slack)
  int lcp = 0;
  int lcp_lim = std::min<int>(static_cast<int>(resident_ids_.size()), std::max(0, P - 1));
  while (lcp < lcp_lim && resident_ids_[lcp] == prompt[lcp]) lcp++;

  int cached = 0;
  if (lcp > 0 && static_cast<int>(resident_ids_.size()) - lcp <= max_rewind) {
    cached = lcp;
    resident_ids_.resize(lcp);
    pos_ = lcp;
    if (lcp < ngram_indexed_) { ngram4_.clear(); ngram_indexed_ = 0; }
  } else if (ckpt_.aligned_pos > 0 && ckpt_.aligned_pos < P &&
             ckpt_.prefix_ids.size() == static_cast<size_t>(ckpt_.aligned_pos) &&
             std::equal(ckpt_.prefix_ids.begin(), ckpt_.prefix_ids.end(), prompt.begin())) {
    // Level 2: Aligned 256-token prefix snapshot in host RAM
    kv_.restore_sliding_from_host(ckpt_.slide_k, ckpt_.slide_v);
    if (draft_on && !ckpt_.draft_k.empty()) draft_->restore_kv_from_host(ckpt_.draft_k, ckpt_.draft_v);
    resident_ids_ = ckpt_.prefix_ids;
    pos_ = ckpt_.aligned_pos;
    cached = pos_;
    ngram4_.clear();
    ngram_indexed_ = 0;
  } else {
    reset();
    // Full KV [0, P) is about to be overwritten: any older snapshot is no longer valid.
    ckpt_ = PrefixSnapshot{};
    if (P <= cfg_.initial_kv_tokens && kv_.shrink_to(cfg_.initial_kv_tokens)) {
      if (cfg_.use_graphs) ensure_graphs();
    }
    maybe_reload_draft(P);
  }
  res.cached_tokens = cached;

  // Never let KV growth push weights/KV into WDDM shared memory (PCIe): shed the draft first.
  const int pre_need = P + std::min(max_new, 1024);
  check_vram_pressure(pre_need);
  // Pre-grow full KV in one jump to avoid stepped HIP allocator fragmentation & mid-prefill recaptures.
  if (kv_.ensure_tokens(pre_need) && cfg_.use_graphs) ensure_graphs();
  check_vram_pressure(pre_need);
  draft_on = (draft_ && draft_->ready());

  // Aligned checkpoint boundary for external requests (multi-turn Pi tool loops!)
  const int C = ((P - 1) / PAGE_TOKENS) * PAGE_TOKENS;
  bool need_ckpt = req.external && C > 0 &&
                   (C != ckpt_.aligned_pos || ckpt_.prefix_ids.size() != static_cast<size_t>(C) ||
                    !std::equal(ckpt_.prefix_ids.begin(), ckpt_.prefix_ids.end(), prompt.begin()));

  const auto* streaming = req.on_token.target<GenStreamCallbacks>();
  const auto* on_prefill = streaming && streaming->on_prefill ? &streaming->on_prefill : nullptr;
  int last_T = 1;
  {
    PrefillEvent event;
    int reported = cached;
    int pending = 0;
    const int progress_step = P - cached <= 4096 ? 1 : 1024;
    constexpr int max_host_lead = 2048;
    if (on_prefill && !(*on_prefill)(pos_, P, cached, 0, 0.0)) {
      // Cache selection may have rewound the resident prefix without rewriting its sliding window.
      reset();
      return res;
    }
    const double t_pre0 = now_ms();

    bool cancelled = false;
    while (pos_ < P) {
      int end = (need_ckpt && pos_ < C) ? C : P;
      int seg = std::min(cfg_.max_t, end - pos_);
      forward_tokens(prompt.data() + pos_, seg, pos_);
      // The next snapshot or proposal needs the full ring, including 16 rewind slots.
      constexpr int draft_ring = 2064;
      if (draft_on && pos_ + seg > end - draft_ring)
        draft_->inject(*this, pos_, seg);
      resident_ids_.insert(resident_ids_.end(), prompt.begin() + pos_, prompt.begin() + pos_ + seg);
      pos_ += seg;
      last_T = seg;
      if (need_ckpt && pos_ == C) {
        CK_HIP(hipStreamSynchronize(stream_));
        ckpt_.aligned_pos = C;
        ckpt_.prefix_ids.assign(prompt.begin(), prompt.begin() + C);
        kv_.save_sliding_to_host(ckpt_.slide_k, ckpt_.slide_v);
        if (draft_on) draft_->save_kv_to_host(ckpt_.draft_k, ckpt_.draft_v);
        need_ckpt = false;
      }
      if (!on_prefill) continue;

      if (pending != 0) {
        hipError_t ready = hipEventQuery(event.handle);
        if (ready == hipErrorNotReady && pos_ - pending >= max_host_lead) {
          // Wait on the old marker only, with newer work already queued on the stream.
          ready = hipEventSynchronize(event.handle);
        }
        if (ready == hipErrorNotReady) continue;
        CK_HIP(ready);
        reported = pending;
        pending = 0;
        if (!(*on_prefill)(reported, P, cached, reported - cached, now_ms() - t_pre0)) {
          cancelled = true;
          break;
        }
      }
      if (pos_ < P && pos_ - reported >= progress_step) {
        if (!event.handle) CK_HIP(hipEventCreateWithFlags(&event.handle, hipEventDisableTiming));
        CK_HIP(hipEventRecord(event.handle, stream_));
        pending = pos_;
      }
    }
    CK_HIP(hipStreamSynchronize(stream_));
    res.prefill_ms = now_ms() - t_pre0;
    if (cancelled) {
      // An interrupted prefill may have overwritten a checkpoint or skipped draft KV rows.
      reset();
      clear_prefix_ckpt();
      return res;
    }
    if (on_prefill && !(*on_prefill)(P, P, cached, P - cached, res.prefill_ms)) return res;
  }

  Sampler sampler(req.sampler);
  const bool sampler_active = req.sampler.active();
  std::vector<float> logits_buf;
  if (sampler_active || req.allowed_fn) logits_buf.resize(VOCAB);

  auto apply_softcap = [&](float* lg) {
    for (int i = 0; i < VOCAB; i++) {
      lg[i] = SOFTCAP * std::tanh(lg[i] * SOFTMULT / SOFTCAP);
    }
  };

  double t_dec0 = now_ms();
  const std::vector<int>* allowed0 = req.allowed_fn ? req.allowed_fn(res.out_ids) : nullptr;
  int tok;
  if (!sampler_active && !allowed0) {
    tok = argmax_last(last_T);
  } else {
    compute_logits_last(last_T, logits_buf.data(), false);
    tok = sampler.pick(logits_buf.data(), VOCAB, resident_ids_, allowed0);
  }

  auto emit_one = [&](int em) -> bool {
    res.out_ids.push_back(em);
    if (req.on_token) {
      if (!req.on_token(em)) {
        return false;
      }
    }
    if (is_stop_token(em) || static_cast<int>(res.out_ids.size()) >= max_new) return false;
    return true;
  };

  bool cont = emit_one(tok);
  bool draft_disabled = false;
  int escape_steps = 0;
  std::unique_ptr<Sampler> escape_sampler;
  constexpr int kMaxEscapes = 8;
  int cooldown = 0;
  int zero_streak = 0;
  int slow_steps = 0;
  int cand[15];
  int picks[16];

  auto check_wddm_thrash = [&](double step_ms, double limit_ms) {
    if (!draft_on || !draft_) return;
    if (step_ms > limit_ms) {
      if (++slow_steps >= 2) {
        CK_HIP(hipStreamSynchronize(stream_));
        set_draft_feats(nullptr);
        draft_.reset();
        ckpt_.draft_k.clear();
        ckpt_.draft_v.clear();
        {
          hipMemPool_t pool = nullptr;
          if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool) (void)hipMemPoolTrimTo(pool, 0);
        }
        if (cfg_.use_graphs) ensure_graphs();
        draft_on = false;
        slow_steps = 0;
        std::printf("[VRAM-GUARD] WDDM paging detected (step=%.1f ms > %.0f ms @ pos=%d); shed DFlashDraft to recover decode speed\n",
                    step_ms, limit_ms, pos_);
        print_mem_stats("after-thrash-shed");
      }
    } else {
      slow_steps = 0;
    }
  };

  while (cont) {
    // Invariant here: resident_ids_.size() == P + res.out_ids.size() - 1 == pos_
    const int cyc_p = detect_cycle(res.out_ids);
    const int distance = cyc_p ? cyc_p : detect_ngram_loop(res.out_ids);
    if (distance) {
      const size_t keep = cycle_rewind_target(res.out_ids, distance);
      if (!req.allow_cycle_escape || res.escapes >= kMaxEscapes ||
          res.out_ids.size() - keep > kCycleRewindLimit) {
        res.aborted_cycle = true;
        break;
      }

      const int avoid_tok = res.out_ids[keep];
      const int anchor = res.out_ids[keep - 1];
      const int new_pos = P + static_cast<int>(keep) - 1;
      const int rewound = pos_ - new_pos;

      res.out_ids.resize(keep);
      pos_ = new_pos;
      resident_ids_.resize(static_cast<size_t>(pos_));
      if (pos_ < ngram_indexed_ + 3) { ngram4_.clear(); ngram_indexed_ = 0; }
      if (rewound > 16) draft_disabled = true;
      if (req.on_rewind) req.on_rewind(keep);

      // verify16 may have written another 15 rows beyond the committed prefix.
      // If the sliding ring wrapped, resizing the token history cannot restore it.
      if (rewound + 15 > WINP - WIN && new_pos + rewound + 15 > WINP) {
        int from = 0;
        if (ckpt_.aligned_pos > 0 && ckpt_.aligned_pos <= new_pos &&
            ckpt_.prefix_ids.size() == static_cast<size_t>(ckpt_.aligned_pos) &&
            std::equal(ckpt_.prefix_ids.begin(), ckpt_.prefix_ids.end(), resident_ids_.begin())) {
          kv_.restore_sliding_from_host(ckpt_.slide_k, ckpt_.slide_v);
          from = ckpt_.aligned_pos;
        } else {
          clear_prefix_ckpt();
        }
        while (from < new_pos) {
          const int seg = std::min(cfg_.max_t, new_pos - from);
          forward_tokens(resident_ids_.data() + from, seg, from);
          from += seg;
        }
      }

      ++res.escapes;
      SamplerParams ep = req.sampler;
      ep.temp = std::min(0.85, std::max(ep.temp, 0.45 + 0.08 * (res.escapes - 1)));
      ep.top_p = std::min(ep.top_p, 0.95);
      ep.penalty = std::max(ep.penalty, 1.15 + 0.04 * (res.escapes - 1));
      ep.presence = std::max(ep.presence, 0.35);
      if (ep.has_seed) {
        ep.seed += static_cast<uint64_t>(res.escapes) * 1000003ull + static_cast<uint64_t>(pos_);
      }
      escape_sampler = std::make_unique<Sampler>(ep);
      escape_steps = 64;

      std::printf("[ESCAPE] pos=%d rewound=%d %s=%d avoid=%d escapes=%d\n",
                  pos_, rewound, cyc_p ? "period" : "ngram_lag", distance, avoid_tok, res.escapes);
      std::fflush(stdout);

      logits_buf.resize(VOCAB);
      decode1(anchor, pos_, logits_buf.data());
      apply_softcap(logits_buf.data());
      const std::vector<int>* alw = req.allowed_fn ? req.allowed_fn(res.out_ids) : nullptr;
      resident_ids_.push_back(anchor);
      int next_tok = escape_sampler->pick(logits_buf.data(), VOCAB, resident_ids_, alw, avoid_tok);
      if (draft_on && !draft_disabled) draft_->inject(*this, pos_, 1);
      pos_ += 1;
      tok = next_tok;
      cont = emit_one(tok);
      continue;
    }

    int anchor = tok;
    const std::vector<int>* allowed = req.allowed_fn ? req.allowed_fn(res.out_ids) : nullptr;
    int rem = max_new - static_cast<int>(res.out_ids.size());
    const bool escaping = (escape_steps > 0 && escape_sampler != nullptr);
    bool can_spec = cfg_.use_spec && !sampler_active && !escaping && !allowed && rem >= 2 && (pos_ + 16 < cfg_.max_ctx);

    if (can_spec) {
      bool used_lookup = lookup_draft(anchor, cand, (draft_on && !draft_disabled) ? 6 : 4);
      bool used_draft = false;
      if (!used_lookup && draft_on && !draft_disabled && cooldown == 0) {
        draft_->propose(*this, anchor, pos_, cand);
        used_draft = true;
      }
      if (used_lookup || used_draft) {
        int ids16[16];
        ids16[0] = anchor;
        std::memcpy(ids16 + 1, cand, 15 * sizeof(int));
        double t_st = now_ms();
        verify16(ids16, pos_, picks);
        check_wddm_thrash(now_ms() - t_st, 68.0);
        int acc = 0;
        while (acc < 15 && picks[acc] == cand[acc]) acc++;

        int committed = 0;
        for (int j = 0; j <= acc; j++) {
          committed = j + 1;
          int em = (j < acc) ? cand[j] : picks[acc];
          tok = em;
          cont = emit_one(em);
          if (!cont) break;
        }
        if (draft_on && !draft_disabled) draft_->inject(*this, pos_, committed);
        resident_ids_.insert(resident_ids_.end(), ids16, ids16 + committed);
        pos_ += committed;
        res.spec_accepted += (committed > 0 ? committed - 1 : 0);
        if (used_draft) {
          if (acc == 0) {
            zero_streak++;
            if (zero_streak >= 2) { cooldown = 6; zero_streak = 0; }
          } else {
            zero_streak = 0;
          }
        }
        continue;
      }
      if (cooldown > 0) cooldown--;
    }

    // Exact plain decode1 path (sampled, escaping, constrained, cooldown, or --no-spec)
    int next_tok;
    double t_st = now_ms();
    if (!sampler_active && !escaping && !allowed) {
      next_tok = decode1(anchor, pos_);
    } else {
      if (logits_buf.size() != static_cast<size_t>(VOCAB)) logits_buf.resize(VOCAB);
      decode1(anchor, pos_, logits_buf.data());
      apply_softcap(logits_buf.data());
      resident_ids_.push_back(anchor);
      if (escaping) {
        next_tok = escape_sampler->pick(logits_buf.data(), VOCAB, resident_ids_, allowed);
        escape_steps--;
      } else {
        next_tok = sampler.pick(logits_buf.data(), VOCAB, resident_ids_, allowed);
      }
      resident_ids_.pop_back();
    }
    check_wddm_thrash(now_ms() - t_st, 52.0);
    if (draft_on && !draft_disabled) draft_->inject(*this, pos_, 1);
    resident_ids_.push_back(anchor);
    pos_ += 1;
    tok = next_tok;
    cont = emit_one(tok);
  }

  res.decode_ms = now_ms() - t_dec0;
  // No draft rows were injected after a deep rewind. Do not reuse them on the next request.
  if (draft_on && draft_disabled) reset();
  return res;
}

std::vector<int> Engine::generate_greedy(const std::vector<int>& prompt, int max_new, GenStats* stats) {
  GenRequest req;
  req.prompt_ids = prompt;
  req.max_new = max_new;
  req.external = false;
  GenResult r = generate(req);
  if (stats) {
    stats->cached = r.cached_tokens;
    stats->prompt_tokens = r.prompt_tokens;
    stats->gen_tokens = static_cast<int>(r.out_ids.size());
    stats->spec_accepted = r.spec_accepted;
    stats->prefill_ms = r.prefill_ms;
    stats->decode_ms = r.decode_ms;
  }
  return r.out_ids;
}

} // namespace rdna4
