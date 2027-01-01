#include "weights.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <thread>
#include <utility>

namespace rdna4 {

static void fwht512_inplace(float* a) {
  for (int len = 1; len < 512; len <<= 1) {
    int step = len << 1;
    for (int base = 0; base < 512; base += step) {
      for (int i = 0; i < len; i++) {
        float u = a[base + i];
        float v = a[base + i + len];
        a[base + i] = u + v;
        a[base + i + len] = u - v;
      }
    }
  }
}

namespace {
struct Bf16Batch {
  const uint16_t* bf16;
  const int* ids;
  float* out;
  size_t rows;

  void convert(size_t begin, size_t end) const {
    for (size_t t = begin; t < end; ++t) {
      int row = ids[t];
      if (row < 0 || row >= VOCAB) row = 0;
      const uint16_t* src = bf16 + static_cast<size_t>(row) * H;
      float* dst = out + t * H;
      for (int k = 0; k < H; k++) {
        uint32_t u = static_cast<uint32_t>(src[k]) << 16;
        std::memcpy(dst + k, &u, 4);
      }
    }
  }
};
} // namespace

struct HostEmbed::Bf16Pool {
  static constexpr size_t kWorkers = 4;
  std::mutex mutex;
  std::condition_variable_any ready;
  std::condition_variable done;
  Bf16Batch batch{};
  size_t generation = 0;
  size_t remaining = 0;
  // Destroyed first, so stop-aware waits and joins also work on partial startup.
  std::array<std::jthread, kWorkers> workers;

  Bf16Pool() {
    for (size_t i = 0; i < kWorkers; ++i) {
      workers[i] = std::jthread([this, i](std::stop_token stop) {
        size_t seen = 0;
        std::unique_lock lock(mutex);
        while (ready.wait(lock, stop, [&] { return generation != seen; })) {
          seen = generation;
          const auto job = batch;
          lock.unlock();
          job.convert(job.rows * i / kWorkers, job.rows * (i + 1) / kWorkers);
          lock.lock();
          if (--remaining == 0) done.notify_one();
        }
      });
    }
  }

  void run(const Bf16Batch& job) {
    std::unique_lock lock(mutex);
    batch = job;
    remaining = kWorkers;
    ++generation;
    ready.notify_all();
    done.wait(lock, [&] { return remaining == 0; });
  }
};

HostEmbed::HostEmbed() = default;
HostEmbed::~HostEmbed() = default;

void HostEmbed::close() {
  std::lock_guard lock(rows_mutex_);
  bf16_pool_.reset();
  file.close();
  gguf.close();
  bf16 = nullptr;
  is_bf16 = false;
}

void HostEmbed::embed_rows(const int* ids, int T, float* out) const {
  // Keep one batch in flight and its mapped table alive until every row is ready.
  std::lock_guard lock(rows_mutex_);
  if (is_bf16) {
    if (T <= 0) return;
    const Bf16Batch job{bf16, ids, out, static_cast<size_t>(T)};
    if (T <= 16) {
      job.convert(0, job.rows);
      return;
    }
    if (!bf16_pool_) bf16_pool_ = std::make_unique<Bf16Pool>();
    bf16_pool_->run(job);
    return;
  }
  auto do_row = [&](int t) {
    int row = ids[t];
    if (row < 0 || row >= VOCAB) row = 0;
    const uint8_t* qr = q + static_cast<size_t>(row) * row_bytes;
    const uint16_t* sr = s + static_cast<size_t>(row) * (H >> 6);
    float* dst = out + static_cast<size_t>(t) * H;
    alignas(64) float a[512];
    for (int seg = 0; seg < (H >> 9); seg++) {
      int kbase = seg * 512;
      for (int j0 = 0; j0 < 512; j0++) {
        int kk = kbase + j0;
        int grp8 = kk >> 3;
        int j = kk & 7;
        size_t b0 = static_cast<size_t>(grp8) * 3 + (3 * j) / 8;
        int shift = (3 * j) & 7;
        uint32_t pack = qr[b0];
        if (b0 + 1 < row_bytes) pack |= static_cast<uint32_t>(qr[b0 + 1]) << 8;
        int code = (pack >> shift) & 7;
        a[j0] = (static_cast<float>(code) - 3.5f) * fp16_to_f32(sr[kk >> 6]);
      }
      fwht512_inplace(a);
      for (int j0 = 0; j0 < 512; j0++) {
        int kk = kbase + j0;
        dst[kk] = a[j0] * INV_SQRT_512 * d[kk];
      }
    }
  };
  if (T <= 4) {
    for (int t = 0; t < T; t++) do_row(t);
    return;
  }
  int nthreads = std::min(T, 8);
  std::vector<std::thread> pool;
  pool.reserve(nthreads);
  for (int wi = 0; wi < nthreads; wi++) {
    pool.emplace_back([&, wi]() {
      for (int t = wi; t < T; t += nthreads) do_row(t);
    });
  }
  for (auto& th : pool) th.join();
}

namespace {
template <typename T>
T* gpu_upload(const void* src, size_t nbytes, std::vector<void*>& tracked) {
  void* p = nullptr;
  CK_HIP(hipMalloc(&p, std::max<size_t>(nbytes, 16)));
  if (nbytes > 0) CK_HIP(hipMemcpy(p, src, nbytes, hipMemcpyHostToDevice));
  tracked.push_back(p);
  return static_cast<T*>(p);
}

void* gpu_upload_f32(const std::vector<float>& v, std::vector<void*>& tracked) {
  return gpu_upload<float>(v.data(), v.size() * 4, tracked);
}

void ensure_scratch(uint8_t*& ptr, size_t& cap, size_t need) {
  if (cap >= need) return;
  if (ptr) (void)hipFree(ptr);
  CK_HIP(hipMalloc(reinterpret_cast<void**>(&ptr), need));
  cap = need;
}

void launch_mod(hipFunction_t fn, int gx, int gy, int gz, int bx, void** args) {
  CK_HIP(hipModuleLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, nullptr, args, nullptr));
}

template<class Submit>
void repack_chunks(int rows, size_t stride, Submit submit) {
  if (rows <= 0 || rows > INT_MAX - 15 || !stride || stride > kRepackStagingBytes / 16)
    throw std::invalid_argument("invalid GGUF repack shape");
  const int batch = int(kRepackStagingBytes / stride) & ~15;
  for (int first = 0; first < rows;) {
    const int count = std::min(batch, rows - first);
    submit(size_t(first) * stride, count * stride, (count + 15) & ~15);
    first += count;
  }
}
} // namespace

void ModelWeights::upload_constants(hipModule_t mod) {
  // Exact exp2((i - 128) / 24) LUT for s8 scales (1 KB constant memory)
  float hlut[256];
  for (int i = 0; i < 256; i++) hlut[i] = std::exp2((i - 128.0f) / 24.0f);
  hipDeviceptr_t dptr = 0; size_t sz = 0;
  CK_HIP(hipModuleGetGlobal(&dptr, &sz, mod, "c_exp2_lut"));
  CK_HIP(hipMemcpyHtoD(dptr, hlut, sizeof(hlut)));

  // Exact FP16 gain palettes {0.62, 0.86, 1.12, 1.48} for v_perm_b32 unpack
  float gf[4] = {0.62f, 0.86f, 1.12f, 1.48f};
  uint32_t pl[4], ph[4];
  for (int i = 0; i < 4; i++) {
    uint16_t bits = f32_to_fp16(gf[i]);
    uint32_t lo = bits & 0xFFu, hi = (bits >> 8) & 0xFFu;
    pl[i] = lo | (0u << 8) | (lo << 16);
    ph[i] = (hi | 0x80u) | (0u << 8) | (hi << 16);
  }
  CK_HIP(hipModuleGetGlobal(&dptr, &sz, mod, "c_pal_f16_lo"));
  CK_HIP(hipMemcpyHtoD(dptr, pl, sizeof(pl)));
  CK_HIP(hipModuleGetGlobal(&dptr, &sz, mod, "c_pal_f16_hi"));
  CK_HIP(hipMemcpyHtoD(dptr, ph, sizeof(ph)));
}

static bool ends_with_ci(const std::string& s, const char* suf) {
  size_t sl = std::strlen(suf);
  if (s.size() < sl) return false;
  for (size_t i = 0; i < sl; i++) {
    char a = s[s.size() - sl + i];
    char b = suf[i];
    if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
    if (a != b) return false;
  }
  return true;
}

bool ModelWeights::load_gguf(const std::string& gguf_path, hipModule_t mod, std::string* err) {
  free_all();
  double t0 = now_ms();
  is_gguf = true;
  if (!embed.gguf.open(gguf_path, err)) return false;

  hipFunction_t fn_repack = nullptr;
  CK_HIP(hipModuleGetFunction(&fn_repack, mod, "repack_ggml_r16"));
  struct LaneRepack {
    GgmlType type;
    const char* symbol;
    hipFunction_t fn = nullptr;
  } lane_repacks[] = {
      {GGML_TYPE_Q3_K,    "repack_ggml_r16_Q3_K"},
      {GGML_TYPE_Q2_K,    "repack_ggml_r16_Q2_K"},
      {GGML_TYPE_IQ3_S,   "repack_ggml_r16_IQ3_S"},
      {GGML_TYPE_IQ3_XXS, "repack_ggml_r16_IQ3_XXS"},
      {GGML_TYPE_IQ2_S,   "repack_ggml_r16_IQ2_S"},
      {GGML_TYPE_Q8_0,    "repack_ggml_r16_Q8_0"},
  };
  for (auto& repack : lane_repacks) {
    CK_HIP(hipModuleGetFunction(&repack.fn, mod, repack.symbol));
  }

  const GgufTensor& temb = embed.gguf.require("token_embd.weight");
  if (temb.type != GGML_TYPE_BF16 || temb.dims.size() < 2 || temb.dims[0] != H || temb.dims[1] != VOCAB) {
    if (err) *err = "Unexpected token_embd.weight shape/type in GGUF (expected BF16 [6656, 202048])";
    return false;
  }
  embed.is_bf16 = true;
  embed.bf16 = reinterpret_cast<const uint16_t*>(temb.data);

  // Reuse a single staging allocation even for the large IQ4_XS head.
  struct Staging {
    uint8_t* data = nullptr;
    ~Staging() { if (data) (void)hipFree(data); }
  } staging;
  CK_HIP(hipMalloc(reinterpret_cast<void**>(&staging.data), kRepackStagingBytes + 16));

  auto upload_gguf_w = [&](const std::string& name, GgufWeight& dst) -> bool {
    const GgufTensor* t = embed.gguf.find(name);
    if (!t || t->dims.size() < 2) {
      if (err) *err = "Missing GGUF 2D tensor: " + name;
      return false;
    }
    auto ti = ggml_type_info(t->type);
    if (ti.block_elems == 0 || t->dims[0] <= 0 || t->dims[0] > INT_MAX || t->dims[0] % 256 ||
        t->dims[1] <= 0 || t->dims[1] > INT_MAX - 15) {
      if (err) *err = "Unsupported GGML quant type " + std::to_string(t->type) + " for " + name;
      return false;
    }
    dst.type = t->type;
    dst.K = static_cast<int>(t->dims[0]);
    dst.rows = static_cast<int>(t->dims[1]);
    int nsb = dst.K / 256;
    int sb_bytes = (256 / ti.block_elems) * ti.block_bytes;
    int n16 = sb_bytes / 2;
    int padded_rows = (dst.rows + 15) & ~15;
    const size_t stride = size_t(nsb) * sb_bytes;
    if (t->nbytes != size_t(dst.rows) * stride) {
      if (err) *err = "Unexpected GGUF matrix size: " + name;
      return false;
    }
    size_t dst_bytes = size_t(padded_rows) * stride;

    void* p = nullptr;
    CK_HIP(hipMalloc(&p, dst_bytes + 16));
    gpu_allocs.push_back(p);
    dst.data = static_cast<uint8_t*>(p);
    dst.allocation_bytes = dst_bytes + 16;

    hipFunction_t lane_fn = nullptr;
    for (const auto& repack : lane_repacks) {
      if (t->type == repack.type) lane_fn = repack.fn;
    }
    // Synchronous H2D and both repackers use the same default stream.
    repack_chunks(dst.rows, stride, [&](size_t offset, size_t bytes, int rows) {
      auto* out = dst.data + offset;
      CK_HIP(hipMemcpy(staging.data, t->data + offset, bytes, hipMemcpyHostToDevice));
      if (rows * stride > bytes) CK_HIP(hipMemset(staging.data + bytes, 0, rows * stride - bytes));
      if (lane_fn) {
        int groups = (rows / 16) * nsb;
        void* args[] = {&staging.data, &out, &rows, &nsb};
        launch_mod(lane_fn, (groups + 3) / 4, 1, 1, 256, args);
      } else {
        int words = rows * nsb * n16;
        void* args[] = {&staging.data, &out, &rows, &nsb, &n16};
        launch_mod(fn_repack, (words + 255) / 256, 1, 1, 256, args);
      }
    });
    CK_HIP(hipDeviceSynchronize());
    return true;
  };

  auto upload_norm = [&](const std::string& name, bool sub_one) -> float* {
    const GgufTensor& t = embed.gguf.require(name);
    int n = static_cast<int>(t.dims[0]);
    std::vector<float> v(n);
    if (t.type == GGML_TYPE_F32) {
      std::memcpy(v.data(), t.data, static_cast<size_t>(n) * 4);
    } else if (t.type == GGML_TYPE_BF16) {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(t.data);
      for (int i = 0; i < n; i++) v[i] = bf16_to_f32(s[i]);
    } else if (t.type == GGML_TYPE_F16) {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(t.data);
      for (int i = 0; i < n; i++) v[i] = fp16_to_f32(s[i]);
    }
    // GGUF Muse-Glimmer pre-bakes (weight + 1) into layer norms; our rms_norm(mode=0) & rms_norm_add add +1.
    if (sub_one) {
      for (int i = 0; i < n; i++) v[i] -= 1.0f;
    }
    return static_cast<float*>(gpu_upload_f32(v, gpu_allocs));
  };

  size_t total_gpu_bytes = 0;
  if (!upload_gguf_w("output.weight", g_head)) return false;
  total_gpu_bytes += embed.gguf.require("output.weight").nbytes;
  for (int li = 0; li < LAYERS; li++) {
    std::string pfx = "blk." + std::to_string(li) + ".";
    LayerWeights& L = layers[li];
    if (!upload_gguf_w(pfx + "attn_q.weight", L.g_q) ||
        !upload_gguf_w(pfx + "attn_k.weight", L.g_k) ||
        !upload_gguf_w(pfx + "attn_v.weight", L.g_v) ||
        !upload_gguf_w(pfx + "attn_gate.weight", L.g_gate) ||
        !upload_gguf_w(pfx + "attn_output.weight", L.g_o) ||
        !upload_gguf_w(pfx + "ffn_gate.weight", L.g_mlp_gate) ||
        !upload_gguf_w(pfx + "ffn_up.weight", L.g_mlp_up) ||
        !upload_gguf_w(pfx + "ffn_down.weight", L.g_mlp_down)) {
      return false;
    }
    for (const char* nm : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                           "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
      total_gpu_bytes += embed.gguf.require(pfx + nm).nbytes;
    }
    L.input_ln = upload_norm(pfx + "attn_norm.weight", true);
    L.post_attn_ln = upload_norm(pfx + "post_attention_norm.weight", true);
    L.pre_ffn_ln = upload_norm(pfx + "ffn_norm.weight", true);
    L.post_ffn_ln = upload_norm(pfx + "post_ffw_norm.weight", true);
  }

  (void)hipFree(std::exchange(staging.data, nullptr));
  final_norm = upload_norm("output_norm.weight", false);

  std::vector<float> h_invf(HD / 2);
  for (int i = 0; i < HD / 2; i++) {
    h_invf[i] = static_cast<float>(std::pow(static_cast<double>(ROPE_THETA), -static_cast<double>(2 * i) / HD));
  }
  invf = static_cast<float*>(gpu_upload_f32(h_invf, gpu_allocs));

  std::printf("[LOAD] GGUF 52 layers (%.2f GiB GPU) + BF16 host embed + head (%s) in %.2fs\n",
              total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
              ggml_type_info(g_head.type).name,
              (now_ms() - t0) / 1000.0);
  print_mem_stats("after-weights");
  return true;
}

bool ModelWeights::load(const std::string& model_dir, hipModule_t mod, bool fp32_q4_scales, std::string* err) {
  if (ends_with_ci(model_dir, ".gguf")) {
    return load_gguf(model_dir, mod, err);
  }
  is_gguf = false;
  embed.is_bf16 = false;
  double t0 = now_ms();
  upload_constants(mod);

  hipFunction_t fn_repack_t = nullptr, fn_repack_p2 = nullptr;
  CK_HIP(hipModuleGetFunction(&fn_repack_t, mod, "repack_ternary"));
  CK_HIP(hipModuleGetFunction(&fn_repack_p2, mod, "repack_p2perm_gs"));

  SafetensorsFile scales_st;
  if (!scales_st.open(model_dir + "\\scales.st", err)) return false;

  uint8_t* d_q3 = nullptr; size_t cap_q3 = 0;
  uint8_t* d_q2 = nullptr; size_t cap_q2 = 0;
  uint8_t* d_g  = nullptr; size_t cap_g  = 0;
  uint8_t* d_s8 = nullptr; size_t cap_s8 = 0;

  static const char* TERN_KINDS[6] = {
    "self_attn.q_proj.weight", "self_attn.gate_proj.weight", "self_attn.o_proj.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"
  };

  for (int li = 0; li < LAYERS; li++) {
    char lpath[512];
    std::snprintf(lpath, sizeof(lpath), "%s\\layer-%02d.st", model_dir.c_str(), li);
    SafetensorsFile lf;
    if (!lf.open(lpath, err)) {
      if (d_q3) (void)hipFree(d_q3);
      if (d_q2) (void)hipFree(d_q2);
      if (d_g)  (void)hipFree(d_g);
      if (d_s8) (void)hipFree(d_s8);
      return false;
    }

    LayerWeights& L = layers[li];
    TernaryWeight* tw_ptrs[6] = {
      &L.q_proj, &L.gate_proj, &L.o_proj, &L.mlp_gate, &L.mlp_up, &L.mlp_down
    };
    std::string pfx = std::to_string(li) + ".";

    for (int k = 0; k < 6; k++) {
      std::string kind = TERN_KINDS[k];
      const StTensor& ts8 = scales_st.require(pfx + kind + ".s");
      const StTensor& td  = scales_st.require(pfx + kind + ".d");
      const StTensor& tr  = lf.require(kind + ".r");
      const StTensor& tq  = lf.require(kind + ".q");
      const StTensor& tg  = lf.require(kind + ".g");

      int rows = static_cast<int>(ts8.shape[0]);
      int nseg = static_cast<int>(ts8.shape[1]);
      int K = nseg * 128;
      int64_t total = static_cast<int64_t>(rows) * K;

      ensure_scratch(d_q3, cap_q3, tq.nbytes + 16);
      CK_HIP(hipMemcpy(d_q3, tq.data, tq.nbytes, hipMemcpyHostToDevice));

      int64_t q2_bytes = (total + 3) / 4;
      ensure_scratch(d_q2, cap_q2, static_cast<size_t>(q2_bytes) + 16);
      int gx_r = static_cast<int>((q2_bytes + 255) / 256);
      void* args_r[] = {&d_q3, &d_q2, &total};
      launch_mod(fn_repack_t, gx_r, 1, 1, 256, args_r);

      ensure_scratch(d_g, cap_g, tg.nbytes + 16);
      CK_HIP(hipMemcpy(d_g, tg.data, tg.nbytes, hipMemcpyHostToDevice));
      ensure_scratch(d_s8, cap_s8, ts8.nbytes + 16);
      CK_HIP(hipMemcpy(d_s8, ts8.data, ts8.nbytes, hipMemcpyHostToDevice));

      int nblock = (rows + 127) / 128;
      size_t p2_bytes = static_cast<size_t>(nblock) * nseg * 256 * 16;
      size_t gs_bytes = static_cast<size_t>(nblock) * nseg * 128 * sizeof(uint32_t);
      uint8_t* d_p2 = nullptr;
      uint32_t* d_gs = nullptr;
      CK_HIP(hipMalloc(reinterpret_cast<void**>(&d_p2), p2_bytes));
      CK_HIP(hipMalloc(reinterpret_cast<void**>(&d_gs), gs_bytes));
      gpu_allocs.push_back(d_p2);
      gpu_allocs.push_back(d_gs);

      void* args_p[] = {&d_q2, &d_g, &d_s8, &d_p2, &d_gs, &rows, &K};
      launch_mod(fn_repack_p2, nblock * nseg, 1, 1, 256, args_p);
      CK_HIP(hipDeviceSynchronize());

      TernaryWeight& tw = *tw_ptrs[k];
      tw.p2 = d_p2;
      tw.gs = d_gs;
      tw.r = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(tr), gpu_allocs));
      tw.d = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(td), gpu_allocs));
      tw.rows = rows;
      tw.K = K;
    }

    auto load_quant = [&](const char* kind, QuantWeight& qw) {
      const StTensor& tq = lf.require(std::string(kind) + ".q");
      const StTensor& ts = scales_st.require(pfx + kind + ".s");
      const StTensor& td = scales_st.require(pfx + kind + ".d");
      qw.mode = (tq.dtype == StDType::I8) ? QuantWeight::I8 : QuantWeight::Q4;
      qw.rows = static_cast<int>(ts.shape[0]);
      qw.K = static_cast<int>(ts.shape[1]) * 64;
      std::vector<uint8_t> qpad(tq.nbytes + 16, 0);
      std::memcpy(qpad.data(), tq.data, tq.nbytes);
      qw.q = gpu_upload<uint8_t>(qpad.data(), qpad.size(), gpu_allocs);
      if (fp32_q4_scales || qw.mode == QuantWeight::I8) {
        qw.s = gpu_upload_f32(SafetensorsFile::to_f32(ts), gpu_allocs);
        qw.f16_s = false;
      } else if (ts.dtype == StDType::F16) {
        qw.s = gpu_upload<uint16_t>(ts.data, ts.nbytes, gpu_allocs);
        qw.f16_s = true;
      } else {
        std::vector<float> s_f32 = SafetensorsFile::to_f32(ts);
        std::vector<uint16_t> s_f16(s_f32.size());
        for (size_t i = 0; i < s_f32.size(); i++) s_f16[i] = f32_to_fp16(s_f32[i]);
        qw.s = gpu_upload<uint16_t>(s_f16.data(), s_f16.size() * 2, gpu_allocs);
        qw.f16_s = true;
      }
      qw.d = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(td), gpu_allocs));
    };
    load_quant("self_attn.k_proj.weight", L.k_proj);
    load_quant("self_attn.v_proj.weight", L.v_proj);

    L.input_ln = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(scales_st.require(pfx + "input_layernorm.weight")), gpu_allocs));
    L.post_attn_ln = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(scales_st.require(pfx + "post_attention_layernorm.weight")), gpu_allocs));
    L.pre_ffn_ln = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(scales_st.require(pfx + "pre_feedforward_layernorm.weight")), gpu_allocs));
    L.post_ffn_ln = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(scales_st.require(pfx + "post_feedforward_layernorm.weight")), gpu_allocs));
  }

  if (d_q3) (void)hipFree(d_q3);
  if (d_q2) (void)hipFree(d_q2);
  if (d_g)  (void)hipFree(d_g);
  if (d_s8) (void)hipFree(d_s8);
  scales_st.close();

  // Host-resident embedding (saves 546 MiB VRAM)
  if (!embed.file.open(model_dir + "\\embedding.st", err)) return false;
  const char* ekey = "model.language_model.embed_tokens.weight";
  embed.q = embed.file.require(std::string(ekey) + ".q").data;
  embed.s = reinterpret_cast<const uint16_t*>(embed.file.require(std::string(ekey) + ".s").data);
  embed.d = SafetensorsFile::to_f32(embed.file.require(std::string(ekey) + ".d"));
  embed.row_bytes = H * 3 / 8;

  // lm_head (Q4, native F16 scales) + final_norm
  SafetensorsFile hf;
  if (!hf.open(model_dir + "\\head.st", err)) return false;
  {
    const StTensor& hq = hf.require("lm_head.weight.q");
    const StTensor& hs = hf.require("lm_head.weight.s");
    const StTensor& hd = hf.require("lm_head.weight.d");
    head.mode = QuantWeight::Q4;
    head.rows = VOCAB;
    head.K = H;
    std::vector<uint8_t> qpad(hq.nbytes + 16, 0);
    std::memcpy(qpad.data(), hq.data, hq.nbytes);
    head.q = gpu_upload<uint8_t>(qpad.data(), qpad.size(), gpu_allocs);
    if (fp32_q4_scales) {
      head.s = gpu_upload_f32(SafetensorsFile::to_f32(hs), gpu_allocs);
      head.f16_s = false;
    } else if (hs.dtype == StDType::F16) {
      head.s = gpu_upload<uint16_t>(hs.data, hs.nbytes, gpu_allocs);
      head.f16_s = true;
    } else {
      std::vector<float> s_f32 = SafetensorsFile::to_f32(hs);
      std::vector<uint16_t> s_f16(s_f32.size());
      for (size_t i = 0; i < s_f32.size(); i++) s_f16[i] = f32_to_fp16(s_f32[i]);
      head.s = gpu_upload<uint16_t>(s_f16.data(), s_f16.size() * 2, gpu_allocs);
      head.f16_s = true;
    }
    head.d = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(hd), gpu_allocs));
    final_norm = static_cast<float*>(gpu_upload_f32(SafetensorsFile::to_f32(hf.require("model.language_model.norm.weight")), gpu_allocs));
  }
  hf.close();

  std::vector<float> h_invf(HD / 2);
  for (int i = 0; i < HD / 2; i++) {
    h_invf[i] = static_cast<float>(std::pow(static_cast<double>(ROPE_THETA), -static_cast<double>(2 * i) / HD));
  }
  invf = static_cast<float*>(gpu_upload_f32(h_invf, gpu_allocs));

  std::printf("[LOAD] 52 layers (P2PERM exact s8+r) + host embed + head in %.2fs\n",
              (now_ms() - t0) / 1000.0);
  print_mem_stats("after-weights");
  return true;
}

size_t ModelWeights::plan_offload(size_t needed) const {
  size_t total = 0;
  if (!parked.empty()) throw std::logic_error("Decoder weights still in RAM");
  // Never offload g_head (output.weight): keep the largest tensor permanently
  // resident in local VRAM to preserve WDDM residency order.
  for (const auto& layer : layers) {
    for (auto* w : {&layer.g_mlp_gate, &layer.g_mlp_up, &layer.g_mlp_down}) {
      if (w->data && w->data == g_head.data)
        throw std::logic_error("Refusing to offload output.weight (g_head)");
      if (total >= needed) return total;
      if (w->data) total += w->allocation_bytes;
    }
  }
  if (total < needed) throw std::runtime_error("Not enough decoder FFN weights for vision");
  return total;
}

void ModelWeights::offload(size_t needed) {
  RecoverHip recover;
  parked.reserve(3 * layers.size());
  for (auto& layer : layers) {
    for (auto* w : {&layer.g_mlp_gate, &layer.g_mlp_up, &layer.g_mlp_down}) {
      if (!needed) return;
      if (!w->data || !w->allocation_bytes) continue;
      if (w->data == g_head.data)
        throw std::logic_error("Refusing to offload output.weight (g_head)");
      const auto it = std::find(gpu_allocs.begin(), gpu_allocs.end(), w->data);
      if (it == gpu_allocs.end()) throw std::logic_error("Unowned decoder allocation");
      const size_t n = w->allocation_bytes;
      auto copy = std::make_unique_for_overwrite<uint8_t[]>(n);
      CK_HIP(hipMemcpy(copy.get(), w->data, n, hipMemcpyDeviceToHost));
      CK_HIP(hipFree(w->data));
      parked.push_back({w, size_t(it - gpu_allocs.begin()), std::move(copy)});
      *it = w->data = nullptr;
      needed -= std::min(needed, n);
    }
  }
  if (needed) throw std::logic_error("Offload plan changed");
}

void ModelWeights::restore() {
  RecoverHip recover;
  while (!parked.empty()) {
    auto& p = parked.back();
    const auto n = p.weight->allocation_bytes;
    void* ptr = nullptr;
    CK_HIP(hipMalloc(&ptr, n));
    try {
      CK_HIP(hipMemcpy(ptr, p.bytes.get(), n, hipMemcpyHostToDevice));
      auto check = std::make_unique_for_overwrite<uint8_t[]>(n);
      CK_HIP(hipMemcpy(check.get(), ptr, n, hipMemcpyDeviceToHost));
      if (std::memcmp(check.get(), p.bytes.get(), n))
        throw std::runtime_error("Restored FFN weights differ from original");
    } catch (...) {
      (void)hipFree(ptr);
      throw;
    }
    gpu_allocs[p.owner] = p.weight->data = static_cast<uint8_t*>(ptr);
    parked.pop_back();
  }
}

void ModelWeights::free_all() {
  parked.clear();
  for (void* p : gpu_allocs) { if (p) (void)hipFree(p); }
  gpu_allocs.clear();
  embed.close();
  is_gguf = false;
}

void KVPool::init(int max_ctx_tokens, int initial_tokens) {
  free_all();
  max_ctx = max_ctx_tokens;
  max_pages = (max_ctx + PAGE_TOKENS - 1) / PAGE_TOKENS;

  size_t slide_layer_elems = static_cast<size_t>(WINP) * KV_DIM;
  size_t slide_slab_bytes = slide_layer_elems * SLIDE_LAYERS * sizeof(_Float16);
  CK_HIP(hipMalloc(reinterpret_cast<void**>(&slide_k_slab), slide_slab_bytes));
  CK_HIP(hipMalloc(reinterpret_cast<void**>(&slide_v_slab), slide_slab_bytes));
  CK_HIP(hipMemset(slide_k_slab, 0, slide_slab_bytes));
  CK_HIP(hipMemset(slide_v_slab, 0, slide_slab_bytes));
  for (int i = 0; i < SLIDE_LAYERS; i++) {
    slide_k[i] = slide_k_slab + i * slide_layer_elems;
    slide_v[i] = slide_v_slab + i * slide_layer_elems;
  }

  for (int i = 0; i < FULL_LAYERS; i++) {
    CK_HIP(hipMalloc(reinterpret_cast<void**>(&d_ptable[i]), static_cast<size_t>(max_pages) * sizeof(int)));
    h_ptable[i].resize(max_pages);
    for (int p = 0; p < max_pages; p++) h_ptable[i][p] = p;
    CK_HIP(hipMemcpy(d_ptable[i], h_ptable[i].data(), static_cast<size_t>(max_pages) * sizeof(int), hipMemcpyHostToDevice));
  }
  cap_pages = 0;
  ensure_tokens(std::min(initial_tokens, max_ctx));
}

int KVPool::grow_target_pages(int needed_tokens) const {
  int need_pages = (needed_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS;
  return stepped_pages(cap_pages, need_pages, max_pages);
}

// Publish each replacement only after both the copy and initialization
// succeed. Every plane always covers the advertised capacity, even after
// a partial growth or shrink. Only an optional shrink can decline on OOM.
enum class KVResize { Grow, Shrink, Discard };
static bool resize_full_kv(KVPool& pool, int pages, KVResize mode) {
  const bool preserve = mode != KVResize::Discard;
  int plane = 0;
  bool changed = false;
  auto resize = [&]<class T>(T*& ptr, size_t width) {
    int* actual = pool.shared ? &pool.shared->plane_pages[plane++] : nullptr;
    if (actual && (*actual == pages || (*actual > pages && mode == KVResize::Grow))) return true;
    const size_t old = preserve ? size_t(pool.cap_pages) * PAGE_TOKENS * width : 0;
    const size_t count = size_t(pages) * PAGE_TOKENS * width;
    if (!preserve && ptr) { (void)hipFree(ptr); ptr = nullptr; }
    T* next = nullptr;
    const auto status = hipMalloc(reinterpret_cast<void**>(&next), count * sizeof(T));
    if (mode == KVResize::Shrink && status == hipErrorOutOfMemory) return false;
    CK_HIP(status);
    try {
      if (old) CK_HIP(hipMemcpy(next, ptr, old * sizeof(T), hipMemcpyDeviceToDevice));
      if (count > old) CK_HIP(hipMemset(next + old, 0, (count - old) * sizeof(T)));
    } catch (...) {
      (void)hipFree(next);
      throw;
    }
    if (!changed) { ++pool.generation; changed = true; }
    if (ptr) (void)hipFree(ptr);
    ptr = next;
    if (actual) *actual = pages;
    return true;
  };
  for (int i = 0; i < FULL_LAYERS; ++i) {
    if (!resize(pool.full_k[i], KV_DIM) || !resize(pool.full_v[i], KV_DIM) ||
        !resize(pool.full_ks[i], KVH) || !resize(pool.full_vs[i], KVH)) return false;
  }
  CK_HIP(hipDeviceSynchronize());
  if (pool.shared) pool.shared->pages.grow(pages);
  pool.cap_pages = pages;
  return true;
}

bool KVPool::shrink_to(int target_tokens) {
  if (shared) return false; // never discard another sequence's pages
  int target_pages = std::max(64, (target_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS);
  target_pages = std::min(target_pages, max_pages);
  if (cap_pages <= std::max(128, target_pages * 2)) return false;
  int old_pages = cap_pages;
  CK_HIP(hipDeviceSynchronize());
  resize_full_kv(*this, target_pages, KVResize::Discard);
  std::printf("[KVPOOL] shrunk full KV %d -> %d pages (%d tok)\n", old_pages, cap_pages, cap_pages * PAGE_TOKENS);
  std::fflush(stdout);
  return true;
}

bool KVPool::ensure_tokens(int needed_tokens) {
  if (needed_tokens < 0 || needed_tokens > max_ctx)
    throw std::length_error("KV launch exceeds configured context");
  const int need_pages = int((int64_t(needed_tokens) + PAGE_TOKENS - 1) / PAGE_TOKENS);
  if (shared && need_pages > int(shared->pages[shared->bound].map.size()))
    throw std::length_error("KV launch exceeds mapped reservation");
  if (need_pages <= cap_pages) return false;
  if (need_pages > max_pages) throw std::length_error("KV launch exceeds page table");
  int new_pages = grow_target_pages(needed_tokens);
  double t0 = now_ms();
  resize_full_kv(*this, new_pages, KVResize::Grow);
  {
    hipMemPool_t pool = nullptr;
    if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool) (void)hipMemPoolTrimTo(pool, 0);
  }
  std::printf("[KVPOOL] grew native-Vt full KV to %d pages (%d tok, %.1f MiB full + %.1f MiB slide) in %.1f ms\n",
              cap_pages, cap_pages * PAGE_TOKENS,
              (cap_pages * bytes_per_page_all()) / (1024.0 * 1024.0),
              (2.0 * SLIDE_LAYERS * WINP * KV_DIM * 2.0) / (1024.0 * 1024.0),
              now_ms() - t0);
  std::fflush(stdout);
  return true;
}

void KVPool::save_sliding_to_host(std::vector<uint16_t>& dst_k, std::vector<uint16_t>& dst_v) const {
  size_t elems = static_cast<size_t>(SLIDE_LAYERS) * WINP * KV_DIM;
  dst_k.resize(elems);
  dst_v.resize(elems);
  CK_HIP(hipMemcpy(dst_k.data(), slide_k_slab, elems * 2, hipMemcpyDeviceToHost));
  CK_HIP(hipMemcpy(dst_v.data(), slide_v_slab, elems * 2, hipMemcpyDeviceToHost));
}

void KVPool::restore_sliding_from_host(const std::vector<uint16_t>& src_k, const std::vector<uint16_t>& src_v) {
  size_t elems = static_cast<size_t>(SLIDE_LAYERS) * WINP * KV_DIM;
  CK_HIP(hipMemcpy(slide_k_slab, src_k.data(), elems * 2, hipMemcpyHostToDevice));
  CK_HIP(hipMemcpy(slide_v_slab, src_v.data(), elems * 2, hipMemcpyHostToDevice));
}

void KVPool::grow_physical(int pages) {
  if (!shared || pages > 2 * max_pages) throw std::length_error("invalid physical pool size");
  if (pages > cap_pages) resize_full_kv(*this, pages, KVResize::Grow);
}

bool KVPool::shrink_physical(int pages) {
  if (!shared || shared->bound || pages <= 0 || pages > cap_pages)
    throw std::logic_error("invalid physical KV shrink");
  // Lower the common bound BEFORE replacing the first plane. A failed
  // allocation leaves a mix of old and new planes, all safe at this bound.
  shared->pages.shrink(pages);
  cap_pages = pages;
  return resize_full_kv(*this, pages, KVResize::Shrink);
}

void KVPool::allocate_secondary(bool draft) {
  auto& v = shared->secondary;
  if (shared->bound || v.slide_k) throw std::logic_error("secondary slot already bound");
  // Secondary bindings have their own graph lifetime. Neither allocation
  // nor release moves the primary rings, tables or shared full KV planes.
  auto alloc = [](auto*& ptr, size_t bytes) {
    CK_HIP(hipMalloc(reinterpret_cast<void**>(&ptr), bytes));
    CK_HIP(hipMemset(ptr, 0, bytes));
  };
  try {
    for (auto& table : v.pages) alloc(table, size_t(max_pages) * sizeof(int));
    for (auto* slab : {&v.slide_k, &v.slide_v})
      alloc(*slab, size_t(SLIDE_LAYERS) * WINP * KV_DIM * sizeof(_Float16));
    if (draft) for (auto* rings : {&v.draft_k, &v.draft_v})
      for (auto& ring : *rings) alloc(ring, size_t(WINP) * 1024 * sizeof(_Float16));
  } catch (...) {
    free_secondary();
    throw;
  }
}

void KVPool::free_secondary(bool draft_only) {
  if (!shared) return;
  bind(0);
  auto& v = shared->secondary;
  auto drop = [](auto*& p) { if (p) (void)hipFree(p); p = nullptr; };
  for (auto* rings : {&v.draft_k, &v.draft_v}) for (auto& ring : *rings) drop(ring);
  if (draft_only) return;
  drop(v.slide_k);
  drop(v.slide_v);
  for (auto& p : v.pages) drop(p);
}

void KVPool::bind(int slot) {
  if (!shared || shared->bound == slot) return;
  auto& other = shared->secondary;
  std::swap(slide_k_slab, other.slide_k);
  std::swap(slide_v_slab, other.slide_v);
  std::swap(d_ptable, other.pages);
  for (int i = 0; i < SLIDE_LAYERS; ++i) {
    slide_k[i] = slide_k_slab + size_t(i) * WINP * KV_DIM;
    slide_v[i] = slide_v_slab + size_t(i) * WINP * KV_DIM;
  }
  shared->bound = slot;
}

SlotDeviceView KVPool::view(int slot) const {
  SlotDeviceView v;
  if (!shared || shared->bound == slot) {
    v.slide_k = slide_k_slab;
    v.slide_v = slide_v_slab;
    v.pages = d_ptable;
  } else {
    v.slide_k = shared->secondary.slide_k;
    v.slide_v = shared->secondary.slide_v;
    v.pages = shared->secondary.pages;
  }
  if (slot) {
    v.draft_k = shared->secondary.draft_k;
    v.draft_v = shared->secondary.draft_v;
  }
  v.binding_generation = generation;
  return v;
}

void KVPool::upload_map(int slot) {
  const auto& map = shared->pages[slot].map;
  for (auto* p : view(slot).pages)
    CK_HIP(hipMemcpy(p, map.data(), map.size() * sizeof(int), hipMemcpyHostToDevice));
}

void KVPool::free_all() {
  free_secondary();
  shared.reset();
  if (slide_k_slab) { (void)hipFree(slide_k_slab); slide_k_slab = nullptr; }
  if (slide_v_slab) { (void)hipFree(slide_v_slab); slide_v_slab = nullptr; }
  for (int i = 0; i < FULL_LAYERS; i++) {
    if (full_k[i]) { (void)hipFree(full_k[i]); full_k[i] = nullptr; }
    if (full_v[i]) { (void)hipFree(full_v[i]); full_v[i] = nullptr; }
    if (full_ks[i]) { (void)hipFree(full_ks[i]); full_ks[i] = nullptr; }
    if (full_vs[i]) { (void)hipFree(full_vs[i]); full_vs[i] = nullptr; }
    if (d_ptable[i]) { (void)hipFree(d_ptable[i]); d_ptable[i] = nullptr; }
  }
  cap_pages = 0;
}

} // namespace rdna4
