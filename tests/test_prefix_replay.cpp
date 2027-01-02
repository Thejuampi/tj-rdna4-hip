// CPU-only replay of Engine::generate and KVPool growth. Link without HIP.
// No loader, GPU, kernels or model files. Staged picks replace device math.
#include "common.h"
#include "server.h"
#include "suffix_draft.h"
#include "npz_reader.h"
#include "weight_delta.h"
#include "gguf_reader.h"
#include "safetensors.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <iomanip>
#include <sstream>

namespace rdna4 {
struct ReplayClock {
  double now = 1;
  double next_sync_ms = 0;
  double sample_ms = 0;
} replay_clock;
double now_ms() { return replay_clock.now; }
MemStats simulated_memory;
#ifdef RDNA4_BATCH_REPLAY
struct MemoryScript {
  std::vector<MemStats> samples;
  std::function<MemStats()> measure;
  size_t queries = 0, queries_at_wait = 0;
  int waits = 0;
} memory_script;
MemStats query_mem_stats() {
  if (memory_script.measure) return memory_script.measure();
  if (memory_script.samples.empty()) return simulated_memory;
  return memory_script.samples.at(memory_script.queries++);
}
void wait_pressure_retry() {
  ++memory_script.waits;
  memory_script.queries_at_wait = memory_script.queries;
  replay_clock.now += 20;
}
#else
MemStats query_mem_stats() { return simulated_memory; }
#endif
void print_mem_stats(const char*) {}
}

namespace {
namespace rdna4 {
using namespace ::rdna4;
void softcap_logits(float* row, int n) {
  ::rdna4::softcap_logits(row, n);
  replay_clock.now += replay_clock.sample_ms;
}
}
#ifndef RDNA4_BATCH_REPLAY
#define RDNA4_NO_BATCH_GPU 1
#endif
#include "engine.h"
#include "draft.h"

#define CHECK(c) do { if (!(c)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #c); } while (0)
#ifdef RDNA4_BATCH_REPLAY
bool fail_next_fence = false;
#endif
hipError_t replay_sync(hipStream_t) {
#ifdef RDNA4_BATCH_REPLAY
  if (std::exchange(fail_next_fence,false)) return hipErrorLaunchFailure;
#endif
  // Charge only the next stream wait, never the watchdog's subsequent trim.
  rdna4::replay_clock.now += std::exchange(rdna4::replay_clock.next_sync_ms, 0.0);
  return hipSuccess;
}
// With stub device pointers, tag each physical sliding slot by its absolute
// input row. The staged upload width includes all rejected verification rows.
// Keep the high word too, so long-context replay detects stale wraps.
std::array<uint16_t,2*rdna4::WINP> target_rows;
struct WideReplay {
  bool copy = false;
  int mismatch = -1, heads = 0, halves = 0, sums = 0;
  float* logits = nullptr;
  float* residual = nullptr;
  std::vector<int> fallback;
} wide_replay;

// Check the actual launch offsets, independently of the staged readbacks.
hipError_t wide_launch(std::string_view name, int gx, void** args) {
  auto& w = wide_replay;
  if (w.copy && name == "rms_norm" && gx == 32 && *static_cast<int*>(args[5]) == 1)
    CHECK(*static_cast<float**>(args[0]) == w.residual + w.heads * 32 * rdna4::H);
  if (w.logits && (name == "sample_top128_tiles" || name == "sample_exp_sum"))
    CHECK(*static_cast<float**>(args[0]) == w.logits + w.halves * 16 * rdna4::VOCAB);
  return hipSuccess;
}
#ifdef RDNA4_BATCH_REPLAY
int ring_copies = 0, fail_ring_copy = -1;
std::vector<std::pair<int,int>> target_writes;
#endif
hipError_t replay_upload(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
  static int pos;
  auto& w = wide_replay;
  if (kind == hipMemcpyDeviceToHost && w.copy && n == 32 * sizeof(int)) {
    for (int i = 0; i < 32; ++i) {
      const int row = 32 * w.heads + i;
      static_cast<int*>(dst)[i] = row == w.mismatch ? 300 : row + 2;
    }
    ++w.heads;
  }
  if (kind == hipMemcpyDeviceToHost && w.logits) {
    if (n == sizeof(rdna4::topk::Batch)) {
      auto& batch = *static_cast<rdna4::topk::Batch*>(dst);
      for (int i = 0; i < 16; ++i) {
        const int row = 16 * w.halves + i;
        const int id = row == w.mismatch ? 40 : row + 2;
        for (int j = 0; j < 128; ++j) batch.row[i].store(j, {j ? -60.f : 60.f, id+j});
        // Force a late full-row read on each side of the half boundary.
        batch.row[i].excluded = row == 15 || row == 16 || row == 31 ? NAN : -60.f;
      }
      ++w.halves;
    } else if (n == 16 * 4 * sizeof(float)) {
      std::fill_n(static_cast<float*>(dst), 64, 0.25f);
      ++w.sums;
    } else if (n == rdna4::VOCAB * sizeof(float)) {
      const auto row = (static_cast<const float*>(src) - w.logits) / rdna4::VOCAB;
      CHECK(row >= 0 && row < 32);
      if (w.halves) w.fallback.push_back(int(row));
      auto* out = static_cast<float*>(dst);
      std::fill_n(out, rdna4::VOCAB, -60.f);
      out[w.halves ? row + 2 : 1] = 60.f;
    }
  }
#ifdef RDNA4_BATCH_REPLAY
  if (kind == hipMemcpyDeviceToDevice) {
    CHECK(dst && src && dst != src);
    if (w.copy) {
      constexpr size_t stride = 5 * rdna4::H * sizeof(float);
      CHECK(n && n <= 16 * stride && n % stride == 0);
      const auto offset = static_cast<const char*>(src) - static_cast<char*>(dst);
      CHECK(offset >= 32 * stride && offset % (16 * stride) == 0 && offset+n <= 256 * stride);
      std::memcpy(dst, src, n);
      return hipSuccess;
    }
    CHECK(n == 2 * rdna4::disk_kv::slide_words || n == 2 * rdna4::disk_kv::draft_words);
    if (++ring_copies == fail_ring_copy) return hipErrorOutOfMemory;
    std::memcpy(dst, src, n);
  }
#endif
  if (kind == hipMemcpyHostToDevice) {
    if (n == sizeof(int) || n == 2 * sizeof(int) || n == sizeof(VerifyPosition)) {
      pos = *static_cast<const int*>(src);
      if (n == 2 * sizeof(int)) CHECK(static_cast<const int*>(src)[1] == pos + 16);
    }
    else if (n % (rdna4::H * sizeof(float)) == 0) {
      const int count = int(n / (rdna4::H * sizeof(float)));
#ifdef RDNA4_BATCH_REPLAY
      target_writes.emplace_back(pos, count);
#endif
      for (int i=pos; i<pos+count; ++i) {
        target_rows[i % rdna4::WINP] = uint16_t(i+1);
        target_rows[rdna4::WINP + i % rdna4::WINP] = uint16_t((i+1) >> 16);
      }
    }
  }
  return hipSuccess;
}
hipError_t replay_copy(void* dst, const void* src, size_t n) {
  if (dst && src) std::memcpy(dst, src, n);
  else if (n == 2 * rdna4::disk_kv::slide_words) {
    if (dst) std::memcpy(dst, target_rows.data(), sizeof(target_rows));
    if (src) std::memcpy(target_rows.data(), src, sizeof(target_rows));
  }
  return hipSuccess;
}
// Keep stubbed arguments type-checked and used without evaluating device calls.
#define REPLAY_NOOP(call) ((void)sizeof(call), hipSuccess)
#if defined(RDNA4_KV_REPLAY) || defined(RDNA4_BATCH_REPLAY)
// CPU allocations only. A non-owned pointer belongs to the existing fixture.
std::unordered_set<void*> simulated_planes;
int fail_after = -1;
hipError_t allocate_plane(void** dst, size_t bytes) {
  if (fail_after == 0) return hipErrorOutOfMemory;
  if (fail_after > 0) --fail_after;
  *dst = std::calloc(1, bytes);
  if (!*dst) return hipErrorOutOfMemory;
  simulated_planes.insert(*dst);
  return hipSuccess;
}
hipError_t release_plane(void* p) {
  if (simulated_planes.erase(p)) std::free(p);
  return hipSuccess;
}
#define hipMalloc(p,n) allocate_plane(p,n)
#define hipFree(p) release_plane(p)
#else
#define hipFree(...) REPLAY_NOOP(hipFree(__VA_ARGS__))
#define hipMalloc(...) REPLAY_NOOP(hipMalloc(__VA_ARGS__))
#endif
#ifdef RDNA4_BATCH_REPLAY
int sliding_uploads = 0;
bool hold_replaced = false, release_on_trim = true;
bool release_on_draft_free = false, pressure_on_draft_load = false;
int draft_loads = 0;
int pool_trims = 0;
hipError_t replay_trim() {
  ++pool_trims;
  if (hold_replaced && release_on_trim) rdna4::simulated_memory.vram_local_usage = 0;
  return hipSuccess;
}
hipError_t batch_copy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
  if (kind == hipMemcpyDeviceToDevice && hold_replaced)
    rdna4::simulated_memory.vram_local_usage = rdna4::simulated_memory.vram_local_budget;
  if (kind == hipMemcpyHostToDevice && n == 2 * rdna4::disk_kv::slide_words) ++sliding_uploads;
  return replay_copy(dst, src, n);
}
#define hipMemcpy(dst,src,n,kind) batch_copy(dst,src,n,kind)
#else
#define hipMemcpy(dst,src,n,kind) replay_copy(dst,src,n)
#endif
#define hipMemset(...) hipSuccess
#define hipDeviceSynchronize(...) hipSuccess
#ifdef RDNA4_BATCH_REPLAY
#define hipDeviceGetDefaultMemPool(p,...) (*(p) = reinterpret_cast<hipMemPool_t>(1), hipSuccess)
#define hipMemPoolTrimTo(...) replay_trim()
#else
#define hipDeviceGetDefaultMemPool(...) hipSuccess
#define hipMemPoolTrimTo(...) hipSuccess
#endif
#define hipGetErrorString(...) "CPU replay"
#include "weights.cpp"
#define hipStreamBeginCapture(...) hipSuccess
#define hipStreamEndCapture(...) hipSuccess
#define hipGraphDestroy(...) hipSuccess
#ifdef RDNA4_BATCH_REPLAY
// Give the real ensure_graphs() distinct, non-null handles on the CPU.
int graph_captures = 0, graph_destroys = 0;
hipError_t capture_graph(hipGraphExec_t* exec) {
  *exec = reinterpret_cast<hipGraphExec_t>(uintptr_t(++graph_captures));
  return hipSuccess;
}
#define hipGraphInstantiate(exec,...) capture_graph(exec)
#define hipGraphExecDestroy(...) (++graph_destroys, hipSuccess)
int replay_launches = 0;
bool fail_next_launch = false;
hipError_t replay_launch() {
  ++replay_launches;
  return std::exchange(fail_next_launch, false) ? hipErrorLaunchFailure : hipSuccess;
}
#define hipGraphLaunch(...) replay_launch()
#define hipModuleLaunchKernel(...) ((void)sizeof(hipModuleLaunchKernel(__VA_ARGS__)), replay_launch())
#else
#define hipGraphInstantiate(...) hipSuccess
#define hipGraphExecDestroy(...) hipSuccess
#define hipGraphLaunch(...) hipSuccess
#define hipModuleLaunchKernel(...) ((void)sizeof(hipModuleLaunchKernel(__VA_ARGS__)), wide_launch(name, gx, args))
#endif
#define hipMemsetAsync(...) hipSuccess
#define hipMemcpyAsync(dst,src,n,kind,stream) replay_upload(dst,src,n,kind)
#define hipModuleGetFunction(...) hipSuccess
#define hipModuleUnload(...) hipSuccess
#define hipHostMalloc(...) hipErrorOutOfMemory // Pinned buffers must be supplied by the fixture.
#define hipHostFree(...) hipSuccess
#define hipStreamDestroy(...) hipSuccess
#define hipStreamSynchronize replay_sync
#define hipEventSynchronize(...) REPLAY_NOOP(hipEventSynchronize(__VA_ARGS__))
#define hipEventRecord(...) REPLAY_NOOP(hipEventRecord(__VA_ARGS__))
#define hipEventQuery(...) hipSuccess
#define hipEventCreateWithFlags(...) hipSuccess
#define hipEventDestroy(...) hipSuccess
#define hipEventElapsedTime(...) hipSuccess
#ifdef RDNA4_BATCH_REPLAY
#include "memory_admission.cpp"
#endif
#include "engine.cpp"

// Shadow the draft ring with absolute positions so gaps and stale wraps fail
// independently of the engine's high-water accounting.
std::vector<int> draft_rows(rdna4::WINP, -1);
int draft_proposals = 0;
std::vector<std::array<int,3>> injections;
bool sequential_proposal = false;
bool decline_proposal = false, interrupt_tail = false;
namespace rdna4 {
#ifdef RDNA4_BATCH_REPLAY
DFlashDraft::~DFlashDraft() {
  if (release_on_draft_free) simulated_memory.vram_local_usage = 0;
}
#else
DFlashDraft::~DFlashDraft() = default;
#endif
bool DFlashDraft::load(Engine&,const std::string& path,std::string*) {
  CHECK(std::filesystem::path(path).filename() == "fixture-draft");
#ifdef RDNA4_BATCH_REPLAY
  ++draft_loads;
  if (pressure_on_draft_load) simulated_memory.vram_local_usage = simulated_memory.vram_local_budget;
#endif
  std::fill(draft_rows.begin(),draft_rows.end(),-1);
  ready_ = true;
  return true;
}
void DFlashDraft::inject(Engine&,int p,int n,int feature_row) {
  CHECK(feature_row == 0 || (feature_row > 0 && feature_row % 16 == 0 &&
                             n > 0 && n <= 16 && feature_row + n <= 256));
  if (interrupt_tail && feature_row) throw std::runtime_error("interrupted second injection");
  injections.push_back({p,n,feature_row});
  for (int i=p; i<p+n; ++i) draft_rows[i % WINP] = i;
}
bool DFlashDraft::fast_head(Engine&) const { return false; }
const selector::SelectorBatch* DFlashDraft::propose_selector(Engine&, int, int) { return nullptr; }
void DFlashDraft::propose_async(Engine& e, int a, int p) {
  int scratch[15];
  propose(e, a, p, scratch);
}
void DFlashDraft::propose(Engine&,int,int p,int ids[15]) {
  for (int i=std::max(0,p-WIN); i<p; ++i) CHECK(draft_rows[i % WINP] == i);
  ++draft_proposals;
  for (int i=p; i<p+16; ++i) draft_rows[i % WINP] = -2;
  for (int i=0;i<15;++i) ids[i] = sequential_proposal ? i+2 : 2;
  if (decline_proposal) ids[0] = STOP_EOS;
}
void DFlashDraft::save_kv_to_host(std::vector<std::vector<uint16_t>>& k,
                                    std::vector<std::vector<uint16_t>>& v) const {
  k.resize(5); v.resize(5);
  for (int j=0; j<5; ++j)
    for (auto* a : {&k[j],&v[j]}) a->resize(WINP * 1024);
  for (size_t i=0;i<draft_rows.size();++i) {
    k[0][i] = uint16_t(draft_rows[i]);
    v[0][i] = uint16_t(uint32_t(draft_rows[i]) >> 16);
  }
}
void DFlashDraft::restore_kv_from_host(const std::vector<std::vector<uint16_t>>& k,
                                        const std::vector<std::vector<uint16_t>>& v) {
  for (size_t i=0;i<draft_rows.size();++i)
    draft_rows[i] = int(k.at(0).at(i) | (uint32_t(v.at(0).at(i)) << 16));
}
}

using namespace rdna4;
using IDs = std::vector<int>;
struct Fixture {
  std::vector<uint16_t> embedding = std::vector<uint16_t>(8*H);
  std::vector<float> rows = std::vector<float>(256*H);
  std::vector<_Float16> half_scratch = std::vector<_Float16>(2*H);
  VerifyPosition pos[2]{};
  int picks[32]{};
  std::vector<uint8_t> full, slide;
  Engine e;
  Fixture(bool draft = false) {
    wide_replay = {};
    target_rows.fill(0);
    replay_clock = {};
    simulated_memory = {};
#ifdef RDNA4_BATCH_REPLAY
    memory_script = {};
    fail_next_launch = false;
#endif
    draft_proposals = 0;
    injections.clear();
    sequential_proposal = false;
    decline_proposal = interrupt_tail = false;
    e.cfg_.use_graphs = e.cfg_.use_spec = false;
    e.cfg_.context_cache_mib = 0;
    e.kv_.max_pages = e.cfg_.max_ctx / PAGE_TOKENS;
    e.kv_.cap_pages = 64;
    e.h_pick_ids_ = picks;
    std::fill_n(picks,32,1);
    e.weights_.embed.is_bf16 = true;
    e.weights_.embed.bf16 = embedding.data();
    e.d_x_ = rows.data();
    // The host computes the second projection's offsets even with no launches.
    e.d_z_ = rows.data();
    e.d_zh_ = half_scratch.data();
    for (int i=0; i<2; ++i) {
      e.h_pos_[i] = reinterpret_cast<int*>(&pos[i]);
      e.h_eraw_[i] = rows.data();
    }
    if (draft) {
      std::fill(draft_rows.begin(),draft_rows.end(),-1);
      e.draft_ = std::make_unique<DFlashDraft>();
      e.draft_->ready_ = true;
    }
  }

  void wide() {
    e.cfg_.use_spec = true;
    e.weights_.is_gguf = true;
    embedding.resize(64 * H);
    e.weights_.embed.bf16 = embedding.data();
    e.weights_.g_head = {nullptr, GGML_TYPE_IQ4_XS, VOCAB, H};
    for (auto& l : e.weights_.layers) {
      l.g_q = l.g_gate = {nullptr, GGML_TYPE_IQ3_XXS, Q_DIM, H};
      l.g_k = l.g_v = {nullptr, GGML_TYPE_Q8_0, KV_DIM, H};
      l.g_o = {nullptr, GGML_TYPE_IQ3_S, H, Q_DIM};
      l.g_mlp_gate = l.g_mlp_up = {nullptr, GGML_TYPE_IQ2_S, INTER, H};
      l.g_mlp_down = {nullptr, GGML_TYPE_IQ3_XXS, H, INTER};
    }
    half_scratch.resize(256 * INTER);
    e.d_zh_ = half_scratch.data();
    e.d_part_ = e.d_qbuf_ = e.d_gatebuf_ = rows.data();
    e.d_pos_ = reinterpret_cast<int*>(&pos[0]);
    CHECK(e.can_verify32());
  }

  // Give transfer_full_prefix and the sliding-ring helpers real CPU buffers.
  // The simulated kernels leave this known bit pattern in every plane.
  void disk(const std::filesystem::path& dir, int ram_mib, uint8_t pattern, int tokens = 1024) {
    auto model = (dir / "fixture.gguf").string();
    if (!std::filesystem::exists(model)) std::ofstream(model) << "GGUF fixture";
    e.cfg_.context_cache_mib = ram_mib;
    e.disk_cache_ = DiskKVCache::open(dir.string(), 768, {model, {}, e.draft_ ? model : ""});
    CHECK(e.disk_cache_);
    buffers(pattern, tokens);
  }
  void buffers(uint8_t pattern, int tokens) {
    full.assign((tokens / PAGE_TOKENS) * KVPool::bytes_per_page_all(), pattern);
    auto* p = full.data();
    for (int i=0; i<FULL_LAYERS; ++i) {
      e.kv_.full_k[i] = reinterpret_cast<int8_t*>(p); p += tokens * KV_DIM;
      e.kv_.full_v[i] = reinterpret_cast<int8_t*>(p); p += tokens * KV_DIM;
      e.kv_.full_ks[i] = reinterpret_cast<_Float16*>(p); p += tokens * KVH * 2;
      e.kv_.full_vs[i] = reinterpret_cast<_Float16*>(p); p += tokens * KVH * 2;
    }
    CHECK(p == full.data() + full.size());
    slide.assign(4 * disk_kv::slide_words, pattern + 1);
    e.kv_.slide_k_slab = reinterpret_cast<_Float16*>(slide.data());
    e.kv_.slide_v_slab = e.kv_.slide_k_slab + disk_kv::slide_words;
  }

  GenResult run(IDs ids, bool external=false, int count=1,
                decltype(GenRequest::on_prefill) progress={}, std::function<bool(int)> emit={}) {
    GenRequest req;
    req.external = external;
    req.prompt_ids = std::move(ids);
    req.max_new = count;
    req.on_prefill = std::move(progress);
    req.on_token = std::move(emit);
    auto gen = e.generate(req);
    CHECK(e.resident_ids_.size() == size_t(e.pos_));
    CHECK(e.pos_ <= PAGE_TOKENS * e.kv_.cap_pages);
    if (gen.out_ids.empty()) return gen;
    IDs committed = req.prompt_ids;
    committed.insert(committed.end(),gen.out_ids.begin(),gen.out_ids.end()-1);
    CHECK(e.resident_ids_ == committed);
    if (e.draft_) {
      const int first = std::max({0, e.pos_-WIN, e.draft_writes_.end - WINP});
      for (int i=first;i<e.pos_;++i) CHECK(draft_rows[i%WINP] == i);
    }
    return gen;
  }
};

struct CacheDir {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
      ("prefix-replay-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64()));
  CacheDir() { CHECK(std::filesystem::create_directory(path)); }
  ~CacheDir() { std::error_code ec; std::filesystem::remove_all(path,ec); }
  int tips() const {
    int n = 0;
    for (const auto& e : std::filesystem::directory_iterator(path / "tips"))
      n += e.path().extension() == ".kvt";
    return n;
  }
};

int run_cases() {
  int passed=0, failed=0;
  // Keep fixture stack frames separate under -O2 (Windows 1 MiB stack).
  auto test = [&](const char* name, std::function<void()> body) {
    try { body(); ++passed; }
    catch (const std::exception& e) { ++failed; std::fprintf(stderr,"FAIL %s: %s\n",name,e.what()); }
  };
  auto copy_prompt = [](int p, int span) {
    IDs prompt(p, 60);
    for (int i = 0; i < 31; ++i) prompt[100+i] = prompt[p-31+i] = 260+i;
    for (int i = 1; i <= span; ++i) prompt[130+i] = i;
    return prompt;
  };
  for (int miss : {5, -1}) test("sampled verify32 lazy halves and absolute fallback", [=] {
    Fixture f(true);
    f.wide();
    topk::Batch compact{};
    float sums[64]{};
    std::vector<float> logits(32 * VOCAB);
    f.e.h_top128_ = &compact;
    f.e.h_exp_parts_ = sums;
    f.e.d_logits_batch_ = wide_replay.logits = logits.data();
    wide_replay.mismatch = miss;
    GenRequest req;
    req.prompt_ids = copy_prompt(4088, 32);
    req.max_new = 33;
    req.sampler.temp = 0.7;
    req.sampler.top_p = 0.95;
    req.sampler.has_seed = true;
    int emitted = 0;
    req.on_token = [&](int id) {
      ++emitted;
      if (emitted == 1) injections.clear();
      if (emitted <= 17) CHECK(wide_replay.halves <= 1);
      return id != 40;
    };
    auto gen = f.e.generate(req);
    const int count = miss < 0 ? 32 : miss+1;
    CHECK(gen.out_ids.size() == size_t(1+count));
    for (int i = 0; i <= count; ++i) CHECK(gen.out_ids[i] == (i == count && miss >= 0 ? 40 : i+1));
    CHECK(wide_replay.halves == (miss < 0 ? 2 : 1) && wide_replay.sums == wide_replay.halves);
    CHECK(wide_replay.fallback == (miss < 0 ? IDs{15,16,31} : IDs{}));
    CHECK(f.e.target_writes_.end == 4088+32 && f.e.draft_writes_.end == 4088+count);
    CHECK(f.e.pos_ == 4088+count && f.e.resident_ids_.back() == count);
    CHECK(injections.size() == size_t((count+15)/16));
  });
  struct CopySetting {
    char* old = nullptr;
    CopySetting() { _dupenv_s(&old, nullptr, "TJ_COPY_VERIFY"); }
    ~CopySetting() { _putenv_s("TJ_COPY_VERIFY", old ? old : ""); std::free(old); }
  };
  auto replay_copy = [=](int active, int miss, int cancel, bool disabled = false) {
    CopySetting saved;
    CHECK(_putenv_s("TJ_COPY_VERIFY", disabled ? "0" : "1") == 0);
    Fixture f(true);
    f.wide();
    f.embedding.resize(320 * H);
    f.e.weights_.embed.bf16 = f.embedding.data();
    const bool snapshot = active == 256 && (miss == 65 || (miss < 0 && !cancel));
    const int p = snapshot ? 4088 : 2*WINP-8;
    if (snapshot) f.e.cfg_.context_cache_mib = 384;
    IDs prompt = copy_prompt(p, active);
    const int width = disabled ? 32 : active <= 64 ? 64 : active <= 128 ? 128 : 256;
    const int n = cancel ? cancel : miss >= 0 ? miss+1 : active;
    int emitted = 0;
    auto gen = f.run(prompt, snapshot, active+1, {}, [&](int id) {
      if (++emitted == 1) {
        injections.clear();
        wide_replay.copy = true;
        wide_replay.mismatch = miss;
        wide_replay.residual = f.e.d_x_;
      }
      if (emitted > n+1) {
        // A real mismatch returned to the next round without a callback stop.
        CHECK(miss >= 0 && f.e.pos_ == p+n);
        return false;
      }
      CHECK(id == (miss >= 0 && emitted == n+1 ? 300 : emitted));
      return !cancel || emitted < cancel+1;
    });
    CHECK(emitted == 1+n+(miss >= 0) && gen.out_ids.size() == size_t(emitted));
    CHECK(wide_replay.heads == (n+31)/32);
    CHECK(f.e.target_writes_.end == p+width && f.e.target_writes_.retains(p,WIN,WINP));
    CHECK(f.e.pos_ == p+n+(miss >= 0));
    CHECK(injections.size() == size_t((n+15)/16 + (miss >= 0)));
    for (int off = 0; off < n; off += 16)
      CHECK((injections[off/16] == std::array<int,3>{p+off,std::min(16,n-off),off}));
    if (miss < 0) CHECK(f.e.draft_writes_.end == p+n && gen.spec_accepted == n-1);
    for (int i = p-WIN; i < p+width; ++i) CHECK(target_rows[i%WINP] == i+1);
    if (snapshot) {
      CHECK(f.e.ckpt_.aligned_pos == 4096 && !f.e.ckpt_.draft_k.empty());
      CHECK(f.e.ckpt_.prefix_ids.back() == 8);
    }
    if (width == 256) {
      CHECK(!f.e.target_writes_.retains(p-1, WIN, WINP));
      CHECK(target_rows[(p-1-WIN)%WINP] != p-WIN);
    }
    wide_replay = {};
    prompt.push_back(59);
    CHECK(f.run(prompt).cached_tokens == p);
  };
  for (int active : {49,64,97,128,193,256})
    test("CopyVerify padded or full hit", [=] { replay_copy(active,-1,0); });
  for (int row : {0,1,17,31,32,63,65,127,223})
    test("CopyVerify early mismatch and rewind", [=] { replay_copy(256,row,0); });
  for (int count : {1,32,33,81,255})
    test("CopyVerify clean callback cancellation", [=] { replay_copy(256,-1,count); });
  test("TJ_COPY_VERIFY=0 keeps verify32", [=] { replay_copy(256,-1,32,true); });
  test("verify32 commits, DFlash tail, checkpoint and rewind", [] {
    for (int c = 1; c <= 32; ++c) {
      Fixture f(true);
      f.wide();
      const bool snapshot = c == 24 || c == 25 || c == 32;
      const int p = snapshot || c == 1 ? 4088 : WINP-8; // page crossing or draft ring wrap
      if (snapshot) f.e.cfg_.context_cache_mib = 384;
      IDs prompt(p, 60);
      // The last 11 prompt IDs + anchor match a unique earlier 12-token suffix.
      for (int i=0; i<11; ++i) prompt[100+i] = prompt[p-11+i] = 40+i;
      for (int i=1; i<=32; ++i) prompt[110+i] = i;
      int emitted = 0;
      auto gen = f.run(prompt, snapshot, 33, {}, [&](int id) {
        CHECK(id == ++emitted);
        if (emitted == 1) {
          injections.clear();
          for (int i=0;i<32;++i) f.picks[i] = i+2;
        }
        return emitted < c+1;
      });
      CHECK(gen.out_ids.size() == size_t(c+1) && gen.spec_accepted == c-1);
      CHECK(f.e.pos_ == p+c && f.e.target_writes_.end == p+32 && f.e.draft_writes_.end == p+c);
      CHECK(!draft_proposals && injections.size() == size_t(1 + (c>16)));
      CHECK((injections[0] == std::array<int,3>{p,std::min(16,c),0}));
      if (c>16) CHECK((injections[1] == std::array<int,3>{p+16,c-16,16}));
      for (int j=p;j<p+32;++j) CHECK(target_rows[j % WINP] == j+1);
      if (snapshot) {
        CHECK(f.e.ckpt_.aligned_pos == 4096 && f.e.ckpt_.prefix_ids.size() == 4096);
        CHECK(!f.e.ckpt_.draft_k.empty());
      }
      CHECK(f.e.target_writes_.retains(p,WIN,WINP));
      if (c == 1) {
        // At 3840 a committed-only mark would wrongly accept the rewind.
        CHECK(RingWrites{p+c}.retains(3840,WIN,WINP));
        CHECK(!f.e.target_writes_.retains(3840,WIN,WINP));
        CHECK(target_rows[(3840-WIN) % WINP] != 3840-WIN+1);
      }
      CHECK(f.e.draft_writes_.retains(p,WIN,WINP));
      prompt.push_back(59);
      const auto rewind = f.run(prompt);
      CHECK(rewind.cached_tokens == p);
    }
  });
  test("stripping 120 prompt tokens keeps DFlash ready on the first step", [] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = 384;
    IDs prompt(5000,3);
    f.run(prompt,true);
    prompt.resize(5000-120);
    prompt.push_back(4);
    CHECK(f.e.draft_writes_.retains(4880,WIN,WINP));
    f.e.cfg_.use_spec = true;
    std::fill_n(f.picks,16,2);
    auto gen = f.run(prompt,true,3);
    CHECK(gen.cached_tokens == 4880 && draft_proposals == 1 && gen.spec_accepted == 1);
  });
  test("wide decode checkpoint restores DFlash on the first step after a deep edit", [] {
    Fixture f(true);
    f.wide();
    f.e.cfg_.context_cache_mib = 384;
    sequential_proposal = true;
    IDs prompt(4088,60);
    for (int i=2;i<=32;++i) prompt[100+i] = i;
    int emitted = 0;
    auto gen = f.run(prompt,true,33,{},[&](int id) {
      CHECK(id == ++emitted);
      if (emitted == 1) for (int i=0;i<32;++i) f.picks[i] = i+2;
      return true;
    });
    CHECK(gen.spec_accepted == 31 && f.e.draft_writes_.end == 4096+24);
    CHECK(f.e.ckpt_.aligned_pos == 4096 && !f.e.ckpt_.draft_k.empty());
    auto branch = f.e.ckpt_.prefix_ids;
    branch.push_back(59);
    // Cross the next page in decode, moving the first snapshot to the
    // replay anchor and overwriting rows needed by the edited prefix.
    prompt = f.e.resident_ids_;
    prompt.resize(4344,58);
    sequential_proposal = false;
    std::fill_n(f.picks,32,2);
    f.run(prompt,true,17);
    CHECK(f.e.pos_ == 4360 && f.e.replay_anchor_.aligned_pos == 4096);
    CHECK(!f.e.draft_writes_.retains(4096,WIN,WINP));
    const int before = draft_proposals;
    gen = f.run(branch,true,3);
    CHECK(gen.cached_tokens == 4096 && draft_proposals == before+1 && gen.spec_accepted == 1);
    CHECK(f.e.draft_writes_.end == 4096 + (WINP-WIN));
  });
  test("declined DFlash still overwrites rewind slots", [] {
    Fixture f(true);
    f.e.cfg_.use_spec = true;
    decline_proposal = true;
    IDs prompt(4088, 3);
    int emitted = 0;
    f.run(prompt, false, 32, {}, [&](int) { return ++emitted < 2; });
    CHECK(draft_proposals == 1 && f.e.target_writes_.end == 4089 && f.e.draft_writes_.end == 4104);
    CHECK(draft_rows[4089 % WINP] == -2);
    prompt[3847] = 4; // Only the proposal has overwritten the required window.
    CHECK(f.run(prompt).cached_tokens == 0);
  });
  test("second injection failure invalidates partial commit", [] {
    Fixture f(true);
    f.wide();
    f.e.cfg_.context_cache_mib = 384;
    sequential_proposal = interrupt_tail = true;
    IDs prompt(4088,60);
    for (int i=2;i<=32;++i) prompt[100+i] = i;
    bool caught = false;
    try {
      f.run(prompt,true,33,{},[&](int) {
        for (int i=0;i<32;++i) f.picks[i] = i+2;
        return true;
      });
    } catch (const std::runtime_error& ex) {
      caught = std::string_view(ex.what()) == "interrupted second injection";
    }
    CHECK(caught && (injections.back() == std::array<int,3>{4088,16,0}));
    CHECK(!f.e.pos_ && f.e.resident_ids_.empty() && !f.e.ckpt_.aligned_pos && !f.e.replay_anchor_.aligned_pos);
    CHECK(!f.e.target_writes_.end && !f.e.draft_writes_.end);
    CHECK(f.run(prompt).cached_tokens == 0);
  });
  test("DFlash plus SAM commits 32 once", [] {
    Fixture f(true);
    f.wide();
    sequential_proposal = true;
    IDs prompt(257,60);
    for (int i=2;i<=32;++i) prompt[100+i] = i;
    int emitted = 0;
    auto gen = f.run(prompt,false,33,{},[&](int id) {
      CHECK(id == ++emitted);
      if (emitted == 1) for (int i=0;i<32;++i) f.picks[i] = i+2;
      return true;
    });
    CHECK(draft_proposals == 1 && gen.spec_accepted == 31 && f.e.pos_ == 289);
    CHECK(f.e.target_writes_.end == 289 && f.e.draft_writes_.end == 289);
  });
  test("speculation rounds and verify32 opportunities", [] {
    Fixture f;
    f.e.set_use_spec(true);
    Engine::GenStats stats;
    // The pending 1 completes the unique suffix 4,5,1. The earlier
    // occurrence continues through the final 4,5 in the prompt.
    IDs prompt{4,5,1};
    prompt.insert(prompt.end(),16,1);
    prompt.insert(prompt.end(),{4,5});
    CHECK(f.e.generate_greedy(prompt,17,&stats) == IDs(17,1));
    auto s = rdna4::last_speculation_stats();
    CHECK(stats.spec_rounds == 1 && stats.spec_accepted == 15);
    CHECK(s.rounds == 1 && s.local_16 == 1 && s.accepted_15 == 1 && s.local_16_hits == 1);
    f.e.generate_greedy(prompt,5,&stats);
    s = rdna4::last_speculation_stats();
    CHECK(stats.spec_rounds == 1 && s.local_16 == 1 && !s.accepted_15 && !s.local_16_hits);
    f.e.generate_greedy({},1,&stats);
    CHECK(!stats.spec_rounds && !rdna4::last_speculation_stats().local_16);
  });
  test("DFlash ceiling without a local continuation", [] {
    Fixture f(true);
    f.e.set_use_spec(true);
    std::fill_n(f.picks,16,2);
    Engine::GenStats stats;
    CHECK(f.e.generate_greedy(IDs(32,3),17,&stats) == IDs(17,2));
    const auto s = rdna4::last_speculation_stats();
    CHECK(stats.spec_rounds == 1 && stats.spec_accepted == 15);
    CHECK(s.accepted_15 == 1 && !s.local_16 && !s.local_16_hits);
  });
  for (bool draft : {false,true}) {
    test("hot decode growth, RAM eviction and disk restart", [=] {
      CacheDir dir;
      IDs chat(1024,3);
      {
        Fixture f(draft);
        f.disk(dir.path, 384, 71, 4096);
        CHECK(f.run(chat,true).cached_tokens == 0);
        for (int end : {2048,3072,4096}) {
          chat.resize(end - 8,4);
          // The last eight inputs complete the page in decode. The ninth
          // output is pending. verify16 also writes eight uncommitted rows.
          if (draft && end == 4096) {
            f.e.cfg_.use_spec = true;
            std::fill_n(f.picks,16,2);
          }
          auto gen = f.run(chat,true,9);
          CHECK(gen.cached_tokens == end - 1024 && f.e.pos_ == end);
          CHECK(f.e.ckpt_.aligned_pos == end && !f.e.ckpt_.replayable);
          CHECK(f.e.ckpt_.prefix_ids == f.e.resident_ids_ && f.e.ckpt_.valid_windows());
          if (f.e.cfg_.use_spec) CHECK(gen.spec_accepted > 0 && f.e.target_writes_.end == end + 8);
          chat = f.e.resident_ids_;
        }
        CHECK(f.run(IDs(32,6),true).cached_tokens == 0);
        CHECK(!f.e.inactive_.empty() && f.e.inactive_.front().aligned_pos == 4096);
        CHECK(f.e.disk_cache_->stats().pages_written == 16 && dir.tips() > 0);
        chat.resize(4096+50,5);
        // Prove the RAM hit without giving it a disk fallback.
        f.e.disk_cache_.reset();
        std::fill(f.full.begin(),f.full.end(),0);
        std::fill(f.slide.begin(),f.slide.end(),0);
        CHECK(f.run(chat,true).cached_tokens == 4096);
        CHECK(std::all_of(f.full.begin(),f.full.end(),[](auto b){return b == 71;}));
        CHECK(std::all_of(f.slide.begin(),f.slide.end(),[](auto b){return b == 72;}));
      }
      Fixture f(draft);
      f.disk(dir.path, 0, 0, 4096);
      int computed = -1;
      auto hit = f.run(chat,true,1,[&](int,int,int cached,int rows,double) {
        CHECK(cached == 4096);
        computed = rows;
        return true;
      });
      CHECK(hit.cached_tokens == 4096 && computed == 50 && !f.e.ckpt_.replayable);
      CHECK(std::all_of(f.full.begin(),f.full.end(),[](auto b){return b == 71;}));
      CHECK(std::all_of(f.slide.begin(),f.slide.end(),[](auto b){return b == 72;}));
      CHECK(f.e.ckpt_.draft_k.empty() == !draft);
    });
    test("decode passes two boundaries before the next hot prefill", [=] {
      Fixture f(draft);
      f.e.cfg_.context_cache_mib = 384;
      uint32_t state = 715;
      auto gen = f.run(IDs(1000,3),true,301,{},[&](int) {
        state = state * 1664525u + 1013904223u;
        f.picks[0] = int(state >> 29);
        return true;
      });
      CHECK(gen.out_ids.size() == 301 && f.e.pos_ == 1300 && f.e.ckpt_.aligned_pos == 1280);
      auto chat = f.e.resident_ids_;
      chat.resize(1350,5);
      CHECK(f.run(chat,true).cached_tokens == 1300 && f.e.ckpt_.aligned_pos == 1280);
      for (int n = 1400; n < 2100; n += 50) {
        chat.resize(n,6);
        CHECK(f.run(chat,true).cached_tokens == n-50);
        CHECK(f.e.ckpt_.aligned_pos == n/PAGE_TOKENS*PAGE_TOKENS);
      }
    });
    test("cold comparison mode retains earlier prefill anchor", [=] {
      CacheDir dir;
      IDs a(1025,3), more = a;
      more.resize(1600,4);
      {
        Fixture f(draft);
        f.e.cfg_.cold_prefix_only = true;
        f.disk(dir.path, 0, 71);
        CHECK(f.run(a,true).cached_tokens == 0);
        CHECK(f.run(more,true).cached_tokens == 1025);
        CHECK(f.e.replay_anchor_.aligned_pos == 1024 && !f.e.ckpt_.replayable);
        CHECK(dir.tips() == 0 && !f.e.disk_cache_->stats().pages_written);
      }
      CHECK(dir.tips() == 1);
      Fixture f(draft);
      f.e.cfg_.cold_prefix_only = true;
      f.disk(dir.path, 0, 0);
      int progress = -1;
      auto hit = f.run(a,true,1,[&](int, int, int cached, int, double) {
        progress = cached;
        return true;
      });
      CHECK(hit.cached_tokens == 1024 && progress == 1024);
      CHECK(std::all_of(f.full.begin(), f.full.end(), [](auto b) { return b == 71; }));
      CHECK(std::all_of(f.slide.begin(), f.slide.end(), [](auto b) { return b == 72; }));
      CHECK(f.e.ckpt_.replayable && f.e.ckpt_.draft_k.empty() == !draft);
      f.e.shutdown();
      CHECK(dir.tips() == 1);
    });
    test("deep edit before wrap", [=] {
      Fixture f(draft);
      IDs a(1900,3);
      f.run(a);
      a[1100] = 4;
      CHECK(f.run(a).cached_tokens == 1100);
      CHECK(f.run(a).cached_tokens == 1899);
      a.resize(1);
      CHECK(f.run(a).cached_tokens == 0);
    });
    for (int extra : {0,1}) test("wrapped physical boundary", [=] {
      Fixture f(draft);
      IDs a(5000,3);
      f.run(a);
      const int slack = WINP-WIN;
      // A rejected verify/proposal can leave 15 more rows than resident_ids_.
      f.e.target_writes_.record(5015);
      if (draft) f.e.draft_writes_.record(5015);
      const int edit = 5015-slack-extra;
      a[edit] = 4;
      CHECK(f.run(a).cached_tokens == (extra ? 0 : edit));
    });
    test("cancel at cache selection", [=] {
      Fixture f(draft);
      IDs a(5000,3);
      f.run(a,true);
      auto cancel=[](int,int,int,int,double) { return false; };
      CHECK(f.run(a,true,1,cancel).out_ids.empty());
      CHECK(f.run(a,true).cached_tokens == 4999);
    });
    test("cancel during partial prefill", [=] {
      Fixture f(draft);
      IDs a(10000,3);
      auto cancel=[](int loaded,int,int,int,double) { return !loaded; };
      CHECK(f.run(a,false,1,cancel).out_ids.empty());
      const int safe = f.e.pos_;
      CHECK(safe > 0 && safe < 10000 && safe % 256 == 0 && f.e.target_writes_.end == safe);
      CHECK(f.e.resident_ids_ == IDs(safe,3));
      if (draft) {
        CHECK(f.e.draft_writes_.end == safe + WINP);
        f.e.cfg_.use_spec = true;
        CHECK(f.run(IDs(safe+WIN-3,3),false,3).cached_tokens == safe);
        CHECK(!draft_proposals && !f.e.draft_writes_.retains(f.e.pos_,WIN,WINP));
        auto next = f.e.resident_ids_;
        next.push_back(4);
        CHECK(f.run(next,false,3).cached_tokens == safe+WIN-1);
        CHECK(draft_proposals && f.e.draft_writes_.retains(f.e.pos_,WIN,WINP));
      } else CHECK(f.run(a).cached_tokens == safe);
    });
    test("Pi Stop 193178 -> 193192 -> 193206", [=] {
      // Exact token counts, including two diverging generation-header IDs.
      // Only sliding rings and token IDs are materialized, no full planes.
      IDs prompt(193206,3);
      auto turn = [&](int n) {
        IDs ids(prompt.begin(),prompt.begin()+n);
        ids[n-2] = ids[n-1] = 4;
        return ids;
      };
      auto physical = [](const Engine& e) {
        for (int i=e.pos_-WIN; i<e.pos_; ++i) {
          const int slot = i % WINP;
          CHECK((target_rows[slot] | (int(target_rows[WINP+slot]) << 16)) == i+1);
        }
      };
      auto replay = [&](bool stop) {
        Fixture f(draft);
        f.e.kv_.cap_pages = 760;
        f.e.cfg_.context_cache_mib = 256;
        f.e.cfg_.use_spec = draft;
        std::fill_n(f.picks,16,2);
        constexpr int base = 173299;
        f.run(IDs(base,3),true);
        const auto* old = f.e.ckpt_.slide_k.data();
        int cached = base;
        if (stop) for (int n : {193178,193192}) {
          auto r = f.run(turn(n),true,9,[](int,int,int,int computed,double) { return computed < 3072; });
          CHECK(r.out_ids.empty() && r.cached_tokens == cached);
          // Progress reports a completed event. The final fence also covers
          // the next 256 rows already queued by this synchronous fixture.
          cached += 3072+256;
          CHECK(f.e.pos_ == cached && f.e.target_writes_.end == cached);
          CHECK(f.e.resident_ids_ == IDs(cached,3) && f.e.ckpt_.slide_k.data() == old);
          CHECK(!draft_proposals && (!draft || f.e.draft_writes_.end == cached+WINP));
          physical(f.e);
        }
        auto r = f.run(turn(193206),true,9);
        CHECK(r.cached_tokens == cached && f.e.pos_ == 193214);
        CHECK(f.e.ckpt_.aligned_pos == 193024 && f.e.ckpt_.valid_windows());
        CHECK(!draft || (draft_proposals && r.spec_accepted && f.e.draft_writes_.retains(f.e.pos_,WIN,WINP)));
        physical(f.e);
        return std::make_tuple(r.out_ids, f.e.resident_ids_, target_rows, draft_rows);
      };
      auto uninterrupted = replay(false);
      CHECK(replay(true) == uninterrupted);
    });
    test("cancel during decode then append", [=] {
      Fixture f(draft);
      int n=0;
      IDs a(5000,3);
      CHECK(f.run(a,false,20,{},[&](int) { return ++n < 5; }).out_ids.size() == 5);
      a.insert(a.end(),5,1);
      a.push_back(5);
      CHECK(f.run(a).cached_tokens == 5004);
    });
    test("cancelled prefill checkpoint survives forced RAM eviction", [=] {
      CacheDir dir;
      Fixture f(draft);
      f.disk(dir.path,256,37,2048);
      IDs a(10000,3);
      CHECK(f.run(a,true,1,[](int n,int,int,int,double){return !n;}).out_ids.empty());
      const int safe = f.e.pos_;
      CHECK(safe == 1280 && f.e.ckpt_.aligned_pos == safe && f.e.ckpt_.draft_k.empty());
      f.run(IDs(8,5),true);
      CHECK(f.e.inactive_.size() == 1 && !dir.tips());
      f.e.evict_for(256ull << 20);
      CHECK(f.e.inactive_.empty() && dir.tips() == 1);
      std::fill(f.full.begin(),f.full.end(),0);
      std::fill(f.slide.begin(),f.slide.end(),0);
      a.resize(safe+1);
      CHECK(f.run(a,true).cached_tokens == safe);
      CHECK(f.full.front() == 37 && f.slide.back() == 38);
      CHECK(!draft || !f.e.draft_writes_.retains(f.e.pos_,WIN,WINP));
    });
    test("10K to 100K growth, compact and shrink", [=] {
      Fixture f(draft);
      IDs a(10000,3);
      f.run(a);
      const auto before=f.e.kv_.generation;
      a.resize(100000,4);
      CHECK(f.run(a).cached_tokens == 10000);
      CHECK(f.e.kv_.generation == before+1 && f.e.kv_.cap_pages == 391);
      CHECK(f.run(IDs(255,6)).cached_tokens == 0);
      CHECK(f.e.kv_.generation == before+2 && f.e.kv_.cap_pages == 64);
    });
    test("older aligned anchor on branch", [=] {
      Fixture f(draft);
      f.e.cfg_.context_cache_mib = 256;
      IDs a(4101,3);
      f.run(a,true);
      a.resize(6000,4);
      CHECK(f.run(a,true).cached_tokens == 4101);
      CHECK(f.e.replay_anchor_.aligned_pos == 4096 && f.e.ckpt_.aligned_pos == 5888);
      a[4500]=6;
      CHECK(f.run(a,true).cached_tokens == 4096);
      a[100]=6;
      CHECK(f.run(a,true).cached_tokens == 0);
    });
    for (int r0_gen : {300, 10}) test("multi-round internal continuations preserve external replay anchor", [=] {
      Fixture f(draft);
      f.e.cfg_.context_cache_mib = 384;
      f.buffers(71, 6144);
      uint32_t state = 715;
      auto next_pick = [&](int) {
        state = state * 1664525u + 1013904223u;
        f.picks[0] = int(state >> 29);
        return true;
      };
      // Warm turn at P0 = 4080 (C0 = 3840). r0_gen=300 crosses 4096 during round=0;
      // r0_gen=10 stays below 4096 until round=1 crosses 4096 and 4352.
      IDs base(4080, 3);
      f.run(base, true, r0_gen, {}, next_pick);
      CHECK(f.e.last_prompt_ == 4080);
      auto r1 = f.e.resident_ids_;
      r1.insert(r1.end(), {4, 5, 6});
      f.run(r1, false, 600, {}, next_pick);
      CHECK(f.e.last_prompt_ == 4080);
      CHECK(f.e.replay_anchor_.aligned_pos == 3840 && f.e.ckpt_.aligned_pos >= 4352);
      // Next external turn strips <self> (diverges right at P0 = 4080, >256 behind pos_).
      auto next = base;
      next.insert(next.end(), 120, 5);
      f.e.cfg_.use_spec = draft;
      std::fill_n(f.picks, 16, 2);
      const int before_props = draft_proposals;
      auto gen = f.run(next, true, 5);
      CHECK(gen.cached_tokens == 3840);
      if (draft) CHECK(draft_proposals > before_props && gen.spec_accepted > 0);
    });
    test("chat switch after multi-round turn archives pre-self anchor", [=] {
      Fixture f(draft);
      f.e.cfg_.context_cache_mib = 512;
      f.buffers(71, 6144);
      uint32_t state = 919;
      auto next_pick = [&](int) {
        state = state * 1664525u + 1013904223u;
        f.picks[0] = int(state >> 29);
        return true;
      };
      IDs base(4080, 3);
      f.run(base, true, 300, {}, next_pick);
      auto r1 = f.e.resident_ids_;
      r1.insert(r1.end(), {4, 5, 6});
      f.run(r1, false, 600, {}, next_pick);
      CHECK(f.e.last_prompt_ == 4080 && f.e.replay_anchor_.aligned_pos == 3840);
      // Switch to an unrelated chat, forcing archive_prefix() to save both tip and anchor.
      CHECK(f.run(IDs(32, 6), true).cached_tokens == 0);
      // Return with <self> stripped at 4080: must recover 3840 from inactive_, never 0.
      auto next = base;
      next.insert(next.end(), 120, 5);
      CHECK(f.run(next, true).cached_tokens == 3840);
    });
  }
  for (int count : {5,13}) test("speculative writes straddle 4096", [=] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = 384;
    f.e.cfg_.use_spec = true;
    std::fill_n(f.picks,16,2);
    auto gen = f.run(IDs(4088,3),true,count);
    CHECK(gen.spec_accepted > 0 && f.e.target_writes_.end == 4104 && f.e.draft_writes_.end == 4104);
    const int boundary = count == 5 ? 3840 : 4096;
    const auto& s = f.e.ckpt_;
    CHECK(s.aligned_pos == boundary && int(s.prefix_ids.size()) == boundary);
    for (int i=boundary-WIN; i<boundary; ++i) {
      CHECK(s.slide_k.at(i%WINP) == i+1 && s.slide_v.at(i%WINP) == i+1);
      CHECK(s.draft_k.at(0).at(i%WINP) == i);
    }
    auto next = f.e.resident_ids_;
    next.resize(4150,5);
    f.run(IDs(32,6),true);
    CHECK(f.run(next,true).cached_tokens == boundary);
    for (int i=4150-WIN; i<4150; ++i) CHECK(target_rows[i%WINP] == i+1);
  });
  test("shutdown persists a live hot prefix without a chat switch", [] {
    CacheDir dir;
    IDs a(1025,3);
    {
      Fixture f;
      f.disk(dir.path, 384, 81, 1536);
      f.run(a,true);
      a.resize(1600,4);
      CHECK(f.run(a,true).cached_tokens == 1025 && !dir.tips());
      CHECK(f.e.ckpt_.aligned_pos == 1536 && !f.e.ckpt_.replayable);
      f.e.shutdown();
      CHECK(dir.tips() == 1);
    }
    Fixture f;
    f.disk(dir.path, 0, 0, 1536);
    CHECK(f.run(a,true).cached_tokens == 1536 && f.full.back() == 81 && f.slide.back() == 82);
  });
  test("rewind drops a decoded page before rewriting it", [] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = 384;
    GenRequest req;
    req.prompt_ids = IDs(4080,3);
    req.max_new = 37;
    bool rewound = false;
    req.on_rewind = [&](size_t keep) {
      CHECK(keep == 1 && f.e.pos_ == 4080 && f.e.ckpt_.aligned_pos == 3840);
      rewound = true;
    };
    req.on_token = [&](int) { return !rewound; };
    auto gen = f.e.generate(req);
    CHECK(gen.escapes == 1 && rewound && f.e.pos_ == 4081 && f.e.ckpt_.aligned_pos == 3840);
  });
  auto keeps_draft = [](double decode_ms, double sample_ms) {
    Fixture f(true);
    simulated_memory.dxgi_ok = true;
    simulated_memory.vram_local_budget = 4ull << 30;
    GenRequest req;
    req.prompt_ids = {3,4};
    req.max_new = 3; // Prefill emits the first token, then two plain decode1 steps.
    req.sampler.temp = 0.7;
    req.sampler.has_seed = true;
    const IDs allowed{2};
    req.allowed_fn = [&](const IDs&) { return &allowed; };
    int emitted = 0;
    req.on_token = [&](int) {
      if (++emitted < req.max_new) {
        CHECK(f.e.has_draft()); // One slow step must never shed the draft.
        replay_clock.next_sync_ms = decode_ms;
        replay_clock.sample_ms = sample_ms;
      }
      return true;
    };
    const auto gen = f.e.generate(req);
    CHECK(gen.out_ids == IDs(3,2));
    CHECK(gen.decode_ms == 2 * (decode_ms + sample_ms));
    return f.e.has_draft();
  };
  test("plain WDDM watchdog excludes CPU sampling", [&] { CHECK(keeps_draft(28, 25)); });
  test("plain WDDM watchdog allows exactly 52 ms", [&] { CHECK(keeps_draft(52, 1)); });
  test("plain WDDM watchdog sheds after two slow decodes", [&] { CHECK(!keeps_draft(53, 0)); });
  for (int ram : {0,384}) for (bool shed_again : {false,true}) {
    test("target-only snapshot survives a short-chat DFlash reload", [=] {
      CacheDir dir;
      Fixture f(true);
      f.disk(dir.path, ram, 31, 6144);
      f.e.cfg_.draft_path = "fixture-draft";
      IDs chat(1025,3);
      f.run(chat,true);
      f.e.shed_draft();
      chat.resize(4096,4);
      CHECK(f.run(chat,true).cached_tokens == 1025);
      CHECK(!f.e.has_draft() && f.e.ckpt_.aligned_pos == 4096 && f.e.ckpt_.draft_k.empty());
      // Allow the real prepare_kv/maybe_reload_draft path to reload on the short request.
      f.e.draft_reload_after_ms_ = 0;
      simulated_memory.dxgi_ok = true;
      simulated_memory.vram_local_budget = 4ull << 30;
      CHECK(f.run(IDs(32,6),true).cached_tokens == 0 && f.e.has_draft());
      CHECK(f.e.inactive_.empty() == !ram);
      if (ram) f.e.disk_cache_.reset();
      if (shed_again) simulated_memory.vram_local_budget = 0;
      f.e.cfg_.use_spec = true;
      chat.resize(4096+50,5);
      CHECK(f.run(chat,true,5).cached_tokens == 4096);
      CHECK(f.e.has_draft() != shed_again && f.e.pos_ == 4150 && !draft_proposals);
      if (shed_again) return;
      CHECK(!f.e.draft_writes_.retains(4150,WIN,WINP));
      chat = f.e.resident_ids_;
      chat.resize(6143,6);
      CHECK(f.run(chat,true).cached_tokens == 4150 && f.e.ckpt_.draft_k.empty());
      CHECK(!f.e.draft_writes_.retains(6143,WIN,WINP));
      chat.push_back(5);
      CHECK(f.run(chat,true).cached_tokens == 6143);
      CHECK(f.e.draft_writes_.retains(6144,WIN,WINP) && !f.e.ckpt_.draft_k.empty());
      chat.push_back(7);
      std::fill_n(f.picks,16,2);
      CHECK(f.run(chat,true,9).cached_tokens == 6144 && draft_proposals > 0);
    });
  }
  test("Pi compact prefill stops before sampling and reuses the exact post-compact prefix", [] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = 384;
    // Observed HIP token counts. Pi replaces the assistant suffix with a user message.
    IDs history(36871, 3);
    auto warm = f.run(history, true, 1, [](int n,int total,int,int,double) { return n < total; });
    CHECK(warm.out_ids.empty() && f.e.pos_ == 36871);
    history.resize(36869);
    history.resize(36890, 4);
    int computed = -1;
    auto next = f.run(history, true, 1, [&](int,int,int,int rows,double) {
      computed = rows;
      return true;
    });
    CHECK(next.cached_tokens == 36869 && computed == 21);
  });
  test("production lengths and 10-token eviction", [] {
    // This large case exercises selection, shrink and growth with stub device
    // pointers. The 4096 cases above check every byte in real host buffers.
    Fixture f;
    f.e.cfg_.context_cache_mib = 2304;
    IDs a(61441,3);
    f.run(a,true);
    CHECK(f.e.ckpt_.aligned_pos == 61440);
    for (int n : {100000,144640,158976,184500}) {
      const auto before = int(a.size());
      a.resize(n,4);
      CHECK(f.run(a,true).cached_tokens == before);
    }
    CHECK(f.e.ckpt_.aligned_pos == 184320);
    CHECK(f.run(IDs(10,6),true).cached_tokens == 0 && f.e.kv_.cap_pages == 64);
    // The incident reported 61,440 cached plus 123,450 newly computed.
    a.resize(61440+123450,5);
    int computed = -1;
    auto resumed = f.run(a,true,1,[&](int,int,int,int rows,double) {
      computed = rows;
      return true;
    });
    CHECK(resumed.cached_tokens == 184320 && computed == 570);
    std::printf("Production replay: prompt=%d cached=%d computed=%d\n",
                resumed.prompt_tokens, resumed.cached_tokens, computed);
  });
  test("draft reload during a hot continuation keeps target KV", [] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = 384;
    f.e.cfg_.draft_path = "fixture-draft";
    f.e.shed_draft();
    IDs a(4097,3);
    f.run(a,true);
    simulated_memory.dxgi_ok = true;
    simulated_memory.vram_local_budget = 4ull << 30;
    f.e.draft_reload_after_ms_ = 0;
    f.e.cfg_.use_spec = true;
    a.resize(4147,4);
    CHECK(f.run(a,true,5).cached_tokens == 4097 && f.e.has_draft());
    CHECK(f.e.pos_ == 4151 && !draft_proposals && !f.e.draft_writes_.retains(4151,WIN,WINP));
  });
  test("a longer disk hit beats an earlier RAM checkpoint", [] {
    CacheDir dir;
    IDs a(1025,3);
    {
      Fixture f;
      f.disk(dir.path, 0, 54, 4096);
      f.run(a,true);
      a.resize(4097,4);
      CHECK(f.run(a,true).cached_tokens == 1025);
    }
    Fixture f;
    f.disk(dir.path, 384, 11, 4096);
    f.run(IDs(1025,3),true);
    f.run(IDs(32,6),true);
    CHECK(f.e.inactive_.size() == 1 && f.e.inactive_.front().aligned_pos == 1024);
    CHECK(f.run(a,true).cached_tokens == 4096 && f.full.back() == 54 && f.slide.back() == 55);
  });
  test("disk write-back only on RAM eviction and model unload", [] {
    CacheDir dir;
    IDs a(1025,3), b(1025,4), c(1025,5);
    {
      Fixture f;
      f.disk(dir.path, 100, 25);
      f.run(a,true);
      f.run(b,true);
      CHECK(f.e.inactive_.size() == 1 && !dir.tips());
      CHECK(f.run(a,true).cached_tokens == 1024 && !dir.tips()); // RAM hit
      f.run(c,true);
      CHECK(f.e.disk_cache_->stats().pages_written == 4 && dir.tips() == 1);
      CHECK(f.run(b,true).cached_tokens == 1024); // B was evicted.
      CHECK(f.e.disk_cache_->stats().pages_written == 8 && dir.tips() == 2);
      f.e.shutdown();
      CHECK(dir.tips() == 3);
    }
    Fixture f;
    f.disk(dir.path, 100, 0);
    CHECK(f.run(c,true).cached_tokens == 1024);
    CHECK(f.run(a,true).cached_tokens == 1024);
    CHECK(f.run(b,true).cached_tokens == 1024);
  });
  test("disk corrupted page falls through to prefill", [] {
    CacheDir dir;
    IDs a(1025,3);
    {
      Fixture f;
      f.disk(dir.path, 0, 15);
      f.run(a,true);
    }
    Fixture f;
    f.disk(dir.path, 0, 33);
    std::filesystem::resize_file(std::filesystem::directory_iterator(dir.path / "pages")->path(), 80);
    CHECK(f.run(a,true).cached_tokens == 0);
    CHECK(f.full.front() == 33 && f.slide.front() == 34);
  });
  test("raw forward cannot persist stale token identity", [] {
    CacheDir dir;
    Fixture f;
    f.disk(dir.path, 0, 20);
    f.run(IDs(1025,3),true);
    IDs other(PAGE_TOKENS,4);
    f.e.forward_tokens(other.data(),PAGE_TOKENS,0);
    f.e.shutdown();
    CHECK(!dir.tips());
  });
  for (int edit : {4999,5000,5004}) test("disconnect inside speculative batch", [=] {
    Fixture f(true);
    f.e.cfg_.use_spec = true;
    std::fill_n(f.picks,16,2); // agree with every staged proposal
    IDs a(5000,3);
    int n=0;
    auto r=f.run(a,false,32,{},[&](int){return ++n < 5;});
    CHECK(r.spec_accepted == 3 && r.out_ids == IDs(5,2) && f.e.pos_ == 5004);
    CHECK(f.e.target_writes_.end == 5016 && f.e.draft_writes_.end == 5016);
    a.insert(a.end(),5,2);
    a[edit]=4;
    CHECK(f.run(a).cached_tokens == edit);
  });
  test("draft gap retains earlier snapshot", [] {
    Fixture f(true);
    IDs a(4101,3);
    f.run(a,true);
    a.resize(12000,4);
    CHECK(f.run(a,true,1,[](int n,int,int cached,int,double){return n == cached;}).out_ids.empty());
    const int kept = f.e.pos_;
    CHECK(kept > 4101 && f.e.ckpt_.aligned_pos == 4096 && f.e.ckpt_.valid_windows());
    CHECK(f.e.draft_writes_.end == kept+WINP);
    // An edit outside physical slack must still recover the old snapshot.
    a[4101] = 5;
    CHECK(f.run(a,true).cached_tokens == 4096);
  });
  test("interrupted callback invalidates writes", [] {
    Fixture f(true);
    IDs a(5000,3);
    bool caught=false;
    try { f.run(a,true,2,{},[](int)->bool { throw std::runtime_error("broken transport"); }); }
    catch (const std::runtime_error&) { caught=true; }
    CHECK(caught && f.e.pos_ == 0 && !f.e.ckpt_.aligned_pos);
    CHECK(f.run(a).cached_tokens == 0);
  });
  test("published SSE floor", [] {
    Fixture f;
    GenRequest req;
    req.prompt_ids = IDs(2500,3);
    req.max_new = 37;
    req.external = false;
    size_t sent=0, keep=0;
    const IDs tiny_vocab{1,2};
    req.allowed_fn = [&](const IDs&) { return &tiny_vocab; };
    req.on_token = [&](int){ ++sent; return true; };
    req.published_tokens = [&]{ return sent; };
    req.on_rewind = [&](size_t n){keep=n;};
    auto r=f.e.generate(req);
    CHECK(r.escapes == 1 && keep == 36 && r.out_ids.size() == sent && f.e.pos_ == 2536);
  });
  for (int cache_mib : {0, 384}) test("text after image: exact rewind, DFlash and clean text checkpoint", [=] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = cache_mib;
    if (cache_mib) f.buffers(55, 2816);
    IDs text(2620, 3);
    CHECK(f.run(text, true).cached_tokens == 0);
    // Straddle a page boundary after wrapping the sliding ring.
    auto image = std::make_shared<ProjectedImage>();
    image->width = H;
    image->rows = 4;
    image->raw_bytes = {1};
    image->fp32.assign(4 * H, 0.5f);
    GenRequest mixed;
    mixed.external = true;
    mixed.max_new = 1;
    mixed.prompt_ids = text;
    std::fill_n(mixed.prompt_ids.begin() + 2558, 4, kImageRow);
    mixed.image_spans.push_back({2558, 4, 0, image});
    CHECK(f.e.generate(mixed).cached_tokens == 2558);
    CHECK(f.e.ckpt_.image_spans.size() == 1 && f.e.ckpt_.image_spans[0].count == 2);
    auto other = std::make_shared<ProjectedImage>(*image);
    mixed.image_spans[0].image = other;
    CHECK(f.e.generate(mixed).cached_tokens == 2619);
    // Same digest and row layout, different bytes. A stale row would corrupt all later logits.
    auto changed = std::make_shared<ProjectedImage>(*image);
    changed->raw_bytes = {2};
    changed->fp32.assign(4 * H, -0.5f);
    mixed.image_spans[0].image = changed;
    CHECK(f.e.generate(mixed).cached_tokens == 2558);
    f.e.cfg_.use_spec = true;
    std::fill_n(f.picks, 16, 2);
    auto back = f.run(text, true, 3);
    // A saved text checkpoint can restore two more rows than live rewind.
    CHECK(back.cached_tokens == (cache_mib ? 2560 : 2558) && draft_proposals == 1 && back.spec_accepted == 1);
    CHECK(f.e.resident_spans_.empty() && f.e.ckpt_.image_spans.empty());
    CHECK(f.e.ckpt_.aligned_pos == 2560 && !f.e.ckpt_.draft_k.empty());
    CHECK(f.run(text, true).cached_tokens == 2619);
  });
  for (int cache_mib : {0, 384}) for (bool target_only : {false, true})
  test("image restores archived text up to its first row", [=] {
    CacheDir dir;
    Fixture f(true);
    f.disk(dir.path, cache_mib, 47, 1536);
    f.run(IDs(1025, 3), true);
    if (target_only) {
      f.e.ckpt_.draft_k.clear();
      f.e.ckpt_.draft_v.clear();
    }
    f.run(IDs(32, 6), true);
    auto image = std::make_shared<ProjectedImage>();
    image->width = H;
    image->rows = 1;
    image->raw_bytes = {7};
    image->fp32.assign(H, 0.5f);
    GenRequest req;
    req.external = true;
    req.max_new = 1;
    req.prompt_ids.assign(1300, 3);
    req.prompt_ids[1024] = kImageRow;
    req.image_spans.push_back({1024, 1, 0, image});
    CHECK(f.e.generate(req).cached_tokens == 1024);
    CHECK(f.e.ckpt_.image_spans.size() == 1);
    CHECK(f.e.ckpt_.draft_k.empty() == target_only);
    CHECK(f.e.has_draft());
    CHECK(f.e.generate(req).cached_tokens == 1299);
    // Switching to a text-only subagent now archives the mixed snapshot so returning restores past the image.
    f.run(IDs(32, 6), true);
    CHECK(f.e.inactive_.size() == size_t(cache_mib ? 1 : 0));
    // mixed snapshots have replayable=false, so DiskKVCache persists the 1280 tip even with RAM cache.
    CHECK(dir.tips() == (cache_mib ? 1 : 2));
    CHECK(f.e.generate(req).cached_tokens == 1280);
    // A mutated image at 1024 must not hit past 1024; it may fall back to the pre-image 1024 text tip.
    f.run(IDs(32, 6), true);
    auto mutated = std::make_shared<ProjectedImage>(*image);
    mutated->fp32.assign(H, -0.5f);
    req.image_spans[0].image = mutated;
    const int after_mut = f.e.generate(req).cached_tokens;
    CHECK(after_mut == 1024 || (cache_mib && after_mut == 0));
  });
  for (int cache_mib : {0, 384})
  test("mixed chat survives subagent switch via RAM and NVMe KV cache", [=] {
    CacheDir dir;
    Fixture f(true);
    f.disk(dir.path, cache_mib, 55, 3072);
    auto image = std::make_shared<ProjectedImage>();
    image->width = H;
    image->rows = 4;
    image->raw_bytes = {9};
    image->fp32.assign(4 * H, 0.25f);
    GenRequest mixed;
    mixed.external = true;
    mixed.max_new = 1;
    mixed.prompt_ids.assign(2620, 3);
    std::fill_n(mixed.prompt_ids.begin() + 1024, 4, kImageRow);
    mixed.image_spans.push_back({1024, 4, 0, image});
    CHECK(f.e.generate(mixed).cached_tokens == 0);
    f.run(IDs(64, 7), true);
    CHECK(f.e.generate(mixed).cached_tokens == 2560);
    auto changed = std::make_shared<ProjectedImage>(*image);
    changed->fp32[17] = -0.25f;
    mixed.image_spans[0].image = changed;
    f.run(IDs(64, 7), true);
    CHECK(f.e.generate(mixed).cached_tokens == 0);
  });
  for (bool cold : {false, true}) for (bool edit : {false, true})
  test("removing an image beyond ring slack reuses only matching text windows", [=] {
    Fixture f(true);
    f.e.cfg_.context_cache_mib = 384;
    f.buffers(19, 6144);
    IDs text(4096 + 131, 3);
    if (!cold) CHECK(f.run(text, true).cached_tokens == 0);
    auto image = std::make_shared<ProjectedImage>();
    image->width = H;
    image->rows = 1536;
    image->raw_bytes = {7};
    image->fp32.assign(image->rows * H, 0.5f);
    GenRequest mixed;
    mixed.external = true;
    mixed.max_new = 1;
    mixed.prompt_ids.assign(4096 + 107, 3);
    mixed.prompt_ids.insert(mixed.prompt_ids.end(), image->rows, kImageRow);
    mixed.prompt_ids.insert(mixed.prompt_ids.end(), 32, 4);
    mixed.image_spans.push_back({4096 + 107, uint32_t(image->rows), 0, image});
    CHECK(f.e.generate(mixed).cached_tokens == (cold ? 0 : 4096 + 107));
    CHECK(f.e.replay_anchor_.aligned_pos == 4096 && f.e.replay_anchor_.image_spans.empty());
    CHECK(!f.e.replay_anchor_.full && !f.e.replay_anchor_.draft_k.empty());
    CHECK(f.e.generate(mixed).cached_tokens == int(mixed.prompt_ids.size()) - 1);
    // Another mixed turn must not replace the text anchor with a mixed window.
    mixed.prompt_ids.insert(mixed.prompt_ids.end(), 300, 4);
    CHECK(f.e.generate(mixed).cached_tokens == int(mixed.prompt_ids.size()) - 300);
    if (edit) text[4000] = 5;
    f.e.cfg_.use_spec = true;
    std::fill_n(f.picks, 16, 2);
    auto back = f.run(text, true, 3);
    CHECK(back.cached_tokens == (edit ? 0 : 4096));
    CHECK(draft_proposals == 1 && back.spec_accepted == 1);
    CHECK(f.e.resident_spans_.empty() && f.e.ckpt_.image_spans.empty());
    CHECK(!f.e.replay_anchor_.aligned_pos && f.e.inactive_.size() == 1);
    CHECK(f.e.generate(mixed).cached_tokens == 5888);
  });
  test("rejected image preserves hot text and draft", [] {
    Fixture f(true);
    IDs text(2305, 3);
    f.run(text, true);
    GenRequest bad;
    bad.external = true;
    bad.max_new = 1;
    bad.prompt_ids = text;
    bad.prompt_ids[64] = kImageRow;
    auto image = std::make_shared<ProjectedImage>();
    image->width = H;
    image->rows = 1;
    image->fp32.assign(H, 0.0f);
    image->fp32.back() = std::numeric_limits<float>::quiet_NaN();
    bad.image_spans.push_back({64, 1, 0, image});
    bool caught = false;
    try { f.e.generate(bad); } catch (const std::invalid_argument&) { caught = true; }
    CHECK(caught && f.e.resident_ids_ == text && f.e.resident_spans_.empty());
    f.e.cfg_.use_spec = true;
    std::fill_n(f.picks, 16, 2);
    CHECK(f.run(text, true, 3).cached_tokens == 2304 && draft_proposals == 1);
  });
  test("invalid ids before cache writes", [] {
    Fixture f;
    for (int id : {-1,-2,VOCAB}) {
      bool caught=false;
      try { f.run({id}); } catch (const std::invalid_argument&) { caught=true; }
      CHECK(caught && f.e.pos_ == 0);
    }
    CHECK(f.run({}).out_ids.empty());
  });
  std::printf("Prefix replay: %d passed, %d failed\n",passed,failed);
  return failed ? 1 : 0;
}
} // namespace

#if !defined(RDNA4_BATCH_REPLAY) && !defined(RDNA4_KV_REPLAY)
int main() { return run_cases(); }
#endif
