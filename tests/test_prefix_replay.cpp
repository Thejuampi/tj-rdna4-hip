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
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace rdna4 {
double now_ms() { return 1; }
MemStats query_mem_stats() { return {}; }
void print_mem_stats(const char*) {}
}

namespace {
namespace rdna4 { using namespace ::rdna4; }
#include "engine.h"
#include "draft.h"

#define CHECK(c) do { if (!(c)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #c); } while (0)
hipError_t replay_copy(void* dst, const void* src, size_t n) {
  if (dst && src) std::memcpy(dst, src, n);
  return hipSuccess;
}
#define hipFree(...) hipSuccess
#define hipMalloc(...) hipSuccess
#define hipMemcpy(dst,src,n,kind) replay_copy(dst,src,n)
#define hipMemset(...) hipSuccess
#define hipDeviceSynchronize(...) hipSuccess
#define hipDeviceGetDefaultMemPool(...) hipSuccess
#define hipMemPoolTrimTo(...) hipSuccess
#define hipGetErrorString(...) "CPU replay"
#include "weights.cpp"
#define hipStreamBeginCapture(...) hipSuccess
#define hipStreamEndCapture(...) hipSuccess
#define hipGraphInstantiate(...) hipSuccess
#define hipGraphDestroy(...) hipSuccess
#define hipGraphExecDestroy(...) hipSuccess
#define hipGraphLaunch(...) hipSuccess
#define hipMemsetAsync(...) hipSuccess
#define hipMemcpyAsync(...) hipSuccess
#define hipModuleGetFunction(...) hipSuccess
#define hipModuleLaunchKernel(...) hipSuccess
#define hipModuleUnload(...) hipSuccess
#define hipHostMalloc(...) hipErrorOutOfMemory // This fixture only stages greedy picks.
#define hipHostFree(...) hipSuccess
#define hipStreamDestroy(...) hipSuccess
#define hipStreamSynchronize(...) hipSuccess
#define hipEventSynchronize(...) hipSuccess
#define hipEventRecord(...) hipSuccess
#define hipEventQuery(...) hipSuccess
#define hipEventCreateWithFlags(...) hipSuccess
#define hipEventDestroy(...) hipSuccess
#define hipEventElapsedTime(...) hipSuccess
#include "engine.cpp"

// Shadow the draft ring with absolute positions so gaps and stale wraps fail
// independently of the engine's high-water accounting.
std::vector<int> draft_rows(2064, -1);
namespace rdna4 {
DFlashDraft::~DFlashDraft() = default;
bool DFlashDraft::load(Engine&,const std::string&,std::string*) { return false; }
void DFlashDraft::inject(Engine&,int p,int n) {
  for (int i=p; i<p+n; ++i) draft_rows[i % 2064] = i;
}
void DFlashDraft::propose(Engine&,int,int p,int ids[15]) {
  for (int i=p; i<p+16; ++i) draft_rows[i % 2064] = -2;
  std::fill_n(ids,15,2);
}
void DFlashDraft::save_kv_to_host(std::vector<std::vector<uint16_t>>& k,
                                    std::vector<std::vector<uint16_t>>& v) const {
  k.resize(5); v.resize(5);
  for (int j=0; j<5; ++j)
    for (auto* a : {&k[j],&v[j]}) a->resize(2064 * 1024);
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
  int pos[2]{}, picks[16]{};
  std::vector<uint8_t> full, slide;
  Engine e;
  Fixture(bool draft = false) {
    e.cfg_.use_graphs = e.cfg_.use_spec = false;
    e.cfg_.context_cache_mib = 0;
    e.kv_.max_pages = e.cfg_.max_ctx / PAGE_TOKENS;
    e.kv_.cap_pages = 64;
    e.h_pick_ids_ = picks;
    std::fill_n(picks,16,1);
    e.weights_.embed.is_bf16 = true;
    e.weights_.embed.bf16 = embedding.data();
    e.d_x_ = rows.data();
    // The host computes the second projection's offsets even with no launches.
    e.d_z_ = rows.data();
    e.d_zh_ = half_scratch.data();
    for (int i=0; i<2; ++i) {
      e.h_pos_[i] = pos+i;
      e.h_eraw_[i] = rows.data();
    }
    if (draft) {
      std::fill(draft_rows.begin(),draft_rows.end(),-1);
      e.draft_ = std::make_unique<DFlashDraft>();
      e.draft_->ready_ = true;
    }
  }

  // Give transfer_full_prefix and the sliding-ring helpers real CPU buffers.
  // The simulated kernels leave this known bit pattern in every plane.
  void disk(const std::filesystem::path& dir, int ram_mib, uint8_t pattern) {
    auto model = (dir / "fixture.gguf").string();
    if (!std::filesystem::exists(model)) std::ofstream(model) << "GGUF fixture";
    e.cfg_.context_cache_mib = ram_mib;
    e.disk_cache_ = DiskKVCache::open(dir.string(), 768, {model, {}, e.draft_ ? model : ""});
    CHECK(e.disk_cache_);
    full.assign(4 * KVPool::bytes_per_page_all(), pattern);
    auto* p = full.data();
    for (int i=0; i<FULL_LAYERS; ++i) {
      e.kv_.full_k[i] = reinterpret_cast<int8_t*>(p); p += 1024 * KV_DIM;
      e.kv_.full_v[i] = reinterpret_cast<int8_t*>(p); p += 1024 * KV_DIM;
      e.kv_.full_ks[i] = reinterpret_cast<_Float16*>(p); p += 1024 * KVH * 2;
      e.kv_.full_vs[i] = reinterpret_cast<_Float16*>(p); p += 1024 * KVH * 2;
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
      for (int i=std::max(0,e.pos_-WIN);i<e.pos_;++i) CHECK(draft_rows[i%2064] == i);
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
  auto test = [&](const char* name, auto body) {
    try { body(); ++passed; }
    catch (const std::exception& e) { ++failed; std::fprintf(stderr,"FAIL %s: %s\n",name,e.what()); }
  };
  for (bool draft : {false,true}) {
    test("disk shutdown, cold restart and earlier hot anchor", [=] {
      CacheDir dir;
      IDs a(1025,3), more = a;
      more.resize(1600,4);
      {
        Fixture f(draft);
        f.disk(dir.path, 0, 71);
        CHECK(f.run(a,true).cached_tokens == 0);
        CHECK(f.run(more,true).cached_tokens == 1025);
        CHECK(f.e.replay_anchor_.aligned_pos == 1024 && !f.e.ckpt_.replayable);
        CHECK(dir.tips() == 0 && !f.e.disk_cache_->stats().pages_written);
      }
      CHECK(dir.tips() == 1);
      Fixture f(draft);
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
      const int slack = draft ? 16 : WINP-WIN;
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
      CHECK(draft ? safe == 0 : safe > 0 && safe < 10000);
      CHECK(f.run(a).cached_tokens == safe);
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
  }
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
    CHECK(f.run(a).cached_tokens == (edit < 5000 ? 0 : edit));
  });
  test("draft gap retains earlier snapshot", [] {
    Fixture f(true);
    IDs a(4101,3);
    f.run(a,true);
    a.resize(12000,4);
    CHECK(f.run(a,true,1,[](int n,int,int cached,int,double){return n == cached;}).out_ids.empty());
    CHECK(f.e.pos_ == 0 && f.run(a,true).cached_tokens == 4096);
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

int main() { return run_cases(); }
