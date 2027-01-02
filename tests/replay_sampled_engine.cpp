// Exercise the production Engine::generate against CPU-resident graph outputs.
// No HIP runtime is linked. The separate radix test checks the two kernels.
#include "common.h"
#include "server.h"
#include "suffix_draft.h"
#include "npz_reader.h"
#include "weight_delta.h"
#include "gguf_reader.h"
#include "safetensors.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <optional>
#include <condition_variable>
#include <thread>
#include <stdexcept>
#include <unordered_set>

#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)
namespace rdna4 {
double now_ms() { return 0; } // retain gate priors, independent of host load
MemStats query_mem_stats() { return {}; }
void print_mem_stats(const char*) {}
}

namespace {
namespace rdna4 { using namespace ::rdna4; }
#ifndef RDNA4_BATCH_REPLAY
#define RDNA4_NO_BATCH_GPU 1
#endif
#include "engine.h"
#include "draft.h"
using namespace rdna4;
using IDs = std::vector<int>;

struct Replay {
  Engine* engine;
  IDs oracle, inputs;
  int next = 0, proposals = 0, verifies = 0, tiles = 0, rows = 0;
  int compact = 0, full = 0, single = 0, injected = 0;
  int exp_launches = 0, exp_copies = 0;
  double exp_temp = 0;
  int prompt = 16;
  bool forcing_loop = false;
  int recovery_rounds = 0, gathers = 0;
  bool draft_batch = false, tree_graph = false;
  bool weak_draft = false;
  int step(int row) const {
    const auto* v = reinterpret_cast<const VerifyPosition*>(engine->d_pos_);
    return next + (tree_graph ? v->depth[row] : row);
  }
  static int id(int step, int rank) { return (step * 73 + rank) % 251; }
  static float score(int rank) { return 21.f - 0.27f * rank; }

  hipError_t graph(hipGraphExec_t g) {
    Engine& e = *engine;
    tree_graph = g == e.graph_ver16_tree_;
    const bool verify = tree_graph || g == e.graph_ver16_;
    CHECK(verify || g == e.graph_dec1_ || g == e.graph_pre256_);
    const int pos = *e.d_pos_;
    CHECK(pos == e.pos());
    if (g == e.graph_pre256_ && pos + 16 < prompt) return hipSuccess;
    next = g == e.graph_pre256_ ? 0 : pos - prompt + 1;
    verifies += verify;
    for (int r = 0; r < (verify ? 16 : 1); ++r) {
      float* raw = e.d_logits_batch_ + r * VOCAB;
      std::fill_n(raw, VOCAB, -100.f);
      const int logical = verify ? step(r) : next+r;
      for (int j = 0; j < 251; ++j) raw[id(logical, j)] = score(j);
      e.d_pick_ids_[r] = id(logical, 0);
    }
    return hipSuccess;
  }
  hipError_t kernel(std::string_view name, int gx, int gy, int gz, int bx, void** args) {
    if (name == "tree_commit") {
      const auto path = *static_cast<uint64_t*>(args[2]);
      const int n = *static_cast<int*>(args[3]);
      for (int i = 1; i < n; ++i) inputs[i] = inputs[(path >> (4*i)) & 15];
      ++gathers;
      return hipSuccess;
    }
    if (!name.starts_with("sample_top128_") && name != "sample_exp_sum") return hipSuccess;
    CHECK(gy == 16 && gz == 1 && bx == topk::threads);
    auto* base = reinterpret_cast<topk::Entry*>(engine->d_part_);
    if (name == "sample_exp_sum") {
      CHECK(gx == 4 && exp_temp > 0 && ++exp_launches == verifies && rows == compact + 1);
      CHECK(*static_cast<float**>(args[0]) == engine->d_logits_batch_);
      auto* batch = *static_cast<topk::Batch**>(args[1]);
      CHECK(batch == reinterpret_cast<topk::Batch*>(base + topk::partials));
      CHECK(*static_cast<float*>(args[2]) == float(1.0 / exp_temp));
      auto* parts = *static_cast<float**>(args[3]);
      CHECK(parts == reinterpret_cast<float*>(batch + 1));
      // Every row permutes the same 251 scores within the first split.
      const double max_sc = softcap_logit(score(0));
      auto weight = [&](float x) { return std::exp((softcap_logit(x) - max_sc) / exp_temp); };
      const double background = weight(-100.f);
      double first = (VOCAB / 4 - 251) * background;
      for (int j = 0; j < 251; ++j) first += weight(score(j));
      for (int r = 0; r < topk::rows; ++r) {
        parts[4*r] = float(first);
        std::fill_n(parts + 4*r + 1, 3, float((VOCAB / 4) * background));
      }
    } else if (name == "sample_top128_tiles") {
      CHECK(gx == topk::tiles && *static_cast<float**>(args[0]) == engine->d_logits_batch_);
      CHECK(*static_cast<topk::Entry**>(args[1]) == base);
      ++tiles;
      if (engine->cfg_.spec_sample != SpecSample::Reject) CHECK(tiles + full == verifies);
    } else {
      CHECK(name == "sample_top128_rows" && gx == 1 && ++rows == tiles);
      CHECK(*static_cast<topk::Entry**>(args[0]) == base);
      auto* out = *static_cast<topk::Batch**>(args[1]);
      CHECK(out == reinterpret_cast<topk::Batch*>(base + topk::partials));
      for (int r = 0; r < 16; ++r) {
        for (int j = 0; j < 128; ++j) {
          if (draft_batch) {
            const int at = engine->pos() - prompt + r;
            const int target = at < int(oracle.size()) ? oracle[at] : 0;
            // Force the oracle onto a noncontiguous branch in the first row.
            const int rank = r == 1 && j < 2 ? 1-j : j;
            out->row[r].store(j, {j == 0 ? 10.f : j == 1 ? (r == 1 ? 9.9f : 9.f) : -float(j), target+rank});
          } else {
            out->row[r].store(j, {score(j), id(step(r), j)});
          }
        }
        out->row[r].excluded = score(128);
      }
      draft_batch = false;
    }
    return hipSuccess;
  }
  hipError_t copy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    if (kind == hipMemcpyDeviceToHost) {
      if (bytes == sizeof(topk::Batch)) ++compact;
      else if (bytes == topk::rows * 4 * sizeof(float)) {
        CHECK(++exp_copies == exp_launches && compact == rows);
        CHECK(dst == engine->h_exp_parts_);
        CHECK(src == reinterpret_cast<topk::Batch*>(
            reinterpret_cast<topk::Entry*>(engine->d_part_) + topk::partials) + 1);
      }
      else if (bytes == 16 * VOCAB * sizeof(float)) {
        ++full;
        if (prompt > WIN && !forcing_loop) ++recovery_rounds;
      }
      else if (bytes == VOCAB * sizeof(float)) ++single;
      else CHECK(bytes == sizeof(int) || bytes == 16 * sizeof(int));
    }
    std::memcpy(dst, src, bytes);
    return hipSuccess;
  }
} replay{};

// Simulate only the memory and launch interfaces reached by this fixture.
hipError_t cpu_allocate(void** p, size_t bytes) {
  *p = std::calloc(1, bytes);
  CHECK(*p);
  return hipSuccess;
}
#define hipMalloc(p,n) cpu_allocate(p,n)
#define hipHostMalloc(p,n,...) cpu_allocate(p,n)
#define hipFree(p) (std::free(p),hipSuccess)
#define hipHostFree(p) (std::free(p),hipSuccess)
#define hipModuleLaunchKernel(...) replay.kernel(name,gx,gy,gz,bx,args)
#define hipGraphLaunch(g,...) replay.graph(g)
#define hipMemcpyAsync(dst,src,n,kind,...) replay.copy(dst,src,n,kind)
#define hipMemcpy(...) hipSuccess
#define hipMemsetAsync(...) hipSuccess
#define hipEventCreateWithFlags(...) hipSuccess
#define hipEventQuery(...) hipSuccess
#define hipEventRecord(...) hipSuccess
#define hipEventSynchronize(...) hipSuccess
#define hipEventDestroy(...) hipSuccess
#define hipEventElapsedTime(...) hipSuccess
#define hipGraphExecDestroy(...) hipSuccess
#define hipGraphDestroy(...) hipSuccess
#define hipGraphInstantiate(...) hipSuccess
#define hipStreamBeginCapture(...) hipSuccess
#define hipStreamEndCapture(...) hipSuccess
#define hipStreamSynchronize(...) hipSuccess
#define hipStreamDestroy(...) hipSuccess
#define hipModuleUnload(...) hipSuccess
#define hipModuleGetFunction(...) hipSuccess
#define hipDeviceGetDefaultMemPool(...) hipSuccess
#define hipGetErrorString(...) "CPU replay"
#include "engine.cpp"

namespace rdna4 {
struct HostEmbed::Bf16Pool {};
HostEmbed::HostEmbed() = default;
HostEmbed::~HostEmbed() = default;
void HostEmbed::embed_rows(const int* ids, int n, float*) const { replay.inputs.assign(ids, ids + n); }
bool ModelWeights::load(const std::string&, hipModule_t, bool, std::string*) { CHECK(false); }
void ModelWeights::offload(size_t) { CHECK(false); }
void ModelWeights::restore() { CHECK(false); }
void ModelWeights::free_all() {}
void KVPool::init(int, int) { CHECK(false); }
void KVPool::free_all() {}
bool KVPool::ensure_tokens(int n) { CHECK(n <= cap_pages * PAGE_TOKENS); return false; }
int KVPool::grow_target_pages(int) const { return cap_pages; }
bool KVPool::shrink_to(int) { return false; }
void KVPool::save_sliding_to_host(std::vector<uint16_t>&, std::vector<uint16_t>&) const { CHECK(false); }
void KVPool::restore_sliding_from_host(const std::vector<uint16_t>&, const std::vector<uint16_t>&) { CHECK(false); }
DFlashDraft::~DFlashDraft() = default;
bool DFlashDraft::fast_head(Engine&) const { return false; }
const selector::SelectorBatch* DFlashDraft::propose_selector(Engine&, int, int) { CHECK(false); }
bool DFlashDraft::load(Engine&, const std::string&, std::string*) { CHECK(false); }
void DFlashDraft::save_kv_to_host(std::vector<std::vector<uint16_t>>&, std::vector<std::vector<uint16_t>>&) const { CHECK(false); }
void DFlashDraft::restore_kv_from_host(const std::vector<std::vector<uint16_t>>&, const std::vector<std::vector<uint16_t>>&) { CHECK(false); }
void DFlashDraft::inject(Engine& e, int pos, int n, int feature_row) {
  CHECK(feature_row == 0);
  CHECK(pos == e.pos() && pos == replay.injected && n > 0);
  if (pos >= replay.prompt && !replay.forcing_loop && !replay.oracle.empty()) {
    const int at = pos - replay.prompt;
    CHECK(at + n < int(replay.oracle.size()) && n <= int(replay.inputs.size()));
    CHECK(std::equal(replay.inputs.begin(), replay.inputs.begin() + n, replay.oracle.begin() + at));
  }
  replay.injected += n;
}
void DFlashDraft::propose_async(Engine& e, int anchor, int pos) {
  int scratch[15];
  propose(e, anchor, pos, scratch);
}
void DFlashDraft::propose(Engine& e, int anchor, int pos, int* ids) {
  CHECK(e.draft_writes_.retains(pos, WIN, WINP));
  if (replay.forcing_loop) {
    std::fill_n(ids, 15, 7);
    return;
  }
  const int at = pos - replay.prompt;
  CHECK(replay.oracle.at(at) == anchor);
  replay.draft_batch = e.cfg_.spec_sample == SpecSample::Reject && !e.cfg_.draft_path.empty();
  constexpr int matches[] = {5, 15, 0, 3};
  const int n = replay.weak_draft ? 0 : matches[replay.proposals % 4];
  ++replay.proposals;
  for (int r = 0; r < 15; ++r) {
    const int target = at + r + 1 < int(replay.oracle.size()) ? replay.oracle[at+r+1] : 0;
    ids[r] = r == n ? target + 1 : target;
  }
}
} // namespace rdna4

struct Case {
  int k = 64;
  bool penalty = false, greedy = false, cancel = false, stop = false, mixed = false, loop = false;
  int published = 0;
  bool wrapped = false;
  bool unbounded = false;
  bool nucleus = false;
  bool weak_draft = false;
};

void compare(Case test) {
  Engine e;
  e.cfg_.strict_memory = true;
  e.cfg_.max_t = 16;
  e.kv_.cap_pages = 16;
  e.alloc_workspace();
  int graphs[4]{};
  e.graph_dec1_ = reinterpret_cast<hipGraphExec_t>(graphs);
  e.graph_ver16_ = reinterpret_cast<hipGraphExec_t>(graphs+1);
  e.graph_pre256_ = reinterpret_cast<hipGraphExec_t>(graphs+2);
  e.graph_ver16_tree_ = reinterpret_cast<hipGraphExec_t>(graphs+3);
  e.graph_kv_gen_ = e.kv_.generation;
  e.draft_ = std::make_unique<DFlashDraft>();
  e.draft_->ready_ = true;
  GenRequest req;
  req.prompt_ids.assign(test.loop || test.wrapped ? WINP : 16, 255);
  if (test.mixed) {
    auto image = std::make_shared<ProjectedImage>();
    image->width = H;
    image->rows = 1;
    image->fp32.resize(H);
    req.prompt_ids[7] = kImageRow;
    req.image_spans.push_back({7, 1, 0, image});
  }
  req.external = false;
  req.max_new = test.loop ? 90 + test.published : 48;
  req.sampler = {.temp=test.greedy ? 0.0 : 0.7, .top_p=test.unbounded ? 1.0 : 0.95,
                 .min_p=test.unbounded || test.nucleus ? 0.0 : 0.05, .top_k=test.unbounded ? 0 : test.k,
                 .penalty=test.penalty ? 1.21 : 1.0, .frequency=test.penalty ? 0.17 : 0.0,
                 .presence=test.penalty ? 0.29 : 0.0, .seed=101, .has_seed=true};
  const IDs allowed = test.stop ? IDs{STOP_EOT} : IDs{253, 254};
  const IDs repeat{7};
  if (test.cancel || test.stop || test.loop || test.weak_draft) req.allowed_fn = [&](const IDs& ids) -> const IDs* {
    if (replay.forcing_loop) return &repeat;
    if (test.weak_draft) return ids.size() == 6 ? &allowed : nullptr;
    return !test.loop && ids.size() == 3 ? &allowed : nullptr;
  };
  int emitted = 0;
  req.on_token = [&](int) { ++emitted; return !test.cancel || emitted < 4; };
  if (test.published)
    req.published_tokens = [&] { return size_t(std::min(emitted, test.published)); };
  req.on_rewind = [&](size_t keep) {
    CHECK(test.loop && replay.forcing_loop && emitted == 36);
    CHECK(keep == size_t(std::max(1, test.published)));
    CHECK(e.pos() == replay.prompt + int(keep) - 1);
    if (e.cfg_.use_spec && e.cfg_.spec_sample != SpecSample::Off)
      CHECK(e.draft_writes_.retains(e.pos(), WIN, WINP));
    replay.forcing_loop = false;
    replay.injected = e.pos();
    emitted = int(keep);
  };
  auto run = [&](bool use_spec, bool sample, const IDs& expected, bool tree = false, bool weak = false) {
    e.reset();
    e.cfg_.use_spec = use_spec;
    e.weights_.is_gguf = tree;
    e.weights_.g_head.type = GGML_TYPE_IQ4_XS;
    e.weights_.g_head.rows = VOCAB;
    e.weights_.g_head.K = H;
    e.cfg_.draft_path = tree ? "fixture" : "";
    e.cfg_.spec_sample = tree ? SpecSample::Reject : sample ? SpecSample::Wmma : SpecSample::Off;
    emitted = 0;
    replay = {&e, expected, {}};
    replay.weak_draft = weak;
    replay.exp_temp = test.nucleus ? req.sampler.temp : 0.0;
    replay.prompt = int(req.prompt_ids.size());
    replay.forcing_loop = test.loop;
    auto result = e.generate(req);
    CHECK(replay.exp_launches == (test.nucleus ? replay.verifies : 0));
    CHECK(replay.exp_copies == replay.exp_launches);
    CHECK(emitted == (test.cancel || test.stop ? 4 : req.max_new));
    CHECK(result.escapes == int(test.loop));
    CHECK(e.pos() == replay.prompt + emitted - 1 && replay.injected == e.pos());
    CHECK(int(e.resident_ids_.size()) == e.pos());
    CHECK(std::equal(result.out_ids.begin(), result.out_ids.end()-1, e.resident_ids_.begin()+replay.prompt));
    CHECK(e.target_writes_.end >= e.pos() && e.draft_writes_.end >= e.pos());
    return result;
  };
  const auto baseline = run(false, true, {});
  CHECK(!replay.verifies && !replay.proposals && !baseline.spec_accepted);
  CHECK(!baseline.dflash_rounds && !baseline.dflash_accepted);
  if (test.weak_draft) {
    const auto linear = run(true, false, baseline.out_ids, false, true);
    CHECK(linear.out_ids == baseline.out_ids && !linear.greedy_tree_rounds && !replay.compact);
    const auto adaptive = run(true, true, baseline.out_ids, true, true);
    CHECK(adaptive.out_ids == baseline.out_ids && adaptive.out_ids[6] >= 253);
    CHECK(adaptive.greedy_tree_rounds > 0 && adaptive.greedy_tree_rounds == replay.compact);
    CHECK(adaptive.greedy_tree_rounds < adaptive.dflash_rounds && replay.gathers > 0);
    CHECK(!replay.full && adaptive.dflash_accepted > linear.dflash_accepted);
    const auto strong = run(true, true, baseline.out_ids, true);
    CHECK(strong.out_ids == baseline.out_ids && !strong.greedy_tree_rounds && !replay.compact);
    return;
  }
  const auto off = run(true, false, baseline.out_ids);
  CHECK(off.out_ids == baseline.out_ids && !replay.compact && !replay.full);
  CHECK(test.greedy && !test.penalty ? replay.verifies > 0 : !replay.verifies && !replay.proposals);
  const auto on = run(true, true, baseline.out_ids);
  CHECK(on.out_ids == baseline.out_ids && replay.verifies > 0 && on.spec_accepted > 0);
  CHECK(replay.rows == replay.tiles && replay.rows == replay.compact);
  if (test.loop) CHECK(replay.recovery_rounds > 0 && replay.compact > 0);
  else if (test.greedy && !test.penalty) CHECK(!replay.compact && !replay.full && !replay.single);
  else if (test.penalty || test.unbounded) CHECK(replay.full == replay.verifies && !replay.compact);
  else CHECK(replay.compact == replay.verifies && !replay.full);
  if (test.cancel || test.stop) {
    CHECK(on.out_ids[3] >= 253 && replay.single == 2 && on.spec_accepted == 3);
    CHECK(replay.verifies == 1 && e.pos() == replay.prompt + 3);
    CHECK(e.target_writes_.end == replay.prompt + 16 && e.draft_writes_.end == replay.prompt + 16);
  }
  if (!test.loop && !test.greedy && !test.penalty && !test.wrapped) for (bool conditional : {false,true}) {
    e.cfg_.conditional_tree = conditional;
    const auto branched = run(true, true, baseline.out_ids, true);
    CHECK(branched.out_ids == baseline.out_ids);
    CHECK(branched.dflash_rounds == replay.proposals && branched.dflash_rounds > 0);
    CHECK(branched.dflash_accepted > 0 && branched.dflash_accepted <= branched.spec_accepted);
    CHECK(replay.gathers > 0);
    CHECK(replay.compact == replay.proposals + (!test.unbounded ? replay.verifies : 0));
    CHECK(replay.full == 0 && replay.single >= 1);
    if (test.unbounded) CHECK(replay.single == emitted);
    if (test.cancel || test.stop) CHECK(replay.single == 2 && e.pos() == replay.prompt+3);
  }
  if ((test.cancel || test.stop) && test.wrapped) {
    // Cancel again at prefix selection. The three committed inputs can be
    // reused. The earliest safe edit is 256 rows behind the physical write end.
    GenRequest next;
    next.prompt_ids = req.prompt_ids;
    next.prompt_ids.insert(next.prompt_ids.end(), on.out_ids.begin(), on.out_ids.end());
    next.max_new = 1;
    next.external = false;
    next.on_prefill = [](int, int, int, int, double) { return false; };
    CHECK(e.generate(next).cached_tokens == replay.prompt + 3);
    next.prompt_ids[replay.prompt - 1] = 0;
    CHECK(e.generate(next).cached_tokens == replay.prompt - 1);
    next.prompt_ids[replay.prompt + 16 - (WINP - WIN) - 1] = 0;
    CHECK(e.generate(next).cached_tokens == 0);
  }
}
} // namespace

int main() {
  try {
    std::puts("CPU graph replay with synthetic logits and host-only arena storage");
    for (int k : {0, 64, 128, 129}) compare({.k=k});
    compare({.k=0, .nucleus=true});
    compare({.unbounded=true});
    compare({.penalty=true});
    compare({.penalty=true, .greedy=true});
    compare({.penalty=true, .mixed=true});
    compare({.cancel=true});
    compare({.stop=true});
    compare({.greedy=true});
    compare({.greedy=true, .wrapped=true, .weak_draft=true});
    compare({.loop=true});
    compare({.loop=true, .published=7});
    compare({.loop=true, .published=36});
    compare({.cancel=true, .wrapped=true});
    std::puts("PASS Engine::generate CPU replay including adaptive greedy trees, sampled trees, masks, stops, mixed input, published rewind, KV and injection");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
  }
}
