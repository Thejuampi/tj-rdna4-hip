// Offline GPU qualification only. Build with run_draft_pipeline.ps1.
// HIP events bracket the public API on the engine stream, including any
// stream idle time during blocking readbacks. Wall samples have no event
// instrumentation. Never add injection times to a combined measurement.
#include "draft.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace rdna4;

struct Event {
  hipEvent_t handle{};
  Event() { CK_HIP(hipEventCreate(&handle)); }
  ~Event() { (void)hipEventDestroy(handle); }
};

double median(std::vector<double>& samples) {
  std::sort(samples.begin(), samples.end());
  return (samples[(samples.size()-1)/2] + samples[samples.size()/2]) * 0.5;
}

void bench(Engine& e, int pos, int repeats) {
  auto& d = *e.draft();
  auto st = e.stream();
  Event start, end;
  // Populate the history and all 256 capture rows outside timing. Tests
  // overwrite the same suffix and never advance or read beyond it.
  e.reset();
  e.prepare_bench_prefix(pos, true);
  std::vector<int> ids(256);
  for (int i = 0; i < 256; ++i) ids[i] = 256 + (i*7919)%100000;
  e.forward_tokens(ids.data(), 256, pos);
  CK_HIP(hipStreamSynchronize(st));

  auto time = [&](const char* op, int width, bool asynchronous, auto fn) {
    auto complete = [&] {
      fn();
      if (asynchronous) CK_HIP(hipStreamSynchronize(st));
    };
    for (int i = 0; i < 3; ++i) complete();
    std::vector<double> gpu(repeats), wall(repeats);
    for (int i = 0; i < repeats; ++i) {
      double before = now_ms();
      complete();
      wall[i] = now_ms()-before;

      CK_HIP(hipEventRecord(start.handle, st));
      fn();
      CK_HIP(hipEventRecord(end.handle, st));
      CK_HIP(hipEventSynchronize(end.handle));
      float elapsed = 0;
      CK_HIP(hipEventElapsedTime(&elapsed, start.handle, end.handle));
      gpu[i] = elapsed;
    }
    std::printf("[PIPELINE] pos=%d T=%d group=%d graphs=%d op=%s n=%d gpu_ms=%.6f wall_ms=%.6f\n",
                pos, width, d.inject_group_, int(e.config().use_graphs), op, repeats, median(gpu), median(wall));
    std::fflush(stdout);
  };

  int picks[15];
  auto greedy = [&](int p) { d.propose(e, 954, p, picks); };
  auto legacy = [&](int p) { greedy(p); (void)e.read_top128(); };
  auto compact = [&](int p) {
    if (!d.propose_tree(e, 954, p, e.h_top128_)) throw std::runtime_error("Compact proposal unsupported");
  };
  // The legacy path allocates the engine's pinned staging on its first call.
  time("propose", 0, false, [&] { greedy(pos); });
  time("propose+read_top128", 0, false, [&] { legacy(pos); });
  time("propose_tree", 0, false, [&] { compact(pos); });
  for (int t : {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,256}) {
    auto inject = [&] { d.inject(e, pos, t); };
    time("inject", t, true, inject);
    time("inject+propose", t, false, [&] { inject(); greedy(pos+t); });
    time("inject+propose+read_top128", t, false, [&] { inject(); legacy(pos+t); });
    time("inject+propose_tree", t, false, [&] { inject(); compact(pos+t); });
  }
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 5) throw std::runtime_error(
        "usage: bench_draft_pipeline MODEL DRAFT HSACO REPEATS [--no-graphs] [--weight-delta PATCH]");
    rdna4::EngineConfig cfg;
    cfg.model_dir = argv[1];
    cfg.draft_path = argv[2];
    cfg.hsaco_path = argv[3];
    int repeats = std::stoi(argv[4]);
    if (repeats < 1 || repeats > 10000) throw std::runtime_error("Invalid repeat count");
    for (int i = 5; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--no-graphs") cfg.use_graphs = false;
      else if (arg == "--weight-delta" && i+1 < argc) cfg.weight_delta_path = argv[++i];
      else throw std::runtime_error("Invalid option " + arg);
    }
    rdna4::Engine e;
    std::string err;
    if (!e.init(cfg, &err)) throw std::runtime_error(err);
    if (!e.draft() || !e.draft()->ready() || cfg.max_t < 256) throw std::runtime_error("Need MAXT=256 draft");
    for (int pos : {256, 2063}) bench(e, pos, repeats);
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[ERROR] %s\n", ex.what());
    return 1;
  }
}
