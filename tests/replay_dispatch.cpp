// Compile the real forward and draft bodies against a CPU launch recorder.
// Internal linkage discards unused loader/runtime code. No HIP import library.
#include "common.h"
#include "server.h"
#include "suffix_draft.h"
#include "sampler.h"
#include "npz_reader.h"
#include "weight_delta.h"
#ifndef REPLAY_V090
#include "model_registry.h"
#include "kernels/draft_inject.h"
#endif
#include "gguf_reader.h"
#include "safetensors.h"
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_set>

// The engine destructor can now archive a live prefix before freeing KV.
// This recorder never owns a device or copies a device buffer.
namespace rdna4 { MemStats query_mem_stats() { return {}; } }

namespace {
namespace rdna4 { using namespace ::rdna4; }
#include "engine.h"
#include "draft.h"

#define CHECK(c) do { if (!(c)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #c); } while (0)
struct Launch {
  std::string name;
  int grid, gy, gz, block;
  const void* buffer = nullptr;
  const void* side = nullptr;
  const void* dst = nullptr;
  int rows = 0, k = 0;
  const void* gains = nullptr;
  int layout = -1;
  int rank = 0;
  const void* weight = nullptr;
  bool operator==(const Launch&) const = default;
};
using Trace = std::vector<Launch>;
Trace trace, capture;
bool capturing = false;
int replays = 0;
#ifdef REPLAY_BATCH2
int captures = 0;
bool fail_capture = false;
#endif
#ifndef REPLAY_V090
rdna4::InjectBindings expected_kv{};
int copies = 0, syncs = 0;
hipError_t draft_copy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
  if (kind == hipMemcpyDeviceToHost) {
    Launch l{"D2H", int(bytes), 1, 1, 1};
    l.dst = dst;
    l.buffer = src;
    (capturing ? capture : trace).push_back(l);
  } else ++copies;
  return hipSuccess;
}
#endif

const void* pointer(void* arg) {
  const void* p;
  std::memcpy(&p, arg, sizeof p);
  return p;
}

hipError_t record(const char* name, int gx, int gy, int gz, int bx, void** args) {
  Launch l{name, gx, gy, gz, bx};
#ifdef REPLAY_BATCH2
  if (l.name.starts_with("batch2_qk_write")) {
    bool full = l.name.ends_with("_q8");
    CHECK(gx == 32*34 && bx == 128);
    l.buffer = pointer(args[full ? 7 : 3]);
    l.side = pointer(args[full ? 8 : 5]);
    l.dst = pointer(args[full ? 9 : 8]);
    if (!full) { l.weight = pointer(args[4]); l.gains = pointer(args[6]); }
  }
  if (l.name.find("_attn_ver16_") != std::string::npos) {
    l.weight = pointer(args[l.name.ends_with("_q8") ? 5 : 1]);
    l.gains = pointer(args[2]);
  }
  if (l.name == "tree_commit") {
    auto& c = *static_cast<VerifyCache*>(args[0]);
    l.buffer = c.slide_k; l.side = c.features; l.dst = c.pages[12];
    l.rows = *static_cast<int*>(args[3]); l.k = *static_cast<int*>(args[1]);
    l.rank = int(*static_cast<uint64_t*>(args[2]) & 255);
  }
  if (l.name == "capture_feat") {
    l.dst = pointer(args[1]); l.rows = *static_cast<int*>(args[2]);
  }
  if (l.name == "draft_qkv_finish" || l.name == "draft_att_half") {
    bool finish = l.name == "draft_qkv_finish";
    l.weight = pointer(args[finish ? 5 : 1]); l.gains = pointer(args[finish ? 6 : 2]);
    l.side = pointer(args[finish ? 7 : 4]); l.dst = pointer(args[finish ? 4 : 3]);
  }
  if (l.name == "draft_sum_conv_add" || l.name == "draft_conv_half") {
    l.buffer = pointer(args[0]); l.side = pointer(args[1]); l.dst = pointer(args[3]);
  }
#endif
#ifndef REPLAY_V090
  if (l.name == "f32_to_f16_plain" || l.name.starts_with("sample_top128_")) {
    l.buffer = pointer(args[0]);
    l.dst = pointer(args[1]);
  }
  if (l.name == "rms_norm") {
    l.buffer = pointer(args[0]);
    l.dst = pointer(args[2]);
  }
  if (l.name == "draft_inject_kv16" || l.name == "draft_inject_finish") {
    bool finish = l.name == "draft_inject_finish";
    l.buffer = pointer(args[0]);
    l.dst = pointer(args[2]);
    l.rows = *static_cast<int*>(args[finish ? 4 : 3]);
    const auto& b = *static_cast<const rdna4::InjectBindings*>(args[1]);
    int group = finish ? gx/8 : gz;
    int first = group == 5 && !b.k_norm[0] ? 5 : 0;
    CHECK(group == 5 || group == 10);
    for (int j = 0; j < group; ++j) {
      CHECK(b.weight[j] == expected_kv.weight[first+j]);
      CHECK(b.ring[j] == expected_kv.ring[first+j]);
      if (j < 5) CHECK(b.k_norm[j] == (first ? nullptr : expected_kv.k_norm[j]));
    }
    l.layout = first;
    if (finish) l.side = pointer(args[3]);
  }
  if (l.name.starts_with("ggml_gemm_") || l.name.starts_with("raw_pair_") ||
      l.name.starts_with("ggml_gemv_sk_")) {
    l.buffer = pointer(args[0]);
    l.weight = pointer(args[1]);
  }
  if (l.name.starts_with("raw_input_") || l.name.starts_with("ver16_qk_write"))
    l.dst = pointer(args[2]);
  if (l.name == "ggml_sum_qkvg") l.dst = pointer(args[7]);
  if (l.name == "sum_partials") l.dst = pointer(args[1]);
  if (l.name == "raw_merge_gate" || l.name == "ver16_merge_gate") {
    l.side = pointer(args[6]);
    l.dst = pointer(args[3]);
  }
  if (l.name.starts_with("sig_mul_f16") || l.name == "sigmoid_mul") {
    l.side = pointer(args[1]);
    l.dst = pointer(args[2]);
  }
  if (l.name.starts_with("ggml_gemm_pre64_")) {
    bool fused = l.name.starts_with("ggml_gemm_pre64_direct_silu_") ||
                 l.name.starts_with("ggml_gemm_pre64_direct_sig_");
    if (fused) l.side = pointer(args[2]);
    l.dst = pointer(args[fused ? 3 : 2]);
    l.rows = *static_cast<int*>(args[4]);
    l.k = *static_cast<int*>(args[5]);
  }
  if (l.name.starts_with("ggml_gemm_v16_")) {
    const int rows = *static_cast<int*>(args[4]);
    CHECK(bx == 256 && gx == (rows + 127) / 128 && gy == 1 && gz == *static_cast<int*>(args[6]));
    if (rows == rdna4::VOCAB) CHECK((l.name == "ggml_gemm_v16_full_IQ4_XS" || l.name == "ggml_gemm_v16_sk_Q4_K") && gz == 1);
  }
  if (l.name.starts_with("ggml_gemm_v32_full_")) {
    l.dst = pointer(args[2]);
    l.rows = *static_cast<int*>(args[4]);
    CHECK(*static_cast<int*>(args[3]) == 32 && bx == 256 && gx == (l.rows + 127) / 128);
    CHECK(gy == 1 && gz == *static_cast<int*>(args[6]));
  }
  if (l.name == "ver32_kv_q8_0") {
    CHECK(gx == 4 && gy == 1 && gz == 26 && bx == 256);
    CHECK(pointer(args[4]) == static_cast<const float*>(pointer(args[3])) + 26 * 32 * rdna4::KV_DIM);
  }
  if (l.name.starts_with("lc_attn_ver16_") || l.name.starts_with("tree_attn_ver16_")) {
    l.buffer = pointer(args[0]);
    l.side = pointer(args[l.name.ends_with("_q8") ? 9 : 6]);
    CHECK(gx == 64 && gy == 1 && gz == 1 && bx == 512);
  }
  if (l.name == "ver16_kv_q8_0") {
    CHECK(gx == 4 && gy == 1 && gz == 26 && bx == 256);
    CHECK(pointer(args[4]) == static_cast<const float*>(pointer(args[3])) + 26 * 16 * rdna4::KV_DIM);
  }
#endif
  if (l.name == "weight_delta") {
    l.dst = pointer(args[0]);
    l.buffer = pointer(args[1]);
    l.gains = pointer(args[2]);
    l.rank = *static_cast<int*>(args[3]);
    l.k = *static_cast<int*>(args[4]);
    l.layout = *static_cast<int*>(args[5]);
#ifndef REPLAY_V090
    l.rows = *static_cast<int*>(args[6]);
#endif
  }
  if (l.name.ends_with("_norm_delta") || l.name.ends_with("_norm_split4"))
    l.buffer = pointer(args[1]);
  if (l.name == "draft_gemm_v16_q4_k") l.buffer = pointer(args[2]); // partial destination
  if (l.name == "prefill_wmma_full_q8" || l.name == "prefill_wmma_slide_f16") {
    const bool full = l.name == "prefill_wmma_full_q8";
    l.buffer = pointer(args[full ? 6 : 3]);
    l.gains = pointer(args[full ? 9 : 4]);  // device position
    l.layout = *static_cast<int*>(args[full ? 10 : 5]);
  }
  if (l.name == "attention_merge_gqa") {
    l.buffer = pointer(args[0]);
    l.gains = pointer(args[3]);
    l.layout = *static_cast<int*>(args[5]);
  }
  if (l.name == "draft_qkv16") l.buffer = pointer(args[4]);
  if (l.name == "draft_qkv_finish" || l.name == "draft_pick_blocks" || l.name == "draft_pick_final")
    l.buffer = pointer(args[0]);
  if (l.name == "draft_gate_up16") l.buffer = pointer(args[3]);
  if (l.name == "draft_out16") {
    l.buffer = pointer(args[2]);
    l.layout = int(*static_cast<unsigned*>(args[3]));
  }
  if (l.name == "draft_head_iq4_xs") l.buffer = pointer(args[2]);
  (capturing ? capture : trace).push_back(l);
  return hipSuccess;
}

hipError_t begin_capture() {
  CHECK(!capturing);
#ifdef REPLAY_BATCH2
  if (fail_capture) return hipErrorOutOfMemory;
  ++captures;
#endif
  capture.clear();
  capturing = true;
  return hipSuccess;
}
hipError_t end_capture(hipGraph_t* g) {
  CHECK(capturing);
  capturing = false;
  *g = reinterpret_cast<hipGraph_t>(&capture);
  return hipSuccess;
}
hipError_t instantiate(hipGraphExec_t* exec, hipGraph_t g) {
  *exec = reinterpret_cast<hipGraphExec_t>(new Trace(*reinterpret_cast<Trace*>(g)));
  return hipSuccess;
}
hipError_t replay(hipGraphExec_t exec) {
  ++replays;
  const auto& graph = *reinterpret_cast<const Trace*>(exec);
  trace.insert(trace.end(), graph.begin(), graph.end());
  return hipSuccess;
}

#define hipFree(...) hipSuccess
#define hipMemcpy(...) hipSuccess
#include "weights.cpp"
// Exercise Engine::load_weight_delta including its real SHA-256 checks and
// upload offsets. Only the allocation, copy and module API are host stubs.
std::vector<uint8_t> uploaded;
hipError_t allocate_upload(void** dst, size_t bytes) {
  uploaded.resize(bytes);
  *dst = uploaded.data();
  return hipSuccess;
}
hipError_t copy_upload(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
  CHECK(dst == uploaded.data() && bytes == uploaded.size() && kind == hipMemcpyHostToDevice);
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}
#undef hipMemcpy
#define hipMemcpy(dst, src, bytes, kind) copy_upload(dst, src, bytes, kind)
#define hipMalloc(dst, bytes) allocate_upload(reinterpret_cast<void**>(dst), bytes)
#define hipModuleLoad(...) hipSuccess
// Engine::launch_kernel receives the name before HIP would resolve a handle.
#define hipModuleLaunchKernel(...) record(name, gx, gy, gz, bx, args)
#ifdef REPLAY_BATCH2
hipError_t resolve_symbol() { CHECK(!capturing); return hipSuccess; }
#define hipModuleGetFunction(...) resolve_symbol()
#else
#define hipModuleGetFunction(...) hipSuccess
#endif
#define hipMemsetAsync(...) hipSuccess
#define hipStreamBeginCapture(...) begin_capture()
#define hipStreamEndCapture(st, g) end_capture(g)
#define hipGraphInstantiate(exec, g, ...) instantiate(exec, g)
#define hipGraphLaunch(exec, st) replay(exec)
#define hipGraphExecDestroy(exec) (delete reinterpret_cast<Trace*>(exec), hipSuccess)
#define hipGraphDestroy(...) hipSuccess
#ifdef REPLAY_BATCH2
#define hipMemcpyAsync(dst, src, bytes, kind, st) (std::memcpy(dst, src, bytes), hipSuccess)
#else
#define hipMemcpyAsync(...) hipSuccess
#endif
#define hipStreamSynchronize(...) hipSuccess
#define hipEventSynchronize(...) hipSuccess
#define hipEventElapsedTime(...) hipSuccess
#define hipEventRecord(...) hipSuccess
#define hipEventDestroy(...) hipSuccess
#define hipGetErrorString(...) "CPU recorder"
#define hipHostFree(...) hipSuccess
#define hipModuleUnload(...) hipSuccess
#define hipStreamDestroy(...) hipSuccess
#include "engine.cpp"
#ifndef REPLAY_V090
#undef hipMemcpyAsync
#undef hipStreamSynchronize
#define hipMemcpyAsync(dst, src, bytes, kind, st) draft_copy(dst, src, bytes, kind)
#define hipStreamSynchronize(...) (++syncs, hipSuccess)
#endif
#ifdef REPLAY_BATCH2
#define hipMemset(dst, value, bytes) (std::memset(dst, value, bytes), hipSuccess)
#undef hipMemcpyAsync
#define hipMemcpyAsync(dst, src, bytes, kind, st) (std::memcpy(dst, src, bytes), hipSuccess)
#endif
#include "draft.cpp"
#ifdef REPLAY_BATCH2
#include "batch_gpu.inl"
#endif

using namespace rdna4;
int count(std::string_view prefix) {
  return int(std::count_if(trace.begin(), trace.end(), [&](const Launch& l) { return l.name.starts_with(prefix); }));
}

void bind_model(Engine& e, const GgufFile& model) {
  auto bind = [&](const std::string& key) {
    const auto& t = model.require(key + ".weight");
    return GgufWeight{const_cast<uint8_t*>(t.data), t.type, int(t.dims.at(1)), int(t.dims.at(0))};
  };
  e.weights_.is_gguf = true;
  e.weights_.g_head = bind("output");
  for (int i = 0; i < LAYERS; ++i) {
    auto& l = e.weights_.layers[i];
    auto p = "blk." + std::to_string(i) + ".";
    l.g_q = bind(p+"attn_q"); l.g_k = bind(p+"attn_k"); l.g_v = bind(p+"attn_v");
    l.g_gate = bind(p+"attn_gate"); l.g_o = bind(p+"attn_output");
    l.g_mlp_gate = bind(p+"ffn_gate"); l.g_mlp_up = bind(p+"ffn_up");
    l.g_mlp_down = bind(p+"ffn_down");
  }
}

// Match each launch to the actual serialized slot in execution order, including
// consecutive deltas and a possible patch on the final, non-chained down.
void check_slots(Engine& e, int t) {
  int boundary = 0, applied = 0;
  for (size_t i = 0; i < trace.size(); ++i) {
    const auto& l = trace[i];
    const bool delta = l.name == "weight_delta";
    if (!delta && !l.name.ends_with("_norm_split4")) continue;
    CHECK(boundary < 2*LAYERS);
    int layer = boundary / 2, branch = boundary % 2;
    auto slot = e.delta_->slots[layer][branch];
    CHECK(bool(slot.rank) == delta);
    if (delta) {
      CHECK(i > 0 && trace[i-1].name == "sum_partials" && l.grid == t);
      CHECK(l.gains == e.delta_->data + slot.offset);
#ifndef REPLAY_V090
      CHECK(l.rank == slot.rank && l.rows == H && l.k == (branch ? INTER : Q_DIM));
      CHECK(l.dst == (branch ? e.d_downbuf_ : e.d_obuf_));
#endif
      CHECK(l.layout == (!e.delta_->residual ? 0 : t == 1 ? 1 : 2));
      CHECK(l.buffer == (t == 1 ? (void*)(branch ? e.d_act_ : e.d_gatedbuf_) : (void*)e.d_zh_));
      const auto& next = trace.at(i+1);
      if (boundary == 2*LAYERS-1) CHECK(next.name == "rms_norm_add");
      else {
        CHECK(next.name == (t == 1 ? "raw_norm_delta" : t == 32 ? "ver32_norm_delta" : "ver16_norm_delta"));
        CHECK(next.buffer == (branch ? e.d_downbuf_ : e.d_obuf_));
      }
      ++applied;
    } else {
      CHECK(l.name == (t == 1 ? "raw_norm_split4" : t == 32 ? "ver32_norm_split4" : "ver16_norm_split4"));
      CHECK(l.buffer == e.d_part_);
    }
    ++boundary;
  }
  CHECK(boundary == 2*LAYERS-1 + int(e.delta_->slots.back()[1].rank != 0));
  CHECK(count("weight_delta") == applied);
}

#ifndef REPLAY_V090
void check_raw(const char* variant) {
  CHECK(count("lc_attn_dec1_q8") == FULL_LAYERS && count("lc_attn_dec1_slide") == SLIDE_LAYERS);
  CHECK(count("raw_merge_gate") == LAYERS && count("ggml_sum_silu_f32") == LAYERS);
  CHECK(count("raw_pair_") == 2*LAYERS && count("raw_input_") == LAYERS);
  CHECK(count("ggml_gemv_sk_IQ4_XS") >= 1 && count("raw_pick_") == 2);
  std::map<std::string, int> calls;
  for (const auto& l : trace) {
    if (l.name.starts_with("lc_attn_dec1_")) {
      CHECK(l.grid == (l.name == "lc_attn_dec1_q8" ? 32 : 8));
      CHECK(l.gy == 1 && l.gz == 1 && l.block == 256);
    }
    ++calls[l.name];
  }
  std::printf("%s decode1: %zu launches, %zu symbols\n", variant, trace.size(), calls.size());
  for (const auto& [name, n] : calls)
    std::printf("  %3d %s\n", n, name.c_str());
}

bool e2(uint32_t qt) {
  return qt == GGML_TYPE_IQ3_XXS || qt == GGML_TYPE_IQ3_S || qt == GGML_TYPE_IQ2_S;
}

// Trace each WMMA output through its FP32 slot and, for up, through the
// wave-local transpose into the half8 layout consumed by down. Use the
// logical element index as a unique tag, independent of floating-point math.
void check_pre64_tiles(int rows, int waves) {
  const bool half = rows == INTER;
  const int first = rows / 64 - 8, slices = half ? 2 : 4;
  std::vector<uint8_t> writers(256 * rows);
  std::vector<int> packed(half ? 256 * rows : 0, -1);
  for (int wg = 0; wg < first + 8 * slices; ++wg) {
    const int tail = wg - first;
    const int rb = tail < 0 ? wg : first + tail / slices;
    const int cols = tail < 0 ? 16 / waves : half ? 8 / waves : 1;
    const bool split_rows = tail >= 0 && !half && waves == 8;
    for (int w = 0; w < waves; ++w) {
      const int group = tail < 0 ? cols * w :
                        half ? 8 * (tail & 1) + cols * w : 4 * (tail & 3) + (w & 3);
      for (int m = 0; m < (split_rows ? 2 : 4); ++m)
      for (int b = 0; b < cols; ++b) {
        int tile[256];
        for (int lane = 0; lane < 32; ++lane) {
          const int c = lane & 15, h = lane >> 4;
          const int row = rb * 64 + (split_rows ? 32 * (w >> 2) : 0) + m * 16 + c;
          for (int i = 0; i < 8; ++i) {
            const int tok = 16 * (group + b) + 8 * h + i;
            const int idx = tok * rows + row;
            CHECK(row < rows && tok < 256 && writers.at(idx)++ == 0);
            tile[8 * (16 * (c >> 3) + 8 * h + i) + (c & 7)] = idx;
          }
        }
        if (half) {
          const int dst = ((4 * rb + m) * 16 + group + b) * 256;
          for (int j = 0; j < 256; ++j) {
            CHECK(packed.at(dst + j) == -1);
            packed[dst + j] = tile[j];
          }
        }
      }
    }
  }
  for (int t = 0; t < 256; ++t)
  for (int r = 0; r < rows; ++r) {
    CHECK(writers[t * rows + r] == 1);
    if (half) {
      // Down reads K16-major B, with eight adjacent K values per lane.
      const int lane = (r & 8) * 2 + (t & 15);
      const int vec = (r / 16 * 16 + t / 16) * 32 + lane;
      CHECK(packed[8 * vec + (r & 7)] == t * rows + r);
    }
  }
}

// Compare the actual graph against the GGUF's projection order and check the
// FP32 side operands and packed intermediates on both sides of each fusion.
void prefill_gemm(Engine& e, WeightDeltaFile& patch) {
  for (int waves : {4, 8}) {
    check_pre64_tiles(H, waves);
    check_pre64_tiles(INTER, waves);
  }
  std::puts("PASS T=256 four/eight-wave FP32 coverage and SiLU half8 mapping");
  std::vector<_Float16> packed(256 * INTER);
  std::vector<float> parts(8 * 16 * INTER);
  float slots[4]{};
  e.d_zh_ = packed.data();
  e.d_part_ = parts.data();
  e.d_attnbuf_ = slots; e.d_gatebuf_ = slots+1;
  e.d_m1_ = slots+2; e.d_m2_ = slots+3;
  auto run = [&](int t) {
    trace.clear();
    e.run_forward_body(t, false);
  };
  constexpr auto prefix = "ggml_gemm_pre64_direct_";
  for (int t = 17; t < 256; ++t) {
    run(t);
    CHECK(count(prefix) == 0 && count("ggml_gemm_pre64_") == 8 * LAYERS);
    for (const auto& l : trace)
      if (l.name.starts_with("ggml_gemm_pre64_")) CHECK(l.block == 256);
  }
  for (bool patched : {false, true}) {
    if (patched) {
      e.delta_ = std::make_unique<Engine::DeviceDelta>();
      e.delta_->slots = patch.slots;
      e.delta_->data = patch.payload.data();
      e.delta_->residual = patch.residual;
    }
    run(256);
    CHECK(count("weight_delta") == (patched ? 34 : 0));
    CHECK(count("r3_q8_kv256") == LAYERS);
    Trace direct;
    for (const auto& l : trace) if (l.name.starts_with(prefix)) direct.push_back(l);
    CHECK(direct.size() == 6 * LAYERS);
    int plain = 0, sig = 0, silu = 0;
    size_t n = 0;
    auto check = [&](const GgufWeight& w, const char* op, const void* in,
                     const void* side = nullptr, const void* out = nullptr) {
      const auto& l = direct.at(n++);
      CHECK(l.name == std::string(prefix) + op + ggml_kernel_suffix(w.type));
      CHECK(l.rows == w.rows && l.k == w.K && l.gy == 1 && l.gz == 1);
      CHECK(l.grid == (w.rows == H ? 128 : w.rows == INTER ? 320 : w.rows / 64));
      CHECK(l.buffer == in && l.side == side);
      if (side) CHECK(l.dst == out);
      bool small = e2(w.type);
      CHECK(l.block == (small ? 128 : 256));
      return int(small);
    };
    for (const auto& l : e.weights_.layers) {
      plain += check(l.g_q, "", e.d_zh_);
      sig += check(l.g_gate, "sig_", e.d_zh_, e.d_attnbuf_, e.d_gatebuf_);
      plain += check(l.g_o, "", e.d_gatebuf_);
      plain += check(l.g_mlp_gate, "", e.d_zh_);
      silu += check(l.g_mlp_up, "silu_", e.d_zh_, e.d_m1_, e.d_m2_);
      plain += check(l.g_mlp_down, "", e.d_m2_);
    }
    CHECK(plain == 121);
    CHECK(silu == 38 && sig == 15);
    std::printf("PASS T=256 patch=%d: %zu direct, 128-thread plain=%d silu=%d sig=%d, 256-thread=%zu\n",
                patched, n, plain, silu, sig, n-plain-silu-sig);
    if (!patched) {
      auto direct_run = trace;
      e.ensure_graphs();
      CHECK(*reinterpret_cast<Trace*>(e.graph_pre256_) == direct_run);
      e.destroy_graphs();
    }
    e.delta_.reset();
  }

  // A broken attention chain may still pack a whole FFN. A partial down
  // projection must in turn disable that layer's SiLU packing.
  auto& layer = e.weights_.layers.front();
  const auto old_k = layer.g_k.type;
  layer.g_k.type = GGML_TYPE_Q4_K;
  run(256);
  CHECK(count("ggml_gemm_pre64_direct_sig_") == 0);
  CHECK(count("ggml_gemm_pre64_direct_silu_") == LAYERS);
  --layer.g_mlp_down.rows;
  run(256);
  CHECK(count("ggml_gemm_pre64_direct_silu_") == LAYERS-1);
  ++layer.g_mlp_down.rows;
  layer.g_k.type = old_k;

  int cases = 0;
  for (uint32_t qt : {8,42,10,11,12,13,14,16,17,22,18,21,19,29,23})
  for (int t : {17,64,255,256,257,512})
  for (int rows : {64,256,511,512,576,4096,6656,19968,202048})
  for (int k : {256,257,512,4096,6656,19968})
  for (bool pack : {false,true}) {
    trace.clear();
    e.run_gguf_linear({nullptr,qt,rows,k}, nullptr, nullptr, t, true, 2, pack ? packed.data() : nullptr);
    bool full = pack && t == 256 && rows % 64 == 0 && k % 256 == 0 && (rows > 512 || k == 256);
    CHECK(trace.at(0).name.starts_with(prefix) == full);
    CHECK(trace.at(0).block == (full && e2(qt) ? 128 : 256));
    int grid = ((rows + 63) / 64) * ((t + 255) / 256);
    if (full && qt != 8 && qt != 13 && qt != 14) {
      if (rows == H && (k == Q_DIM || k == INTER)) grid = 128;
      if (rows == INTER && k == H) grid = 320;
    }
    CHECK(trace.at(0).grid == grid);
    ++cases;
  }
  std::printf("PASS graph capture, T=17..255, mixed chain and %d packed/plain dispatch cases\n", cases);
  e.d_zh_ = nullptr;
  e.d_part_ = e.d_attnbuf_ = e.d_gatebuf_ = e.d_m1_ = e.d_m2_ = nullptr;
}

// Locate real GGUF weights, then check both sides of each gate and O projection.
// This also covers the ungrouped prefill tails, including T=1 and T=16.
void check_thinkingless(Engine& e, int t, bool grouped) {
  const bool packed = t == 256;
  CHECK(count("weight_delta") == 11);
  CHECK(count("ggml_gemm_pre64_direct_sig_") == (packed ? 51 : 0));
  if (packed) {
    CHECK(count("sig_mul_f16_packed256") == 1 && count("r3_q8_kv256") == LAYERS);
    CHECK(count("ggml_gemm_pre64_direct_silu_") == LAYERS);
  }
  if (grouped && t == 1) CHECK(count("raw_pair_") == 104);
  size_t cursor = 0;
  auto find = [&](auto matches) -> const Launch& {
    while (cursor < trace.size() && !matches(trace[cursor])) ++cursor;
    CHECK(cursor < trace.size());
    return trace[cursor++];
  };
  auto check_delta = [&](int li, int branch, const Launch& producer, const void* dst) {
    const auto& l = trace.at(cursor++);
    const auto slot = e.delta_->slots[li][branch];
    CHECK(l.name == "weight_delta" && l.rank == 1 && l.gains == e.delta_->data + slot.offset);
    CHECK(l.grid == t && l.gy == 1 && l.gz == 1 && l.block == 256);
    CHECK(l.rows == (branch == 2 ? Q_DIM : H) && l.k == (branch == 2 ? H : Q_DIM));
    CHECK(l.layout == (t == 1 ? 1 : packed ? 3 : 2));
    CHECK(l.dst == dst && l.buffer == producer.buffer && l.buffer);
  };
  for (int li = 0; li < LAYERS; ++li) {
    const auto& layer = e.weights_.layers[li];
    const auto& gate = find([&](const Launch& l) { return l.weight == layer.g_gate.data; });
    CHECK(gate.buffer == (t == 1 ? (void*)e.d_h_ : (void*)e.d_zh_));
    const bool fused = packed && li != 51;
    CHECK(gate.name.starts_with("ggml_gemm_pre64_direct_sig_") == fused);
    if (grouped) {
      CHECK(gate.name.starts_with(t == 1 ? "raw_pair_" : "ggml_gemm_v16_full_"));
      const auto& writer = trace.at(cursor++);
      CHECK(writer.name.starts_with(t == 1 ? "raw_input_" : "ver16_qk_write"));
      CHECK(writer.dst == e.d_gatebuf_);
    } else if (t <= 16) {
      const auto& sum = trace.at(cursor++);
      CHECK(sum.name == "sum_partials" && sum.dst == e.d_gatebuf_);
    } else {
      CHECK(gate.dst == e.d_gatebuf_ && gate.rows == Q_DIM && gate.k == H);
      CHECK(gate.side == (fused ? e.d_attnbuf_ : nullptr));
    }
    if (li == 51) check_delta(li, 2, gate, e.d_gatebuf_);
    const void* gated = e.d_gatebuf_;
    if (!fused) {
      const char* sig = grouped ? (t == 1 ? "raw_merge_gate" : "ver16_merge_gate") :
          t == 1 ? "sigmoid_mul" : packed ? "sig_mul_f16_packed256" : "sig_mul_f16";
      const auto& consumer = find([&](const Launch& l) { return l.name == sig; });
      CHECK(consumer.side == e.d_gatebuf_);
      gated = t == 1 ? (void*)e.d_gatedbuf_ : (void*)e.d_zh_;
      CHECK(consumer.dst == gated);
    }
    const auto& o = trace.at(cursor++);
    CHECK(o.weight == layer.g_o.data && o.buffer == gated);
    if (packed) CHECK(o.grid == 128 && o.dst == e.d_obuf_);
    if (li <= 39 && li % 4 == 3) {
      if (t <= 16) {
        const auto& sum = trace.at(cursor++);
        CHECK(sum.name == "sum_partials" && sum.dst == e.d_obuf_);
      }
      check_delta(li, 0, o, e.d_obuf_);
    }
  }
}

void registry_replay(const GgufFile& model, const char* base, const std::filesystem::path& root,
                     WeightDeltaFile& v1) {
  auto registry = load_models_config((root / "models.config.json").string());
  const auto* thinkingless = registry.find("glimmer 1.5 thinkingless");
  const auto* ffn146 = registry.find("glimmer obliterated 1.5 ffn146");
  CHECK(registry.default_model().id == "glimmer 1.5" && registry.default_model().weight_delta_path.empty());
  // v2 ships the Thinkingless patch outside the two-entry default registry.
  auto sidecar = registry.default_model();
  sidecar.weight_delta_path = (root / "patches/glimmer-1.5-thinkingless.patch").string();
  if (!thinkingless) thinkingless = &sidecar;
  CHECK(thinkingless->model_path == registry.default_model().model_path);
  CHECK(thinkingless->draft_path == registry.default_model().draft_path);
  const auto* chat = model.get_str("tokenizer.chat_template");
  CHECK(chat != nullptr && !chat->empty());
  if (std::filesystem::exists(root / "hf_adapter/chat_template.jinja")) {
    std::ifstream jinja(root / "hf_adapter/chat_template.jinja", std::ios::binary);
    CHECK(jinja && *chat == std::string(std::istreambuf_iterator<char>(jinja), {}));
    std::printf("PASS Thinkingless template matches GGUF (%zu bytes)\n", chat->size());
  } else {
    std::printf("SKIP Thinkingless jinja byte comparison (hf_adapter not present; GGUF template %zu bytes)\n",
                chat->size());
  }

  std::vector<float> parts(8 * 16 * INTER);
  std::vector<_Float16> packed(256 * INTER);
  float markers[10]{};
  Engine e;
  bind_model(e, model);
  e.d_part_ = parts.data(); e.d_zh_ = packed.data();
  e.d_h_ = markers; e.d_gatebuf_ = markers+1; e.d_gatedbuf_ = markers+2;
  e.d_obuf_ = markers+3; e.d_downbuf_ = markers+4; e.d_act_ = markers+5;
  e.d_attnbuf_ = markers+6; e.d_m1_ = markers+7; e.d_m2_ = markers+8;
  e.cfg_.model_dir = base;
  auto graphs = [&](const char* label, int dec, int ver, int pre, bool gate) {
    for (bool taps : {false, true}) {
      e.d_draft_feats_ = taps ? markers+9 : nullptr;
      e.ensure_graphs();
      for (int t : {1, 16, 256}) {
        trace.clear();
        e.run_forward_body(t, t != 256);
        if (t == 1) e.run_head_t1(1);
        if (t == 16) e.run_verify_head(16);
        const auto eager = trace;
        trace.clear();
        CHECK(replay(t == 1 ? e.graph_dec1_ : t == 16 ? e.graph_ver16_ : e.graph_pre256_) == hipSuccess);
        CHECK(trace == eager);
        CHECK(int(trace.size()) == (t == 1 ? dec + 4*taps : (t == 16 ? ver : pre) + 5*taps));
        if (gate) check_thinkingless(e, t, t != 256);
        else if (t == 256) CHECK(count("ggml_gemm_pre64_direct_sig_") == LAYERS);
        else if (e.delta_) check_slots(e, t);
      }
      e.destroy_graphs();
    }
    e.d_draft_feats_ = nullptr;
    std::printf("PASS %s eager/captured decode1 %d/%d, verify16 %d/%d, prefill256 %d/%d (without/with taps)\n",
                label, dec, dec+4, ver, ver+5, pre, pre+5);
  };
  graphs("Base", 631, 633, 587, false);
  e.delta_ = std::make_unique<Engine::DeviceDelta>();
  e.delta_->slots = v1.slots;
  e.delta_->data = v1.payload.data();
  graphs("v1", 699, 701, 621, false);
  auto load = [&](const ModelEntryConfig& entry) {
    e.delta_.reset();
    e.fn_cache_.clear();
    e.cfg_.weight_delta_path = entry.weight_delta_path;
    std::string err;
    if (!e.load_weight_delta(&err)) throw std::runtime_error(err);
    CHECK(e.delta_->data == uploaded.data());
  };
  if (ffn146) {
    load(*ffn146);
    CHECK(!e.delta_->residual);
    graphs("ffn146", 699, 701, 621, false);
  } else std::puts("SKIP optional ffn146 (absent from registry)");
  load(*thinkingless);
  CHECK(e.delta_->residual && uploaded.size() == 11 * (48 + 2 * (Q_DIM + H)));
  int active = 0;
  for (int li = 0; li < LAYERS; ++li) for (int b = 0; b < 3; ++b) {
    auto slot = e.delta_->slots[li][b];
    const bool expected = (b == 0 && li <= 39 && li % 4 == 3) || (b == 2 && li == 51);
    CHECK(slot.rank == int(expected));
    if (!slot.rank) continue;
    float gain;
    std::memcpy(&gain, uploaded.data() + slot.offset, sizeof(gain));
    CHECK(gain == 1.f);
    ++active;
  }
  CHECK(active == 11);
  graphs("Thinkingless", 652, 654, 599, true);
  for (int t = 1; t < 256; ++t) {
    trace.clear();
    e.run_forward_body(t, false);
    check_thinkingless(e, t, false);
  }
  std::puts("PASS Thinkingless 10 O + 1 pre-sigmoid gate at layer 51, all T=1..256, 51 packed sigmoid fusions");

  // Reuse a real gate record on a sliding layer and alongside a patched O.
  // A non-Q8 K forces raw through ggml_sum_qkvg and produces both a plain
  // and a packed input at T=256. The gate must follow the latter's offset.
  for (int li : {0, 3}) e.delta_->slots[li][2] = e.delta_->slots[51][2];
  for (bool mixed : {false, true}) {
    if (mixed) e.weights_.layers[0].g_k.type = GGML_TYPE_Q4_K;
    for (int t : {1, 16, 256}) {
      trace.clear();
      e.run_forward_body(t, t != 256);
      CHECK(count("weight_delta") == 13);
      if (t == 256) CHECK(count("ggml_gemm_pre64_direct_sig_") == (mixed ? 0 : 49));
      int gates = 0;
      for (size_t i = 1; i < trace.size(); ++i) {
        const auto& l = trace[i];
        if (l.name != "weight_delta" || l.dst != e.d_gatebuf_) continue;
        ++gates;
        CHECK(l.k == H && l.rows == Q_DIM && l.grid == t);
        if (t == 256) {
          CHECK(l.buffer == e.d_zh_ + (mixed ? t*H : 0));
          CHECK(trace[i-1].dst == e.d_gatebuf_ && trace[i-1].buffer == l.buffer);
        } else if (mixed && t == 1 && gates == 1) {
          CHECK(trace[i-2].name == "ggml_sum_qkvg" && trace[i-2].dst == e.d_gatebuf_);
          CHECK(trace[i-1].name == "qk_norm_rope_kv_write" && l.buffer == e.d_h_);
        } else {
          CHECK(trace[i-1].dst == e.d_gatebuf_);
          CHECK(l.buffer == (t == 1 ? (void*)e.d_h_ : (void*)e.d_zh_));
        }
      }
      CHECK(gates == 3);
    }
  }
  std::puts("PASS sliding and simultaneous gate/O slots, unpaired raw and mixed packed input offsets");
}


void prefill_attention(Engine& e) {
  float output, partials;
  int device_pos = 0, host_pos = 0;
  e.d_attnbuf_ = &output;
  e.d_attn_acc_ = &partials;
  e.d_pos_ = &device_pos;
  e.h_pos_[0] = &host_pos;
  e.ensure_graphs();
  auto check = [&](int t) {
    CHECK(count("prefill_wmma_slide_f16") == SLIDE_LAYERS);
    CHECK(count("prefill_wmma_full_q8") == FULL_LAYERS);
    CHECK(count("attention_merge_gqa") == FULL_LAYERS);
    int layer = 0;
    for (size_t i = 0; i < trace.size(); ++i) {
      const auto& l = trace[i];
      if (!l.name.starts_with("prefill_wmma_")) continue;
      const bool full = is_full_layer(layer++);
      CHECK(l.name == (full ? "prefill_wmma_full_q8" : "prefill_wmma_slide_f16"));
      CHECK(l.grid == 2*((t+15)/16) && l.block == 512 && l.gz == 1);
      CHECK(l.gains == &device_pos && l.layout == t);
      CHECK(l.buffer == (full ? &partials : &output));
      CHECK(l.gy == (full ? int(std::bit_floor(unsigned(512/t))) : 1));
      if (full) {
        const auto& merge = trace.at(i+1);
        CHECK(merge.name == "attention_merge_gqa" && merge.layout == l.gy);
        CHECK(merge.grid == t*HEADS && merge.block == HD);
        CHECK(merge.buffer == &partials && merge.gains == &output);
      }
    }
    CHECK(layer == LAYERS);
  };
  for (int t = 17; t <= 256; ++t) {
    trace.clear();
    replays = 0;
    e.submit_prefill(0, 81920, t);
    CHECK(host_pos == 81920 && replays == (t == 256));
    check(t);
  }
  const auto captured = trace;
  for (int pos : {0, 17, 2040, 16384, 145408}) {
    trace.clear();
    e.submit_prefill(0, pos, 256);
    CHECK(trace == captured && host_pos == pos);
  }
  e.destroy_graphs();
  trace.clear();
  e.run_forward_body(256, false);
  CHECK(trace == captured);
  // The ternary projection path has the same KVPool and attention ABI.
  e.weights_.is_gguf = false;
  for (auto& layer : e.weights_.layers) {
    auto shape = [](auto& w, int rows, int k) { w.rows = rows; w.K = k; };
    shape(layer.q_proj, Q_DIM, H); shape(layer.gate_proj, Q_DIM, H);
    shape(layer.k_proj, KV_DIM, H); shape(layer.v_proj, KV_DIM, H);
    shape(layer.o_proj, H, Q_DIM);
    shape(layer.mlp_gate, INTER, H); shape(layer.mlp_up, INTER, H);
    shape(layer.mlp_down, H, INTER);
  }
  for (int t : {17, 32, 63, 256}) {
    trace.clear();
    e.run_forward_body(t, false);
    check(t);
  }
  e.weights_.is_gguf = true;
  e.d_attnbuf_ = e.d_attn_acc_ = nullptr;
  e.d_pos_ = e.h_pos_[0] = nullptr;
  std::puts("prefill 17..256: 39 ring, 13 paged, 13 merges, graph replay matches eager, ternary shapes pass");
}
#endif

#ifndef REPLAY_V090
// Both R16 layouts permute within one 16-row group. A chunk must never
// split a group, read beyond the file, or move padding before the last row.
void repack_boundaries(const GgufFile& model) {
  auto verify = [](int rows, size_t stride) {
    size_t consumed = 0, written = 0;
    repack_chunks(rows, stride, [&](size_t offset, size_t bytes, int padded) {
      CHECK(offset == consumed && offset == written);
      CHECK(bytes && bytes % stride == 0 && offset % (16 * stride) == 0);
      CHECK(padded % 16 == 0 && padded * stride <= kRepackStagingBytes);
      CHECK(bytes <= padded * stride && padded * stride - bytes < 16 * stride);
      consumed += bytes;
      written += padded * stride;
    });
    CHECK(consumed == rows * stride && written == ((rows + 15) & ~15) * stride);
  };
  for (const auto& [name, t] : model.tensors()) {
    if (name == "token_embd.weight" || t.dims.size() != 2) continue;
    verify(int(t.dims[1]), t.nbytes / t.dims[1]);
  }
  for (int rows : {15, 16, 17, 2047, 2048, 2049, 4097}) verify(rows, 4096);
  std::puts("PASS R16 chunk offsets, final padding and staging bound");
}

void wide_teacher(Engine& e, WeightDeltaFile& patch) {
  CHECK(e.estimate_gguf_workspace(256) == 93305600);
  CHECK(e.can_verify32());
  std::vector<float> parts(128 * INTER), q(32 * Q_DIM), gate(32 * Q_DIM), logits(32 * VOCAB);
  std::vector<_Float16> half(256 * INTER);
  alignas(VerifyPosition) int pos[sizeof(VerifyPosition) / sizeof(int)]{};
  float markers[5]{};
  e.d_part_ = parts.data(); e.d_zh_ = half.data(); e.d_qbuf_ = q.data();
  e.d_gatebuf_ = gate.data(); e.d_pos_ = pos;
  e.d_logits_batch_ = e.d_m1_ = logits.data();
  e.d_m2_ = logits.data() + 256 * INTER;
  e.d_h_ = markers; e.d_obuf_ = markers+1; e.d_downbuf_ = markers+2;
  for (bool patched : {false,true}) {
    if (patched) {
      e.delta_ = std::make_unique<Engine::DeviceDelta>();
      e.delta_->slots = patch.slots;
      e.delta_->data = patch.payload.data();
      e.delta_->residual = patch.residual;
    }
    for (bool taps : {false,true}) {
      e.d_draft_feats_ = taps ? markers+3 : nullptr;
      e.ensure_graphs();
      CHECK(!e.graph_ver32_ && !e.graph_ver16_tree_);
      const auto narrow = e.graph_ver16_;
      e.ensure_graphs(true);
      CHECK(e.graph_ver32_ && narrow == e.graph_ver16_);
      trace.clear();
      e.run_forward_body(32,true);
      e.run_verify_head(32);
      CHECK(trace == *reinterpret_cast<Trace*>(e.graph_ver32_));
      CHECK(int(trace.size()) == 737 + 68*patched + 5*taps);
      CHECK(count("ggml_gemm_v32_full_") == 4*LAYERS+1 && !count("ggml_gemm_v16_"));
      CHECK(count("ver32_ffn_gate_") == LAYERS && count("ver32_ffn_up_") == LAYERS);
      CHECK(count("ver32_kv_q8_0") == LAYERS && count("ver32_qk_write") == LAYERS);
      CHECK(count("lc_attn_ver16_q8") == 2*FULL_LAYERS && count("lc_attn_ver16_slide") == 2*SLIDE_LAYERS);
      CHECK(count("ver16_merge_gate") == 2*LAYERS && count("capture_feat") == 5*taps);
      int group = 0;
      for (size_t i = 0; i < trace.size(); ++i) {
        const auto& l = trace[i];
        if (!l.name.starts_with("lc_attn_ver16_")) continue;
        int offset = (group & 1) * 16 * Q_DIM;
        CHECK(l.buffer == q.data()+offset && l.side == pos+(group&1));
        const auto& merge = trace.at(i+1);
        CHECK(merge.name == "ver16_merge_gate" && merge.grid == 16*HEADS);
        CHECK(merge.side == gate.data()+offset && merge.dst == half.data()+offset);
        ++group;
      }
      const auto& head = trace[trace.size()-3];
      CHECK(head.name == "ggml_gemm_v32_full_IQ4_XS" && head.rows == VOCAB && head.gz == 1);
      CHECK(head.dst == e.d_m1_ && head.weight == e.weights_.g_head.data);
      CHECK(trace[trace.size()-2].gy == 32 && trace.back().gy == 32 && count("raw_pick_") == 2);
      if (patched) check_slots(e,32);
      const auto wide = e.graph_ver32_;
      e.ensure_graphs(false, true);
      CHECK(e.graph_ver16_tree_ && narrow == e.graph_ver16_ && wide == e.graph_ver32_);
      trace.clear();
      e.run_forward_body(16, true, true);
      e.run_verify_head(16);
      CHECK(trace == *reinterpret_cast<Trace*>(e.graph_ver16_tree_));
      CHECK(count("tree_ver16_qk_write") == SLIDE_LAYERS && count("ver16_qk_write_q8") == FULL_LAYERS);
      CHECK(count("tree_attn_ver16_q8") == FULL_LAYERS && count("tree_attn_ver16_slide") == SLIDE_LAYERS);
      CHECK(!count("lc_attn_ver16_") && !count("ver32_") && count("ver16_merge_gate") == LAYERS);
      for (const auto& l : trace)
        if (l.name.starts_with("tree_attn_ver16_")) CHECK(l.buffer == q.data() && l.side == pos);
      CHECK(count("capture_feat") == 5*taps);
      if (patched) check_slots(e,16);
      trace.clear();
      e.run_forward_body(16, true);
      e.run_verify_head(16);
      CHECK(trace == *reinterpret_cast<Trace*>(narrow) && !count("tree_"));
      e.destroy_graphs();
      CHECK(!e.graph_ver32_ && !e.graph_ver16_tree_);
    }
    e.delta_.reset();
  }
  e.d_part_ = e.d_gatebuf_ = e.d_qbuf_ = e.d_h_ = e.d_m1_ = e.d_m2_ = e.d_logits_batch_ = nullptr;
  e.d_draft_feats_ = e.d_obuf_ = e.d_downbuf_ = nullptr;
  e.d_zh_ = nullptr; e.d_pos_ = nullptr;
  std::puts("PASS verify32 graph/eager base + delta, with/without taps, both attention groups and one head");
  std::printf("PASS tree verify16 graph/eager alongside linear verify16 and verify32, GGUF arena %zu B\n",
              e.estimate_gguf_workspace(256));
}
#endif

void teacher(Engine& e, WeightDeltaFile& patch) {
  std::vector<float> parts(8 * 16 * INTER);
  float markers[6]{};
  _Float16 half{};
  e.d_part_ = parts.data();
  e.d_gatedbuf_ = markers; e.d_act_ = markers+1; e.d_zh_ = &half;
  e.d_obuf_ = markers+2; e.d_downbuf_ = markers+3; e.d_x_ = markers+4;
#ifndef REPLAY_V090
  prefill_attention(e);
#endif
  auto run = [&](int t, bool taps, bool grouped = true) {
    e.d_draft_feats_ = taps ? markers+5 : nullptr;
    trace.clear();
    e.run_forward_body(t, grouped);
#ifdef REPLAY_V090
    if (t == 16) e.run_head_t16(); else e.run_head_t1(t);
#else
    if (t == 16) e.run_verify_head(16); else e.run_head_t1(t);
#endif
    CHECK(count("capture_feat") == (taps ? 5 : 0));
    return int(trace.size());
  };
  CHECK(run(1, false) == 631);
#ifndef REPLAY_V090
  check_raw("base");
#endif
#ifdef REPLAY_V090
  CHECK(run(16, false) == 736);
#else
  auto check_verify = [&] {
    auto count_v16 = [&](const char* suf) {
      return count(std::string("ggml_gemm_v16_full_") + suf) +
             count(std::string("ver16_ffn_gate_") + suf) +
             count(std::string("ver16_ffn_up_") + suf);
    };
    CHECK(count_v16("IQ3_XXS") == 61 && count_v16("IQ3_S") == 65);
    CHECK(count_v16("IQ2_S") == 48 && count_v16("IQ4_XS") == 9);
    CHECK(count("ver16_ffn_gate_") == LAYERS && count("ver16_ffn_up_") == LAYERS);
    CHECK(count("ggml_gemm_v16_sk_") == 0 && count("ggml_gemm_v16_full_Q8_0") == 0);
    CHECK(count("ver16_kv_q8_0") == LAYERS && count("ver16_qk_write") == LAYERS);
    CHECK(count("lc_attn_ver16_q8") == FULL_LAYERS && count("lc_attn_ver16_slide") == SLIDE_LAYERS);
    CHECK(count("draft_argmax") == 0 && count("raw_pick_") == 2);
    const auto& first = trace.at(trace.size()-2);
    const auto& last = trace.back();
    CHECK(first.name == "raw_pick_blocks" && first.grid == 198 && first.gy == 16 && first.block == 256);
    CHECK(last.name == "raw_pick_final" && last.grid == 1 && last.gy == 16 && last.block == 256);
  };
  const int base = run(16, false);
  CHECK(base == 736 - 2 * LAYERS + 1);
  check_verify();
  const int base_taps = run(16, true);
  CHECK(base_taps == base + 5);
  check_verify();
  std::printf("Base verify16 without/with taps: %d/%d\n", base, base_taps);
#endif
  e.delta_ = std::make_unique<Engine::DeviceDelta>();
  e.delta_->slots = patch.slots;
  e.delta_->data = patch.payload.data();
  e.delta_->residual = patch.residual;

  // The prefill-tail switch takes the original ungrouped forward route.
  // Invoke the same head separately for an apples-to-apples kernel count.
  int old = run(16, true, false);
  CHECK(count("weight_delta") == 34 && count("ver16_") == 0);
  int verify = run(16, true);
  std::printf("verify16 with taps + delta: ungrouped %d, selected %d\n", old, verify);
#ifdef REPLAY_V090
  CHECK(old == verify);
  std::printf("v0.9.0 patched decode1: %d\n", run(1, false));
#else
  check_verify();
  check_slots(e, 16);
  CHECK(count("ver16_qk_write") == 52 && count("ver16_merge_gate") == 52);
  CHECK(count("ver16_norm_split4") == 69 && count("ver16_norm_delta") == 34);
  CHECK(count("weight_delta") == 34 && count("ggml_sum_silu_f16") == 0);
  CHECK(count("sum_partials") == 35 && count("f32_to_f16_plain") == 2);
  // Separate the historical grouped comparison from actual dispatch totals.
  // Per layer: 4 separate QKVG sums -> 1, two FFN sums + SiLU -> local FFN gate/up.
  // The ungrouped path also uses the new two-pass head. Remove its extra
  // pick launch when reconstructing the original W1-A comparison.
  int grouped = old - 1 - 5*LAYERS - count("weight_delta");
  int consumers = grouped - count("ver16_qk_write") - count("ver16_merge_gate") -
                  3*count("ver16_norm_split4");
  int w1 = consumers - 2*34 + 34;
  CHECK(grouped == 1154 && consumers == 843 && w1 == 809);
  CHECK(verify == w1 - 2*LAYERS + 1 && verify == 706);
  const int patched = run(16, false);
  CHECK(patched == 701);
  check_verify();
  check_slots(e, 16);
  std::printf("v1 verify16 without/with taps: %d/%d (W1-A %d minus 52 K/V launches plus 1 pick)\n",
              patched, verify, w1);
  std::puts("256-thread IQ3_XXS/IQ3_S/IQ2_S and IQ4_XS, 52 K/V pairs, 13 full + 39 sliding, 34 delta boundaries");
  for (bool taps : {false, true}) {
    int n = run(1, taps);
    check_slots(e, 1);
    CHECK(count("raw_pair_") == 104 && count("raw_input_") == 52);
    CHECK(count("raw_norm_split4") == 69 && count("raw_norm_delta") == 34);
    CHECK(n == (taps ? 703 : 699));
    if (!taps) check_raw("patched v1");
    std::printf("patched decode1 taps=%d: %d (104 pairs, 52 input fusions)\n", taps, n);
  }
  // The shipped patch pairs its branches. Exercise asymmetric O-only and
  // down-only layers, residual layouts 1/2 and the unchained last down too.
  e.delta_->residual = true;
  e.delta_->slots = {};
  for (int i : {0,51}) e.delta_->slots[i] = {DeltaSlot{8,1},DeltaSlot{12,1}};
  e.delta_->slots[1][0] = {16,1};
  e.delta_->slots[2][1] = {20,1};
  for (int t : {1,16}) {
    run(t, true);
    check_slots(e, t);
    CHECK(count("weight_delta") == 6);
  }
  e.weights_.layers[7].g_k.type = GGML_TYPE_Q4_K;
  run(1, false);
  CHECK(count("raw_pair_") == 102 && count("ggml_sum_qkvg") == 1);
  check_slots(e, 1);
  run(16, false);
  CHECK(count("ver16_kv_q8_0") == 51 && count("ggml_gemm_v16_full_Q8_0") == 1);
  check_slots(e, 16);
#endif
  e.delta_.reset();
  e.d_draft_feats_ = nullptr;
  e.d_part_ = e.d_x_ = e.d_obuf_ = e.d_downbuf_ = e.d_act_ = e.d_gatedbuf_ = nullptr;
  e.d_zh_ = nullptr;
}

void drafter(Engine& e) {
  DFlashDraft d;
  auto linear = [](int rows, int k, DraftLinear::Format fmt = DraftLinear::Q4_K) {
    return DraftLinear{fmt, nullptr, nullptr, rows, k};
  };
  d.fc_ = linear(H, 5*H);
  for (auto& l : d.layers_) {
    l.q = linear(Q_DIM, H);
    l.k = l.v = linear(1024, H);
    l.o = linear(H, Q_DIM);
    l.gate = l.up = linear(INTER, H);
    l.down = linear(H, INTER);
    l.attn_conv_proj = l.ffn_conv_proj = linear(1664, H, DraftLinear::BF16);
  }
  std::vector<float> parts(4*16*INTER);
  d.d_part_ = parts.data();
  std::vector<float> logits(16*VOCAB);
  e.d_logits_batch_ = logits.data();
  // Real outputs must be distinct from both nullptr (leave split planes)
  // and d_part_ (the v0.9.0 sentinel). The recorder never reads tensor data.
  float outputs[8]{};
  d.d_dd_ = outputs; d.d_denc_ = outputs+1; d.d_dencn_ = outputs+2;
  d.d_dq_ = outputs+3; d.d_dout_ = outputs+4; d.d_dm1_ = outputs+5;
  d.d_dkraw_ = outputs+6; d.d_dvraw_ = outputs+7;
  int pos[2]{};
  for (int i = 0; i < 2; ++i) d.h_pos_[i] = pos+i;
  d.ready_ = true;
#ifndef REPLAY_V090
  std::vector<_Float16> workspace(256*5*H);
  std::vector<float> enc(256*H), normalized(256*H), x(16*H), masks(16*H), feats(32*5*H);
  d.d_half_ = workspace.data();
  d.d_denc_ = enc.data();
  d.d_dencn_ = normalized.data();
  d.d_dx_ = x.data();
  d.mask_rows_ = masks.data();
  d.d_feats_ = feats.data();
  d.part_bytes_ = parts.size()*sizeof(float);
  CHECK(d.part_bytes_ == 5111808 && workspace.size()*sizeof(_Float16) == 17039360);
  DFlashDraft::ProposalStaging staging{};
  d.h_proposal_ = &staging;
  uint16_t embedding[H]{};
  e.weights_.embed.is_bf16 = true;
  e.weights_.embed.bf16 = embedding;
  uint8_t weights[10]{};
  _Float16 rings[10]{};
  float norms[5]{};
  int device_pos = 0;
  d.d_pos_ = &device_pos;
  for (int i = 0; i < 5; ++i) {
    expected_kv.weight[i] = d.layers_[i].k.data = weights+i;
    expected_kv.weight[i+5] = d.layers_[i].v.data = weights+i+5;
    expected_kv.k_norm[i] = d.layers_[i].attn_k_norm = norms+i;
    expected_kv.ring[i] = d.kvK_[i] = rings+i;
    expected_kv.ring[i+5] = d.kvV_[i] = rings+i+5;
  }
#endif
  d.ensure_graphs(e);
  trace.clear();
  d.run_propose_body(e);
  CHECK(trace == *reinterpret_cast<Trace*>(d.graph_propose_));
  std::printf("GGUF propose15: %zu kernel nodes\n", trace.size());
  CHECK(count("draft_bf16_sum13") == 10);
#ifdef REPLAY_V090
  CHECK(count("draft_gemm_v16_q4_k") == 35);
  CHECK(trace.size() == 129 && count("sum_partials") == 15);
#else
  CHECK(trace.size() == 84 && count("sum_partials") == 0);
  CHECK(count("draft_gemm_v16_q4_k") == 0 && count("draft_qkv16") == 5 && count("draft_qkv_finish") == 5);
  CHECK(count("draft_gate_up16") == 5 && count("draft_out16") == 10 && count("draft_att_half") == 5);
  CHECK(count("ggml_sum_silu_f16") == 0 && count("draft_sum_conv_add") == 10);
  auto check = [&](size_t i, const char* name, int x, int y, int z, int threads) {
    const auto& l = trace.at(i);
    CHECK(l.name == name && l.grid == x && l.gy == y && l.gz == z && l.block == threads);
  };
  for (size_t i = 0; i < trace.size(); ++i) {
    const auto& l = trace[i];
    if (l.name == "draft_qkv16") {
      check(i, "draft_qkv16", 672, 1, 1, 256);
      check(i+1, "draft_qkv_finish", 48, 16, 1, 128);
      check(i+2, "draft_att_half", 256, 1, 1, 256);
      CHECK(l.buffer == logits.data() && trace[i+1].buffer == logits.data());
    }
    if (l.name == "draft_sum_conv_add") {
      CHECK(l.grid * l.block == H && l.gy == 4 && l.gz == 1);
      check(i-1, "draft_out16", H/128, 1, 8, 256);
      CHECK(trace[i-1].buffer == d.d_part_);
      CHECK(trace[i-1].layout == (trace[i-2].name == "draft_att_half" ? 16 : 78));
    }
    if (l.name == "draft_gate_up16") {
      check(i, "draft_gate_up16", INTER/128, 1, 1, 256);
      CHECK(l.buffer == d.d_half_ + 16 * H);
    }
  }
  check(80, "draft_head_rms", 15, 1, 1, 256);
  check(81, "draft_head_iq4_xs", 1579, 1, 1, 256);
  check(82, "draft_pick_blocks", 198, 15, 1, 256);
  check(83, "draft_pick_final", 15, 1, 1, 256);
  CHECK(trace[81].buffer == logits.data() && trace[82].buffer == logits.data() && trace[83].buffer == parts.data());
  const auto greedy = trace;
  topk::Batch batches[2]{};
  for (bool graphs : {false, true}) {
    e.cfg_.use_graphs = graphs;
    for (int slot : {0,0,1}) {
      trace.clear();
      replays = syncs = copies = 0;
      CHECK(d.propose_tree(e, 0, 2303, batches+slot));
      CHECK(replays == int(graphs) && syncs == 1 && copies == 3 && staging.pos == 2303);
      CHECK(trace.size() == 85 && std::equal(greedy.begin(), greedy.begin()+82, trace.begin()));
      CHECK(!count("draft_pick") && !count("draft_argmax"));
      check(82, "sample_top128_tiles", topk::tiles, 15, 1, topk::threads);
      check(83, "sample_top128_rows", 1, 15, 1, topk::threads);
      check(84, "D2H", 13500, 1, 1, 1);
      CHECK(trace[82].buffer == logits.data()+VOCAB && trace[82].dst == parts.data());
      CHECK(trace[83].buffer == parts.data() && trace[83].dst == parts.data()+825600/4);
      CHECK(trace[84].buffer == trace[83].dst && trace[84].dst == &batches[slot].row[1]);
      if (graphs) CHECK(trace == *reinterpret_cast<Trace*>(d.graph_propose_tree_));
    }
  }
  trace.clear();
  replays = syncs = copies = 0;
  CHECK(!d.propose_tree(e, 0, 3, nullptr));
  d.ready_ = false;
  CHECK(!d.propose_tree(e, 0, 3, batches));
  d.ready_ = true;
  d.part_bytes_ = 839999;
  CHECK(!d.propose_tree(e, 0, 3, batches));
  d.part_bytes_ = parts.size()*sizeof(float);
  d.fc_.format = DraftLinear::NpzQ4;
  CHECK(!d.propose_tree(e, 0, 3, batches));
  d.fc_.format = DraftLinear::Q4_K;
  auto saved = e.weights_.g_head.type;
  e.weights_.g_head.type = GGML_TYPE_Q4_K;
  CHECK(!d.propose_tree(e, 0, 3, batches));
  CHECK(trace.empty() && !copies && !syncs && !replays && staging.pos == 2303);
  std::puts("PASS compact graph/eager 84 kernels, 13500 bytes, one wait, no writes on fallback");
  trace.clear();
  d.run_propose_body(e);
  CHECK(count("draft_head_") == 0 && count("ggml_gemm_v16_sk_Q4_K") == 1 && count("draft_argmax") == 1);
  e.weights_.g_head.type = saved;
#endif
  for (int t = 1; t <= 256; ++t) {
    trace.clear();
    d.run_inject_body(e, t);
    const auto expected = trace;
    trace.clear();
    replays = 0;
    d.inject(e, 2303, t);
    CHECK(trace == expected);
    CHECK(pos[(d.h2d_slot_-1)&1] == 2303);
#ifdef REPLAY_V090
    CHECK(replays == int(t == 1 || t == 16 || t == 256));
#else
    CHECK(replays == int(t <= 16 || t == 256));
    CHECK(trace.size() == (t == 1 ? 23 : t <= 16 ? 9 : 24));
    if (t >= 2 && t <= 16) {
      check(0, "f32_to_f16_plain", t*5*H/256, 1, 1, 256);
      check(1, "draft_gemm_v16_q4_k", H/128, 1, 8, 256);
      CHECK(trace[0].dst == d.d_half_ && trace[1].buffer == d.d_part_);
      CHECK(trace[2].name == "sum_partials" && trace[2].dst == d.d_denc_);
      check(3, "rms_norm", t, 1, 1, 256);
      CHECK(trace[3].buffer == d.d_denc_ && trace[3].dst == d.d_dencn_);
      check(4, "f32_to_f16_plain", t*H/256, 1, 1, 256);
      CHECK(trace[4].buffer == d.d_dencn_ && trace[4].dst == d.d_denc_);
      for (int i : {5, 7}) {
        check(i, "draft_inject_kv16", 8, 26, 5, 256);
        check(i+1, "draft_inject_finish", 40, t, 1, 128);
        CHECK(trace[i].buffer == d.d_denc_ && trace[i].dst == d.d_half_ && trace[i].rows == t);
        CHECK(trace[i+1].buffer == d.d_half_ && trace[i+1].side == &device_pos && trace[i+1].rows == t);
        CHECK(trace[i].layout == (i == 5 ? 0 : 5) && trace[i+1].layout == trace[i].layout);
      }
    } else {
      CHECK(count("draft_sum_store") == 5 && count("draft_sum_rope") == 5);
      CHECK(count(t == 1 ? "draft_gemv_q4_k" : "draft_gemm_pre64_q4_k") == 11);
    }
    for (const auto& l : trace) {
      if (l.name == "draft_sum_store" || l.name == "draft_sum_rope")
        CHECK(l.grid * l.block == t*1024);
    }
#endif
    if (t <= 2 || t == 16 || t == 256)
      std::printf("inject(%d): %zu kernel nodes, %d graph submissions\n", t, trace.size(), replays);
  }
  d.destroy_graphs();
  d.destroy_graphs();
#ifndef REPLAY_V090
  // After graph teardown use the direct path, including at a captured width.
  trace.clear();
  replays = 0;
  d.inject(e, 2303, 7);
  CHECK(!d.graph_propose_tree_ && !d.tree_output_ && !replays && trace.size() == 9);
  for (int group : {0, 5, 10}) {
    CHECK(_putenv_s("TJ_DFLASH_GROUPED_INJECT", std::to_string(group).c_str()) == 0);
    d.inject_group_ = inject_group_size();
    CHECK(d.inject_group_ == group);
    for (int max_t : {255, 256}) {
      d.maxt_ = max_t;
      d.ensure_graphs(e);
      for (int t = 2; t <= 16; ++t) {
        trace.clear();
        d.inject(e, 2303, t);
        auto graph = trace;
        trace.clear();
        d.run_inject_body(e,t);
        CHECK(trace == graph);
        if (!group || max_t < 256) {
          CHECK(trace.size() == 25 && count("draft_sum_store") == 5 && count("draft_sum_rope") == 5);
        } else if (group == 5) {
          CHECK(trace.size() == 9);
          for (int i : {5,7}) {
            check(i, "draft_inject_kv16", 8, 26, 5, 256);
            check(i+1, "draft_inject_finish", 40, t, 1, 128);
            CHECK(trace[i].layout == (i == 5 ? 0 : 5) && trace[i+1].layout == trace[i].layout);
          }
        } else CHECK(trace.size() == 7);
      }
      d.destroy_graphs();
    }
  }
  trace.clear();
  copies = syncs = 0;
  d.inject(e, 2303, 16);
  d.inject(e, 2079, 7, 16);
  CHECK(trace.size() == 14 && copies == 3 && !syncs);
  CHECK(d.propose_tree(e, 0, 2086, batches) && syncs == 1 && trace.size() == 14+85);
  d.destroy_graphs();
  // At max_t=16 there must be no aliasing/double destruction of the last graph.
  d.maxt_ = 16;
  d.ensure_graphs(e);
  CHECK(!d.graph_inject_max_ && d.graph_inject_.back());
  d.destroy_graphs();
  d.maxt_ = 256;
  d.fc_.format = DraftLinear::NpzQ4;
  d.d_half_ = nullptr;
  for (auto& l : d.layers_) {
    l.k.format = l.v.format = l.q.format = l.o.format = DraftLinear::NpzQ4;
    l.gate.format = l.up.format = l.down.format = DraftLinear::NpzQ4;
    l.attn_conv_proj.format = l.ffn_conv_proj.format = DraftLinear::NpzQ4;
  }
  d.ensure_graphs(e);
  for (int t : {1,2,7,16,17,256}) {
    trace.clear();
    d.run_inject_body(e, t);
    const auto expected = trace;
    trace.clear();
    replays = 0;
    d.inject(e, 2303, t);
    CHECK(trace == expected && replays == int(t != 17));
    CHECK(!count("draft_inject_") && count("draft_store") == 10 && count("draft_norm_rope") == 5);
  }
  d.destroy_graphs();
  std::puts("PASS sequential, 5+5, small workspace, NPZ and two-pass commit");
  e.weights_.embed.bf16 = nullptr;
  d.h_proposal_ = nullptr;
#endif
  e.d_logits_batch_ = nullptr;
}
int run(int argc, char** argv) {
  CHECK(argc == 3 || argc == 4);
  GgufFile model;
  std::string error;
  if (!model.open(argv[1], &error)) throw std::runtime_error(error);
  auto patch = read_weight_delta(argv[2], argv[1]);
  Engine e;
  bind_model(e, model);
#ifndef REPLAY_V090
  if (argc == 4) registry_replay(model, argv[1], argv[3], patch);
  repack_boundaries(model);
  prefill_gemm(e, patch);
  wide_teacher(e, patch);
#endif
  teacher(e, patch);
  drafter(e);
  std::puts("PASS CPU dispatch replay");
  return 0;
}
} // namespace

#ifndef REPLAY_BATCH2
int main(int argc, char** argv) {
  try { return run(argc, argv); }
  catch (const std::exception& e) { std::fprintf(stderr, "FAIL %s\n", e.what()); return 1; }
}
#endif
