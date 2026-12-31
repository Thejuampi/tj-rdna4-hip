// Record or replay the full vector of next-token scores with an independent build.
// The host copy on every step is intentional. Do not time this test.
#include "chat_template.h"
#include "draft.h"
#include "engine.h"
#include "sampler.h"
#include "tokenizer.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace rdna4 {
struct DraftSweep {
  // Bypass the captured graph for an independent v2 sequential reference.
  static void sequential(Engine& e, int pos, int n) {
    auto& d = *e.draft();
    CK_HIP(hipMemcpyAsync(d.d_pos_, &pos, sizeof(pos), hipMemcpyHostToDevice, e.stream()));
    d.run_lin(e, d.fc_, d.d_feats_, d.d_denc_, n);
    d.run_rms(e, d.d_denc_, d.enc_norm_, d.d_dencn_, n);
    for (int i = 0; i < 5; ++i) d.run_gguf_kv(e, i, n, d.d_dencn_, i != 0);
    CK_HIP(hipStreamSynchronize(e.stream()));
  }
  static bool supported(Engine& e) { return e.draft()->fast_head(e); }
};
} // namespace rdna4

namespace {
using namespace rdna4;

struct Trace {
  bool record;
  std::fstream file;
  std::vector<float> reference = std::vector<float>(VOCAB);
  int steps = 0;

  Trace(bool save, const std::string& path) : record(save) {
    if (save && std::filesystem::exists(path))
      throw std::runtime_error("Choose a new path for the reference trace");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path, std::ios::binary | (save ? std::ios::out : std::ios::in));
  }

  void step(int pos, int token, std::span<const float> scores) {
    if (scores.size() != VOCAB || token < 0 || token >= VOCAB ||
        !std::all_of(scores.begin(), scores.end(), [](float x) { return std::isfinite(x); }))
      throw std::runtime_error("Invalid result at position " + std::to_string(pos));
    ++steps;
    const int head[] = {pos, token};
    constexpr size_t size = VOCAB * sizeof(float);
    if (record) {
      file.write(reinterpret_cast<const char*>(head), sizeof(head));
      file.write(reinterpret_cast<const char*>(scores.data()), size);
      return;
    }
    int expected[2];
    file.read(reinterpret_cast<char*>(expected), sizeof(expected));
    file.read(reinterpret_cast<char*>(reference.data()), size);
    if (expected[0] != pos || expected[1] != token)
      throw std::runtime_error("Position or token mismatch at step " + std::to_string(steps));
    if (std::memcmp(reference.data(), scores.data(), size)) {
      for (int i = 0; i < VOCAB; ++i) {
        if (std::bit_cast<uint32_t>(reference[i]) != std::bit_cast<uint32_t>(scores[i])) {
          std::fprintf(stderr, "position %d, logit %d, reference %a, candidate %a\n",
                       pos, i, reference[i], scores[i]);
          throw std::runtime_error("Bitwise mismatch at step " + std::to_string(steps));
        }
      }
    }
  }

  void ring(const std::vector<uint16_t>& values) {
    const size_t bytes = values.size() * sizeof(uint16_t);
    if (record) file.write(reinterpret_cast<const char*>(values.data()), bytes);
    else {
      std::vector<uint16_t> saved(values.size());
      file.read(reinterpret_cast<char*>(saved.data()), bytes);
      if (saved != values) throw std::runtime_error("Draft KV ring differs");
    }
  }
};

void run(Engine& engine, const Tokenizer& tokenizer, Trace& trace,
         const char* text, int limit, int padded = 0) {
  auto request = json::Value::object();
  auto messages = json::Value::array();
  messages.push_back(json::Value::object({{"role", "user"}, {"content", text}}));
  request.set("messages", std::move(messages));
  auto prompt = tokenizer.encode(render_plain(request), true);
  if (padded > int(prompt.size())) prompt.insert(prompt.begin() + 1, padded - prompt.size(), 954);
  engine.clear_prefix_ckpt();
  engine.reset();
  int n = int(prompt.size()), chunk = 0;
  for (int i = 0; i < n; i += chunk) {
    chunk = std::min(engine.config().max_t, n - i);
    engine.forward_tokens(prompt.data() + i, chunk, i);
  }
  std::vector<float> scores(VOCAB);
  engine.compute_logits_last(chunk, scores.data());
  int token = engine.argmax_last(chunk);
  trace.step(n - 1, token, scores);
  int count = 1;
  for (; count < limit && !is_stop_token(token); ++count) {
    const int pos = n + count - 1;
    token = engine.decode1(token, pos, scores.data());
    trace.step(pos, token, scores);
  }
  std::printf("[TRACE] prompt=%d generated=%d last=%d stop=%d\n", n, count, token, is_stop_token(token));
}

// Advance a single deterministic prefix once, independent of previous picks.
// Exercise the graph at the requested positions, including the first key of
// a new page and the neighbors of the logical and physical window edges.
void trace_long_decode(Engine& engine, Trace& trace) {
  std::vector<int> ids(145409);
  for (int i = 0; i < int(ids.size()); ++i) ids[i] = 256 + (7919 * i) % 100000;
  std::vector<float> scores(VOCAB);
  engine.clear_prefix_ckpt();
  engine.reset();
  int pos = 0;
  for (int target : {0, 255, 256, 2040, 2047, 2048, 2303, 2304, 16384, 81920, 145408}) {
    while (pos < target) {
      int n = std::min(engine.config().max_t, target - pos);
      engine.forward_tokens(ids.data() + pos, n, pos);
      pos += n;
    }
    int token = engine.decode1(ids[pos], pos, scores.data());
    trace.step(pos, token, scores);
    std::printf("[DECODE] pos=%d token=%d\n", pos, token);
    ++pos;
  }
}

// Cover generic prompt tails and cross both window boundaries with verify16.
// The default decode trace covers the specialized one-token kernels.
void trace_attention(Engine& engine, Trace& trace) {
  constexpr int tail = 15 * 16 / 2;  // One chunk of each width from 1 through 15.
  std::vector<int> ids(WINP + 32);
  for (int i = 0; i < int(ids.size()); ++i) ids[i] = 256 + (7919 * i) % 100000;
  std::vector<float> scores(VOCAB), batch(16 * VOCAB);
  for (int start : {0, WIN - 8 - tail, WINP - 8 - tail}) {
    engine.clear_prefix_ckpt();
    engine.reset();
    int pos = 0;
    while (pos < start) {
      int n = std::min(engine.config().max_t, start - pos);
      engine.forward_tokens(ids.data() + pos, n, pos);
      pos += n;
    }
    auto prompt_chunk = [&](int n) {
      engine.forward_tokens(ids.data() + pos, n, pos);
      pos += n;
      engine.compute_logits_last(n, scores.data());
      trace.step(pos - 1, engine.argmax_last(n), scores);
    };
    for (int n = 1; n <= 15; ++n) prompt_chunk(n);
    int picks[16];
    engine.verify16(ids.data() + pos, pos, picks, batch.data());
    for (int i = 0; i < 16; ++i)
      trace.step(pos + i, picks[i], {batch.data() + i * VOCAB, VOCAB});
    std::printf("[ATTENTION] tails=1..15 verify=%d..%d tail=16\n", pos, pos + 15);
    pos += 16;
    prompt_chunk(16);
  }
}

// Phase 4 only. Commit each verified batch, then prefill the gap to the
// next checkpoint. A single traversal includes growth, wraps, and the
// last legal batch, without timing the full-logit copies.
void trace_verify_sweep(Engine& engine, Trace& trace) {
  std::vector<int> ids(DEFAULT_MAX_CTX);
  for (int i = 0; i < int(ids.size()); ++i) ids[i] = 256 + (7919LL * i) % 100000;
  std::vector<float> scores(16 * VOCAB);
  engine.reset();
  int pos = 0, picks[16];
  for (int target : {0, 25, 249, WIN - 8, WINP - 8, 16384 - 7, 81920, 145408,
                     145408 + 25, DEFAULT_MAX_CTX - 16}) {
    while (pos < target) {
      int n = std::min(engine.config().max_t, target - pos);
      engine.forward_tokens(ids.data() + pos, n, pos);
      pos += n;
    }
    engine.verify16(ids.data() + pos, pos, picks, scores.data());
    for (int i = 0; i < 16; ++i)
      trace.step(pos + i, picks[i], {scores.data() + i * VOCAB, VOCAB});
    std::printf("[VERIFY16] %d..%d\n", pos, pos + 15);
    pos += 16;
  }
}

void check_compact(Engine& e, int pos, const int* ids, const std::vector<float>& logits,
                   topk::Batch* batch) {
  std::memset(&batch->row[0], 0xa5, sizeof(topk::Row));
  auto guard = batch->row[0];
  if (!e.draft()->propose_tree(e, ids[0], pos, batch) ||
      std::memcmp(&guard, &batch->row[0], sizeof guard))
    throw std::runtime_error("Compact proposal unavailable or overwrote row zero");
  std::vector<float> raw(15*VOCAB);
  CK_HIP(hipMemcpy(raw.data(), e.d_logits_batch()+VOCAB, raw.size()*sizeof(float), hipMemcpyDeviceToHost));
  if (std::memcmp(raw.data(), logits.data()+VOCAB, raw.size()*sizeof(float)))
    throw std::runtime_error("Compact proposal changed full logits at " + std::to_string(pos));
  std::vector<int> order(VOCAB);
  std::iota(order.begin(), order.end(), 0);
  for (int r = 1; r <= 15; ++r) {
    auto* scores = logits.data()+r*VOCAB;
    std::partial_sort(order.begin(), order.begin()+topk::keep, order.end(), [&](int a, int b) {
      return topk::key(scores[a], a) > topk::key(scores[b], b);
    });
    const auto& row = batch->row[r];
    topk::Entry actual[topk::width];
    for (int j = 0; j < topk::width; ++j) actual[j] = row.load(j);
    std::sort(std::begin(actual), std::end(actual), [](auto a, auto b) {
      return topk::key(a.raw, a.id) > topk::key(b.raw, b.id);
    });
    bool match = ids[r] == order[0] && !std::memcmp(&row.excluded, scores+order[topk::width], sizeof(float));
    for (int j = 0; j < topk::width; ++j)
      match &= actual[j].id == order[j] && !std::memcmp(&actual[j].raw, scores+order[j], sizeof(float));
    if (!match) throw std::runtime_error("Compact top-128/rank-129 mismatch at " + std::to_string(pos+r));
  }
}

// Compare every word, including uncommitted rows. Reset to the identical
// pre-injection state before each run. Do the real commit last.
void check_inject(Engine& e, int pos, int n) {
  auto& d = *e.draft();
  using Planes = std::vector<std::vector<uint16_t>>;
  Planes k, v, ref_k, ref_v, got_k, got_v;
  CK_HIP(hipStreamSynchronize(e.stream()));
  d.save_kv_to_host(k,v);
  for (int start : {0, 2063, 294896, pos}) {
    d.restore_kv_from_host(k,v);
    DraftSweep::sequential(e, start, n);
    d.save_kv_to_host(ref_k,ref_v);
    d.restore_kv_from_host(k,v);
    d.inject(e, start, n);
    CK_HIP(hipStreamSynchronize(e.stream()));
    d.save_kv_to_host(got_k,got_v);
    for (int layer = 0; layer < 5; ++layer) for (int slot = 0; slot < 2064; ++slot) {
      bool written = (slot + 2064 - start%2064)%2064 < n;
      auto equal = [&](const Planes& actual, const Planes& ref, const Planes& before) {
        auto* row = actual[layer].data()+slot*1024;
        return !std::memcmp(row, ref[layer].data()+slot*1024, 2048) &&
               (written || !std::memcmp(row, before[layer].data()+slot*1024, 2048));
      };
      if (!equal(got_k,ref_k,k) || !equal(got_v,ref_v,v))
        throw std::runtime_error("Draft KV mismatch T=" + std::to_string(n) + " pos=" + std::to_string(start) +
                                 " layer=" + std::to_string(layer) + " slot=" + std::to_string(slot));
    }
  }
}

// Phase 2 only. Force every commit width, crossing the 2064-row ring in
// the middle of a partial commit. Compare all 15 proposal rows before the
// teacher reuses its logits buffer, then the teacher scores and final rings.
void trace_draft(Engine& engine, Trace& trace) {
  auto& draft = *engine.draft();
  topk::Batch* out = nullptr;
  if (DraftSweep::supported(engine))
    CK_HIP(hipHostMalloc(reinterpret_cast<void**>(&out), sizeof(*out), hipHostMallocDefault));
  std::unique_ptr<topk::Batch, decltype(&hipHostFree)> pinned(out, hipHostFree);
  constexpr int start = WIN + 16 - 32;
  std::vector<int> prompt(start);
  for (int i = 0; i < start; ++i) prompt[i] = 256 + (7919 * i) % 100000;
  engine.reset();
  for (int p = 0; p < start;) {
    int n = std::min(start - p, engine.config().max_t);
    engine.forward_tokens(prompt.data() + p, n, p);
    draft.inject(engine, p, n);
    p += n;
  }
  int ids[16] = {954}, picks[16], pos = start;
  std::vector<float> logits(16 * VOCAB);
  for (int n = 1; n <= 16; ++n) {
    draft.propose(engine, ids[0], pos, ids + 1);
    CK_HIP(hipMemcpy(logits.data(), engine.d_logits_batch(), logits.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int i = 1; i < 16; ++i) trace.step(pos+i, ids[i], {logits.data()+i*VOCAB, VOCAB});
    if (out) check_compact(engine, pos, ids, logits, out);
    engine.verify16(ids, pos, picks, logits.data());
    for (int i = 0; i < 16; ++i) trace.step(pos+i, picks[i], {logits.data()+i*VOCAB, VOCAB});
    if (out) check_inject(engine, pos, n);
    else draft.inject(engine, pos, n);
    ids[0] = picks[n-1];
    pos += n;
  }
  CK_HIP(hipStreamSynchronize(engine.stream()));
  std::vector<std::vector<uint16_t>> keys, values;
  draft.save_kv_to_host(keys, values);
  for (const auto& k : keys) trace.ring(k);
  for (const auto& v : values) trace.ring(v);
  if (out) std::puts("[DRAFT] compact logits, IDs, rank 129 and sequential KV T=1..16 incl. wraps matched");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    bool decode = false, long_decode = false, attention = false, sweep = false, graphs = true;
    EngineConfig config;
    for (int i = 5; i < argc; ++i) {
      if (!std::strcmp(argv[i], "--decode")) decode = true;
      else if (!std::strcmp(argv[i], "--long")) long_decode = true;
      else if (!std::strcmp(argv[i], "--attention")) attention = true;
      else if (!std::strcmp(argv[i], "--verify-sweep")) sweep = true;
      else if (!std::strcmp(argv[i], "--no-graphs")) graphs = false;
      else if (!std::strcmp(argv[i], "--weight-delta") && i+1 < argc) config.weight_delta_path = argv[++i];
      else if (!std::strcmp(argv[i], "--draft-sweep") && i+1 < argc) config.draft_path = argv[++i];
      else throw std::runtime_error("Unrecognized option: " + std::string(argv[i]));
    }
    if (argc < 5 || (long_decode && !decode) || decode + attention + sweep + !config.draft_path.empty() > 1 ||
        (std::strcmp(argv[3], "--record") && std::strcmp(argv[3], "--compare"))) {
      std::fprintf(stderr, "Usage: check_decode MODEL.gguf KERNELS.hsaco --record|--compare TRACE [--weight-delta PATCH] [--no-graphs] [--decode [--long]|--attention|--verify-sweep|--draft-sweep DRAFT]\n");
      return 2;
    }
    config.model_dir = argv[1];
    config.hsaco_path = argv[2];
    config.use_spec = false;
    config.use_graphs = graphs;
    Tokenizer tokenizer;
    std::string error;
    auto path = std::filesystem::path(config.model_dir).parent_path() / "tokenizer.json";
    if (!tokenizer.load(path.string(), &error)) throw std::runtime_error(error);
    Engine engine;
    if (!engine.init(config, &error)) throw std::runtime_error(error);
    Trace trace(!std::strcmp(argv[3], "--record"), argv[4]);
    if (!config.draft_path.empty()) {
      trace_draft(engine, trace);
    } else if (sweep) {
      trace_verify_sweep(engine, trace);
    } else if (attention) {
      trace_attention(engine, trace);
    } else if (long_decode) {
      trace_long_decode(engine, trace);
    } else {
      run(engine, tokenizer, trace,
          "Write a scene in literary prose about a lighthouse keeper restoring a map after a storm. "
          "Keep the details concrete, vary sentence length, avoid headings and lists, and write at least 600 words.", 256);
      run(engine, tokenizer, trace, "What is 17 times 12 minus 49? Return just the integer.", 64);
      run(engine, tokenizer, trace, "Implement a stable merge sort in Python. Include one test.", 128);
      run(engine, tokenizer, trace, "Describe a city at night.", 32, 257);
      // Cross the sliding window, the physical ring and the first full KV growth.
      run(engine, tokenizer, trace, "Write three paragraphs about a steam engine.", 40, WIN - 1);
      run(engine, tokenizer, trace, "Explain the water cycle in detail.", 40, WINP - 1);
      run(engine, tokenizer, trace, "Explain how to build a mechanical clock.", 40, 16369);
    }
    if (!trace.record && trace.file.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("Trailing records in reference trace");
    trace.file.close();
    std::printf("[%s] %d token IDs and %d FP32 logits per step\n",
                trace.record ? "RECORDED" : "BITWISE MATCH", trace.steps, VOCAB);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[ERROR] %s\n", e.what());
    return 1;
  }
}
