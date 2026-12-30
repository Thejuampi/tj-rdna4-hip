// Cold vs restored prefill for two conversations on one resident Glimmer model.
#include "chat_template.h"
#include "engine.h"
#include "tokenizer.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace rdna4;
using Tokens = std::vector<int>;

int checkpoint(int length) { return (length - 1) / PAGE_TOKENS * PAGE_TOKENS; }

Tokens prompt(const Tokenizer& tok, int length, const std::string& topic) {
  auto req = json::Value::object();
  auto messages = json::Value::array();
  messages.push_back(json::Value::object({{"role", "user"}, {"content",
      "The following entries describe " + topic + ".\n[[NOTES]]\n"
      "Write three paragraphs explaining how the expedition changed over time."}}));
  req.set("messages", std::move(messages));
  const auto text = render_plain(req, false);
  constexpr std::string_view marker_text = "[[NOTES]]";
  const auto marker = text.find(marker_text);
  if (marker == std::string::npos) throw std::runtime_error("Missing notes placeholder");
  auto ids = tok.encode(text.substr(0, marker), true);
  auto tail = tok.encode(text.substr(marker + marker_text.size()));
  if (ids.size() + tail.size() >= size_t(length)) throw std::runtime_error("Prompt too short");
  const auto line = tok.encode("At sunrise the crew checked the charts, repaired the damaged "
                               "equipment and entered their observations in the field journal.\n");
  if (line.empty()) throw std::runtime_error("Tokenizer returned no text");
  while (ids.size() + tail.size() < size_t(length)) {
    size_t count = std::min(line.size(), length - ids.size() - tail.size());
    ids.insert(ids.end(), line.begin(), line.begin() + count);
  }
  ids.insert(ids.end(), tail.begin(), tail.end());
  return ids;
}

struct Result {
  Tokens ids;
  std::vector<float> logits = std::vector<float>(VOCAB);
  double first_ms = -1;
  int cached = 0;
};

Result run(Engine& engine, const Tokens& prompt, const std::string& name, int minimum = 0) {
  Result result;
  GenRequest req;
  req.external = true;
  req.prompt_ids = prompt;
  req.max_new = 6;
  req.allow_cycle_escape = false;
  double start;
  req.on_token = [&](int) {
    if (result.first_ms < 0) {
      // The first callback runs after argmax_last synchronizes and before decode.
      // Include cache selection and restoration, exclude this test-only readback.
      result.first_ms = now_ms() - start;
      CK_HIP(hipMemcpy(result.logits.data(), engine.d_logits_batch(),
                       VOCAB * sizeof(float), hipMemcpyDeviceToHost));
    }
    return true;
  };
  start = now_ms();
  auto response = engine.generate(req);
  result.ids = std::move(response.out_ids);
  result.cached = response.cached_tokens;
  if (result.cached < minimum || (!minimum && result.cached) || result.cached >= int(prompt.size()))
    throw std::runtime_error(name + " cached " + std::to_string(result.cached) +
                             ", expected " + (minimum ? "at least " : "") + std::to_string(minimum));
  if (result.ids.size() != size_t(req.max_new) || result.first_ms < 0 ||
      response.aborted_cycle || response.escapes ||
      !std::all_of(result.logits.begin(), result.logits.end(), [](float v) { return std::isfinite(v); }))
    throw std::runtime_error(name + " invalid or incomplete generation");
  if (!engine.config().draft_path.empty() && !engine.has_draft())
    throw std::runtime_error(name + " lost the draft");
  return result;
}

void same(const Result& reference, const Result& actual, const std::string& name) {
  for (int i = 0; i < VOCAB; ++i)
    if (std::bit_cast<uint32_t>(reference.logits[i]) != std::bit_cast<uint32_t>(actual.logits[i]))
      throw std::runtime_error(name + " first differing logit " + std::to_string(i));
  if (reference.ids != actual.ids) throw std::runtime_error(name + " generated different IDs");
}

// Run each half in a separate process. Reuse the normal external generation
// path, including draft injection, prefix selection, and the first-token clock.
void restart(Engine& engine, const Tokenizer& tok, int n, const std::string& file, bool record) {
  auto ids = prompt(tok, n, "a survey of the islands");
  auto result = run(engine, ids, record ? "cold" : "disk", record ? 0 : checkpoint(n));
  engine.shutdown();
  auto transfer = [](auto& stream, Result& r) {
    auto block = [&](void* data, size_t bytes) {
      if constexpr (std::is_same_v<std::remove_reference_t<decltype(stream)>, std::ofstream>)
        stream.write(static_cast<const char*>(data), bytes);
      else stream.read(static_cast<char*>(data), bytes);
    };
    block(&r.first_ms, sizeof(r.first_ms));
    block(r.ids.data(), 6 * sizeof(int));
    block(r.logits.data(), VOCAB * sizeof(float));
    if (!stream) throw std::runtime_error("restart reference I/O failed");
  };
  if (record) {
    std::ofstream out(file, std::ios::binary);
    transfer(out, result);
    out.close();
    if (!out) throw std::runtime_error("restart reference close failed");
    std::printf("[DISK COLD] tokens=%d cached=0 TTFT_ms=%.2f\n", n, result.first_ms);
  } else {
    Result reference;
    reference.ids.resize(6);
    std::ifstream in(file, std::ios::binary);
    transfer(in, reference);
    if (in.peek() != EOF) throw std::runtime_error("wrong restart reference length");
    same(reference, result, "disk restart");
    std::printf("[DISK PASS] tokens=%d cached=%d exact_logits=%d exact_ids=6 "
                "cold_ms=%.2f restored_ms=%.2f speedup=%.2fx\n", n, result.cached, VOCAB,
                reference.first_ms, result.first_ms, reference.first_ms / result.first_ms);
  }
}

void check(Engine& engine, const Tokenizer& tok, int n) {
  const int ca = checkpoint(n), m = ca + PAGE_TOKENS + 37, cb = checkpoint(m);
  auto a = prompt(tok, n, "a voyage through drifting sea ice");
  auto b = prompt(tok, m, "an ascent of the northern ridge");
  auto cold = [&](const Tokens& ids, const char* name) {
    engine.clear_prefix_ckpt();
    engine.reset();
    return run(engine, ids, name);
  };

  auto a0 = cold(a, "A");
  auto b0 = run(engine, b, "B");
  auto a1 = run(engine, a, "A return", ca);
  auto b1 = run(engine, b, "B return", cb);
  auto a2 = run(engine, a, "second A return", ca);
  same(a0, a1, "A return");
  same(b0, b1, "B return");
  same(a0, a2, "second A return");

  // Continue the resident A beyond its aligned checkpoint, then switch away.
  Tokens continued = a;
  continued.insert(continued.end(), a2.ids.begin(), a2.ids.begin() + 5);
  auto extra = tok.encode(" The weather cleared and the expedition left camp before noon.");
  if (extra.empty()) throw std::runtime_error("Tokenizer returned no continuation");
  while (continued.size() < a.size() + 305) continued.insert(continued.end(), extra.begin(), extra.end());
  continued.resize(a.size() + 305);
  auto hot = run(engine, continued, "hot A continuation", ca);
  same(b0, run(engine, b, "second B return", cb), "second B return");
  auto restored = run(engine, continued, "continued A return", ca);

  auto more = tok.encode(" The first sign of the approaching storm was");
  b.insert(b.end(), more.begin(), more.end());
  auto appended = run(engine, b, "B append", cb);
  // The resident request ends *inside* the longer prompt. Its entire short
  // history matches, but the saved B prefix should still win.
  GenRequest short_request;
  short_request.prompt_ids.assign(b.begin(), b.begin() + 192);
  short_request.max_new = 1;
  engine.generate(short_request);
  same(appended, run(engine, b, "return after short request", cb), "return after short request");
  // One changed token before the first checkpoint, identical length and suffix.
  auto edit = a;
  auto& word = edit[PAGE_TOKENS / 2];
  const auto replacement = tok.encode(" compass").at(0);
  word = word == replacement ? tok.encode(" lantern").at(0) : replacement;
  auto edited = run(engine, edit, "early edit");

  same(cold(continued, "cold continued A"), restored, "continued A return");
  same(cold(b, "cold appended B"), appended, "B append");
  same(cold(edit, "cold edit"), edited, "early edit");
  same(cold(a, "repeat cold A"), a0, "repeat cold A");
  std::printf("[CHAT SWITCH PASS] draft=%d A=%d B=%d cached=%d/%d "
              "TTFT_ms cold=%.2f/%.2f restored=%.2f/%.2f repeat_A=%.2f "
              "continuation_cached=%d/%d append_cached=%d edit_cached=%d "
              "exact_first_logits=%d generated_ids=6\n",
              engine.has_draft(), n, m, a1.cached, b1.cached, a0.first_ms, b0.first_ms,
              a1.first_ms, b1.first_ms, a2.first_ms, hot.cached, restored.cached, appended.cached, edited.cached, VOCAB);
  if (a1.first_ms >= a0.first_ms || b1.first_ms >= b0.first_ms)
    throw std::runtime_error("Restoration did not improve both first-token times");
}

void check_long(Engine& engine, const Tokenizer& tok, int n) {
  engine.clear_prefix_ckpt();
  engine.reset();
  auto a = prompt(tok, n, "a survey of the islands");
  auto b = prompt(tok, 543, "an expedition to the high desert");
  auto original = run(engine, a, "long prompt");
  run(engine, b, "short prompt");
  auto restored = run(engine, a, "long return", checkpoint(n));
  same(original, restored, "long return");
  std::printf("[CHAT LONG] tokens=%d cached=%d cold_ms=%.2f restored_ms=%.2f\n",
              n, restored.cached, original.first_ms, restored.first_ms);
}
} // namespace

int main(int argc, char** argv) {
  try {
    EngineConfig config;
    // This diagnostic compares every first-step logit to cold prefill,
    // including continuations containing previously decoded tokens.
    config.cold_prefix_only = true;
    config.model_dir.clear();
    config.hsaco_path.clear();
    int tokens = 4096, long_tokens = 0;
    std::string baseline;
    bool record = false;
    for (int i = 1; i < argc; ++i) {
      std::string key(argv[i]);
      if (++i == argc) throw std::runtime_error("Missing value for " + key);
      if (key == "--model") config.model_dir = argv[i];
      else if (key == "--hsaco") config.hsaco_path = argv[i];
      else if (key == "--draft") config.draft_path = argv[i];
      else if (key == "--weight-delta") config.weight_delta_path = argv[i];
      else if (key == "--kv-cache-dir") config.kv_cache_dir = argv[i];
      else if (key == "--record-cold" || key == "--check-restart") {
        if (!baseline.empty()) throw std::runtime_error("choose one restart phase");
        record = key == "--record-cold";
        baseline = argv[i];
      }
      else if (key == "--tokens") tokens = std::stoi(argv[i]);
      else if (key == "--long-tokens") long_tokens = std::stoi(argv[i]);
      else throw std::runtime_error("Unknown option " + key);
    }
    if (config.model_dir.empty() || config.hsaco_path.empty() ||
        tokens <= PAGE_TOKENS || tokens > config.max_ctx - 512 ||
        (long_tokens && (long_tokens < 1024 || long_tokens > config.max_ctx - 6)))
      throw std::runtime_error("Usage: --model FILE --hsaco FILE [--draft FILE] [--tokens N > 256] [--long-tokens N]");
    if (config.kv_cache_dir.empty() != baseline.empty())
      throw std::runtime_error("--kv-cache-dir needs --record-cold FILE or --check-restart FILE");
    config.use_spec = !config.draft_path.empty();
    Tokenizer tokenizer;
    std::string error;
    auto path = std::filesystem::path(config.model_dir).parent_path() / "tokenizer.json";
    if (!tokenizer.load(path.string(), &error)) throw std::runtime_error(error);
    Engine engine;
    if (!engine.init(config, &error)) throw std::runtime_error(error);
    if (!baseline.empty()) {
      restart(engine, tokenizer, tokens, baseline, record);
      return 0;
    }
    check(engine, tokenizer, tokens);
    if (long_tokens) check_long(engine, tokenizer, long_tokens);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[CHAT SWITCH FAIL] %s\n", e.what());
    return 1;
  }
}
