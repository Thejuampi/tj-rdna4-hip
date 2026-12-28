// Record or replay the full vector of next-token scores with an independent build.
// The host copy on every step is intentional. Do not time this test.
#include "chat_template.h"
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
#include <stdexcept>
#include <string>
#include <vector>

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

  void step(int pos, int token, const std::vector<float>& scores) {
    if (token < 0 || token >= VOCAB ||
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
}  // namespace

int main(int argc, char** argv) {
  try {
    if ((argc != 5 && argc != 6) || (argc == 6 && std::strcmp(argv[5], "--no-graphs")) ||
        (std::strcmp(argv[3], "--record") && std::strcmp(argv[3], "--compare"))) {
      std::fprintf(stderr, "Usage: check_decode MODEL.gguf KERNELS.hsaco --record|--compare TRACE [--no-graphs]\n");
      return 2;
    }
    EngineConfig config;
    config.model_dir = argv[1];
    config.hsaco_path = argv[2];
    config.use_spec = false;
    config.use_graphs = argc == 5;
    Tokenizer tokenizer;
    std::string error;
    auto path = std::filesystem::path(config.model_dir).parent_path() / "tokenizer.json";
    if (!tokenizer.load(path.string(), &error)) throw std::runtime_error(error);
    Engine engine;
    if (!engine.init(config, &error)) throw std::runtime_error(error);
    Trace trace(!std::strcmp(argv[3], "--record"), argv[4]);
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
