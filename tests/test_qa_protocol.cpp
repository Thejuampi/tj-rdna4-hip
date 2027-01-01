// CPU only. Link server.cpp, chat_template.cpp, sampler.cpp and tokenizer.cpp.
// Pass the local Muse-Glimmer-1.5 tokenizer.json as the sole argument.
#include "chat_template.h"
#include "chat_turn.h"
#include "server.h"
#include "tokenizer.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

void test_server_hardening(const rdna4::Tokenizer& tok);

namespace {
using namespace rdna4;
using V = json::Value;
using IDs = std::vector<int>;

#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #x); } while (0)

Tokenizer tok;
int requests = 0;

V request(std::string_view level = {}, int limit = 4096) {
  auto req = json::parse(R"({"messages":[{"role":"user","content":"2+2?"}]})");
  if (!level.empty()) req.set("reasoning_effort", level);
  req.set("max_tokens", limit);
  return req;
}

const V& field(const V& obj, std::string_view key) {
  const auto* v = obj.get(key);
  if (!v) throw std::runtime_error("missing field " + std::string(key));
  return *v;
}

const V& only(const V& arr) {
  CHECK(arr.is_array() && arr.size() == 1);
  return arr.as_array().front();
}

void append(IDs& dst, const IDs& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

IDs header(std::string_view name, bool tools = false) {
  return tok.encode(std::string(tools ? "=" : " to=") + std::string(name) + "<|message|>");
}

IDs message(std::string_view name, const IDs& body, int stop, bool tools = false) {
  auto ids = header(name, tools);
  append(ids, body);
  if (stop >= 0) ids.push_back(stop);
  return ids;
}

IDs thought(std::string text) { return message("self", tok.encode(text), STOP_EOM); }
IDs answer(std::string text) { return message("user", tok.encode(text), STOP_EOT); }

void check_utf8(std::string_view s) {
  if (s.empty()) return;
  CHECK(MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0) > 0);
  CHECK(s.find("\xef\xbf\xbd") == s.npos);
}

struct Step {
  IDs tokens;
  bool cycle = false;
  bool rewind = false;
  Step(IDs ids, bool abort = false, bool backtrack = false)
      : tokens(std::move(ids)), cycle(abort), rewind(backtrack) {}
};

struct Trace {
  IDs prompt, output, choices;
  int limit;
  bool direct;
  bool cut = false;
};

// Script only model decisions. Use the production BPE, constraints, request
// handler, budget callback, rewinds, response formatting and SSE framing.
struct Scripted final : ModelSession {
  std::vector<Step> steps;
  std::vector<Trace> calls;
  int context = 65536;
  std::string fallback = "high";
  std::string wire, failure;
  bool projected = false;
  bool vision_available = true;
  std::shared_ptr<ProjectedImage> image = std::make_shared<ProjectedImage>();

  explicit Scripted(std::vector<Step> script) : steps(std::move(script)) {}

  IDs encode(const std::string& text, bool bos) const override { return tok.encode(text, bos); }
  std::string decode(const IDs& ids, bool skip) const override { return tok.decode(ids, skip); }
  bool has_projector() const override { return vision_available; }
  bool prepare_multimodal(const RenderedPrompt& prompt, const std::vector<MultimodalImageInput>& images,
                          EncodedPrompt& out, std::string&, bool&, const VisionReporter& report) override {
    CHECK(images.size() == 1 && prompt.sites.size() == 1);
    if (report) {
      CHECK(report({VisionProgress::Offload}));
      CHECK(report({VisionProgress::Load}));
      CHECK(report({VisionProgress::Encode, 1, 1}));
      CHECK(report({VisionProgress::Restore}));
      CHECK(report({VisionProgress::Ready}));
    }
    const auto site = prompt.sites[0];
    CHECK(prompt.text.substr(site.byte_begin, site.byte_end - site.byte_begin) == media_marker());
    out.ids = tok.encode(prompt.text.substr(0, site.byte_begin), true);
    out.image_spans.push_back({static_cast<uint32_t>(out.ids.size()), 1, 0, image});
    out.ids.push_back(kImageRow);
    append(out.ids, tok.encode(prompt.text.substr(site.byte_end)));
    projected = true;
    return true;
  }

  GenResult generate(GenRequest gen) override {
    const size_t round = calls.size();
    CHECK(round < steps.size());
    CHECK(gen.external == (round == 0));
    CHECK(gen.allow_cycle_escape && gen.on_token && gen.on_rewind);
    CHECK(gen.max_new > 0 && gen.prompt_ids.size() + gen.max_new <= static_cast<size_t>(context));
    if (projected) {
      CHECK(gen.image_spans.size() == 1 && gen.image_spans[0].image == image);
      CHECK(gen.prompt_ids.at(gen.image_spans[0].begin) == kImageRow);
    } else {
      CHECK(gen.image_spans.empty());
      CHECK(std::find(gen.prompt_ids.begin(), gen.prompt_ids.end(), kImageRow) == gen.prompt_ids.end());
    }
    if (gen.on_prefill) {
      CHECK(round == 0);
      const int n = static_cast<int>(gen.prompt_ids.size());
      if (!gen.on_prefill(n, n, 11, n - 11, 102.0)) return {};
    }
    const auto& step = steps[round];
    Trace trace{gen.prompt_ids, {}, {}, gen.max_new, !gen.allowed_fn};
    const bool tool_prompt = tok.decode(gen.prompt_ids).ends_with("<|start|>assistant to");
    const auto sep = std::find(step.tokens.begin(), step.tokens.end(), 200023);
    const size_t header_size = trace.direct ? 0 : static_cast<size_t>(sep - step.tokens.begin()) + 1;
    CHECK(trace.direct || sep != step.tokens.end());
    bool rewound = false;
    for (int token : step.tokens) {
      if (trace.output.size() == static_cast<size_t>(gen.max_new)) break;
      const auto* allowed = gen.allowed_fn ? gen.allowed_fn(trace.output) : nullptr;
      if (trace.output.size() < header_size) {
        CHECK(allowed && std::find(allowed->begin(), allowed->end(), token) != allowed->end());
        if (trace.output.size() == (tool_prompt ? 0u : 1u)) trace.choices = *allowed;
      } else {
        CHECK(!allowed);
      }
      if (step.rewind && !rewound && trace.output.size() == header_size + 1) {
        // The kept output ends in the first part of a multi-byte character.
        CHECK(gen.on_token(tok.encode(std::string(1, char(0x80))).at(0)));
        gen.on_rewind(trace.output.size());
        rewound = true;
      }
      trace.output.push_back(token);
      if (!gen.on_token(token)) {
        trace.cut = true;
        break;
      }
      if (is_stop_token(token)) break;
    }
    CHECK(!step.rewind || rewound);
    GenResult result;
    result.out_ids = trace.output;
    result.prompt_tokens = static_cast<int>(trace.prompt.size());
    result.cached_tokens = round ? result.prompt_tokens - 3 : 11;
    result.prefill_ms = 4.0 + round;
    result.decode_ms = 2.0;
    result.spec_accepted = 1;
    result.aborted_cycle = step.cycle;
    result.escapes = rewound ? 1 : 0;
    calls.push_back(std::move(trace));
    return result;
  }

  void run(V req, bool stream, int status = 200) {
    ++requests;
    req.set("stream", stream);
    ServerCallbacks cb;
    cb.default_reasoning_effort = fallback;
    RegisteredModelInfo model;
    model.id = "qa";
    model.context_length = context;
    model.has_projector = has_projector();
    cb.models.push_back(model);
    cb.with_model = [&](std::string_view id, const auto& use, std::string&) {
      CHECK(id == "qa");
      try { use(*this); }
      catch (const std::exception& e) { failure = e.what(); throw; }
      return true;
    };
    HttpServer server(std::move(cb));
    server.chat_completions(json::dumps_compact(req), [&](std::string_view bytes) {
      wire.append(bytes);
      return true;
    });
    if (status == 200 && !failure.empty() && wire.find("\"error\"") == wire.npos)
      throw std::runtime_error(failure);
    CHECK(wire.starts_with("HTTP/1.1 " + std::to_string(status) + " "));
    CHECK(calls.size() == steps.size());
    CHECK(wire.find("HTTP/1.1", 1) == wire.npos);
    check_utf8(wire);
  }
};

struct Reply {
  std::string reasoning, content, finish;
  V usage, call;
  V::Array calls;
  int text_frames = 0;
  std::vector<std::string> vision;
};

Reply response(Scripted& model, const V& req, bool stream) {
  model.run(req, stream);
  const auto& wire = model.wire;
  const auto split = wire.find("\r\n\r\n");
  CHECK(split != wire.npos);
  auto body = std::string_view(wire).substr(split + 4);
  Reply r;
  if (stream) {
    CHECK(wire.find("Content-Type: text/event-stream") < split);
    bool role = false, done = false;
    while (!body.empty()) {
      auto end = body.find("\n\n");
      CHECK(end != body.npos && body.starts_with("data: "));
      auto frame = body.substr(6, end - 6);
      body.remove_prefix(end + 2);
      check_utf8(frame);
      if (frame == "[DONE]") {
        CHECK(body.empty() && !r.finish.empty());
        done = true;
        break;
      }
      auto pkt = json::parse(frame);
      CHECK(pkt.get_str("object") == "chat.completion.chunk");
      if (field(pkt, "choices").empty()) {
        CHECK(!r.finish.empty() && r.usage.is_null());
        r.usage = field(pkt, "usage");
        continue;
      }
      CHECK(r.finish.empty());
      const auto& choice = only(field(pkt, "choices"));
      const auto& d = field(choice, "delta");
      if (auto p = pkt.get("vision_progress")) {
        CHECK(!role && d.empty() && !pkt.contains("prefill_progress"));
        r.vision.push_back(p->get_str("phase"));
        continue;
      }
      if (!role) {
        CHECK(d.get_str("role") == "assistant");
        role = true;
      } else CHECK(!d.contains("role"));
      CHECK(!(d.contains("reasoning_content") && d.contains("content")));
      for (const auto* key : {"reasoning_content", "content"}) {
        if (const auto* v = d.get(key)) {
          CHECK(v->is_string() && !v->empty());
          check_utf8(v->as_string());
          (key[0] == 'r' ? r.reasoning : r.content).append(v->as_string());
          ++r.text_frames;
        }
      }
      if (auto* calls = d.get("tool_calls")) {
        for (const auto& call : calls->as_array()) {
          CHECK(call.get_int("index", -1) == static_cast<int>(r.calls.size()));
          r.calls.push_back(call);
        }
      }
      r.finish = choice.get_str("finish_reason");
      if (!r.finish.empty() && pkt.get("usage")) r.usage = field(pkt, "usage");
    }
    CHECK(done && role);
  } else {
    CHECK(wire.find("Content-Type: application/json") < split);
    CHECK(wire.find("Content-Length: " + std::to_string(body.size()) + "\r\n") < split);
    const auto pkt = json::parse(body);
    CHECK(pkt.get_str("object") == "chat.completion");
    const auto& choice = only(field(pkt, "choices"));
    const auto& msg = field(choice, "message");
    CHECK(msg.get_str("role") == "assistant");
    r.content = msg.get_str("content");
    r.reasoning = msg.get_str("reasoning_content");
    if (const auto* calls = msg.get("tool_calls")) r.calls = calls->as_array();
    r.finish = choice.get_str("finish_reason");
    r.usage = field(pkt, "usage");
  }
  if (!r.calls.empty()) r.call = r.calls.front();
  int total = 0;
  for (const auto& c : model.calls) total += static_cast<int>(c.output.size());
  CHECK(r.usage.get_int("completion_tokens") == total);
  CHECK(r.usage.get_int("prompt_tokens") == static_cast<int64_t>(model.calls.front().prompt.size()));
  CHECK(r.usage.get_int("total_tokens") == r.usage.get_int("prompt_tokens") + total);
  CHECK(r.usage.get_int("muse_cached") == 11);
  CHECK(field(r.usage, "prompt_tokens_details").get_int("cached_tokens") == 11);
  CHECK(r.usage.get_double("muse_prefill_ms") == 4.0);
  CHECK(r.usage.get_double("muse_decode_ms") == 2.0 * model.calls.size());
  CHECK(total <= req.get_int("max_tokens", 65536));
  CHECK(r.reasoning.find("<|") == std::string::npos && r.content.find("<|") == std::string::npos);
  return r;
}

void prompts() {
  // Independently rendered from tokenizer.chat_template in the IQ3_XXS GGUF
  // with Jinja and Hugging Face tokenizers, add_generation_prompt=true, no date.
  const IDs golden{
    200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618, 24227,
    101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300,
    9762, 38, 220, 6506, 1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540, 1217,
    1566, 35538, 341, 7935, 14479, 335, 25, 392, 13929, 811, 1217, 1941, 130639, 26001, 18870, 2467,
    290, 43910, 917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941, 3020, 537, 1867, 7935, 13915,
    335, 25, 392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495,
    537, 113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870,
    537, 10453, 20276, 1574, 15, 14757, 73965, 38, 392, 2540, 706, 392, 13929, 811, 706, 392, 1556,
    4205, 200008, 200022, 1556, 200023, 30, 23, 30, 43, 200008, 200022, 140680
  };
  struct Case { const char* level; int strength; int strength_id; bool direct; };
  for (const Case c : {Case{"",256,6506,false}, {"low",8,36,false}, {"minimal",8,36,false},
                       {"medium",32,1271,false}, {"high",256,6506,false}, {"xhigh",512,14274,false},
                       {"max",512,14274,false}, {"off",8,36,true}, {"none",8,36,true}}) {
    auto expected = golden;
    expected[35] = c.strength_id;
    if (c.direct) append(expected, {328,76976,200023});
    const auto req = request(c.level);
    const auto rendered = render_plain(req);
    CHECK(rendered.find("Reasoning strength: " + std::to_string(c.strength) + ".") != rendered.npos);
    CHECK(tok.encode(rendered, true) == expected);
    CHECK(render_plain_multimodal(req).text == rendered);
    const auto nested = V::object({{"messages", field(req, "messages")}, {"reasoning", V::object({{"effort", c.level}})}});
    CHECK(render_plain(nested) == rendered);
  }
  for (const auto* s : {"low","medium","high","xhigh"}) CHECK(valid_default_effort(s));
  // Pi can send content parts even on text-only turns. Enabling image input
  // must leave both the xhigh prompt and the reasoning handoff unchanged.
  auto parts = json::parse(R"({"messages":[{"role":"user","content":[{"type":"text","text":"2+"},{"type":"text","text":"2?"}]}]})");
  auto ultra = golden;
  ultra[35] = 14274;
  for (bool stream : {false,true}) {
    Scripted plain({thought("Add"), answer("4")}), capable({thought("Add"), answer("4")});
    plain.vision_available = false;
    plain.fallback = capable.fallback = "xhigh";
    const auto a = response(plain, request(), stream);
    const auto b = response(capable, parts, stream);
    CHECK(!plain.projected && !capable.projected);
    CHECK(a.content == b.content && a.reasoning == b.reasoning && a.finish == b.finish);
    CHECK(plain.calls.size() == 2 && capable.calls.size() == 2);
    CHECK(plain.calls[0].prompt == ultra && capable.calls[0].prompt == ultra);
    CHECK(plain.calls[1].prompt == capable.calls[1].prompt);
  }
  for (const auto* s : {"","off","none","minimal","max","1024"}) CHECK(!valid_default_effort(s));
  CHECK(ServerCallbacks{}.default_reasoning_effort == "high");
  auto req = request();
  req.set("tools", V::array());
  Scripted overridden({answer("4")});
  overridden.fallback = "xhigh";
  CHECK(response(overridden, req, false).content == "4");
  CHECK(overridden.calls[0].prompt == tok.encode(render_plain(request("xhigh")), true));
  req.set("reasoning", V::object({{"effort","medium"}}));
  Scripted nested({answer("4")});
  nested.fallback = "low";
  CHECK(response(nested, req, true).content == "4");
  CHECK(nested.calls[0].prompt == tok.encode(render_plain(request("medium")), true));
  req.set("reasoning_effort", "high");
  CHECK(render_plain(req) == render_plain(request("high")));
  const auto explicit_strength = json::parse(R"({"messages":[{"role":"system","content":"Reasoning effort: 32."},{"role":"user","content":"2+2?"}],"reasoning_effort":"xhigh"})");
  CHECK(render_plain(explicit_strength) == render_plain(request("medium")));
  Scripted bad({});
  bad.run(request("unsupported"), true, 400);
  CHECK(bad.wire.find("text/event-stream") == bad.wire.npos);
  std::puts("PASS prompt token IDs, aliases, default overrides, invalid effort");
}

void check_handoff(const Scripted& m, size_t round, bool forced = false, bool tools = false) {
  const auto& before = m.calls.at(round);
  IDs expected = before.prompt;
  append(expected, before.output);
  if (forced) expected.push_back(STOP_EOM);
  append(expected, tools ? IDs{200022,140680,328} : IDs{200022,140680});
  CHECK(m.calls.at(round + 1).prompt == expected);
}

void plain_turns() {
  for (bool stream : {false,true}) {
    Scripted m({thought("First"), thought("Second"), answer("4")});
    const auto r = response(m, request(), stream);
    CHECK(r.reasoning == "First\nSecond" && r.content == "4" && r.finish == "stop");
    CHECK(m.calls[0].prompt == tok.encode(render_plain(request()), true));
    CHECK(m.calls[0].choices == IDs({76976,19669}));
    check_handoff(m, 0);
    check_handoff(m, 1);
    auto multimodal = json::parse(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoA"}},{"type":"text","text":"2+2?"}]}]})");
    Scripted mm({thought("Inspect"), answer("4")});
    CHECK(response(mm, multimodal, stream).content == "4" && mm.projected);
    CHECK(mm.wire.find("vision_progress") == std::string::npos);
    auto reporting = multimodal;
    reporting.set("vision_progress", true);
    Scripted tracked({thought("Inspect"), answer("4")});
    auto tracked_reply = response(tracked, reporting, stream);
    CHECK(tracked_reply.content == "4");
    if (stream) {
      const std::vector<std::string> expected{"offload","load","encode","restore","ready"};
      CHECK(tracked_reply.vision == expected);
    } else CHECK(tracked_reply.vision.empty());
    check_handoff(mm, 0);
    // The on-demand session has no persistent projector. Only the actual
    // image rows distinguish this turn from a shareable text request.
    mm.vision_available = false;
    EncodedPrompt mixed{{3, kImageRow, 4}, {{1, 1, 0, mm.image}}};
    ChatTurn image_turn(mm, std::move(mixed), multimodal, mm.context, 128, {}, {});
    auto demand = image_turn.demand();
    CHECK(demand.protect_draft && demand.exclusive && !demand.prompt_data);
    ChatTurn text_turn(mm, EncodedPrompt{{3, 4}, {}}, multimodal, mm.context, 128, {}, {});
    demand = text_turn.demand();
    CHECK(!demand.protect_draft && !demand.exclusive && demand.prompt_data);
    for (auto level : {"none","off"}) {
      Scripted off({tok.encode("OK<|eot|>")});
      auto direct = response(off, request(level, 2), stream);
      CHECK(off.calls[0].direct && direct.content == "OK" && direct.reasoning.empty());
      CHECK(direct.finish == "stop");
    }
    for (int limit : {1, 2, 3, 4, 5}) {
      Scripted tiny({limit < 4 ? IDs{32,32,32} : message("user", {32,32}, -1)});
      auto t = response(tiny, request("high", limit), stream);
      CHECK(!t.content.empty() && t.finish == "length");
      CHECK(t.usage.get_int("completion_tokens") == limit);
      CHECK(tiny.calls[0].direct == (limit < 4));
    }
    Scripted full({});
    full.context = static_cast<int>(tok.encode(render_plain(request()), true).size()) + 3;
    full.run(request(), stream, 400);
  }
  std::puts("PASS native self/self/user, image spans, direct off, tiny limits, context rejection");
}

IDs long_thought(int n, bool tools = false) {
  auto ids = header("self", tools);
  std::mt19937 rng(88213);
  while (static_cast<int>(ids.size()) < n) ids.push_back(28 + rng() % 10);
  return ids;
}

IDs byte_ids(std::string_view text) {
  IDs ids;
  for (const char byte : text) {
    auto piece = tok.encode(std::string(1, byte));
    CHECK(piece.size() == 1 && tok.decode(piece) == std::string(1, byte));
    ids.push_back(piece.front());
  }
  return ids;
}

void budgets() {
  struct Row { const char* level; int cap[3]; };
  constexpr int limits[] = {2048,4096,16384};
  const Row rows[] = {
    {"low",{1024,1024,1024}}, {"medium",{1536,2048,2048}}, {"high",{1536,3072,8192}},
    {"",{1536,3072,8192}}, {"xhigh",{1536,3072,12288}}, {"max",{1536,3072,12288}}
  };
  for (const auto& row : rows) {
    for (int i = 0; i < 3; ++i) {
      const int cap = row.cap[i];
      Scripted m({long_thought(cap + 20), answer("4")});
      const auto r = response(m, request(row.level, limits[i]), false);
      CHECK(m.calls[0].cut && static_cast<int>(m.calls[0].output.size()) == cap);
      CHECK(m.calls[1].choices == IDs{76976});
      CHECK(m.calls[1].limit == limits[i] - cap && m.calls[1].limit >= 512);
      CHECK(r.content == "4" && r.finish == "stop" && static_cast<int>(r.reasoning.size()) == cap - 3);
      check_handoff(m, 0, true);
    }
  }
  auto alias = request();
  alias.set("max_tokens", nullptr);
  alias.set("max_completion_tokens", 16384);
  Scripted configured({long_thought(13000), answer("4")});
  configured.fallback = "xhigh";
  const auto configured_result = response(configured, alias, false);
  CHECK(configured.calls[0].output.size() == 12288 && configured.calls[1].limit == 4096);
  CHECK(configured_result.content == "4" && configured_result.usage.get_int("completion_tokens") == 12293);
  alias.set("reasoning", V::object({{"effort","low"}}));
  Scripted override_level({long_thought(2048), answer("4")});
  override_level.fallback = "xhigh";
  CHECK(response(override_level, alias, false).content == "4");
  CHECK(override_level.calls[0].output.size() == 1024);
  for (bool stream : {false,true}) {
    Scripted cumulative({thought("one"), long_thought(4000), answer("4")});
    auto r = response(cumulative, request("high"), stream);
    CHECK(cumulative.calls[1].cut && cumulative.calls[2].limit == 1024);
    CHECK(r.content == "4" && r.reasoning.starts_with("one\n"));
    CHECK(r.usage.get_int("completion_tokens") == 3072 + static_cast<int>(answer("4").size()));
    check_handoff(cumulative, 0);
    check_handoff(cumulative, 1, true);

    Scripted tight({long_thought(3000), answer("4")});
    const auto req = request("xhigh",4096);
    tight.context = static_cast<int>(tok.encode(render_plain(req), true).size()) + 2048;
    CHECK(response(tight, req, stream).content == "4");
    CHECK(tight.calls[0].output.size() == 1536 - 3 && tight.calls[1].limit == 512);
    check_handoff(tight, 0, true);

    Scripted short_turn({long_thought(200), answer("4")});
    auto small = response(short_turn, request("low",32), stream);
    CHECK(small.content == "4" && !small.reasoning.empty());
    CHECK(small.usage.get_int("completion_tokens") <= 32);

    Scripted retry({long_thought(4000), answer(""), tok.encode("4<|eot|>")});
    auto recovered = response(retry, request(), stream);
    CHECK(recovered.content == "4" && recovered.usage.get_int("muse_retries") == 1);
    CHECK(retry.calls[2].direct && retry.calls[2].limit == 1024 - static_cast<int>(answer("").size()));
    CHECK(recovered.usage.get_int("completion_tokens") == 3072 + 4 + 2);
    Scripted silent({thought("hidden"), answer(""), IDs{STOP_EOT}});
    silent.run(request(), stream, stream ? 200 : 500);
    CHECK(silent.wire.find("\"error\"") != silent.wire.npos);
    CHECK(silent.wire.find("\"content\"") == silent.wire.npos);
    if (stream) CHECK(silent.wire.ends_with("data: [DONE]\n\n"));

    Scripted unicode_tail({long_thought(200), message("user", byte_ids("😀"), -1)});
    const auto tail = response(unicode_tail, request("high",32), stream);
    CHECK(tail.content == "😀" && tail.finish == "length" && tail.usage.get_int("completion_tokens") == 32);

    Scripted many({});
    for (int i = 0; i < 9; ++i) many.steps.emplace_back(thought(std::to_string(i)));
    many.steps.emplace_back(answer("done"));
    CHECK(response(many, request(), stream).content == "done");
    CHECK(many.calls.back().choices == IDs{76976});
  }
  std::puts("PASS 18 self-budget cases, cumulative cap, forced EOM, final reserve, ten rounds");
}

void unicode() {
  CHECK(tok.encode("⊕") == IDs({49012,243}));
  auto pieces = tok.encode("⊕");
  append(pieces, byte_ids("日本語😀é"));
  const std::string text = "⊕日本語😀é";
  CHECK(tok.decode(pieces) == text);
  for (bool stream : {false,true}) {
    Scripted routed({message("self",pieces,STOP_EOM), message("user",pieces,STOP_EOS)});
    auto r = response(routed, request("medium"), stream);
    CHECK(r.content == text && r.reasoning == text && r.finish == "stop");
    if (stream) CHECK(r.text_frames == 12);
    Scripted direct({pieces});
    auto d = response(direct, request("off", static_cast<int>(pieces.size())), stream);
    CHECK(d.content == text && d.finish == "length" && d.reasoning.empty());
    if (stream) CHECK(d.text_frames == 6);

    // Cut an incomplete suffix on EOM and at the very end. No byte may
    // cross into the answer or be "repaired" as a replacement character.
    auto partial = byte_ids("OK\xf0\x9f\x98");
    Scripted cut({message("self",partial,STOP_EOM), message("user",partial,-1)});
    auto c = response(cut, request(), stream);
    CHECK(c.reasoning == "OK" && c.content == "OK" && c.finish == "length");
    auto bytes = byte_ids("😀");
    Scripted rewind({Step(message("self",bytes,STOP_EOM),false,true),answer("4")});
    const auto fixed = response(rewind, request(), stream);
    CHECK(fixed.reasoning == "😀" && fixed.content == "4" && fixed.usage.get_int("muse_retries") == 1);
    check_handoff(rewind,0);
  }
  std::string invalid = "ok\x80\xc0\xaf\xed\xa0\x80\xf4\x90\x80\x80!\xe2";
  CHECK(take_complete_utf8(invalid) == "ok!" && invalid == "\xe2");
  invalid += "\x8a\x95\xef\xbf\xbd";
  CHECK(take_complete_utf8(invalid) == "⊕\xef\xbf\xbd" && invalid.empty());
  std::puts("PASS UTF-8 across 2/3/4 tokens, direct and routed streams, finish and rewind");
}

void cycles() {
  const auto loop = message("self", IDs(96,32), -1);
  CHECK(detect_cycle(loop) == 1 && cycle_rewind_target(loop,1) < loop.size());
  IDs ngram(256);
  for (int i=0; i<256; ++i) ngram[i] = i+1000;
  auto repeated = ngram;
  append(repeated, ngram);
  CHECK(detect_ngram_loop(repeated) == 256);
  for (bool stream : {false,true}) {
    Scripted escaped({Step(loop,true),answer("done")});
    const auto r = response(escaped, request(), stream);
    CHECK(r.content == "done" && r.reasoning == std::string(96,'4'));
    CHECK(escaped.calls[1].choices == IDs{76976} && r.usage.get_int("muse_retries") == 1);
    Scripted repeated_plan({thought("same"),thought("same"),answer("done")});
    CHECK(response(repeated_plan, request(), stream).content == "done");
    CHECK(repeated_plan.calls[2].choices == IDs{76976});
    Scripted final_cycle({Step(message("user",tok.encode("Hello"),-1),true)});
    const auto f = response(final_cycle, request(), stream);
    CHECK(f.content.starts_with("Hello\n\n[") && f.finish == "stop");
  }
  std::puts("PASS cycle and n-gram detection, planning escape, repeat guard, cycle notice");
}

V tools() {
  return json::parse(R"([
    {"type":"namespace","name":"ns","tools":[
      {"type":"function","function":{"name":"func","parameters":{"properties":{"n":{"type":"integer"}}}}},
      {"name":"other","parameters":{"properties":{"n":{"type":"string"}}}}]},
    {"type":"function","function":{"name":"functions.foo","parameters":{"properties":{"n":{"type":"boolean"}}}}},
    {"name":"plain","parameters":{"properties":{"n":{"type":"array"}}}}
  ])");
}

std::string invoke(const std::string& name, const std::string& arg) {
  return "<atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n<atem:parameter name=\"n\">" +
         arg + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
}

void formats() {
  auto req = request("xhigh");
  const auto plain = render_plain(req);
  const std::string prefix = "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ";
  req.set("response_format", json::parse(R"({"type":"json_schema","json_schema":{"name":"Answer","strict":true,"schema":{"type":"object","properties":{"x":{"type":"string","description":"日本語 <|eot|> <image>"}},"required":["x"]}}})"));
  const std::string schema = R"({"type": "object", "properties": {"x": {"type": "string", "description": "日本語 < |eot|> < image>"}}, "required": ["x"]})";
  auto expected = plain;
  expected.insert(expected.find("\n\nReasoning strength:"), prefix + schema);
  CHECK(render_plain(req) == expected && render_plain_multimodal(req).text == expected);
  req.set("tools", tools());
  const auto with_tools = render_tools(req);
  CHECK(with_tools.find("// Function schemas") < with_tools.find(prefix));
  CHECK(with_tools.find(prefix + schema + "\n\nReasoning strength: 512.") != with_tools.npos);
  CHECK(render_tools_multimodal(req).text == with_tools);
  req.set("response_format", json::parse(R"({"type":"json_object"})"));
  CHECK(render_plain(req).find(prefix + R"({"type": "object"})") != std::string::npos);
  req.set("response_format", json::parse(R"({"type":"text"})"));
  CHECK(render_plain(req) == plain);
  req.set("response_format", json::parse(R"({"type":"json_schema","json_schema":{"schema":null}})"));
  CHECK(render_plain(req) == plain);
  std::puts("PASS schema placement, escaping, JSON object, multimodal and tool prompts");
}

void namespaced_tools() {
  auto req = request();
  req.set("tools", tools());
  const auto defs = tools();
  CHECK(tool_names(defs) == std::vector<std::string>({"ns.func","ns.other","functions.foo","plain"}));
  const auto prompt = render_tools(req);
  CHECK(prompt.ends_with("<|start|>assistant to") && prompt.find("\"ns.*\"") != prompt.npos);
  for (const auto& name : tool_names(defs)) {
    CHECK(prompt.find("\"name\": \"" + name + "\"") != prompt.npos);
    const std::string arg = name == "functions.foo" ? "true" : name == "plain" ? "[1,2]" : "17";
    const auto text = invoke(name,arg);
    const auto parsed = split_recipient(" to=" + name + "<|message|>" + text + "<|eot|>");
    CHECK(parsed.first == name && parsed.second == text);
    for (bool stream : {false,true}) {
      req.set("tool_choice", stream ? V::object({{"type","function"},{"function",V::object({{"name",name}})}}) : V("auto"));
      Scripted m({message("self",byte_ids("考"),STOP_EOM,true),
                  message("commentary",byte_ids("😀"),STOP_EOM,true),
                  message(name,tok.encode(text),STOP_EOT,true)});
      const auto r = response(m,req,stream);
      CHECK(r.finish == "tool_calls" && r.content == "😀" && r.reasoning == "考");
      const auto& fn = field(r.call,"function");
      CHECK(fn.get_str("name") == name && r.call.get_str("id").starts_with("call_"));
      const auto args = json::parse(fn.get_str("arguments"));
      CHECK(json::dumps_compact(field(args,"n")) == (name == "ns.other" ? "\"17\"" : arg));
      check_handoff(m,0,false,true);
      check_handoff(m,1,false,true);
    }
  }
  const auto ns = json::parse(R"([{"type":"namespace","name":"functions","tools":[{"name":"foo"}]}])");
  CHECK(field(parse_tool_call("functions.foo",invoke("functions.foo","hello"),ns),"function").get_str("name") == "functions.foo");
  for (const auto* bad : {"func","ns","ns.missing","functions","ns.other"}) {
    bool rejected = false;
    try { (void)parse_tool_call(bad,invoke("ns.func","2"),defs); }
    catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);
  }
  req.set("tool_choice",V::object({{"name","ns"}}));
  Scripted unknown({});
  unknown.run(req,true,400);
  req.set("tool_choice","required");
  req.set("max_tokens",4096);
  Scripted pi({long_thought(4000,true), message("ns.func",tok.encode(invoke("ns.func","3")),STOP_EOT,true)});
  auto r = response(pi,req,true);
  CHECK(r.finish == "tool_calls" && pi.calls[0].cut && pi.calls[1].limit == 1024);
  CHECK(std::find(pi.calls[1].choices.begin(), pi.calls[1].choices.end(), 19669) == pi.calls[1].choices.end());
  CHECK(std::find(pi.calls[1].choices.begin(), pi.calls[1].choices.end(), 76976) == pi.calls[1].choices.end());
  check_handoff(pi,0,true,true);
  req.set("tool_choice","none");
  req.set("reasoning_effort","off");
  Scripted none({message("user",tok.encode("ok"),STOP_EOT,true)});
  CHECK(response(none,req,true).content == "ok" && none.calls[0].choices == IDs{76976});
  req.set("tool_choice","auto");
  const auto good = message("ns.func",tok.encode(invoke("ns.func","17")),STOP_EOT,true);
  const auto malformed = message("ns.func",tok.encode(invoke("ns.other","17")),STOP_EOT,true);
  Scripted recovery({malformed,good});
  auto corrected = response(recovery,req,false);
  CHECK(corrected.finish == "tool_calls" && corrected.usage.get_int("muse_retries") == 1);
  CHECK(recovery.calls[1].limit == 4096 - static_cast<int>(malformed.size()));
  Scripted tool_cycle({Step(good,true),good});
  CHECK(response(tool_cycle,req,true).usage.get_int("muse_retries") == 1);
  req.get("messages")->push_back(json::parse(R"({"role":"assistant","tool_calls":[{"id":"a","function":{"name":"ns.func","arguments":{"n":17}}}]})"));
  req.get("messages")->push_back(json::parse(R"({"role":"tool","tool_call_id":"a","content":"17"})"));
  Scripted duplicate({good,good,message("user",tok.encode("done"),STOP_EOT,true)});
  const auto repaired = response(duplicate,req,true);
  CHECK(repaired.content == "done" && repaired.usage.get_int("muse_retries") == 2);
  CHECK(duplicate.calls.back().limit == 4096 - 2 * static_cast<int>(good.size()));
  std::puts("PASS qualified routes, typed ATEM arguments, tool_choice, Pi handoff and rejection");
}

// These cases can also run against the pre-change server and tokenizer. Keep
// them independent so a failing case does not hide other regressions.
void hardening(const std::filesystem::path& build) {
  int passed = 0, failed = 0;
  auto test = [&](const char* name, auto run) {
    try { run(); ++passed; }
    catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL %s: %s\n", name, e.what());
      ++failed;
    }
  };
  auto expect_invalid = [&](V req) {
    Scripted m({});
    m.run(req, true, 400);
    CHECK(m.wire.find("text/event-stream") == m.wire.npos);
  };
  auto defs = json::parse(R"([{"type":"function","function":{"name":"dev.fs-read_v2","parameters":{
    "type":"object","properties":{"n":{"type":"object"}},"required":["n"],"additionalProperties":false}}},
    {"name":"send","parameters":{"properties":{"n":{"type":"string"}}}}])");
  auto tool_req = request("off");
  tool_req.set("tools", defs);
  tool_req.set("tool_choice", "required");
  const std::string nested = R"({"a":[{"s":"c:\\work\n\"x\" \ud83d\ude00 \u00f1"}],"text":"用户"})";
  auto call1 = message("dev.fs-read_v2",byte_ids(invoke("dev.fs-read_v2",nested)),STOP_EOM,true);
  const std::string raw = "  ¿sí?\\\"\n日本語😀  ";
  auto call2 = message("send",byte_ids(invoke("send",raw)),STOP_EOT,true);
  for (bool stream : {false,true}) {
    test("stop across UTF-8 tokens", [&] {
      auto req = request("off");
      req.set("stop", "中😀END");
      Scripted m({byte_ids("¡sí!中😀ENDleak")});
      auto r = response(m,req,stream);
      CHECK(r.content == "¡sí!" && r.finish == "stop" && m.calls[0].cut);
      CHECK(m.calls[0].output == byte_ids("¡sí!中😀END"));
    });
    test("overlap and rewind", [&] {
      auto req = request();
      req.set("stop", json::parse(R"(["aabaa","aaaaab","🙂"])"));
      Scripted m({thought("aabaa"),Step(message("user",byte_ids("caaaaaabrest"),STOP_EOT),false,true)});
      const auto r = response(m,req,stream);
      CHECK(r.content == "ca" && r.reasoning == "aabaa" && r.finish == "stop");
    });
    test("stop inside BPE token", [&] {
      auto req = request("off");
      req.set("stop", "ell");
      CHECK(tok.encode("hello").size() == 1);
      Scripted m({tok.encode("hello more")});
      auto r = response(m,req,stream);
      CHECK(r.content == "h" && r.finish == "stop" && m.calls[0].output.size() == 1);
    });
    test("unmatched stop suffix", [&] {
      auto req = request();
      req.set("stop", "END");
      Scripted m({answer("final EN")});
      CHECK(response(m,req,stream).content == "final EN");
    });
    for (const std::string bytes : {"ok\x80go", "ok\xf0\x9f\x98"}) test("bad bytes in a completed answer", [&] {
      auto ids=byte_ids(bytes);
      ids.push_back(STOP_EOT);
      Scripted m({ids});
      m.run(request("off"),stream,stream ? 200 : 500);
      CHECK(m.wire.find("\"error\"") != m.wire.npos && m.wire.find("okgo") == m.wire.npos);
      CHECK(m.wire.find("\"finish_reason\":\"stop\"") == m.wire.npos);
    });
    test("parallel native calls", [&] {
      auto req = tool_req;
      req.set("stop", "work");
      req.set("parallel_tool_calls", true);
      Scripted m({call1,call2});
      const auto r = response(m,req,stream);
      CHECK(r.calls.size() == 2 && r.finish == "tool_calls" && r.content.empty());
      CHECK(r.call.get_str("id") != r.calls.back().get_str("id"));
      check_handoff(m,0,false,true);
      for (int i : {0,1}) {
        const auto& fn = field(r.calls[i], "function");
        CHECK(fn.get_str("name") == (i ? "send" : "dev.fs-read_v2"));
        CHECK(json::parse(fn.get_str("arguments")) == V::object({{"n",i ? V(raw) : json::parse(nested)}}));
      }
    });
    test("single tool choice", [&] {
      auto req = tool_req;
      req.set("parallel_tool_calls", false);
      req.set("tool_choice", json::parse(R"({"type":"function","function":{"name":"dev.fs-read_v2"}})"));
      Scripted m({call1});
      CHECK(response(m,req,stream).calls.size() == 1);
      CHECK(tok.decode(m.calls[0].prompt).find("make parallel tool calls") == std::string::npos);
    });
    test("short forced handoff reserves an ATEM envelope", [&] {
      auto req = request("high",128);
      req.set("tools",tools());
      req.set("tool_choice","required");
      auto call = message("ns.func",tok.encode(invoke("ns.func","17")),STOP_EOT,true);
      Scripted m({long_thought(256,true),call});
      const auto r = response(m,req,stream);
      CHECK(m.calls[0].cut && m.calls[1].limit >= int(call.size()));
      CHECK(r.finish == "tool_calls" && r.calls.size() == 1 && !r.reasoning.empty());
      check_handoff(m,0,true,true);
    });
    test("truncated tool batch", [&] {
      auto req = tool_req;
      req.set("max_tokens", static_cast<int>(call1.size()+call2.size()-1));
      Scripted m({call1,call2});
      const auto r = response(m,req,stream);
      CHECK(r.finish == "length" && r.calls.empty() && !r.content.empty());
    });
    test("valid-looking call without terminator", [&] {
      auto req = tool_req;
      req.set("max_tokens", static_cast<int>(call2.size()-1));
      Scripted m({call2});
      const auto r = response(m,req,stream);
      CHECK(r.finish == "length" && r.calls.empty());
    });
    test("invalid UTF-8 tool argument is never executed", [&] {
      Scripted m({message("send",byte_ids(invoke("send","a\x80z")),STOP_EOT,true),call2});
      const auto r = response(m,tool_req,stream);
      CHECK(r.usage.get_int("muse_retries") == 1 && r.calls.size() == 1);
      CHECK(json::parse(field(r.call,"function").get_str("arguments")).get_str("n") == raw);
    });
    test("empty handoff with tools", [&] {
      auto req = request();
      req.set("tools",defs);
      Scripted m({message("self",byte_ids("ñ"),STOP_EOM,true),message("user",{},STOP_EOT,true),
                  tok.encode("resuelto<|eot|>")});
      auto r = response(m,req,stream);
      CHECK(r.content == "resuelto" && r.reasoning == "ñ" && r.finish == "stop");
    });
    test("completion alias", [&] {
      auto req = json::parse(R"({"messages":[{"role":"user","content":""}],"max_completion_tokens":3,
                               "reasoning_effort":"off","unknown":42,"temperature":0})");
      Scripted m({byte_ids("aBCdiscard")});
      const auto r = response(m,req,stream);
      CHECK(r.content == "aBC" && r.finish == "length" && m.calls[0].limit == 3);
    });
    test("structured reply", [&] {
      auto req = request("off");
      req.set("response_format", json::parse(R"({"type":"json_object"})"));
      Scripted m({tok.encode(nested+"<|eot|>")});
      CHECK(json::parse(response(m,req,stream).content) == json::parse(nested));
    });
    test("malformed structured reply", [&] {
      auto req = request("off");
      req.set("response_format", json::parse(R"({"type":"json_object"})"));
      Scripted m({tok.encode("no_json<|eot|>")});
      m.run(req,stream,stream ? 200 : 500);
      CHECK(m.wire.find("\"error\"") != m.wire.npos && m.wire.find("no_json") == m.wire.npos);
    });
    test("missing required JSON property", [&] {
      auto req=request("off");
      req.set("response_format",json::parse(R"({"type":"json_schema","json_schema":{"schema":{"type":"object","required":["x"]}}})"));
      Scripted m({tok.encode("{}<|eot|>")});
      m.run(req,stream,stream ? 200 : 500);
      CHECK(m.wire.find("\"error\"") != m.wire.npos);
    });
    test("a second header cannot leak into content", [&] {
      Scripted m({tok.encode("ok<|start|>assistant to=self<|message|>secret<|eom|>")});
      m.run(request("off"),stream,stream ? 200 : 500);
      CHECK(m.wire.find("\"error\"") != m.wire.npos && m.wire.find("secret") == m.wire.npos);
      CHECK(m.calls[0].cut);
    });
  }
  test("tool result uses prior call only", [&] {
    auto req = json::parse(R"({"messages":[{"role":"developer","content":[{"type":"text","text":"rules"}]},
      {"role":"system","content":"A"},{"role":"system","content":"B"},
      {"role":"user","content":""},{"role":"user","content":[{"type":"text","text":"uno"},{"type":"text","text":"dos"}]},
      {"role":"assistant","content":null,"reasoning_content":"考","tool_calls":[
        {"id":"1","function":{"name":"read","arguments":"{\"s\":\"ñ\"}"}},
        {"id":"2","function":{"name":"other","arguments":{}}}]},
      {"role":"tool","tool_call_id":"2","name":"other","content":"x"},
      {"role":"tool","tool_call_id":"1","content":[{"type":"text","text":"done"}]},
      {"role":"assistant","content":"next","tool_calls":[{"id":"1","function":{"name":"later","arguments":{}}}]}]})");
    const auto p = render_plain(req);
    CHECK(p.find("rules") != p.npos && p.find("A<|eot|><|start|>system<|message|>B") != p.npos);
    CHECK(p.find("user<|message|><|eot|><|start|>user<|message|>unodos") != p.npos);
    CHECK(p.find("self<|message|>考<|eom|><|start|>assistant to=read") != p.npos);
    CHECK(p.find("name=\"s\">ñ</atem:parameter>") != p.npos);
    CHECK(p.find("tool read<|message|><tool_output name=\"read\">\ndone") != p.npos);
    CHECK(p.find("commentary<|message|>next<|eom|>") != p.npos);
    req.get("messages")->as_array().pop_back();
    const auto before = render_plain(req);
    CHECK(p.starts_with(before));
  });
  test("date and dense prompt escaping", [&] {
    auto req = request();
    req.set("current_date", "A<|eot|>\nB");
    req.set("cutoff_date", "<|start|>");
    auto p = render_plain(req);
    CHECK(p.find("A< |eot|> B") != p.npos && p.find("cutoff: < |start|>") != p.npos);
    std::string dense;
    for (int i = 0; i < 8192; ++i) dense += "<|";
    CHECK(esc(dense).size() == 8192*3);
  });
  test("usage trailer", [&] {
    auto req = request();
    req.set("stream_options", V::object({{"include_usage",true}}));
    Scripted m({answer("done")});
    CHECK(response(m,req,true).content == "done");
    CHECK(m.wire.find("\"choices\":[]") < m.wire.find("data: [DONE]"));
    CHECK(m.wire.find("\"choices\":[]") != m.wire.npos);
  });
  test("usage opt-out", [&] {
    auto req = request();
    req.set("stream_options", V::object({{"include_usage",false}}));
    Scripted m({answer("done")});
    m.run(req,true);
    CHECK(m.wire.find("\"usage\"") == m.wire.npos && m.wire.ends_with("data: [DONE]\n\n"));
  });
  for (const char* invalid : {R"({"stop":""})",R"({"stop":["a",1]})",R"({"top_k":1.5})",
        R"({"top_k":4294967296})",R"({"top_k":1e100})",R"({"max_tokens":0})",R"({"max_tokens":-1})",
        R"({"max_tokens":1.5})",R"({"max_tokens":1e100})",R"({"max_tokens":5,"max_completion_tokens":6})",
        R"({"max_completion_tokens":0})",R"({"seed":-1})",R"({"tool_choice":"required"})",
        R"({"stream_options":{"include_usage":"true"}})",R"({"parallel_tool_calls":1})",
        R"({"response_format":{"type":"json_schema","json_schema":{"schema":null}}})",
        R"({"messages":[]})",R"({"messages":[{"role":"alien","content":"lost"}]})",
        R"({"messages":[{"role":"user","content":[{"type":"text"}]}]})",R"({"tools":{}})",
        R"({"tools":[{"name":"self"}]})",R"({"tools":[{"name":"f"},{"name":"f"}]})"}) {
    test(invalid, [&] {
      auto req = json::parse(invalid);
      if (!req.get("messages")) req.set("messages",field(request(),"messages"));
      expect_invalid(req);
    });
  }
  test("huge stop list", [&] {
    auto req = request();
    req.set("stop", V::Array(10000,"x"));
    expect_invalid(req);
  });
  for (auto s : {std::string("\xed\xa0\x80"),std::string("\xf4\x90\x80\x80"),std::string("\xc0\x80"),
                 std::string("\xff"),std::string("\xe2\x82")}) {
    test("raw invalid JSON UTF-8", [&] { V v; CHECK(!json::try_parse("\""+s+"\"",v)); });
  }
  test("depth boundary", [&] {
    V v;
    CHECK(json::try_parse(std::string(128,'[')+"0"+std::string(128,']'),v));
    CHECK(!json::try_parse(std::string(129,'[')+"0"+std::string(129,']'),v));
  });
  test("wide JSON keys", [&] {
    std::string obj = "{";
    for (int i=0; i<2048; ++i) obj += "\""+std::to_string(i)+"\":"+std::to_string(i)+",";
    auto v = json::parse(obj+R"("0":99})");
    CHECK(v.size() == 2048 && v.get_int("0") == 99 && v.as_object().front().first == "0");
  });
  test("integer overflow", [&] {
    bool caught = false;
    try { (void)json::parse("1e100").as_int(); } catch (const std::out_of_range&) { caught = true; }
    CHECK(caught);
  });
  test("nested integer tool arguments are not rounded", [&] {
    bool caught = false;
    try { parse_tool_call("dev.fs-read_v2",invoke("dev.fs-read_v2",R"({"id":9223372036854775809})"),defs); }
    catch (const std::runtime_error&) { caught=true; }
    CHECK(caught);
  });
  test("tool field type", [&] {
    bool caught = false;
    try { parse_tool_call("dev.fs-read_v2",invoke("dev.fs-read_v2","[]"),defs); }
    catch (const std::runtime_error&) { caught = true; }
    CHECK(caught);
  });
  test("required field", [&] {
    bool caught = false;
    try { parse_tool_call("dev.fs-read_v2",R"(<atem:function_calls><atem:invoke name="dev.fs-read_v2"></atem:invoke></atem:function_calls>)",defs); }
    catch (const std::runtime_error&) { caught = true; }
    CHECK(caught);
  });
  test("tool entity invalid scalar", [&] {
    bool caught = false;
    try { parse_tool_call("send",R"(<atem:function_calls><atem:invoke name="send"><atem:parameter name="&#xd800;">x</atem:parameter></atem:invoke></atem:function_calls>)",defs); }
    catch (const std::runtime_error&) { caught = true; }
    CHECK(caught);
  });
  test("only allowed token wins over escape", [&] {
    IDs allowed{1};
    const float scores[]{10,0,5};
    CHECK(Sampler{}.pick(scores,3,{},&allowed,1) == 1);
  });
  test("routing tokens and byte fallbacks", [&] {
    CHECK(tok.encode("<|begin_of_text|><|end_of_text|><|eom|><|eot|><|start|><|message|>") ==
          IDs({200000,200001,200007,200008,200022,200023}));
    for (int i=0; i<256; ++i) {
      const std::string s(1,char(i));
      CHECK(tok.decode(tok.encode(s)) == s);
    }
  });
  // A complete miniature byte vocabulary isolates each malformed fixture.
  auto vocab=V::object();
  for (int i=0; i<256; ++i) vocab.set(tok.id_to_piece(tok.encode(std::string(1,char(i))).at(0)), i);
  const auto base=V::object({{"model",V::object({{"vocab",vocab}})}});
  auto load = [&](std::string text) {
    const auto path=build/("qa-tokenizer-"+std::to_string(GetCurrentProcessId())+".json");
    { std::ofstream file(path,std::ios::binary); CHECK(file << text); }
    Tokenizer small;
    const auto loaded = small.load(path.string());
    std::filesystem::remove(path);
    return loaded;
  };
  test("complete mini vocabulary", [&] { CHECK(load(json::dumps(base))); });
  test("missing byte fallback", [&] {
    auto missing=base;
    missing.get("model")->get("vocab")->as_object().pop_back();
    CHECK(!load(json::dumps(missing)));
  });
  test("trailing tokenizer data", [&] { CHECK(!load(json::dumps(base)+"junk")); });
  for (const auto* entry : {R"({"id":4294967296,"content":"x"})", R"({"id":202048,"content":"x"})",
       R"({"id":18446744073709551616,"content":"x"})", R"({"id":257,"content":"\ud800"})",
       R"({"id":257,"content":"\udc00"})", R"({"id":257,"content":"\ud800\u1234"})"}) {
    test(entry,[&] {
      CHECK(!load(std::string("{\"added_tokens\":[")+entry+"],"+json::dumps(base).substr(1)));
    });
  }
  test("valid tokenizer surrogate pair", [&] {
    CHECK(load(std::string(R"({"added_tokens":[{"id":257,"content":"\ud83d\ude00"}],)")+json::dumps(base).substr(1)));
  });
  test("explicit additionalProperties false", [&] {
    auto extra=invoke("dev.fs-read_v2","{}");
    extra.insert(extra.find("</atem:invoke>"),R"(<atem:parameter name="extra">x</atem:parameter>)");
    bool caught=false;
    try { (void)parse_tool_call("dev.fs-read_v2",extra,defs); }
    catch (const std::runtime_error&) { caught=true; }
    CHECK(caught);
  });
  test("tool_choice none omits tool instructions", [&] {
    auto req=tool_req;
    req.set("tool_choice","none");
    const auto prompt=render_tools(req);
    CHECK(prompt.find("dev.fs-read_v2")==prompt.npos && prompt.find("// Function schemas")==prompt.npos);
  });
  test("checkpoint preserves the rendered tool prefix on explicit request", [&] {
    auto req=tool_req;
    req.set("tool_choice","none");
    req.set("muse_preserve_tool_prefix",true);
    CHECK(render_tools(req)==render_tools(tool_req));
  });
  test("malformed historical calls are not dropped", [&] {
    expect_invalid(json::parse(R"({"messages":[{"role":"assistant","content":null,"tool_calls":{}}]})"));
  });
  test("stop byte limit", [&] {
    auto req=request("off");
    req.set("stop",std::string(65537,'a'));
    expect_invalid(req);
  });
  test("four stops at the supported boundary", [&] {
    auto req=request("off");
    req.set("stop",V::Array{std::string(65536,'a'),"foo","bar","end"});
    Scripted m({byte_ids("doneendhidden")});
    CHECK(response(m,req,true).content=="done" && m.calls[0].cut);
  });
  std::printf("Hardening cases: %d passed, %d failed\n", passed,failed);
  CHECK(!failed);
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: test_qa_protocol.exe path/to/tokenizer.json");
    std::string error;
    if (!tok.load(argv[1],&error)) throw std::runtime_error(error);
    CHECK(tok.vocab_size() == 202048);
    prompts();
    plain_turns();
    budgets();
    unicode();
    cycles();
    formats();
    namespaced_tools();
    std::printf("PASS all 7 groups, %d in-memory HTTP requests, CPU only\n", requests);
    // Reproduce the long-answer cutoff, including a non-power-of-two budget
    // and the upper clamp before the xhigh ceiling binds.
    for (const auto& [limit, reserve] : {std::pair{6147,1536}, {8192,2048}, {10240,2048}}) {
      Scripted m({long_thought(limit), message("user", IDs(1500, 954), STOP_EOT)});
      const auto r = response(m, request("xhigh",limit), false);
      CHECK(m.calls[0].cut && static_cast<int>(m.calls[0].output.size()) == limit - reserve);
      CHECK(m.calls[1].limit == reserve && r.finish == "stop");
    }
    std::puts("PASS 3 additional long-answer reserve regressions");
    hardening(std::filesystem::path(argv[0]).parent_path());
    std::printf("PASS %d in-memory requests in total\n", requests);
    test_server_hardening(tok);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL: %s\n",e.what());
    return 1;
  }
}
