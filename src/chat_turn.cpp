#include "chat_turn.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace rdna4 {
namespace {

constexpr int kMaxChatRounds = 10;
constexpr const char* kCycleNotice = "\n\n[Se interrumpió la generación por repetición.]";
constexpr const char* kToolFormatError = "Error de formato. No se ejecutó la herramienta.";

std::string trim_ows(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r')) ++b;
  size_t e = sv.size();
  while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r')) --e;
  return std::string(sv.substr(b, e - b));
}

json::Value build_usage(int prompt_tokens,
                        int completion_tokens,
                        double first_prefill_ms,
                        double total_decode_ms,
                        int cached_tokens,
                        int retries,
                        int spec_accepted,
                        bool sampled) {
  int uncached = std::max(0, prompt_tokens - cached_tokens);
  double prefill_tps = (uncached > 0 && first_prefill_ms > 0.0)
      ? (static_cast<double>(uncached) * 1000.0 / first_prefill_ms)
      : 0.0;
  double decode_tps = (completion_tokens > 0 && total_decode_ms > 0.0)
      ? (static_cast<double>(completion_tokens) * 1000.0 / total_decode_ms)
      : 0.0;

  json::Value u = json::Value::object();
  u.set("prompt_tokens", prompt_tokens);
  u.set("completion_tokens", completion_tokens);
  u.set("total_tokens", prompt_tokens + completion_tokens);
  u.set("prompt_token/s", prefill_tps);
  u.set("response_token/s", decode_tps);
  json::Value details = json::Value::object();
  details.set("cached_tokens", cached_tokens);
  u.set("prompt_tokens_details", std::move(details));
  u.set("muse_cached", cached_tokens);
  u.set("muse_uncached", uncached);
  u.set("muse_prefill_ms", first_prefill_ms);
  u.set("muse_decode_ms", total_decode_ms);
  u.set("muse_retries", retries);
  u.set("muse_speculative", spec_accepted);
  u.set("muse_sampled", sampled ? 1 : 0);
  u.set("muse_compact", 0);
  return u;
}

const json::Value* request_tools(const json::Value& req) {
  const auto* tools = req.get("tools");
  return tools && tools->is_array() && !tools->empty() ? tools : nullptr;
}

// KMP state is shared by streaming and buffered replies. The longest active
// prefix is the only suffix that cannot yet be sent, even for overlapping stops.
class Stops {
  struct Pattern {
    std::string_view text;
    std::vector<size_t> fallback;
    size_t matched = 0;
  };
  std::vector<Pattern> patterns;
public:
  explicit Stops(const json::Value* stop) {
    if (!stop || stop->is_null()) return;
    auto add = [&](const json::Value& v) {
      if (!v.is_string() || v.empty() || v.size() > 65536)
        throw std::invalid_argument("Expected a nonempty stop string of at most 65536 bytes");
      const auto& s = v.as_string();
      auto& p = patterns.emplace_back(s, std::vector<size_t>(s.size()));
      for (size_t i = 1, n = 0; i < s.size(); ++i) {
        while (n && s[i] != s[n]) n = p.fallback[n-1];
        if (s[i] == s[n]) ++n;
        p.fallback[i] = n;
      }
    };
    if (stop->is_array()) {
      if (stop->size() > 4) throw std::invalid_argument("At most four stop strings are supported");
      for (const auto& v : stop->as_array()) add(v);
    } else add(*stop);
  }
  void reset() { for (auto& p : patterns) p.matched = 0; }
  bool empty() const { return patterns.empty(); }
  bool scan(std::string& body, size_t start, size_t& safe) {
    safe = body.size();
    if (patterns.empty()) return false;
    for (size_t i = start; i < body.size(); ++i) {
      size_t longest = 0;
      for (auto& p : patterns) {
        auto& n = p.matched;
        while (n && body[i] != p.text[n]) n = p.fallback[n-1];
        if (body[i] == p.text[n] && ++n == p.text.size()) longest = std::max(longest, n);
      }
      if (longest) {
        safe = i + 1 - longest;
        body.resize(safe);
        return true;
      }
    }
    for (const auto& p : patterns) safe = std::min(safe, body.size() - p.matched);
    return false;
  }
};

struct RouteEntry {
  std::string name;
  std::vector<int> ids;
  bool is_planning = false;
};

constexpr int final_reserve(int remaining) {
  return std::min(2048, std::max(512, remaining / 4));
}

int self_token_budget(std::string_view level, int remaining) {
  if (level == "off") return 0;
  int ceiling = 8192;
  if (level == "low") ceiling = 1024;
  else if (level == "medium") ceiling = 2048;
  else if (level == "xhigh") ceiling = 12288;
  return std::min(ceiling, std::max(512, remaining - final_reserve(remaining)));
}

std::string canonical_tool_sig(const std::string& name, const json::Value* args_v) {
  std::string canon;
  if (args_v) {
    if (args_v->is_string()) {
      json::Value parsed;
      if (json::try_parse(args_v->as_string(), parsed)) {
        canon = json::dumps_compact(parsed);
      } else {
        canon = trim_ows(args_v->as_string());
      }
    } else {
      canon = json::dumps_compact(*args_v);
    }
  }
  return name + "\n" + canon;
}

std::string last_consecutive_tool_sig(const json::Value& req) {
  const json::Value* msgs_v = req.get("messages");
  if (!msgs_v || !msgs_v->is_array()) return "";
  const auto& msgs = msgs_v->as_array();
  for (size_t i = msgs.size(); i > 0; --i) {
    const auto& m = msgs[i - 1];
    std::string role = m.get_str("role", "");
    if (role == "user" || role == "system" || role == "developer") {
      return "";
    }
    if (role == "tool") {
      continue;
    }
    if (role == "assistant") {
      const json::Value* tcs = m.get("tool_calls");
      if (!tcs || !tcs->is_array() || tcs->empty()) return "";
      const auto& last_tc = tcs->as_array().back();
      const json::Value* fn = last_tc.get("function");
      if (!fn || !fn->is_object()) return "";
      std::string fname = fn->get_str("name", "");
      if (fname.empty()) return "";
      return canonical_tool_sig(fname, fn->get("arguments"));
    }
    return "";
  }
  return "";
}

std::vector<RouteEntry> make_routes(const ModelSession& session, const json::Value& req,
                                    const json::Value* tools, std::string_view level) {
  if (!tools && level == "off") return {{"user", {}}};

  std::vector<std::string> outputs;
  if (!tools) {
    outputs.push_back("user");
  } else {
    auto names = tool_names(*tools);
    if (names.empty()) throw std::invalid_argument("No valid tool definitions");
    std::unordered_set<std::string> declared;
    for (const auto& name : names) {
      if (name == "user" || name == "self" || name == "commentary" ||
          name != esc_header(name) || name.find('\0') != name.npos || !declared.insert(name).second)
        throw std::invalid_argument("Reserved, unsafe or duplicate tool name");
    }
    const auto* choice = req.get("tool_choice");
    bool allow_commentary = true;
    if (choice && choice->is_object()) {
      const auto* fn = choice->get("function");
      auto forced = (fn && fn->is_object() ? fn : choice)->get_str("name");
      if (std::find(names.begin(), names.end(), forced) == names.end())
        throw std::invalid_argument("Unknown tool");
      outputs.push_back(std::move(forced));
    } else {
      if (choice && !choice->is_null() && !choice->is_string())
        throw std::invalid_argument("Invalid tool_choice");
      const auto mode = choice && choice->is_string() ? choice->as_string() : "auto";
      if (mode != "auto" && mode != "none" && mode != "required")
        throw std::invalid_argument("Invalid tool_choice");
      if (mode != "required") outputs.push_back("user");
      allow_commentary = mode != "none";
      if (allow_commentary) outputs.insert(outputs.end(), names.begin(), names.end());
    }
    const auto* format = req.get("response_format");
    if (allow_commentary && (!format || format->get_str("type", "text") == "text"))
      outputs.push_back("commentary");
  }
  if (level != "off") outputs.push_back("self");

  std::vector<RouteEntry> routes;
  std::unordered_set<std::string> seen;
  for (const auto& name : outputs) {
    if (!seen.insert(name).second) continue;
    // Tool prompts already contain " to". Plain prompts end at "assistant".
    auto header = session.encode((tools ? "=" : " to=") + esc_header(name) + "<|message|>", false);
    if (header.empty()) throw std::invalid_argument("Empty recipient encoding");
    routes.push_back({name, std::move(header), name == "self" || name == "commentary"});
  }
  return routes;
}

void drop_planning_routes(std::vector<RouteEntry>& routes) {
  std::erase_if(routes, [](const auto& r) { return r.is_planning; });
}

// Use the same separators in incremental deltas and the completed message.
std::string_view separator(const ChatResult& prior, bool reasoning) {
  if (reasoning) return prior.reasoning.empty() ? "" : "\n";
  return prior.content.empty() ? "" : "\n\n";
}

bool emit_text(const ChatStream& stream, const ChatResult& prior, bool reasoning,
               bool first, std::string text) {
  if (!stream.on_delta || text.empty()) return true;
  if (first) text.insert(0, separator(prior, reasoning));
  auto delta = json::Value::object();
  delta.set(reasoning ? "reasoning_content" : "content", std::move(text));
  return stream.on_delta(delta);
}

void append_text(ChatResult& result, bool reasoning, std::string_view text) {
  if (text.empty()) return;
  auto& dst = reasoning ? result.reasoning : result.content;
  dst.append(separator(result, reasoning)).append(text);
}

struct RoundResult {
  GenResult gen;
  std::string recipient;
  std::string body;
  bool hit_budget = false;
  bool hit_stop = false;
  bool invalid_tool_bytes = false;
  bool truncated_character = false;
  bool disconnected = false;
};

// Match the constrained header by ID. Only decode body bytes, once per new
// streaming token, even for long reasoning rounds. The token vector is also
// the source of truth after a speculative rewind.
struct RoundContext {
  ModelSession& session;
  const std::vector<RouteEntry>& routes;
  int self_limit, planning_limit;
  const ChatStream& stream;
  const ChatResult& prior;
  Stops& stops;
  bool structured;
  RoundResult result;
  std::vector<int> observed, allowed;
  const RouteEntry* selected = routes.front().ids.empty() ? &routes.front() : nullptr;
  std::string pending;
  size_t sent = 0, published = 0;
  bool invalid_utf8 = false;
  int limit = 0;

  const RouteEntry* match(const std::vector<int>& ids) const {
    for (const auto& route : routes) {
      if (ids.size() >= route.ids.size() && std::equal(route.ids.begin(), route.ids.end(), ids.begin()))
        return &route;
    }
    return nullptr;
  }

  std::string decode_pending() {
    const size_t bytes = pending.size();
    auto text = take_complete_utf8(pending);
    // An unfinished character stays in pending. Bytes discarded by the
    // decoder are malformed. A speculative rewind can still remove them.
    if (text.size() + pending.size() != bytes) invalid_utf8 = true;
    return text;
  }

  bool disconnected() {
    if (stream.disconnected && stream.disconnected()) result.disconnected = true;
    return result.disconnected;
  }

  bool visible() const { return selected && (selected->is_planning || selected->name == "user"); }

  void publish(size_t safe) {
    if (invalid_utf8 || !stream.on_delta || safe <= sent || (structured && selected->name == "user")) return;
    if (!emit_text(stream, prior, selected->name == "self", sent == 0, result.body.substr(sent, safe - sent)))
      result.disconnected = true;
    sent = safe;
    published = observed.size();
  }

  void consume(std::string bytes) {
    pending.append(bytes);
    const auto start = result.body.size();
    result.body.append(decode_pending());
    size_t safe = result.body.size();
    // The client's stops apply to visible answers and updates, never to
    // private reasoning or the contents of an executable tool argument.
    if (selected->name != "self") result.hit_stop = stops.scan(result.body, start, safe);
    publish(safe);
  }

  void install(GenRequest& request) {
    limit = request.max_new;
    stops.reset();
    if (!selected) {
      request.allowed_fn = [this](const std::vector<int>& prefix) -> const std::vector<int>* {
        if (selected) return nullptr;
        allowed.clear();
        for (const auto& route : routes) {
          if (prefix.size() < route.ids.size() && std::equal(prefix.begin(), prefix.end(), route.ids.begin())) {
            const int next = route.ids[prefix.size()];
            if (std::find(allowed.begin(), allowed.end(), next) == allowed.end()) allowed.push_back(next);
          }
        }
        return allowed.empty() ? nullptr : &allowed;
      };
    }

    if (request.on_prefill || stream.disconnected) {
      auto progress = std::move(request.on_prefill);
      request.on_prefill = [this, progress = std::move(progress)](int n, int total, int cached, int computed, double ms) {
        if (disconnected() || (progress && !progress(n, total, cached, computed, ms)))
          result.disconnected = true;
        return !result.disconnected;
      };
    }
    if (stream.on_delta) request.published_tokens = [this] { return published; };
    request.on_rewind = [this](size_t keep) {
      if (keep > observed.size() || keep < published) throw std::runtime_error("Invalid stream rewind");
      observed.resize(keep);
      selected = match(observed);
      pending.clear();
      invalid_utf8 = false;
      result.body.clear();
      stops.reset();
      if (visible() && (stream.on_delta || !stops.empty()))
        consume(session.decode({observed.begin() + selected->ids.size(), observed.end()}, true));
    };
    request.on_token = [this](int token) {
      if (disconnected()) return false;
      observed.push_back(token);
      if (!selected) {
        selected = match(observed);
        return true;
      }
      if (is_stop_token(token)) return true;
      // Skipping a second header token would concatenate the next recipient's
      // private bytes into this one. Fail at the boundary before decoding them.
      if (token == kStartToken || token == kMessageToken) return false;
      const bool self = selected->name == "self";
      if (visible()) {
        if (stream.on_delta || !stops.empty()) consume(session.decode({token}, true));
      } else if (stream.on_delta && !stream.on_delta(json::Value::object())) {
        result.disconnected = true;
      }
      if (result.disconnected || result.hit_stop) return false;
      if (selected->is_planning && static_cast<int>(observed.size()) >= (self ? self_limit : planning_limit)) {
        result.hit_budget = true;
        return false;
      }
      return true;
    };
  }

  RoundResult complete(GenResult gen) {
    result.gen = std::move(gen);
    if (disconnected()) return std::move(result);
    const auto& ids = result.gen.out_ids;
    selected = match(ids);
    if (selected) {
      if (ids.size() > selected->ids.size() && (ids.back() == kStartToken || ids.back() == kMessageToken))
        throw std::runtime_error("Unexpected recipient marker in generated body");
      result.recipient = selected->name;
      if (visible() && (stream.on_delta || !stops.empty())) {
        if (ids != observed) throw std::runtime_error("Generation diverged from streamed tokens");
      } else {
        const auto begin = ids.begin() + selected->ids.size();
        const auto end = ids.end() - (begin != ids.end() && is_stop_token(ids.back()));
        std::vector<int> body_ids(begin, end);
        pending = session.decode(body_ids, true);
        result.body = decode_pending();
        if (!visible()) result.invalid_tool_bytes = result.body != session.decode(body_ids, false);
      }
      if (visible()) {
        if (invalid_utf8 || (selected->name == "user" && !pending.empty() &&
                             !ids.empty() && is_stop_token(ids.back())))
          throw std::runtime_error("Invalid UTF-8 in generated text");
        result.truncated_character = !pending.empty() && int(ids.size()) == limit;
        // A proper prefix at a natural end is literal text, not a complete stop.
        publish(result.body.size());
      }
    }
    return std::move(result);
  }
};

} // namespace

EncodedPrompt prepare_prompt(ModelSession& session, const RegisteredModelInfo& model,
                             const json::Value& req, const std::vector<MultimodalImageInput>& images) {
  const bool with_tools = request_tools(req) != nullptr;
  std::string prompt;
  RenderedPrompt rendered;
  const auto marker = images.empty() ? std::string{} : session.media_marker();
  try {
    if (images.empty()) {
      prompt = with_tools ? render_tools(req) : render_plain(req);
    } else {
      rendered = with_tools ? render_tools_multimodal(req, marker) : render_plain_multimodal(req, marker);
    }
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
  EncodedPrompt out;
  if (images.empty()) {
    out.ids = session.encode(prompt, true);
  } else {
    std::string error;
    bool client_error = false;
    if (!session.prepare_multimodal(rendered, images, out, error, client_error)) {
      if (client_error) throw std::invalid_argument(error);
      throw std::runtime_error(error);
    }
  }
  if (out.ids.size() >= static_cast<size_t>(model.context_length)) {
    throw std::invalid_argument("context full");
  }
  return out;
}

static constexpr auto kEmptyAnswer = "<|start|>system<|message|>Provide the final answer now.<|eot|><|start|>assistant to=user<|message|>";
static constexpr auto kToolCycle = "<|start|>system<|message|>Stop repeating and proceed directly with a valid tool call or concise answer.<|eot|>";
static constexpr auto kPlainCycle = "<|start|>system<|message|>Stop repeating and proceed directly with a concise answer.<|eot|>";
static constexpr auto kRepeated = "Your previous tool call repeated endlessly and was aborted. Write clean, non-repetitive content or try a simpler approach.";
static constexpr auto kDuplicate = "That exact tool call with identical arguments was already executed in the previous turn. Do not repeat it; choose a different command or arguments, or answer the user directly.";
static constexpr auto kAgain = "Stop repeating that tool call. Respond directly to the user with what you know so far.";
static constexpr auto kFormat = "Invalid tool call format. Use the declared tool name and <atem:function_calls> format.";

struct ChatTurn::State {
  ModelSession& session;
  EncodedPrompt prompt;
  const json::Value& req;
  int context_length, limit;
  const ChatStream& stream;
  const json::Value* tools = request_tools(req);
  const json::Value* format = req.get("response_format");
  bool structured = format && format->get_str("type", "text") != "text";
  Stops stops{req.get("stop")};
  std::vector<RouteEntry> routes;
  std::vector<int> continuation;
  std::string prev_tool_sig;
  std::unordered_set<std::string> recent_bodies;
  SamplerParams round_sampler;
  bool sampled;
  ChatResult result;
  int min_final = 0, prompt_tokens, self_budget, reserve, round = 0;
  int total_out = 0, cached = 0, retries = 0, accepted = 0;
  int dup_retries = 0, tool_cyc_retries = 0, format_retries = 0;
  bool retried_empty = false, disconnected = false;
  bool prefilled = false;
  double prefill_ms = 0, decode_ms = 0;
  std::optional<RoundContext> current;

  int free_context() const { return context_length - static_cast<int>(prompt.ids.size()); }

  State(ModelSession& session, EncodedPrompt input, const json::Value& req, int context_length,
        int limit, const SamplerParams& sampler, const ChatStream& events)
      : session(session), prompt(std::move(input)), req(req), context_length(context_length), limit(limit),
        stream(events), round_sampler(sampler), sampled(sampler.active()) {
    if (limit == kPrefillOnly) {
      prompt_tokens = static_cast<int>(prompt.ids.size());
      return;
    }
    const auto level = effort(req);
    routes = make_routes(session, req, tools, level);
    auto& ids = prompt.ids;
    continuation = session.encode(tools ? "<|start|>assistant to" : "<|start|>assistant", false);
    // A tiny max_tokens can be smaller than the user header itself. Put that
    // deterministic header in the prompt so even max_tokens=1 can return text.
    if (routes.front().name == "user" && limit <= static_cast<int>(routes.front().ids.size())) {
      const auto& header = routes.front().ids;
      ids.insert(ids.end(), header.begin(), header.end());
      routes = {{"user", {}}};
    }
    for (const auto& route : routes) {
      if (route.is_planning) continue;
      const int needed = static_cast<int>(route.ids.size()) + 1;
      if (!min_final || needed < min_final) min_final = needed;
    }
    if (!min_final) throw std::invalid_argument("Missing final recipient");
    const int initial = std::min(limit, free_context());
    if (initial < min_final) throw std::invalid_argument("Insufficient space for a recipient and answer");
    prompt_tokens = static_cast<int>(ids.size());
    self_budget = self_token_budget(level, initial);
    // The requested 512-token budget floor can exceed a small request. Even
    // then leave a header plus up to four byte tokens for one UTF-8 character.
    // Fix the reserve once so later planning turns cannot spend it down.
    reserve = std::max(min_final + 3, std::min(final_reserve(initial), initial - self_budget));
    // The small-budget fallback for one visible character cannot even hold
    // the ATEM envelope. Protect a short, single-parameter call as well.
    if (tools && req.get_str("tool_choice") != "none")
      reserve = std::max(reserve, std::clamp(initial / 4, 64, 512));
    prev_tool_sig = tools ? last_consecutive_tool_sig(req) : std::string{};
  }

  TurnDemand demand() const {
    // Stay on the primary lane. Reserve one row for the engine's logits contract.
    if (limit == kPrefillOnly) return {static_cast<uint32_t>(prompt_tokens), 1, 0, true};
    // At most nine handoffs. Each can add an EOM, the assistant header
    // and one feedback message. Count actual BPE lengths, including delimiters.
    size_t inserted = 0;
    if (!routes.front().ids.empty()) {
      size_t longest = std::max(session.encode(kEmptyAnswer, false).size(),
                                session.encode(tools ? kToolCycle : kPlainCycle, false).size());
      if (tools) {
        for (auto hint : {kRepeated, kDuplicate, kAgain, kFormat})
          longest = std::max(longest, session.encode(std::string("<|start|>system<|message|>") +
                                                      hint + "<|eot|>", false).size());
      }
      inserted = (kMaxChatRounds - 1) * (1 + continuation.size() + longest);
    }
    const bool exclusive = session.has_projector() || !prompt.image_spans.empty();
    return {static_cast<uint32_t>(prompt_tokens), static_cast<uint32_t>(std::min(limit, free_context())),
            static_cast<uint32_t>(std::min(inserted, size_t(free_context()))),
            exclusive, exclusive || prompt.ids.empty() ? nullptr : prompt.ids.data(), prompt.ids.size()};
  }

  std::optional<GenRequest> begin_round() {
    auto& ids = prompt.ids;
    if (limit == kPrefillOnly) {
      if (stream.disconnected && stream.disconnected()) return {};
      GenRequest request;
      request.prompt_ids = std::move(ids);
      request.max_new = 1;
      // The last synchronized progress callback precedes sampling in both backends.
      request.on_prefill = [this](int n, int total, int hit, int, double ms) {
        if (stream.disconnected && stream.disconnected()) return false;
        if (n != total) return true;
        prefilled = true;
        cached = hit;
        prefill_ms = ms;
        return false;
      };
      request.on_token = [](int) { return false; };
      return request;
    }
    if (round == 0 && stream.on_delta && !stream.on_delta(json::Value::object({{"role", "assistant"}})))
      return std::nullopt;
    if (stream.disconnected && stream.disconnected()) return {};
    // Only model-generated IDs count against max_tokens. Inserted EOM,
    // continuation headers and retry feedback also use physical KV slots.
    const int remaining = std::min(limit - total_out, free_context());
    const int plan_limit = std::min(remaining, free_context() - 1 - static_cast<int>(continuation.size())) - reserve;
    const int self_limit = std::min(self_budget, plan_limit);
    std::erase_if(routes, [&](const RouteEntry& route) {
      const int cap = !route.is_planning ? remaining : route.name == "self" ? self_limit : plan_limit;
      return (route.is_planning && round + 1 == kMaxChatRounds) ||
             cap <= static_cast<int>(route.ids.size());
    });
    if (routes.empty()) throw std::runtime_error("No remaining space for a final recipient");

    GenRequest request;
    if (routes.front().ids.empty()) {
      // The direct path cannot continue with another recipient.
      request.prompt_ids = std::move(ids);
      request.image_spans = std::move(prompt.image_spans);
    } else {
      request.prompt_ids = ids;
      request.image_spans = prompt.image_spans;
    }
    request.max_new = remaining;
    request.sampler = round_sampler;
    request.external = round == 0;
    if (round == 0) request.on_prefill = stream.on_prefill;
    current.emplace(session, routes, self_limit, plan_limit, stream, result, stops, structured);
    current->install(request);
    return request;
  }

  bool abort() {
    disconnected = true;
    return false;
  }

  bool complete_round(GenResult output) {
    if (limit == kPrefillOnly) {
      if (stream.disconnected && stream.disconnected()) return abort();
      if (!prefilled || !output.out_ids.empty()) throw std::runtime_error("Incomplete cache prefill");
      std::printf("[PREFILL] prompt=%d cached=%d pre=%.0fms\n", prompt_tokens, cached, prefill_ms);
      std::fflush(stdout);
      return false;
    }
    auto message = current->complete(std::move(output));
    current.reset();
    auto& ids = prompt.ids;
    const int round = this->round++;
    if (message.disconnected) return abort();
    auto& gen = message.gen;
    const auto& recipient = message.recipient;
    const auto& body = message.body;
    if (round == 0) {
      cached = gen.cached_tokens;
      prefill_ms = gen.prefill_ms;
    }
    decode_ms += gen.decode_ms;
    total_out += static_cast<int>(gen.out_ids.size());
    accepted += gen.spec_accepted;
    retries += gen.escapes;
    const bool stopped = !gen.out_ids.empty() && is_stop_token(gen.out_ids.back());
    std::printf("[HTTP] round=%d rec=%s tok=%zu cached=%d escapes=%d wait=%.0fms pre=%.0fms dec=%.0fms%s "
                "prompt=%d dflash_rounds=%d dflash_accepted=%d local_accepted=%d greedy_tree_rounds=%d\n",
                round, recipient.c_str(), gen.out_ids.size(), gen.cached_tokens, gen.escapes,
                stream.queue_wait_ms, gen.prefill_ms, gen.decode_ms, message.hit_budget ? " self_budget" : "",
                gen.prompt_tokens, gen.dflash_rounds, gen.dflash_accepted, gen.spec_accepted - gen.dflash_accepted,
                gen.greedy_tree_rounds);
    std::fflush(stdout);

    if (structured && recipient == "user" && (!body.empty() || message.hit_stop || gen.aborted_cycle)) {
      // Never publish a successful JSON response with prose or a cycle notice.
      // Preserve partial output only with an explicit length finish.
      if (gen.aborted_cycle) throw std::runtime_error("Repetition interrupted structured output");
      if (stopped || message.hit_stop) {
        json::Value parsed;
        const auto* spec = format->get("json_schema");
        const auto* schema = spec ? spec->get("schema") : nullptr;
        if (!json::try_parse(body, parsed) ||
            ((format->get_str("type") == "json_object" || (schema && schema->get_str("type") == "object"))
              && !parsed.is_object())) throw std::runtime_error("Model returned invalid structured JSON");
        if (auto* required = schema ? schema->get("required") : nullptr; required && required->is_array()) {
          for (const auto& key : required->as_array())
            if (key.is_string() && !parsed.contains(key.as_string()))
              throw std::runtime_error("Missing required JSON property");
        }
      }
      // A single validated JSON body can exceed the entire bounded delta
      // queue. The HTTP worker can send it once from the terminal result.
      if (stream.defer_structured_content) result.deferred_content = !body.empty();
      else if (!emit_text(stream, result, false, true, body)) return abort();
    }
    if (message.hit_stop) {
      append_text(result, false, body);
      result.finish_reason = "stop";
      return false;
    }
    if (recipient == "user") {
      if (body.empty() && !gen.aborted_cycle) {
        // The last token can end inside the very first code point. As with
        // a partial tail after visible text, finish at the last complete byte.
        if (!stopped && message.truncated_character) return false;
        // Some completions stop immediately after a forced handoff. Give
        // the model one bounded retry, charging the empty turn as well.
        if (!retried_empty && !routes.front().ids.empty() && stopped &&
            round + 1 < kMaxChatRounds && total_out < limit) {
          const auto retry = session.encode(kEmptyAnswer, false);
          if (free_context() > static_cast<int>(gen.out_ids.size() + retry.size())) {
            ids.insert(ids.end(), gen.out_ids.begin(), gen.out_ids.end());
            ids.insert(ids.end(), retry.begin(), retry.end());
            routes = {{"user", {}}};
            retried_empty = true;
            ++retries;
            return true;
          }
        }
        throw std::runtime_error("Model produced no usable answer");
      }
      append_text(result, false, body);
      if (gen.aborted_cycle) {
        if (!emit_text(stream, result, false, false, kCycleNotice)) return abort();
        result.content.append(kCycleNotice);
      }
      if (stopped || gen.aborted_cycle) result.finish_reason = "stop";
      return false;
    }

    if (recipient == "self" || recipient == "commentary") {
      const bool self = recipient == "self";
      append_text(result, self, body);
      if (self) self_budget -= static_cast<int>(gen.out_ids.size());
      if (message.hit_budget || (self && self_budget <= 0) || gen.aborted_cycle || !recent_bodies.insert(body).second)
        drop_planning_routes(routes);

      // Extend the exact token sequence, including any split BPE bytes. The
      // last sampled token is still pending in Engine::generate at handoff.
      ids.insert(ids.end(), gen.out_ids.begin(), gen.out_ids.end());
      if (!stopped) ids.push_back(STOP_EOM);
      if (gen.aborted_cycle) {
        ++retries;
        round_sampler.temp = std::max(round_sampler.temp, 0.45);
        round_sampler.penalty = std::max(round_sampler.penalty, 1.15);
        const auto feedback = session.encode(tools ? kToolCycle : kPlainCycle, false);
        if (free_context() >= static_cast<int>(feedback.size() + continuation.size()) + reserve)
          ids.insert(ids.end(), feedback.begin(), feedback.end());
      }
      ids.insert(ids.end(), continuation.begin(), continuation.end());
      return true;
    }

    if (!tools || recipient.empty()) throw std::runtime_error("Incomplete recipient header");
    auto retry_tool = [&](const char* feedback, bool keep_call) {
      if (round + 1 == kMaxChatRounds || (!keep_call && ids.size() < continuation.size())) return false;
      const auto hint = session.encode(std::string("<|start|>system<|message|>") + feedback + "<|eot|>", false);
      const int extra = static_cast<int>(hint.size()) +
                        (keep_call ? static_cast<int>(gen.out_ids.size() + continuation.size()) : 0);
      // Parallel calls and duplicate suppression can remove the shortest
      // final route. Price the next header using only surviving recipients.
      const int available = std::min(limit - total_out, free_context() - extra);
      if (std::none_of(routes.begin(), routes.end(), [&](const auto& route) {
            return !route.is_planning && available > int(route.ids.size());
          })) return false;
      if (keep_call) ids.insert(ids.end(), gen.out_ids.begin(), gen.out_ids.end());
      else ids.resize(ids.size() - continuation.size());
      ids.insert(ids.end(), hint.begin(), hint.end());
      ids.insert(ids.end(), continuation.begin(), continuation.end());
      ++retries;
      return true;
    };

    std::string notice;
    if (!stopped && !gen.aborted_cycle) {
      // Even a syntactically complete prefix is unsafe without the terminator.
      notice = kToolFormatError;
    } else if (gen.aborted_cycle) {
      if (tool_cyc_retries++ == 0 && retry_tool(kRepeated, false)) {
        round_sampler.temp = std::max(round_sampler.temp, 0.50);
        round_sampler.penalty = std::max(round_sampler.penalty, 1.18);
        return true;
      }
      notice = "[Se interrumpió la llamada a '" + recipient + "' por repetición persistente.]";
    } else {
      try {
        if (message.invalid_tool_bytes) throw std::runtime_error("Invalid tool argument bytes");
        auto call = parse_tool_call(recipient, body, *tools);
        const auto* fn = call.get("function");
        if (prev_tool_sig.empty() || canonical_tool_sig(recipient, fn->get("arguments")) != prev_tool_sig) {
          result.tool_calls.push_back(std::move(call));
          result.finish_reason = "tool_calls";
          if (gen.out_ids.back() != STOP_EOM || !req.get_bool("parallel_tool_calls", true)) return false;
          // Native parallel calls use one EOM-delimited message per tool.
          // The next message must be a declared tool, never another user reply.
          std::erase_if(routes, [](const RouteEntry& r) { return r.is_planning || r.name == "user"; });
          ids.insert(ids.end(), gen.out_ids.begin(), gen.out_ids.end());
          if (round + 1 >= kMaxChatRounds || !std::any_of(routes.begin(), routes.end(), [&](const auto& r) {
                const int header = static_cast<int>(r.ids.size());
                return limit - total_out > header && free_context() > header + static_cast<int>(continuation.size());
              })) {
            result.tool_calls.clear();
            result.finish_reason = "length";
            if (!emit_text(stream, result, false, true, kToolFormatError)) return abort();
            append_text(result, false, kToolFormatError);
            return false;
          }
          ids.insert(ids.end(), continuation.begin(), continuation.end());
          return true;
        }
        ++dup_retries;
        if (dup_retries >= 2 && std::any_of(routes.begin(), routes.end(), [&](const auto& r) {
              return !r.is_planning && r.name != recipient;
            })) {
          std::erase_if(routes, [&](const auto& r) { return r.name == recipient; });
        }
        if (retry_tool(dup_retries == 1 ? kDuplicate : kAgain, true)) return true;
        notice = "[Se detuvo un bucle de llamadas repetidas a herramientas.]";
      } catch (const std::exception&) {
        if (++format_retries <= 2 && retry_tool(kFormat, false)) return true;
        notice = kToolFormatError;
      }
    }
    result.tool_calls.clear();
    result.finish_reason = "length";
    if (!emit_text(stream, result, false, true, notice)) return abort();
    append_text(result, false, notice);
    if (stopped || gen.aborted_cycle) result.finish_reason = "stop";
    return false;
  }

  ChatResult finish() {
    if (disconnected) return {};
    result.usage = build_usage(prompt_tokens, total_out, prefill_ms, decode_ms, cached, retries, accepted, sampled);
    return std::move(result);
  }
};

ChatTurn::ChatTurn(ModelSession& session, EncodedPrompt prompt, const json::Value& req, int context_length,
                   int limit, const SamplerParams& sampler, ChatStream stream)
    : stream_(std::move(stream)),
      state_(std::make_unique<State>(session, std::move(prompt), req, context_length, limit, sampler, stream_)) {}
ChatTurn::~ChatTurn() = default;
TurnDemand ChatTurn::demand() const { return state_->demand(); }
std::optional<GenRequest> ChatTurn::begin_round() { return state_->begin_round(); }
bool ChatTurn::complete_round(GenResult gen) { return state_->complete_round(std::move(gen)); }
ChatResult ChatTurn::finish() { return state_->finish(); }

ChatResult generate_chat(ModelSession& session, EncodedPrompt prompt, const json::Value& req,
                         int context_length, int limit, const SamplerParams& sampler,
                         const ChatStream& stream) {
  // The synchronous path needs neither admission planning nor a heap-owned turn.
  ChatTurn::State turn(session, std::move(prompt), req, context_length, limit, sampler, stream);
  for (;;) {
    auto request = turn.begin_round();
    if (!request) return {};
    if (!turn.complete_round(session.generate(std::move(*request)))) return turn.finish();
  }
}

} // namespace rdna4
