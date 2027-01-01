// CPU only. Block at explicit backend events, never on timing assumptions.
#include "batch_scheduler.h"
#include "batch_api.h"
#include "model_registry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <thread>

void test_batch_http();

namespace {
using namespace rdna4;
using namespace std::chrono_literals;
#define CHECK(c) do { if (!(c)) throw std::runtime_error("scheduler line " + std::to_string(__LINE__) + ": " #c); } while (0)

struct Probe {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::string> loads;
  std::vector<uint64_t> grants, cancelled, releases, rounds;
  std::thread::id owner;
  bool running = false, paired = false, bad = false, waited = false, solo = false;
  bool throw_step = false, throw_release = false;
  size_t drains = 0, steps = 0;
  uint64_t wait_id = 0, solo_id = 0, reject_id = 0, fail_id = 0;
  int slow_tokens = 0;
  void check_owner() {
    if (owner == std::thread::id{}) owner = std::this_thread::get_id();
    if (owner != std::this_thread::get_id()) bad = true;
    cv.notify_all();
  }
  void until(auto predicate) {
    std::unique_lock lock(mu);
    CHECK(cv.wait_for(lock, 8s, predicate));
    CHECK(!bad);
  }
};

struct Mock final : ModelSession, BatchBackend {
  Probe& p;
  std::string model;
  uint64_t epoch;
  struct Lane {
    SlotTicket ticket;
    GenRequest request;
    GenResult result;
    bool exclusive = false;
  };
  std::array<Lane, 2> lanes{};
  Mock(Probe& p, std::string name) : p(p), model(std::move(name)) {
    std::lock_guard lock(p.mu);
    p.check_owner();
    p.loads.push_back(model);
    epoch = p.loads.size();
  }
  ~Mock() override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    if (lanes[0].ticket.request_id || lanes[1].ticket.request_id) p.bad = true;
  }
  BatchBackend* batch_backend() noexcept override { return this; }
  bool has_projector() const override { return model == "vision"; }
  bool prepare_multimodal(const RenderedPrompt&, const std::vector<MultimodalImageInput>&,
                          EncodedPrompt&, std::string& error, bool& client, const VisionReporter& report) override {
    CHECK(report && report({VisionProgress::Encode, 1, 1}));
    client = true;
    error = "bad image after progress";
    return false;
  }
  std::vector<int> encode(const std::string& text, bool) const override {
    if (text == " to=self<|message|>") return {301};
    if (text == " to=user<|message|>") return {302};
    return {42};
  }
  std::string decode(const std::vector<int>& ids, bool) const override {
    return std::string(ids.size(), model[0]);
  }
  GenResult generate(GenRequest) override { throw std::runtime_error("unexpected synchronous generation"); }

  Admission admit(uint64_t id, const TurnDemand& demand) override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    CHECK(demand.prompt_tokens && demand.max_generated);
    if (id == p.reject_id) return {AdmitStatus::Rejected, {}, "rejected"};
    if (id == p.wait_id && !p.waited) {
      p.waited = true;
      return {};
    }
    if (id == p.solo_id && !demand.exclusive) {
      p.solo = true;
      return {AdmitStatus::RequiresSolo, {}, {}};
    }
    if (has_projector() && !demand.exclusive) p.bad = true;
    for (const auto& lane : lanes)
      if (lane.ticket.request_id && (lane.exclusive || demand.exclusive)) p.bad = true;
    const uint8_t slot = lanes[0].ticket.request_id ? 1 : 0;
    CHECK(!lanes[slot].ticket.request_id);
    p.grants.push_back(id);
    auto& lane = lanes[slot];
    lane.exclusive = demand.exclusive;
    lane.ticket = {epoch, id, p.grants.size(), slot};
    return {AdmitStatus::Granted, lane.ticket, {}};
  }
  void start_round(SlotTicket ticket, GenRequest request) override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    auto& lane = lanes.at(ticket.slot);
    CHECK(lane.ticket.request_id == ticket.request_id && lane.ticket.incarnation == ticket.incarnation);
    CHECK(request.external == (lane.result.out_ids.empty()));
    if (!request.external) CHECK(request.prompt_ids.size() == 5);
    p.rounds.push_back(ticket.request_id);
    lane.request = std::move(request);
    lane.result = {};
  }
  StepResult step(uint8_t mask) override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    ++p.steps;
    if (p.throw_step) throw std::runtime_error("step failed");
    if (mask == 3) p.paired = true;
    if (!p.running) return {};
    StepResult step{mask == 3 ? StepKind::PairedVerify : StepKind::Decode, mask, {}};
    for (auto& lane : lanes) {
      if (!lane.ticket.request_id || !(mask & (1 << lane.ticket.slot))) continue;
      auto& req = lane.request;
      auto& output = lane.result.out_ids;
      const uint64_t id = lane.ticket.request_id;
      if (id == p.fail_id) {
        step.completed.push_back({lane.ticket, {}, std::make_exception_ptr(std::runtime_error("lane error"))});
        continue;
      }
      const bool routed = bool(req.allowed_fn);
      int token = 65;
      if (output.empty() && routed) {
        const auto* allowed = req.allowed_fn(output);
        token = req.external ? 301 : 302;
        CHECK(allowed && std::find(allowed->begin(), allowed->end(), token) != allowed->end());
      } else if (routed ? output.size() == 2 : int(output.size()) + 1 == req.max_new) {
        token = req.external && routed ? STOP_EOM : STOP_EOT;
      }
      output.push_back(token);
      const bool keep = req.on_token(token);
      if (id == 1) ++p.slow_tokens;
      if (token == 65 && req.published_tokens) {
        CHECK(req.published_tokens() == output.size());
        bool refused = false;
        try { req.on_rewind(0); } catch (const std::runtime_error&) { refused = true; }
        CHECK(refused);
      }
      if (keep && !is_stop_token(token)) continue;
      step.completed.push_back({lane.ticket, lane.result, {}});
      lane.request = {};
    }
    return step;
  }
  void cancel(SlotTicket ticket) noexcept override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    p.cancelled.push_back(ticket.request_id);
  }
  void release(SlotTicket ticket) override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    if (lanes[ticket.slot].ticket.request_id != ticket.request_id) p.bad = true;
    lanes[ticket.slot] = {};
    p.releases.push_back(ticket.request_id);
    if (p.throw_release) throw std::runtime_error("release failed");
  }
  void drain() override {
    std::lock_guard lock(p.mu);
    p.check_owner();
    ++p.drains;
    if (lanes[0].ticket.request_id || lanes[1].ticket.request_id) p.bad = true;
  }
};

ModelEntryConfig entry(std::string name) {
  ModelEntryConfig e;
  e.id = e.model_path = name;
  return e;
}

using Channel = std::shared_ptr<RequestChannel>;
struct Fixture {
  Probe p;
  ModelManager manager{ModelRegistryConfig({entry("a"),entry("b"),entry("vision")}),
    [this](const auto& e, std::string&) { return std::make_unique<Mock>(p, e.id); }};
  BatchScheduler scheduler;
  explicit Fixture(bool legacy = false) : scheduler([&] {
    auto cb = manager.server_callbacks();
    if (legacy) cb.lease_model = {};
    return cb;
  }()) {}
  Channel submit(std::string model = "a", int limit = 4, bool reasoning = false) {
    RegisteredModelInfo info;
    info.id = model;
    info.context_length = 8192;
    info.has_projector = model == "vision";
    if (model == "a") {
      // Even with image input advertised, normal text must still pair.
      info.has_projector = true;
      info.on_demand = true;
    }
    auto req = json::parse(R"({"stream":true,"messages":[{"role":"user","content":"test"}]})");
    req.set("reasoning_effort", reasoning ? "high" : "off");
    return scheduler.submit({info, std::move(req), {}, limit, {}});
  }
  void resume() {
    { std::lock_guard lock(p.mu); p.running = true; }
    scheduler.notify_ready();
  }
};

ChatResult read(const Channel& ch) {
  const auto until = std::chrono::steady_clock::now() + 8s;
  std::string text;
  int roles = 0;
  for (;;) {
    auto event = ch->pop();
    if (auto* delta = std::get_if<json::Value>(&event)) {
      roles += delta->get_str("role") == "assistant";
      text += delta->get_str("content");
    } else if (auto* result = std::get_if<ChatResult>(&event)) {
      if (!ch->cancelled()) CHECK(roles == 1 && result->content == text);
      return std::move(*result);
    } else if (auto* error = std::get_if<std::exception_ptr>(&event)) {
      std::rethrow_exception(*error);
    } else {
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
      CHECK(ms.count() > 0 && WaitForSingleObject(ch->ready(), DWORD(ms.count())) == WAIT_OBJECT_0);
    }
  }
}

void idle_turns() {
  Fixture f;
  auto& p = f.p;
  f.resume();
  for (size_t turn : {1, 2}) {
    auto ch = f.submit();
    CHECK(read(ch).content == "aaa" && ch->metrics().model_epoch == 1);
    std::unique_lock lock(p.mu);
    CHECK(p.releases.size() == turn);
    // Leave the inbox empty after the terminal event, as during a local tool call.
    CHECK(!p.cv.wait_for(lock, 50ms, [&] { return p.drains != 0; }));
    CHECK(p.loads.size() == 1 && !p.bad);
  }
  auto other = f.submit("b");
  CHECK(read(other).content == "bbb" && other->metrics().model_epoch == 2);
  {
    std::lock_guard lock(p.mu);
    CHECK(p.drains == 1 && (p.loads == std::vector<std::string>{"a","b"}));
  }
  f.scheduler.stop();
  p.until([&] { return p.drains == 2; });
}

void scoped_and_failed_drives() {
  {
    Fixture f(true);
    f.resume();
    CHECK(read(f.submit()).content == "aaa");
    f.p.until([&] { return f.p.drains == 1; });
    // A scoped with_model may hold the embedder's mutex. It must return on idle.
    std::string error;
    CHECK(f.manager.with_model("a", [](ModelSession&) {}, error));
    f.scheduler.stop();
  }
  for (bool release : {false, true}) {
    Fixture f;
    f.p.throw_step = !release;
    f.p.throw_release = release;
    f.resume();
    auto ch = f.submit();
    std::string error;
    try { read(ch); } catch (const std::runtime_error& e) { error = e.what(); }
    CHECK(error == (release ? "release failed" : "step failed"));
    f.p.until([&] { return f.p.drains == 1; });
    CHECK(f.p.cancelled.size() == (release ? 0u : 1u) && f.p.releases.size() == 1);
  }
}

void peer_disconnect(int victim) {
  Fixture f;
  auto& p = f.p;
  Channel clients[] = {f.submit(), f.submit()};
  p.until([&] { return p.paired; });
  auto queued = f.submit("b");
  queued->cancel();
  clients[victim]->cancel();
  p.until([&] { return p.cancelled.size() == 1; });
  f.resume();
  CHECK(read(clients[1-victim]).content == "aaa");
  p.until([&] { return p.releases.size() == 2; });
  std::lock_guard lock(p.mu);
  CHECK(p.cancelled.front() == uint64_t(victim+1) && p.loads.size() == 1 && p.drains == 0);
}

void slow_reader() {
  Fixture f;
  auto slow = f.submit("a", 700);
  auto fast = f.submit("a", 400);
  f.p.until([&] { return f.p.paired; });
  f.resume();
  CHECK(read(fast).content.size() == 399);
  {
    std::lock_guard lock(f.p.mu);
    CHECK(f.p.slow_tokens > 0 && f.p.slow_tokens < 300 && f.p.releases == std::vector<uint64_t>{2});
  }
  CHECK(read(slow).content.size() == 699);
  CHECK(slow->metrics().paired_rounds > 0 && fast->metrics().solo_rounds > 0);
  CHECK(slow->metrics().committed_rows == 700 && fast->metrics().committed_rows == 400);
}

void fifo_and_continuation() {
  Fixture f;
  auto& p = f.p;
  auto a1 = f.submit("a", 128, true), a2 = f.submit(), a3 = f.submit(), b = f.submit("b"), a4 = f.submit();
  p.until([&] { return p.paired; });
  f.resume();
  auto r = read(a1);
  CHECK(r.content == "a" && r.reasoning == "a" && r.usage.get_int("completion_tokens") == 6);
  CHECK(read(a2).content == "aaa" && read(a3).content == "aaa");
  CHECK(read(b).content == "bbb" && read(a4).content == "aaa");
  p.until([&] { return p.releases.size() == 5; });
  std::lock_guard lock(p.mu);
  CHECK(p.drains == 2);
  CHECK((p.loads == std::vector<std::string>{"a","b","a"}));
  CHECK(a1->metrics().model_epoch == 1 && a1->metrics().committed_rows == 6);
  CHECK(b->metrics().model_epoch == 2 && a4->metrics().model_epoch == 3);
  CHECK((p.grants == std::vector<uint64_t>{1,2,3,4,5}));
  CHECK(std::count(p.rounds.begin(), p.rounds.end(), 1) == 2 && p.releases.size() == 5);
}

void admission() {
  Fixture f;
  auto& p = f.p;
  p.wait_id = 1;
  p.solo_id = 2;
  p.reject_id = 3;
  p.fail_id = 4;
  auto a = f.submit();
  p.until([&] { return p.waited; });
  f.scheduler.notify_ready();
  p.until([&] { return !p.grants.empty(); });
  auto b = f.submit(), reject = f.submit(), failed = f.submit(), survivor = f.submit();
  p.until([&] { return p.solo; });
  auto v1 = f.submit("vision"), v2 = f.submit("vision");
  f.resume();
  CHECK(read(a).content == "aaa" && read(b).content == "aaa");
  auto error = [](Channel ch) -> std::string {
    try { read(ch); } catch (const std::exception& e) { return e.what(); }
    return {};
  };
  CHECK(error(reject) == "rejected" && error(failed) == "lane error");
  CHECK(read(survivor).content == "aaa" && read(v1).content == "vvv" && read(v2).content == "vvv");
  p.until([&] { return p.releases.size() == 6; });
  CHECK((p.grants == std::vector<uint64_t>{1,2,4,5,6,7}));
}

void channel_limits() {
  int wakes = 0;
  RequestChannel channel([&] { ++wakes; });
  CHECK(channel.push(json::Value::object({{"content", std::string(600000, 'x')}})));
  CHECK(!channel.writable());
  CHECK(std::get<json::Value>(channel.pop()).get_str("content").size() == 600000);
  CHECK(wakes == 1 && channel.writable());
  CHECK(!channel.push(json::Value::object({{"content", std::string(1100000, 'y')}})));
  CHECK(channel.failed() && std::holds_alternative<std::exception_ptr>(channel.pop()));
}

void vision_progress() {
  Fixture f;
  RegisteredModelInfo info;
  info.id = "vision";
  info.has_projector = true;
  info.context_length = 8192;
  auto req = json::parse(R"({"stream":true,"vision_progress":true,"messages":[{"role":"user","content":[{"type":"image"}]}]})");
  auto ch = f.scheduler.submit({info, std::move(req), {MultimodalImageInput{}}, 4, {}});
  CHECK(WaitForSingleObject(ch->ready(), 8000) == WAIT_OBJECT_0);
  auto event = ch->pop();
  auto* p = std::get_if<VisionProgress>(&event);
  CHECK(p && p->phase == VisionProgress::Encode && p->image == 1 && p->total == 1);
  try { read(ch); CHECK(false); }
  catch (const std::invalid_argument& e) { CHECK(std::string_view(e.what()) == "bad image after progress"); }
}

void shutdown() {
  Fixture f;
  std::vector<Channel> clients;
  for (int i = 0; i < 16; ++i) clients.push_back(f.submit());
  f.p.until([&] { return f.p.paired; });
  f.scheduler.stop();
  for (const auto& ch : clients) CHECK(read(ch).usage.is_null() && ch->cancelled());
  f.p.until([&] { return f.p.drains == 1; });
  CHECK(f.p.cancelled.size() == 2 && f.p.grants.size() == 2 && f.p.releases.size() == 2);
}
} // namespace

int main() {
  try {
    idle_turns();
    scoped_and_failed_drives();
    peer_disconnect(0);
    peer_disconnect(1);
    slow_reader();
    channel_limits();
    fifo_and_continuation();
    admission();
    vision_progress();
    shutdown();
    std::puts("PASS scheduler: idle reuse, scoped callback, step/release failure, disconnect, backpressure, continuation, FIFO, admission, vision, shutdown");
    test_batch_http();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
