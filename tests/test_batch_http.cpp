// Real HTTP workers and Winsock close notifications. No model files or GPU.
#include <winsock2.h>
#include "batch_api.h"
#include "chat_turn.h"
#include <io.h>
#include <fcntl.h>
#include "model_registry.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <thread>

namespace {
using namespace rdna4;
using namespace std::chrono_literals;
#define CHECK(c) do { if (!(c)) throw std::runtime_error("HTTP line " + std::to_string(__LINE__) + ": " #c); } while (0)

std::string payload(std::string model, char tag, bool stream = true) {
  auto req = json::parse(R"({"messages":[{"role":"user","content":"test"}],"reasoning_effort":"off",
     "max_tokens":3,"stream_options":{"include_usage":true}})");
  req.set("stream", stream);
  req.set("seed", int(tag));
  req.set("model", model);
  return json::dumps_compact(req);
}

struct Client {
  SOCKET socket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  std::string wire;
  Client(int port, const std::string& body, const std::string& get_path = {},
         std::string post_path = "/v1/chat/completions") {
    CHECK(socket != INVALID_SOCKET);
    DWORD timeout = 6000;
    CHECK(!setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<char*>(&timeout), sizeof(timeout)));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<u_short>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(!connect(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address)));
    auto request = get_path.empty()
        ? "POST " + post_path + " HTTP/1.1\r\nHost: localhost\r\nX-Inkling-Prefill: 1\r\nContent-Length: " +
          std::to_string(body.size()) + "\r\n\r\n" + body
        : "GET " + get_path + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
    CHECK(send(socket, request.data(), int(request.size()), 0) == int(request.size()));
  }
  ~Client() { closesocket(socket); }
  void read(std::string_view until = {}) {
    char bytes[4096];
    while (until.empty() || wire.find(until) == wire.npos) {
      int n = recv(socket, bytes, sizeof(bytes), 0);
      CHECK(n >= 0);
      if (!n) { CHECK(until.empty()); return; }
      wire.append(bytes, n);
      CHECK(wire.size() < 1024*1024);
    }
  }
  void disconnect() {
    CHECK(!shutdown(socket, SD_SEND));
    read(); // EOF proves the worker observed FD_CLOSE.
    CHECK(wire.find("[DONE]") == wire.npos);
  }
  void success(char tag) {
    read();
    CHECK(wire.starts_with("HTTP/1.1 200 ") && wire.find("HTTP/1.1", 1) == wire.npos);
    CHECK(wire.ends_with("data: [DONE]\n\n") && wire.find("[DONE]") == wire.rfind("[DONE]"));
    CHECK(wire.find(": inkling-prefill ") != wire.npos);
    size_t pos = 0;
    int role = 0, finish = 0, usage = 0, progress = 0;
    std::string text;
    while ((pos = wire.find("data: ", pos)) != wire.npos) {
      pos += 6;
      auto end = wire.find("\n\n", pos);
      CHECK(end != wire.npos);
      auto data = wire.substr(pos, end - pos);
      if (data == "[DONE]") break;
      auto packet = json::parse(data);
      CHECK(!packet.contains("error") && packet.get("choices"));
      if (packet.get("choices")->empty()) {
        CHECK(finish == 1 && packet.get("usage") && packet.get("usage")->get_int("completion_tokens") == 3);
        ++usage;
      } else {
        auto& choice = packet.get("choices")->as_array().at(0);
        auto* delta = choice.get("delta");
        CHECK(delta);
        if (delta->get_str("role") == "assistant") ++role;
        CHECK(role == 1);
        progress += packet.contains("prefill_progress");
        text += delta->get_str("content");
        finish += choice.get_str("finish_reason") == "stop";
      }
      pos = end;
    }
    CHECK(role == 1 && usage == 1 && finish == 1 && progress == 1 && text == std::string(2, tag));
  }
};

struct State {
  std::mutex mu;
  std::condition_variable cv;
  std::function<void()> wake;
  bool run = false, paired = false, expose = true;
  int sync = 0, grants = 0, cancels = 0, releases = 0, drains = 0;
  std::vector<std::string> loads;
  void resume() {
    std::lock_guard lock(mu);
    run = true;
    if (wake) wake();
  }
  void until(auto condition) {
    std::unique_lock lock(mu);
    CHECK(cv.wait_for(lock, 6s, condition));
  }
};

struct Session final : ModelSession, BatchBackend {
  State& state;
  struct Lane {
    SlotTicket ticket;
    GenRequest request;
    GenResult result;
  };
  std::array<Lane,2> lanes{};
  explicit Session(State& state) : state(state) {}
  std::vector<int> encode(const std::string& text, bool) const override {
    if (text == "=write<|message|>") return {301,302,303,304};
    if (text == "=user<|message|>") return {300};
    return {1};
  }
  std::string decode(const std::vector<int>& ids, bool) const override {
    std::string text;
    for (auto id : ids) {
      if (id == 777) text += "{\"value\":\"" + std::string(1100000,'q') + "\"}";
      else if (!is_stop_token(id)) text += char(id);
    }
    return text;
  }
  BatchBackend* batch_backend() noexcept override { return state.expose ? this : nullptr; }
  void set_batch_wakeup(std::function<void()> wake) override {
    std::lock_guard lock(state.mu);
    state.wake = std::move(wake);
  }
  static bool advance(GenRequest& req, GenResult& result) {
    auto& ids = result.out_ids;
    if (ids.empty() && req.on_prefill && !req.on_prefill(1,1,0,1,1)) return true;
    const int token = req.sampler.seed == '~' ? (ids.empty() ? 777 : STOP_EOT)
                                             : ids.size() == 2 ? STOP_EOT : int(req.sampler.seed);
    ids.push_back(token);
    return !req.on_token(token) || is_stop_token(token);
  }
  GenResult generate(GenRequest req) override {
    ++state.sync;
    GenResult result;
    while (!advance(req, result)) {}
    return result;
  }
  Admission admit(uint64_t id, const TurnDemand&) override {
    std::lock_guard lock(state.mu);
    uint8_t slot = lanes[0].ticket.request_id ? 1 : 0;
    CHECK(!lanes[slot].ticket.request_id);
    lanes[slot].ticket = {1, id, uint64_t(++state.grants), slot};
    return {AdmitStatus::Granted, lanes[slot].ticket, {}};
  }
  void start_round(SlotTicket ticket, GenRequest request) override {
    if (request.sampler.seed == '!') throw std::runtime_error("pressure after KV allocation");
    lanes[ticket.slot].request = std::move(request);
  }
  StepResult step(uint8_t mask) override {
    std::lock_guard lock(state.mu);
    if (mask == 3) state.paired = true;
    StepResult step;
    for (int i : {0,1}) {
      auto& lane = lanes[i];
      if (!(mask & (1 << i)) || (!state.run && !lane.result.out_ids.empty())) continue;
      step.kind = StepKind::Decode;
      step.advanced_mask |= 1 << i;
      if (advance(lane.request, lane.result)) step.completed.push_back({lane.ticket, lane.result, {}});
    }
    state.cv.notify_all();
    return step;
  }
  void cancel(SlotTicket) noexcept override {
    std::lock_guard lock(state.mu);
    ++state.cancels;
    state.cv.notify_all();
  }
  void release(SlotTicket t) override {
    std::lock_guard lock(state.mu);
    ++state.releases;
    lanes[t.slot] = {};
    state.cv.notify_all();
  }
  void drain() override {
    std::lock_guard lock(state.mu);
    CHECK(state.releases == state.grants);
    ++state.drains;
    state.cv.notify_all();
  }
};

ModelEntryConfig model(std::string id) {
  ModelEntryConfig entry;
  entry.id = entry.model_path = id;
  return entry;
}

void loopback(int slots, bool expose, auto test) {
  State state;
  state.expose = expose;
  ModelManager manager(ModelRegistryConfig({model("a"),model("b")}), [&](const auto& entry, std::string&) {
    std::lock_guard lock(state.mu);
    CHECK(state.releases == state.grants);
    state.loads.push_back(entry.id);
    return std::make_unique<Session>(state);
  });
  auto callbacks = manager.server_callbacks();
  callbacks.max_slots = slots;
  callbacks.active_vision_projectors = [] { return 1u; };
  callbacks.queue_keepalive_ms = 50;
  std::promise<int> ready;
  callbacks.on_listen = [&](int port) { ready.set_value(port); };
  HttpServer server(std::move(callbacks));
  std::string error;
  std::jthread worker([&] { if (!server.serve("127.0.0.1", 0, &error)) ready.set_value(-1); });
  struct Stop { HttpServer& server; ~Stop() { server.stop(); } } stop{server};
  auto port = ready.get_future().get();
  if (port < 0) throw std::runtime_error(error);
  test(port, state, server);
}

constexpr auto queued = ": queued\n\n";
void prefill_only(int port, State& state, HttpServer&) {
  state.resume();
  Client(port, payload("a",'x')).success('x');
  auto warm = [&](std::string id, bool stream, int status) {
    Client client(port, payload(id,'w',stream), {}, "/v1/chat/prefill");
    client.read();
    CHECK(client.wire.starts_with("HTTP/1.1 " + std::to_string(status) + " "));
    CHECK(client.wire.find("choices") == client.wire.npos);
    if (status == 200) {
      auto usage = json::parse(client.wire.substr(client.wire.find("\r\n\r\n") + 4));
      CHECK(usage.get_int("prompt_tokens") == 1 && usage.get_int("completion_tokens",-1) == 0);
      CHECK(usage.get_double("muse_prefill_ms") == 1);
    }
  };
  warm("b", false, 409);
  warm("a", true, 400);
  warm("a", false, 200);
  Client status(port, {}, "/status");
  status.read();
  auto data = json::parse(status.wire.substr(status.wire.find("\r\n\r\n") + 4));
  CHECK(data.get("last") && data.get("last")->get_int("completion_tokens") > 0);
  CHECK(data.get("vision") && data.get("vision")->get_str("state") == "active");
  Client(port, payload("a",'y')).success('y');
  std::lock_guard lock(state.mu);
  CHECK(state.loads.size() == 1);
}
void idle_turns(int port, State& state, HttpServer& server) {
  auto get = [&](const char* path) {
    Client client(port, {}, path);
    client.read();
    CHECK(client.wire.starts_with("HTTP/1.1 200 "));
    return json::parse(client.wire.substr(client.wire.find("\r\n\r\n") + 4));
  };
  state.resume();
  for (char tag : {'x','y'}) {
    Client(port, payload("a", tag)).success(tag);
    // Both requests must finish while the idle owner still holds the registry lease.
    CHECK(get("/health").get_str("active_model") == "a");
    auto models = get("/v1/models");
    CHECK(models.get("data") && models.get("data")->as_array().size() == 2);
    std::unique_lock lock(state.mu);
    CHECK(state.releases == state.grants && state.wake);
    CHECK(!state.cv.wait_for(lock, 50ms, [&] { return state.drains != 0; }));
    CHECK(state.loads.size() == 1);
  }
  Client(port, payload("b",'z')).success('z');
  CHECK(get("/health").get_str("active_model") == "b");
  {
    std::lock_guard lock(state.mu);
    CHECK(state.drains == 1 && (state.loads == std::vector<std::string>{"a","b"}));
  }
  server.stop();
  state.until([&] { return state.drains == 2 && !state.wake; });
}

void overlap(int port, State& state, HttpServer&) {
  Client one(port, payload("a",'x'));
  one.read(R"("content":"x")");
  Client warm(port, payload("a",'w',false), {}, "/v1/chat/prefill");
  warm.read();
  CHECK(warm.wire.starts_with("HTTP/1.1 400 "));
  Client two(port, payload("a",'y'));
  two.read(R"("content":"y")");
  Client three(port, payload("b",'z'));
  three.read(queued);
  CHECK(three.wire.find("data: ") == three.wire.npos);
  {
    std::lock_guard lock(state.mu);
    CHECK(state.paired && state.loads.size() == 1 && state.grants == 2 && !state.releases);
  }
  state.resume();
  one.success('x');
  two.success('y');
  three.success('z');
  state.until([&] { return state.releases == 3; });
  CHECK((state.loads == std::vector<std::string>{"a","b"}));
}

void disconnects(int port, State& state, HttpServer&) {
  Client one(port, payload("a",'x'));
  one.read(R"("content":"x")");
  Client two(port, payload("a",'y'));
  two.read(R"("content":"y")");
  Client three(port, payload("b",'z'));
  three.read(queued);
  three.disconnect();
  Client buffered(port, payload("b",'b',false));
  buffered.disconnect();
  one.disconnect();
  state.until([&] { return state.cancels == 1 && state.releases == 1; });
  Client four(port, payload("a",'f'));
  four.read(R"("content":"f")");
  state.resume();
  two.success('y');
  four.success('f');
  state.until([&] { return state.releases == 3; });
  CHECK(state.loads.size() == 1 && state.grants == 3);
}

void standalone(int port, State& state, HttpServer& server) {
  Client client(port, payload("a",'s'));
  client.success('s');
  std::string wire;
  server.chat_completions(payload("b",'t',false), [&](std::string_view s) { wire += s; return true; });
  CHECK(wire.starts_with("HTTP/1.1 200 "));
  const auto packet = json::parse(wire.substr(wire.find("\r\n\r\n") + 4));
  CHECK(packet.get("choices")->as_array().at(0).get("message")->get_str("content") == "tt");
  CHECK(state.sync == 2 && !state.grants);
}

void logged_errors(int port, State& state, HttpServer&) {
  state.resume();
  // Capture only during this isolated loopback test. Restore stderr even
  // if an HTTP assertion fails, so the runner can report the failure.
  struct Capture {
    int pipe[2]{-1,-1};
    int saved = _dup(_fileno(stderr));
    void restore() {
      std::fflush(stderr);
      if (saved >= 0) { _dup2(saved, _fileno(stderr)); _close(saved); saved = -1; }
      if (pipe[1] >= 0) { _close(pipe[1]); pipe[1] = -1; }
    }
    ~Capture() { restore(); if (pipe[0] >= 0) _close(pipe[0]); }
  } capture;
  CHECK(capture.saved >= 0 && !_pipe(capture.pipe,4096,_O_BINARY));
  CHECK(!_dup2(capture.pipe[1], _fileno(stderr)));
  for (bool stream : {false,true}) {
    Client failure(port, payload("a",'!',stream));
    failure.read();
    CHECK(failure.wire.starts_with(stream ? "HTTP/1.1 200 " : "HTTP/1.1 500 "));
    CHECK(failure.wire.find("server_error") != failure.wire.npos);
  }
  auto structured = json::parse(payload("a",'x',false));
  structured.set("response_format", json::parse(R"({"type":"json_object"})"));
  Client invalid(port,json::dumps_compact(structured));
  invalid.read();
  CHECK(invalid.wire.find("Model returned invalid structured JSON") != invalid.wire.npos);
  {
    std::lock_guard lock(state.mu);
    CHECK(state.cancels == 2 && state.releases == 3);
  }
  Client bad(port, "{}");
  bad.read();
  CHECK(bad.wire.starts_with("HTTP/1.1 400 "));
  capture.restore();
  std::string log;
  char line[512];
  for (int n; (n = _read(capture.pipe[0], line, sizeof(line))) > 0;) log.append(line,n);
  const std::string expected = "[HTTP-ERR] status=500 msg=pressure after KV allocation";
  CHECK(log.find(expected) != log.npos && log.find(expected) != log.rfind(expected));
  CHECK(log.find("status=400") == log.npos);
}

void large_json(int, State& state, HttpServer& server) {
  state.resume();
  auto req = json::parse(payload("a",'~'));
  req.set("response_format",json::parse(R"({"type":"json_object"})"));
  std::string wire;
  server.chat_completions(json::dumps_compact(req), [&](std::string_view s) { wire += s; return true; });
  CHECK(wire.find("server_error") == wire.npos && wire.ends_with("data: [DONE]\n\n"));
  const auto content = wire.find(R"("content":)");
  CHECK(content != wire.npos && wire.find(R"("content":)",content+1) == wire.npos);
  CHECK(wire.find(std::string(1100000,'q')) != wire.npos);
}

void short_tool_retry() {
  State state;
  Session session(state);
  auto req = json::parse(R"({"reasoning_effort":"off","tools":[{"name":"write","parameters":{}}]})");
  const std::string call = R"(<atem:function_calls><atem:invoke name="write"></atem:invoke></atem:function_calls>)";
  const std::string malformed(65536 - call.size() - 10 - 2, 'z');
  EncodedPrompt prompt;
  prompt.ids.assign(152000,1);
  ChatTurn turn(session,std::move(prompt),req,294912,65536,{},{});
  auto send = [&](const std::string& body, int stop) {
    auto round = turn.begin_round();
    CHECK(round);
    GenResult gen;
    gen.out_ids = {301,302,303,304};
    gen.out_ids.insert(gen.out_ids.end(),body.begin(),body.end());
    gen.out_ids.push_back(stop);
    for (int id : gen.out_ids) CHECK(round->on_token(id));
    return turn.complete_round(std::move(gen));
  };
  CHECK(send(call, STOP_EOM));
  // Two tokens remain. A user header would fit, but only write is legal.
  CHECK(!send(malformed, STOP_EOT));
  auto result = turn.finish();
  CHECK(result.tool_calls.empty() && result.usage.get_int("completion_tokens") == 65534);
  CHECK(result.usage.get_int("muse_retries") == 0);
}

void split_character() {
  State state;
  Session session(state);
  const auto req = json::parse(R"({"reasoning_effort":"off"})");
  for (bool stream : {false,true}) {
    ChatStream events;
    if (stream) events.on_delta = [](const auto& d) { CHECK(!d.contains("content")); return true; };
    EncodedPrompt prompt;
    prompt.ids.assign(152000,1);
    ChatTurn turn(session,std::move(prompt),req,152001,65536,{},events);
    auto round = turn.begin_round();
    CHECK(round && round->max_new == 1 && round->on_token(0xf0));
    GenResult gen;
    gen.out_ids.push_back(0xf0);
    CHECK(!turn.complete_round(std::move(gen)));
    auto result = turn.finish();
    CHECK(result.content.empty() && std::string_view(result.finish_reason) == "length");
    CHECK(result.usage.get_int("completion_tokens") == 1);
  }
}

void queued_error(int port, State& state, HttpServer&) {
  Client one(port, payload("a",'x'));
  one.read(R"("content":"x")");
  Client two(port, payload("a",'y'));
  two.read(R"("content":"y")");
  auto invalid = json::parse(payload("a",'z'));
  invalid.set("stop", 5);
  Client third(port, json::dumps_compact(invalid));
  third.read(queued);
  state.resume();
  one.success('x');
  two.success('y');
  third.read();
  CHECK(third.wire.find("invalid_request_error") != third.wire.npos);
  CHECK(third.wire.ends_with("data: [DONE]\n\n") && third.wire.find("[DONE]") == third.wire.rfind("[DONE]"));
  CHECK(third.wire.find("HTTP/1.1", 1) == third.wire.npos && third.wire.find("assistant") == third.wire.npos);
}

void blocked_writer(int port, State& state, HttpServer& server) {
  std::promise<void> entered, resume;
  auto gate = resume.get_future();
  bool blocked = false;
  std::string wire;
  std::jthread writer([&] {
    server.chat_completions(payload("a",'w'), [&](std::string_view bytes) {
      if (!blocked && bytes.find("assistant") != bytes.npos) {
        blocked = true;
        entered.set_value();
        gate.wait();
      }
      wire += bytes;
      return true;
    });
  });
  {
    struct Unblock { std::promise<void>& resume; ~Unblock() { resume.set_value(); } } unblock{resume};
    CHECK(entered.get_future().wait_for(6s) == std::future_status::ready);
    Client peer(port, payload("a",'p'));
    peer.read(R"("content":"p")");
    state.resume();
    peer.success('p');
  }
  writer.join();
  CHECK(wire.ends_with("data: [DONE]\n\n"));
}

void sixteen_clients(int port, State& state, HttpServer&) {
  std::vector<std::unique_ptr<Client>> clients;
  for (int i = 0; i < 16; ++i) {
    clients.push_back(std::make_unique<Client>(port, payload("a", char('a' + i))));
    if (i < 2) clients.back()->read(i == 0 ? R"("content":"a")" : R"("content":"b")");
  }
  for (int i = 2; i < 16; ++i) {
    clients[i]->read(queued);
    CHECK(clients[i]->wire.find("data: ") == std::string::npos);
  }
  {
    std::lock_guard lock(state.mu);
    CHECK(state.grants == 2 && !state.releases);
  }
  state.resume();
  for (int i = 0; i < 16; ++i) clients[i]->success(char('a' + i));
  state.until([&] { return state.releases == 16; });
}

void shutdown_test(int port, State& state, HttpServer& server) {
  Client one(port, payload("a",'x'));
  one.read(R"("content":"x")");
  Client two(port, payload("a",'y'));
  two.read(R"("content":"y")");
  Client queued_client(port, payload("a",'z'));
  queued_client.read(queued);
  server.stop();
  state.until([&] { return state.cancels == 2 && state.releases == 2; });
}
} // namespace

void test_batch_http() {
  loopback(1, true, prefill_only);
  loopback(2, true, prefill_only);
  loopback(2, false, prefill_only);
  loopback(2, true, idle_turns);
  loopback(2, true, overlap);
  loopback(2, true, disconnects);
  loopback(2, true, queued_error);
  loopback(2, true, logged_errors);
  loopback(2, true, large_json);
  split_character();
  short_tool_retry();
  std::puts("PASS buffered and SSE 500 logging, quiet 400 and split UTF-8 at context limit");
  loopback(2, true, blocked_writer);
  loopback(2, true, sixteen_clients);
  loopback(2, true, shutdown_test);
  loopback(1, true, standalone);
  loopback(2, false, standalone);
  std::puts("PASS batch Winsock: idle reuse, health, models, overlap, 16 clients, keepalive, FIFO switch, disconnect, queued error, blocked writer, shutdown, B=1, null backend");
}
