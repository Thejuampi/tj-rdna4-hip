// Winsock loopback, real HTTP/SSE and BPE, scripted model. No HIP imports.
#include "server.h"
#include "tokenizer.h"
#include <winsock2.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using namespace rdna4;
using namespace std::chrono_literals;
#define CHECK(c) do { if (!(c)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #c); } while (0)

constexpr std::string_view kQueued = ": queued\n\n";
constexpr int kContextLength = 294912;
enum class Until { eof, headers, two_comments };

struct Client {
  SOCKET s;
  explicit Client(int port) : s(::socket(AF_INET,SOCK_STREAM,IPPROTO_TCP)) {
    CHECK(s != INVALID_SOCKET);
    sockaddr_in addr{};
    addr.sin_family=AF_INET;
    addr.sin_port=htons(static_cast<u_short>(port));
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    DWORD timeout=10000;
    ::setsockopt(s,SOL_SOCKET,SO_SNDTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout));
    CHECK(::connect(s,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)) == 0);
  }
  void write(std::string_view bytes) {
    while (!bytes.empty()) {
      int n=::send(s,bytes.data(),static_cast<int>(bytes.size()),0);
      CHECK(n>0);
      bytes.remove_prefix(n);
    }
  }
  std::string read(Until until=Until::eof, std::chrono::seconds budget=10s) {
    const auto deadline=std::chrono::steady_clock::now()+budget;
    std::string response;
    char buf[8192];
    for (;;) {
      const auto left=std::chrono::ceil<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now());
      CHECK(left.count()>0);
      const DWORD timeout=static_cast<DWORD>(left.count());
      CHECK(!::setsockopt(s,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout)));
      int n=::recv(s,buf,sizeof(buf),0);
      CHECK(n>=0);
      if (!n) {
        CHECK(until==Until::eof);
        return response;
      }
      response.append(buf,n);
      CHECK(response.size()<1024*1024);
      if (until==Until::headers && response.ends_with("\r\n\r\n")) return response;
      if (until==Until::two_comments && response.find(kQueued)!=response.rfind(kQueued)) return response;
    }
  }
  void abort_request() {
    linger reset{1,0};
    CHECK(!::setsockopt(s,SOL_SOCKET,SO_LINGER,reinterpret_cast<const char*>(&reset),sizeof(reset)));
    CHECK(!::closesocket(s));
    s=INVALID_SOCKET;
  }
  ~Client() { if (s!=INVALID_SOCKET) ::closesocket(s); }
};

struct Resume {
  std::promise<void>& signal;
  ~Resume() { signal.set_value(); }
};

struct Cancellation {
  bool prefill;
  std::promise<void> entered, closed;
  std::promise<bool> aborted;
};

struct LoopbackModel final : ModelSession {
  const Tokenizer& tok;
  explicit LoopbackModel(const Tokenizer& t) : tok(t) {}
  std::atomic<std::shared_ptr<Cancellation>> next;
  std::atomic<bool> large_verified = false;
  std::atomic<bool> fail_generation = false;
  std::vector<int> encode(const std::string& s,bool bos) const override { return tok.encode(s,bos); }
  std::string decode(const std::vector<int>& ids,bool skip) const override { return tok.decode(ids,skip); }
  bool prepare_multimodal(const RenderedPrompt&, const std::vector<MultimodalImageInput>& images,
                          EncodedPrompt& out, std::string& error, bool& client_error, const VisionReporter& report) override {
    // 9-byte PNG-magic fixtures select a bad image (0), projector failure (1), or full context (2).
    CHECK(images.size()==1 && images.front().bytes.size()==9);
    const auto fixture=images.front().bytes.back();
    if (report) {
      CHECK(report({VisionProgress::Load}));
      CHECK(report({VisionProgress::Encode, 1, 1}));
    }
    if (fixture==2) {
      out.ids.resize(kContextLength);
      return true;
    }
    client_error=fixture==0;
    error=client_error ? "invalid image" : "projector failure";
    return false;
  }
  GenResult generate(GenRequest g) override {
    CHECK(!g.allowed_fn && g.max_new == 2);
    if (fail_generation.exchange(false)) throw std::invalid_argument("scripted generation failure");
    const int n = int(g.prompt_ids.size());
    if (n > 100000) {
      const auto s = tok.decode(g.prompt_ids);
      CHECK(s.find("BEGIN-ñ") != s.npos && s.find("END-😀") != s.npos);
      large_verified = true;
    }
    if (auto c = next.exchange({})) {
      c->entered.set_value();
      CHECK(c->closed.get_future().wait_for(10s)==std::future_status::ready);
      const bool cancelled = c->prefill ? g.on_prefill && !g.on_prefill(n/2,n,0,n/2,5)
                                        : !g.on_token(tok.encode("ok").front());
      c->aborted.set_value(cancelled);
      return {};
    }
    GenResult r;
    r.prompt_tokens=n;
    r.cached_tokens=n-1;
    if (g.on_prefill && !g.on_prefill(n,n,n-1,1,5)) return {};
    for (int id : tok.encode("ok<|eot|>")) {
      r.out_ids.push_back(id);
      if (!g.on_token(id)) break;
    }
    return r;
  }
};
const std::string post = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n";
const std::string body = R"({"messages":[{"role":"user","content":"ping"}],"reasoning_effort":"off","max_completion_tokens":2})";
std::string framed(const std::string& payload) {
  return post+"Content-Length: "+std::to_string(payload.size())+"\r\n\r\n"+payload;
}

std::string chunk(std::string_view text) {
  char size[32];
  std::snprintf(size,sizeof(size),"%zx;extension=ok\r\n",text.size());
  return size+std::string(text)+"\r\n";
}
json::Value json_body(std::string_view response, int status=200) {
  CHECK(response.starts_with("HTTP/1.1 "+std::to_string(status)+" "));
  const auto pos=response.find("\r\n\r\n");
  CHECK(pos!=response.npos && response.find("\r\nContent-Type: application/json\r\n")<pos);
  CHECK(response.find("HTTP/1.1",1)==response.npos);
  return json::parse(response.substr(pos+4));
}

const json::Value& field(const json::Value& packet, std::string_view name) {
  const auto* value=packet.get(name);
  CHECK(value);
  return *value;
}

const json::Value& first_choice(const json::Value& packet) {
  const auto& choices=field(packet,"choices");
  CHECK(choices.is_array() && choices.size()==1 && !packet.get("error"));
  const auto& choice=choices.as_array().front();
  CHECK(choice.get_int("index",-1)==0);
  return choice;
}

void check_json_reply(std::string_view wire) {
  const auto packet=json_body(wire);
  const auto& choice=first_choice(packet);
  CHECK(choice.get_str("finish_reason")=="stop");
  CHECK(field(choice,"message").get_str("content")=="ok");
}

std::string_view sse_data(std::string_view wire, bool queued) {
  const auto end=wire.find("\r\n\r\n");
  CHECK(end!=wire.npos && wire.starts_with("HTTP/1.1 200 OK\r\n"));
  CHECK(wire.find("\r\nContent-Type: text/event-stream\r\n")<end && wire.find("HTTP/1.1",1)==wire.npos);
  wire.remove_prefix(end+4);
  size_t comments=0;
  while (wire.starts_with(kQueued)) {
    wire.remove_prefix(kQueued.size());
    ++comments;
  }
  CHECK(queued ? comments>=2 : comments==0);
  return wire;
}

json::Value::Array sse_frames(std::string_view wire, bool queued) {
  auto data=sse_data(wire,queued);
  json::Value::Array frames;
  while (data!="data: [DONE]\n\n") {
    const auto end=data.find("\n\n");
    CHECK(data.starts_with("data: ") && end!=data.npos);
    const auto payload=data.substr(6,end-6);
    CHECK(payload.find_first_of("\r\n")==payload.npos);
    frames.push_back(json::parse(payload));
    CHECK(frames.back().is_object());
    data.remove_prefix(end+2);
  }
  return frames;
}

void check_role(const json::Value& packet) {
  const auto& choice=first_choice(packet);
  CHECK(field(choice,"finish_reason").is_null());
  CHECK(field(choice,"delta").get_str("role")=="assistant");
}

void check_stream(std::string_view wire, bool queued=false) {
  const auto frames=sse_frames(wire,queued);
  CHECK(frames.size()==5);
  for (const auto& frame : frames) {
    CHECK(frame.get_str("object")=="chat.completion.chunk" && !frame.get("error"));
    CHECK(!frame.get_str("id").empty() && frame.get_str("id")==frames.front().get_str("id"));
  }
  for (size_t i=0;i<4;++i) {
    CHECK(field(frames[i],"usage").is_null());
    CHECK(field(first_choice(frames[i]),"delta").is_object());
  }
  check_role(frames[0]);
  const auto& progress=field(frames[1],"prefill_progress");
  CHECK(progress.get_int("loaded")>0 && progress.get_int("loaded")==progress.get_int("total"));
  CHECK(field(first_choice(frames[1]),"finish_reason").is_null() && field(first_choice(frames[1]),"delta").empty());
  const auto& text=first_choice(frames[2]);
  CHECK(field(text,"finish_reason").is_null() && field(text,"delta").get_str("content")=="ok");
  const auto& finish=first_choice(frames[3]);
  CHECK(finish.get_str("finish_reason")=="stop" && field(finish,"delta").empty());
  const auto& choices=field(frames[4],"choices");
  CHECK(choices.is_array() && choices.empty() && field(frames[4],"usage").get_int("completion_tokens")==2);
}

void check_error(const json::Value& packet, std::string_view type, std::string_view message) {
  CHECK(!packet.get("choices"));
  const auto& error=field(packet,"error");
  CHECK(error.get_str("type")==type && error.get_str("message")==message);
}
} // namespace

void test_server_hardening(const rdna4::Tokenizer& tok) {
  LoopbackModel model(tok);
  ServerCallbacks cb;
  RegisteredModelInfo info;
  info.id="local";
  info.context_length=kContextLength;
  info.has_projector=true;
  cb.models.push_back(info);
  cb.active_model=[]{return "local";};
  std::mutex inference;
  std::atomic<int> model_entries = 0; // The real with_model may switch models on entry.
  std::atomic<bool> fail_load = false;
  cb.with_model=[&](std::string_view,const auto& use,std::string& error){
    ++model_entries;
    std::lock_guard lock(inference);
    if (fail_load.exchange(false)) {
      error="scripted load failure";
      return false;
    }
    use(model);
    return true;
  };
  std::promise<int> ready;
  std::promise<void> served;
  cb.on_listen=[&](int port){ ready.set_value(port); };
  cb.queue_keepalive_ms=50;
  constexpr size_t worker_limit=4;
  cb.max_workers=worker_limit;
  std::atomic<std::shared_ptr<std::promise<void>>> queue_probe;
  cb.on_queued=[&] {
    if (auto signal=queue_probe.exchange({})) signal->set_value();
  };
  HttpServer server(std::move(cb));
  std::string error;
  std::jthread worker([&] {
    if (!server.serve("127.0.0.1",0,&error)) ready.set_value(-1);
    served.set_value();
  });
  struct Stop { HttpServer& server; ~Stop(){ server.stop(); } } stop{server};
  const int port=ready.get_future().get();
  if (port<0) throw std::runtime_error(error);
  auto request=[&](const std::string& wire, bool eof=false) {
    Client client(port);
    client.write(wire);
    if (eof) ::shutdown(client.s,SD_SEND);
    return client.read();
  };
  int passed=0, failed=0;
  auto test=[&](auto run) {
    try { run(); ++passed; }
    catch (const std::exception& e) {
      ++failed;
      std::fprintf(stderr,"FAIL loopback case %d: %s\n",passed+failed,e.what());
    }
  };
  const std::string origin="Origin: http://localhost:3000\r\n";
  const std::string allow="Access-Control-Allow-Origin: http://localhost:3000\r\n";
  auto health=[&] {
    const auto resp=request("GET /health?check=1 HTTP/1.1\r\nConnection: keep-alive\r\n"+origin+"\r\n");
    CHECK(resp.find("Connection: close")!=resp.npos);
    CHECK(json_body(resp).get_str("active_model")=="local");
    return resp;
  };
  // The interim responses prove all slots are occupied by incomplete requests.
  test([&] {
    std::array<std::unique_ptr<Client>,worker_limit> busy;
    for (auto& client : busy) {
      client=std::make_unique<Client>(port);
      client->write(post+"Expect: 100-continue\r\nContent-Length: 2\r\n\r\n");
      CHECK(client->read(Until::headers)=="HTTP/1.1 100 Continue\r\n\r\n");
    }
    Client excess(port);
    CHECK(excess.read(Until::eof,2s).empty());
    for (auto& client : busy) {
      client->write("{}");
      CHECK(json_body(client->read(),400).get("error"));
    }
  });
  test([&]{ CHECK(health().find(allow)!=std::string::npos); });
  test([&]{
    auto models=json_body(request("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    CHECK(field(models,"data").as_array().at(0).get_int("context_length")==kContextLength);
  });
  for (bool local : {true,false}) test([&] {
    auto resp=request("OPTIONS /v1/chat/completions HTTP/1.1\r\nAccess-Control-Request-Method: POST\r\n"+
        (local?origin:"Origin: http://localhost.evil.example\r\n")+"\r\n");
    CHECK(resp.starts_with("HTTP/1.1 204 ") && (resp.find("Access-Control-Allow-Origin:")!=resp.npos)==local);
  });

  std::string text="BEGIN-ñ";
  for (int i=0;i<100000;++i) text+="                              x";
  text+="END-😀";
  auto large=body;
  large.replace(large.find("ping"),4,text);
  CHECK(large.size()>3000000);
  for (bool chunked : {false,true}) test([&] {
    model.large_verified=false;
    Client c(port);
    c.write(post+origin+"Expect: 100-continue\r\n"+(chunked?"Transfer-Encoding: ChUnKeD":
        "Content-Length: "+std::to_string(large.size()))+"\r\n\r\n");
    CHECK(c.read(Until::headers)=="HTTP/1.1 100 Continue\r\n\r\n");
    if (!chunked) c.write(large);
    else {
      auto rest=std::string_view(large);
      // When recv fills its 16 KiB buffer, the payload CR is its last byte.
      const size_t first=16385-(chunk(rest.substr(0,16000)).size()-16000);
      CHECK(chunk(rest.substr(0,first)).size()==16385);
      for (size_t n : std::array<size_t,4>{first,1,8192,131071}) {
        c.write(chunk(rest.substr(0,n)));
        rest.remove_prefix(n);
      }
      c.write(chunk(rest)+"0\r\nX-Trace: yes\r\n\r\n");
    }
    auto reply=c.read();
    auto packet=json_body(reply);
    CHECK(model.large_verified && packet.get("usage") && packet.get("usage")->get_int("prompt_tokens")>100000);
    CHECK(field(first_choice(packet),"message").get_str("content")=="ok");
  });
  const std::string te="Transfer-Encoding: chunked\r\n\r\n";
  for (const auto& [status,header] : std::vector<std::pair<int,std::string>>{
      {400,"Content-Length: 1\r\nContent-Length: 1\r\n\r\nx"},
      {400,"Content-Length: 0\r\n"+te+"0\r\n\r\n"},
      {400,"Content-Length : 0\r\n\r\n"},
      {400,"Content-Length: 18446744073709551616\r\n\r\n"},
      {400,"Bad-Header\r\n\r\n"},
      {400,"Transfer-Encoding: notchunked\r\n\r\n0\r\n\r\n"},
      {400,te+"z\r\n"},{400,te+"1\r\nx!\r\n"},{400,te+"1\r\nx\r\n0\r\n"},
      {400,te+"0\r\nContent-Length: 4\r\n\r\n"},
      {400,"Content-Length: 100\r\n\r\n{}"},
      {411,"\r\n"},{413,"Content-Length: 16777217\r\nExpect: 100-continue\r\n\r\n"},
      {413,te+"1000001\r\n"},{417,"Content-Length: 0\r\nExpect: surprise\r\n\r\n"},
      {431,"X-Long: "+std::string(65510,'x')+"\r\n\r\n"}}) test([&] {
    const auto resp=request(post+header,true);
    CHECK(resp.starts_with("HTTP/1.1 "+std::to_string(status)+" "));
    CHECK(resp.find("100 Continue")==resp.npos);
    CHECK(resp.find("Empty request body")==resp.npos && resp.find(" at byte ")==resp.npos);
  });
  const auto stream_body=body.substr(0,body.size()-1)+R"(,"stream":true,"stream_options":{"include_usage":true}})";
  test([&] {
    auto stream=request(post+origin+"X-Inkling-Prefill: 1\r\n"+te+chunk(stream_body)+"0\r\n\r\n");
    CHECK(stream.find(allow)!=stream.npos && stream.find(": inkling-prefill ")!=stream.npos);
    CHECK(stream.find("\"choices\":[]")!=stream.npos && stream.ends_with("data: [DONE]\n\n"));
  });

  // Synchronize on the model boundary. No sleeps, readiness polling or fixed ports.
  for (bool sse : {false,true}) for (bool prefill : {false,true}) test([&] {
    auto sync=std::make_shared<Cancellation>();
    sync->prefill=prefill;
    model.next=sync;
    Client c(port);
    {
      Resume unblock{sync->closed};
      c.write(framed(sse ? stream_body : body));
      CHECK(sync->entered.get_future().wait_for(10s)==std::future_status::ready);
      health(); // /health must not be waiting on the held inference mutex.
      c.abort_request();
    }
    auto aborted=sync->aborted.get_future();
    CHECK(aborted.wait_for(10s)==std::future_status::ready && aborted.get());
    check_json_reply(request(framed(body)));
  });

  // Pause an in-memory write at a known model or response boundary. Even a
  // failing assertion releases the writer before the jthread is joined.
  auto pause_write=[&](const std::string& payload, std::string_view marker, auto run) {
    std::promise<void> reached, resume;
    auto resumed=resume.get_future();
    std::string wire;
    std::jthread writer([&] {
      bool held=false;
      server.chat_completions(payload,[&](std::string_view bytes) {
        if (!held && bytes.find(marker)!=bytes.npos) {
          held=true;
          reached.set_value();
          resumed.wait();
        }
        wire.append(bytes);
        return true;
      });
    });
    {
      Resume unblock{resume};
      CHECK(reached.get_future().wait_for(3s)==std::future_status::ready);
      run();
    }
    writer.join();
    return wire;
  };
  auto while_held=[&](auto run) {
    // Prefill is inside both the gate and with_model. A socket waiter must
    // leave without either of these being released on disconnect or shutdown.
    auto holder=pause_write(stream_body,R"("prefill_progress":)",[&] {
      const int entries=model_entries;
      run();
      CHECK(model_entries==entries);
    });
    check_stream(holder);
  };
  auto observe_queue=[&] {
    auto signal=std::make_shared<std::promise<void>>();
    auto waiting=signal->get_future();
    queue_probe=signal;
    return waiting;
  };
  auto enqueue=[&](Client& client, const std::string& payload, bool sse) {
    auto waiting=observe_queue();
    client.write(framed(payload));
    CHECK(waiting.wait_for(3s)==std::future_status::ready);
    if (!sse) return std::string{};
    auto got=client.read(Until::two_comments,3s);
    CHECK(got.find("data:")==got.npos);
    return got;
  };

  // Exercise one waiter and two competing waiters. The JSON client stays
  // silent through two confirmed heartbeats on the streaming connection.
  for (bool with_json : {false,true}) test([&] {
    Client stream(port);
    std::unique_ptr<Client> buffered;
    std::string got;
    while_held([&] {
      if (with_json) {
        buffered=std::make_unique<Client>(port);
        enqueue(*buffered,body,false);
      }
      got=enqueue(stream,stream_body,true);
      if (buffered) {
        fd_set readable{};
        FD_SET(buffered->s,&readable);
        timeval immediate{};
        CHECK(::select(0,&readable,nullptr,nullptr,&immediate)==0);
      }
    });
    check_stream(got+stream.read(),true);
    if (buffered) check_json_reply(buffered->read());
  });

  // SD_SEND leaves the client able to receive. EOF proves the server noticed
  // the disconnect and dropped the waiter before the holder was released.
  for (bool sse : {true,false}) test([&] {
    while_held([&] {
      Client queued(port);
      auto got=enqueue(queued,sse ? stream_body : body,sse);
      CHECK(!::shutdown(queued.s,SD_SEND));
      got+=queued.read(Until::eof,2s);
      if (sse) CHECK(sse_data(got,true).empty());
      else CHECK(got.empty());
    });
  });

  // Block the first final write, including prompt errors. Another request must
  // be able to enter the model and finish while the write is still blocked.
  const std::string empty_messages=R"({"stream":true,"messages":[]})";
  for (const auto& payload : {stream_body,body,empty_messages}) test([&] {
    const bool sse=payload==stream_body;
    auto wire=pause_write(payload,sse ? R"("finish_reason":"stop")" : "",[&] {
      check_json_reply(request(framed(body)));
    });
    if (sse) check_stream(wire);
    else if (payload==body) check_json_reply(wire);
    else check_error(json_body(wire,400),"invalid_request_error","Expected at least one message");
  });

  // An idle validation error is HTTP JSON. After queue comments it must be
  // exactly one in-band error and one terminal marker, with the same type.
  auto image_payload=[](std::string_view bytes) {
    return std::string(R"({"stream":true,"messages":[{"role":"user","content":[{"type":"image_url",)")+
        R"("image_url":"data:image/png;base64,)"+std::string(bytes)+R"("}]}]})";
  };
  // Malformed PNG magic must return HTTP 400 JSON before opening SSE, even with vision_progress.
  test([&] {
    auto payload=image_payload("AA==");
    payload.insert(1,R"("vision_progress":true,)");
    check_error(json_body(request(framed(payload)),400),"invalid_request_error",
                "image data does not match declared MIME type");
  });
  // Valid PNG header still reaches prepare_multimodal and emits vision_progress before mid-encode error.
  test([&] {
    auto payload=image_payload("iVBORw0KGgoA");
    payload.insert(1,R"("vision_progress":true,)");
    const auto frames=sse_frames(request(framed(payload)),false);
    CHECK(frames.size()==3);
    CHECK(field(frames[0],"vision_progress").get_str("phase")=="load");
    const auto& encode=field(frames[1],"vision_progress");
    CHECK(encode.get_str("phase")=="encode" && encode.get_int("image")==1 && encode.get_int("total")==1);
    check_error(frames[2],"invalid_request_error","invalid image");
  });
  struct Failure { std::string payload; int status; const char* message; };
  for (const auto& [payload,status,message] : std::vector<Failure>{
      {stream_body.substr(0,stream_body.size()-1)+R"(,"stop":5})",400,
       "Expected a nonempty stop string of at most 65536 bytes"},
      {empty_messages,400,"Expected at least one message"},
      {image_payload("iVBORw0KGgoA"),400,"invalid image"},
      {image_payload("iVBORw0KGgoB"),500,"projector failure"},
      {image_payload("iVBORw0KGgoC"),400,"context full"}}) test([&] {
    const auto type=status==400 ? "invalid_request_error" : "server_error";
    check_error(json_body(request(framed(payload)),status),type,message);
    Client queued(port);
    std::string got;
    while_held([&] { got=enqueue(queued,payload,true); });
    const auto frames=sse_frames(got+queued.read(),true);
    CHECK(frames.size()==1);
    check_error(frames.front(),type,message);
  });
  test([&] {
    Client queued(port);
    std::string got;
    while_held([&] {
      got=enqueue(queued,stream_body,true);
      fail_load=true;
    });
    const auto frames=sse_frames(got+queued.read(),true);
    CHECK(frames.size()==1);
    check_error(frames.front(),"server_error","scripted load failure");
  });
  test([&] {
    model.fail_generation=true;
    const auto frames=sse_frames(request(framed(stream_body)),false);
    CHECK(frames.size()==2);
    check_role(frames.front());
    check_error(frames.back(),"server_error","scripted generation failure");
  });

  // A partial header, role or prefill write cannot be followed by another
  // write, even if the transport throws instead of returning false.
  for (int fail_at : {1,2,3}) test([&] {
    int writes=0;
    server.chat_completions(stream_body,[&](std::string_view) {
      if (++writes==fail_at) throw std::runtime_error("broken transport");
      return true;
    });
    CHECK(writes==fail_at);
    check_json_reply(request(framed(body)));
  });

  // The holder is in-memory, so serve() can and must drain its socket workers
  // without waiting for the holder. Waiting just for socket EOF would miss this.
  test([&] {
    while_held([&] {
      Client queued(port);
      enqueue(queued,body,false);
      server.stop();
      CHECK(served.get_future().wait_for(2s)==std::future_status::ready);
      CHECK(queued.read(Until::eof,2s).empty());
    });
  });

  // Standalone calls can still queue after stop(). Re-entering another server
  // from a queued comment must leave the outer stream's headers intact.
  test([&] {
    LoopbackModel other_model(tok);
    ServerCallbacks other_cb;
    other_cb.models.push_back(info);
    other_cb.with_model=[&](std::string_view,const auto& use,std::string&) {
      use(other_model);
      return true;
    };
    HttpServer other(std::move(other_cb));
    std::promise<void> second_comment;
    std::string outer_wire, inner_wire;
    std::jthread waiter;
    while_held([&] {
      auto waiting=observe_queue();
      waiter=std::jthread([&] {
        int comments=0;
        server.chat_completions(stream_body,[&](std::string_view bytes) {
          outer_wire.append(bytes);
          if (bytes!=kQueued) return true;
          if (++comments==1) {
            other.chat_completions(body,[&](std::string_view inner) {
              inner_wire.append(inner);
              return true;
            });
          } else if (comments==2) {
            second_comment.set_value();
          }
          return true;
        });
      });
      CHECK(waiting.wait_for(3s)==std::future_status::ready);
      CHECK(second_comment.get_future().wait_for(3s)==std::future_status::ready);
    });
    waiter.join();
    check_json_reply(inner_wire);
    check_stream(outer_wire,true);
  });
  if (failed) std::printf("Loopback: %d passed, %d failed\n",passed,failed);
  CHECK(!failed);
  std::printf("PASS %d Winsock loopback cases, including four disconnect/retry pairs\n",passed);
}
