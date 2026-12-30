// Winsock loopback, real HTTP/SSE and BPE, scripted model. No HIP imports.
#include "server.h"
#include "tokenizer.h"
#include <winsock2.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using namespace rdna4;
using namespace std::chrono_literals;
#define CHECK(c) do { if (!(c)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #c); } while (0)

struct Client {
  SOCKET s;
  explicit Client(int port) : s(::socket(AF_INET,SOCK_STREAM,IPPROTO_TCP)) {
    CHECK(s != INVALID_SOCKET);
    sockaddr_in addr{};
    addr.sin_family=AF_INET;
    addr.sin_port=htons(static_cast<u_short>(port));
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    DWORD timeout=10000;
    ::setsockopt(s,SOL_SOCKET,SO_RCVTIMEO,reinterpret_cast<const char*>(&timeout),sizeof(timeout));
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
  std::string read(bool interim=false) {
    std::string response;
    char buf[8192];
    for (;;) {
      int n=::recv(s,buf,sizeof(buf),0);
      CHECK(n>=0);
      if (!n) return response;
      response.append(buf,n);
      if (interim && response.ends_with("\r\n\r\n")) return response;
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
  std::vector<int> encode(const std::string& s,bool bos) const override { return tok.encode(s,bos); }
  std::string decode(const std::vector<int>& ids,bool skip) const override { return tok.decode(ids,skip); }
  GenResult generate(GenRequest g) override {
    CHECK(!g.allowed_fn && g.max_new == 2);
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
json::Value json_body(const std::string& response) {
  CHECK(response.starts_with("HTTP/1.1 200 "));
  const auto pos=response.find("\r\n\r\n");
  CHECK(pos!=response.npos);
  return json::parse(std::string_view(response).substr(pos+4));
}
} // namespace

void test_server_hardening(const rdna4::Tokenizer& tok) {
  LoopbackModel model(tok);
  ServerCallbacks cb;
  RegisteredModelInfo info;
  info.id="local";
  info.context_length=294912;
  cb.models.push_back(info);
  cb.active_model=[]{return "local";};
  std::mutex inference;
  std::atomic<int> model_entries = 0; // The real with_model may switch models on entry.
  cb.with_model=[&](std::string_view,const auto& use,std::string&){
    ++model_entries;
    std::lock_guard lock(inference);
    use(model);
    return true;
  };
  std::promise<int> ready;
  cb.on_listen=[&](int port){ ready.set_value(port); };
  cb.queue_keepalive_ms=50;
  HttpServer server(std::move(cb));
  std::string error;
  std::jthread worker([&] {
    if (!server.serve("127.0.0.1",0,&error)) ready.set_value(-1);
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
  test([&]{ CHECK(health().find(allow)!=std::string::npos); });
  test([&]{
    auto models=json_body(request("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    CHECK(models.get("data") && models.get("data")->as_array().at(0).get_int("context_length")==294912);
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
    CHECK(c.read(true)=="HTTP/1.1 100 Continue\r\n\r\n");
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
    CHECK(packet.get("choices")->as_array().at(0).get("message")->get_str("content")=="ok");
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
    c.write(framed(sse ? stream_body : body));
    CHECK(sync->entered.get_future().wait_for(10s)==std::future_status::ready);
    health(); // /health must not be waiting on the held inference mutex.
    c.abort_request();
    sync->closed.set_value();
    auto aborted=sync->aborted.get_future();
    CHECK(aborted.wait_for(10s)==std::future_status::ready && aborted.get());
    CHECK(json_body(request(framed(body))).get("choices")->as_array().at(0).get_str("finish_reason")=="stop");
  });
  // Queue cases. A second request waits while the scripted model is held.
  auto hold=[&](Client& holder) {
    auto sync=std::make_shared<Cancellation>();
    sync->prefill=false;
    model.next=sync;
    holder.write(framed(stream_body));
    CHECK(sync->entered.get_future().wait_for(10s)==std::future_status::ready);
    return sync;
  };
  auto release=[&](Client& holder, Cancellation& sync) {
    holder.abort_request();
    sync.closed.set_value();
    auto aborted=sync.aborted.get_future();
    CHECK(aborted.wait_for(10s)==std::future_status::ready && aborted.get());
  };
  // A queued stream announces itself. A queued non-streaming request cannot, so
  // several keep-alive intervals without a byte on the wire stand in for it.
  auto wait_queued=[&](Client& queued, bool sse) {
    std::string got;
    if (sse) {
      char buf[4096];
      while (got.find(": queued\n\n")==got.npos) {
        int n=::recv(queued.s,buf,sizeof(buf),0);
        CHECK(n>0);
        got.append(buf,n);
      }
    } else {
      fd_set readable{};
      FD_SET(queued.s,&readable);
      timeval quarter_second{0,250000};
      CHECK(::select(0,&readable,nullptr,nullptr,&quarter_second)==0);
    }
    return got;
  };
  // A queued stream gets its headers and ": queued" comments, then exactly one
  // normal reply. A queued non-streaming request stays silent until its JSON reply.
  for (bool sse : {true,false}) test([&] {
    Client holder(port);
    auto sync=hold(holder);
    Client queued(port);
    queued.write(framed(sse ? stream_body : body));
    auto got=wait_queued(queued,sse);
    if (sse) {
      CHECK(got.starts_with("HTTP/1.1 200 ") && got.find("text/event-stream")!=got.npos);
      CHECK(got.find("data:")==got.npos);
    }
    release(holder,*sync);
    got+=queued.read();
    if (sse) {
      CHECK(got.find("HTTP/1.1",1)==got.npos);
      CHECK(got.find("\"finish_reason\":\"stop\"")!=got.npos && got.ends_with("data: [DONE]\n\n"));
    } else {
      CHECK(got.find(": queued")==got.npos);
      CHECK(json_body(got).get("choices")->as_array().at(0).get("message")->get_str("content")=="ok");
    }
  });
  // A client that leaves while queued never reaches with_model. The half-close
  // keeps its socket writable, so only the disconnect check can notice it. The
  // read returns once the server has dropped the request.
  for (bool sse : {true,false}) test([&] {
    Client holder(port);
    auto sync=hold(holder);
    Client queued(port);
    queued.write(framed(sse ? stream_body : body));
    auto got=wait_queued(queued,sse);
    const int entries=model_entries;
    CHECK(!::shutdown(queued.s,SD_SEND));
    release(holder,*sync);
    got+=queued.read();
    CHECK(model_entries==entries);
    CHECK(got.find("data:")==got.npos && got.find("\"choices\"")==got.npos);
  });
  // The slot is free as soon as generation ends. A client that is slow to take
  // its final bytes does not hold up the next request.
  for (bool sse : {true,false}) test([&] {
    std::promise<void> reached, resume;
    auto resumed=resume.get_future();
    std::string wire;
    bool held=false;
    std::jthread slow([&] {
      server.chat_completions(sse ? stream_body : body, [&](std::string_view bytes) {
        if (!held && (!sse || bytes.find("[DONE]")!=bytes.npos)) {
          held=true;
          reached.set_value();
          resumed.wait();
        }
        wire.append(bytes);
        return true;
      });
    });
    {
      struct Resume { std::promise<void>& p; ~Resume(){ p.set_value(); } } unblock{resume};
      CHECK(reached.get_future().wait_for(10s)==std::future_status::ready);
      CHECK(json_body(request(framed(body))).get("choices")->as_array().at(0).get_str("finish_reason")=="stop");
    }
    slow.join();
    if (sse) CHECK(wire.ends_with("data: [DONE]\n\n"));
    else CHECK(json_body(wire).get("choices")->as_array().at(0).get("message")->get_str("content")=="ok");
  });
  // A request error found after the wait keeps its client error type, although
  // a queued stream has to carry it in-band.
  test([&] {
    const auto bad=stream_body.substr(0,stream_body.size()-1)+R"(,"stop":5})";
    const auto direct=request(framed(bad));
    CHECK(direct.starts_with("HTTP/1.1 400 ") && direct.find("invalid_request_error")!=direct.npos);
    Client holder(port);
    auto sync=hold(holder);
    Client queued(port);
    queued.write(framed(bad));
    auto got=wait_queued(queued,true);
    release(holder,*sync);
    got+=queued.read();
    CHECK(got.find("HTTP/1.1",1)==got.npos && got.ends_with("data: [DONE]\n\n"));
    CHECK(got.find("invalid_request_error")!=got.npos && got.find("server_error")==got.npos);
  });
  if (failed) std::printf("Loopback: %d passed, %d failed\n",passed,failed);
  CHECK(!failed);
  std::printf("PASS %d Winsock loopback cases, including four disconnect/retry pairs\n",passed);
}
