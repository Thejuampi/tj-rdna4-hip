#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif

#include "server.h"
#include "chat_turn.h"
#include "batch_scheduler.h"
#include "chat_template.h"
#include "tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <ctime>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rdna4 {
namespace {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
std::string ascii_lower(std::string_view sv) {
  std::string out(sv);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string trim_ows(std::string_view sv) {
  size_t b = 0;
  while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r')) ++b;
  size_t e = sv.size();
  while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r')) --e;
  return std::string(sv.substr(b, e - b));
}

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::string format_wsa_error(const char* prefix, int code) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "%s (WSA error %d)", prefix, code);
  return std::string(buf);
}

const char* http_status_text(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 417: return "Expectation Failed";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    default: return "Error";
  }
}

bool send_all(SOCKET sock, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    int chunk = static_cast<int>(std::min<size_t>(len - off, 1024 * 1024));
    int n = ::send(sock, data + off, chunk, 0);
    // WSAEventSelect puts batch sockets into nonblocking mode. Wait for
    // send capacity only on this worker, with the same 30s send deadline.
    if (n == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK) {
      fd_set writable{};
      FD_SET(sock, &writable);
      timeval timeout{30, 0};
      if (::select(0, nullptr, &writable, nullptr, &timeout) > 0) continue;
    }
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_all(SOCKET sock, std::string_view sv) {
  return send_all(sock, sv.data(), sv.size());
}

bool send_json_response(const HttpWrite& write, int code, const json::Value& body_val) {
  std::string body = json::dumps(body_val);
  std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + http_status_text(code) +
                    "\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n";
  return write(hdr) && write(body);
}

bool send_error_json(const HttpWrite& write, int code, std::string_view msg,
                     const char* error_code = nullptr, bool stream_open = false) {
  json::Value err = json::Value::object();
  err.set("message", json::Value(msg));
  err.set("type", code < 500 ? "invalid_request_error" : "server_error");
  if (error_code) err.set("code", error_code);
  json::Value root = json::Value::object();
  root.set("error", std::move(err));
  if (stream_open) {
    // The HTTP status is already committed, so the error has to travel in-band.
    return write("data: " + json::dumps_compact(root) + "\n\ndata: [DONE]\n\n");
  }
  return send_json_response(write, code, root);
}

MultimodalImageInput decode_image_url(std::string_view url, uint64_t max_bytes) {
  constexpr std::string_view prefix = "data:image/";
  constexpr std::string_view separator = ";base64,";
  const auto end = url.find(';');
  if (!url.starts_with(prefix) || end == url.npos || end <= prefix.size() ||
      !url.substr(end).starts_with(separator)) {
    throw std::invalid_argument("expected a data:image/...;base64,... URL");
  }
  if (!std::isalnum(static_cast<unsigned char>(url[prefix.size()])))
    throw std::invalid_argument("invalid image MIME type");
  for (unsigned char c : url.substr(prefix.size(), end - prefix.size())) {
    if (!std::isalnum(c) && c != '.' && c != '+' && c != '-' && c != '_')
      throw std::invalid_argument("invalid image MIME type");
  }

  auto data = url.substr(end + separator.size());
  if (data.empty() || data.size() % 4) throw std::invalid_argument("invalid base64 image length");
  const size_t padding = data.ends_with("==") ? 2 : data.ends_with('=') ? 1 : 0;
  const size_t size = data.size() / 4 * 3 - padding;
  if (size > max_bytes) throw std::invalid_argument("image exceeds max_image_bytes");
  data.remove_suffix(padding);

  MultimodalImageInput image;
  image.mime = ascii_lower(url.substr(5, end - 5));
  image.bytes.reserve(size);
  uint32_t bits = 0;
  int pending = 0;
  for (unsigned char c : data) {
    unsigned value;
    if (c >= 'A' && c <= 'Z') value = c - 'A';
    else if (c >= 'a' && c <= 'z') value = c - 'a' + 26;
    else if (c >= '0' && c <= '9') value = c - '0' + 52;
    else if (c == '+') value = 62;
    else if (c == '/') value = 63;
    else throw std::invalid_argument("invalid base64 image character or padding");
    bits = (bits << 6) | value;
    pending += 6;
    if (pending >= 8) {
      pending -= 8;
      image.bytes.push_back(static_cast<uint8_t>(bits >> pending));
    }
  }
  if (bits & ((1u << pending) - 1)) throw std::invalid_argument("invalid base64 image padding bits");
  // The projector receives only bytes, so catch conflicting MIME declarations
  // here. The actual decoder checks the full header, dimensions and contents.
  const std::string_view raw(reinterpret_cast<const char*>(image.bytes.data()), image.bytes.size());
  if ((raw.starts_with("\x89PNG\r\n\x1a\n") && image.mime != "image/png" && image.mime != "image/x-png") ||
      (raw.starts_with("\xff\xd8\xff") && image.mime != "image/jpeg" && image.mime != "image/jpg" &&
       image.mime != "image/pjpeg") ||
      ((raw.starts_with("GIF87a") || raw.starts_with("GIF89a")) && image.mime != "image/gif") ||
      (raw.starts_with("BM") && image.mime != "image/bmp" && image.mime != "image/x-ms-bmp") ||
      (raw.starts_with("RIFF") && raw.size() >= 12 && raw.substr(8, 4) == "WEBP" && image.mime != "image/webp"))
    throw std::invalid_argument("image MIME type does not match the data");
  return image;
}

std::vector<MultimodalImageInput> extract_images(const json::Value& req, const RegisteredModelInfo& model) {
  if (!model.has_projector) throw std::invalid_argument("selected model has no image projector configured");
  std::vector<MultimodalImageInput> images;
  for (const auto& message : req.get("messages")->as_array()) {
    const auto* content = message.get("content");
    if (!content || !content->is_array()) {
      if (content && content->is_object())
        throw std::invalid_argument("image parts must be inside a message content array");
      continue;
    }
    for (const auto& part : content->as_array()) {
      if (part.is_array()) throw std::invalid_argument("nested message content arrays are invalid");
      const auto type = part.get_str("type");
      if (type != "image_url" && type != "input_image" && type != "image") continue;
      if (images.size() >= model.max_images) throw std::invalid_argument("too many images (max_images)");
      const auto* payload = part.get("image_url");
      auto alternative = [&](const char* key, bool allowed) {
        if (const auto* field = part.get(key)) {
          if (!allowed || payload) throw std::invalid_argument("invalid or ambiguous image fields");
          payload = field;
        }
      };
      alternative("url", type != "image_url");
      alternative("image", type == "image");
      if (payload && payload->is_object()) payload = payload->get("url");
      if (!payload || !payload->is_string()) throw std::invalid_argument("missing or invalid image URL");
      images.push_back(decode_image_url(payload->as_string(), model.max_image_bytes));
    }
  }
  if (images.empty()) throw std::invalid_argument("expected an image part in a message content array");
  return images;
}

bool send_sse_headers(const HttpWrite& write) {
  static constexpr std::string_view kHdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n\r\n";
  return write(kHdr);
}

bool send_sse_chunk(const HttpWrite& write,
                    const json::Value& base,
                    const json::Value& delta,
                    const char* finish_reason = nullptr,
                    const json::Value* usage = nullptr,
                    const json::Value* prefill_progress = nullptr) {
  json::Value choice = json::Value::object();
  choice.set("index", 0);
  choice.set("delta", delta);
  choice.set("finish_reason", finish_reason ? json::Value(finish_reason) : json::Value(nullptr));

  json::Value choices = json::Value::array();
  choices.push_back(std::move(choice));

  json::Value pkt = base;
  pkt.set("object", json::Value("chat.completion.chunk"));
  pkt.set("choices", std::move(choices));
  if (usage && !usage->is_null()) {
    pkt.set("usage", *usage);
  }
  if (prefill_progress) {
    pkt.set("prefill_progress", *prefill_progress);
  }

  std::string frame = "data: " + json::dumps_compact(pkt) + "\n\n";
  return write(frame);
}

auto make_prefill_reporter(const HttpWrite& client, const json::Value& base, bool inkling) {
  return [client, &base, inkling](int loaded, int total, int cached, int computed, double elapsed_ms) {
    if (!std::isfinite(elapsed_ms) || elapsed_ms < 0.0) elapsed_ms = 0.0;
    const int remaining = total - loaded;
    const double tok_s = computed > 0 && elapsed_ms >= 50.0 ? computed * 1000.0 / elapsed_ms : 0.0;
    const double eta_s = tok_s > 0.0 ? remaining / tok_s : 0.0;
    json::Value progress = json::Value::object();
    progress.set("loaded", loaded);
    progress.set("total", total);
    progress.set("cached", cached);
    progress.set("computed", computed);
    progress.set("remaining", remaining);
    progress.set("elapsed_ms", elapsed_ms);
    progress.set("tok_s", tok_s);
    progress.set("eta_s", std::isfinite(eta_s) ? eta_s : 0.0);

    if (inkling) {
      char comment[96];
      std::snprintf(comment, sizeof(comment), ": inkling-prefill %d %d %d %.0f\n\n",
                    loaded, total, computed, std::min(elapsed_ms, static_cast<double>(UINT32_MAX)));
      if (!client(comment)) return false;
    }
    return send_sse_chunk(client, base, json::Value::object(), nullptr, nullptr, &progress);
  };
}

bool send_sse_done(const HttpWrite& write) {
  static constexpr std::string_view kDone = "data: [DONE]\n\n";
  return write(kDone);
}

bool send_chat_completion_response(const HttpWrite& write,
                                   const json::Value& base,
                                   json::Value message,
                                   const char* finish_reason,
                                   const json::Value& usage) {
  json::Value choice = json::Value::object();
  choice.set("index", 0);
  choice.set("message", std::move(message));
  choice.set("finish_reason", json::Value(finish_reason));

  json::Value choices = json::Value::array();
  choices.push_back(std::move(choice));

  json::Value resp = base;
  resp.set("object", json::Value("chat.completion"));
  if (!usage.is_null() && !usage.empty()) {
    resp.set("usage", usage);
  }
  resp.set("choices", std::move(choices));
  return send_json_response(write, 200, resp);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::unordered_map<std::string, std::string> headers;
  std::string body;
};

/// Buffered socket reader preserving pre-read bytes across header/body boundaries.
class SocketReader {
public:
  explicit SocketReader(SOCKET sock) : sock_(sock) {}

  bool read_line(std::string& out, size_t max_len) {
    out.clear();
    for (;;) {
      if (pos_ == buf_.size() && !fill()) return false;
      const auto nl = buf_.find('\n', pos_);
      const size_t n = (nl == buf_.npos ? buf_.size() : nl) - pos_;
      if (out.size() + n > max_len + 1) {
        too_long = true;
        return false;
      }
      out.append(buf_, pos_, n);
      pos_ += n;
      if (nl == buf_.npos) continue;
      ++pos_;
      // Strip CR only after joining fragments. It may be in the prior recv.
      if (out.empty() || out.back() != '\r') return false;
      out.pop_back();
      return out.find('\r') == out.npos;
    }
  }
  bool too_long = false;

  bool read_exact(size_t n, std::string& out) {
    while (n > 0) {
      if (pos_ < buf_.size()) {
        size_t take = std::min(n, buf_.size() - pos_);
        out.append(buf_, pos_, take);
        pos_ += take;
        n -= take;
        compact_if_empty();
        continue;
      }
      if (!fill()) return false;
    }
    return true;
  }

private:
  using Clock = std::chrono::steady_clock;

  bool fill() {
    // Headers, chunk framing and the body share one budget, even on trickle reads.
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline_ - Clock::now());
    if (left.count() <= 0) return false;
    const DWORD timeout = static_cast<DWORD>(left.count());
    if (::setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO,
                     reinterpret_cast<const char*>(&timeout), sizeof(timeout)) != 0) return false;
    char tmp[16384];
    int r = ::recv(sock_, tmp, sizeof(tmp), 0);
    if (r <= 0 || Clock::now() >= deadline_) return false;
    buf_.assign(tmp, static_cast<size_t>(r));
    pos_ = 0;
    return true;
  }

  void compact_if_empty() {
    if (pos_ >= buf_.size()) {
      buf_.clear();
      pos_ = 0;
    }
  }

  SOCKET sock_;
  const Clock::time_point deadline_ = Clock::now() + std::chrono::seconds(30);
  std::string buf_;
  size_t pos_ = 0;
};

bool parse_hex_size(std::string_view sv, size_t& out) {
  auto semi = sv.find(';');
  if (semi != std::string_view::npos) sv = sv.substr(0, semi);
  std::string trimmed = trim_ows(sv);
  if (trimmed.empty()) return false;
  uint64_t val = 0;
  auto res = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val, 16);
  if (res.ec != std::errc{} || res.ptr != trimmed.data() + trimmed.size()) {
    return false;
  }
  out = static_cast<size_t>(val);
  return static_cast<uint64_t>(out) == val;
}

bool parse_dec_size(std::string_view sv, size_t& out) {
  std::string trimmed = trim_ows(sv);
  if (trimmed.empty()) return false;
  for (char c : trimmed) {
    if (c < '0' || c > '9') return false;
  }
  uint64_t val = 0;
  auto res = std::from_chars(trimmed.data(), trimmed.data() + trimmed.size(), val, 10);
  if (res.ec != std::errc{} || res.ptr != trimmed.data() + trimmed.size()) {
    return false;
  }
  out = static_cast<size_t>(val);
  return static_cast<uint64_t>(out) == val;
}

bool header_token(std::string_view s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) {
    return std::isalnum(c) || std::string_view("!#$%&'*+-.^_\x60|~").find(c) != std::string_view::npos;
  });
}

bool parse_header(std::string_view line, std::string& key, std::string& value) {
  const auto colon = line.find(':');
  if (colon == line.npos || !header_token(line.substr(0, colon))) return false;
  auto raw = line.substr(colon + 1);
  for (unsigned char c : raw) if ((c < 32 && c != '\t') || c == 127) return false;
  key = ascii_lower(line.substr(0, colon));
  value = trim_ows(raw);
  return true;
}

// Exactly one request per connection. All final responses declare Connection: close.
int read_http_request(SOCKET sock, HttpRequest& req, std::string& err_msg) {
  SocketReader reader(sock);
  auto fail = [&](int code, const char* why) { err_msg = why; return code; };
  std::string line, key, value;
  auto bad_header = [&] {
    return reader.too_long ? fail(431, "Request headers too large") : fail(400, "Malformed HTTP header");
  };
  if (!reader.read_line(line, kMaxHeaderBytes)) return bad_header();
  size_t bytes = line.size() + 2;
  const auto first = line.find(' ');
  const auto last = line.rfind(' ');
  if (first == line.npos || last <= first + 1 || !header_token(std::string_view(line).substr(0, first)) ||
      (line.substr(last + 1) != "HTTP/1.1" && line.substr(last + 1) != "HTTP/1.0"))
    return fail(400, "Malformed request line");
  req.method = line.substr(0, first);
  auto target = std::string_view(line).substr(first + 1, last - first - 1);
  if (!target.starts_with('/') || std::any_of(target.begin(), target.end(), [](unsigned char c) {
        return c <= 32 || c == 127;
      })) return fail(400, "Invalid request target");
  req.path = target.substr(0, target.find('?'));

  for (;;) {
    if (!reader.read_line(line, kMaxHeaderBytes)) return bad_header();
    if ((bytes += line.size() + 2) > kMaxHeaderBytes) return fail(431, "Request headers too large");
    if (line.empty()) break;
    if (!parse_header(line, key, value)) return bad_header();
    if ((key == "content-length" || key == "transfer-encoding" || key == "expect" ||
         key == "host" || key == "origin") && req.headers.contains(key))
      return fail(400, "Duplicate HTTP header");
    req.headers[key] = value;
  }
  const auto te = req.headers.find("transfer-encoding");
  const auto cl = req.headers.find("content-length");
  const bool chunked = te != req.headers.end();
  size_t length = 0;
  if (chunked && (cl != req.headers.end() || ascii_lower(te->second) != "chunked"))
    return fail(400, "Ambiguous or unsupported transfer encoding");
  if (cl != req.headers.end() && !parse_dec_size(cl->second, length))
    return fail(400, "Invalid Content-Length");
  if (length > kMaxBodyBytes) return fail(413, "Request body exceeds 16 MiB limit");
  if (!chunked && cl == req.headers.end() && req.method == "POST") return fail(411, "Missing request length");
  if (auto it = req.headers.find("expect"); it != req.headers.end()) {
    if (ascii_lower(it->second) != "100-continue") return fail(417, "Unsupported expectation");
    if (!send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n")) return -1;
  }
  if (!chunked) {
    req.body.reserve(length);
    return reader.read_exact(length, req.body) ? 0 : fail(400, "Truncated request body");
  }
  for (;;) {
    if (!reader.read_line(line, 4096) || !parse_hex_size(line, length))
      return fail(400, "Malformed chunk size");
    if (!length) break;
    if (length > kMaxBodyBytes - req.body.size()) return fail(413, "Request body exceeds 16 MiB limit");
    if (!reader.read_exact(length, req.body)) return fail(400, "Truncated chunk data");
    if (!reader.read_line(line, 0) || !line.empty()) return fail(400, "Malformed chunk terminator");
  }
  for (;;) {
    if (!reader.read_line(line, 4096)) return fail(400, "Incomplete chunk trailers");
    if (line.empty()) return 0;
    if ((bytes += line.size() + 2) > kMaxHeaderBytes) return fail(431, "Request headers too large");
    if (!parse_header(line, key, value) || key == "content-length" || key == "transfer-encoding")
      return fail(400, "Malformed chunk trailer");
  }
}

// Allow local browser clients without exposing the unauthenticated API to
// arbitrary web origins. Origin must contain only a loopback host and optional port.
bool loopback_origin(std::string_view origin) {
  if (origin.starts_with("http://")) origin.remove_prefix(7);
  else if (origin.starts_with("https://")) origin.remove_prefix(8);
  else return false;
  for (std::string_view host : {"localhost", "127.0.0.1", "[::1]"}) {
    if (!origin.starts_with(host)) continue;
    const auto tail = origin.substr(host.size());
    size_t port = 0;
    return tail.empty() || (tail.starts_with(':') && parse_dec_size(tail.substr(1), port) &&
                             port > 0 && port <= 65535 && tail.find_first_of(" \t") == tail.npos);
  }
  return false;
}

// Called on model progress, including non-streaming prefill and private tokens.
// Winsock reports both FIN and reset as readable. Never block on a live socket.
bool peer_disconnected(SOCKET client) {
  fd_set read{};
  FD_SET(client, &read);
  timeval immediate{};
  const int ready = ::select(0, &read, nullptr, nullptr, &immediate);
  if (ready <= 0) return ready == SOCKET_ERROR;
  char byte;
  return ::recv(client, &byte, 1, MSG_PEEK) <= 0;
}

int resolve_max_tokens(const json::Value& req, int default_max) {
  int64_t limit = 0;
  for (auto key : {"max_tokens", "max_completion_tokens"}) {
    const auto* v = req.get(key);
    if (!v || v->is_null()) continue;
    if (!v->is_int() || v->as_int() <= 0)
      throw std::invalid_argument(std::string(key) + " must be a positive integer");
    if (limit && limit != v->as_int()) throw std::invalid_argument("Conflicting completion limits");
    limit = v->as_int();
  }
  return limit ? static_cast<int>(std::min<int64_t>(limit, default_max)) : default_max;
}

const json::Value* request_tools(const json::Value& req) {
  const auto* tools = req.get("tools");
  return tools && tools->is_array() && !tools->empty() ? tools : nullptr;
}

void validate_options(const json::Value& req) {
  for (const auto key : {"stream", "parallel_tool_calls"})
    if (auto* v = req.get(key); v && !v->is_null() && !v->is_bool())
      throw std::invalid_argument(std::string(key) + " must be a boolean");
  if (auto* v = req.get("stream_options"); v && !v->is_null()) {
    const auto* include = v->get("include_usage");
    if (!v->is_object() || (include && !include->is_bool()))
      throw std::invalid_argument("Invalid stream_options.include_usage");
  }
  if (auto* v = req.get("tools"); v && !v->is_null() && !v->is_array())
    throw std::invalid_argument("Expected tools array");
  if (auto* v = req.get("tool_choice"); v && !v->is_null()) {
    if (v->is_object() && v->get_str("type", "function") != "function")
      throw std::invalid_argument("Expected function tool_choice");
    if (!request_tools(req) && !(v->is_string() && (v->as_string() == "auto" || v->as_string() == "none")))
      throw std::invalid_argument("tool_choice requires tools");
  }
  if (auto* v = req.get("response_format"); v && !v->is_null()) {
    const auto type = v->get_str("type");
    const auto* spec = v->get("json_schema");
    const auto* schema = spec ? spec->get("schema") : nullptr;
    if (type != "text" && type != "json_object" && !(type == "json_schema" && schema && schema->is_object()))
      throw std::invalid_argument("Invalid response_format or missing json_schema.schema");
  }
}

} // namespace

struct HttpServer::Impl {
  explicit Impl(ServerCallbacks callbacks) : cb(std::move(callbacks)) {
    if (cb.max_slots == 2) scheduler = std::make_unique<BatchScheduler>(cb);
    WSADATA wsa{};
    wsa_ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    last_usage = json::Value::object();
  }

  ~Impl() {
    stop();
    wait_for_workers();
    scheduler.reset();
    if (wsa_ok) {
      ::WSACleanup();
    }
  }

  void stop() {
    std::lock_guard<std::mutex> lk(sock_mu);
    {
      std::lock_guard gate_lock(gate_mu);
      running.store(false);
    }
    gate_cv.notify_all();
    if (scheduler) {
      scheduler->stop();
      batch_stopped = true;
    }
    if (listen_sock != INVALID_SOCKET) {
      ::closesocket(listen_sock);
      listen_sock = INVALID_SOCKET;
    }
    for (SOCKET cs : client_socks) {
      ::shutdown(cs, SD_BOTH);
    }
  }

  void wait_for_workers() {
    std::unique_lock<std::mutex> lk(worker_mu);
    worker_cv.wait(lk, [&]() { return active_workers == 0; });
  }

  void handle_connection(SOCKET client);
  ChatResult run_batch(SOCKET, BatchRequest, const ChatStream&, const std::function<bool()>& heartbeat);
  void handle_chat_completions(std::string_view body, const HttpWrite& client, bool inkling_prefill,
                               SOCKET socket = INVALID_SOCKET);
  void record_usage(std::string model, json::Value usage) {
    std::lock_guard lock(status_mu);
    last_model = std::move(model);
    last_usage = std::move(usage);
  }
  void begin_current(std::string model) {
    std::lock_guard lock(status_mu);
    current_active = true;
    current_model = std::move(model);
    current_phase = "starting";
    current_prompt_tokens = current_prompt_processed = current_cached_tokens = current_computed_tokens = 0;
    current_completion_tokens = 0;
    current_prompt_tps = current_response_tps = 0.0;
    current_started = std::chrono::steady_clock::now();
    current_decode_started = {};
    current_token_times.clear();
  }
  void update_current_prefill(int loaded, int total, int cached, int computed, double elapsed_ms) {
    std::lock_guard lock(status_mu);
    if (!current_active) return;
    current_phase = "prefill";
    current_prompt_tokens = total;
    current_prompt_processed = loaded;
    current_cached_tokens = cached;
    current_computed_tokens = computed;
    current_prompt_tps = computed > 0 && elapsed_ms > 0.0 ? computed * 1000.0 / elapsed_ms : 0.0;
  }
  void update_current_token() {
    std::lock_guard lock(status_mu);
    if (!current_active) return;
    const auto now = std::chrono::steady_clock::now();
    if (current_phase != "decode") {
      current_phase = "decode";
      current_decode_started = now;
      current_token_times.clear();
    }
    ++current_completion_tokens;
    current_token_times.push_back(now);
    while (!current_token_times.empty() && now - current_token_times.front() > std::chrono::seconds(2))
      current_token_times.pop_front();
    if (current_token_times.size() >= 2) {
      const double elapsed = std::chrono::duration<double>(now - current_decode_started).count();
      const double window = std::max(0.5, std::min(2.0, elapsed));
      current_response_tps = (current_token_times.size() - 1) / window;
    } else {
      current_response_tps = 0.0;
    }
  }
  void rewind_current_tokens(size_t removed) {
    std::lock_guard lock(status_mu);
    if (!current_active) return;
    current_completion_tokens -= static_cast<int>(std::min<size_t>(removed, static_cast<size_t>(current_completion_tokens)));
    current_token_times.clear();
    current_response_tps = 0.0;
  }
  void finish_current() {
    std::lock_guard lock(status_mu);
    current_active = false;
    current_phase = "idle";
    current_response_tps = 0.0;
    current_token_times.clear();
  }
  struct CurrentGuard {
    Impl* self;
    ~CurrentGuard() { if (self) self->finish_current(); }
  };

  ServerCallbacks cb;
  std::unique_ptr<BatchScheduler> scheduler;
  std::atomic<bool> batch_stopped{false};
  bool wsa_ok = false;

  // One request runs on the GPU at a time. The rest wait here, where a
  // streaming client can be kept alive, instead of inside the model lock.
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool gate_busy = false;

  std::atomic<bool> running{false};
  std::mutex sock_mu;
  SOCKET listen_sock = INVALID_SOCKET;
  std::unordered_set<SOCKET> client_socks;

  std::mutex worker_mu;
  std::condition_variable worker_cv;
  size_t active_workers = 0;

  std::mutex status_mu;
  std::string last_model;
  json::Value last_usage;
  bool current_active = false;
  std::string current_model, current_phase = "idle";
  int current_prompt_tokens = 0, current_prompt_processed = 0, current_cached_tokens = 0;
  int current_computed_tokens = 0, current_completion_tokens = 0;
  double current_prompt_tps = 0.0, current_response_tps = 0.0;
  std::chrono::steady_clock::time_point current_started{}, current_decode_started{};
  std::deque<std::chrono::steady_clock::time_point> current_token_times;
};

HttpServer::HttpServer(ServerCallbacks cb) : impl_(std::make_unique<Impl>(std::move(cb))) {}

HttpServer::~HttpServer() = default;

void HttpServer::stop() {
  impl_->stop();
}

bool HttpServer::serve(const std::string& host, int port, std::string* err) {
  if (!impl_->wsa_ok) {
    if (err) *err = "WSAStartup failed";
    return false;
  }
  if (impl_->cb.models.empty() || !impl_->cb.with_model || !impl_->cb.active_model) {
    if (err) *err = "ServerCallbacks requires registered models and model access callbacks";
    return false;
  }
  if (port < 0 || (!port && !impl_->cb.on_listen) || port > 65535) {
    if (err) *err = "Invalid port";
    return false;
  }

  struct addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;

  std::string host_str = host.empty() ? "127.0.0.1" : host;
  std::string port_str = std::to_string(port);
  struct addrinfo* res = nullptr;
  int gai = ::getaddrinfo(host_str.c_str(), port_str.c_str(), &hints, &res);
  if (gai != 0 || !res) {
    hints.ai_family = AF_UNSPEC;
    gai = ::getaddrinfo(host_str.c_str(), port_str.c_str(), &hints, &res);
  }
  if (gai != 0 || !res) {
    if (err) *err = format_wsa_error("getaddrinfo failed", gai);
    return false;
  }

  SOCKET ls = INVALID_SOCKET;
  int last_err = 0;
  for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
    SOCKET s = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (s == INVALID_SOCKET) {
      last_err = ::WSAGetLastError();
      continue;
    }
    int yes = 1;
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
    if (::bind(s, p->ai_addr, static_cast<int>(p->ai_addrlen)) == SOCKET_ERROR) {
      last_err = ::WSAGetLastError();
      ::closesocket(s);
      continue;
    }
    if (::listen(s, SOMAXCONN) == SOCKET_ERROR) {
      last_err = ::WSAGetLastError();
      ::closesocket(s);
      continue;
    }
    ls = s;
    break;
  }
  ::freeaddrinfo(res);

  if (ls == INVALID_SOCKET) {
    if (err) *err = format_wsa_error("Failed to bind/listen", last_err);
    return false;
  }

  {
    std::lock_guard<std::mutex> lk(impl_->sock_mu);
    impl_->listen_sock = ls;
    impl_->running.store(true);
  }
  if (impl_->cb.on_listen) {
    sockaddr_storage address{};
    int len = sizeof(address);
    if (::getsockname(ls, reinterpret_cast<sockaddr*>(&address), &len) == SOCKET_ERROR) {
      if (err) *err = format_wsa_error("getsockname failed", ::WSAGetLastError());
      impl_->stop();
      return false;
    }
    impl_->cb.on_listen(ntohs(address.ss_family == AF_INET ?
        reinterpret_cast<sockaddr_in*>(&address)->sin_port : reinterpret_cast<sockaddr_in6*>(&address)->sin6_port));
  }

  while (impl_->running.load()) {
    SOCKET client = ::accept(ls, nullptr, nullptr);
    if (client == INVALID_SOCKET) {
      if (!impl_->running.load()) break;
      int werr = ::WSAGetLastError();
      if (werr == WSAEINTR || werr == WSAECONNRESET) continue;
      if (err) *err = format_wsa_error("accept failed", werr);
      break;
    }

    {
      std::scoped_lock lk(impl_->sock_mu, impl_->worker_mu);
      if (!impl_->running.load()) {
        ::closesocket(client);
        break;
      }
      if (impl_->active_workers >= impl_->cb.max_workers) {
        ::closesocket(client);
        continue;
      }
      impl_->client_socks.insert(client);
      ++impl_->active_workers;
    }

    try {
      std::thread([this, client]() {
        try { impl_->handle_connection(client); }
        catch (const std::exception& e) { std::fprintf(stderr, "[HTTP] worker: %s\n", e.what()); }
      }).detach();
    } catch (const std::system_error&) {
      std::scoped_lock lock(impl_->sock_mu, impl_->worker_mu);
      impl_->client_socks.erase(client);
      ::closesocket(client);
      --impl_->active_workers;
      impl_->worker_cv.notify_all();
    }
  }

  impl_->stop();
  impl_->wait_for_workers();
  return true;
}

void HttpServer::Impl::handle_connection(SOCKET client) {
  struct Guard {
    Impl* self;
    SOCKET s;
    ~Guard() {
      {
        std::lock_guard<std::mutex> lk(self->sock_mu);
        self->client_socks.erase(s);
      }
      ::shutdown(s, SD_SEND);
      ::closesocket(s);
      {
        std::lock_guard<std::mutex> lk(self->worker_mu);
        --self->active_workers;
        self->worker_cv.notify_all();
      }
    }
  } guard{this, client};

  int nodelay = 1;
  ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
  const DWORD send_timeout_ms = 30000;
  if (::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO,
                   reinterpret_cast<const char*>(&send_timeout_ms), sizeof(send_timeout_ms)) != 0) return;

  HttpRequest req;
  std::string err_msg;
  int rc = read_http_request(client, req, err_msg);
  if (rc < 0) return;
  const auto origin = req.headers.find("origin");
  const bool cors = origin != req.headers.end() && loopback_origin(origin->second);
  const HttpWrite write = [&](std::string_view data) {
    if (cors && data.starts_with("HTTP/1.1 ")) {
      auto hdr = std::string(data);
      hdr.insert(hdr.find("\r\n"), "\r\nVary: Origin\r\nAccess-Control-Allow-Origin: " + origin->second);
      return send_all(client, hdr);
    }
    return send_all(client, data);
  };
  if (rc > 0) {
    send_error_json(write, rc, err_msg);
    return;
  }

  if (req.method == "OPTIONS" && (req.path == "/health" || req.path == "/v1/models" ||
                                  req.path == "/v1/chat/completions")) {
    write("HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
          "Access-Control-Allow-Headers: Content-Type, Authorization, X-Inkling-Prefill\r\n"
          "Connection: close\r\n\r\n");
    return;
  }
  if (req.method == "GET") {
    if (req.path == "/health") {
      auto active = cb.active_model();
      json::Value models = json::Value::array();
      for (const auto& model : cb.models) models.push_back(model.id);
      json::Value body = json::Value::object();
      body.set("status", "ok");
      body.set("active_model", active.empty() ? json::Value() : json::Value(std::move(active)));
      body.set("models", std::move(models));
      send_json_response(write, 200, body);
      return;
    }
    if (req.path == "/v1/models") {
      json::Value data = json::Value::array();
      for (const auto& entry : cb.models) {
        json::Value model = json::Value::object();
        model.set("id", entry.id);
        model.set("object", "model");
        model.set("owned_by", "local");
        model.set("context_length", entry.context_length);
        model.set("max_output_tokens", entry.max_output_tokens);
        data.push_back(std::move(model));
      }

      json::Value root = json::Value::object();
      root.set("object", json::Value("list"));
      root.set("data", std::move(data));
      send_json_response(write, 200, root);
      return;
    }
    if (req.path == "/status" || req.path == "/muse/status") {
      auto dflash = cb.dflash_status ? cb.dflash_status() : json::Value();
      json::Value root = json::Value::object();
      root.set("status", "ok");
      {
        std::lock_guard<std::mutex> lk(status_mu);
        root.set("model", last_model.empty() ? json::Value() : json::Value(last_model));
        root.set("last", last_usage);
        json::Value current = json::Value::object();
        current.set("active", current_active);
        current.set("model", current_model.empty() ? json::Value() : json::Value(current_model));
        current.set("phase", current_phase);
        current.set("prompt_tokens", current_prompt_tokens);
        current.set("prompt_tokens_processed", current_prompt_processed);
        current.set("cached_prompt_tokens", current_cached_tokens);
        current.set("computed_prompt_tokens", current_computed_tokens);
        current.set("completion_tokens", current_completion_tokens);
        current.set("prompt_token/s", current_prompt_tps);
        current.set("response_token/s", current_response_tps);
        const double decode_elapsed = current_active && current_phase == "decode" ? std::chrono::duration<double>(std::chrono::steady_clock::now() - current_decode_started).count() : 0.0;
        current.set("decode_elapsed_seconds", decode_elapsed);
        const double elapsed = current_active ? std::chrono::duration<double>(std::chrono::steady_clock::now() - current_started).count() : 0.0;
        current.set("elapsed_seconds", elapsed);
        root.set("current", std::move(current));
        root.set("dflash", std::move(dflash));
      }
      send_json_response(write, 200, root);
      return;
    }
    send_error_json(write, 404, "Not found");
    return;
  }

  if (req.method == "POST" && req.path == "/v1/chat/completions") {
    const auto header = req.headers.find("x-inkling-prefill");
    handle_chat_completions(req.body, write, header != req.headers.end() && header->second == "1",
                            client);
    return;
  }

  send_error_json(write, 404, "Not found");
}

void HttpServer::chat_completions(std::string_view body, const HttpWrite& write, bool inkling_prefill) {
  impl_->handle_chat_completions(body, write, inkling_prefill);
}

ChatResult HttpServer::Impl::run_batch(SOCKET socket, BatchRequest request, const ChatStream& events,
                                       const std::function<bool()>& heartbeat) {
  struct CloseEvent {
    WSAEVENT handle = WSA_INVALID_EVENT;
    SOCKET socket;
    ~CloseEvent() {
      if (handle == WSA_INVALID_EVENT) return;
      WSAEventSelect(socket, nullptr, 0);
      u_long blocking = 0;
      ioctlsocket(socket, FIONBIO, &blocking);
      WSACloseEvent(handle);
    }
  } closed{WSA_INVALID_EVENT, socket};
  if (socket != INVALID_SOCKET) {
    closed.handle = WSACreateEvent();
    if (closed.handle == WSA_INVALID_EVENT || WSAEventSelect(socket, closed.handle, FD_CLOSE))
      throw std::runtime_error("Cannot subscribe to socket close");
    if (events.disconnected()) return {};
  }
  auto transport = std::make_shared<SynchronousTransport>();
  transport->stream = &events;
  request.fallback = transport;
  auto channel = scheduler->submit(std::move(request));
  struct Cancel {
    RequestChannel& channel;
    SynchronousTransport& transport;
    bool done = false;
    ~Cancel() {
      if (!done) channel.cancel();
      std::lock_guard lock(transport.mutex);
      transport.stream = nullptr;
    }
  } guard{*channel, *transport};
  HANDLE handles[] = {channel->ready(), closed.handle};
  const DWORD count = socket == INVALID_SOCKET ? 1 : 2;
  const DWORD interval = static_cast<DWORD>(std::max(50, cb.queue_keepalive_ms));
  for (;;) {
    if (count == 2 && WaitForSingleObject(closed.handle, 0) == WAIT_OBJECT_0) return {};
    auto event = channel->pop();
    if (auto* delta = std::get_if<json::Value>(&event)) {
      if (!events.on_delta(*delta)) return {};
    } else if (auto* p = std::get_if<PrefillProgress>(&event)) {
      if (!events.on_prefill(p->loaded, p->total, p->cached, p->computed, p->elapsed_ms)) return {};
    } else if (auto* final = std::get_if<ChatResult>(&event)) {
      guard.done = true;
      return std::move(*final);
    } else if (auto* failure = std::get_if<std::exception_ptr>(&event)) {
      guard.done = true;
      std::rethrow_exception(*failure);
    } else {
      const DWORD timeout = events.on_delta && !channel->admitted() ? interval : INFINITE;
      const auto ready = WaitForMultipleObjects(count, handles, FALSE, timeout);
      if (ready == WAIT_FAILED || ready == WAIT_OBJECT_0 + 1) return {};
      if (ready == WAIT_TIMEOUT && !channel->admitted()) {
        std::lock_guard lock(transport->mutex);
        if (!channel->admitted() && !heartbeat()) return {};
      }
    }
  }
}

void HttpServer::Impl::handle_chat_completions(std::string_view body, const HttpWrite& write, bool inkling_prefill,
                                               SOCKET socket) {
  // A transport may throw after a partial write. Never attempt another response.
  bool broken = false;
  const HttpWrite client = [&](std::string_view bytes) noexcept {
    if (broken) return false;
    try {
      broken = !write(bytes);
    } catch (...) {
      broken = true;
    }
    return !broken;
  };
  if (body.size() > kMaxBodyBytes) {
    send_error_json(client, 413, "Request body exceeds 16 MiB limit");
    return;
  }
  if (body.empty()) {
    send_error_json(client, 400, "Empty request body");
    return;
  }

  json::Value req;
  std::string parse_err;
  if (!json::try_parse(body, req, &parse_err) || !req.is_object()) {
    send_error_json(client, 400, parse_err.empty() ? "Invalid JSON body" : parse_err);
    return;
  }

  auto model = cb.models.begin();
  if (const auto* requested = req.get("model")) {
    const auto end = cb.models.end();
    model = requested->is_string()
        ? std::find_if(model, end, [&](const RegisteredModelInfo& entry) {
            return entry.id == requested->as_string();
          })
        : end;
    if (model == end) {
      auto id = requested->is_string() ? requested->as_string() : json::dumps_compact(*requested);
      send_error_json(client, 404, "Model '" + id + "' not found", "model_not_found");
      return;
    }
  } else if (cb.models.size() != 1) {
    send_error_json(client, 400, "Missing required field 'model'");
    return;
  }

  int limit;
  SamplerParams sampler;
  try {
    validate_options(req);
    limit = resolve_max_tokens(req, model->max_output_tokens);
    sampler = SamplerParams::from_json(req, model->sampling_defaults);
  } catch (const std::exception& e) {
    send_error_json(client, 400, e.what());
    return;
  }

  json::Value base = json::Value::object();
  base.set("id", json::Value("chatcmpl-" + std::to_string(now_ns())));
  base.set("model", model->id);
  base.set("created", static_cast<int64_t>(std::time(nullptr)));

  bool stream = req.get_bool("stream", false);
  const auto* options = req.get("stream_options");
  const bool explicit_usage = options && options->contains("include_usage");
  const bool usage_frame = explicit_usage && options->get_bool("include_usage");
  if (stream && usage_frame) base.set("usage", nullptr);
  req.set("reasoning_effort", effort(req, cb.default_reasoning_effort));

  bool stream_open = false, delta_sent = false;
  auto open_stream = [&] {
    if (!stream_open) stream_open = send_sse_headers(client);
    return stream_open;
  };
  auto fail = [&](int code, std::string_view message) {
    if (!broken) send_error_json(client, code, message, nullptr, stream_open);
  };
  try {
    std::vector<MultimodalImageInput> images;
    if (request_has_images(req)) images = extract_images(req, *model);
    ChatStream events;
    if (socket != INVALID_SOCKET)
      events.disconnected = [this, socket] { return !running.load() || peer_disconnected(socket); };
    if (events.disconnected && events.disconnected()) return;
    if (stream) {
      events.on_delta = [&](const json::Value& delta) {
        if (!open_stream() || !send_sse_chunk(client, base, delta)) return false;
        delta_sent = true;
        return true;
      };
      events.on_prefill = make_prefill_reporter(client, base, inkling_prefill);
    }

    events.on_token = [this] { update_current_token(); };
    events.on_rewind = [this](size_t removed) { rewind_current_tokens(removed); };
    auto prefill_reporter = std::move(events.on_prefill);
    events.on_prefill = [this, prefill_reporter = std::move(prefill_reporter)](int loaded, int total, int cached, int computed, double ms) {
      update_current_prefill(loaded, total, cached, computed, ms);
      return !prefill_reporter || prefill_reporter(loaded, total, cached, computed, ms);
    };
    ChatResult result;
    if (scheduler && (socket != INVALID_SOCKET || !batch_stopped)) {
      begin_current(model->id);
      CurrentGuard current_guard{this};
      result = run_batch(socket, {*model, std::move(req), std::move(images), limit, sampler}, events,
                         [&] { return open_stream() && client(": queued\n\n"); });
      if (broken || result.usage.is_null()) return;
      record_usage(model->id, result.usage);
    } else {
      // Only socket requests depend on serve(). Check peers independently of the
      // heartbeat cadence, without holding the gate mutex across callbacks or I/O.
      {
        using Clock = std::chrono::steady_clock;
        const auto stopped = [&] { return events.disconnected && !running.load(); };
        std::unique_lock lk(gate_mu);
        if (gate_busy && !stopped()) {
          const auto waited_from = Clock::now();
          const auto interval = std::chrono::milliseconds(std::max(50, cb.queue_keepalive_ms));
          auto heartbeat = waited_from + interval;
          if (cb.on_queued) {
            lk.unlock();
            cb.on_queued();
            lk.lock();
          }
          while (gate_busy && !stopped()) {
            if (events.disconnected) {
              lk.unlock();
              if (events.disconnected()) return;
              lk.lock();
              if (!gate_busy || stopped()) break;
            }
            const auto now = Clock::now();
            if (stream && now >= heartbeat) {
              lk.unlock();
              if (!open_stream() || !client(": queued\n\n")) return;
              heartbeat = Clock::now() + interval;
              lk.lock();
            } else if (events.disconnected) {
              const auto poll = now + std::chrono::milliseconds(100);
              gate_cv.wait_until(lk, stream ? std::min(heartbeat, poll) : poll);
            } else if (stream) {
              gate_cv.wait_until(lk, heartbeat);
            } else {
              gate_cv.wait(lk);
            }
          }
          events.queue_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - waited_from).count();
        }
        if (stopped()) return;
        gate_busy = true;
      }
      struct GateGuard {
        Impl* self;
        void release() {
          if (!self) return;
          {
            std::lock_guard<std::mutex> lk(self->gate_mu);
            self->gate_busy = false;
          }
          self->gate_cv.notify_one();
          self = nullptr;
        }
        ~GateGuard() { release(); }
      } gate_guard{this};
      if (events.queue_wait_ms > 1000.0) {
        std::printf("[QUEUE] waited %.0f ms for the engine\n", events.queue_wait_ms);
        std::fflush(stdout);
      }
      // The client may have left while it waited. Drop the request here, before
      // with_model switches models for it.
      if (events.disconnected && events.disconnected()) return;

      begin_current(model->id);
      CurrentGuard current_guard{this};
      std::string error;
      const bool ran = cb.with_model(model->id, [&](ModelSession& session) {
        if (events.disconnected && events.disconnected()) return;
        auto prompt = prepare_prompt(session, *model, req, images);
        result = generate_chat(session, std::move(prompt), req, model->context_length, limit, sampler, events);
      }, error);
      if (!ran) throw std::runtime_error(error);
      if (broken || result.usage.is_null()) return;
      // Publish usage in generation order, then release the gate before final I/O.
      record_usage(model->id, result.usage);
      gate_guard.release();
    }

    const bool has_call = !result.tool_calls.empty();
    json::Value message = json::Value::object();
    if (has_call) {
      if (stream) {
        for (size_t i = 0; i < result.tool_calls.size(); ++i)
          result.tool_calls[i].set("index", static_cast<int>(i));
      }
      message.set("tool_calls", std::move(result.tool_calls));
    }
    if (stream) {
      if (has_call && !events.on_delta(message)) return;
      // Preserve the legacy finish-frame usage when the client sends no option.
      if (!send_sse_chunk(client, base, json::Value::object(), result.finish_reason,
                          explicit_usage ? nullptr : &result.usage)) return;
      if (usage_frame) {
        auto pkt = base;
        pkt.set("object", "chat.completion.chunk");
        pkt.set("choices", json::Value::array());
        pkt.set("usage", std::move(result.usage));
        if (!client("data: " + json::dumps_compact(pkt) + "\n\n")) return;
      }
      send_sse_done(client);
    } else {
      message.set("role", "assistant");
      message.set("content", has_call && result.content.empty() ? json::Value(nullptr)
                                                               : json::Value(std::move(result.content)));
      if (!result.reasoning.empty()) message.set("reasoning_content", std::move(result.reasoning));
      send_chat_completion_response(client, base, std::move(message), result.finish_reason, result.usage);
    }
  } catch (const std::invalid_argument& e) {
    // Queue comments alone don't turn a validation failure into a backend error.
    fail(delta_sent ? 500 : 400, e.what());
  } catch (const std::exception& e) {
    fail(500, e.what());
  }
}

} // namespace rdna4
