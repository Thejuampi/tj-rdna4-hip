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
#include "chat_template.h"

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
constexpr int kMaxToolRounds = 10;
constexpr const char* kCycleNotice = "\n\n[Se interrumpió la generación por repetición.]";
constexpr const char* kToolFormatError = "Error de formato. No se ejecutó la herramienta.";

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

void strip_trailing_fffd(std::string& s) {
  constexpr std::string_view kFffd = "\xEF\xBF\xBD";
  while (s.size() >= kFffd.size() &&
         s.compare(s.size() - kFffd.size(), kFffd.size(), kFffd) == 0) {
    s.resize(s.size() - kFffd.size());
  }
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
    if (n <= 0) {
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_all(SOCKET sock, std::string_view sv) {
  return send_all(sock, sv.data(), sv.size());
}

bool send_json_response(SOCKET sock, int code, const json::Value& body_val) {
  std::string body = json::dumps(body_val);
  std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + http_status_text(code) +
                    "\r\nContent-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n";
  return send_all(sock, hdr) && send_all(sock, body);
}

bool send_error_json(SOCKET sock, int code, std::string_view msg, const char* error_code = nullptr) {
  json::Value err = json::Value::object();
  err.set("message", json::Value(msg));
  err.set("type", code < 500 ? "invalid_request_error" : "server_error");
  if (error_code) err.set("code", error_code);
  json::Value root = json::Value::object();
  root.set("error", std::move(err));
  return send_json_response(sock, code, root);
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

// Finish rendering, projection and context checks before sending any SSE bytes.
bool prepare_prompt(SOCKET client, ModelSession& session, const RegisteredModelInfo& model,
                    const json::Value& req, const std::vector<MultimodalImageInput>& images,
                    bool with_tools, EncodedPrompt& out) {
  std::string prompt;
  RenderedPrompt rendered;
  try {
    if (images.empty()) {
      prompt = with_tools ? render_tools(req) : render_plain(req);
    } else {
      const auto marker = session.media_marker();
      rendered = with_tools ? render_tools_multimodal(req, marker) : render_plain_multimodal(req, marker);
    }
  } catch (const std::exception& e) {
    send_error_json(client, 400, e.what());
    return false;
  }
  if (images.empty()) {
    out.ids = session.encode(prompt, true);
  } else {
    std::string error;
    bool client_error = false;
    if (!session.prepare_multimodal(rendered, images, out, error, client_error)) {
      send_error_json(client, client_error ? 400 : 500, error);
      return false;
    }
  }
  if (out.ids.size() >= static_cast<size_t>(model.context_length)) {
    send_error_json(client, 400, "context full");
    return false;
  }
  return true;
}

bool send_sse_headers(SOCKET sock) {
  static constexpr std::string_view kHdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n\r\n";
  return send_all(sock, kHdr);
}

bool send_sse_chunk(SOCKET sock,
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
  return send_all(sock, frame);
}

auto make_prefill_reporter(SOCKET client, const json::Value& base, bool inkling, bool& client_broken) {
  return [client, &base, inkling, &client_broken](int loaded, int total, int cached,
                                                 int computed, double elapsed_ms) {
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
      if (!send_all(client, comment)) {
        client_broken = true;
        return false;
      }
    }
    client_broken = !send_sse_chunk(client, base, json::Value::object(), nullptr, nullptr, &progress);
    return !client_broken;
  };
}

bool send_sse_done(SOCKET sock) {
  static constexpr std::string_view kDone = "data: [DONE]\n\n";
  return send_all(sock, kDone);
}

bool send_chat_completion_response(SOCKET sock,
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
  return send_json_response(sock, 200, resp);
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

  void seed(std::string initial) {
    buf_ = std::move(initial);
    pos_ = 0;
  }

  bool read_line(std::string& out, size_t max_len) {
    out.clear();
    while (true) {
      for (size_t i = pos_; i < buf_.size(); ++i) {
        if (buf_[i] == '\n') {
          size_t end = i;
          if (end > pos_ && buf_[end - 1] == '\r') --end;
          if (out.size() + (end - pos_) > max_len) return false;
          out.append(buf_, pos_, end - pos_);
          pos_ = i + 1;
          compact_if_empty();
          return true;
        }
      }
      size_t avail = buf_.size() - pos_;
      if (out.size() + avail > max_len) return false;
      out.append(buf_, pos_, avail);
      buf_.clear();
      pos_ = 0;
      if (!fill()) return false;
    }
  }

  bool read_exact(size_t n, std::string& out) {
    size_t start_size = out.size();
    out.reserve(start_size + n);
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
  bool fill() {
    char tmp[16384];
    int r = ::recv(sock_, tmp, sizeof(tmp), 0);
    if (r <= 0) return false;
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

/// Reads HTTP/1.1 request line, headers, and Content-Length or chunked body.
/// Returns 0 on success, or an HTTP error status code (400/413/431) or -1 on EOF/socket error.
int read_http_request(SOCKET sock, HttpRequest& req, std::string& err_msg) {
  std::string raw;
  size_t hdr_end = std::string::npos;
  size_t sep_len = 4;

  while (true) {
    char tmp[8192];
    int n = ::recv(sock, tmp, sizeof(tmp), 0);
    if (n <= 0) return -1;
    raw.append(tmp, static_cast<size_t>(n));
    hdr_end = raw.find("\r\n\r\n");
    if (hdr_end != std::string::npos) {
      sep_len = 4;
      break;
    }
    size_t lf_end = raw.find("\n\n");
    if (lf_end != std::string::npos) {
      hdr_end = lf_end;
      sep_len = 2;
      break;
    }
    if (raw.size() > kMaxHeaderBytes) {
      err_msg = "Request headers too large";
      return 431;
    }
  }

  std::string_view hdr_block(raw.data(), hdr_end);
  std::string leftover = raw.substr(hdr_end + sep_len);

  size_t line_end = hdr_block.find('\n');
  std::string_view req_line = (line_end == std::string_view::npos) ? hdr_block : hdr_block.substr(0, line_end);
  if (!req_line.empty() && req_line.back() == '\r') req_line.remove_suffix(1);

  size_t sp1 = req_line.find(' ');
  if (sp1 == std::string_view::npos) {
    err_msg = "Malformed request line";
    return 400;
  }
  size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string_view::npos) {
    err_msg = "Malformed request line";
    return 400;
  }
  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
  size_t qpos = target.find('?');
  req.path = std::string(qpos == std::string_view::npos ? target : target.substr(0, qpos));

  size_t cur = (line_end == std::string_view::npos) ? hdr_block.size() : line_end + 1;
  while (cur < hdr_block.size()) {
    size_t nl = hdr_block.find('\n', cur);
    std::string_view line = (nl == std::string_view::npos) ? hdr_block.substr(cur) : hdr_block.substr(cur, nl - cur);
    cur = (nl == std::string_view::npos) ? hdr_block.size() : nl + 1;
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) continue;
    size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    std::string key = ascii_lower(trim_ows(line.substr(0, colon)));
    std::string val = trim_ows(line.substr(colon + 1));
    req.headers[std::move(key)] = std::move(val);
  }

  if (auto it = req.headers.find("expect"); it != req.headers.end()) {
    if (ascii_lower(it->second) == "100-continue") {
      if (!send_all(sock, "HTTP/1.1 100 Continue\r\n\r\n")) return -1;
    }
  }

  SocketReader reader(sock);
  reader.seed(std::move(leftover));

  auto te_it = req.headers.find("transfer-encoding");
  bool is_chunked = (te_it != req.headers.end() && ascii_lower(te_it->second).find("chunked") != std::string::npos);

  if (is_chunked) {
    std::string line;
    while (true) {
      if (!reader.read_line(line, 4096)) {
        err_msg = "Incomplete chunked body";
        return 400;
      }
      size_t chunk_sz = 0;
      if (!parse_hex_size(line, chunk_sz)) {
        err_msg = "Invalid chunk size";
        return 400;
      }
      if (chunk_sz == 0) {
        // Consume optional trailers until blank line.
        while (reader.read_line(line, 4096)) {
          if (line.empty()) break;
        }
        break;
      }
      if (chunk_sz > kMaxBodyBytes || req.body.size() + chunk_sz > kMaxBodyBytes) {
        err_msg = "Request body exceeds 16 MiB limit";
        return 413;
      }
      if (!reader.read_exact(chunk_sz, req.body)) {
        err_msg = "Truncated chunk data";
        return 400;
      }
      // Consume trailing CRLF after chunk payload.
      if (!reader.read_line(line, 16) || !line.empty()) {
        err_msg = "Malformed chunk terminator";
        return 400;
      }
    }
    return 0;
  }

  if (auto cl_it = req.headers.find("content-length"); cl_it != req.headers.end()) {
    size_t cl = 0;
    if (!parse_dec_size(cl_it->second, cl)) {
      err_msg = "Invalid Content-Length";
      return 400;
    }
    if (cl > kMaxBodyBytes) {
      err_msg = "Request body exceeds 16 MiB limit";
      return 413;
    }
    if (cl > 0 && !reader.read_exact(cl, req.body)) {
      err_msg = "Truncated request body";
      return 400;
    }
  }
  return 0;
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

int resolve_max_tokens(const json::Value& req, int default_max) {
  int64_t val = 0;
  if (const json::Value* v = req.get("max_tokens"); v && v->is_number()) {
    val = v->as_int();
  }
  if (val <= 0) {
    if (const json::Value* v = req.get("max_completion_tokens"); v && v->is_number()) {
      val = v->as_int();
    }
  }
  if (val <= 0) return default_max;
  return static_cast<int>(std::min<int64_t>(val, default_max));
}

std::string raw_reasoning_effort(const json::Value& req) {
  std::string level = req.get_str("reasoning_effort", "");
  if (level.empty()) {
    if (const json::Value* r = req.get("reasoning"); r && r->is_object()) {
      level = r->get_str("effort", "");
    }
  }
  return level;
}

struct RouteEntry {
  std::string name;
  std::vector<int> ids;
  bool is_planning = false;
};

int self_token_budget(const json::Value& req, int remaining) {
  const std::string level = effort(req);
  int tokens = 2560;
  if (level == "low") tokens = 512;
  else if (level == "medium") tokens = 1024;
  else if (level == "xhigh") tokens = 4096;
  return std::min(tokens, std::max(256, remaining / 2));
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

} // namespace

struct HttpServer::Impl {
  explicit Impl(ServerCallbacks callbacks) : cb(std::move(callbacks)) {
    WSADATA wsa{};
    wsa_ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    last_usage = json::Value::object();
  }

  ~Impl() {
    stop();
    wait_for_workers();
    if (wsa_ok) {
      ::WSACleanup();
    }
  }

  void stop() {
    running.store(false);
    std::lock_guard<std::mutex> lk(sock_mu);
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
  void handle_chat_completions(SOCKET client, const HttpRequest& req);
  void record_usage(std::string model, json::Value usage) {
    std::lock_guard lock(status_mu);
    last_model = std::move(model);
    last_usage = std::move(usage);
  }
  void run_plain_flow(SOCKET client,
                      ModelSession& session,
                      const RegisteredModelInfo& model,
                      const json::Value& req,
                      const std::vector<MultimodalImageInput>& images,
                      const SamplerParams& sampler,
                      const json::Value& base,
                      int limit,
                      bool stream,
                      bool inkling_prefill);
  void run_tool_flow(SOCKET client,
                     ModelSession& session,
                     const RegisteredModelInfo& model,
                     const json::Value& req,
                     const std::vector<MultimodalImageInput>& images,
                     const SamplerParams& sampler,
                     const json::Value& base,
                     int limit,
                     bool stream,
                     bool inkling_prefill);

  ServerCallbacks cb;
  bool wsa_ok = false;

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
  if (port <= 0 || port > 65535) {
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
      std::lock_guard<std::mutex> lk(impl_->sock_mu);
      if (!impl_->running.load()) {
        ::closesocket(client);
        break;
      }
      impl_->client_socks.insert(client);
    }
    {
      std::lock_guard<std::mutex> wlk(impl_->worker_mu);
      ++impl_->active_workers;
    }

    std::thread([this, client]() {
      impl_->handle_connection(client);
    }).detach();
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
  DWORD rcv_timeout_ms = 30000;
  ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_timeout_ms), sizeof(rcv_timeout_ms));

  HttpRequest req;
  std::string err_msg;
  int rc = read_http_request(client, req, err_msg);
  if (rc < 0) return;
  if (rc > 0) {
    send_error_json(client, rc, err_msg);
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
      send_json_response(client, 200, body);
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
      send_json_response(client, 200, root);
      return;
    }
    if (req.path == "/status" || req.path == "/muse/status") {
      json::Value root = json::Value::object();
      root.set("status", "ok");
      {
        std::lock_guard<std::mutex> lk(status_mu);
        root.set("model", last_model.empty() ? json::Value() : json::Value(last_model));
        root.set("last", last_usage);
      }
      send_json_response(client, 200, root);
      return;
    }
    send_error_json(client, 404, "Not found");
    return;
  }

  if (req.method == "POST" && req.path == "/v1/chat/completions") {
    handle_chat_completions(client, req);
    return;
  }

  send_error_json(client, 404, "Not found");
}

void HttpServer::Impl::handle_chat_completions(SOCKET client, const HttpRequest& http_req) {
  if (http_req.body.empty()) {
    send_error_json(client, 400, "Empty request body");
    return;
  }

  json::Value req;
  std::string parse_err;
  if (!json::try_parse(http_req.body, req, &parse_err) || !req.is_object()) {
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

  SamplerParams sampler;
  try {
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
  const auto inkling_header = http_req.headers.find("x-inkling-prefill");
  const bool inkling_prefill = inkling_header != http_req.headers.end() && inkling_header->second == "1";
  int limit = resolve_max_tokens(req, model->max_output_tokens);

  const json::Value* tools_v = req.get("tools");
  bool has_tools = (tools_v && tools_v->is_array() && !tools_v->empty());

  try {
    std::vector<MultimodalImageInput> images;
    if (request_has_images(req)) {
      try {
        images = extract_images(req, *model);
      } catch (const std::invalid_argument& e) {
        send_error_json(client, 400, e.what());
        return;
      }
    }
    std::string error;
    if (!cb.with_model(model->id, [&](ModelSession& session) {
          if (has_tools) {
            run_tool_flow(client, session, *model, req, images, sampler, base, limit, stream, inkling_prefill);
          } else {
            run_plain_flow(client, session, *model, req, images, sampler, base, limit, stream, inkling_prefill);
          }
        }, error)) {
      send_error_json(client, 500, error);
    }
  } catch (const std::exception& e) {
    send_error_json(client, 500, e.what());
  }
}

void HttpServer::Impl::run_plain_flow(SOCKET client,
                                      ModelSession& session,
                                      const RegisteredModelInfo& model,
                                      const json::Value& req,
                                      const std::vector<MultimodalImageInput>& images,
                                      const SamplerParams& sampler,
                                      const json::Value& base,
                                      int limit,
                                      bool stream,
                                      bool inkling_prefill) {
  EncodedPrompt encoded;
  if (!prepare_prompt(client, session, model, req, images, false, encoded)) return;
  int req_limit = std::min(limit, model.context_length - static_cast<int>(encoded.ids.size()));

  bool headers_sent = false;
  try {
    if (stream) {
      if (!send_sse_headers(client)) return;
      headers_sent = true;
      json::Value role_delta = json::Value::object();
      role_delta.set("role", json::Value("assistant"));
      if (!send_sse_chunk(client, base, role_delta)) return;
    }

    std::vector<int> out_ids;
    size_t sent_bytes = 0;
    bool client_broken = false;

    GenRequest greq;
    greq.prompt_ids = std::move(encoded.ids);
    greq.image_spans = std::move(encoded.image_spans);
    greq.max_new = req_limit;
    greq.sampler = sampler;
    greq.external = true;
    greq.on_token = [&](int tok) -> bool {
      out_ids.push_back(tok);
      if (stream) {
        std::string text = session.decode(out_ids, true);
        strip_trailing_fffd(text);
        if (text.size() > sent_bytes) {
          json::Value d = json::Value::object();
          d.set("content", json::Value(text.substr(sent_bytes)));
          if (!send_sse_chunk(client, base, d)) {
            client_broken = true;
            return false;
          }
          sent_bytes = text.size();
        }
      }
      return true;
    };
    greq.on_rewind = [&](size_t new_len) {
      out_ids.resize(new_len);
      if (stream) {
        std::string t = session.decode(out_ids, true);
        strip_trailing_fffd(t);
        sent_bytes = t.size();
      }
    };

    if (stream) {
      greq.on_prefill = make_prefill_reporter(client, base, inkling_prefill, client_broken);
    }
    int prompt_len = static_cast<int>(greq.prompt_ids.size());
    GenResult res = session.generate(std::move(greq));
    if (client_broken) return;

    std::string text = session.decode(res.out_ids, true);
    bool cyc = res.aborted_cycle;
    if (cyc) {
      strip_trailing_fffd(text);
      text.append(kCycleNotice);
    }

    int out_len = static_cast<int>(res.out_ids.size());
    json::Value usage = build_usage(
        prompt_len, out_len, res.prefill_ms, res.decode_ms,
        res.cached_tokens, res.escapes, res.spec_accepted, sampler.active());
    record_usage(model.id, usage);

    bool has_stop = !res.out_ids.empty() && is_stop_token(res.out_ids.back());
    const char* reason = (has_stop || cyc) ? "stop" : "length";

    if (stream) {
      if (sent_bytes < text.size()) {
        json::Value d = json::Value::object();
        d.set("content", json::Value(text.substr(sent_bytes)));
        if (!send_sse_chunk(client, base, d)) return;
      }
      if (!send_sse_chunk(client, base, json::Value::object(), reason, &usage)) return;
      send_sse_done(client);
    } else {
      json::Value msg = json::Value::object();
      msg.set("role", json::Value("assistant"));
      msg.set("content", json::Value(text));
      send_chat_completion_response(client, base, std::move(msg), reason, usage);
    }
  } catch (const std::exception& e) {
    if (stream && headers_sent) {
      send_sse_chunk(client, base, json::Value::object(), "stop");
      send_sse_done(client);
    } else {
      send_error_json(client, 500, e.what());
    }
  }
}

void HttpServer::Impl::run_tool_flow(SOCKET client,
                                     ModelSession& session,
                                     const RegisteredModelInfo& model,
                                     const json::Value& req,
                                     const std::vector<MultimodalImageInput>& images,
                                     const SamplerParams& sampler,
                                     const json::Value& base,
                                     int limit,
                                     bool stream,
                                     bool inkling_prefill) {
  const json::Value* tools_v = req.get("tools");
  std::vector<std::string> tool_names;
  for (const auto& t : tools_v->as_array()) {
    std::string fname;
    if (const json::Value* fn = t.get("function"); fn && fn->is_object()) {
      fname = fn->get_str("name", "");
    } else {
      fname = t.get_str("name", "");
    }
    if (!fname.empty()) {
      tool_names.push_back(std::move(fname));
    }
  }
  if (tool_names.empty()) {
    send_error_json(client, 400, "No valid tool definitions");
    return;
  }

  // Validate tool_choice before rendering or opening SSE stream.
  std::vector<std::string> outputs;
  std::string choice_mode = "auto";
  if (const json::Value* tc = req.get("tool_choice"); tc && !tc->is_null()) {
    if (tc->is_string()) {
      choice_mode = tc->as_string();
      if (choice_mode == "auto") {
        outputs.push_back("user");
        outputs.insert(outputs.end(), tool_names.begin(), tool_names.end());
      } else if (choice_mode == "none") {
        outputs.push_back("user");
      } else if (choice_mode == "required") {
        outputs = tool_names;
      } else {
        send_error_json(client, 400, "Invalid tool_choice");
        return;
      }
    } else if (tc->is_object()) {
      choice_mode = "function";
      std::string forced;
      if (const json::Value* fn = tc->get("function"); fn && fn->is_object()) {
        forced = fn->get_str("name", "");
      } else {
        forced = tc->get_str("name", "");
      }
      if (std::find(tool_names.begin(), tool_names.end(), forced) == tool_names.end()) {
        send_error_json(client, 400, "Unknown tool");
        return;
      }
      outputs.push_back(std::move(forced));
    } else {
      send_error_json(client, 400, "Invalid tool_choice");
      return;
    }
  } else {
    outputs.push_back("user");
    outputs.insert(outputs.end(), tool_names.begin(), tool_names.end());
  }

  if (choice_mode != "none") {
    outputs.push_back("commentary");
  }
  std::string reff = raw_reasoning_effort(req);
  if (reff != "none" && reff != "off") {
    outputs.push_back("self");
  }

  EncodedPrompt encoded;
  if (!prepare_prompt(client, session, model, req, images, true, encoded)) return;
  auto& ids = encoded.ids;
  int remaining = std::min(limit, model.context_length - static_cast<int>(ids.size()));

  // Precompute prefix token routes corresponding to " to=<recipient><|message|>" minus leading " to".
  std::vector<RouteEntry> active_routes;
  std::unordered_set<std::string> seen_outputs;
  for (const auto& name : outputs) {
    if (!seen_outputs.insert(name).second) continue;
    std::vector<int> tok_seq = session.encode(" to=" + name + "<|message|>", false);
    if (tok_seq.size() > 1) {
      tok_seq.erase(tok_seq.begin());
    }
    if (!tok_seq.empty()) {
      RouteEntry entry;
      entry.name = name;
      entry.ids = std::move(tok_seq);
      entry.is_planning = (name == "self" || name == "commentary");
      active_routes.push_back(std::move(entry));
    }
  }

  auto drop_planning_routes = [&]() {
    bool has_non_planning = std::any_of(active_routes.begin(), active_routes.end(),
                                        [](const RouteEntry& r) { return !r.is_planning; });
    if (has_non_planning) {
      active_routes.erase(
          std::remove_if(active_routes.begin(), active_routes.end(),
                         [](const RouteEntry& r) { return r.is_planning; }),
          active_routes.end());
    }
  };

  auto drop_tool_route = [&](const std::string& tname) {
    bool has_other = std::any_of(active_routes.begin(), active_routes.end(),
                                 [&](const RouteEntry& r) { return r.name != tname; });
    if (has_other) {
      active_routes.erase(
          std::remove_if(active_routes.begin(), active_routes.end(),
                         [&](const RouteEntry& r) { return r.name == tname; }),
          active_routes.end());
    }
  };

  std::vector<int> allowed_buf;
  auto allowed_fn = [&](const std::vector<int>& out_so_far) -> const std::vector<int>* {
    size_t max_len = 0;
    for (const auto& r : active_routes) {
      max_len = std::max(max_len, r.ids.size());
    }
    if (out_so_far.size() >= max_len) {
      return nullptr;
    }
    allowed_buf.clear();
    for (const auto& r : active_routes) {
      if (r.ids.size() > out_so_far.size() &&
          std::equal(out_so_far.begin(), out_so_far.end(), r.ids.begin())) {
        int next_tok = r.ids[out_so_far.size()];
        if (std::find(allowed_buf.begin(), allowed_buf.end(), next_tok) == allowed_buf.end()) {
          allowed_buf.push_back(next_tok);
        }
      }
    }
    return allowed_buf.empty() ? nullptr : &allowed_buf;
  };

  bool headers_sent = false;
  try {
    if (stream) {
      if (!send_sse_headers(client)) return;
      headers_sent = true;
      json::Value role_delta = json::Value::object();
      role_delta.set("role", json::Value("assistant"));
      if (!send_sse_chunk(client, base, role_delta)) return;
    }

    const int prompt_len0 = static_cast<int>(ids.size());
    int total_out = 0;
    double first_prefill_ms = 0.0;
    double tot_decode_ms = 0.0;
    int first_cached = 0;
    int total_spec_accepted = 0;
    int retries = 0;
    bool any_gen = false;
    bool client_broken = false;
    bool last_cycled = false;
    std::vector<int> last_out;

    const std::string prev_tool_sig = last_consecutive_tool_sig(req);
    std::string final_text;
    std::string recipient = "user";
    std::string reasoning_accum;
    std::string commentary_accum;
    json::Value call;
    bool has_call = false;
    bool any_self_streamed = false;
    bool any_content_streamed = false;
    size_t user_sent_final = 0;
    int dup_retries = 0;
    int tool_cyc_retries = 0;
    int format_retries = 0;
    int self_budget = self_token_budget(req, remaining);
    SamplerParams round_sampler = sampler;
    std::unordered_set<std::string> recent_bodies;

    const std::vector<int> cont_ids = session.encode("<|start|>assistant to", false);

    for (int round = 0; round < kMaxToolRounds && remaining > 0; ++round) {
      if (!images.empty() && round > 0) {
        // Feedback and continuation markers also consume physical KV positions.
        if (ids.size() >= static_cast<size_t>(model.context_length)) break;
        remaining = std::min(remaining, model.context_length - static_cast<int>(ids.size()));
      }
      if (self_budget <= 0 || round + 1 == kMaxToolRounds) {
        drop_planning_routes();
      }
      std::vector<int> buf;
      size_t round_sent = 0;
      std::string streamed_route;
      bool hit_self_budget = false;

      GenRequest greq;
      greq.prompt_ids = ids;
      greq.image_spans = encoded.image_spans;
      greq.max_new = remaining;
      greq.sampler = round_sampler;
      greq.allowed_fn = allowed_fn;
      greq.external = (round == 0);
      greq.on_token = [&](int tok) -> bool {
        buf.push_back(tok);
        std::string text = session.decode(buf, false);
        auto [route, body] = split_recipient(text);

        if (route == "self" && !is_stop_token(tok) && static_cast<int>(buf.size()) >= self_budget) {
          hit_self_budget = true;
          return false;
        }
        if (stream) {
          bool ticked = false;
          if ((route == "self" || route == "commentary" || route == "user") && !body.empty()) {
            std::string safe = body;
            strip_trailing_fffd(safe);
            size_t cut = safe.rfind("<|");
            if (cut != std::string::npos && safe.size() - cut <= 16) {
              safe.resize(cut);
            }
            if (safe.size() > round_sent) {
              std::string chunk_text;
              if (round_sent == 0) {
                if (route == "self" && any_self_streamed) {
                  chunk_text.push_back('\n');
                } else if ((route == "commentary" || route == "user") && any_content_streamed) {
                  chunk_text.append("\n\n");
                }
              }
              chunk_text.append(safe, round_sent, safe.size() - round_sent);
              json::Value d = json::Value::object();
              if (route == "self") {
                d.set("reasoning_content", json::Value(std::move(chunk_text)));
                any_self_streamed = true;
              } else {
                d.set("content", json::Value(std::move(chunk_text)));
                any_content_streamed = true;
              }
              if (!send_sse_chunk(client, base, d)) {
                client_broken = true;
                return false;
              }
              round_sent = safe.size();
              streamed_route = route;
              ticked = true;
            }
          }
          if (!ticked) {
            if (!send_sse_chunk(client, base, json::Value::object())) {
              client_broken = true;
              return false;
            }
          }
        }
        return true;
      };
      greq.on_rewind = [&](size_t new_len) {
        buf.resize(new_len);
        if (stream) {
          std::string t = session.decode(buf, false);
          auto [rt, bd] = split_recipient(t);
          strip_trailing_fffd(bd);
          if (rt == streamed_route && (rt == "self" || rt == "commentary" || rt == "user")) {
            if (rt == "self" && round_sent > 0) {
              json::Value nl = json::Value::object();
              nl.set("reasoning_content", json::Value("\n"));
              send_sse_chunk(client, base, nl);
            }
            round_sent = bd.size();
          }
        }
      };

      if (stream && round == 0) {
        greq.on_prefill = make_prefill_reporter(client, base, inkling_prefill, client_broken);
      }
      GenResult res = session.generate(std::move(greq));
      if (client_broken) return;

      if (!any_gen) {
        first_cached = res.cached_tokens;
        first_prefill_ms = res.prefill_ms;
        any_gen = true;
      }
      tot_decode_ms += res.decode_ms;
      total_out += static_cast<int>(res.out_ids.size());
      total_spec_accepted += res.spec_accepted;
      retries += res.escapes;
      last_out = res.out_ids;

      auto [rec, body] = split_recipient(session.decode(res.out_ids, false));
      recipient = std::move(rec);
      std::printf("[HTTP] round=%d rec=%s tok=%zu cached=%d escapes=%d pre=%.0fms dec=%.0fms%s\n",
                  round, recipient.c_str(), res.out_ids.size(), res.cached_tokens,
                  res.escapes, res.prefill_ms, res.decode_ms,
                  hit_self_budget ? " self_budget" : "");
      std::fflush(stdout);
      bool cyc = res.aborted_cycle;

      if (cyc) {
        if (recipient == "user") {
          strip_trailing_fffd(body);
          body.append(kCycleNotice);
          user_sent_final = (streamed_route == "user") ? round_sent : 0;
          final_text = std::move(body);
          last_cycled = true;
          break;
        }
        if (recipient == "self" || recipient == "commentary") {
          drop_planning_routes();
          remaining = std::min(remaining - static_cast<int>(res.out_ids.size()),
                               model.context_length - static_cast<int>(ids.size()));
          if (remaining > 0 && round + 1 < kMaxToolRounds) {
            std::vector<int> fb_ids = session.encode(
                "<|start|>system<|message|>Stop repeating and proceed directly with a valid tool call or concise answer.<|eot|><|start|>assistant to",
                false);
            ids.insert(ids.end(), fb_ids.begin(), fb_ids.end());
            round_sampler.temp = std::max(round_sampler.temp, 0.45);
            round_sampler.penalty = std::max(round_sampler.penalty, 1.15);
            ++retries;
            continue;
          }
          strip_trailing_fffd(body);
          body.append(kCycleNotice);
          final_text = std::move(body);
          recipient = "user";
          user_sent_final = 0;
          last_cycled = true;
          break;
        }
        remaining = std::min(remaining - static_cast<int>(res.out_ids.size()),
                             model.context_length - static_cast<int>(ids.size()));
        if (tool_cyc_retries == 0 && remaining > 0 && round + 1 < kMaxToolRounds) {
          ++tool_cyc_retries;
          ++retries;
          std::vector<int> fb_ids = session.encode(
              "<|start|>system<|message|>Your previous tool call repeated endlessly and was aborted. Write clean, non-repetitive content or try a simpler approach.<|eot|><|start|>assistant to",
              false);
          ids.insert(ids.end(), fb_ids.begin(), fb_ids.end());
          round_sampler.temp = std::max(round_sampler.temp, 0.50);
          round_sampler.penalty = std::max(round_sampler.penalty, 1.18);
          continue;
        }
        final_text = "[Se interrumpió la llamada a '" + recipient + "' por repetición persistente.]";
        recipient = "user";
        user_sent_final = 0;
        last_cycled = true;
        break;
      }

      if (recipient == "user") {
        user_sent_final = (streamed_route == "user") ? round_sent : 0;
        final_text = std::move(body);
        break;
      }

      if (recipient == "self" || recipient == "commentary") {
        if (recipient == "self") {
          self_budget -= static_cast<int>(res.out_ids.size());
        }
        if (hit_self_budget) {
          res.out_ids.push_back(STOP_EOM);
          drop_planning_routes();
        }
        if (stream && round_sent < body.size()) {
          std::string chunk_text;
          if (round_sent == 0) {
            if (recipient == "self" && any_self_streamed) {
              chunk_text.push_back('\n');
            } else if (recipient == "commentary" && any_content_streamed) {
              chunk_text.append("\n\n");
            }
          }
          chunk_text.append(body, round_sent, body.size() - round_sent);
          json::Value d = json::Value::object();
          if (recipient == "self") {
            d.set("reasoning_content", json::Value(std::move(chunk_text)));
            any_self_streamed = true;
          } else {
            d.set("content", json::Value(std::move(chunk_text)));
            any_content_streamed = true;
          }
          if (!send_sse_chunk(client, base, d)) return;
        }
        if (!body.empty()) {
          if (recipient == "self") {
            if (!reasoning_accum.empty()) reasoning_accum.push_back('\n');
            reasoning_accum.append(body);
          } else {
            if (!commentary_accum.empty()) commentary_accum.append("\n\n");
            commentary_accum.append(body);
          }
        }
        if (recent_bodies.count(body) > 0) {
          drop_planning_routes();
        }
        recent_bodies.insert(body);
        ids.insert(ids.end(), res.out_ids.begin(), res.out_ids.end());
        ids.insert(ids.end(), cont_ids.begin(), cont_ids.end());
        remaining = std::min(remaining - static_cast<int>(res.out_ids.size()),
                             model.context_length - static_cast<int>(ids.size()));
        if (remaining <= 0) {
          break;
        }
        continue;
      }

      try {
        call = parse_tool_call(recipient, body, *tools_v);
        const json::Value* fn_obj = call.get("function");
        std::string call_sig = canonical_tool_sig(recipient, fn_obj ? fn_obj->get("arguments") : nullptr);
        if (!prev_tool_sig.empty() && call_sig == prev_tool_sig) {
          ++dup_retries;
          ++retries;
          if (dup_retries >= 2) {
            drop_tool_route(recipient);
          }
          const char* feedback = (dup_retries == 1)
              ? "<|start|>system<|message|>That exact tool call with identical arguments was already executed in the previous turn. Do not repeat it; choose a different command or arguments, or answer the user directly.<|eot|><|start|>assistant to"
              : "<|start|>system<|message|>Stop repeating that tool call. Respond directly to the user with what you know so far.<|eot|><|start|>assistant to";
          std::vector<int> fb_ids = session.encode(feedback, false);
          ids.insert(ids.end(), res.out_ids.begin(), res.out_ids.end());
          ids.insert(ids.end(), fb_ids.begin(), fb_ids.end());
          remaining = std::min(remaining - static_cast<int>(res.out_ids.size()),
                               model.context_length - static_cast<int>(ids.size()));
          if (remaining > 0 && round + 1 < kMaxToolRounds) {
            continue;
          }
          final_text = "[Se detuvo un bucle de llamadas repetidas a herramientas.]";
          recipient = "user";
          user_sent_final = 0;
          break;
        }
        has_call = true;
      } catch (const std::exception&) {
        if (++format_retries <= 2 && round + 1 < kMaxToolRounds) {
          ++retries;
          std::vector<int> fb_ids = session.encode(
              "<|start|>system<|message|>Invalid tool call format. Use the declared tool name and <atem:function_calls> format.<|eot|><|start|>assistant to",
              false);
          ids.insert(ids.end(), fb_ids.begin(), fb_ids.end());
          remaining = std::min(remaining - static_cast<int>(res.out_ids.size()),
                               model.context_length - static_cast<int>(ids.size()));
          if (remaining > 0) continue;
        }
        final_text = kToolFormatError;
        recipient = "user";
        user_sent_final = 0;
      }
      break;
    }

    json::Value usage = any_gen
        ? build_usage(prompt_len0, total_out, first_prefill_ms, tot_decode_ms,
                      first_cached, retries, total_spec_accepted, sampler.active())
        : json::Value::object();
    if (any_gen) record_usage(model.id, usage);

    if (has_call) {
      const char* reason = "tool_calls";
      if (stream) {
        json::Value stream_call = call;
        stream_call.set("index", 0);
        json::Value tc_arr = json::Value::array();
        tc_arr.push_back(std::move(stream_call));
        json::Value tc_delta = json::Value::object();
        tc_delta.set("tool_calls", std::move(tc_arr));
        if (!send_sse_chunk(client, base, tc_delta)) return;
        if (!send_sse_chunk(client, base, json::Value::object(), reason, any_gen ? &usage : nullptr)) return;
        send_sse_done(client);
      } else {
        json::Value tc_arr = json::Value::array();
        tc_arr.push_back(std::move(call));

        json::Value msg = json::Value::object();
        msg.set("role", json::Value("assistant"));
        if (commentary_accum.empty()) {
          msg.set("content", json::Value(nullptr));
        } else {
          msg.set("content", json::Value(commentary_accum));
        }
        if (!reasoning_accum.empty()) {
          msg.set("reasoning_content", json::Value(reasoning_accum));
        }
        msg.set("tool_calls", std::move(tc_arr));
        send_chat_completion_response(client, base, std::move(msg), reason, usage);
      }
      return;
    }

    bool has_stop = !last_out.empty() && is_stop_token(last_out.back());
    const char* reason = (last_cycled || (recipient == "user" && has_stop)) ? "stop" : "length";

    if (stream) {
      if (user_sent_final < final_text.size()) {
        std::string tail;
        if (user_sent_final == 0 && any_content_streamed) {
          tail.append("\n\n");
        }
        tail.append(final_text, user_sent_final, final_text.size() - user_sent_final);
        json::Value d = json::Value::object();
        d.set("content", json::Value(std::move(tail)));
        if (!send_sse_chunk(client, base, d)) return;
      }
      if (!send_sse_chunk(client, base, json::Value::object(), reason, any_gen ? &usage : nullptr)) return;
      send_sse_done(client);
    } else {
      std::string full_content = commentary_accum.empty()
          ? final_text
          : (final_text.empty() ? commentary_accum : commentary_accum + "\n\n" + final_text);
      json::Value msg = json::Value::object();
      msg.set("role", json::Value("assistant"));
      msg.set("content", json::Value(std::move(full_content)));
      if (!reasoning_accum.empty()) {
        msg.set("reasoning_content", json::Value(reasoning_accum));
      }
      send_chat_completion_response(client, base, std::move(msg), reason, usage);
    }
  } catch (const std::exception& e) {
    if (stream && headers_sent) {
      send_sse_chunk(client, base, json::Value::object(), "stop");
      send_sse_done(client);
    } else {
      send_error_json(client, 500, e.what());
    }
  }
}

} // namespace rdna4
