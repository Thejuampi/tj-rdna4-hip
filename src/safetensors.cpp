#include "safetensors.h"
#include "common.h"

#include <windows.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rdna4 {

namespace {

// Minimal zero-dependency parser strictly for safetensors header JSON.
struct MiniJson {
  const char* p;
  const char* end;

  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
  }

  bool eat(char ch) {
    skip_ws();
    if (p < end && *p == ch) { p++; return true; }
    return false;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (p >= end || *p != '"') return false;
    p++;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\') {
        if (p >= end) return false;
        char e = *p++;
        if (e == '"' || e == '\\' || e == '/') out.push_back(e);
        else if (e == 'b') out.push_back('\b');
        else if (e == 'f') out.push_back('\f');
        else if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u') {
          if (p + 4 > end) return false;
          unsigned code = 0;
          for (int i = 0; i < 4; i++) {
            char h = *p++;
            code <<= 4;
            if (h >= '0' && h <= '9') code |= (h - '0');
            else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
            else return false;
          }
          if (code < 0x80) out.push_back((char)code);
          else if (code < 0x800) {
            out.push_back((char)(0xC0 | (code >> 6)));
            out.push_back((char)(0x80 | (code & 0x3F)));
          } else {
            out.push_back((char)(0xE0 | (code >> 12)));
            out.push_back((char)(0x80 | ((code >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (code & 0x3F)));
          }
        } else {
          return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool parse_int(int64_t& out) {
    skip_ws();
    bool neg = false;
    if (p < end && *p == '-') { neg = true; p++; }
    if (p >= end || !std::isdigit((unsigned char)*p)) return false;
    uint64_t v = 0;
    while (p < end && std::isdigit((unsigned char)*p)) {
      v = v * 10 + (uint64_t)(*p++ - '0');
    }
    out = neg ? -(int64_t)v : (int64_t)v;
    return true;
  }

  bool skip_value() {
    skip_ws();
    if (p >= end) return false;
    if (*p == '"') { std::string tmp; return parse_string(tmp); }
    if (*p == '{') {
      p++;
      if (eat('}')) return true;
      for (;;) {
        std::string k;
        if (!parse_string(k) || !eat(':') || !skip_value()) return false;
        if (eat('}')) return true;
        if (!eat(',')) return false;
      }
    }
    if (*p == '[') {
      p++;
      if (eat(']')) return true;
      for (;;) {
        if (!skip_value()) return false;
        if (eat(']')) return true;
        if (!eat(',')) return false;
      }
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !std::isspace((unsigned char)*p)) p++;
    return true;
  }
};

StDType parse_dtype(const std::string& s) {
  if (s == "U8") return StDType::U8;
  if (s == "I8") return StDType::I8;
  if (s == "I32") return StDType::I32;
  if (s == "I64") return StDType::I64;
  if (s == "F16") return StDType::F16;
  if (s == "BF16") return StDType::BF16;
  if (s == "F32") return StDType::F32;
  if (s == "F64") return StDType::F64;
  if (s == "BOOL") return StDType::Bool;
  return StDType::Unknown;
}

} // namespace

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& o) noexcept
    : file_handle_(o.file_handle_), map_handle_(o.map_handle_), base_(o.base_),
      file_size_(o.file_size_), tensors_(std::move(o.tensors_)) {
  o.file_handle_ = nullptr;
  o.map_handle_ = nullptr;
  o.base_ = nullptr;
  o.file_size_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& o) noexcept {
  if (this != &o) {
    close();
    file_handle_ = o.file_handle_;
    map_handle_ = o.map_handle_;
    base_ = o.base_;
    file_size_ = o.file_size_;
    tensors_ = std::move(o.tensors_);
    o.file_handle_ = nullptr;
    o.map_handle_ = nullptr;
    o.base_ = nullptr;
    o.file_size_ = 0;
  }
  return *this;
}

void SafetensorsFile::close() {
  tensors_.clear();
  if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
  if (map_handle_) { CloseHandle(static_cast<HANDLE>(map_handle_)); map_handle_ = nullptr; }
  if (file_handle_) { CloseHandle(static_cast<HANDLE>(file_handle_)); file_handle_ = nullptr; }
  file_size_ = 0;
}

bool SafetensorsFile::open(const std::string& path, std::string* err) {
  close();
  HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hf == INVALID_HANDLE_VALUE) {
    if (err) *err = "CreateFileA failed for " + path;
    return false;
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(hf, &sz) || sz.QuadPart < 8) {
    CloseHandle(hf);
    if (err) *err = "GetFileSizeEx failed or file too small: " + path;
    return false;
  }
  HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hm) {
    CloseHandle(hf);
    if (err) *err = "CreateFileMappingA failed for " + path;
    return false;
  }
  const uint8_t* view = static_cast<const uint8_t*>(MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0));
  if (!view) {
    CloseHandle(hm);
    CloseHandle(hf);
    if (err) *err = "MapViewOfFile failed for " + path;
    return false;
  }
  file_handle_ = hf;
  map_handle_ = hm;
  base_ = view;
  file_size_ = static_cast<size_t>(sz.QuadPart);

  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, base_, 8);
  if (8 + hdr_len > file_size_) {
    if (err) *err = "Invalid safetensors header length in " + path;
    close();
    return false;
  }
  const uint8_t* data_base = base_ + 8 + hdr_len;
  size_t data_len = file_size_ - (8 + hdr_len);

  MiniJson jp{reinterpret_cast<const char*>(base_ + 8),
              reinterpret_cast<const char*>(base_ + 8 + hdr_len)};
  if (!jp.eat('{')) {
    if (err) *err = "Expected '{' in safetensors header: " + path;
    close();
    return false;
  }
  if (jp.eat('}')) return true;

  for (;;) {
    std::string key;
    if (!jp.parse_string(key) || !jp.eat(':')) {
      if (err) *err = "Malformed key in safetensors header: " + path;
      close();
      return false;
    }
    if (key == "__metadata__") {
      if (!jp.skip_value()) {
        if (err) *err = "Malformed __metadata__ in " + path;
        close();
        return false;
      }
    } else {
      StTensor t;
      t.name = key;
      int64_t off0 = -1, off1 = -1;
      if (!jp.eat('{')) {
        if (err) *err = "Expected '{' for tensor " + key;
        close();
        return false;
      }
      if (!jp.eat('}')) {
        for (;;) {
          std::string fk;
          if (!jp.parse_string(fk) || !jp.eat(':')) {
            if (err) *err = "Malformed field in tensor " + key;
            close();
            return false;
          }
          if (fk == "dtype") {
            std::string ds;
            if (!jp.parse_string(ds)) { close(); return false; }
            t.dtype = parse_dtype(ds);
          } else if (fk == "shape") {
            if (!jp.eat('[')) { close(); return false; }
            if (!jp.eat(']')) {
              for (;;) {
                int64_t dim = 0;
                if (!jp.parse_int(dim)) { close(); return false; }
                t.shape.push_back(dim);
                if (jp.eat(']')) break;
                if (!jp.eat(',')) { close(); return false; }
              }
            }
          } else if (fk == "data_offsets") {
            if (!jp.eat('[') || !jp.parse_int(off0) || !jp.eat(',') || !jp.parse_int(off1) || !jp.eat(']')) {
              close(); return false;
            }
          } else {
            if (!jp.skip_value()) { close(); return false; }
          }
          if (jp.eat('}')) break;
          if (!jp.eat(',')) { close(); return false; }
        }
      }
      if (off0 < 0 || off1 < off0 || static_cast<size_t>(off1) > data_len) {
        if (err) *err = "Invalid data_offsets for tensor " + key;
        close();
        return false;
      }
      t.data = data_base + off0;
      t.nbytes = static_cast<size_t>(off1 - off0);
      tensors_.emplace(std::move(key), std::move(t));
    }
    if (jp.eat('}')) break;
    if (!jp.eat(',')) {
      if (err) *err = "Expected ',' in safetensors header: " + path;
      close();
      return false;
    }
  }
  return true;
}

const StTensor* SafetensorsFile::get(const std::string& name) const {
  auto it = tensors_.find(name);
  return (it == tensors_.end()) ? nullptr : &it->second;
}

const StTensor& SafetensorsFile::require(const std::string& name) const {
  const StTensor* t = get(name);
  if (!t) {
    std::fprintf(stderr, "Missing required safetensors key: %s\n", name.c_str());
    std::exit(1);
  }
  return *t;
}

std::vector<float> SafetensorsFile::to_f32(const StTensor& t) {
  int64_t n = t.numel();
  std::vector<float> out(static_cast<size_t>(n));
  if (t.dtype == StDType::F32) {
    std::memcpy(out.data(), t.data, static_cast<size_t>(n) * 4);
  } else if (t.dtype == StDType::F16) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
    for (int64_t i = 0; i < n; i++) out[i] = fp16_to_f32(src[i]);
  } else if (t.dtype == StDType::BF16) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
    for (int64_t i = 0; i < n; i++) out[i] = bf16_to_f32(src[i]);
  } else if (t.dtype == StDType::U8) {
    for (int64_t i = 0; i < n; i++) out[i] = static_cast<float>(t.data[i]);
  } else if (t.dtype == StDType::I8) {
    const int8_t* src = reinterpret_cast<const int8_t*>(t.data);
    for (int64_t i = 0; i < n; i++) out[i] = static_cast<float>(src[i]);
  } else {
    std::fprintf(stderr, "Unsupported dtype in to_f32 for %s\n", t.name.c_str());
    std::exit(1);
  }
  return out;
}

} // namespace rdna4
