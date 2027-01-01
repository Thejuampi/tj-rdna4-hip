#include "gguf_reader.h"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rdna4 {

GgmlTypeInfo ggml_type_info(uint32_t type) {
  switch (type) {
    case GGML_TYPE_F32:     return {1,   4,   "F32"};
    case GGML_TYPE_F16:     return {1,   2,   "F16"};
    case GGML_TYPE_BF16:    return {1,   2,   "BF16"};
    case GGML_TYPE_Q8_0:    return {32,  34,  "Q8_0"};
    case GGML_TYPE_Q2_0:    return {64,  18,  "Q2_0"};
    case GGML_TYPE_Q2_K:    return {256, 84,  "Q2_K"};
    case GGML_TYPE_Q3_K:    return {256, 110, "Q3_K"};
    case GGML_TYPE_Q4_K:    return {256, 144, "Q4_K"};
    case GGML_TYPE_Q5_K:    return {256, 176, "Q5_K"};
    case GGML_TYPE_Q6_K:    return {256, 210, "Q6_K"};
    case GGML_TYPE_IQ2_XXS: return {256, 66,  "IQ2_XXS"};
    case GGML_TYPE_IQ2_XS:  return {256, 74,  "IQ2_XS"};
    case GGML_TYPE_IQ2_S:   return {256, 82,  "IQ2_S"};
    case GGML_TYPE_IQ3_XXS: return {256, 98,  "IQ3_XXS"};
    case GGML_TYPE_IQ3_S:   return {256, 110, "IQ3_S"};
    case GGML_TYPE_IQ1_S:   return {256, 50,  "IQ1_S"};
    case GGML_TYPE_IQ1_M:   return {256, 56,  "IQ1_M"};
    case GGML_TYPE_IQ4_XS:  return {256, 136, "IQ4_XS"};
    default:                return {0,   0,   "UNKNOWN"};
  }
}

size_t ggml_row_bytes(uint32_t type, int64_t ne0) {
  auto ti = ggml_type_info(type);
  if (ti.block_elems == 0) return 0;
  return static_cast<size_t>((ne0 / ti.block_elems) * ti.block_bytes);
}

GgufFile& GgufFile::operator=(GgufFile&& o) noexcept {
  if (this != &o) {
    close();
    hfile_ = o.hfile_; o.hfile_ = nullptr;
    hmap_ = o.hmap_; o.hmap_ = nullptr;
    view_ = o.view_; o.view_ = nullptr;
    file_size_ = o.file_size_; o.file_size_ = 0;
    tensors_ = std::move(o.tensors_);
    kv_str_ = std::move(o.kv_str_);
    kv_u64_ = std::move(o.kv_u64_);
    kv_f64_ = std::move(o.kv_f64_);
  }
  return *this;
}

void GgufFile::close() {
  if (view_) { UnmapViewOfFile(view_); view_ = nullptr; }
  if (hmap_) { CloseHandle(hmap_); hmap_ = nullptr; }
  if (hfile_) { CloseHandle(hfile_); hfile_ = nullptr; }
  file_size_ = 0;
  tensors_.clear();
  kv_str_.clear();
  kv_u64_.clear();
  kv_f64_.clear();
}

namespace {
struct BufReader {
  const uint8_t* p = nullptr;
  const uint8_t* end = nullptr;
  bool ok = true;

  bool ensure(size_t n) {
    if (!ok || static_cast<size_t>(end - p) < n) { ok = false; return false; }
    return true;
  }
  template <typename T>
  T read() {
    T v{};
    if (ensure(sizeof(T))) {
      std::memcpy(&v, p, sizeof(T));
      p += sizeof(T);
    }
    return v;
  }
  std::string read_str() {
    uint64_t n = read<uint64_t>();
    if (!ensure(n)) return {};
    std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
    p += n;
    return s;
  }
  void skip_val(uint32_t vtype) {
    switch (vtype) {
      case 0: case 1: case 7: p += ensure(1) ? 1 : 0; break;
      case 2: case 3: p += ensure(2) ? 2 : 0; break;
      case 4: case 5: case 6: p += ensure(4) ? 4 : 0; break;
      case 10: case 11: case 12: p += ensure(8) ? 8 : 0; break;
      case 8: { uint64_t n = read<uint64_t>(); if (ensure(n)) p += n; break; }
      case 9: {
        uint32_t et = read<uint32_t>();
        uint64_t cnt = read<uint64_t>();
        size_t fixed = 0;
        if (et == 0 || et == 1 || et == 7) fixed = 1;
        else if (et == 2 || et == 3) fixed = 2;
        else if (et == 4 || et == 5 || et == 6) fixed = 4;
        else if (et == 10 || et == 11 || et == 12) fixed = 8;
        if (fixed > 0) {
          size_t skip = static_cast<size_t>(cnt) * fixed;
          if (ensure(skip)) p += skip;
        } else {
          for (uint64_t i = 0; i < cnt && ok; i++) skip_val(et);
        }
        break;
      }
      default: ok = false; break;
    }
  }
};
} // namespace

bool GgufFile::open(const std::string& path, std::string* err) {
  close();
  HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hf == INVALID_HANDLE_VALUE) {
    if (err) *err = "Failed to open GGUF: " + path;
    return false;
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(hf, &sz) || sz.QuadPart < 24) {
    CloseHandle(hf);
    if (err) *err = "Invalid GGUF file size: " + path;
    return false;
  }
  HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hm) {
    CloseHandle(hf);
    if (err) *err = "CreateFileMapping failed: " + path;
    return false;
  }
  const uint8_t* view = static_cast<const uint8_t*>(MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0));
  if (!view) {
    CloseHandle(hm);
    CloseHandle(hf);
    if (err) *err = "MapViewOfFile failed: " + path;
    return false;
  }
  hfile_ = hf;
  hmap_ = hm;
  view_ = view;
  file_size_ = static_cast<size_t>(sz.QuadPart);

  BufReader r{view_, view_ + file_size_, true};
  uint32_t magic = r.read<uint32_t>();
  if (magic != 0x46554747u) { // "GGUF"
    close();
    if (err) *err = "Bad GGUF magic: " + path;
    return false;
  }
  uint32_t version = r.read<uint32_t>();
  if (version < 2 || version > 3) {
    close();
    if (err) *err = "Unsupported GGUF version: " + std::to_string(version);
    return false;
  }
  uint64_t n_tensors = r.read<uint64_t>();
  uint64_t n_kv = r.read<uint64_t>();

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv && r.ok; i++) {
    std::string key = r.read_str();
    uint32_t vt = r.read<uint32_t>();
    switch (vt) {
      case 0: kv_u64_[key] = r.read<uint8_t>(); break;
      case 2: kv_u64_[key] = r.read<uint16_t>(); break;
      case 4: kv_u64_[key] = r.read<uint32_t>(); break;
      case 10: kv_u64_[key] = r.read<uint64_t>(); break;
      case 6: kv_f64_[key] = r.read<float>(); break;
      case 12: kv_f64_[key] = r.read<double>(); break;
      case 8: {
        std::string s = r.read_str();
        if (s.size() <= 65536) kv_str_[key] = std::move(s);
        break;
      }
      default: r.skip_val(vt); break;
    }
    if (key == "general.alignment" && kv_u64_.count(key)) {
      alignment = kv_u64_[key];
    }
  }

  struct RawInfo {
    std::string name;
    uint32_t type;
    std::vector<int64_t> dims;
    uint64_t rel_off;
  };
  std::vector<RawInfo> raw;
  raw.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors && r.ok; i++) {
    RawInfo ti;
    ti.name = r.read_str();
    uint32_t nd = r.read<uint32_t>();
    ti.dims.resize(nd);
    for (uint32_t d = 0; d < nd; d++) ti.dims[d] = static_cast<int64_t>(r.read<uint64_t>());
    ti.type = r.read<uint32_t>();
    ti.rel_off = r.read<uint64_t>();
    raw.push_back(std::move(ti));
  }
  if (!r.ok) {
    close();
    if (err) *err = "Truncated GGUF header: " + path;
    return false;
  }

  size_t header_end = static_cast<size_t>(r.p - view_);
  size_t data_base = (header_end + static_cast<size_t>(alignment) - 1) & ~(static_cast<size_t>(alignment) - 1);

  for (auto& ti : raw) {
    GgufTensor t;
    t.name = ti.name;
    t.type = ti.type;
    t.dims = std::move(ti.dims);
    int64_t ne0 = t.dims.empty() ? 0 : t.dims[0];
    int64_t nrows = 1;
    for (size_t d = 1; d < t.dims.size(); d++) nrows *= t.dims[d];
    size_t rb = ggml_row_bytes(t.type, ne0);
    t.nbytes = rb * static_cast<size_t>(nrows);
    size_t abs_off = data_base + static_cast<size_t>(ti.rel_off);
    if (abs_off + t.nbytes > file_size_) {
      close();
      if (err) *err = "GGUF tensor out of bounds: " + t.name;
      return false;
    }
    t.data = view_ + abs_off;
    tensors_.emplace(t.name, std::move(t));
  }
  return true;
}

void GgufFile::trim_except(const std::string& tensor_name) const {
  const auto* keep = find(tensor_name);
  if (!view_ || !keep || !keep->nbytes) return;
  const size_t offset = keep->data - view_;
  if (offset >= file_size_ || keep->nbytes > file_size_ - offset) return;
  SYSTEM_INFO info{};
  GetSystemInfo(&info);
  const size_t page = info.dwPageSize;
  const size_t before = offset / page * page;
  const size_t after = (offset + keep->nbytes + page - 1) / page * page;
  // VirtualUnlock on unlocked pages trims the working set and returns
  // ERROR_NOT_LOCKED by design. Never count on a specific amount reclaimed.
  auto* base = const_cast<uint8_t*>(view_);
  if (before) (void)VirtualUnlock(base, before);
  if (after < file_size_) (void)VirtualUnlock(base + after, file_size_ - after);
}

const GgufTensor* GgufFile::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const GgufTensor& GgufFile::require(const std::string& name) const {
  const GgufTensor* t = find(name);
  if (!t) {
    std::fprintf(stderr, "Missing GGUF tensor: %s\n", name.c_str());
    std::exit(1);
  }
  return *t;
}

const std::string* GgufFile::get_str(const std::string& key) const {
  auto it = kv_str_.find(key);
  return it == kv_str_.end() ? nullptr : &it->second;
}

bool GgufFile::get_u32(const std::string& key, uint32_t& out) const {
  auto it = kv_u64_.find(key);
  if (it == kv_u64_.end()) return false;
  out = static_cast<uint32_t>(it->second);
  return true;
}

bool GgufFile::get_f32(const std::string& key, float& out) const {
  auto it = kv_f64_.find(key);
  if (it == kv_f64_.end()) return false;
  out = static_cast<float>(it->second);
  return true;
}

} // namespace rdna4
