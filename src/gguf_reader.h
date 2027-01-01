#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rdna4 {

// Standard GGML tensor types used by Muse-Glimmer-1.5 GSQ-RCO GGUFs
enum GgmlType : uint32_t {
  GGML_TYPE_F32     = 0,
  GGML_TYPE_F16     = 1,
  GGML_TYPE_Q8_0    = 8,
  GGML_TYPE_Q2_K    = 10,
  GGML_TYPE_Q3_K    = 11,
  GGML_TYPE_Q4_K    = 12,
  GGML_TYPE_Q5_K    = 13,
  GGML_TYPE_Q6_K    = 14,
  GGML_TYPE_IQ2_XXS = 16,
  GGML_TYPE_IQ2_XS  = 17,
  GGML_TYPE_IQ3_XXS = 18,
  GGML_TYPE_IQ1_S   = 19,
  GGML_TYPE_IQ3_S   = 21,
  GGML_TYPE_IQ2_S   = 22,
  GGML_TYPE_IQ4_XS  = 23,
  GGML_TYPE_IQ1_M   = 29,
  GGML_TYPE_BF16    = 30,
  GGML_TYPE_Q2_0    = 42,
};

struct GgmlTypeInfo {
  int block_elems;   // elements per block (1, 32, 64, or 256)
  int block_bytes;   // bytes per block
  const char* name;
};

GgmlTypeInfo ggml_type_info(uint32_t type);
size_t ggml_row_bytes(uint32_t type, int64_t ne0);

struct GgufTensor {
  std::string name;
  uint32_t type = 0;
  std::vector<int64_t> dims; // dims[0] = innermost (K for 2D weights), dims[1] = rows
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
};

// Zero-copy mmap GGUF v2/v3 reader (Windows CreateFileMapping).
class GgufFile {
public:
  GgufFile() = default;
  ~GgufFile() { close(); }
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;
  GgufFile(GgufFile&& o) noexcept { *this = std::move(o); }
  GgufFile& operator=(GgufFile&& o) noexcept;

  bool open(const std::string& path, std::string* err = nullptr);
  void close();
  // Best effort. Retain the CPU tensor and leave all mapped pointers valid.
  void trim_except(const std::string& tensor_name) const;

  const GgufTensor* find(const std::string& name) const;
  const GgufTensor& require(const std::string& name) const;

  const std::string* get_str(const std::string& key) const;
  bool get_u32(const std::string& key, uint32_t& out) const;
  bool get_f32(const std::string& key, float& out) const;
  const std::unordered_map<std::string, GgufTensor>& tensors() const { return tensors_; }

private:
  void* hfile_ = nullptr;
  void* hmap_ = nullptr;
  const uint8_t* view_ = nullptr;
  size_t file_size_ = 0;
  std::unordered_map<std::string, GgufTensor> tensors_;
  std::unordered_map<std::string, std::string> kv_str_;
  std::unordered_map<std::string, uint64_t> kv_u64_;
  std::unordered_map<std::string, double> kv_f64_;
};

} // namespace rdna4
