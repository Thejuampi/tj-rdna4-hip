#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rdna4 {

enum class StDType : uint8_t {
  Unknown,
  U8,
  I8,
  I32,
  I64,
  F16,
  BF16,
  F32,
  F64,
  Bool,
};

struct StTensor {
  std::string name;
  StDType dtype = StDType::Unknown;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
};

class SafetensorsFile {
public:
  SafetensorsFile() = default;
  ~SafetensorsFile();
  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  SafetensorsFile(SafetensorsFile&& o) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& o) noexcept;

  bool open(const std::string& path, std::string* err = nullptr);
  void close();

  const StTensor* get(const std::string& name) const;
  const StTensor& require(const std::string& name) const;
  const std::unordered_map<std::string, StTensor>& tensors() const { return tensors_; }

  // Convert tensor contents to float32 vector (supports F32, F16, BF16, U8, I8).
  static std::vector<float> to_f32(const StTensor& t);

private:
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
  const uint8_t* base_ = nullptr;
  size_t file_size_ = 0;
  std::unordered_map<std::string, StTensor> tensors_;
};

} // namespace rdna4
