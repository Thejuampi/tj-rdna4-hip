#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rdna4 {

struct NpyArray {
  std::string name;     // key without ".npy" suffix
  std::string descr;    // e.g. "|u1", "<f4", "<f2"
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
  int64_t numel() const;
};

class NpzFile {
public:
  bool open(const std::string& path, std::string* err = nullptr);
  bool has(const std::string& key) const;
  bool read_array(const std::string& key, NpyArray& out, std::string* err = nullptr) const;
  std::vector<std::string> keys() const;

private:
  struct ZipEntry {
    std::string key;
    uint64_t local_header_offset = 0;
    uint64_t comp_size = 0;
    uint64_t uncomp_size = 0;
    uint32_t crc32 = 0;
    uint16_t method = 0;
    uint16_t flags = 0;
  };

  std::string path_;
  std::vector<ZipEntry> entries_;
  std::unordered_map<std::string, size_t> index_;
};

} // namespace rdna4
