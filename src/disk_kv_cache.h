#pragma once

#include "server.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rdna4 {

// Version 1 is the native 256-row Glimmer Q8 full-attention layout. Keep the
// disk reader independent of HIP and check these dimensions in engine.cpp.
namespace disk_kv {
struct Store;
using Hash = std::array<uint8_t, 32>;
inline constexpr int tokens = 256, layers = 13;
inline constexpr size_t values = tokens * 256, scales = tokens * 2 * sizeof(uint16_t);
inline constexpr size_t page_bytes = layers * 2 * (values + scales);
inline constexpr size_t slide_words = 39ull * 2304 * 256;
inline constexpr size_t draft_layers = 5, draft_words = 2304ull * 1024;

struct Model {
  std::string gguf, patch, draft;
  std::string kv_mode = "q8-f16sc-vt/slide-f16/draft-2304";
  bool hash_base_for_patches = false;
};
} // namespace disk_kv

// Shared host representation. The full buffer is layer-major, then plane-major
// (K, Vt, K scale, V scale), with all pages of one plane contiguous.
struct PrefixSnapshot {
  int aligned_pos = 0;
  std::vector<int> prefix_ids;
  std::vector<ImageSpan> image_spans;
  std::vector<uint16_t> slide_k, slide_v;
  std::vector<std::vector<uint16_t>> draft_k, draft_v;
  bool replayable = false; // Cold-prefill arithmetic, independent of snapshot validity.
  std::unique_ptr<uint8_t[]> full;
  bool valid_windows() const;
  size_t full_bytes() const { return size_t(aligned_pos / disk_kv::tokens) * disk_kv::page_bytes; }
  size_t host_bytes() const;
};

// Owned by one serialized engine session. Cache failures are best effort.
class DiskKVCache {
public:
  struct Stats {
    uint64_t fingerprint_bytes = 0;
    uint64_t pages_written = 0, page_bytes_written = 0;
    uint64_t tips_written = 0, tip_bytes_written = 0;
    uint64_t evictions = 0, pages_collected = 0;
  };
  static std::unique_ptr<DiskKVCache> open(const std::string& directory, int mib,
                                           const disk_kv::Model& model,
                                           const DiskKVCache* previous = nullptr) noexcept;
  ~DiskKVCache();
  const disk_kv::Hash& model_key() const;
  const disk_kv::Hash* base_sha256() const;
  const Stats& stats() const;
  bool fits(const PrefixSnapshot& snapshot) const noexcept;
  bool save(const PrefixSnapshot& snapshot) noexcept;
  // Prefer draft KV on equal-length hits. A longer target-only prefix always wins.
  PrefixSnapshot load(const std::vector<int>& prompt, int longer_than, bool prefer_draft,
                      uint64_t* bytes_read = nullptr, bool cold_only = false,
                      const std::vector<ImageSpan>& image_spans = {}) noexcept;
  // Optional FIFO for the batch owner. Jobs only own host buffers. Drain
  // before switching back to the synchronous API or unloading the model.
  struct Lookup {
    std::atomic<bool> ready{false};
    PrefixSnapshot snapshot;
    uint64_t bytes = 0;
  };
  std::shared_ptr<Lookup> lookup_async(std::vector<int> prompt, int floor, bool draft, bool cold,
                                       std::vector<ImageSpan> image_spans = {});
  void save_async(PrefixSnapshot snapshot);
  void drain_io();
private:
  DiskKVCache();
  std::unique_ptr<disk_kv::Store> impl_;
  struct Worker;
  std::unique_ptr<Worker> worker_;
};

} // namespace rdna4
