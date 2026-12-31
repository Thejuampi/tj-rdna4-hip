#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace rdna4 {

// The single owner changes mappings only at a stream fence. A reservation
// guarantees space even when only part of it has been mapped so far.
class BatchPages {
public:
  struct Slot {
    int reserved = 0;
    std::vector<int> map;
    unsigned pins = 0;
    bool retiring = false;
  };
  explicit BatchPages(int capacity = 0) { grow(capacity); }
  int capacity() const { return int(owner_.size()); }
  int reserved() const { return slots_[0].reserved + slots_[1].reserved; }
  int available() const { return int(free_.size()); }
  const Slot& operator[](int s) const { return slots_.at(s); }
  void grow(int capacity);
  bool reserve(int s, int count);
  void map(int s, int count);
  void trim(int s, int keep);
  void pin(int s);
  void unpin(int s);
  void retire(int s);
private:
  std::array<Slot, 2> slots_;
  std::vector<int> owner_, free_; // Sorted free IDs allow run extension and deterministic reuse.
  void reclaim(int s);
};

struct PageRun { int logical, physical, count; };

// Empty map is the legacy identity layout. The caller validates the number
// of mapped pages before invoking a copy, including for a partial restore.
template<class Copy>
bool for_page_runs(std::span<const int> map, int count, int capacity, Copy copy) {
  if (count < 0 || count > capacity || (!map.empty() && count > int(map.size()))) return false;
  if (map.empty()) return !count || copy(PageRun{0, 0, count});
  for (int first = 0; first < count;) {
    int p = map[first];
    if (p < 0 || p >= capacity) return false;
    int end = first + 1;
    while (end < count && map[end] - (int64_t)p == end - first) ++end;
    if (end - first > capacity - p || !copy(PageRun{first, p, end - first})) return false;
    first = end;
  }
  return true;
}

inline int stepped_pages(int current, int need, int limit) {
  if (need <= current) return current;
  return std::min(limit, std::max(need, current + (current < 128 ? 64 : 32)));
}

} // namespace rdna4
#include "batch_kv.inl"
