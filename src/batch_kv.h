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
    int shared = 0; // Same read-only prefix length in both slots.
    std::vector<int> map;
    unsigned pins = 0;
    bool retiring = false;
  };
  explicit BatchPages(int capacity = 0) { grow(capacity); }
  int capacity() const { return int(refcount_.size()); }
  int reserved() const { return slots_[0].reserved + slots_[1].reserved; }
  int available() const { return int(free_.size()); }
  int allocated() const { return capacity() - available(); }
  int reserved_physical() const {
    return allocated() + (slots_[0].reserved - int(slots_[0].map.size()))
                       + (slots_[1].reserved - int(slots_[1].map.size()));
  }
  int shared_pages() const { return slots_[0].shared; }
  bool is_shared(int s, int logical_page) const;
  void assert_writable(int s, int first_page, int page_count) const;
  const Slot& operator[](int s) const { return slots_.at(s); }
  void grow(int capacity);
  void shrink(int capacity);
  bool reserve(int s, int count);
  bool reserve_and_share(int dst, int src, int total_logical, int shared_count);
  void map(int s, int count);
  void trim(int s, int keep);
  void pin(int s);
  void unpin(int s);
  void retire(int s);
private:
  std::array<Slot, 2> slots_;
  std::vector<uint8_t> refcount_; // 0 free, 1 exclusive, 2 shared read-only.
  std::vector<int> free_; // Sorted free IDs allow run extension and deterministic reuse.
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
