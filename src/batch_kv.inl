#pragma once
namespace rdna4 {

inline void BatchPages::grow(int n) {
  if (n < capacity()) throw std::logic_error("cannot shrink shared KV");
  free_.reserve(n);
  const int old = capacity();
  refcount_.resize(n, 0);
  for (int p = old; p < n; ++p) free_.push_back(p);
}

// Only release a free physical suffix. Logical order and every published
// page ID (including a fragmented primary) must survive a partial resize.
inline void BatchPages::shrink(int n) {
  if (n < reserved_physical() || n > capacity() || slots_[1].reserved ||
      slots_[0].pins || slots_[1].pins)
    throw std::logic_error("unsafe KV shrink");
  auto first = std::lower_bound(free_.begin(), free_.end(), n);
  if (free_.end() - first != capacity() - n)
    throw std::logic_error("mapped KV tail");
  free_.erase(first, free_.end());
  refcount_.resize(n);
}

inline bool BatchPages::reserve(int s, int count) {
  auto& a = slots_.at(s);
  if (a.retiring || count < int(a.map.size()) ||
      count - a.reserved > capacity() - reserved_physical()) return false;
  a.reserved = count;
  return true;
}

inline bool BatchPages::reserve_and_share(int dst, int src, int total_logical, int shared_count) {
  if (dst == src) return false;
  auto& a = slots_.at(dst);
  const auto& donor = slots_.at(src);
  if (a.retiring || donor.retiring || !a.map.empty() || a.reserved ||
      shared_count < 0 || shared_count > int(donor.map.size()) || shared_count > total_logical ||
      total_logical - shared_count > capacity() - reserved_physical()) return false;

  // An empty destination guarantees every donor page is exclusive. Allocate
  // before publishing the reservation so the remaining operations cannot fail.
  a.map.reserve(total_logical);
  a.reserved = total_logical;
  for (int j = 0; j < shared_count; ++j) {
    const int p = donor.map[j];
    a.map.push_back(p);
    ++refcount_[p];
  }
  slots_[0].shared = slots_[1].shared = shared_count;
  return true;
}

inline bool BatchPages::is_shared(int s, int logical_page) const {
  const auto& pages = slots_.at(s).map;
  return logical_page >= 0 && logical_page < int(pages.size()) && refcount_[pages[logical_page]] > 1;
}

inline void BatchPages::assert_writable(int s, int first_page, int page_count) const {
  const auto& pages = slots_.at(s).map;
  if (first_page < 0 || page_count < 0 || page_count > int(pages.size()) - first_page)
    throw std::logic_error("unmapped KV write");
  for (int j = first_page; j < first_page + page_count; ++j)
    if (refcount_[pages[j]] > 1) throw std::logic_error("shared KV write");
}

inline void BatchPages::map(int s, int count) {
  auto& a = slots_.at(s);
  int left = count - int(a.map.size());
  if (a.retiring || left < 0 || count > a.reserved) throw std::logic_error("invalid KV mapping");
  a.map.reserve(count);
  while (left) {
    auto first = free_.begin();
    if (!a.map.empty()) {
      auto next = std::lower_bound(first, free_.end(), a.map.back() + 1);
      if (next != free_.end() && *next == a.map.back() + 1) first = next;
    }
    auto after_run = [&](auto it) {
      auto end = it + 1;
      while (end != free_.end() && end - it < left && *end == end[-1] + 1) ++end;
      return end;
    };
    auto last = after_run(first);
    if (a.map.empty() || *first != a.map.back() + 1) {
      for (auto it = last; it != free_.end() && last-first < left;) {
        auto end = after_run(it);
        if (end-it > last-first) { first = it; last = end; }
        it = end;
      }
    }
    for (auto it = first; it != last; ++it) ++refcount_[*it];
    a.map.insert(a.map.end(), first, last);
    left -= int(last-first);
    free_.erase(first, last);
  }
}

inline void BatchPages::pin(int s) {
  auto& a = slots_.at(s);
  if (a.retiring || !a.reserved) throw std::logic_error("pin without live reservation");
  ++a.pins;
}

inline void BatchPages::unpin(int s) {
  auto& a = slots_.at(s);
  if (!a.pins) throw std::logic_error("unbalanced KV fence");
  if (!--a.pins && a.retiring) reclaim(s);
}

inline void BatchPages::retire(int s) {
  auto& a = slots_.at(s);
  a.retiring = true;
  if (!a.pins) reclaim(s);
}

inline void BatchPages::trim(int s, int keep) {
  auto& a = slots_.at(s);
  if (a.pins || keep < 0 || keep > int(a.map.size()))
    throw std::logic_error("invalid KV trim");
  while (int(a.map.size()) > keep) {
    const int p = a.map.back();
    a.map.pop_back();
    if (!--refcount_[p]) free_.push_back(p);
  }
  if (keep < a.shared) slots_[0].shared = slots_[1].shared = keep;
  a.reserved = keep;
  std::sort(free_.begin(), free_.end());
}

inline void BatchPages::reclaim(int s) {
  trim(s, 0);
  slots_[s] = {};
}

} // namespace rdna4
