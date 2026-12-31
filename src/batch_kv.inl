#pragma once
namespace rdna4 {

inline void BatchPages::grow(int n) {
  if (n < capacity()) throw std::logic_error("cannot shrink shared KV");
  free_.reserve(n);
  const int old = capacity();
  owner_.resize(n, -1);
  for (int p = old; p < n; ++p) free_.push_back(p);
}

inline bool BatchPages::reserve(int s, int count) {
  auto& a = slots_.at(s);
  if (a.retiring || count < int(a.map.size()) || count > capacity() - slots_[1-s].reserved) return false;
  a.reserved = count;
  return true;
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
    for (auto it = first; it != last; ++it) owner_[*it] = s;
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
    owner_[p] = -1;
    free_.push_back(p);
  }
  a.reserved = keep;
  std::sort(free_.begin(), free_.end());
}

inline void BatchPages::reclaim(int s) {
  trim(s, 0);
  slots_[s] = {};
}

} // namespace rdna4
