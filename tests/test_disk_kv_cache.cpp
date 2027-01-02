// Native-sized storage tests. No HIP headers, import libraries or runtime.
#include "disk_kv_cache.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

namespace {
using namespace rdna4;
namespace fs = std::filesystem;
using Paths = std::set<fs::path>;
constexpr size_t page_file = 1730616; // 56 bytes + 13 * 2 * (65536 + 1024)
constexpr size_t slide_bytes = 92012544, draft_bytes = 47185920;
constexpr size_t tip_bytes(size_t pages, bool draft) {
  return 88 + pages * (256 * 4 + 32) + slide_bytes + (draft ? draft_bytes : 0);
}
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)

std::string hex(const disk_kv::Hash& hash) {
  char buf[65]{};
  for (size_t i = 0; i < hash.size(); ++i) std::snprintf(buf + 2*i, 3, "%02x", unsigned(hash[i]));
  return buf;
}
void put(const fs::path& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary);
  CHECK(out.write(bytes.data(), bytes.size()));
}
void flip(const fs::path& path, size_t offset) {
  std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
  char c;
  CHECK(f.seekg(offset).read(&c, 1));
  c ^= 0x41;
  CHECK(f.seekp(offset).write(&c, 1));
}
Paths files(const fs::path& root, bool tips = false) {
  Paths result;
  for (const auto& e : fs::directory_iterator(root / (tips ? "tips" : "pages")))
    if (e.path().extension() == (tips ? ".kvt" : ".kvp")) result.insert(e.path());
  return result;
}
Paths added(Paths all, const Paths& old) {
  for (auto& path : old) all.erase(path);
  return all;
}
uint64_t usage(const fs::path& root) {
  uint64_t bytes = 0;
  for (auto& f : fs::recursive_directory_iterator(root))
    if (f.is_regular_file()) bytes += f.file_size();
  return bytes;
}

void fill(uint8_t* data, size_t n, uint32_t seed) {
  for (size_t i = 0; i < n; ++i) data[i] = uint8_t((i * 31 + (i >> 8) + seed * 43) ^ (seed >> 3));
}

// Change every plane beyond the fork. A continuation has different host
// strides, so cutting the first N bytes off its full buffer would fail.
PrefixSnapshot sample(int pages, int branch = 0, bool draft = false) {
  PrefixSnapshot s;
  s.replayable = true;
  s.aligned_pos = pages * 256;
  for (int i = 0; i < s.aligned_pos; ++i) s.prefix_ids.push_back(i % 101 + (i >= 1024 ? 1000 * branch : 0));
  s.full = std::make_unique_for_overwrite<uint8_t[]>(s.full_bytes());
  auto* dst = s.full.get();
  for (int plane = 0; plane < 52; ++plane) {
    const size_t width = plane % 4 < 2 ? 65536 : 1024;
    for (int i = 0; i < pages; ++i) {
      fill(dst, width, 79 * plane + i + (i < 4 ? 0 : branch * 97));
      dst += width;
    }
  }
  CHECK(size_t(dst - s.full.get()) == s.full_bytes());
  int seed = pages * 47 + branch * 33;
  auto ring = [&](auto& v, size_t words) {
    v.resize(words);
    fill(reinterpret_cast<uint8_t*>(v.data()), 2 * words, ++seed);
  };
  ring(s.slide_k, 39 * 2304 * 256);
  ring(s.slide_v, 39 * 2304 * 256);
  if (draft) {
    for (int i = 0; i < 5; ++i) {
      ring(s.draft_k.emplace_back(), 2304 * 1024);
      ring(s.draft_v.emplace_back(), 2304 * 1024);
    }
  }
  return s;
}

std::vector<int> prompt(const PrefixSnapshot& s) {
  auto ids = s.prefix_ids;
  ids.push_back(10);
  return ids;
}
void exact(const PrefixSnapshot& a, const PrefixSnapshot& b) {
  CHECK(a.replayable == b.replayable && b.full && b.image_spans.empty() && a.aligned_pos == b.aligned_pos);
  CHECK(a.prefix_ids == b.prefix_ids && a.slide_k == b.slide_k && a.slide_v == b.slide_v);
  CHECK(a.draft_k == b.draft_k && a.draft_v == b.draft_v);
  CHECK(!std::memcmp(a.full.get(), b.full.get(), a.full_bytes()));
}
void miss(const PrefixSnapshot& s) {
  CHECK(!s.full && !s.replayable && s.aligned_pos == 0 && s.prefix_ids.empty() && s.slide_k.empty());
}
void check_page_layout(const fs::path& path, const PrefixSnapshot& s) {
  CHECK(fs::file_size(path) == page_file);
  std::ifstream file(path, std::ios::binary);
  char magic[8];
  CHECK(file.read(magic, 8) && !std::memcmp(magic, "TJKVP01", 8));
  file.seekg(56);
  const size_t n = s.aligned_pos / 256;
  std::vector<char> buf(65536);
  for (int layer = 0; layer < 13; ++layer) {
    auto check = [&](size_t offset, size_t size) {
      CHECK(file.read(buf.data(), size));
      CHECK(!std::memcmp(buf.data(), s.full.get() + n * (layer * 133120 + offset), size));
    };
    check(0, 65536); check(131072, 1024); check(65536, 65536); check(132096, 1024);
  }
  CHECK(file.peek() == EOF);
}

struct Suite {
  fs::path root;
  disk_kv::Model model;
  std::unique_ptr<DiskKVCache> open(const fs::path& dir, int mib = 1024) const {
    auto c = DiskKVCache::open(dir.string(), mib, model);
    CHECK(c);
    return c;
  }
  void disabled() const {
    auto dir = root / "disabled";
    CHECK(!DiskKVCache::open({}, 8192, {}));
    CHECK(!DiskKVCache::open(dir.string(), 0, {}));
    CHECK(!fs::exists(dir));
    CHECK(!DiskKVCache::open(dir.string(), 128, {"missing.gguf", {}, {}}));
    CHECK(!fs::exists(dir));
    auto c = open(dir, 1);
    CHECK(!c->save(sample(1)) && usage(dir) == 0);
    put(dir / "pages" / "unrelated.txt", "keep");
    c = open(dir);
    auto bad = sample(1);
    auto full = std::move(bad.full);
    CHECK(!c->save(bad));
    bad.full = std::move(full);
    bad.prefix_ids.pop_back();
    CHECK(!c->save(bad));
    bad.prefix_ids.push_back(12);
    bad.image_spans.emplace_back();
    CHECK(!c->save(bad));
    bad.image_spans.clear();
    bad.draft_k.emplace_back();
    CHECK(!c->save(bad));
    bad.draft_k.clear();
    bad.slide_v.pop_back();
    CHECK(!c->save(bad));
    CHECK(usage(dir) == 4);
  }
  void restart() const {
    auto dir = root / "restart";
    auto c = open(dir);
    // Independent hashlib vectors, including a split block at the 4 MiB read boundary.
    CHECK(hex(c->model_key()) == "0a0bd18ef191314dba265b58b86a79f9bd3cdc4c5273ae75ca58dc03b723f4e0");
    auto s = sample(4);
    CHECK(c->save(s));
    auto page = dir / "pages" / "92d96cb883d31fa9f42d2a8f7c3197eb41b3263dadba1d72b1284698a122f49d.kvp";
    check_page_layout(page, s);
    CHECK(usage(dir) == 4 * page_file + tip_bytes(4, false));
    c.reset();
    c = open(dir);
    uint64_t bytes = 0;
    exact(s, c->load(prompt(s), 0, false, &bytes));
    CHECK(bytes == usage(dir));
    exact(s, c->load(prompt(s), 0, true)); // draft availability is a preference
    miss(c->load(s.prefix_ids, 0, false));
    miss(c->load(prompt(s), 1024, false));
    auto changed = prompt(s);
    changed[500]++;
    miss(c->load(changed, 0, false));
    CHECK(c->save(s) && !c->stats().pages_written && !c->stats().tips_written);
    auto d = model;
    d.draft = (root / "draft.gguf").string();
    s = sample(4, 0, true);
    c = DiskKVCache::open(dir.string(), 1024, d);
    CHECK(c && c->save(s));
    c.reset();
    c = DiskKVCache::open(dir.string(), 1024, d);
    CHECK(c);
    exact(s, c->load(prompt(s), 0, true, &bytes));
    CHECK(bytes == 4 * page_file + tip_bytes(4, true));
    exact(s, c->load(prompt(s), 0, false));
    CHECK(c->save(s) && c->stats().page_bytes_written == 0 && c->stats().tip_bytes_written == 0);
    for (auto& p : files(dir, true)) {
      if (fs::file_size(p) != tip_bytes(4, true)) continue;
      flip(p, fs::file_size(p) - 1);
      miss(c->load(prompt(s), 0, true));
      flip(p, fs::file_size(p) - 1);
    }
    std::printf("Restart exact: 52 planes, 2 sliding + 10 draft, IDs, read=%llu bytes\n",
                static_cast<unsigned long long>(bytes));
  }
  void hot_growth() const {
    const auto dir = root / "hot";
    auto c = open(dir);
    auto cold = sample(4);
    CHECK(c->save(cold));
    const auto original = files(dir);
    // Same IDs, different native bytes in a shared page (e.g. a decode
    // row versus prefill256). The following live turns share that variant.
    auto live = [](int pages) {
      auto s = sample(pages);
      s.replayable = false;
      s.full[79] ^= 1;
      return s;
    };
    for (int pages : {8, 12, 16}) {
      auto s = live(pages);
      CHECK(c->save(s));
      CHECK(c->stats().pages_written == uint64_t(4 + pages));
      exact(s, c->load(prompt(s), 0, false));
    }
    miss(c->load(std::vector<int>(32, 7), 0, false));
    c = open(dir);
    auto latest = live(16);
    auto resume = latest.prefix_ids;
    resume.resize(4096 + 50, 7);
    exact(latest, c->load(resume, 0, false));
    exact(cold, c->load(resume, 0, false, nullptr, true));
    CHECK(added(files(dir), original).size() == 16);
    // A second live path uses the same token prefix with different KV.
    // Only the altered shared page and the extension should be new.
    auto next = live(17);
    next.full[79] ^= 2;
    CHECK(c->save(next) && c->stats().pages_written == 2);
    exact(next, c->load(prompt(next), 0, false));
    exact(latest, c->load(resume, 0, false));
    latest.slide_v[37] ^= 1;
    CHECK(c->save(latest) && c->stats().pages_written == 2);
    exact(latest, c->load(resume, 0, false));
    auto other = resume;
    ++other[999];
    miss(c->load(other, 0, false));
    // A later cold writer must also get the original prefill bytes.
    auto clean = sample(16);
    CHECK(c->save(clean));
    exact(clean, c->load(resume, 0, false, nullptr, true));
    exact(next, c->load(prompt(next), 0, false));
    std::puts("Hot growth: 1024 -> 2048 -> 3072 -> 4096, short 32, restart +50 restored 4096");
  }
  void shed_draft() const {
    const auto dir = root / "shed";
    auto configured = model;
    configured.draft = (root / "draft.gguf").string();
    auto c = DiskKVCache::open(dir.string(), 1024, configured);
    auto with_draft = sample(4, 0, true);
    auto legacy = sample(12);
    auto shed = sample(16);
    shed.replayable = false;
    CHECK(c && c->save(with_draft) && c->save(legacy) && c->save(shed));
    c = DiskKVCache::open(dir.string(), 1024, configured);
    CHECK(c);
    miss(c->load(std::vector<int>(32, 7), 0, true));
    exact(legacy, c->load(prompt(legacy), 0, true));
    auto resume = shed.prefix_ids;
    resume.resize(4096 + 50, 7);
    uint64_t bytes = 0;
    exact(shed, c->load(resume, 0, true, &bytes));
    CHECK(bytes == 16 * page_file + tip_bytes(16, false));
    auto equal = sample(16, 0, true);
    equal.replayable = false;
    CHECK(c->save(equal));
    exact(equal, c->load(resume, 0, true));
    std::puts("DFlash reload: longest target-only tip wins, complete draft wins ties");
  }
  void dedup() const {
    auto dir = root / "dedup";
    auto c = open(dir);
    auto a = sample(4);
    auto b = sample(8);
    auto fork = sample(8, 1);
    CHECK(c->save(a));
    const auto first = files(dir);
    CHECK(first.size() == 4 && c->stats().page_bytes_written == 4 * page_file);
    std::map<fs::path, fs::file_time_type> times;
    for (auto& p : first) {
      fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::hours(24));
      times[p] = fs::last_write_time(p);
    }
    for (const auto* s : {&b, &fork}) {
      auto before = c->stats();
      const auto prior = files(dir);
      CHECK(c->save(*s));
      CHECK(added(files(dir), prior).size() == 4 && files(dir).size() == prior.size() + 4);
      CHECK(c->stats().pages_written - before.pages_written == 4);
      CHECK(c->stats().page_bytes_written - before.page_bytes_written == 4 * page_file);
      CHECK(c->stats().tip_bytes_written - before.tip_bytes_written == tip_bytes(8, false));
      for (auto& [p, time] : times) CHECK(fs::last_write_time(p) == time);
    }
    CHECK(files(dir).size() == 12 && files(dir, true).size() == 3);
    CHECK(usage(dir) == 12 * page_file + tip_bytes(4, false) + 2 * tip_bytes(8, false));
    exact(b, c->load(prompt(b), 0, false));
    exact(fork, c->load(prompt(fork), 0, false));
    exact(a, c->load(fork.prefix_ids, 0, false));
    auto edit = prompt(b);
    edit[1050]++;
    exact(a, c->load(edit, 0, false));
    std::printf("Dedup 4 + 4 + 4 pages: %zu bytes each increment, 4 original mtimes intact, %llu total bytes\n",
                4 * page_file, static_cast<unsigned long long>(usage(dir)));
  }
  void isolation(const fs::path& repo) const {
    auto dir = root / "isolation";
    auto s = sample(1);
    auto base = open(dir);
    CHECK(base->save(s));
    auto same = model;
    same.gguf = (root / "renamed.gguf").string();
    fs::copy_file(model.gguf, same.gguf);
    auto other = DiskKVCache::open(dir.string(), 1024, same);
    CHECK(other && other->model_key() == base->model_key());
    exact(s, other->load(prompt(s), 0, false));
    other.reset();
    flip(same.gguf, 3000000);
    auto v1 = model, ultra = model, fp16 = model, d = model, d2 = model;
    v1.patch = (repo / "patches/glimmer-1.5-svd-unit-v1.patch").string();
    ultra.patch = (repo / "patches/glimmer-1.5-svd-ultra-v3.patch").string();
    fp16.kv_mode = "fp16";
    d.draft = (root / "draft.gguf").string();
    d2.draft = (root / "draft2.gguf").string();
    std::set<disk_kv::Hash> keys{base->model_key()};
    for (auto m : {v1, ultra, same, fp16, d, d2}) {
      auto cache = DiskKVCache::open(dir.string(), 1024, m);
      CHECK(cache && keys.insert(cache->model_key()).second);
      miss(cache->load(prompt(s), 0, false));
      CHECK(cache->save(s) && cache->stats().pages_written == 1);
      CHECK(files(dir).size() == keys.size() && files(dir, true).size() == keys.size());
    }
    CHECK(keys.size() == 7);
    exact(s, base->load(prompt(s), 0, false));
    auto tight = open(dir, 100);
    CHECK(files(dir).size() == 1 && files(dir, true).size() == 1);
    CHECK(tight->stats().evictions == 6 && tight->stats().pages_collected == 6);
    exact(s, tight->load(prompt(s), 0, false));
    std::printf("Isolation: 7 namespaces, 7 page files, 7 tips, renamed identical GGUF hit\n");
  }
  void patch_switch() const {
    const auto dir = (root / "switch").string();
    auto m = model;
    m.hash_base_for_patches = true;
    m.draft = (root / "draft.gguf").string();
    auto base = DiskKVCache::open(dir, 512, m);
    CHECK(base && base->stats().fingerprint_bytes == fs::file_size(m.gguf) + fs::file_size(m.draft));
    const auto base_key = base->model_key();
    CHECK(base->base_sha256() && hex(*base->base_sha256()) ==
          "5fd77a8410c9f4ffac0762a7817bd85ed5f911f2837ebed4843a40e868b6141a");
    auto s = sample(1, 0, true);
    CHECK(base->save(s));
    m.patch = (root / "switch.patch").string();
    put(m.patch, "patch A");
    auto patched = DiskKVCache::open(dir, 512, m, base.get());
    CHECK(patched && patched->stats().fingerprint_bytes == 7 && patched->model_key() != base_key);
    const auto patch_key = patched->model_key();
    CHECK(patched->base_sha256() && *patched->base_sha256() == *base->base_sha256());
    miss(patched->load(prompt(s), 0, true));
    CHECK(patched->save(s));
    base.reset();
    m.hash_base_for_patches = false;
    auto cold = DiskKVCache::open(dir, 512, m);
    CHECK(cold && !cold->base_sha256());
    CHECK(cold && cold->model_key() == patch_key);
    exact(s, cold->load(prompt(s), 0, true));
    cold.reset();
    auto clean = m;
    clean.patch.clear();
    base = DiskKVCache::open(dir, 512, clean, patched.get());
    CHECK(base && base->model_key() == base_key && !base->stats().fingerprint_bytes);
    patched.reset();
    exact(s, base->load(prompt(s), 0, true));
    const auto stamp = fs::last_write_time(m.patch);
    put(m.patch, "patch B");
    fs::last_write_time(m.patch, stamp);
    patched = DiskKVCache::open(dir, 512, m, base.get());
    CHECK(patched && patched->model_key() != patch_key);
    miss(patched->load(prompt(s), 0, true));
    clean.draft = (root / "draft2.gguf").string();
    auto different = DiskKVCache::open(dir, 512, clean, base.get());
    CHECK(different && different->stats().fingerprint_bytes == fs::file_size(clean.draft));
    CHECK(different->model_key() != base_key);
    miss(different->load(prompt(s), 0, true));
    std::puts("PASS patch switch with pinned GGUF and draft, cold parity, isolation and replacement");
  }
  void draft_migration() const {
    const auto dir = root / "migration";
    auto current = model;
    current.draft = (root / "draft.gguf").string();
    auto legacy = current;
    legacy.kv_mode = "q8-f16sc-vt/slide-f16";
    auto s = sample(1, 0, true);
    auto c = DiskKVCache::open(dir.string(), 512, legacy);
    CHECK(c && c->save(s));
    c.reset();
    // Simulate the earlier tip's file length. Its manifest and page IDs
    // are intact, and its payload must never be read by the new namespace.
    const auto old_tip = *files(dir, true).begin();
    const auto old_page = *files(dir).begin();
    constexpr size_t old_size = tip_bytes(1, false) + 42'270'720;
    fs::resize_file(old_tip, old_size);
    constexpr size_t both = old_size + tip_bytes(1, true) + 2 * page_file;
    constexpr int budget = (both + (1 << 20) - 1) >> 20;
    c = DiskKVCache::open(dir.string(), budget, current);
    CHECK(c);
    miss(c->load(prompt(s), 0, true));
    CHECK(c->save(s) && !c->stats().evictions);
    c = DiskKVCache::open(dir.string(), budget, current);
    CHECK(c && usage(dir) == both && fs::exists(old_page) && fs::file_size(old_tip) == old_size);
    exact(s, c->load(prompt(s), 0, true));
  }
  void corrupt() const {
    auto dir = root / "corrupt";
    auto c = open(dir);
    auto a = sample(4), b = sample(8);
    CHECK(c->save(a));
    auto shared = files(dir), short_tips = files(dir, true);
    CHECK(c->save(b));
    const auto page = *added(files(dir), shared).begin();
    const auto tip = *added(files(dir, true), short_tips).begin();
    auto fallback = [&] { exact(a, c->load(prompt(b), 0, false)); };
    for (auto [path, offset] : std::vector<std::pair<fs::path, size_t>>{
             {page, 0}, {page, 12}, {page, 19}, {page, 55}, {page, 128991},
             {tip, 0}, {tip, 12}, {tip, 16}, {tip, 20}, {tip, 32}, {tip, 74},
             {tip, 134}, {tip, 500}, {tip, 13001}, {tip, tip_bytes(8, false)-1}}) {
      flip(path, offset);
      fallback();
      flip(path, offset);
    }
    flip(page, 809);
    auto before = c->stats();
    CHECK(c->save(b) && c->stats().pages_written - before.pages_written == 1);
    CHECK(c->stats().tips_written == before.tips_written);
    exact(b, c->load(prompt(b), 0, false));
    fs::resize_file(page, 57);
    fallback();
    CHECK(c->save(b));
    fs::remove(page);
    fallback();
    CHECK(c->save(b));
    fs::resize_file(tip, 40);
    c.reset();
    c = open(dir);
    fallback();
    CHECK(c->save(b));
    flip(tip, 41009);
    before = c->stats();
    CHECK(c->save(b) && c->stats().tips_written - before.tips_written == 1);
    CHECK(c->stats().pages_written == before.pages_written);
    exact(b, c->load(prompt(b), 0, false));
    fs::remove(*shared.begin());
    miss(c->load(prompt(b), 0, false));
    c.reset();
    c = open(dir);
    CHECK(files(dir, true).empty() && files(dir).empty());
    std::printf("Corruption: 15 byte flips, page/tip truncation, missing unique/shared pages, repair and cold miss\n");
  }
  void quota() const {
    auto dir = root / "quota";
    auto c = open(dir, 200);
    auto a = sample(8), b = sample(8, 1), d = sample(8, 2);
    CHECK(c->save(a));
    auto first = files(dir);
    auto first_tip = files(dir, true);
    CHECK(c->save(b));
    auto b_only = added(files(dir), first);
    CHECK(b_only.size() == 4 && usage(dir) <= 200ull << 20);
    auto before = c->stats();
    CHECK(!c->save(sample(72))); // Can't fit by itself, must preserve both residents.
    CHECK(c->stats().pages_written == before.pages_written && files(dir).size() == 12);
    auto now = fs::file_time_type::clock::now();
    for (auto& path : files(dir, true))
      fs::last_write_time(path, now - std::chrono::hours(first_tip.contains(path) ? 5 : 3));
    exact(a, c->load(prompt(a), 0, false)); // Touch the earlier A. B should leave first.
    CHECK(c->save(d));
    CHECK(c->stats().evictions == 1 && c->stats().pages_collected == 4);
    CHECK(files(dir).size() == 12 && files(dir, true).size() == 2);
    for (auto& p : b_only) CHECK(!fs::exists(p));
    for (auto& p : first) CHECK(fs::exists(p));
    CHECK(usage(dir) == 12 * page_file + 2 * tip_bytes(8, false) && usage(dir) <= (200ull << 20));
    std::printf("LRU 200 MiB: 1 evicted, 4 orphan pages swept, 2 tips/12 pages, %llu bytes\n",
                static_cast<unsigned long long>(usage(dir)));
    auto orphan = dir / "pages" / (std::string(64, 'a') + ".kvp");
    fs::copy_file(*first.begin(), orphan);
    auto stale = fs::path(first_tip.begin()->wstring() + L".tmp.121.1");
    put(stale, "truncated");
    c.reset();
    c = open(dir, 200);
    CHECK(!fs::exists(orphan) && !fs::exists(stale));
    miss(c->load(prompt(b), 0, false));
    exact(a, c->load(prompt(a), 0, false));
    exact(d, c->load(prompt(d), 0, false));
    c.reset();
    c = open(dir, 110);
    CHECK(files(dir, true).size() == 1 && files(dir).size() == 8 && usage(dir) <= (110ull << 20));
    exact(d, c->load(prompt(d), 0, false));
  }
  void timing(const std::string& gguf, const std::string& draft) const {
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto start) {
      return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    auto dir = (root / "timing").string();
    const auto t0 = Clock::now();
    auto real = DiskKVCache::open(dir, 2048, {gguf, {}, draft});
    CHECK(real);
    std::printf("GGUF + draft namespace and empty index: %.1f ms\n", ms(t0));
    real.reset();
    // Synthetic data must never enter a real model namespace.
    for (int n : {64,320,324,568}) {
      auto s = sample(n, 0, true);
      auto ids = prompt(s);
      disk_kv::Model fixture{model.gguf, {}, (root / "draft.gguf").string()};
      auto cache = DiskKVCache::open(dir, 2048, fixture);
      CHECK(cache && cache->save(s));
      const auto written = cache->stats().pages_written;
      if (n == 324) {
        const auto& stats = cache->stats();
        CHECK(written == 4 && stats.page_bytes_written == 4 * page_file);
        CHECK(stats.tip_bytes_written == tip_bytes(n, true));
        const auto monolithic = s.full_bytes() + slide_bytes + draft_bytes + s.prefix_ids.size() * sizeof(int);
        std::printf("80K + 1024: %llu page bytes, %llu tip bytes, %.2f%% fewer total bytes\n",
                    static_cast<unsigned long long>(stats.page_bytes_written),
                    static_cast<unsigned long long>(stats.tip_bytes_written),
                    100.0 * (1.0 - double(stats.page_bytes_written + stats.tip_bytes_written) / monolithic));
      }
      cache.reset();
      cache = DiskKVCache::open(dir, 2048, fixture);
      CHECK(cache);
      uint64_t bytes = 0;
      const auto start = Clock::now();
      auto hit = cache->load(ids, 0, true, &bytes);
      const auto elapsed = ms(start);
      exact(s, hit);
      CHECK(bytes == n * page_file + tip_bytes(n, true));
      std::printf("CPU load: aligned=%d read=%.1f MiB time=%.1f ms new_pages=%llu exact (OS cache allowed)\n",
                  s.aligned_pos, bytes / 1048576.0, elapsed, static_cast<unsigned long long>(written));
    }
  }
  void mixed_images() const {
    auto dir = root / "mixed";
    auto c = open(dir);
    auto make_img = [](float val, uint8_t tag) {
      auto img = std::make_shared<ProjectedImage>();
      img->width = 4;
      img->rows = 4;
      img->raw_bytes = {tag};
      img->fp32.assign(16, val);
      return img;
    };
    auto exact_mixed = [](const PrefixSnapshot& a, const PrefixSnapshot& b) {
      CHECK(a.replayable == b.replayable && b.full && a.aligned_pos == b.aligned_pos);
      CHECK(a.prefix_ids == b.prefix_ids && a.slide_k == b.slide_k && a.slide_v == b.slide_v);
      CHECK(a.draft_k == b.draft_k && a.draft_v == b.draft_v);
      CHECK(a.image_spans.size() == b.image_spans.size());
      for (size_t i = 0; i < a.image_spans.size(); ++i) {
        CHECK(a.image_spans[i].begin == b.image_spans[i].begin &&
              a.image_spans[i].count == b.image_spans[i].count &&
              a.image_spans[i].row0 == b.image_spans[i].row0 &&
              a.image_spans[i].image == b.image_spans[i].image);
      }
      CHECK(!std::memcmp(a.full.get(), b.full.get(), a.full_bytes()));
    };
    auto img_a = make_img(0.5f, 1);
    auto img_b = make_img(0.5f, 1);
    img_b->fp32[7] = 0.5001f; // identical digest/raw_bytes, 1 float changed
    auto text_only = sample(1);
    CHECK(c->save(text_only));
    for (bool cold : {false, true}) {
      auto a = sample(4);
      a.replayable = cold;
      std::fill_n(a.prefix_ids.begin() + 510, 4, kImageRow);
      a.image_spans.push_back({510, 4, 0, img_a}); // straddles page boundary 512
      auto b = sample(4);
      b.replayable = cold;
      b.prefix_ids = a.prefix_ids;
      b.image_spans.push_back({510, 4, 0, img_b});
      if (!cold) std::fill_n(b.full.get(), 1024, uint8_t(0x5a));
      CHECK(c->save(a) && c->save(b));

      auto pa = prompt(a);
      exact_mixed(a, c->load(pa, 0, false, nullptr, cold, a.image_spans));
      exact_mixed(b, c->load(pa, 0, false, nullptr, cold, b.image_spans));

      // Same raw_bytes/digest but unseen fp32 must fall back to the pre-image text tip.
      auto img_c = make_img(0.5f, 1);
      img_c->fp32[7] = -0.5f;
      std::vector<ImageSpan> spans_c{{510, 4, 0, img_c}};
      exact(text_only, c->load(pa, 0, false, nullptr, cold, spans_c));
      miss(c->load(pa, 0, false, nullptr, cold, {}));
    }
    // Restart persistence check with exact span restoration.
    c.reset();
    c = open(dir);
    auto a_re = sample(4);
    std::fill_n(a_re.prefix_ids.begin() + 510, 4, kImageRow);
    auto img_copy = make_img(0.5f, 1);
    std::vector<ImageSpan> spans_re{{510, 4, 0, img_copy}};
    auto loaded = c->load(prompt(a_re), 0, false, nullptr, false, spans_re);
    CHECK(loaded.full && loaded.aligned_pos == 1024 && loaded.image_spans.size() == 1);
    CHECK(loaded.image_spans[0].begin == 510 && loaded.image_spans[0].count == 4);
  }
};
} // namespace

int main(int argc, char** argv) {
  try {
    CHECK(argc == 3 || argc == 5);
    fs::path root(argv[1]);
    CHECK(fs::create_directory(root));
    Suite t{root, {(root / "model.gguf").string(), {}, {}}};
    put(t.model.gguf, "GGUF" + std::string((4 << 20) + 57, 'a'));
    put(root / "draft.gguf", "GGUF" + std::string(70000, 'z'));
    fs::copy_file(root / "draft.gguf", root / "draft2.gguf");
    flip(root / "draft2.gguf", 69001);
    t.disabled();
    t.restart();
    t.hot_growth();
    t.shed_draft();
    t.dedup();
    t.isolation(argv[2]);
    t.patch_switch();
    t.draft_migration();
    t.corrupt();
    t.quota();
    t.mixed_images();
    std::puts("Disk KV: 11 suites passed");
    if (argc == 5) t.timing(argv[3], argv[4]);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Disk KV FAIL: %s\n", e.what());
    return 1;
  }
}
