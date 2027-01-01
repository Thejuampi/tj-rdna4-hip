#define RDNA4_KV_REPLAY
#include "test_prefix_replay.cpp"
#include <bit>
#include <set>

namespace {
void check_pool(const BatchPages& pool, int shared) {
  CHECK(pool.shared_pages() == shared && pool[0].shared == shared && pool[1].shared == shared);
  std::set<int> physical;
  for (int s : {0,1}) {
    const auto& map = pool[s].map;
    CHECK(shared <= int(map.size()) && int(map.size()) <= pool[s].reserved);
    for (int j = 0; j < int(map.size()); ++j) {
      CHECK(map[j] >= 0 && map[j] < pool.capacity());
      if (j < shared) CHECK(map[j] == pool[0].map[j]);
      CHECK(physical.insert(map[j]).second == (s == 0 || j >= shared));
      CHECK(pool.is_shared(s, j) == (j < shared));
    }
  }
  CHECK(pool.allocated() == int(physical.size()));
  CHECK(pool.reserved_physical() == pool.reserved() - shared);
  CHECK(pool.reserved_physical() <= pool.capacity());
}

void expect_logic_error(auto operation) {
  try { operation(); } catch (const std::logic_error&) { return; }
  CHECK(false);
}

void shared_prefix() {
  for (int donor : {0,1}) for (int first : {0,1}) for (bool deferred : {false,true}) {
    const int borrower = 1 - donor;
    BatchPages pool(4);
    CHECK(pool.reserve(donor, 3));
    // Reproduce JoinedInit's noncontiguous donor so logical indices cannot
    // accidentally stand in for physical IDs.
    pool.map(donor, 1);
    CHECK(pool.reserve(borrower, 1));
    pool.map(borrower, 1);
    pool.map(donor, 2);
    pool.retire(borrower);
    CHECK(pool[donor].map == IDs({0,2}));
    CHECK(pool.reserve_and_share(borrower, donor, 3, 2));
    CHECK(pool[borrower].map == pool[donor].map);
    CHECK(pool.allocated() == 2 && pool.reserved() == 6 && pool.reserved_physical() == 4);
    check_pool(pool, 2);
    for (int s : {0,1}) {
      CHECK(pool.reserve(s, 2) && pool.reserved_physical() == 3);
      CHECK(pool.reserve(s, 3) && !pool.reserve(s, 4));
      CHECK(!pool.is_shared(s, -1) && !pool.is_shared(s, 2));
      expect_logic_error([&] { pool.assert_writable(s, 2, 1); });
      pool.map(s, 3);
      check_pool(pool, 2);
      expect_logic_error([&] { pool.assert_writable(s, 0, 1); });
      expect_logic_error([&] { pool.assert_writable(s, 1, 2); });
      expect_logic_error([&] { pool.assert_writable(s, -1, 1); });
      expect_logic_error([&] { pool.assert_writable(s, 2, INT_MAX); });
      pool.assert_writable(s, 2, 1);
      pool.assert_writable(s, 3, 0);
    }
    CHECK(pool.allocated() == 4 && !pool.available());
    const int survivor = 1 - first;
    const auto before = pool[survivor].map;
    if (deferred) {
      pool.pin(first);
      pool.pin(first);
      pool.pin(survivor);
    }
    pool.retire(first);
    if (deferred) {
      pool.unpin(first);
      CHECK(pool[first].retiring && pool[first].pins == 1 && !pool.available());
      check_pool(pool, 2);
      expect_logic_error([&] { pool.assert_writable(survivor, 0, 3); });
      pool.unpin(first);
      CHECK(pool[survivor].map == before && pool[survivor].pins == 1);
      pool.unpin(survivor);
    }
    CHECK(pool[first].map.empty() && !pool[first].reserved && !pool[first].retiring);
    CHECK(pool[survivor].map == before && pool[survivor].reserved == 3);
    CHECK(pool.available() == 1);
    check_pool(pool, 0);
    pool.assert_writable(survivor, 0, 3);
    pool.retire(survivor);
    CHECK(pool.available() == 4);
    check_pool(pool, 0);
  }
}

void share_guards_and_trim() {
  BatchPages pool(4);
  CHECK(pool.reserve(0, 3));
  pool.map(0, 2);
  const auto before = pool[0].map;
  CHECK(!pool.reserve_and_share(0, 0, 3, 2));
  CHECK(!pool.reserve_and_share(1, 0, 3, -1));
  CHECK(!pool.reserve_and_share(1, 0, 3, 3));
  CHECK(!pool.reserve_and_share(1, 0, 1, 2));
  CHECK(!pool.reserve_and_share(1, 0, 3, 1)); // Donor still needs its third page.
  CHECK(pool[0].map == before && pool[0].reserved == 3);
  CHECK(pool[1].map.empty() && !pool[1].reserved);
  check_pool(pool, 0);
  CHECK(pool.reserve(1, 1));
  CHECK(!pool.reserve_and_share(1, 0, 3, 2));
  CHECK(pool.reserve(1, 0));
  CHECK(pool.reserve_and_share(1, 0, 3, 2));
  pool.map(0, 3);
  pool.map(1, 3);
  const auto donor = pool[0].map;
  pool.trim(1, 2);
  check_pool(pool, 2);
  pool.trim(1, 1);
  check_pool(pool, 1);
  CHECK(pool.available() == 1 && pool[0].map == donor);
  pool.assert_writable(0, 1, 2);
  CHECK(pool.reserve(1, 2));
  pool.map(1, 2);
  check_pool(pool, 1);
  pool.trim(1, 0);
  check_pool(pool, 0);
  pool.assert_writable(0, 0, 3);
  CHECK(pool.reserve_and_share(1, 0, 1, 0));
  pool.map(1, 1);
  check_pool(pool, 0);
  pool.retire(1);
  pool.pin(0);
  pool.retire(0);
  CHECK(!pool.reserve_and_share(1, 0, 3, 2));
  pool.unpin(0);
  CHECK(pool.available() == 4);
}

void fragmented() {
  BatchPages pool(16);
  std::mt19937 gen(42);
  for (int iteration = 0; iteration < 3000; ++iteration) {
    int i = gen()%2;
    const int n = int(pool[i].map.size());
    if (!pool.available() || (gen()%4 == 0 && n)) {
      auto other = pool[1-i].map;
      pool.retire(i);
      CHECK(pool[1-i].map == other);
    } else {
      CHECK(pool.reserve(i, n+1));
      pool.map(i,n+1);
    }
    std::set<int> all;
    for (int lane : {0,1}) for (int id : pool[lane].map)
      CHECK(id >= 0 && id < 16 && all.insert(id).second);
    CHECK(int(all.size()) + pool.available() == 16);
  }
  pool.retire(0); pool.retire(1);
  CHECK(pool.reserve(0,16));
  pool.map(0,16);
  pool.pin(0); pool.pin(0);
  bool refused = false;
  try { pool.trim(0, 8); } catch (const std::logic_error&) { refused = true; }
  CHECK(refused && pool[0].map.size() == 16 && !pool.available());
  pool.retire(0);
  CHECK(!pool.reserve(1,1));
  pool.unpin(0);
  CHECK(!pool.available());
  pool.unpin(0);
  CHECK(pool.available() == 16);
}

void rollback() {
  RecoverHip recover;
  for (int failure = 0; failure < 52; ++failure) {
    KVPool kv;
    kv.max_pages = 4;
    kv.shared = std::make_unique<KVPool::Shared>(0);
    kv.grow_physical(1);
    CHECK(kv.shared->pages.reserve(0,1));
    kv.shared->pages.map(0,1);
    const auto epoch = kv.generation;
    for (int i = 0; i < 13; ++i) {
      kv.full_k[i][65535] = 12; kv.full_v[i][0] = 13;
      kv.full_ks[i][511] = 14; kv.full_vs[i][0] = 15;
    }
    fail_after = failure;
    bool failed = false;
    try { kv.grow_physical(3); } catch (const std::runtime_error&) { failed = true; }
    fail_after = -1;
    CHECK(failed && kv.cap_pages == 1 && kv.shared->pages.capacity() == 1);
    CHECK(kv.generation == epoch + (failure > 0));
    CHECK(simulated_planes.size() == 52);
    for (int i=0; i<52; ++i) CHECK(kv.shared->plane_pages[i] == (i < failure ? 3 : 1));
    kv.grow_physical(3);
    CHECK(kv.cap_pages == 3 && kv.shared->pages[0].map == IDs{0});
    for (int i = 0; i < 13; ++i)
      CHECK(kv.full_k[i][65535] == 12 && kv.full_v[i][0] == 13 &&
            kv.full_ks[i][511] == 14 && kv.full_vs[i][0] == 15);
  }
}

void shrink_recovery() {
  RecoverHip recover;
  BatchPages fragmented(5);
  CHECK(fragmented.reserve(1,2));
  fragmented.map(1,2);
  CHECK(fragmented.reserve(0,2));
  fragmented.map(0,2);
  expect_logic_error([&] { fragmented.shrink(4); }); // live peer
  fragmented.retire(1);
  CHECK(fragmented[0].map == IDs({2,3}));
  expect_logic_error([&] { fragmented.shrink(2); }); // logical count misses ID 3
  fragmented.pin(0);
  expect_logic_error([&] { fragmented.shrink(4); });
  fragmented.unpin(0);
  fragmented.shrink(4);
  CHECK(fragmented[0].map == IDs({2,3}) && fragmented.available() == 2);
  check_pool(fragmented,0);

  for (int failure = 0; failure < 52; ++failure) {
    KVPool kv;
    kv.max_pages = 4;
    kv.shared = std::make_unique<KVPool::Shared>(0);
    kv.grow_physical(4);
    auto& pages = kv.shared->pages;
    CHECK(pages.reserve(0,2));
    pages.map(0,2);
    for (int i=0; i<13; ++i) {
      kv.full_k[i][131071] = 10+i; kv.full_v[i][65536] = 30+i;
      kv.full_ks[i][1023] = std::bit_cast<_Float16>(uint16_t(0x3100+i));
      kv.full_vs[i][512] = std::bit_cast<_Float16>(uint16_t(0xb100+i));
    }
    auto intact = [&] {
      CHECK(pages[0].map == IDs({0,1}) && simulated_planes.size() == 52);
      for (int i=0; i<13; ++i)
        CHECK(kv.full_k[i][131071] == 10+i && kv.full_v[i][65536] == 30+i &&
              std::bit_cast<uint16_t>(kv.full_ks[i][1023]) == 0x3100+i &&
              std::bit_cast<uint16_t>(kv.full_vs[i][512]) == 0xb100+i);
    };
    const auto epoch = kv.generation;
    fail_after = failure;
    CHECK(!kv.shrink_physical(2));
    fail_after = -1;
    CHECK(kv.cap_pages == 2 && pages.capacity() == 2 && !pages.reserve(0,3));
    CHECK(kv.generation == epoch + (failure > 0));
    for (int i=0; i<52; ++i) CHECK(kv.shared->plane_pages[i] == (i < failure ? 2 : 4));
    intact();
    if (failure % 2) CHECK(kv.shrink_physical(2));
    kv.grow_physical(3);
    CHECK(pages.capacity() == 3 && pages.available() == 1);
    intact();
  }
}

void mapped_snapshot() {
  CacheDir tmp;
  Fixture f;
  f.disk(tmp.path, 512, 11, 6*256);
  auto& kv = f.e.kv_;
  kv.cap_pages = 6;
  kv.shared = std::make_unique<KVPool::Shared>(6);
  auto& pages = kv.shared->pages;
  for (int n=1; n<=3; ++n) for (int i : {0,1}) {
    CHECK(pages.reserve(i,n));
    pages.map(i,n);
  }
  CHECK(pages[0].map == IDs({0,2,4}));
  PrefixSnapshot snap;
  snap.aligned_pos = 768;
  snap.prefix_ids.assign(768,42);
  snap.replayable = true;
  kv.save_sliding_to_host(snap.slide_k, snap.slide_v);
  snap.full = std::make_unique<uint8_t[]>(snap.full_bytes());
  for (size_t j=0;j<snap.full_bytes();++j) snap.full[j] = uint8_t((j>>10)*73+j);
  CHECK(f.e.transfer_full_prefix(snap,true));
  CHECK(f.e.disk_cache_->save(snap));
  const auto original = f.full;
  auto prompt = snap.prefix_ids; prompt.push_back(1);
  auto disk = f.e.disk_cache_->load(prompt,0,false);
  CHECK(disk.full && !std::memcmp(disk.full.get(),snap.full.get(),snap.full_bytes()));
  std::fill(f.full.begin(), f.full.end(), 11);
  CHECK(f.e.transfer_full_prefix(disk,true) && original == f.full);
  for (int i=0;i<13;++i) for (int p : {1,3,5}) {
    CHECK(kv.full_k[i][p*65536] == 11 && kv.full_v[i][p*65536] == 11);
    CHECK(reinterpret_cast<uint8_t*>(kv.full_vs[i])[p*1024] == 11);
  }
  std::memset(disk.full.get(),0,disk.full_bytes());
  CHECK(f.e.transfer_full_prefix(disk,false));
  CHECK(!std::memcmp(disk.full.get(),snap.full.get(),snap.full_bytes()));
  // The disk worker must own the source after the original slot retires.
  snap.prefix_ids[0] = 43;
  auto changed = snap.prefix_ids; changed.push_back(1);
  f.e.disk_cache_->save_async(std::move(snap));
  auto pending = f.e.disk_cache_->lookup_async(changed, 0, false, false);
  pages.retire(0);
  pending->ready.wait(false);
  CHECK(pending->snapshot.full && pending->snapshot.prefix_ids[0] == 43);
  CHECK(!std::memcmp(disk.full.get(),pending->snapshot.full.get(),disk.full_bytes()));
  CHECK(pages[1].map == IDs({1,3,5}));
  CHECK(!f.e.transfer_full_prefix(disk,true));
}
}
int main() {
  shared_prefix();
  share_guards_and_trim();
  fragmented();
  rollback();
  shrink_recovery();
  std::puts("PASS free-tail shrink, fragmented map, peer/pin guards and all 52 partial shrink failures with regrowth");
  mapped_snapshot();
  CHECK(simulated_planes.empty());
  std::puts("PASS shared prefix, trim, retirement, write guards, 3000 fragmented operations, dual pins, 52 growth failures/retries, mapped RAM and disk bytes");
}
