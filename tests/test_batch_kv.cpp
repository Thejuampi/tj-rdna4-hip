#define RDNA4_KV_REPLAY
#include "test_prefix_replay.cpp"
#include <set>

namespace {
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
  fragmented();
  rollback();
  mapped_snapshot();
  CHECK(simulated_planes.empty());
  std::puts("PASS 3000 fragmented operations, dual pins, 52 growth failures/retries, mapped RAM and disk bytes");
}
