#include "memory_admission.h"
#include "weights.h"
#include <stdexcept>

using namespace rdna4;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

void residency_limits(MemStats m) {
  constexpr uint64_t MiB = 1ull << 20;
  static_assert(kNonLocalLimitBytes == 107374182ull);
  m.vram_nonlocal_usage = 107374181ull;
  CHECK(batch_resident(m, false, 64*MiB));
  CHECK(!batch_resident(m, true));
  ++m.vram_nonlocal_usage;
  CHECK(!batch_resident(m, false));
  m.dxgi_ok = false;
  CHECK(!batch_resident(m, false));
  m.dxgi_ok = true;
  m.vram_nonlocal_usage = 107374181ull - 4*MiB;
  CHECK(batch_resident(m, true));
  CHECK(!batch_resident(m, false, 0, 1));
  --m.vram_nonlocal_usage;
  CHECK(batch_resident(m, false, 0, 1));
  m.vram_nonlocal_usage += 2;
  CHECK(!batch_resident(m, true));
  CHECK(batch_resident(m, false));
  m.vram_nonlocal_budget = m.vram_nonlocal_usage - 1;
  CHECK(!batch_resident(m, false));

  m.vram_nonlocal_usage = 0;
  m.vram_local_usage = 100*MiB;
  for (bool pair : {false, true}) {
    m.vram_local_budget = (100 + 64 + (pair ? 328 : 256))*MiB;
    CHECK(!batch_resident(m, pair, 64*MiB));
    ++m.vram_local_budget;
    CHECK(batch_resident(m, pair, 64*MiB));
    CHECK(!batch_resident(m, pair, UINT64_MAX));
  }
}

void sustained_chat(MemStats m) {
  // task-7089: lines 10, 18, 74-83, 142, 239, 294 and 306. cached is
  // a lower bound on prompt length. Exercise a full 4K mapped window.
  constexpr double GiB = 1073741824.;
  constexpr auto page = KVPool::bytes_per_page_all();
  m.vram_local_usage = uint64_t(13.4837 * GiB);
  m.vram_local_budget = uint64_t(13.6913 * GiB);
  m.vram_nonlocal_usage = uint64_t(.0945 * GiB);
  CHECK(!batch_resident(m, false));
  m.vram_local_usage = uint64_t(12.1251 * GiB);
  m.vram_local_budget = uint64_t(13.7201 * GiB);
  m.vram_nonlocal_usage = 97914880;
  CHECK(!batch_resident(m, false, uint64_t(1.7198 * GiB)));
  CHECK(!batch_resident(m, false, uint64_t(1.7198 * GiB) - (262-225)*page));

  m.vram_local_budget = uint64_t(13.530 * GiB);
  m.vram_local_usage = uint64_t(12.125 * GiB);
  m.vram_nonlocal_usage = uint64_t(.0945 * GiB);
  BatchBudget b{294912,64};
  b.draft = true;
  int changes = 0;
  for (uint32_t prompt : {38116,39196,46659,54962,55010,57531,76836,107223,125265,128018}) {
    const auto plan = plan_turn(m,b,{prompt,65536});
    CHECK(plan.status == AdmitStatus::Granted);
    CHECK(plan.pages == (prompt+4096+31+255)/256);
    if (plan.target > b.capacity) {
      ++changes;
      // Stress the pessimistic case: none of the freed planes leave
      // LOCAL during this trace, even after a default pool trim.
      m.vram_local_usage += plan.target * page;
      b.capacity = plan.target;
      CHECK(batch_resident(m,true,(134ull<<20)+kBatchRuntimeAllowance));
    }
    CHECK(batch_resident(m,false));
  }
  CHECK(changes == 1);
  // A tighter budget can afford 231 pages but not the step to 262.
  b.capacity = 230;
  m.vram_local_usage = m.vram_local_budget - (340ull<<20);
  auto tight = plan_turn(m,b,{54962,65536});
  CHECK(tight.pages == 231 && tight.target == 231 && tight.growth == page);
  CHECK(tight.status == AdmitStatus::Granted);
  m.vram_local_budget = m.vram_local_usage + tight.additional + kVramSafetyReserveBytes;
  CHECK(plan_turn(m,b,{54962,65536}).status == AdmitStatus::Rejected);
}

void captured_growth(MemStats m) {
  // repro_dflash_memory.py, max_slots=2, 192 requested tokens. The old
  // server shed on admission of 83163, before the first prefill launch.
  constexpr double GiB = 1073741824.;
  m.vram_local_usage = uint64_t(13.6594 * GiB);
  m.vram_local_budget = uint64_t(13.9870 * GiB);
  m.vram_nonlocal_usage = uint64_t(.0912 * GiB);
  BatchBudget b{294912,310};
  b.draft = true;
  CHECK(batch_resident(m,false));  // A launch would fit, a resize would not.
  const auto blocked = plan_turn(m,b,{83163,192});
  CHECK(blocked.status == AdmitStatus::Rejected && blocked.target == 326);

  // Replay against the *lower* initial budget of task-7089. Count even
  // the old planes as live until the next observed DXGI sample.
  b.capacity = 64;
  m.vram_local_usage = uint64_t(11.372 * GiB);
  m.vram_local_budget = uint64_t(13.530 * GiB);
  m.vram_nonlocal_usage = 101666816;
  auto start = plan_turn(m,b,{38163,192});
  CHECK(start.status == AdmitStatus::Granted && start.pages == 150);
  CHECK(batch_resident(m,true,start.target * KVPool::bytes_per_page_all() + (198ull << 20)));
  b.capacity = start.target;
  m.vram_local_usage = 13673148416ull;
  for (uint32_t prompt : {42163,50163,58163,66163,74163,83163,91163,99163,108163,116163,125163,128163}) {
    const auto p = plan_turn(m,b,{prompt,192});
    CHECK(p.status == AdmitStatus::Granted && !p.growth && !p.additional);
    CHECK(p.pages == (prompt+192+31+255)/256 && p.pages < b.capacity);
  }
}

void long_solo_growth(MemStats m) {
  // Ultra on RX 9070 XT. The former 768-page tier forced replacements
  // at 193717 and 201634. The latter shed DFlash at 14.5636/14.4079 GiB.
  constexpr double GiB = 1073741824.;
  constexpr auto page = KVPool::bytes_per_page_all();
  m.vram_local_usage = uint64_t(11.372 * GiB);
  m.vram_local_budget = uint64_t(14.365 * GiB);
  m.vram_nonlocal_usage = 97914880;
  for (int initial : {64, 159}) { // startup and post-compaction reclaim
    BatchBudget b{294912,initial};
    b.draft = true;
    auto live = m;
    int changes = 0;
    for (uint32_t prompt : {71350,191740,193717,199719,201634,215511,223880,290900}) {
      const auto p = plan_turn(live,b,{prompt,32768});
      CHECK(p.status == AdmitStatus::Granted && p.target == 1152);
      CHECK(p.pages == std::min(1152u,(prompt+4096+31+255)/256));
      if (p.growth) {
        ++changes;
        live.vram_local_usage += p.target * page;
        CHECK(batch_resident(live,true,198ull<<20));
        b.capacity = p.target;
      } else CHECK(!p.additional);
    }
    CHECK(changes == 1);
  }
  // Smaller budget: preserve the secondary and runtime reserves, still
  // cover 200K + lookahead. No spare allocation near the NON_LOCAL cap.
  BatchBudget b{294912,64};
  b.draft = true;
  m.vram_local_budget = uint64_t(13.530 * GiB);
  const auto p = plan_turn(m,b,{71350,32768});
  CHECK(p.status == AdmitStatus::Granted && p.target >= 798 && p.target < 1152);
  CHECK(batch_resident(m,true,p.target * page + (198ull<<20)));
  m.vram_nonlocal_usage = kMaxNonLocalVramBytes;
  auto tight = plan_turn(m,b,{71350,32768});
  CHECK(tight.status == AdmitStatus::Granted && tight.target == tight.pages);
}

void live_admission(MemStats m) {
  // task-7061, lines 6 and 16-18. Rounding of the DXGI log cannot
  // change the decision, even when the requested output is just one row.
  constexpr double GiB = 1073741824.0;
  m.vram_local_budget = uint64_t(13.6484 * GiB);
  m.vram_local_usage = uint64_t(12.1253 * GiB);
  m.vram_nonlocal_usage = uint64_t(0.0945 * GiB);
  BatchBudget b{294912,64};
  b.draft = true;
  CHECK(plan_turn(m,b,{170000,65536}).status == AdmitStatus::Granted);
  CHECK(plan_turn(m,b,{215192,1}).status == AdmitStatus::Rejected);
  auto p = plan_turn(m,b,{215192,65536});
  CHECK(p.status == AdmitStatus::Rejected && p.pages == 857 && p.target == 857);
  CHECK(p.growth == 793ull * 1730560 && p.resize_peak == (4ull << 20));
  m.vram_local_budget += 80ull << 20;
  CHECK(plan_turn(m,b,{215192,65536}).status == AdmitStatus::Granted);
}

void shared_admission(const MemStats& m) {
  BatchBudget b{DEFAULT_MAX_CTX, 4, 3, 512};
  const TurnDemand d{512, 1};
  CHECK(!d.prompt_data && !d.prompt_len && !b.shared_pages);
  CHECK(plan_turn(m, b, d).target == 68);
  b.shared_pages = 2;
  const auto fit = plan_turn(m, b, d);
  CHECK(fit.status == AdmitStatus::Granted && fit.pages == 3 && fit.target == 4);
  CHECK(!fit.growth && !fit.resize_peak && fit.additional == kBatchRuntimeAllowance);

  // Exceed the 32-page growth step so rounding cannot hide a second discount.
  b = {DEFAULT_MAX_CTX, 128, 100, 25000};
  b.shared_pages = 20;
  const auto growth = plan_turn(m, b, {25000, 500});
  CHECK(growth.status == AdmitStatus::Granted && growth.pages == 100 && growth.target == 180);
  CHECK(growth.growth == 52 * KVPool::bytes_per_page_all());
  CHECK(growth.resize_peak == 128ull * PAGE_TOKENS * KV_DIM);

  auto reject = [&](int peer, int shared) {
    b.peer_pages = peer;
    b.shared_pages = shared;
    const auto p = plan_turn(m, b, d);
    CHECK(p.status == AdmitStatus::Rejected && !p.pages && !p.target && !p.end);
  };
  reject(3, -1);
  reject(0, 1);
  reject(1, 2);
  reject(4, 4);
}

int main() {
  constexpr uint64_t MiB = 1ull << 20;
  static_assert(KVPool::bytes_per_page_all() == 1730560);
  MemStats m;
  m.dxgi_ok = m.hip_luid_matched = true;
  m.vram_local_budget = 1217 * MiB;
  m.vram_nonlocal_budget = 7ull << 30;
  m.vram_nonlocal_usage = 97710505;
  residency_limits(m);
  live_admission(m);
  sustained_chat(m);
  captured_growth(m);
  long_solo_growth(m);
  shared_admission(m);
  BatchBudget b{DEFAULT_MAX_CTX, 64, 33, 8192, false, true, true};
  TurnDemand d{4000,4096,0,false};
  const auto p = plan_turn(m,b,d);
  CHECK(p.status == AdmitStatus::Granted && p.pages == 32 && p.target == 128);
  CHECK(p.resize_peak == 4 * MiB && p.growth == 110755840);
  CHECK(p.rings == 92012544 + 47185920 && p.tables == 59904);
  CHECK(p.additional == p.growth + p.resize_peak + p.rings + 4096*12 + 13*12288 + 52*8192 + 64*MiB);
  m.vram_local_budget = p.additional + kBatchLocalReserve;
  auto exact = plan_turn(m,b,d);
  CHECK(exact.status == AdmitStatus::Granted && exact.target == 65);
  CHECK(p.additional - exact.additional == 63 * KVPool::bytes_per_page_all());
  m.vram_local_budget = exact.additional + kBatchLocalReserve;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Wait);
  ++m.vram_local_budget;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Granted);
  m.vram_nonlocal_usage = kMaxNonLocalVramBytes - 4*MiB;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Granted);
  ++m.vram_nonlocal_usage;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Wait);
  --m.vram_nonlocal_usage;
  CHECK(plan_turn({},b,d).status == AdmitStatus::Wait);
  m.hip_luid_matched = false;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Wait);
  m.hip_luid_matched = true;
  CHECK(plan_turn(m,b,{4000,4096,0,true}).status == AdmitStatus::RequiresSolo);
  CHECK(plan_turn(m,b,{99000,1,1000}).status == AdmitStatus::RequiresSolo);
  b.peer_end = 100001;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::RequiresSolo);
  b.peer_end = 8000;
  b.pending_local = UINT64_MAX;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Rejected);
  b.pending_local = 0;
  b.pending_nonlocal = UINT64_MAX;
  CHECK(plan_turn(m,b,d).status == AdmitStatus::Wait);
  b = {DEFAULT_MAX_CTX,64};
  CHECK(plan_turn({},b,d).status == AdmitStatus::Granted);
  CHECK(plan_turn({},b,{17000,10}).status == AdmitStatus::Rejected);
  CHECK(plan_turn(m,b,{UINT32_MAX,1}).status == AdmitStatus::Rejected);
  auto saturated = plan_turn(m,b,{1,UINT32_MAX,UINT32_MAX});
  CHECK(saturated.pages == 17 && saturated.end == DEFAULT_MAX_CTX);
  CHECK(plan_turn(m,b,{145408,32768}).status == AdmitStatus::Rejected);
  m.vram_local_budget = 3ull << 30;
  auto large = plan_turn(m,b,{145408,32768});
  CHECK(large.status == AdmitStatus::Granted && !large.rings && large.pages == 585);
  CHECK(large.end == 178176);
  b = {DEFAULT_MAX_CTX,704};
  b.draft = true;
  m.vram_local_budget = 608 * MiB;
  for (uint32_t budget : {32768u,65536u}) {
    auto hot = plan_turn(m,b,{152000,budget,512});
    CHECK(hot.status == AdmitStatus::Granted && hot.pages == 610 && hot.target == 704);
    CHECK(hot.end == int(152512 + budget) && !hot.additional);
    auto longer = plan_turn(m,b,{200000,budget,512});
    CHECK(longer.status == AdmitStatus::Granted && longer.end == int(200512 + budget));
    CHECK(longer.pages == 798 && longer.target == 798 && longer.resize_peak == 44 * MiB);
    CHECK(longer.growth == 94 * KVPool::bytes_per_page_all());
  }
  CHECK(plan_turn(m,{DEFAULT_MAX_CTX,704,10,2048},{40000,65536}).status == AdmitStatus::RequiresSolo);
  m.vram_local_budget = 3ull << 30;
  CHECK(plan_turn(m,b,{224,1}).pages == 1 && plan_turn(m,b,{224,1,1}).pages == 2);
  b = {16384,64,64,16384,false,true,false};
  auto pair = plan_turn(m,b,{16000,384});
  CHECK(pair.target == 128 && pair.pages == 64 && pair.rings == 92012544);
  std::puts("PASS aggregate admission, shared-page discount, exact ring/plane charges, guards, overflow, large solo and telemetry");
}
