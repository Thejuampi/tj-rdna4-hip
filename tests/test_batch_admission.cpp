#include "memory_admission.h"
#include "weights.h"
#include <stdexcept>

using namespace rdna4;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

void residency_limits(MemStats m) {
  constexpr uint64_t MiB = 1ull << 20;
  static_assert(kMaxNonLocalVramBytes == 107374182ull);
  m.vram_nonlocal_usage = 107374182ull;
  CHECK(batch_resident(m, false, 64*MiB));
  CHECK(!batch_resident(m, true));
  ++m.vram_nonlocal_usage;
  CHECK(!batch_resident(m, false));
  m.dxgi_ok = false;
  CHECK(!batch_resident(m, false));
  m.dxgi_ok = true;
  m.vram_nonlocal_usage = 107374182ull - 4*MiB;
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
  shared_admission(m);
  BatchBudget b{DEFAULT_MAX_CTX, 64, 33, 8192, false, true, true};
  TurnDemand d{4000,4096,0,false};
  const auto p = plan_turn(m,b,d);
  CHECK(p.status == AdmitStatus::Granted && p.pages == 32 && p.target == 128);
  CHECK(p.resize_peak == 4 * MiB && p.growth == 110755840);
  CHECK(p.rings == 92012544 + 47185920 && p.tables == 59904);
  CHECK(p.additional == p.growth + p.resize_peak + p.rings + 4096*12 + 13*12288 + 52*8192 + 64*MiB);
  m.vram_local_budget = p.additional + kBatchLocalReserve;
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
