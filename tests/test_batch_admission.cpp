#include "memory_admission.h"
#include "weights.h"
#include <stdexcept>

using namespace rdna4;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
int main() {
  constexpr uint64_t MiB = 1ull << 20;
  static_assert(KVPool::bytes_per_page_all() == 1730560);
  MemStats m;
  m.dxgi_ok = m.hip_luid_matched = true;
  m.vram_local_budget = 1217 * MiB;
  m.vram_nonlocal_budget = 7ull << 30;
  m.vram_nonlocal_usage = 97710505;
  BatchBudget b{DEFAULT_MAX_CTX, 64, 33, 8192, false, true, true};
  TurnDemand d{4000,4096,0,false};
  const auto p = plan_turn(m,b,d);
  CHECK(p.status == AdmitStatus::Granted && p.pages == 32 && p.target == 128);
  CHECK(p.resize_peak == 4 * MiB && p.growth == 110755840);
  CHECK(p.rings == 92012544 + 42270720 && p.tables == 59904);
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
  CHECK(plan_turn(m,b,{1,UINT32_MAX,UINT32_MAX}).pages == 1152);
  CHECK(plan_turn(m,b,{145408,32768}).status == AdmitStatus::Rejected);
  m.vram_local_budget = 3ull << 30;
  auto large = plan_turn(m,b,{145408,32768});
  CHECK(large.status == AdmitStatus::Granted && !large.rings && large.pages == 697);
  CHECK(plan_turn(m,b,{224,1}).pages == 1 && plan_turn(m,b,{224,1,1}).pages == 2);
  b = {16384,64,64,16384,false,true,false};
  auto pair = plan_turn(m,b,{16000,384});
  CHECK(pair.target == 128 && pair.pages == 64 && pair.rings == 92012544);
  std::puts("PASS aggregate admission, exact ring/plane charges, guards, overflow, large solo and telemetry");
}
