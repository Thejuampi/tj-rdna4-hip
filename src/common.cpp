#include "common.h"

#include <windows.h>
#include <psapi.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <mutex>
#include <utility>

namespace rdna4 {

static double qpc_inv_freq_ms() {
  static double inv = []() {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    return 1000.0 / static_cast<double>(f.QuadPart);
  }();
  return inv;
}

double now_ms() {
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return static_cast<double>(c.QuadPart) * qpc_inv_freq_ms();
}

namespace {
using Microsoft::WRL::ComPtr;

struct AdapterCache {
  ComPtr<IDXGIFactory1> factory;
  ComPtr<IDXGIAdapter3> adapter;
  LUID luid{};
  uint32_t node_mask = 0;
};

bool read_budgets(const AdapterCache& gpu, MemStats& st) {
  const UINT node = gpu.node_mask ? std::countr_zero(gpu.node_mask) : 0;
  DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
  if (FAILED(gpu.adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
      FAILED(gpu.adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal)) ||
      !local.Budget) return false;

  st.vram_local_budget = local.Budget;
  st.vram_local_usage = local.CurrentUsage;
  st.vram_nonlocal_budget = nonlocal.Budget;
  st.vram_nonlocal_usage = nonlocal.CurrentUsage;
  st.dxgi_ok = true;
  static_assert(sizeof(st.adapter_luid) == sizeof(LUID));
  std::memcpy(st.adapter_luid, &gpu.luid, sizeof(LUID));
  st.adapter_node_mask = gpu.node_mask;
  st.luid_ok = gpu.luid.LowPart != 0 || gpu.luid.HighPart != 0;
  return true;
}

void query_vram(MemStats& st) {
  static std::mutex mutex;
  static AdapterCache cached;
  std::lock_guard lock(mutex);
  if (cached.adapter) {
    if (cached.factory->IsCurrent() && read_budgets(cached, st)) { st.hip_luid_matched = true; return; }
    cached = {};
  }

  hipDeviceProp_t props{};
  static_assert(sizeof(props.luid) == sizeof(LUID));
  const LUID zero{};
  const bool have_hip_luid = hipGetDeviceProperties(&props, 0) == hipSuccess &&
                             std::memcmp(props.luid, &zero, sizeof(LUID)) != 0;
  AdapterCache gpu;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(gpu.factory.GetAddressOf())))) return;
  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> candidate;
    if (gpu.factory->EnumAdapters1(i, candidate.GetAddressOf()) != S_OK) return;
    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(candidate->GetDesc1(&desc))) continue;
    if (have_hip_luid && std::memcmp(&desc.AdapterLuid, props.luid, sizeof(LUID)) != 0) continue;
    if (FAILED(candidate.As(&gpu.adapter))) continue;
    gpu.luid = desc.AdapterLuid;
    gpu.node_mask = have_hip_luid ? props.luidDeviceNodeMask : 0;
    if (!read_budgets(gpu, st)) continue;
    // A pre-HIP fallback must be matched again once device 0 has an identity.
    st.hip_luid_matched = have_hip_luid;
    if (have_hip_luid) cached = std::move(gpu);
    return;
  }
}
} // namespace

MemStats query_mem_stats() {
  MemStats st{};
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  pmc.cb = sizeof(pmc);
  if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
    st.host_rss_bytes = pmc.WorkingSetSize;
    st.host_private_bytes = pmc.PrivateUsage;
  }

  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof(memory);
  if (GlobalMemoryStatusEx(&memory)) {
    st.ram_total_bytes = memory.ullTotalPhys;
    st.ram_avail_phys_bytes = memory.ullAvailPhys;
    PERFORMANCE_INFORMATION perf{};
    perf.cb = sizeof(perf);
    if (GetPerformanceInfo(&perf, sizeof(perf)) && perf.PageSize) {
      const uint64_t pages = perf.CommitLimit > perf.CommitTotal ? perf.CommitLimit - perf.CommitTotal : 0;
      const uint64_t system_commit = pages > UINT64_MAX / perf.PageSize ? UINT64_MAX : pages * perf.PageSize;
      st.ram_avail_commit_bytes = std::min<uint64_t>(memory.ullAvailPageFile, system_commit);
      st.ram_ok = true;
    }
  }
  query_vram(st);
  return st;
}

void print_mem_stats(const char* tag) {
  MemStats m = query_mem_stats();
  constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
  char vram[160] = "LOCAL/NON_LOCAL unavailable";
  char ram[96] = "unavailable";
  if (m.dxgi_ok) {
    std::snprintf(vram, sizeof(vram), "LOCAL=%.3f/%.3f GiB NON_LOCAL=%.3f/%.3f GiB",
                  m.vram_local_usage / GiB, m.vram_local_budget / GiB,
                  m.vram_nonlocal_usage / GiB, m.vram_nonlocal_budget / GiB);
  }
  if (m.ram_ok) {
    std::snprintf(ram, sizeof(ram), "phys=%.3f GiB commit=%.3f GiB",
                  m.ram_avail_phys_bytes / GiB, m.ram_avail_commit_bytes / GiB);
  }
  std::printf("[MEM %s] VRAM %s | HOST RSS=%.3f GiB PRIV=%.3f GiB | AVAIL RAM %s\n",
              tag, vram, m.host_rss_bytes / GiB, m.host_private_bytes / GiB, ram);
  std::fflush(stdout);
}

} // namespace rdna4
