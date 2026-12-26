#include "common.h"

#include <windows.h>
#include <psapi.h>
#include <dxgi.h>
#include <d3d11.h>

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
struct DxgiSegInfo {
  uint64_t Budget;
  uint64_t CurrentUsage;
  uint64_t AvailableForReservation;
  uint64_t CurrentUsageReserved;
};
using PFN_QVMI = HRESULT(STDMETHODCALLTYPE*)(void*, UINT, int, DxgiSegInfo*);
} // namespace

MemStats query_mem_stats() {
  MemStats st{};
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  pmc.cb = sizeof(pmc);
  if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
    st.host_rss_bytes = pmc.WorkingSetSize;
    st.host_private_bytes = pmc.PrivateUsage;
  }

  IDXGIFactory1* factory = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
    return st;
  }
  static const GUID IID_Adapter3 = {0x645967A4, 0x1392, 0x4310,
                                    {0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD}};
  static const GUID IID_DXGIDevice = {0x54EC77FA, 0x1377, 0x44E6,
                                      {0x8C, 0x32, 0x88, 0xFD, 0x5F, 0x44, 0xC8, 0x4C}};
  for (UINT i = 0; i < 4 && !st.dxgi_ok; i++) {
    IDXGIAdapter1* a1 = nullptr;
    if (factory->EnumAdapters1(i, &a1) != S_OK) break;
    ID3D11Device* dev = nullptr;
    if (SUCCEEDED(D3D11CreateDevice(a1, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0,
                                    D3D11_SDK_VERSION, &dev, nullptr, nullptr)) && dev) {
      IDXGIDevice* dxdev = nullptr;
      IDXGIAdapter* da = nullptr;
      if (SUCCEEDED(dev->QueryInterface(IID_DXGIDevice, reinterpret_cast<void**>(&dxdev))) && dxdev) {
        dxdev->GetAdapter(&da);
      }
      void* a3raw = nullptr;
      if (da && SUCCEEDED(da->QueryInterface(IID_Adapter3, &a3raw)) && a3raw) {
        void** vtbl = *reinterpret_cast<void***>(a3raw);
        PFN_QVMI qvi = reinterpret_cast<PFN_QVMI>(vtbl[14]);
        DxgiSegInfo li{}, nl{};
        if (SUCCEEDED(qvi(a3raw, 0, 0, &li)) && SUCCEEDED(qvi(a3raw, 0, 1, &nl)) && li.Budget > 0) {
          st.vram_local_budget = li.Budget;
          st.vram_local_usage = li.CurrentUsage;
          st.vram_nonlocal_budget = nl.Budget;
          st.vram_nonlocal_usage = nl.CurrentUsage;
          st.dxgi_ok = true;
        }
        reinterpret_cast<IUnknown*>(a3raw)->Release();
      }
      if (da) da->Release();
      if (dxdev) dxdev->Release();
      dev->Release();
    }
    a1->Release();
  }
  factory->Release();
  return st;
}

void print_mem_stats(const char* tag) {
  MemStats m = query_mem_stats();
  constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
  std::printf("[MEM %s] VRAM LOCAL=%.3f/%.3f GiB NON_LOCAL=%.3f/%.3f GiB | HOST RSS=%.3f GiB PRIV=%.3f GiB\n",
              tag,
              m.vram_local_usage / GiB, m.vram_local_budget / GiB,
              m.vram_nonlocal_usage / GiB, m.vram_nonlocal_budget / GiB,
              m.host_rss_bytes / GiB, m.host_private_bytes / GiB);
  std::fflush(stdout);
}

} // namespace rdna4
