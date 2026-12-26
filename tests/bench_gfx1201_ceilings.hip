// Silicon ceiling microbenchmark for AMD Radeon RX 9070 XT (gfx1201 / RDNA4).
// Measures actual sustained rates for:
//   1. Global GDDR6 read bandwidth (GB/s) with uint4 coalesced streaming
//   2. v_wmma_i32_16x16x16_iu8 sustained TOPS (pure register-loop compute)
//   3. v_wmma_f32_16x16x16_f16 sustained TFLOP/s (pure register-loop compute)
//   4. v_wmma_f32_16x16x16_fp8_fp8 (probed via #ifdef if supported by compiler)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
using vi2i = int __attribute__((ext_vector_type(2)));
using vi8i = int __attribute__((ext_vector_type(8)));

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); return 1; } } while (0)

__global__ void bw_read_kernel(const uint4* __restrict__ src, uint32_t* __restrict__ sink, int64_t nvec) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int64_t i = idx; i < nvec; i += stride) {
    uint4 v = src[i];
    acc ^= (v.x ^ v.y ^ v.z ^ v.w);
  }
  if (acc == 0xdeadbeefu) sink[threadIdx.x] = acc;
}

__global__ void wmma_i8_peak_kernel(int32_t* __restrict__ sink, int iters) {
  int tid = threadIdx.x;
  vi2i A0 = {tid * 17 + 1, tid * 13 + 3};
  vi2i A1 = {tid * 11 + 5, tid * 7 + 7};
  vi2i B0 = {tid * 19 + 2, tid * 23 + 4};
  vi2i B1 = {tid * 29 + 6, tid * 31 + 8};
  vi8i c0 = {}, c1 = {}, c2 = {}, c3 = {};
  for (int i = 0; i < iters; i++) {
    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B0, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B1, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B0, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B1, c3, false);
    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B0, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A1, true, B1, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B0, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A0, true, B1, c3, false);
  }
  int sum = c0[0] + c1[0] + c2[0] + c3[0];
  if (sum == 123456789) sink[blockIdx.x * blockDim.x + tid] = sum;
}

__global__ void wmma_f16_peak_kernel(float* __restrict__ sink, int iters) {
  int tid = threadIdx.x;
  _Float16 h = (_Float16)(tid * 0.01f);
  half8 A0 = {h, h, h, h, h, h, h, h};
  half8 A1 = {h, -h, h, -h, h, -h, h, -h};
  half8 B0 = {h, h, -h, -h, h, h, -h, -h};
  half8 B1 = {-h, h, -h, h, -h, h, -h, h};
  float8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
  for (int i = 0; i < iters; i++) {
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, c1);
    c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, c2);
    c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, c3);
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B0, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A1, B1, c1);
    c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B0, c2);
    c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(A0, B1, c3);
  }
  float sum = c0[0] + c1[0] + c2[0] + c3[0];
  if (sum == 123456.0f) sink[blockIdx.x * blockDim.x + tid] = sum;
}

#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12)
#define HAS_FP8_WMMA 1
__global__ void wmma_fp8_peak_kernel(float* __restrict__ sink, int iters) {
  int tid = threadIdx.x;
  vi2i A0 = {tid * 17 + 1, tid * 13 + 3};
  vi2i A1 = {tid * 11 + 5, tid * 7 + 7};
  vi2i B0 = {tid * 19 + 2, tid * 23 + 4};
  vi2i B1 = {tid * 29 + 6, tid * 31 + 8};
  float8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
  for (int i = 0; i < iters; i++) {
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A0, B0, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A0, B1, c1);
    c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A1, B0, c2);
    c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A1, B1, c3);
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A1, B0, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A1, B1, c1);
    c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A0, B0, c2);
    c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A0, B1, c3);
  }
  float sum = c0[0] + c1[0] + c2[0] + c3[0];
  if (sum == 123456.0f) sink[blockIdx.x * blockDim.x + tid] = sum;
}
#endif

int main() {
  hipDeviceProp_t prop{};
  CK(hipGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (%s) CUs=%d clock=%dMHz memClock=%dMHz bus=%dbit\n",
              prop.name, prop.gcnArchName, prop.multiProcessorCount,
              prop.clockRate / 1000, prop.memoryClockRate / 1000, prop.memoryBusWidth);

  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));

  // 1. Bandwidth (1 GiB read to blow past Infinity Cache 64 MiB)
  const size_t bytes = 1024ull * 1024ull * 1024ull;
  uint4* dbuf = nullptr;
  uint32_t* dsink = nullptr;
  CK(hipMalloc(&dbuf, bytes));
  CK(hipMalloc(&dsink, 4096 * 64));
  CK(hipMemset(dbuf, 1, bytes));
  int64_t nvec = bytes / 16;
  bw_read_kernel<<<1024, 256>>>(dbuf, dsink, nvec);
  CK(hipDeviceSynchronize());
  CK(hipEventRecord(e0));
  for (int r = 0; r < 10; r++) bw_read_kernel<<<1024, 256>>>(dbuf, dsink, nvec);
  CK(hipEventRecord(e1));
  CK(hipEventSynchronize(e1));
  float ms = 0;
  CK(hipEventElapsedTime(&ms, e0, e1));
  std::printf("GDDR6 read BW (1 GiB x10): %.2f ms -> %.1f GB/s\n", ms / 10.0f, (bytes * 10.0) / (ms * 1e6));
  CK(hipFree(dbuf));

  // 2. WMMA INT8 peak (2*16*16*16 = 8192 ops per WMMA per warp)
  int blocks = prop.multiProcessorCount * 8;
  int warps_total = blocks * 8; // 256 threads = 8 warps
  int iters = 4096;
  double ops_per_run = (double)warps_total * iters * 8.0 * 8192.0;

  wmma_i8_peak_kernel<<<blocks, 256>>>((int32_t*)dsink, 64);
  CK(hipDeviceSynchronize());
  CK(hipEventRecord(e0));
  wmma_i8_peak_kernel<<<blocks, 256>>>((int32_t*)dsink, iters);
  CK(hipEventRecord(e1));
  CK(hipEventSynchronize(e1));
  CK(hipEventElapsedTime(&ms, e0, e1));
  std::printf("WMMA iu8_16x16x16: %.3f ms -> %.1f TOPS\n", ms, ops_per_run / (ms * 1e9));

  wmma_f16_peak_kernel<<<blocks, 256>>>((float*)dsink, 64);
  CK(hipDeviceSynchronize());
  CK(hipEventRecord(e0));
  wmma_f16_peak_kernel<<<blocks, 256>>>((float*)dsink, iters);
  CK(hipEventRecord(e1));
  CK(hipEventSynchronize(e1));
  CK(hipEventElapsedTime(&ms, e0, e1));
  std::printf("WMMA f16_16x16x16: %.3f ms -> %.1f TFLOP/s\n", ms, ops_per_run / (ms * 1e9));

#ifdef HAS_FP8_WMMA
  wmma_fp8_peak_kernel<<<blocks, 256>>>((float*)dsink, 64);
  CK(hipDeviceSynchronize());
  CK(hipEventRecord(e0));
  wmma_fp8_peak_kernel<<<blocks, 256>>>((float*)dsink, iters);
  CK(hipEventRecord(e1));
  CK(hipEventSynchronize(e1));
  CK(hipEventElapsedTime(&ms, e0, e1));
  std::printf("WMMA fp8_16x16x16: %.3f ms -> %.1f TOPS\n", ms, ops_per_run / (ms * 1e9));
#else
  std::printf("WMMA fp8_16x16x16: builtin not detected\n");
#endif
  CK(hipFree(dsink));
  return 0;
}
