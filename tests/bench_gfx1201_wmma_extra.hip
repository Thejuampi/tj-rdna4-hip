// Probe extra gfx1201 WMMA instructions: fp8_fp8 (16x16x16), iu4 (16x16x32), bf16 (16x16x16)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

using vi2i = int __attribute__((ext_vector_type(2)));
using vi3i = int __attribute__((ext_vector_type(3)));
using vi8i = int __attribute__((ext_vector_type(8)));
using float8 = float __attribute__((ext_vector_type(8)));
using bf16_8 = __bf16 __attribute__((ext_vector_type(8)));

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIP err %d (%s) at %d\n", (int)e_, hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

__global__ void wmma_i8_k16(int32_t* sink, int iters) {
  int tid = threadIdx.x;
  vi2i A0 = {tid * 17 + 1, tid * 13 + 3}, A1 = {tid * 11 + 5, tid * 7 + 7};
  vi2i B0 = {tid * 19 + 2, tid * 23 + 4}, B1 = {tid * 29 + 6, tid * 31 + 8};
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
  if (sum == 123456789) sink[blockIdx.x * 256 + tid] = sum;
}

__global__ void wmma_fp8_k16(float* sink, int iters) {
  int tid = threadIdx.x;
  vi2i A0 = {0x38383838 ^ tid, 0x38383838}, A1 = {0x39393939 ^ tid, 0x39393939};
  vi2i B0 = {0x38383838, 0x38383838 ^ tid}, B1 = {0x39393939, 0x39393939 ^ tid};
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
  if (sum == 123456.0f) sink[blockIdx.x * 256 + tid] = sum;
}

__global__ void wmma_iu4_k32(int32_t* sink, int iters) {
  int tid = threadIdx.x;
  vi2i A0 = {tid * 17 + 1, tid * 13 + 3}, A1 = {tid * 11 + 5, tid * 7 + 7};
  vi2i B0 = {tid * 19 + 2, tid * 23 + 4}, B1 = {tid * 29 + 6, tid * 31 + 8};
  vi8i c0 = {}, c1 = {}, c2 = {}, c3 = {};
  for (int i = 0; i < iters; i++) {
    c0 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A0, true, B0, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A0, true, B1, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A1, true, B0, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A1, true, B1, c3, false);
    c0 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A1, true, B0, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A1, true, B1, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A0, true, B0, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, A0, true, B1, c3, false);
  }
  int sum = c0[0] + c1[0] + c2[0] + c3[0];
  if (sum == 123456789) sink[blockIdx.x * 256 + tid] = sum;
}

int main() {
  hipDeviceProp_t prop{};
  CK(hipGetDeviceProperties(&prop, 0));
  int blocks = prop.multiProcessorCount * 8;
  int warps = blocks * 8;
  int iters = 4096;
  double ops16 = (double)warps * iters * 8.0 * (2.0 * 16 * 16 * 16);
  double ops32 = (double)warps * iters * 8.0 * (2.0 * 16 * 16 * 32);

  void* sink = nullptr;
  CK(hipMalloc(&sink, blocks * 256 * 4));
  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
  float ms = 0;

  auto run = [&](const char* name, auto launch_fn, double ops) {
    launch_fn(64); CK(hipDeviceSynchronize());
    CK(hipEventRecord(e0)); launch_fn(iters); CK(hipEventRecord(e1));
    CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ms, e0, e1));
    std::printf("%-20s: %.3f ms -> %.1f TOPS/TFLOPS\n", name, ms, ops / (ms * 1e9));
  };
  run("iu8_16x16x16", [&](int it){ wmma_i8_k16<<<blocks,256>>>((int32_t*)sink, it); }, ops16);
  run("fp8_fp8_16x16x16", [&](int it){ wmma_fp8_k16<<<blocks,256>>>((float*)sink, it); }, ops16);
  run("iu4_16x16x32", [&](int it){ wmma_iu4_k32<<<blocks,256>>>((int32_t*)sink, it); }, ops32);
  CK(hipFree(sink));
  return 0;
}
