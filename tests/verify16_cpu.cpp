// Standalone x86 test. No HIP headers, imports, device enumeration or DLLs.
#include "gguf_reader.h"
#include "verify16_layout.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using half8 = _Float16 __attribute__((ext_vector_type(8)));
using half2v = _Float16 __attribute__((ext_vector_type(2)));
using vu4 = uint32_t __attribute__((ext_vector_type(4)));
using float8 = float __attribute__((ext_vector_type(8)));
constexpr int HD = 128, KVH = 2, KV_DIM = 256, PAGE_TOKENS = 256, PAGE_MASK = 255;
constexpr float ATTN_SCALE = 0.08838834764831845f, LOG2E = 1.4426950408889634f;
namespace r3 { inline float keep_f32(float x) { return x; } }
struct alignas(8) uint2 { uint32_t x, y; };
struct Index { int x, y; };
thread_local Index blockIdx{}, threadIdx{}, gridDim{};

static uint32_t byte_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
  uint64_t src = (uint64_t(hi) << 32) | lo;
  uint32_t dst = 0;
  for (int i = 0; i < 4; ++i) {
    unsigned j = (sel >> (8*i)) & 255;
    if (j > 7) throw std::runtime_error("unexpected byte selector");
    dst |= ((src >> (8*j)) & 255) << (8*i);
  }
  return dst;
}
#define __device__
#define __forceinline__ inline
#define __popc __builtin_popcount
#define __syncwarp() ((void)0)
#define __builtin_amdgcn_perm byte_perm
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
// Emulate a read from one of three wave registers. Each register holds
// one value per column in both 16-lane rows. Initialize before parallel work.
static uint32_t lane_table[3][16];
#define __builtin_amdgcn_permlane16_var(old, reg, sel, fi, bc) lane_table[reg][(sel) & 15]
#include "r16.inc"
#undef __builtin_amdgcn_permlane16_var
thread_local unsigned native_exp_calls;
static float native_exp(float x) { ++native_exp_calls; return std::exp2(x); }
#define __all(x) (x)
#define __builtin_amdgcn_exp2f native_exp
#include "attention.inc"
#undef __builtin_amdgcn_exp2f
#undef __all
using float4 = float __attribute__((ext_vector_type(4)));
namespace raw_pick {
struct Pick;
template<bool Final> void reduce(Pick, Pick*, int*, float*);
}
#define __global__
#define __launch_bounds__(n)
#include "pick.inc"
#undef __launch_bounds__
#undef __global__
namespace raw_pick {
// Run the actual two grid-row entry points. Model __ballot + __ffs by
// retaining the first equal value in a wave and then the first winning wave.
template<bool Final> void reduce(Pick p, Pick* parts, int* ids, float* values) {
  static Pick waves[8];
  const int tid = threadIdx.x, w = tid >> 5;
  if (!(tid & 31)) waves[w] = p;
  else if (p.score > waves[w].score) waves[w] = p;
  if (tid != 255) return;
  Pick result = waves[0];
  for (auto q : waves) if (q.score > result.score) result = q;
  if constexpr (Final) { ids[0] = result.id; values[0] = result.score; }
  else parts[blockIdx.x] = result;
}
} // namespace raw_pick

#undef __device__
#undef __forceinline__
#undef __popc
#undef __syncwarp
#undef __builtin_amdgcn_perm
#undef __builtin_amdgcn_sched_barrier

namespace {
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

template<class F> void parallel(int count, F work) {
  std::atomic<int> next{};
  std::array<std::exception_ptr, 8> errors{};
  std::vector<std::jthread> threads;
  for (int i = 0; i < std::min(count, 8); ++i)
    threads.emplace_back([&, i] {
      try {
        for (;;) {
          int j = next++;
          if (j >= count) break;
          work(j);
        }
      } catch (...) { errors[i] = std::current_exception(); }
    });
  threads.clear();
  for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

using namespace ggml_hip;
using namespace rdna4;

// Every row and K256 record, including the last four output waves. The
// reference decodes original GGUF offsets in FP32, then rounds once to half.
// The candidate executes the production R16 pipeline up to the WMMA input.
template<int QT> void weights(const GgufFile& file) {
  constexpr int size = sb256_bytes<QT>();
  constexpr bool compact = QT == 18 || QT == 21 || QT == 22;
  constexpr bool masks = QT == 16 || QT == 17 || compact;
  constexpr int words = IqGridLds<QT>::WORDS;
  alignas(16) uint32_t grid[QT == 23 ? 256 : words]{}, old_grid[words]{};
  for (int t = 0; t < 256; ++t) {
    if constexpr (QT == 23)
      reinterpret_cast<v16::H2*>(grid)[t] = v16::iq4_pair(t, kvalues_iq4nl);
    else {
      IqGridLds<QT>::load(grid, t);
      if (masks && t < 16) {
        const auto m = nibble_mask(t);
        lane_table[0][t] = m.x;
        lane_table[1][t] = m.y;
        lane_table[2][t] = make_lane_scale_ab<QT, masks>(t);
      }
    }
    if constexpr (compact || QT == 23) {
      IqGridLds<QT>::load(old_grid, t);
    }
  }
  uint64_t count = 0;
  int tensors = 0;
  struct Job { const GgufTensor* t; int rb0, stop; };
  std::vector<Job> jobs;
  for (auto& [name,t] : file.tensors()) {
    if (t.dims.size() != 2 || t.type != QT) continue;
    int k = int(t.dims[0]), rows = int(t.dims[1]);
    require(k % 256 == 0 && rows % 16 == 0 && t.nbytes == uint64_t(rows)*(k/256)*size, "bad tensor shape");
    if (name == "output.weight") require(QT == 23 && rows == 202048 && k == 6656, "bad output tensor");
    count += uint64_t(k) * rows;
    ++tensors;
    for (int rb = 0; rb < rows/16; rb += 32) jobs.push_back({&t, rb, std::min(rows/16, rb+32)});
  }
  require(count != 0, "missing GGUF format");
  if constexpr (QT == 23) require(file.require("output.weight").type == QT, "missing IQ4_XS head");
  parallel(int(jobs.size()), [&](int index) {
    const auto [tensor, begin, stop] = jobs[index];
    const int nsb = int(tensor->dims[0])/256;
    for (int rb = begin; rb < stop; ++rb) {
      const uint8_t* rows = tensor->data + int64_t(rb)*16*nsb*size;
      // Use four aligned R16 records at a time, including the last short strip.
      alignas(16) uint16_t packed[4 * 16 * size/2];
      for (int start = 0; start < nsb; start += 4) {
        int n = std::min(4, nsb-start);
        if constexpr (lane_r16<QT>) {
          // Map this strip into a miniature 16-row source for the real repacker.
          alignas(16) uint8_t stripe[16 * 4 * size];
          for (int c = 0; c < 16; ++c)
            std::memcpy(stripe + c*n*size, rows + (c*nsb + start)*size, n*size);
          blockIdx.x = 0;
          for (int t = 0; t < 64*n; ++t) {
            threadIdx.x = t;
            repack_lane_r16<QT>(stripe, packed, 16, n);
          }
        } else {
          for (int b = 0; b < n; ++b)
            for (int i = 0; i < size/2; ++i)
              for (int c = 0; c < 16; ++c)
                packed[(b * size/2 + i)*16 + c] = ld_u16_ua(rows + (c*nsb + start+b)*size + 2*i);
        }
        for (int b = 0; b < n; ++b) for (int c = 0; c < 16; ++c) {
          const auto* raw = rows + (c*nsb + start+b)*size;
          const auto* sb = packed + b*16*size/2;
          alignas(16) _Float16 expected[256], actual[256], original[256];
          for (int lane = 0; lane < 32; ++lane)
            emit_sb256<QT>(raw, lane, [&](int i, float v) { expected[i] = (_Float16)v; });
          for (int h = 0; h < 2; ++h) {
            int next = 0;
            auto emit = [&](int u, auto w) {
              require(u == next++, "wrong WMMA fragment order");
              half8 a = wmma_half8_r16(true, w);
              std::memcpy(actual + u*16 + 8*h, &a, sizeof(a));
            };
            for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, QT == 23, masks, masks>(
                sb, 0, 16, h, c, grid, emit, true, uint2{0,1}, 2);
            if constexpr (compact) {
              // Check the lane-register tables against ALU sign masks too.
              for_each_u_r16<QT, true>(sb, 0, 16, h, c, old_grid, [&](int u, half8 a) {
                std::memcpy(original + u*16 + 8*h, &a, sizeof(a));
              });
            } else if constexpr (QT == 23) {
              for_each_u_r16<QT>(sb, 0, 16, h, c, old_grid, [&](int u, const float* f) {
                half8 a = floats_to_half8(f);
                std::memcpy(original + u*16 + 8*h, &a, sizeof(a));
              });
            }
            require(next == 16, "missing WMMA input");
          }
          if constexpr (compact || QT == 23)
            require(!std::memcmp(original, actual, sizeof actual), "original R16 operand mismatch");
          if (std::memcmp(expected, actual, sizeof(expected))) {
            for (int i = 0; i < 256; ++i)
              if (std::bit_cast<uint16_t>(expected[i]) != std::bit_cast<uint16_t>(actual[i])) {
                std::fprintf(stderr, "%s row=%d sb=%d i=%d ref=%a actual=%a\n", tensor->name.c_str(),
                             rb*16+c, start+b, i, (double)expected[i], (double)actual[i]);
                throw std::runtime_error("GGUF operand mismatch");
              }
          }
        }
      }
    }
  });
  std::printf("%-8s %3d tensors, %llu FP16 operands, bit differences=0\n", ggml_type_info(QT).name, tensors, count);
  std::fflush(stdout);
}
#include "verify16_attention.h"
#include "verify16_stages.h"
} // namespace

int main(int argc, char** argv) try {
  require(argc == 2, "usage: verify16_cpu MODEL.gguf");
  test_stages();
  test_attention();
  rdna4::GgufFile file;
  std::string err;
  if (!file.open(argv[1], &err)) throw std::runtime_error(err);
  weights<8>(file);
  weights<18>(file);
  weights<21>(file);
  weights<22>(file);
  weights<23>(file);
  weights<16>(file);
  weights<17>(file);
  weights<19>(file);
  weights<29>(file);
  weights<42>(file);
  weights<10>(file);
  weights<11>(file);
  weights<12>(file);
  synthetic_k<13>();
  synthetic_k<14>();
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "FAIL %s\n", ex.what());
  return 1;
}
