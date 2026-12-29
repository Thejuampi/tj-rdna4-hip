// CPU only. Execute the four- and eight-wave fused HIP bodies on x86 fibers.
// WMMA is modeled with ordered FP32 fma. Inspect the exact A and B operand
// bits and the incoming accumulator at every K16, independently of rounding.
// Adapted from the W2-C plain prefill lane simulator.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <bit>
#include "gguf_reader.h"
#include <random>
#include <string>
#include <cstdlib>
#define __device__
#define __forceinline__ inline
#define __popc __builtin_popcount
#define __builtin_amdgcn_readfirstlane(i) (i)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __syncwarp() suspend_lane(Lane::warp)
#define CHECK(x)                  \
  do {                            \
    if (!(x)) fail(#x, __LINE__); \
  } while (false)
static int currentK, currentP, currentOp, total;
struct index_t {
  int x;
};
index_t threadIdx, blockIdx;
[[noreturn]] static void fail(const char* expr, int line) {
  std::fprintf(stderr, "FAIL line %d: %s; K=%d tile=%d tid=%d op=%d\n", line, expr, currentK, currentP,
               threadIdx.x, currentOp);
  std::exit(2);
}
#include "ggml_tables.h"
using half8 = _Float16 __attribute__((ext_vector_type(8)));
using half2v = _Float16 __attribute__((ext_vector_type(2)));
using float8 = float __attribute__((ext_vector_type(8)));
using vu4 = uint32_t __attribute__((ext_vector_type(4)));
struct uint2 {
  uint32_t x, y;
};
constexpr int H_DIM = 6656, Q_DIM = 4096;
uint32_t cpu_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
  uint64_t pair = uint64_t(hi) << 32 | lo;
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    unsigned idx = (sel >> (8 * i)) & 255;
    CHECK(idx < 8);
    v |= ((pair >> (8 * idx)) & 255u) << (8 * i);
  }
  return v;
}
#define __builtin_amdgcn_perm cpu_perm
// Both IQ FMAs cancel exactly in binary32 and produce representable half factors.
_Float16 cpu_fma(_Float16 x, _Float16 y, _Float16 z) {
  return (_Float16)std::fma(float(x), float(y), float(z));
}
half2v cpu_fma(half2v x, half2v y, half2v z) { return {cpu_fma(x[0], y[0], z[0]), cpu_fma(x[1], y[1], z[1])}; }
#define __builtin_elementwise_fma cpu_fma
template <int QT, bool Packed, bool ScaleFirst = false, class Fn>
void for_each_u_r16(const uint16_t*, int, int, int, int, const uint32_t*, Fn&&);
using Kernel = void (*)(const _Float16*, const uint8_t*, const float*, _Float16*, int, int);
struct Launch {
  Kernel fn;
  const _Float16* x;
  const uint8_t* w;
  const float* other;
  _Float16* y;
  int rows, k;
};
struct Lane {
  void* fiber;
  enum State { init, barrier, wmma, warp, done } state;
  half8 a, b;
  float8 acc, result;
};
// A Windows fiber represents one lane. Suspend at each collective so that
// writes by the whole workgroup/wave are visible when its lanes resume.
static Lane lanes[256];
static void* host;
static void __declspec(noinline) suspend_lane(Lane::State s) {
  lanes[threadIdx.x].state = s;
  SwitchToFiber(host);
}
void pre64_lds_barrier() { suspend_lane(Lane::barrier); }
float8 cpu_wmma(half8 b, half8 a, float8 acc) {
  auto& lane = lanes[threadIdx.x];
  lane.a = a;
  lane.b = b;
  lane.acc = acc;
  suspend_lane(Lane::wmma);
  return lane.result;
}
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 cpu_wmma
void CALLBACK run_lane(void* p) {
  auto& arg = *static_cast<Launch*>(p);
  arg.fn(arg.x, arg.w, arg.other, arg.y, arg.rows, arg.k);
  suspend_lane(Lane::done);
  fail("resumed after exit", __LINE__);
}
void resume_lane(int tid, Lane::State expected) {
  threadIdx.x = tid;
  SwitchToFiber(lanes[tid].fiber);
  CHECK(lanes[tid].state == expected);
}
#include "pre64_fused.inc"
static uint64_t checkedA, checkedOut, checkedSteps, checkedWmma;
static constexpr int flat = 64 * 256;
bool bitsame(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }
template <int QT>
void test(int rows, int K, int rb, const uint8_t* raw, const char* name, bool silu, Kernel reference,
          Kernel candidate) {
  currentK = K;
  constexpr int D = sb256_bytes<QT>();
  int nsb = K / 256;
  CHECK(K > 0 && K % 256 == 0 && rows % 64 == 0 && rb < rows / 64);
  std::mt19937 rng(0xe3000000u + QT * 100000 + K + rb + total);
  const size_t tile_bytes = size_t(64) * nsb * D;
  std::vector<uint8_t> synthetic;
  if (!raw) {
    synthetic.resize((rb + 1) * tile_bytes);
    raw = synthetic.data();
    auto* first = synthetic.data() + rb * tile_bytes;
    for (int i = 0; i < 64 * nsb; i++) {
      auto* p = first + i * D;
      uint16_t scale = uint16_t(0x1000 + (rng() % 0x1c00));
      if (i % 17 == 0) scale = 0;
      if (i % 19 == 0) scale |= 0x8000;
      std::memcpy(p, &scale, 2);
      for (int j = 2; j < D; j++) p[j] = uint8_t(rng());
    }
  }
  const auto* first = raw + rb * tile_bytes;
  // Independent scalar GGUF decode, then round once to half.
  std::vector<_Float16> denseA(64 * K), denseB(256 * K), packed(256 * K);
  std::vector<uint16_t> weights((rb + 1) * tile_bytes / 2);
  for (int r = 0; r < 64; r++)
    for (int s = 0; s < nsb; s++)
      for (int l = 0; l < 32; l++) {
        const uint8_t* p = first + (r * nsb + s) * D;
        auto emit = [&](int k, float x) { denseA[r * K + s * 256 + k] = (_Float16)x; };
        if constexpr (QT == 18) emit_sb256_iq3_xxs(p, l, emit);
        if constexpr (QT == 21) emit_sb256_iq3_s(p, l, emit);
        if constexpr (QT == 22) emit_sb256_iq2_s(p, l, emit);
      }
  for (int g = 0; g < nsb; g++)
    for (int tid = 0; tid < 256; tid++) {
      blockIdx.x = rb * nsb + g;
      threadIdx.x = tid;
      repack_lane_r16<QT>(raw, weights.data(), rows, nsb);
    }
  for (auto& x : denseB) x = (_Float16)((int(rng() & 65535) - 32768) * 0x1p-14f);
  std::vector<unsigned char> bseen(K * 32);
  for (int g = 0; g < K / 8; g++)
    for (int tid = 0; tid < 256; tid++) {
      blockIdx.x = g;
      threadIdx.x = tid;
      auto ij = packed256_fragment(K * 256);
      CHECK(ij.src >= 0 && ij.src < K * 32 && ij.dst >= 0 && ij.dst < K * 32 && !bseen[ij.dst]++);
      std::memcpy(&packed[ij.dst * 8], &denseB[ij.src * 8], 16);
    }
  // Reference every ordered K16 prefix, across all 16,384 outputs.
  std::vector<float> prefixes((K / 16) * flat), refA(denseA.begin(), denseA.end()),
      refB(denseB.begin(), denseB.end());
  for (int r = 0; r < 64; r++)
    for (int t = 0; t < 256; t++) {
      float y = 0;
      for (int k = 0; k < K; k += 16) {
        for (int j = 0; j < 16; j++) y = std::fma(refA[r * K + k + j], refB[t * K + k + j], y);
        prefixes[k / 16 * flat + t * 64 + r] = y;
      }
    }
  // Scalar side input is row-major. Independently derive the packed
  // address as [row/16][token/16][row-half][token%16][row%8].
  constexpr int guard = 256;
  const auto poison = std::bit_cast<_Float16>(uint16_t(0xffff));
  std::vector<float> other(256 * rows, std::bit_cast<float>(uint32_t(0x7fc0abcd)));
  std::vector<_Float16> storage(256 * rows + 2 * guard), oldY(flat), expected(flat);
  _Float16* y = storage.data() + guard;
  std::array<bool, flat> visited{};
  for (int t = 0; t < 256; t++)
    for (int r = 0; r < 64; r++) {
      int i = t * rows + rb * 64 + r;
      float v = (int(rng() & 65535) - 32768) * 0x1p-12f;
      switch ((t * 64 + r) % 97) {
        case 0:
          v = -0.0f;
          break;
        case 1:
          v = 0.0f;
          break;
        case 2:
          v = -100.0f;
          break;
        case 3:
          v = 100.0f;
          break;
        case 4:
          v = 0x1p-20f;
          break;
      }
      other[i] = v;
      float a = prefixes[(K / 16 - 1) * flat + t * 64 + r];
      int dst = (((r / 16 * 16 + t / 16) * 2 + (r % 16) / 8) * 16 + t % 16) * 8 + r % 8;
      CHECK(!visited.at(dst));
      visited[dst] = true;
      expected[dst] = (_Float16)(silu ? (v / (1.0f + expf(-v))) * a : v * (1.0f / (1.0f + expf(-a))));
      CHECK(!std::isnan(float(expected[dst])));
    }
  for (int nw : {8, 4}) {
    std::fill(storage.begin(), storage.end(), poison);
    int nt = nw * 32, nb = 16 / nw;
    blockIdx.x = rb;
    Launch args = {nw == 8 ? reference : candidate,
                   packed.data(),
                   (const uint8_t*)weights.data(),
                   other.data(),
                   y,
                   rows,
                   K};
    auto& ash = pre64_direct_ash<QT>();
    auto& grid = pre64_direct_grid<QT>();
    std::memset(grid, 0xff, sizeof(grid));
    std::memset(ash, 0xff, sizeof(ash));
    for (int i = 0; i < nt; i++) {
      lanes[i].fiber = CreateFiberEx(65536, 524288, FIBER_FLAG_FLOAT_SWITCH, run_lane, &args);
      CHECK(lanes[i].fiber);
    }
    for (int i = nt - 1; i >= 0; i--) resume_lane(i, Lane::barrier);
    if constexpr (QT == 18) CHECK(!std::memcmp(grid, iq3xxs_grid, sizeof(grid)));
    if constexpr (QT == 21) CHECK(!std::memcmp(grid, iq3s_grid, sizeof(grid)));
    if constexpr (QT == 22) CHECK(!std::memcmp(grid, iq2s_grid, sizeof(grid)));
    for (int p = 0; p < K / 64; p++) {
      currentP = p;
      // Resume all producers to the publish barrier before releasing any consumer.
      for (int tid = 0; tid < nt; tid++) resume_lane(tid, Lane::barrier);
      for (int r = 0; r < 64; r++)
        for (int q = 0; q < 8; q++) {
          const auto* a = &ash[p & 1][r * 64 + (q ^ (r & 7)) * 8];
          CHECK(!std::memcmp(a, &denseA[r * K + p * 64 + q * 8], 16));
        }
      std::memset(ash[(p + 1) & 1], 0xff, sizeof(ash[0]));
      // Alternate the order of the waves. Each WMMA suspends all 32 lanes.
      for (int ww = 0; ww < nw; ww++) {
        int wv = (p & 1) ? ww : nw - 1 - ww;
        Lane* wave = lanes + 32 * wv;
        for (int u = 0; u < 4; u++)
          for (int m = 0; m < 4; m++)
            for (int b = 0; b < nb; b++) {
              currentOp = (u * 4 + m) * nb + b;
              int step = 4 * p + u, t0 = 16 * (nb * wv + b), r0 = 16 * m;
              for (int l = 0; l < 32; l++) {
                resume_lane(wv * 32 + l, Lane::wmma);
                int ks = step * 16 + (l / 16) * 8;
                CHECK(!std::memcmp(&wave[l].a, &denseA[(r0 + l % 16) * K + ks], 16));
                CHECK(!std::memcmp(&wave[l].b, &denseB[(t0 + l % 16) * K + ks], 16));
              }
              // Software wave32 WMMA. Verify incoming and outgoing FP32 bits at every step.
              for (int l = 0; l < 32; l++) {
                int row = r0 + l % 16;
                for (int i = 0; i < 8; i++) {
                  int token = (l / 16) * 8 + i;
                  int idx = step * flat + (t0 + token) * 64 + row;
                  float v = wave[l].acc[i];
                  CHECK(bitsame(v, step ? prefixes[idx - flat] : 0.0f));
                  for (int k = 0; k < 16; k++) {
                    int half = k & 8 ? 16 : 0;
                    v = std::fma(float(wave[half + l % 16].a[k % 8]), float(wave[half + token].b[k % 8]), v);
                  }
                  CHECK(bitsame(v, prefixes[idx]));
                  wave[l].result[i] = v;
                }
              }
              if (nw == 4) checkedWmma++;
            }
      }
    }
    // No wave may reuse Ash before all consumers retire the final A bank.
    for (int i = nt - 1; i >= 0; i--) resume_lane(i, Lane::barrier);
    for (int m = 0; m < 4; m++)
      for (int b = 0; b < nb; b++) {
        for (int wv = nw - 1; wv >= 0; wv--) {
          int dst = (m * 16 + wv * nb + b) * 256;
          auto* tile = &ash[0][wv * 256];
          auto* out = y + rb * flat + dst;
          std::fill_n(tile, 256, poison);
          for (int l = 31; l >= 0; l--) resume_lane(wv * 32 + l, Lane::warp);
          CHECK(!std::memcmp(tile, expected.data() + dst, 256 * sizeof(_Float16)));
          for (int j = 0; j < 256; j++) CHECK(std::bit_cast<uint16_t>(out[j]) == 0xffff);
          for (int l = 0; l < 32; l++) resume_lane(wv * 32 + l, Lane::warp);
          CHECK(!std::memcmp(out, expected.data() + dst, 256 * sizeof(_Float16)));
        }
      }
    for (int i = 0; i < nt; i++) {
      resume_lane(i, Lane::done);
      DeleteFiber(lanes[i].fiber);
    }
    for (int i = -guard; i < 256 * rows + guard; i++) {
      if (i >= rb * flat && i < (rb + 1) * flat) continue;
      CHECK(std::bit_cast<uint16_t>(y[i]) == 0xffff);
    }
    CHECK(!std::memcmp(y + rb * flat, expected.data(), flat * sizeof(_Float16)));
    if (nw == 8)
      std::copy_n(y + rb * flat, flat, oldY.data());
    else
      CHECK(!std::memcmp(y + rb * flat, oldY.data(), flat * sizeof(_Float16)));
  }
  checkedA += 64 * K;
  checkedOut += flat;
  checkedSteps += flat * (K / 16);
  total++;
  std::printf("PASS %s qt=%d rows=%d K=%d rb=%d %s outputs=%d\n", silu ? "silu" : "sig", QT, rows, K, rb, name,
              flat);
  std::fflush(stdout);
}

template <int QT>
void verify(const rdna4::GgufFile& model, bool silu, Kernel ref, Kernel e2, int expected_count) {
  static_assert(candidate::pre64_direct_threads<QT> == 128);
  int count = 0;
  for (int layer = 0; layer < 52; layer++) {
    std::string name = "blk." + std::to_string(layer) + (silu ? ".ffn_up.weight" : ".attn_gate.weight");
    const auto& w = model.require(name);
    if (w.type != QT) continue;
    int rows = silu ? 19968 : 4096;
    constexpr int K = 6656;
    CHECK(w.dims.size() == 2 && w.dims[0] == K && w.dims[1] == rows);
    CHECK(w.nbytes == size_t(rows) * (K / 256) * sb256_bytes<QT>());
    // Include both boundary tiles plus an interior tile in every real matrix.
    for (int rb : {0, 1 + (17 * layer + QT) % (rows / 64 - 2), rows / 64 - 1})
      test<QT>(rows, K, rb, w.data, name.c_str(), silu, ref, e2);
    ++count;
  }
  CHECK(count == expected_count);
  for (int k : {256, 512, 768}) test<QT>(640, k, k / 256 * 3, nullptr, "synthetic", silu, ref, e2);
  std::printf("PASS %s qt=%d real matrices=%d real tiles=%d synthetic=3\n", silu ? "silu" : "sig", QT, count,
              3 * count);
}

int main(int argc, char** argv) {
  CHECK(argc == 2);
  rdna4::GgufFile model;
  std::string error;
  if (!model.open(argv[1], &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  host = ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH);
  CHECK(host);
  verify<18>(model, true, baseline::ggml_gemm_pre64_direct_silu_IQ3_XXS,
             candidate::ggml_gemm_pre64_direct_silu_IQ3_XXS, 12);
  verify<18>(model, false, baseline::ggml_gemm_pre64_direct_sig_IQ3_XXS,
             candidate::ggml_gemm_pre64_direct_sig_IQ3_XXS, 6);
  verify<21>(model, true, baseline::ggml_gemm_pre64_direct_silu_IQ3_S,
             candidate::ggml_gemm_pre64_direct_silu_IQ3_S, 12);
  verify<21>(model, false, baseline::ggml_gemm_pre64_direct_sig_IQ3_S,
             candidate::ggml_gemm_pre64_direct_sig_IQ3_S, 3);
  verify<22>(model, true, baseline::ggml_gemm_pre64_direct_silu_IQ2_S,
             candidate::ggml_gemm_pre64_direct_silu_IQ2_S, 14);
  verify<22>(model, false, baseline::ggml_gemm_pre64_direct_sig_IQ2_S,
             candidate::ggml_gemm_pre64_direct_sig_IQ2_S, 6);
  CHECK(ConvertFiberToThread());
  CHECK(total == 177);
  std::printf(
      "PASS cases=%d A=%llu packed outputs=%llu K16 prefixes per schedule=%llu "
      "software WMMA per schedule=%llu mismatches=0\n",
      total, (unsigned long long)checkedA, (unsigned long long)checkedOut, (unsigned long long)checkedSteps,
      (unsigned long long)checkedWmma);
}
