// Run the production R16 repackers, codebook loader, GEMV lane body and
// ordered FMA chain. Compare to the raw GGUF emitters before any split sum.
#include "gguf_reader.h"
#include <map>
#include <random>
#include "decode_host.h"

constexpr int Q_DIM = 4096, KV_DIM = 256, H_DIM = 6656;
inline void pre64_lds_barrier() {}
// Replay high lanes first and supply their result to the low lanes.
thread_local float high;
float attn_xor16(float x) {
  if (threadIdx.x & 16) high = x;
  return high;
}
#include "decode.inc"

using namespace rdna4;
using namespace ggml_hip;
struct Counts { int tensors = 0; int64_t rows = 0, weights = 0, partials = 0; };

void q8_sweep() {
  int combinations = 0;
  for (unsigned bits = 0; bits < 65536; ++bits) {
    if ((bits & 0x7c00) == 0x7c00) continue;
    float d = float(std::bit_cast<_Float16>(uint16_t(bits)));
    for (unsigned byte = 0; byte < 256; byte += 8) {
      uint32_t base = byte * 0x01010101u;
      emit_q8(0, base + 0x03020100u, base + 0x07060504u, d, [&](int, const float* w) {
        for (int j = 0; j < 8; ++j) {
          float reference = float(int8_t(byte+j)) * d;
          // Exact cancellation can canonicalize a zero weight. Check its
          // numerical value and the bits of the actual first dot product.
          CHECK(w[j] == reference);
          same(std::fma(w[j], -0.375f, 0.f), std::fma(reference, -0.375f, 0.f));
          ++combinations;
        }
      });
    }
  }
  CHECK(combinations == 63488*256);
  std::printf("PASS Q8_0 all %d finite FP16 scale and signed byte combinations\n", combinations);
}

template<int QT>
void replay(const GgufTensor& t, Counts& stats) {
  constexpr int bytes = sb256_bytes<QT>();
  int rows = int(t.dims[1]), k = int(t.dims[0]), nsb = k / 256;
  CHECK(k % 256 == 0 && rows % 16 == 0 && t.nbytes == size_t(rows) * nsb * bytes);
  const int gx = (rows + 127) / 128;
  const int splits = gx <= 4 ? min(nsb, 26) : gx <= 64 ? 4 : gx <= 160 ? 2 : 1;
  const int threads = rows == 6656 || rows == 19968 ? 128 : 256;
  const int tile = threads / 2;
  const bool paired = k == H_DIM && (rows == Q_DIM || rows == KV_DIM);
  const bool kv = rows == KV_DIM;
  if (paired) CHECK(QT == 8 ? kv : !kv);
  // The pair wrapper addresses complete projections by blockIdx.x. Each
  // host worker owns a disjoint R16 stripe and its corresponding output.
  std::vector<vu4> matrix(paired ? t.nbytes / sizeof(vu4) : 0);
  std::vector<float> pair_y(paired ? rows * splits : 0, NAN);
  std::vector<float> x(k);
  std::mt19937 rng(9070 + k + rows);
  for (auto& v : x) v = (int(rng() >> 16) - 32768) / 32768.f;
  parallel_for((rows + tile - 1) / tile, [&](int group) {
    const int start = group * tile, count = min(tile, rows - start);
    const uint8_t* raw = t.data + size_t(start) * nsb * bytes;
    std::vector<vu4> packed(paired ? 0 : size_t(count) * nsb * bytes / sizeof(vu4));
    auto* words = reinterpret_cast<uint16_t*>(paired ?
        matrix.data() + size_t(start) * nsb * bytes / sizeof(vu4) : packed.data());
    blockDim.x = 256;
    if constexpr (lane_r16<QT>) {
      for (int i = 0; i < count * nsb * 4; ++i) {
        blockIdx.x = i / 256; threadIdx.x = i % 256;
        repack_lane_r16<QT>(raw, words, count, nsb);
      }
    } else {
      for (int i = 0; i < count * nsb * (bytes / 2); ++i) {
        blockIdx.x = i / 256; threadIdx.x = i % 256;
        repack_ggml_r16(reinterpret_cast<const uint16_t*>(raw), words, count, nsb, bytes / 2);
      }
    }
    std::vector<float> y(count * splits, NAN);
    blockDim.x = threads;
    auto kernel = [&](int tid, int n, int split) {
      threadIdx.x = tid;
      ggml_gemv_r16_sk_impl<QT>(x.data(), reinterpret_cast<uint8_t*>(words), y.data(),
                                n, k, splits, 0, split);
    };
    // Populate the real shared table with all producers, returning at the row guard.
    if constexpr (GemvGridLds<QT>::WORDS > 1)
      for (int tid = 0; tid < threads; ++tid) kernel(tid, 0, 0);
    for (int s = 0; s < splits; ++s) {
      for (int r = 0; r < count; ++r) {
        int tid = 32 * (r / 16) + r % 16;
        kernel(tid + 16, count, s);
        kernel(tid, count, s);
        if (paired) {
          blockIdx.x = (kv ? 128 : 0) + gx*s + group;
          auto* w = reinterpret_cast<const uint8_t*>(matrix.data());
          for (int lane : {tid + 16, tid}) {
            threadIdx.x = lane;
            raw_project_pair<QT>(x.data(), kv ? nullptr : w, kv ? w : nullptr,
                                 kv ? nullptr : pair_y.data(), kv ? pair_y.data() : nullptr);
          }
        }
      }
    }
    for (int r = 0; r < count; ++r) {
      float expected = 0, actual = 0;
      for (int s = 0; s < splits; ++s) {
        float acc[2]{};
        for (int b = s*nsb/splits; b < (s+1)*nsb/splits; ++b) {
          float w[256];
          const uint8_t* sb = raw + (r * nsb + b) * bytes;
          for (int lane = 0; lane < 32; ++lane)
            emit_sb256<QT>(sb, lane, [&](int col, float value) { w[col] = value; });
          for (int j = 0; j < 256; ++j) {
            int h = (j >> 3) & 1;
            acc[h] = std::fma(w[j], x[256*b + j], acc[h]);
          }
        }
        float partial = acc[0] + acc[1];
        if (y[s*count+r] != partial)
          std::fprintf(stderr, "%s type=%d row=%d split=%d halves=%g %g\n",
                       t.name.c_str(), QT, start+r, s, acc[0], acc[1]);
        same(y[s * count + r], partial);
        if (paired) same(pair_y[s * rows + start + r], partial);
        actual = s ? actual + y[s*count + r] : y[r];
        expected = s ? expected + partial : partial;
      }
      same(actual, expected);
    }
  });
  ++stats.tensors;
  stats.rows += rows;
  stats.partials += int64_t(rows) * splits;
  stats.weights += int64_t(rows) * k;
}

// Q5_K and Q6_K are compiled fallbacks absent from the teacher GGUF.
// Randomize bits and signed scales while keeping the stored half scales finite.
template<int QT> void synthetic() {
  constexpr int rows = 640, k = H_DIM, bytes = sb256_bytes<QT>();
  std::mt19937 rng(9070 + QT);
  std::vector<uint8_t> data(rows * (k/256) * bytes);
  for (auto& b : data) b = uint8_t(rng());
  for (size_t i = 0; i < data.size(); i += bytes) {
    _Float16 scales[] = {(_Float16)((int(rng()%2049)-1024) / 65536.f),
                         (_Float16)((rng()%1024) / 65536.f)};
    std::memcpy(data.data() + i + (QT == 14 ? 208 : 0), scales, QT == 14 ? 2 : 4);
  }
  Counts c;
  replay<QT>({"synthetic", QT, {k, rows}, data.data(), data.size()}, c);
  CHECK(c.rows == rows && c.partials == rows*4);
}

int main(int argc, char** argv) {
  GgufFile model;
  std::string error;
  CHECK(argc == 2 && model.open(argv[1], &error));
  const auto& head = model.require("output.weight");
  CHECK(head.dims[0] == 6656 && head.dims[1] == 202048 && head.type == 23);
  constexpr int codebook[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
  for (int i = 0; i < 16; ++i) same(iq4nl_val_alu(i), float(codebook[i]));
  q8_sweep();
  std::map<int, Counts> counts;
  // All 416 layer projections plus the entire output head, including its short final block.
  for (const auto& [name, t] : model.tensors()) {
    if (t.dims.size() != 2 || !(name.starts_with("blk.") || name == "output.weight")) continue;
    auto& c = counts[t.type];
    switch (t.type) {
#define FORMAT(q) case q: replay<q>(t, c); break
      FORMAT(8); FORMAT(10); FORMAT(11); FORMAT(12); FORMAT(16); FORMAT(17);
      FORMAT(18); FORMAT(19); FORMAT(21); FORMAT(22); FORMAT(23); FORMAT(29); FORMAT(42);
#undef FORMAT
      default: std::fprintf(stderr, "unexpected tensor %s, type %d\n", name.c_str(), t.type); return 1;
    }
  }
  int total = 0;
  for (auto [qt, c] : counts) {
    std::printf("%-9s %3d tensors %9lld rows %11lld weights %9lld split outputs\n",
                ggml_type_info(qt).name, c.tensors, c.rows, c.weights, c.partials);
    total += c.tensors;
  }
  CHECK(total == 417 && counts.size() == 13 && counts.at(8).tensors == 104);
  std::puts("PASS CPU R16 vs raw GGUF, 417 projections, 104 pairs, all lm_head rows, 0 bit differences");
  synthetic<13>();
  synthetic<14>();
  std::puts("PASS synthetic Q5_K and Q6_K, 640 rows each, 0 bit differences");
}
