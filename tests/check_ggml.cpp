// Raw GGUF T=1 and optional T=16 parity checks. Uses the same entry points as weights.cpp and engine.cpp.
// Test only. No model upload or engine session is needed.
#include "common.h"
#include "gguf_reader.h"
#include <windows.h>
#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
using namespace rdna4;
constexpr int rows = 128, taps = 256, probes = taps + 1;

template<class Fn>
Fn symbol(HMODULE dll, const std::string& name) {
  auto p = GetProcAddress(dll, name.c_str());
  if (!p) throw std::runtime_error("GGML export missing: " + name);
  return reinterpret_cast<Fn>(p);
}

struct Fixture {
  GgmlTypeInfo type;
  int k, splits;
  size_t bytes;
  const uint8_t* raw;
  uint32_t qt;
  std::vector<float> expected, dense;

  // Choose columns spanning the whole tensor, one per intra-256 index.
  int col(int j) const { return 256 * ((j * (k / 256)) / taps) + j; }

  Fixture(const GgufTensor& t, HMODULE dll) : type(ggml_type_info(t.type)) {
    if (t.dims.size() != 2 || t.dims[0] < 256 || t.dims[0] > 19968 ||
        t.dims[0] % 256 || t.dims[1] < rows || !type.block_elems)
      throw std::runtime_error("Invalid tensor: " + t.name);
    k = int(t.dims[0]);
    int gx = int((t.dims[1] + 127) / 128);
    splits = gx <= 4 ? std::min(k / 256, 26) : gx <= 64 ? 4 : gx <= 160 ? 2 : 1;
    const size_t stride = ggml_row_bytes(t.type, k);
    bytes = rows * stride;
    raw = t.data + (t.dims[1] / 2 - rows / 2) * stride;
    qt = t.type;
    std::string suffix(type.name);
    for (char& c : suffix) if (c != 'K') c = char(std::tolower(c));
    auto name = symbol<const char* (*)(int)>(dll, "ggml_type_name");
    auto block = symbol<int64_t (*)(int)>(dll, "ggml_blck_size");
    auto size = symbol<size_t (*)(int)>(dll, "ggml_type_size");
    if (!name(t.type) || _stricmp(name(t.type), type.name) ||
        block(t.type) != type.block_elems || size(t.type) != size_t(type.block_bytes))
      throw std::runtime_error("Incompatible GGML ABI for " + suffix);
    auto decode = symbol<void (*)(const void*, float*, int64_t)>(dll, "dequantize_row_" + suffix);
    dense.resize(k);
    uint32_t rng = 0x9070;
    for (float& x : dense) {
      rng = 1664525u * rng + 1013904223u;
      x = (int(rng >> 16) - 32768) / 32768.f;
    }
    expected.resize(rows * probes);
    std::vector<float> w(k);
    for (int r = 0; r < rows; ++r) {
      decode(raw + r * stride, w.data(), k);
      for (int j = 0; j < taps; ++j) expected[j * rows + r] = w[col(j)];
      // Dense FP32 reference mirrors the production split and lane partition.
      float sum = 0;
      for (int s = 0; s < splits; ++s) {
        float h[2]{};
        int lo = 256 * (s * (k / 256) / splits);
        int hi = 256 * ((s + 1) * (k / 256) / splits);
        for (int i = lo; i < hi; ++i) {
          int half = (i >> 3) & 1;
          h[half] = std::fma(w[i], dense[i], h[half]);
        }
        sum += h[0] + h[1];
      }
      expected[taps * rows + r] = sum;
    }
    for (float value : expected)
      if (!std::isfinite(value)) throw std::runtime_error("Nonfinite reference for " + t.name);
  }
};

struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(size_t bytes) { CK_HIP(hipMalloc(&ptr, bytes)); }
  ~Buffer() { (void)hipFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

hipFunction_t lookup(hipModule_t mod, const std::string& key) {
  hipFunction_t fn{};
  CK_HIP(hipModuleGetFunction(&fn, mod, key.c_str()));
  return fn;
}

void launch(hipFunction_t fn, int gx, int gy, void** args, int threads = 256) {
  CK_HIP(hipModuleLaunchKernel(fn, gx, gy, 1, threads, 1, 1, 0, nullptr, args, nullptr));
}

void pack(hipModule_t mod, uint32_t qt, const uint8_t* data, int n, int k, Buffer& packed) {
  size_t bytes = ggml_row_bytes(qt, k) * n;
  int nsb = k / 256, n16 = int(bytes / (2 * n * nsb));
  Buffer raw(bytes + 16);
  CK_HIP(hipMemcpy(raw.ptr, data, bytes, hipMemcpyHostToDevice));
  void* pack_args[] = {&raw.ptr, &packed.ptr, &n, &nsb, &n16};
  bool lanes = qt == GGML_TYPE_Q3_K || qt == GGML_TYPE_Q2_K ||
               qt == GGML_TYPE_IQ3_S || qt == GGML_TYPE_IQ3_XXS ||
               qt == GGML_TYPE_IQ2_S || qt == GGML_TYPE_Q8_0;
  if (lanes) {
    auto fn = lookup(mod, std::string("repack_ggml_r16_") + ggml_type_info(qt).name);
    launch(fn, (n / 16 * nsb + 3) / 4, 1, pack_args);
  } else {
    launch(lookup(mod, "repack_ggml_r16"), (n * nsb * n16 + 255) / 256, 1, pack_args);
  }
}

std::vector<float> run(hipModule_t mod, const Fixture& f, int threads) {
  int n = rows, k = f.k, splits = f.splits;
  Buffer packed(f.bytes + 16);
  pack(mod, f.qt, f.raw, n, k, packed);
  auto gemv = lookup(mod, std::string("ggml_gemv_sk_") + f.type.name);
  auto reduce = lookup(mod, "sum_partials");
  // Four pairs of rows contain one unit each. Offset the pointer in multiples
  // of four floats to sample any column while preserving float4 alignment.
  std::vector<float> x(9 * k);
  for (int j = 0; j < 4; ++j) x[(2 * j + 1) * k + j] = 1.f;
  std::copy(f.dense.begin(), f.dense.end(), x.begin() + 8 * k);
  std::vector<float> y(rows * probes);
  Buffer inputs(x.size() * sizeof(float)), outputs(y.size() * sizeof(float));
  Buffer parts(splits * rows * sizeof(float));
  CK_HIP(hipMemcpy(inputs.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  CK_HIP(hipMemset(outputs.ptr, 0xff, y.size() * sizeof(float)));
  for (int j = 0; j < probes; ++j) {
    int col = j < taps ? f.col(j) : 0;
    int off = j < taps ? (2 * (col & 3) + 1) * k - (col & ~3) : 8 * k;
    float* in = static_cast<float*>(inputs.ptr) + off;
    float* out = static_cast<float*>(outputs.ptr) + j * rows;
    void* dst = splits == 1 ? out : parts.ptr;
    void* args[] = {&in, &packed.ptr, &dst, &n, &k, &splits};
    launch(gemv, rows / (threads / 2), splits, args, threads);
    if (splits > 1) {
      void* red_args[] = {&parts.ptr, &out, &n, &splits};
      launch(reduce, 1, 1, red_args);
    }
  }
  CK_HIP(hipMemcpy(y.data(), outputs.ptr, y.size() * sizeof(float), hipMemcpyDeviceToHost));
  return y;
}

// Compare before the split reduction, so cancellation cannot hide a bad row.
// Use both real projection pairs in every layer of the original Glimmer GGUF.
void check_pairs(hipModule_t mod, hipModule_t ref, const GgufFile& file) {
  constexpr int wide = Q_DIM * 4, count = wide + KV_DIM * 26;
  constexpr size_t bytes = count * sizeof(float);
  Buffer input(H * sizeof(float)), expected(bytes), actual(bytes);
  std::vector<float> x(H), before(count), after(count);
  uint32_t rng = 0x9070;
  auto test = [&](const GgufTensor& w, const GgufTensor& kv) {
    if (w.dims != std::vector<int64_t>{H, Q_DIM} || kv.dims != std::vector<int64_t>{H, KV_DIM} ||
        kv.type != GGML_TYPE_Q8_0 || !ggml_type_info(w.type).block_elems)
      throw std::runtime_error("Unexpected projection pair: " + w.name + ", " + kv.name);
    Buffer a(w.nbytes + 16), b(kv.nbytes + 16);
    pack(mod, w.type, w.data, Q_DIM, H, a);
    pack(mod, kv.type, kv.data, KV_DIM, H, b);
    for (float& v : x) {
      rng = 1664525u * rng + 1013904223u;
      v = (int(rng >> 16) - 32768) / 32768.f;
    }
    CK_HIP(hipMemcpy(input.ptr, x.data(), H * sizeof(float), hipMemcpyHostToDevice));
    CK_HIP(hipMemset(expected.ptr, 0xff, bytes));
    CK_HIP(hipMemset(actual.ptr, 0xff, bytes));
    auto single = [&](uint32_t qt, Buffer& weight, int n, int splits, int offset) {
      int k = H;
      auto* dst = static_cast<float*>(expected.ptr) + offset;
      void* args[] = {&input.ptr, &weight.ptr, &dst, &n, &k, &splits};
      auto fn = lookup(ref ? ref : mod, std::string("ggml_gemv_sk_") + ggml_type_info(qt).name);
      launch(fn, n / 128, splits, args);
    };
    single(w.type, a, Q_DIM, 4, 0);
    single(kv.type, b, KV_DIM, 26, wide);
    auto* dst8 = static_cast<float*>(actual.ptr) + wide;
    void* args[] = {&input.ptr, &a.ptr, &b.ptr, &actual.ptr, &dst8};
    launch(lookup(mod, std::string("raw_pair_") + ggml_type_info(w.type).name), count / 128, 1, args);
    CK_HIP(hipMemcpy(before.data(), expected.ptr, bytes, hipMemcpyDeviceToHost));
    CK_HIP(hipMemcpy(after.data(), actual.ptr, bytes, hipMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
      if (!std::isfinite(before[i]) || std::bit_cast<uint32_t>(before[i]) != std::bit_cast<uint32_t>(after[i]))
        throw std::runtime_error("Bad partial in " + (i < wide ? w.name : kv.name) +
                                 " at " + std::to_string(i < wide ? i : i - wide));
  };
  for (int i = 0; i < LAYERS; ++i) {
    auto p = "blk." + std::to_string(i) + ".attn_";
    test(file.require(p + "q.weight"), file.require(p + "k.weight"));
    test(file.require(p + "gate.weight"), file.require(p + "v.weight"));
  }
  std::printf("[RAW PAIR] %d projection pairs matched %d FP32 partials bitwise\n",
              2 * LAYERS, 2 * LAYERS * count);
}

// Check both the attention inputs and the actual bytes left for future tokens.
// A token may still win argmax when a fused RoPE product changes rounding.
void check_attention_inputs(hipModule_t mod, hipModule_t ref) {
  if (!ref) ref = mod;
  constexpr int positions[] = {0, 1, 255, 256, 2047, 2048, 2303, 2304, 16383, 16384, 40959, 79999};
  constexpr size_t kv_bytes = WINP * KV_DIM * sizeof(uint16_t);  // also fits two Q8 pages
  constexpr size_t scale_bytes = 2 * PAGE_TOKENS * KVH * sizeof(uint16_t);
  constexpr size_t bytes = 2 * (Q_DIM * sizeof(float) + kv_bytes + scale_bytes);
  std::vector<uint8_t> expected(bytes), actual(bytes);
  std::vector<float> splits(2 * (4 * Q_DIM + 26 * KV_DIM));
  Buffer part(splits.size() * sizeof(float)), out(bytes), sums(2 * KV_DIM * sizeof(float));
  constexpr int pages = positions[std::size(positions) - 1] / PAGE_TOKENS + 1;
  Buffer pos(sizeof(int)), freq(HD / 2 * sizeof(float)), table(pages * sizeof(int));
  float angles[HD / 2];
  for (int i = 0; i < HD / 2; ++i) angles[i] = float(std::pow(double(ROPE_THETA), -double(2 * i) / HD));
  CK_HIP(hipMemcpy(freq.ptr, angles, sizeof(angles), hipMemcpyHostToDevice));
  auto* pq = static_cast<float*>(part.ptr);
  auto* pk = pq + 4 * Q_DIM;
  auto* pv = pk + 26 * KV_DIM;
  auto* pg = pv + 26 * KV_DIM;
  auto* k = static_cast<float*>(sums.ptr);
  auto* v = k + KV_DIM;
  auto* q = static_cast<float*>(out.ptr);
  auto* gate = q + Q_DIM;
  auto* keys = reinterpret_cast<uint8_t*>(gate + Q_DIM);
  auto* values = keys + kv_bytes;
  auto* ks = values + kv_bytes;
  auto* vs = ks + scale_bytes;
  float qs = Q_SCALE;
  int win = WINP, mode = 2;
  uint32_t rng = 0x1201;
  for (int p : positions) {
    for (float& x : splits) {
      rng = 1664525u * rng + 1013904223u;
      x = (int(rng >> 16) - 32768) / 32768.f;
    }
    int page = 1 - ((p / PAGE_TOKENS) & 1);
    CK_HIP(hipMemcpy(static_cast<int*>(table.ptr) + p / PAGE_TOKENS, &page, sizeof(page), hipMemcpyHostToDevice));
    CK_HIP(hipMemcpy(pos.ptr, &p, sizeof(p), hipMemcpyHostToDevice));
    CK_HIP(hipMemcpy(part.ptr, splits.data(), splits.size() * sizeof(float), hipMemcpyHostToDevice));
    for (bool full : {false, true}) {
      CK_HIP(hipMemset(out.ptr, 0x55, bytes));
      void* sum[] = {&pq, &pk, &pv, &pg, &q, &k, &v, &gate};
      launch(lookup(ref, "ggml_sum_qkvg"), (KV_DIM + Q_DIM / 4) / 64, 2, sum, 64);
      void* paged[] = {&q, &k, &v, &keys, &values, &ks, &vs, &table.ptr, &pos.ptr, &qs};
      void* ring[] = {&q, &k, &v, &keys, &values, &table.ptr, &freq.ptr, &pos.ptr, &win, &mode, &qs};
      launch(lookup(ref, full ? "qk_norm_rope_kv_write_q8" : "qk_norm_rope_kv_write"),
             HEADS + KVH, 1, full ? paged : ring, HD);
      CK_HIP(hipMemcpy(expected.data(), out.ptr, bytes, hipMemcpyDeviceToHost));
      CK_HIP(hipMemset(out.ptr, 0x55, bytes));
      void* a[] = {&pq, &q, &gate, &keys, &values, &ks, &vs, &table.ptr, &pos.ptr, &qs};
      void* b[] = {&pq, &q, &gate, &keys, &values, &freq.ptr, &pos.ptr, &qs};
      const char* name = full ? "raw_input_full" : "raw_input_slide";
      launch(lookup(mod, name), HEADS + KVH + Q_DIM / (4 * HD), 1, full ? a : b, HD);
      CK_HIP(hipMemcpy(actual.data(), out.ptr, bytes, hipMemcpyDeviceToHost));
      if (actual != expected)
        throw std::runtime_error(std::string(name) + " output mismatch at position " + std::to_string(p));
    }
  }
  std::printf("[RAW INPUT] Q, gate, KV and scales matched bitwise at %zu positions, sliding and full\n",
              std::size(positions));
}

void check_pick(hipModule_t mod, hipModule_t ref) {
  auto original = lookup(ref ? ref : mod, "draft_argmax");
  auto first = lookup(mod, "raw_pick_blocks");
  auto last = lookup(mod, "raw_pick_final");
  int n = VOCAB, blocks = (n + 1023) / 1024;
  const size_t bytes = n * sizeof(float);
  Buffer logits(bytes), parts(8 * blocks), ids(2 * sizeof(int)), values(2 * sizeof(float));
  int* out_id = static_cast<int*>(ids.ptr) + 1;
  float* out_value = static_cast<float*>(values.ptr) + 1;
  void* old_args[] = {&logits.ptr, &ids.ptr, &values.ptr, &n};
  void* a[] = {&logits.ptr, &parts.ptr, &n};
  void* b[] = {&parts.ptr, &out_id, &out_value, &blocks};
  std::vector<float> input(n), after(n);
  int count = 0;
  auto test = [&](const char* name, float fill, std::initializer_list<std::pair<int,float>> edits) {
    std::fill(input.begin(), input.end(), fill);
    for (auto [i, v] : edits) input.at(i) = v;
    int winner = -1;
    float best = -INFINITY;
    for (int i = 0; i < n; ++i)
      if (input[i] > best) { best = input[i]; winner = i; }
    CK_HIP(hipMemcpy(logits.ptr, input.data(), bytes, hipMemcpyHostToDevice));
    CK_HIP(hipMemset(ids.ptr, 0x55, 2 * sizeof(int)));
    CK_HIP(hipMemset(values.ptr, 0x55, 2 * sizeof(float)));
    launch(original, 1, 1, old_args);
    launch(first, blocks, 1, a);
    launch(last, 1, 1, b);
    int id[2];
    float value[2];
    CK_HIP(hipMemcpy(id, ids.ptr, sizeof(id), hipMemcpyDeviceToHost));
    CK_HIP(hipMemcpy(value, values.ptr, sizeof(value), hipMemcpyDeviceToHost));
    CK_HIP(hipMemcpy(after.data(), logits.ptr, bytes, hipMemcpyDeviceToHost));
    if (std::memcmp(after.data(), input.data(), bytes) != 0)
      throw std::runtime_error(std::string("Modified logits: ") + name);
    for (int i = 0; i < 2; ++i)
      if (id[i] != winner || std::bit_cast<uint32_t>(value[i]) != std::bit_cast<uint32_t>(best))
        throw std::runtime_error(std::string(i ? "Candidate" : "Reference") + " argmax mismatch: " + name);
    ++count;
  };
  test("all equal", -2.f, {});
  test("last logit", -INFINITY, {{n-1, 1.f}});
  test("within vector", -4.f, {{3, 8.f}, {1, 8.f}});
  test("adjacent waves", -4.f, {{127, 8.f}, {128, 8.f}});
  test("adjacent blocks", -4.f, {{1023, 9.f}, {1024, 9.f}});
  test("last block", -4.f, {{n-1, 5.f}, {n-320, 5.f}, {65535, 5.f}});
  test("negative zero", -1.f, {{255, -0.f}, {256, 0.f}});
  test("positive zero", -1.f, {{1023, 0.f}, {n-1, -0.f}});
  test("NaNs and a finite value", NAN, {{n-2, -1.f}});
  test("positive infinities", NAN, {{32767, INFINITY}, {n-1, INFINITY}});
  test("all NaNs", NAN, {});
  test("no valid winner", -INFINITY, {{0, NAN}, {n-1, NAN}});
  std::printf("[ARGMAX] %d cases passed at %d logits, exact IDs and score bits, inputs unchanged\n", count, n);
}

// Phase 4 only. Compare the real WMMA partials before sum_partials, including
// the guarded IQ4_XS reference, a four-wave tail and the paired K/V producer.
void check_verify16(hipModule_t mod, hipModule_t ref, const GgufFile& file,
                    const std::map<int, const GgufTensor*>& formats) {
  constexpr int t = 16;
  auto input = [](int k, Buffer& x) {
    std::vector<_Float16> host(t*k);
    uint32_t seed = 0x1201;
    for (auto& v : host) {
      seed = seed * 1664525u + 1013904223u;
      v = (_Float16)((int(seed >> 16)-32768)/32768.f);
    }
    CK_HIP(hipMemcpy(x.ptr, host.data(), host.size()*sizeof(_Float16), hipMemcpyHostToDevice));
  };
  size_t compared = 0;
  auto compare = [&](const std::string& name, Buffer& a, Buffer& b, size_t count) {
    std::vector<float> left(count), right(count);
    CK_HIP(hipMemcpy(left.data(), a.ptr, count*4, hipMemcpyDeviceToHost));
    CK_HIP(hipMemcpy(right.data(), b.ptr, count*4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(left[i]) || std::bit_cast<uint32_t>(left[i]) != std::bit_cast<uint32_t>(right[i]))
        throw std::runtime_error("T=16 partial mismatch in " + name + " at " + std::to_string(i));
    }
    compared += count;
  };
  auto single = [&](hipModule_t module, bool paired_iq4, uint32_t qt, int n, int k, int splits,
                    Buffer& x, Buffer& w, void* dst) {
    const bool tail = n % 128 && !(paired_iq4 && qt == GGML_TYPE_IQ4_XS);
    int tokens = t;
    auto fn = lookup(module, std::string(tail ? "ggml_gemm_v16_sk_" : "ggml_gemm_v16_full_") +
                            ggml_type_info(qt).name);
    void* args[] = {&x.ptr, &w.ptr, &dst, &tokens, &n, &k, &splits};
    CK_HIP(hipModuleLaunchKernel(fn, (n+127)/128, 1, splits, 256, 1, 1, 0, nullptr, args, nullptr));
  };
  for (auto [qt, tensor] : formats) {
    if (qt == GGML_TYPE_Q8_0) continue;  // all K/V rows below
    const int n = qt == GGML_TYPE_IQ4_XS ? 192 : 256, k = int(tensor->dims[0]);
    if (tensor->dims[1] < n || k % 256) throw std::runtime_error("Bad T=16 shape");
    size_t stride = ggml_row_bytes(qt, k);
    Buffer x(t*k*2), w(n*stride+16);
    input(k, x);
    pack(mod, qt, tensor->data + tensor->nbytes - n*stride, n, k, w);
    for (int splits : {1,2,4}) {
      int count = t*n*splits;
      Buffer a(count*4), b(count*4 + 256);
      CK_HIP(hipMemset(a.ptr, 0xff, count*4));
      CK_HIP(hipMemset(b.ptr, 0xff, count*4 + 256));
      single(ref, false, qt, n, k, splits, x, w, a.ptr);
      single(mod, true, qt, n, k, splits, x, w, b.ptr);
      compare(tensor->name, a, b, count);
      unsigned char guard[256];
      CK_HIP(hipMemcpy(guard, static_cast<unsigned char*>(b.ptr)+4*count, sizeof guard, hipMemcpyDeviceToHost));
      for (auto value : guard) if (value != 0xff) throw std::runtime_error("T=16 tail overwrite");
    }
  }
  constexpr int count = 26*t*KV_DIM;
  Buffer x(t*H*2), a(2*count*4), b(2*count*4);
  input(H, x);
  for (int layer = 0; layer < LAYERS; ++layer) {
    std::string p = "blk." + std::to_string(layer) + ".attn_";
    const auto& k = file.require(p+"k.weight");
    const auto& v = file.require(p+"v.weight");
    if (k.type != GGML_TYPE_Q8_0 || v.type != k.type ||
        k.dims != std::vector<int64_t>{H,KV_DIM} || v.dims != k.dims)
      throw std::runtime_error("Bad T=16 K/V shape");
    Buffer wk(k.nbytes+16), wv(v.nbytes+16);
    pack(mod, k.type, k.data, KV_DIM, H, wk);
    pack(mod, v.type, v.data, KV_DIM, H, wv);
    CK_HIP(hipMemset(a.ptr, 0xff, 2*count*4));
    CK_HIP(hipMemset(b.ptr, 0xff, 2*count*4));
    single(ref, false, k.type, KV_DIM, H, 26, x, wk, a.ptr);
    single(ref, false, v.type, KV_DIM, H, 26, x, wv, static_cast<float*>(a.ptr)+count);
    auto* outv = static_cast<float*>(b.ptr)+count;
    void* args[] = {&x.ptr, &wk.ptr, &wv.ptr, &b.ptr, &outv};
    CK_HIP(hipModuleLaunchKernel(lookup(mod, "ver16_kv_q8_0"), 4, 1, 26, 256, 1, 1, 0, nullptr, args, nullptr));
    compare(p+"kv", a, b, 2*count);
  }
  std::printf("[VERIFY16] %zu formats, %d K/V pairs, %zu FP32 partials matched bitwise\n",
              formats.size(), LAYERS, compared);
}

int check(int argc, char** argv) {
  std::string model, hsaco, reference, dll_path;
  bool cpu = false, optimized = false, verify16 = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--verify16") { verify16 = true; continue; }
    if (arg == "--cpu-only") { cpu = true; continue; }
    if (arg == "--optimized") { optimized = true; continue; }
    if (++i == argc) throw std::runtime_error("Missing argument for " + arg);
    if (arg == "--model") model = argv[i];
    else if (arg == "--hsaco") hsaco = argv[i];
    else if (arg == "--reference-hsaco") reference = argv[i];
    else if (arg == "--dll") dll_path = argv[i];
    else throw std::runtime_error("Unknown argument: " + arg);
  }
  if (verify16 && (cpu || reference.empty()))
    throw std::runtime_error("--verify16 requires a GPU run with --reference-hsaco from the original 256-thread build");
  if (model.empty() || dll_path.empty() || (!cpu && hsaco.empty()))
    throw std::runtime_error("Usage: --model FILE --dll GGML_BASE_DLL (--cpu-only | --hsaco FILE [--reference-hsaco FILE]) [--optimized] [--verify16]");
  HMODULE dll = LoadLibraryExW(std::filesystem::absolute(dll_path).c_str(), nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!dll) throw std::runtime_error("Cannot load GGML DLL: " + std::to_string(GetLastError()));
  GgufFile gguf;
  std::string error;
  if (!gguf.open(model, &error)) throw std::runtime_error(error);
  std::map<int, const GgufTensor*> tensors, half_groups;
  for (const auto& [name,t] : gguf.tensors()) {
    if (t.dims.size() != 2 || t.type == GGML_TYPE_BF16 || t.type <= GGML_TYPE_F16) continue;
    const auto*& choice = tensors[t.type];
    if (!choice || t.name == "output.weight" ||
        (choice->name != "output.weight" && t.name < choice->name)) choice = &t;
    if (optimized && (t.dims[1] == H || t.dims[1] == INTER)) {
      auto& small = half_groups[t.type];
      if (!small || t.name < small->name) small = &t;
    }
  }
  if (tensors.size() != 13) throw std::runtime_error("Expected all 13 Glimmer formats");
  if (optimized && half_groups.size() != 12)
    throw std::runtime_error("Expected 12 Glimmer formats on the 128-thread projections");
  hipModule_t mod{}, ref{};
  if (!cpu) {
    CK_HIP(hipInit(0));
    CK_HIP(hipSetDevice(0));
    CK_HIP(hipModuleLoad(&mod, hsaco.c_str()));
    if (!reference.empty()) CK_HIP(hipModuleLoad(&ref, reference.c_str()));
  }
  auto test = [&](const GgufTensor* t, int threads) {
    Fixture f(*t, dll);
    std::printf("%-8s %-28s K=%5d S=%2d threads=%d ", f.type.name, t->name.c_str(), f.k, f.splits, threads);
    if (cpu) { std::puts("CPU fixture OK"); return true; }
    auto y = run(mod, f, threads);
    auto baseline = ref ? run(ref, f, 256) : std::vector<float>{};
    float peak[2]{};
    int diffs = 0;
    for (int i = 0; i < probes * rows; ++i) {
      if (!std::isfinite(y[i])) throw std::runtime_error("Nonfinite output for " + t->name);
      auto& p = peak[i >= taps * rows];
      p = std::max(p, std::abs(f.expected[i] - y[i]));
      if (ref && std::bit_cast<uint32_t>(y[i]) != std::bit_cast<uint32_t>(baseline[i])) ++diffs;
    }
    // The dense reference uses the same FP32 FMA and reduction order.
    bool ok = peak[0] == 0.f && peak[1] == 0.f && diffs == 0;
    std::printf("max_abs_onehot=%.9g dense=%.9g", peak[0], peak[1]);
    if (ref) std::printf(" ref_bit_mismatches=%d", diffs);
    std::puts(ok ? " PASS" : " FAIL");
    return ok;
  };
  int passed = 0, half_passed = 0;
  for (const auto& [_, t] : tensors) passed += test(t, 256);
  for (const auto& [_, t] : half_groups) half_passed += test(t, 128);
  std::printf("[%s] %d/13 formats at 256 threads, %d/%zu at 128, %d one-hot columns + 1 dense vector, %d sampled rows\n",
              cpu ? "CPU FIXTURES ONLY" : "GGML RAW GEMV", passed, half_passed, half_groups.size(), taps, rows);
  if (optimized && !cpu) {
    check_attention_inputs(mod, ref);
    check_pairs(mod, ref, gguf);
    check_pick(mod, ref);
  }
  if (verify16) check_verify16(mod, ref, gguf, tensors);
  if (ref) CK_HIP(hipModuleUnload(ref));
  if (mod) CK_HIP(hipModuleUnload(mod));
  FreeLibrary(dll);
  return passed == 13 && half_passed == half_groups.size() ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
  try { return check(argc, argv); }
  catch (const std::exception& ex) {
    std::fprintf(stderr, "[ERROR] %s\n", ex.what());
    return 2;
  }
}
