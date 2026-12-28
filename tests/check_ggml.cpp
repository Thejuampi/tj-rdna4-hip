// Raw GGUF T=1 parity check. Uses the same entry points as weights.cpp and engine.cpp.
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
  bool lanes;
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
    lanes = t.type == GGML_TYPE_Q3_K || t.type == GGML_TYPE_Q2_K ||
            t.type == GGML_TYPE_IQ3_S || t.type == GGML_TYPE_IQ3_XXS ||
            t.type == GGML_TYPE_IQ2_S || t.type == GGML_TYPE_Q8_0;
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

std::vector<float> run(hipModule_t mod, const Fixture& f, int threads) {
  int n = rows, k = f.k, nsb = k / 256, splits = f.splits;
  int n16 = int(f.bytes / (2 * n * nsb));
  Buffer raw(f.bytes + 16), packed(f.bytes + 16);
  CK_HIP(hipMemcpy(raw.ptr, f.raw, f.bytes, hipMemcpyHostToDevice));
  void* pack_args[] = {&raw.ptr, &packed.ptr, &n, &nsb, &n16};
  if (f.lanes) {
    launch(lookup(mod, std::string("repack_ggml_r16_") + f.type.name), (n / 16 * nsb + 3) / 4, 1, pack_args);
  } else {
    launch(lookup(mod, "repack_ggml_r16"), (n * nsb * n16 + 255) / 256, 1, pack_args);
  }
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

int check(int argc, char** argv) {
  std::string model, hsaco, reference, dll_path;
  bool cpu = false, optimized = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--cpu-only") { cpu = true; continue; }
    if (arg == "--optimized") { optimized = true; continue; }
    if (++i == argc) throw std::runtime_error("Missing argument for " + arg);
    if (arg == "--model") model = argv[i];
    else if (arg == "--hsaco") hsaco = argv[i];
    else if (arg == "--reference-hsaco") reference = argv[i];
    else if (arg == "--dll") dll_path = argv[i];
    else throw std::runtime_error("Unknown argument: " + arg);
  }
  if (model.empty() || dll_path.empty() || (!cpu && hsaco.empty()))
    throw std::runtime_error("Usage: --model FILE --dll GGML_BASE_DLL (--cpu-only | --hsaco FILE [--reference-hsaco FILE]) [--optimized]");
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
  if (optimized && !cpu) check_pick(mod, ref);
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
