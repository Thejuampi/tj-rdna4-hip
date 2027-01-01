// Host arithmetic only. test_epilogues.py extracts the current kernel bodies.
// Each pass completes one producer phase. Only the last pass is compared.
// This does not simulate wave scheduling, device math libraries or WMMA.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Floats = std::vector<float>;
using half = _Float16;
constexpr int H_DIM = 6656, N = 16 * H_DIM, Q_DIM = 4096;
struct float4 { float x, y, z, w; };
namespace r3 {
struct half4 { half x, y, z, w; };
float keep_f32(float x) { return x; }
}
struct Dim { int x = 0, y = 0; };
Dim blockIdx, threadIdx, gridDim;

float tree(float* a, int n) {
  for (int s = n / 2; s; s /= 2)
    for (int j = 0; j < s; ++j) a[j] += a[j+s];
  return a[0];
}

float wave32_sum_xor(float x) {
  static float lanes[32]{};
  lanes[threadIdx.x & 31] = x;
  float v[32];
  std::copy_n(lanes, 32, v);
  return tree(v, 32); // lane zero is broadcast to the entire wave
}

float rsqrtf(float v) { return 1.f / sqrtf(v); }
namespace lc { void lds_barrier() {} }
namespace raw_norm {
float lanes[2][256]{}, ready[2]{};
int reduction = 0;
float sum(float v, float*) {
  int r = reduction++ % 2;
  lanes[r][threadIdx.x] = v;
  return ready[r];
}
}

#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __launch_bounds__(...)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_readfirstlane(x) (x)
#include "epilogues.inc"

namespace {
std::mt19937 rng(7331);
Floats samples(int n) {
  Floats v(n);
  for (float& x : v) x = std::ldexp(float(int(rng() % 65536) - 32768), int(rng() % 12) - 21);
  return v;
}

long long checks = 0;
template<class T> void same(T a, T b) {
  if (std::memcmp(&a, &b, sizeof a))
    throw std::runtime_error("bit mismatch at comparison " + std::to_string(checks));
  ++checks;
}

Floats reduce(const Floats& input, int splits) {
  int n = int(input.size()) / splits;
  Floats x(input.begin(), input.begin() + n);
  for (int s = 1; s < splits; ++s)
    for (int i = 0; i < n; ++i) x[i] += input[s*n+i];
  return x;
}

void convolution_and_silu() {
  Floats p = samples(8*N), x = reduce(p, 8), b = samples(4*H_DIM);
  Floats d = samples(16*1664), r = samples(N), out = r;
  for (blockIdx.y = 0; blockIdx.y < 4; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < H_DIM/256; ++blockIdx.x)
      for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
        draft_sum_conv_add(p.data(), d.data(), b.data(), out.data());
  for (int i = 0; i < N; ++i) {
    int col = i % H_DIM, t = i / H_DIM, idx = t*1664 + 832 + col/16;
    float tap = t ? x[i-H_DIM] * (b[3*H_DIM+col] + d[idx+416]) : 0.f;
    same(out[i], r[i] + std::fma(x[i], b[2*H_DIM+col] + d[idx], tap));
  }
  constexpr int n = 16*19968;
  Floats f = samples(4*n);
  for (int i = 0; i < n; ++i) {
    float g = f[i]+f[i+n], u = f[i+2*n]+f[i+3*n];
    same(half(r6::sum_silu<n>(&f[i])), half((g / (1.f+expf(-g))) * u));
  }
}

void ring(int t, int heads, int splits) {
  int pos = 2303, n = t*heads*128;
  Floats p = samples(splits*n), x = reduce(p, splits), w = samples(128), invf = samples(64), q(n);
  std::vector<half> keys(2304*1024, half(-19)), values = keys;
  gridDim.x = t*heads;
  for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x) {
    // Populate squares, then normalized rows, then consume both RoPE halves.
    for (int pass = 0; pass < 3; ++pass)
      for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
        draft_sum_rope(p.data(), w.data(), invf.data(), q.data(), heads == 8 ? keys.data() : nullptr,
                       &pos, heads, splits);
    int off = blockIdx.x*128;
    float ss[128], v[128];
    for (int i = 0; i < 128; ++i) ss[i] = x[off+i]*x[off+i];
    float inv = 1.f / sqrtf(tree(ss, 128) / 128.f + 1e-5f);
    for (int i = 0; i < 128; ++i) v[i] = x[off+i] * inv * w[i];
    for (int i = 0; i < 128; ++i) {
      int pn = pos + blockIdx.x / heads;
      float a = pn * invf[i&63], tap = v[i^64] * sinf(a);
      float y = i >= 64 ? v[i]*cosf(a) + tap : v[i]*cosf(a) - tap;
      if (heads == 8) same(keys[(pn%2304)*1024 + (off+i)%1024], half(y));
      else same(q[off+i], y);
    }
  }
  if (heads != 8) return;
  gridDim.x = t*4;
  for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
      draft_sum_store(p.data(), values.data(), &pos, splits);
  for (int i = 0; i < n; ++i) same(values[((pos+i/1024)%2304)*1024 + i%1024], half(x[i]));
  // The row on either side of a partial commit must remain intact.
  for (int c = 0; c < 1024; ++c) for (int i : {(pos+2303)%2304, (pos+t)%2304}) {
    same(values[i*1024+c], half(-19));
    same(keys[i*1024+c], half(-19));
  }
}

float reduce256(float* a) {
  float waves[8];
  for (int i = 0; i < 8; ++i) waves[i] = tree(a + 32*i, 32);
  return tree(waves, 8);
}
float norm(const float* p, float eps) {
  float ss[256]{};
  for (int i = 0; i < H_DIM; i += 4) {
    float xy = std::fma(p[i], p[i], p[i+1]*p[i+1]);
    ss[(i/4)%256] += std::fma(p[i+3], p[i+3], std::fma(p[i+2], p[i+2], xy));
  }
  return rsqrtf(reduce256(ss) / float(H_DIM) + eps);
}

void proposal_epilogues(int pos) {
  constexpr int nq = 16*4096, nk = 16*1024;
  auto p = samples(8*nq + 52*nk), qw = samples(128), kw = samples(128), invf = samples(64);
  Floats q(nq), ref(nq);
  std::vector<half> k(2304*1024, half(-19)), v = k, kref = k, vref = k;
  // Previous three independent consumers, including untouched ring slots.
  for (int heads : {32, 8}) {
    gridDim.x = heads*16;
    for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
      for (int pass = 0; pass < 3; ++pass)
        for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
          draft_sum_rope(p.data() + (heads == 32 ? 0 : 8*nq), heads == 32 ? qw.data() : kw.data(),
                         invf.data(), ref.data(), heads == 32 ? nullptr : kref.data(),
                         &pos, heads, heads == 32 ? 8 : 26);
  }
  gridDim.x = nk/256;
  for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x)
      draft_sum_store(p.data()+8*nq+26*nk, vref.data(), &pos, 26);
  for (blockIdx.y = 0; blockIdx.y < 16; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < 48; ++blockIdx.x)
      for (int pass = 0; pass < 3; ++pass)
        for (threadIdx.x = 0; threadIdx.x < 128; ++threadIdx.x)
          draft_qkv_finish(p.data(), qw.data(), kw.data(), invf.data(), q.data(), k.data(), v.data(), &pos);
  for (int i = 0; i < nq; ++i) same(q[i], ref[i]);
  for (size_t i = 0; i < k.size(); ++i) { same(k[i], kref[i]); same(v[i], vref[i]); }

  auto x = samples(N), w = samples(H_DIM);
  std::vector<half> out(N, half(-19));
  for (blockIdx.x = 0; blockIdx.x < 15; ++blockIdx.x) {
    int off = (blockIdx.x+1)*H_DIM;
    float inv = norm(&x[off], 1e-5f);
    for (int pass = 0; pass < 2; ++pass) {
      for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
        raw_norm::reduction = 0;
        draft_head_rms(reinterpret_cast<float4*>(x.data()), reinterpret_cast<float4*>(w.data()),
                       reinterpret_cast<r3::half4*>(out.data()), 1e-5f);
      }
      if (!pass) raw_norm::ready[0] = reduce256(raw_norm::lanes[0]);
    }
    for (int i = 0; i < H_DIM; ++i) same(out[off+i], half(x[off+i] * inv * w[i]));
  }
  for (int i = 0; i < H_DIM; ++i) same(out[i], half(-19));
  std::printf("PASS proposal QKV, full KV rings and head RMS pos=%d\n", pos);
}

template<int T, int S> void post() {
  Floats p = samples(T*H_DIM*S), weights = samples(H_DIM), pre = samples(H_DIM);
  Floats x = samples(T*H_DIM), expected = x, y = reduce(p, S), work = x;
  Floats fp(T*H_DIM);
  std::vector<half> hp(T*H_DIM);
  for (blockIdx.x = 0; blockIdx.x < T; ++blockIdx.x) {
    int off = blockIdx.x*H_DIM;
    float inv = norm(&y[off], 1e-8f);
    for (int i = 0; i < H_DIM; ++i)
      expected[off+i] = std::fma(y[off+i] * inv, 1.f + weights[i], x[off+i]);
    float scale = norm(&expected[off], 1e-5f);
    for (int pass = 0; pass < 3; ++pass) {
      std::copy_n(&x[off], H_DIM, &work[off]);
      for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
        if constexpr (T == 16)
          raw_norm::finish<T,S>(work.data(), p.data(), weights.data(), pre.data(),
                                reinterpret_cast<r3::half4*>(hp.data()));
        else
          raw_norm::finish<T,S>(work.data(), p.data(), weights.data(), pre.data(),
                                reinterpret_cast<float4*>(fp.data()));
      }
      if (pass < 2) raw_norm::ready[pass] = reduce256(raw_norm::lanes[pass]);
    }
    for (int i = 0; i < H_DIM; ++i) {
      same(work[off+i], expected[off+i]);
      float z = expected[off+i] * scale * (1.f + pre[i]);
      if constexpr (T == 16) same(hp[off+i], half(z));
      else same(fp[off+i], z);
    }
  }
}
} // namespace

int main() {
  try {
    for (int i = 0; i < 4; ++i) {
      convolution_and_silu();
      post<16,4>();
      post<16,1>();
      post<1,1>();
    }
    std::printf("PASS %lld convolution, SiLU, post-delta and split4 results\n", checks);
    ring(16, 32, 8);
    for (int i = 1; i <= 16; ++i) ring(i, 8, 26);
    for (int i : {17,63,127,240,255,256}) ring(i, 8, 4);
    for (int p : {0,2048,2303,16384,81920}) proposal_epilogues(p);
    std::printf("PASS %lld total bit comparisons, CPU arithmetic only\n", checks);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
