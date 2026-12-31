// Grid ownership and arithmetic tests for the non-GEMM verify16 changes.
template<int rows> void test_picks() {
  using raw_pick::Pick;
  constexpr int n = 202048, groups = (n+1023)/1024;
  unsigned seed = 0x6c6d;
  std::vector<float> x(rows*n);
  for (float& f : x) f = -1.f - (attention_cpu::random_word(seed) % 100000) / 1024.f;
  for (int i = 0; i < n; ++i) { x[i] = -INFINITY; x[n+i] = NAN; }
  x[2*n+3] = -0.f; x[2*n+4] = +0.f;
  x[3*n+1023] = x[3*n+1024] = INFINITY;
  x[4*n+127] = x[4*n+128] = 5.f;
  x[5*n+256] = 0.f; x[5*n+255] = -0.f;
  x[6*n] = NAN; x[7*n-1] = 1.f;
  x[8*n-1] = x[8*n-320] = 32.f;
  x[rows*n-1] = 90.f;
  auto original = x;
  std::vector<Pick> scratch(rows*groups);
  int ids[rows]{};
  float values[rows]{};
  gridDim = {groups, rows};
  for (int r = 0; r < rows; ++r) for (int g = 0; g < groups; ++g) {
    blockIdx = {g,r};
    for (int i = 0; i < 256; ++i) {
      threadIdx.x = i;
      raw_pick_blocks(x.data(), scratch.data(), n);
    }
  }
  for (int r = 0; r < rows; ++r) {
    blockIdx = {0,r};
    Pick old[256]{};
    for (int i = 0; i < 256; ++i) {
      threadIdx.x = i;
      raw_pick_final(scratch.data(), ids, values, groups);
      for (int j = i; j < n; j += 256) {
        float v = x[r*n+j];
        if (v > old[i].score) old[i] = {v,j};
      }
    }
    for (int s = 128; s; s /= 2) for (int i = 0; i < s; ++i) {
      Pick& a = old[i];
      Pick b = old[i+s];
      if (b.score > a.score || (b.score == a.score && b.id < a.id)) a = b;
    }
    require(old[0].id == ids[r] && !std::memcmp(&old[0].score, values+r, 4), "argmax mismatch");
  }
  require(!std::memcmp(original.data(), x.data(), x.size()*sizeof(float)), "logits changed");
}

template<int width> void test_dispatch() {
  constexpr int threads = 256, waves = threads / 32;
  int writes[width][33]{};
  for (int tid = 0; tid < threads; ++tid)
    for (int tok = tid / 32; tok < width; tok += waves) ++writes[tok][tid % 32];
  for (auto& row : writes) {
    for (int i = 0; i < 32; ++i) require(row[i] == 1, "X tile ownership");
    require(!row[32], "X padding write");
  }
  for (int nsb : {16,26,78}) for (unsigned nsk : {1u,2u,4u}) {
    int visits[78]{};
    for (int z = 0; z < int(nsk); ++z) {
      auto boundary = [&](int i) { return (i * nsb) >> std::countr_zero(nsk); };
      int start = boundary(z), end = boundary(z+1);
      require(start == z*nsb/int(nsk) && end == (z+1)*nsb/int(nsk), "K split");
      int packed = start;
      for (int b = start; b < end; ++b) {
        require(packed == b && b < nsb, "prefetch order");
        if (b+1 < end) packed = b+1;
        ++visits[b];
      }
    }
    for (int j = 0; j < nsb; ++j) require(visits[j] == 1, "missing K block");
  }
  for (int rows : {256,4096,6656,19968,202048}) {
    const bool kv = rows == 256;
    const int per = kv ? 64 : 16*waves;
    const int nsk = kv ? 26 : rows == 202048 ? 1 : rows == 19968 ? 2 : 4;
    std::vector<uint8_t> seen((kv ? 2 : 1)*nsk*width*rows);
    for (int z = 0; z < nsk; ++z) for (int g = 0; g*per < rows; ++g)
      for (int w = 0; w < waves; ++w) for (int l = 0; l < 32; ++l) {
        int rb = kv ? g*4+(w&3) : g*waves+w, row = rb*16+(l&15);
        if (row >= rows) {
          require(rows == 202048 && w >= 4 && rb*16 >= rows, "unexpected head tail");
          continue;
        }
        for (int t = 0; t < width; t += 16) for (int i = 0; i < 8; ++i) {
          int token = t+(l>>4)*8+i, plane = z + (kv && w >= 4 ? nsk : 0);
          require(!seen.at((plane*width+token)*rows+row)++, "duplicate split output");
        }
      }
    for (auto v : seen) require(v == 1, "unwritten split output");
  }
}

void test_reductions() {
  unsigned seed = 17;
  for (int it = 0; it < 4096; ++it) {
    float x[256], wave[8], qk[32], ref[128];
    for (float& v : x) {
      int a = int(attention_cpu::random_word(seed) % 65536) - 32768;
      v = std::ldexp(float(a), int(attention_cpu::random_word(seed)%32)-16);
      v *= v;
    }
    auto sum = [](float* v, int n) {
      for (int d = n/2; d; d /= 2) for (int j = 0; j < d; ++j) v[j] += v[j+d];
      return v[0];
    };
    std::copy_n(x, 128, ref);
    for (int j = 0; j < 32; ++j) qk[j] = (x[j]+x[j+64])+(x[j+32]+x[j+96]);
    require(sum(qk,32) == sum(ref,128), "QK reduction changed");
    for (int w = 0; w < 8; ++w) wave[w] = sum(x+32*w,32);
    float expected = sum(wave,8);
    for (int i = 0; i < 32; ++i) qk[i] = x[(i&7)*32];
    for (int d : {4,2,1}) {
      float previous[32];
      std::copy_n(qk,32,previous);
      for (int i = 0; i < 32; ++i) qk[i] += previous[i^d];
    }
    for (float v : qk) require(v == expected, "RMS reduction changed");
  }
}

void test_exp_guard() {
  for (float score : {0.f, -86.f, -87.f, -100.f, -1000.f, -INFINITY, NAN}) {
    for (float prev : {-1e30f, -0.25f, -100.f}) {
      float8 a{}, b{};
      b[6] = score;
      native_exp_calls = 0;
      float sf = lc::verify_exp(a,b,prev,0.f);
      bool fast = score*LOG2E >= -125.f && (prev < -1e29f || prev*LOG2E >= -125.f);
      require((native_exp_calls != 0) == fast, "exp2 guard");
      require(sf == (prev < -1e29f ? 0.f : std::exp2(prev*LOG2E)), "exp2 rescale");
      require(std::isnan(score) ? std::isnan(b[6]) : b[6] == std::exp2(score*LOG2E), "exp2 result");
    }
  }
}

void test_stages() {
  test_picks<16>();
  test_picks<32>();
  test_dispatch<16>();
  test_dispatch<32>();
  test_reductions();
  test_exp_guard();
  std::puts("PASS 16/32 x 202048 picks, logit bits, K/V and head tails, K splits, X, RMS/QK and exp2 guard");
}

// Q5_K and Q6_K are compiled here but absent from this GGUF. Use finite
// block scales with random high planes, subscales and quantized bytes.
template<int QT> void synthetic_k() {
  constexpr int bytes = sb256_bytes<QT>();
  unsigned seed = QT;
  alignas(16) uint8_t src[16][bytes];
  alignas(16) uint16_t r16[16 * bytes/2];
  for (int trial = 0; trial < 256; ++trial) {
    for (int r = 0; r < 16; ++r) {
      for (auto& x : src[r]) x = uint8_t(attention_cpu::random_word(seed));
      auto scale = [&](int off) {
        _Float16 d = (int(attention_cpu::random_word(seed)%2001)-1000) / 65536.f;
        std::memcpy(src[r]+off, &d, 2);
      };
      if constexpr (QT == 13) { scale(0); scale(2); }
      else scale(208);
      for (int i = 0; i < bytes/2; ++i) r16[16*i + r] = ld_u16_ua(src[r]+2*i);
    }
    for (int r = 0; r < 16; ++r) {
      _Float16 expected[256], actual[256];
      for (int l = 0; l < 32; ++l)
        emit_sb256<QT>(src[r], l, [&](int i, float x) { expected[i] = (_Float16)x; });
      for (int h = 0; h < 2; ++h)
        for_each_u_r16<QT>(r16, 0, 16, h, r, nullptr, [&](int u, const float* f) {
          half8 a = floats_to_half8(f);
          std::memcpy(actual + 16*u + 8*h, &a, sizeof(a));
        });
      require(!std::memcmp(expected, actual, sizeof actual), "synthetic K format mismatch");
    }
  }
  std::printf("%-8s synthetic, 1048576 FP16 operands, bit differences=0\n", ggml_type_info(QT).name);
}
