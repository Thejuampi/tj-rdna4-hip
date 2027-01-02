// tj-rdna4-hip: Native RDNA4 (gfx1201) GGML GSQ-RCO quant kernels
// Supports all 15 GGML quant types used by Muse-Glimmer-1.5 GSQ-RCO GGUFs:
//   Q8_0(8), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//   IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ3_S(21),
//   IQ2_S(22), IQ4_XS(23), IQ1_M(29), Q2_0(42).
// Raw GGUF diagnostics use emit_sb256. Runtime GEMV, verify and both prefill
// families consume the load-time R16 layout selected by the quantization type.

#include "ggml_tables.h"
#include "verify16_iq.h"

namespace ggml_hip {

// Packed GGML block structs matching ggml-common.h byte-for-byte
#pragma pack(push, 1)
struct block_q2_0 {
  _Float16 d;
  uint8_t qs[QK2_0 / 4];
};
struct block_q8_0 {
  _Float16 d;
  int8_t qs[QK8_0];
};
struct block_q2_K {
  uint8_t scales[QK_K / 16];
  uint8_t qs[QK_K / 4];
  _Float16 d;
  _Float16 dmin;
};
struct block_q3_K {
  uint8_t hmask[QK_K / 8];
  uint8_t qs[QK_K / 4];
  uint8_t scales[12];
  _Float16 d;
};
struct block_q4_K {
  _Float16 d;
  _Float16 dmin;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qs[QK_K / 2];
};
struct block_q5_K {
  _Float16 d;
  _Float16 dmin;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qh[QK_K / 8];
  uint8_t qs[QK_K / 2];
};
struct block_q6_K {
  uint8_t ql[QK_K / 2];
  uint8_t qh[QK_K / 4];
  int8_t scales[QK_K / 16];
  _Float16 d;
};
struct block_iq2_xxs {
  _Float16 d;
  uint16_t qs[QK_K / 8];
};
struct block_iq2_xs {
  _Float16 d;
  uint16_t qs[QK_K / 8];
  uint8_t scales[QK_K / 32];
};
struct block_iq2_s {
  _Float16 d;
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 32];
  uint8_t scales[QK_K / 32];
};
struct block_iq3_xxs {
  _Float16 d;
  uint8_t qs[3 * QK_K / 8];
};
struct block_iq3_s {
  _Float16 d;
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 32];
  uint8_t signs[QK_K / 8];
  uint8_t scales[IQ3S_N_SCALE];
};
struct block_iq1_s {
  _Float16 d;
  uint8_t qs[QK_K / 8];
  uint16_t qh[QK_K / 32];
};
struct block_iq1_m {
  uint8_t qs[QK_K / 8];
  uint8_t qh[QK_K / 16];
  uint8_t scales[QK_K / 32];
};
struct block_iq4_xs {
  _Float16 d;
  uint16_t scales_h;
  uint8_t scales_l[QK_K / 64];
  uint8_t qs[QK_K / 2];
};
#pragma pack(pop)

static_assert(sizeof(block_q2_0)    == 18,  "q2_0 size");
static_assert(sizeof(block_q8_0)    == 34,  "q8_0 size");
static_assert(sizeof(block_q2_K)    == 84,  "q2_K size");
static_assert(sizeof(block_q3_K)    == 110, "q3_K size");
static_assert(sizeof(block_q4_K)    == 144, "q4_K size");
static_assert(sizeof(block_q5_K)    == 176, "q5_K size");
static_assert(sizeof(block_q6_K)    == 210, "q6_K size");
static_assert(sizeof(block_iq2_xxs) == 66,  "iq2_xxs size");
static_assert(sizeof(block_iq2_xs)  == 74,  "iq2_xs size");
static_assert(sizeof(block_iq2_s)   == 82,  "iq2_s size");
static_assert(sizeof(block_iq3_xxs) == 98,  "iq3_xxs size");
static_assert(sizeof(block_iq3_s)   == 110, "iq3_s size");
static_assert(sizeof(block_iq1_s)   == 50,  "iq1_s size");
static_assert(sizeof(block_iq1_m)   == 56,  "iq1_m size");
static_assert(sizeof(block_iq4_xs)  == 136, "iq4_xs size");

// Bytes per 256-element super-chunk for each GGML type ID
template <int QT> __device__ __forceinline__ constexpr int sb256_bytes() { return 0; }
template <> __device__ __forceinline__ constexpr int sb256_bytes<8>()  { return 8 * 34; }  // Q8_0
template <> __device__ __forceinline__ constexpr int sb256_bytes<42>() { return 4 * 18; }  // Q2_0
template <> __device__ __forceinline__ constexpr int sb256_bytes<10>() { return 84; }      // Q2_K
template <> __device__ __forceinline__ constexpr int sb256_bytes<11>() { return 110; }     // Q3_K
template <> __device__ __forceinline__ constexpr int sb256_bytes<12>() { return 144; }     // Q4_K
template <> __device__ __forceinline__ constexpr int sb256_bytes<13>() { return 176; }     // Q5_K
template <> __device__ __forceinline__ constexpr int sb256_bytes<14>() { return 210; }     // Q6_K
template <> __device__ __forceinline__ constexpr int sb256_bytes<16>() { return 66; }      // IQ2_XXS
template <> __device__ __forceinline__ constexpr int sb256_bytes<17>() { return 74; }      // IQ2_XS
template <> __device__ __forceinline__ constexpr int sb256_bytes<22>() { return 82; }      // IQ2_S
template <> __device__ __forceinline__ constexpr int sb256_bytes<18>() { return 98; }      // IQ3_XXS
template <> __device__ __forceinline__ constexpr int sb256_bytes<21>() { return 110; }     // IQ3_S
template <> __device__ __forceinline__ constexpr int sb256_bytes<19>() { return 50; }      // IQ1_S
template <> __device__ __forceinline__ constexpr int sb256_bytes<29>() { return 56; }      // IQ1_M
template <> __device__ __forceinline__ constexpr int sb256_bytes<23>() { return 136; }     // IQ4_XS

__device__ __forceinline__ uint16_t ld_u16_ua(const uint8_t* p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ float ld_f16_ua(const uint8_t* p) {
  uint16_t bits = ld_u16_ua(p);
  return (float)__builtin_bit_cast(_Float16, bits);
}

// Zero-memory-lookup exact replacements for kmask_iq2xs, ksigns_iq2xs, kvalues_iq4nl
__device__ __forceinline__ uint8_t iq2xs_signs_alu(uint32_t idx7) {
  return (uint8_t)(idx7 | ((__popc(idx7) & 1u) << 7));
}

__device__ __forceinline__ float iq4nl_val_alu(uint32_t idx) {
  // Exact kvalues_iq4nl[16]: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
  constexpr uint32_t w0 = 0xBFAD9881u;
  constexpr uint32_t w1 = 0xF6EADDCFu;
  constexpr uint32_t w2 = 0x26190D01u;
  constexpr uint32_t w3 = 0x71594535u;
  uint32_t lo = (idx & 4u) ? w1 : w0;
  uint32_t hi = (idx & 4u) ? w3 : w2;
  uint32_t word = (idx & 8u) ? hi : lo;
  return (float)(int8_t)((word >> ((idx & 3u) << 3)) & 0xFFu);
}

// Coalesced wave32 super-block load: 32 lanes fetch SB_B bytes in 1-5 contiguous uint16_t loads into LDS!
template <int SB_B>
__device__ __forceinline__ void load_sb_lds(const uint8_t* __restrict__ src, uint16_t* dst, int lane) {
  constexpr int N16 = SB_B >> 1;
  const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
  #pragma unroll
  for (int i = 0; i < N16; i += 32) {
    int idx = i + lane;
    if (idx < N16) dst[idx] = s16[idx];
  }
  __syncwarp();
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
  }
}

// Unified 32-lane super-chunk (256 elements) dequantizer.
// Each lane (0..31) emits 8 elements via emit(idx_in_256, val_f32).
template <int QT, typename Emit>
__device__ __forceinline__ void emit_sb256(const uint8_t* ptr, int lane, Emit&& emit);

// Q8_0 (type 8): 8 blocks x 32 elems
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q8_0(const uint8_t* ptr, int lane, Emit&& emit) {
  int ib = lane >> 2;
  int off = (lane & 3) * 8;
  const uint8_t* bp = ptr + ib * 34;
  float d = ld_f16_ua(bp);
  const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2) + off;
  int base = ib * 32 + off;
  #pragma unroll
  for (int j = 0; j < 8; j++) emit(base + j, d * (float)qs[j]);
}

// Q2_0 (type 42): 4 blocks x 64 elems, stored code c in {0,1,2,3} -> (c - 1) * d
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q2_0(const uint8_t* ptr, int lane, Emit&& emit) {
  int ib = lane >> 3;
  int off = (lane & 7) * 8;
  const uint8_t* bp = ptr + ib * 18;
  float d = ld_f16_ua(bp);
  const uint8_t* qs = bp + 2 + (off >> 2);
  uint8_t b0 = qs[0], b1 = qs[1];
  int base = ib * 64 + off;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    emit(base + j,     (float)((int)((b0 >> (2 * j)) & 3) - 1) * d);
    emit(base + 4 + j, (float)((int)((b1 >> (2 * j)) & 3) - 1) * d);
  }
}

// Q2_K (type 10)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q2_K(const uint8_t* ptr, int lane, Emit&& emit) {
  const uint8_t* scales = ptr;
  const uint8_t* qs = ptr + 16;
  float dall = ld_f16_ua(ptr + 80);
  float dmin = ld_f16_ua(ptr + 82);
  #pragma unroll
  for (int n = 0; n < 2; n++) {
    int is = 8 * n + (lane >> 4);
    uint8_t q = qs[32 * n + lane];
    int base = 128 * n + lane;
    emit(base +  0, dall * (scales[is + 0] & 0xF) * ((q >> 0) & 3) - dmin * (scales[is + 0] >> 4));
    emit(base + 32, dall * (scales[is + 2] & 0xF) * ((q >> 2) & 3) - dmin * (scales[is + 2] >> 4));
    emit(base + 64, dall * (scales[is + 4] & 0xF) * ((q >> 4) & 3) - dmin * (scales[is + 4] >> 4));
    emit(base + 96, dall * (scales[is + 6] & 0xF) * ((q >> 6) & 3) - dmin * (scales[is + 6] >> 4));
  }
}

// Q3_K (type 11)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q3_K(const uint8_t* ptr, int lane, Emit&& emit) {
  const uint8_t* hm = ptr;
  const uint8_t* qs = ptr + 32;
  const uint8_t* sc = ptr + 96;
  float d_all = ld_f16_ua(ptr + 108);
  #pragma unroll
  for (int half_t = 0; half_t < 2; half_t++) {
    int tid = lane + half_t * 32;
    int r = tid >> 2;
    int t = r >> 1;
    int is0 = r & 1;
    int l0 = 16 * is0 + 4 * (tid & 3);
    int n = t >> 2;
    int j = t & 3;
    uint8_t m = (uint8_t)(1u << (4 * n + j));
    int is = 8 * n + 2 * j + is0;
    int shift = 2 * j;
    int us = (is < 4)  ? ((sc[is]     & 0xF) | (((sc[is + 8] >> 0) & 3) << 4)) :
             (is < 8)  ? ((sc[is]     & 0xF) | (((sc[is + 4] >> 2) & 3) << 4)) :
             (is < 12) ? ((sc[is - 8] >>  4) | (((sc[is + 0] >> 4) & 3) << 4)) :
                         ((sc[is - 8] >>  4) | (((sc[is - 4] >> 6) & 3) << 4));
    float dl = d_all * (float)(us - 32);
    int base = 128 * n + 32 * j;
    const uint8_t* q = qs + 32 * n;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
      int idx = l0 + l;
      int val = (int)((q[idx] >> shift) & 3) - ((hm[idx] & m) ? 0 : 4);
      emit(base + idx, dl * (float)val);
    }
  }
}

// Q4_K (type 12)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q4_K(const uint8_t* ptr, int lane, Emit&& emit) {
  float dall = ld_f16_ua(ptr);
  float dmin = ld_f16_ua(ptr + 2);
  const uint8_t* scales = ptr + 4;
  const uint8_t* qs = ptr + 16;
  int il = lane >> 3;
  int ir = lane & 7;
  int is = 2 * il;
  uint8_t sc, m;
  get_scale_min_k4(is + 0, scales, sc, m);
  float d1 = dall * sc, m1 = dmin * m;
  get_scale_min_k4(is + 1, scales, sc, m);
  float d2 = dall * sc, m2 = dmin * m;
  const uint8_t* q = qs + 32 * il + 4 * ir;
  int base = 64 * il + 4 * ir;
  #pragma unroll
  for (int l = 0; l < 4; l++) {
    emit(base + l,      d1 * (float)(q[l] & 0xF) - m1);
    emit(base + l + 32, d2 * (float)(q[l] >> 4)  - m2);
  }
}

// Q5_K (type 13)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q5_K(const uint8_t* ptr, int lane, Emit&& emit) {
  float dall = ld_f16_ua(ptr);
  float dmin = ld_f16_ua(ptr + 2);
  const uint8_t* scales = ptr + 4;
  const uint8_t* qh_base = ptr + 16;
  const uint8_t* ql_base = ptr + 48;
  #pragma unroll
  for (int half_t = 0; half_t < 2; half_t++) {
    int tid = lane + half_t * 32;
    int il = tid >> 4;
    int ir = tid & 15;
    int is = 2 * il;
    uint8_t sc, m;
    get_scale_min_k4(is + 0, scales, sc, m);
    float d1 = dall * sc, m1 = dmin * m;
    get_scale_min_k4(is + 1, scales, sc, m);
    float d2 = dall * sc, m2 = dmin * m;
    const uint8_t* ql = ql_base + 32 * il + 2 * ir;
    const uint8_t* qh = qh_base + 2 * ir;
    uint8_t hm = (uint8_t)(1u << (2 * il));
    int base = 64 * il + 2 * ir;
    emit(base +  0, d1 * (float)((ql[0] & 0xF) + ((qh[0] & hm) ? 16 : 0)) - m1);
    emit(base +  1, d1 * (float)((ql[1] & 0xF) + ((qh[1] & hm) ? 16 : 0)) - m1);
    hm <<= 1;
    emit(base + 32, d2 * (float)((ql[0] >>  4) + ((qh[0] & hm) ? 16 : 0)) - m2);
    emit(base + 33, d2 * (float)((ql[1] >>  4) + ((qh[1] & hm) ? 16 : 0)) - m2);
  }
}

// Q6_K (type 14)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_q6_K(const uint8_t* ptr, int lane, Emit&& emit) {
  const uint8_t* ql_base = ptr;
  const uint8_t* qh_base = ptr + 128;
  const int8_t*  sc_base = reinterpret_cast<const int8_t*>(ptr + 192);
  float d = ld_f16_ua(ptr + 208);
  #pragma unroll
  for (int ip = 0; ip < 2; ip++) {
    int is = 8 * ip + (lane >> 4);
    const uint8_t* ql = ql_base + 64 * ip + lane;
    uint8_t qh = qh_base[32 * ip + lane];
    const int8_t* sc = sc_base + is;
    int base = 128 * ip + lane;
    emit(base +  0, d * sc[0] * (float)((int)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    emit(base + 32, d * sc[2] * (float)((int)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    emit(base + 64, d * sc[4] * (float)((int)((ql[ 0] >>  4) | (((qh >> 4) & 3) << 4)) - 32));
    emit(base + 96, d * sc[6] * (float)((int)((ql[32] >>  4) | (((qh >> 6) & 3) << 4)) - 32));
  }
}

// IQ2_XXS (type 16)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq2_xxs(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  const uint8_t* q2 = ptr + 2 + 8 * ib;
  uint64_t gval = iq2xxs_grid[q2[il]];
  uint32_t aux32 = (uint32_t)ld_u16_ua(q2 + 4) | ((uint32_t)ld_u16_ua(q2 + 6) << 16);
  float d = bd * (0.5f + (float)(aux32 >> 28)) * 0.25f;
  uint8_t signs = iq2xs_signs_alu((aux32 >> (7 * il)) & 127u);
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    float g = (float)((gval >> (8 * j)) & 0xFFu);
    emit(base + j, d * g * ((signs & (1u << j)) ? -1.f : 1.f));
  }
}

// IQ2_XS (type 17)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq2_xs(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  uint16_t q2 = ld_u16_ua(ptr + 2 + 8 * ib + 2 * il);
  uint64_t gval = iq2xs_grid[q2 & 511u];
  uint8_t scb = ptr[2 + 64 + ib];
  float d = bd * (0.5f + (float)((scb >> (4 * (il >> 1))) & 0xFu)) * 0.25f;
  uint8_t signs = iq2xs_signs_alu(q2 >> 9);
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    float g = (float)((gval >> (8 * j)) & 0xFFu);
    emit(base + j, d * g * ((signs & (1u << j)) ? -1.f : 1.f));
  }
}

// IQ2_S (type 22)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq2_s(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  const uint8_t* qs = ptr + 2;
  const uint8_t* qh = ptr + 2 + 64;
  const uint8_t* sc = ptr + 2 + 64 + 8;
  uint32_t gidx = (uint32_t)qs[4 * ib + il] | (((uint32_t)qh[ib] << (8 - 2 * il)) & 0x300u);
  uint64_t gval = iq2s_grid[gidx];
  float d = bd * (0.5f + (float)((sc[ib] >> (4 * (il >> 1))) & 0xFu)) * 0.25f;
  uint8_t signs = qs[32 + 4 * ib + il];
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    float g = (float)((gval >> (8 * j)) & 0xFFu);
    emit(base + j, d * g * ((signs & (1u << j)) ? -1.f : 1.f));
  }
}

// IQ3_XXS (type 18)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq3_xxs(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  const uint8_t* q3 = ptr + 2 + 8 * ib;
  const uint8_t* gas = ptr + 2 + 64 + 4 * ib;
  uint32_t g1 = iq3xxs_grid[q3[2 * il + 0]];
  uint32_t g2 = iq3xxs_grid[q3[2 * il + 1]];
  uint32_t aux32 = (uint32_t)ld_u16_ua(gas) | ((uint32_t)ld_u16_ua(gas + 2) << 16);
  float d = bd * (0.5f + (float)(aux32 >> 28)) * 0.5f;
  uint8_t signs = iq2xs_signs_alu((aux32 >> (7 * il)) & 127u);
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
    float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
    emit(base + j + 0, d * v1 * ((signs & (1u << j)) ? -1.f : 1.f));
    emit(base + j + 4, d * v2 * ((signs & (1u << (j + 4))) ? -1.f : 1.f));
  }
}

// IQ3_S (type 21)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq3_s(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  const uint8_t* qs = ptr + 2 + 8 * ib;
  uint8_t qhb = ptr[2 + 64 + ib];
  uint8_t signs = ptr[2 + 64 + 8 + 4 * ib + il];
  uint8_t scb = ptr[2 + 64 + 8 + 32 + (ib >> 1)];
  uint32_t g1 = iq3s_grid[(uint32_t)qs[2 * il + 0] | (((uint32_t)qhb << (8 - 2 * il)) & 256u)];
  uint32_t g2 = iq3s_grid[(uint32_t)qs[2 * il + 1] | (((uint32_t)qhb << (7 - 2 * il)) & 256u)];
  float d = bd * (float)(1 + 2 * ((scb >> (4 * (ib & 1))) & 0xFu));
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    float v1 = (float)((g1 >> (8 * j)) & 0xFFu);
    float v2 = (float)((g2 >> (8 * j)) & 0xFFu);
    emit(base + j + 0, d * v1 * ((signs & (1u << j)) ? -1.f : 1.f));
    emit(base + j + 4, d * v2 * ((signs & (1u << (j + 4))) ? -1.f : 1.f));
  }
}

// IQ1_S (type 19)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq1_s(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  uint8_t qsb = ptr[2 + 4 * ib + il];
  uint16_t qhb = ld_u16_ua(ptr + 2 + 32 + 2 * ib);
  float delta = (qhb & 0x8000u) ? (-1.f - IQ1S_DELTA) : (-1.f + IQ1S_DELTA);
  float d = bd * (float)(2 * ((qhb >> 12) & 7u) + 1);
  uint32_t g0 = iq1s_grid_gpu[(uint32_t)qsb | ((((uint32_t)qhb >> (3 * il)) & 7u) << 8)];
  uint32_t g1 = (g0 >> 4) & 0x0f0f0f0fu;
  g0 &= 0x0f0f0f0fu;
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    emit(base + j + 0, d * ((float)(int8_t)((g0 >> (8 * j)) & 0xFFu) + delta));
    emit(base + j + 4, d * ((float)(int8_t)((g1 >> (8 * j)) & 0xFFu) + delta));
  }
}

// IQ1_M (type 29)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq1_m(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  uint8_t qsb = ptr[4 * ib + il];
  uint8_t qhb = ptr[32 + 2 * ib + (il >> 1)];
  const uint8_t* scp = ptr + 48;
  uint16_t sc0 = ld_u16_ua(scp + 0);
  uint16_t sc1 = ld_u16_ua(scp + 2);
  uint16_t sc2 = ld_u16_ua(scp + 4);
  uint16_t sc3 = ld_u16_ua(scp + 6);
  uint16_t u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
  float bd = (float)__builtin_bit_cast(_Float16, u16);
  int ib16 = 2 * ib + (il >> 1);
  uint16_t scw = ld_u16_ua(scp + 2 * (ib16 >> 2));
  float d = bd * (float)(2 * ((scw >> (3 * (ib16 & 3))) & 7u) + 1);
  float delta = (qhb & (0x08u << (4 * (il & 1)))) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);
  uint32_t g0 = iq1s_grid_gpu[(uint32_t)qsb | ((((uint32_t)qhb >> (4 * (il & 1))) & 7u) << 8)];
  uint32_t g1 = (g0 >> 4) & 0x0f0f0f0fu;
  g0 &= 0x0f0f0f0fu;
  int base = 32 * ib + 8 * il;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    emit(base + j + 0, d * ((float)(int8_t)((g0 >> (8 * j)) & 0xFFu) + delta));
    emit(base + j + 4, d * ((float)(int8_t)((g1 >> (8 * j)) & 0xFFu) + delta));
  }
}

// IQ4_XS (type 23)
template <typename Emit>
__device__ __forceinline__ void emit_sb256_iq4_xs(const uint8_t* ptr, int lane, Emit&& emit) {
  int il = lane >> 3;
  int ib = lane & 7;
  float bd = ld_f16_ua(ptr);
  uint16_t sh = ld_u16_ua(ptr + 2);
  uint8_t sl = ptr[4 + (ib >> 1)];
  int ls = (int)(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
  float d = bd * (float)(ls - 32);
  const uint8_t* q4 = ptr + 8 + 16 * ib + 4 * il;
  int base = 32 * ib + 4 * il;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    emit(base + j +  0, d * iq4nl_val_alu(q4[j] & 0xFu));
    emit(base + j + 16, d * iq4nl_val_alu(q4[j] >>  4));
  }
}

template <int QT, typename Emit>
__device__ __forceinline__ void emit_sb256(const uint8_t* ptr, int lane, Emit&& emit) {
  if constexpr (QT == 8)       emit_sb256_q8_0(ptr, lane, emit);
  else if constexpr (QT == 42) emit_sb256_q2_0(ptr, lane, emit);
  else if constexpr (QT == 10) emit_sb256_q2_K(ptr, lane, emit);
  else if constexpr (QT == 11) emit_sb256_q3_K(ptr, lane, emit);
  else if constexpr (QT == 12) emit_sb256_q4_K(ptr, lane, emit);
  else if constexpr (QT == 13) emit_sb256_q5_K(ptr, lane, emit);
  else if constexpr (QT == 14) emit_sb256_q6_K(ptr, lane, emit);
  else if constexpr (QT == 16) emit_sb256_iq2_xxs(ptr, lane, emit);
  else if constexpr (QT == 17) emit_sb256_iq2_xs(ptr, lane, emit);
  else if constexpr (QT == 22) emit_sb256_iq2_s(ptr, lane, emit);
  else if constexpr (QT == 18) emit_sb256_iq3_xxs(ptr, lane, emit);
  else if constexpr (QT == 21) emit_sb256_iq3_s(ptr, lane, emit);
  else if constexpr (QT == 19) emit_sb256_iq1_s(ptr, lane, emit);
  else if constexpr (QT == 29) emit_sb256_iq1_m(ptr, lane, emit);
  else if constexpr (QT == 23) emit_sb256_iq4_xs(ptr, lane, emit);
}

// =========================================================================
// 1. Decode1 GEMV (T == 1): 8 wave32s/block = 8 rows/block, ZERO LDS, ZERO barriers!
//    Direct global loads (hits 621 GB/s on IQ4_XS!), ALU ksigns/kmask/iq4nl,
//    vector L1/L2 IQ grids (zero scalar __constant__ waterfall!).
// =========================================================================
template <int QT>
__device__ __forceinline__ void ggml_gemv_sk_impl(const float* __restrict__ x,
                                                  const uint8_t* __restrict__ w,
                                                  float* __restrict__ y,
                                                  int rows, int K, int nsk) {
  constexpr int SB_B = sb256_bytes<QT>();
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= rows) return;

  int nsb = K >> 8;
  int sk = (int)blockIdx.y;
  int sb0 = (sk * nsb) / nsk;
  int sb1 = ((sk + 1) * nsb) / nsk;

  const uint8_t* wrow = w + (int64_t)row * nsb * SB_B;
  float acc = 0.f;
  for (int sb = sb0; sb < sb1; sb++) {
    const float* xsb = x + (sb << 8);
    emit_sb256<QT>(wrow + (int64_t)sb * SB_B, lane, [&](int idx, float wv) {
      acc = fmaf(wv, xsb[idx], acc);
    });
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, 32);
  }
  if (lane == 0) {
    y[(int64_t)sk * rows + row] = acc;
  }
}

// Exact bit-flip sign helper: avoids branch/mul when applying 1-bit sign to positive float
__device__ __forceinline__ float apply_sign_bit(float v, uint32_t bit) {
  return __uint_as_float(__float_as_uint(v) ^ (bit << 31));
}

// Lane-major formats use the same [rb][sb] stride as the word transpose.
// Records are addressed in units of their natural vector width within each plane.
template <int QT>
inline constexpr bool lane_r16 = QT == 11 || QT == 10 || QT == 21 ||
                                 QT == 18 || QT == 22 || QT == 8;
using vu2 = uint32_t __attribute__((ext_vector_type(2)));

template <typename V, int Base>
struct Plane {
  static_assert(Base % sizeof(V) == 0 && alignof(V) == sizeof(V));
  // Stream the wide, single-use decode loads. The smaller scales and
  // high bits can share cache lines with neighboring weight planes.
  template <bool Stream = false>
  __device__ static __forceinline__ V load(const uint16_t* group, int i) {
    const V* p = reinterpret_cast<const V*>(group + Base / 2) + i;
    if constexpr (Stream && sizeof(V) >= 8) return __builtin_nontemporal_load(p);
    else return *p;
  }
  __device__ static __forceinline__ void store(uint16_t* group, int i, V v) {
    reinterpret_cast<V*>(group + Base / 2)[i] = v;
  }
};

using Codes    = Plane<vu4, 0>;           // K quants, IQ indices or Q8 codes
using Q3Mask   = Plane<vu4, 1024>;
using Q3Low    = Plane<vu2, 1536>;
using Q3High   = Plane<uint32_t, 1664>;
using Q3D      = Plane<uint16_t, 1728>;
using Q2Scales = Plane<vu2, 1024>;
using Q2D      = Plane<uint32_t, 1280>;
using I3Signs  = Plane<vu2, 1024>;
using I3High   = Plane<uint32_t, 1536>;
using I3Scales = Plane<uint32_t, 1664>;
using I3D      = Plane<uint16_t, 1728>;
using I3Aux    = Plane<vu4, 1024>;
using I3XxsD   = Plane<uint16_t, 1536>;
using I2Aux    = Plane<vu2, 1024>;
using I2D      = Plane<uint16_t, 1280>;
using Q8Scales = Plane<vu2, 4096>;

// Raw GGUF superblocks are only two-byte aligned. All word offsets here are even.
__device__ __forceinline__ uint16_t raw16(const uint8_t* r, int off) {
  // Opaque offsets prevent wider, potentially misaligned loads. Independent
  // words can still issue together, without volatile memory ordering.
  asm("" : "+v"(off));
  return *reinterpret_cast<const uint16_t*>(r + off);
}
__device__ __forceinline__ uint32_t raw32(const uint8_t* r, int off) {
  return raw16(r, off) | ((uint32_t)raw16(r, off + 2) << 16);
}
__device__ __forceinline__ vu4 gather_codes(const uint8_t* r, int h) {
  r += h * 8;
  return {raw32(r, 0), raw32(r, 4), raw32(r, 16), raw32(r, 20)};
}

template <int QT>
__device__ __forceinline__ void repack_lane_r16(const uint8_t* __restrict__ src,
                                                uint16_t* __restrict__ dst, int rows, int nsb) {
  constexpr int S = sb256_bytes<QT>();
  static_assert(lane_r16<QT> && (S & 1) == 0);
  int64_t group = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 6);
  if (group >= (int64_t)(rows >> 4) * nsb) return;
  int64_t rb = group / nsb;
  int sb = (int)(group - rb * nsb);
  int Z = threadIdx.x & 63, lane = Z & 31;
  int z = Z >> 5, c = lane & 15, h = lane >> 4, C = 16 * z + c;
  const uint8_t* r = src + ((16 * rb + c) * nsb + sb) * S;
  uint16_t* g = dst + group * (16 * S / 2);

  if constexpr (QT == 11 || QT == 10) {
    // Here z writes the entire n=z code plane. Both consumer waves use both planes.
    Codes::store(g, Z, gather_codes(r + (QT == 11 ? 32 : 16) + 32 * z, h));
    if constexpr (QT == 11) {
      if (!z) Q3Mask::store(g, lane, gather_codes(r, h));
      if (!z && !h) {
        Q3Low::store(g, c, {raw32(r, 96), raw32(r, 100)});
        Q3High::store(g, c, raw32(r, 104));
        Q3D::store(g, c, raw16(r, 108));
      }
    } else if (!h) {
      vu2 sc = {};
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        sc[j >> 1] |= (uint32_t)raw16(r, 4 * j + 2 * z) << (16 * (j & 1));
      Q2Scales::store(g, C, sc);
      if (!z) Q2D::store(g, c, raw32(r, 80));
    }
  } else if constexpr (QT == 8) {
    vu2 scales = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t* b = r + 34 * (2 * j + z);
      Codes::store(g, 64 * j + Z, gather_codes(b + 2, h));
      if (!h) scales[j >> 1] |= (uint32_t)raw16(b, 0) << (16 * (j & 1));
    }
    if (!h) Q8Scales::store(g, C, scales);
  } else {
    vu4 indices, aux;
    vu2 pairs = {};
    uint32_t high = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int ib = 2 * j + z;
      if constexpr (QT == 22) {
        int off = 2 + 4 * ib + h;
        indices[j] = r[off] | (r[off + 2] << 8) |
                     (r[off + 32] << 16) | ((uint32_t)r[off + 34] << 24);
        if (!h) pairs[j >> 1] |= (uint32_t)(r[66 + ib] | (r[74 + ib] << 8)) << (16 * (j & 1));
      } else {
        int off = 2 + 8 * ib + 2 * h;
        indices[j] = raw16(r, off) | ((uint32_t)raw16(r, off + 4) << 16);
        if constexpr (QT == 21) {
          int sign = 74 + 4 * ib + h;
          pairs[j >> 1] |= (uint32_t)(r[sign] | (r[sign + 2] << 8)) << (16 * (j & 1));
          if (!h) high |= (uint32_t)r[66 + ib] << (8 * j);
        } else if (!h) {
          aux[j] = raw32(r, 66 + 4 * ib);
        }
      }
    }
    Codes::store(g, Z, indices);
    if constexpr (QT == 21) {
      I3Signs::store(g, Z, pairs);
      if (!h) I3High::store(g, C, high);
      if (!z && !h) {
        I3Scales::store(g, c, raw32(r, 106));
        I3D::store(g, c, raw16(r, 0));
      }
    } else if constexpr (QT == 18) {
      if (!h) I3Aux::store(g, C, aux);
      if (!z && !h) I3XxsD::store(g, c, raw16(r, 0));
    } else {
      if (!h) I2Aux::store(g, C, pairs);
      if (!z && !h) I2D::store(g, c, raw16(r, 0));
    }
  }
}

// Word-transposed formats retain W_r16[rb][sb][word_i][c = 0..15].
template <bool Stream = false>
__device__ __forceinline__ uint16_t rd_u16_r16(const uint16_t* __restrict__ sb_u16, int byte_off, int c) {
  int w = byte_off >> 1;
  if ((byte_off & 1) == 0) {
    const uint16_t* p = sb_u16 + w * 16 + c;
    if constexpr (Stream) return __builtin_nontemporal_load(p);
    else return *p;
  }
  uint16_t lo = sb_u16[w * 16 + c];
  uint16_t hi = sb_u16[(w + 1) * 16 + c];
  return (uint16_t)((lo >> 8) | (hi << 8));
}

__device__ __forceinline__ uint8_t rd_u8_r16(const uint16_t* __restrict__ sb_u16, int byte_off, int c) {
  uint16_t w = sb_u16[(byte_off >> 1) * 16 + c];
  return (byte_off & 1) ? (uint8_t)(w >> 8) : (uint8_t)(w & 0xFFu);
}

__device__ __forceinline__ float rd_f16_r16(const uint16_t* __restrict__ sb_u16, int byte_off, int c) {
  return (float)__builtin_bit_cast(_Float16, rd_u16_r16(sb_u16, byte_off, c));
}

// Per-type LDS IQ LUT cache: moves 1-8 KB random-gather IQ tables from L1/L2 global
// (16-32 cycles/gather) into 32-bank LDS (1-2 cycles/gather) with ZERO extra VRAM!
template <int QT> struct IqGridLds {
  static constexpr int WORDS = 1;
  __device__ __forceinline__ static void load(uint32_t* /*dst*/, int /*tid*/) {}
};
template <> struct IqGridLds<16> { // IQ2_XXS: 256 x u64 = 2 KB
  static constexpr int WORDS = 512;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(iq2xxs_grid);
    dst[tid] = src[tid]; dst[tid + 256] = src[tid + 256];
  }
};
template <> struct IqGridLds<17> { // IQ2_XS: 512 x u64 = 4 KB
  static constexpr int WORDS = 1024;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(iq2xs_grid);
    #pragma unroll
    for (int i = 0; i < 4; i++) dst[tid + i * 256] = src[tid + i * 256];
  }
};
template <> struct IqGridLds<22> { // IQ2_S: 1024 x u64 = 8 KB
  static constexpr int WORDS = 2048;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(iq2s_grid);
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[tid + i * 256] = src[tid + i * 256];
  }
};
template <> struct IqGridLds<18> { // IQ3_XXS: 256 x u32 = 1 KB
  static constexpr int WORDS = 256;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    dst[tid] = iq3xxs_grid[tid];
  }
};
template <> struct IqGridLds<21> { // IQ3_S: 512 x u32 = 2 KB
  static constexpr int WORDS = 512;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    dst[tid] = iq3s_grid[tid]; dst[tid + 256] = iq3s_grid[tid + 256];
  }
};
template <> struct IqGridLds<19> { // IQ1_S: 2048 x u32 = 8 KB
  static constexpr int WORDS = 2048;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[tid + i * 256] = iq1s_grid_gpu[tid + i * 256];
  }
};
template <> struct IqGridLds<29> { // IQ1_M: 2048 x u32 = 8 KB
  static constexpr int WORDS = 2048;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    #pragma unroll
    for (int i = 0; i < 8; i++) dst[tid + i * 256] = iq1s_grid_gpu[tid + i * 256];
  }
};
template <> struct IqGridLds<23> { // IQ4_XS: 16 x f32 = 64 B (1-cycle ds_load_b32!)
  static constexpr int WORDS = 16;
  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    static constexpr float KVAL[16] = {
      -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
         1.f,   13.f,  25.f,  38.f,  53.f,  69.f,  89.f, 113.f
    };
    if (tid < 16) reinterpret_cast<float*>(dst)[tid] = KVAL[tid];
  }
};

// The block-scale type selects the arithmetic for the five byte-grid formats.
// GEMV always scales in FP32, including the expanded integer grids.
template <bool PackedIQ>
__device__ __forceinline__ auto iq_bd_r16(const uint16_t* sb_u16, int c) {
  if constexpr (PackedIQ) return __builtin_bit_cast(_Float16, rd_u16_r16(sb_u16, 0, c));
  else return rd_f16_r16(sb_u16, 0, c);
}

template <int QT, bool ScaleLut = false>
__device__ __forceinline__ float iq_scale_r16(float bd, uint32_t s, uint32_t = 0) {
  static_assert(!ScaleLut);
  if constexpr (QT == 21) return bd * (float)(1 + 2 * s);
  if constexpr (QT == 18) return bd * (0.5f + (float)s) * 0.5f;
  return bd * (0.5f + (float)s) * 0.25f;
}

struct IqHalfScale {
  half2v alpha, bias, bd;
};

template <int QT>
inline constexpr _Float16 iq_scale_unit = QT == 21 ? 1.0f : QT == 18 ? 0.25f : 0.125f;

template <int QT, bool ScaleLut>
__device__ __forceinline__ uint32_t make_lane_scale_ab(int c) {
  if constexpr (ScaleLut) {
    // Both 16-lane rows hold the same scale entries, one packed pair per lane.
    const _Float16 alpha = (_Float16)((2 * c + 1) * (float)iq_scale_unit<QT>);
    const half2v ab = {alpha, (_Float16)(-1024.0f * alpha)};
    return __builtin_bit_cast(uint32_t, ab);
  }
  return 0;
}

template <int QT, bool ScaleLut = false>
__device__ __forceinline__ IqHalfScale iq_scale_r16(_Float16 bd, uint32_t s,
                                                   uint32_t lane_scale_ab = 0) {
  if constexpr (ScaleLut) {
    // Select alpha and bias from the same VGPR with packed FMA operand selectors.
#if defined(__AMDGCN__) || defined(__builtin_amdgcn_permlane16_var)
    auto word = __builtin_amdgcn_permlane16_var(0, lane_scale_ab, s, true, false);
#else
    // CPU lane replay has no cross-lane permute. Evaluate the selected lane.
    (void)lane_scale_ab;
    auto word = make_lane_scale_ab<QT, true>(s & 15);
#endif
    half2v ab = __builtin_bit_cast(half2v, word);
    return {{ab[0], ab[0]}, {ab[1], ab[1]}, {bd, bd}};
  }
  constexpr _Float16 unit = iq_scale_unit<QT>;
  // Encode 1024 + (2*s+1) in half, then remove the bias at the exact scale.
  _Float16 magic = __builtin_bit_cast(_Float16, (uint16_t)(0x6401u | (s << 1)));
  _Float16 a = __builtin_elementwise_fma(magic, unit, (_Float16)(-1024 * unit));
  _Float16 bias = (_Float16)-1024 * a;
  return {{a, a}, {bias, bias}, {bd, bd}};
}

__device__ __forceinline__ uint2 nibble_mask(uint32_t n) {
  uint32_t bits = n | (n << 15);
  return {(bits << 15) & 0x80008000u, (bits << 13) & 0x80008000u};
}

__device__ __forceinline__ vu4 gather_iq_sign_masks(uint8_t signs, uint2 lane_masks) {
  // SRC1[3:0] selects within each 16-lane row.
#if defined(__AMDGCN__) || defined(__builtin_amdgcn_permlane16_var)
  auto gather = [](uint32_t word, uint32_t selector) {
    return (uint32_t)__builtin_amdgcn_permlane16_var(0, word, selector, true, false);
  };
  return {gather(lane_masks.x, signs), gather(lane_masks.y, signs),
          gather(lane_masks.x, signs >> 4), gather(lane_masks.y, signs >> 4)};
#else
  (void)lane_masks;
  auto lo = nibble_mask(signs & 15), hi = nibble_mask(signs >> 4);
  return {lo.x, lo.y, hi.x, hi.y};
#endif
}

template<bool PerLane>
__device__ __forceinline__ half8 iq_half8_r16(IqHalfScale d, uint32_t g0, uint32_t g1,
                                              uint8_t signs, uint2 lane_masks) {
  uint32_t spread = signs | ((uint32_t)signs << 15);
  vu4 masks;
  if constexpr (PerLane) {
    // Gather before masking row tails.
    masks = gather_iq_sign_masks(signs, lane_masks);
  }
  vu4 pairs;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t word = i < 2 ? g0 : g1;
    uint32_t sel = (i & 1) ? 0x04030402u : 0x04010400u;
    uint32_t bits = __builtin_amdgcn_perm(0x64u, word, sel);
    // Fused cancellation gives m * alpha exactly (m * (2*s+1) <= 1922).
    // Keep bd separate so only the final multiply rounds the weight.
    half2v factor = __builtin_elementwise_fma(__builtin_bit_cast(half2v, bits), d.alpha, d.bias);
    uint32_t mask = PerLane ? masks[i] : (spread << (15 - 2 * i)) & 0x80008000u;
    half2v signed_factor = __builtin_bit_cast(half2v, __builtin_bit_cast(uint32_t, factor) ^ mask);
    pairs[i] = __builtin_bit_cast(uint32_t, signed_factor * d.bd);
  }
  return __builtin_bit_cast(half8, pairs);
}

// Exact half2 factors. Insert 0x64 as the high byte of each half
// so the low byte x represents 1024+x. Apply the block scale only at the end.
__device__ __forceinline__ half2v magic_pair(uint32_t bytes, int pair) {
  uint32_t bits = __builtin_amdgcn_perm(0x64u, bytes, pair ? 0x04030402u : 0x04010400u);
  return __builtin_bit_cast(half2v, bits);
}

// Decode1 alone widens each four-byte grid word to four exact half integers.
// Signs stay in registers. WMMA keeps the compact byte grids.
template <int QT> struct GemvGridLds {
  static constexpr bool expand = QT == 18 || QT == 21 || QT == 22;
  static constexpr int entries = IqGridLds<QT>::WORDS;
  static constexpr int WORDS = QT == 23 ? 256 : expand ? 2 * entries : entries;

  __device__ __forceinline__ static void load(uint32_t* dst, int tid) {
    if constexpr (QT == 23) {
      // One LDS word per encoded byte. Both signed integers are exact in half.
      half2v pair = {(_Float16)iq4nl_val_alu(tid & 15), (_Float16)iq4nl_val_alu(tid >> 4)};
      dst[tid] = __builtin_bit_cast(uint32_t, pair);
    } else if constexpr (expand) {
      static_assert(entries % 256 == 0 && sizeof(uint2) == 8);
      auto* lut = reinterpret_cast<uint2*>(dst);
      #pragma unroll
      for (int j = 0; j < entries / 256; ++j) {
        int i = tid + j * 256;
        uint32_t bytes;
        if constexpr (QT == 18) bytes = iq3xxs_grid[i];
        else if constexpr (QT == 21) bytes = iq3s_grid[i];
        else bytes = reinterpret_cast<const uint32_t*>(iq2s_grid)[i];
        half2v bias = {1024, 1024};
        lut[i] = {__builtin_bit_cast(uint32_t, magic_pair(bytes, 0) - bias),
                  __builtin_bit_cast(uint32_t, magic_pair(bytes, 1) - bias)};
      }
    } else {
      IqGridLds<QT>::load(dst, tid);
    }
  }
};

template <int QT>
__device__ __forceinline__ half8 quant_half8(uint32_t lo, uint32_t hi, _Float16 bd, int us = 0) {
  vu4 pairs;
  half2v scale = {bd, bd};
  _Float16 sc;
  if constexpr (QT == 11)
    sc = __builtin_bit_cast(_Float16, (uint16_t)(0x6400u | us)) - (_Float16)1056;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    half2v factor;
    if constexpr (QT == 42) {
      // Replicate the adjacent two-bit field 16 bits above the first.
      uint32_t code = ((lo | (lo << 14)) >> (4 * i)) & 0x00030003u;
      factor = __builtin_bit_cast(half2v, 0x64006400u | code) - (half2v){1025, 1025};
    } else {
      uint32_t bytes = i < 2 ? lo : hi;
      if constexpr (QT == 8) {
        factor = magic_pair(bytes ^ 0x80808080u, i & 1) - (half2v){1152, 1152};
      } else {
        // Both signed factors (including +0) must be formed before multiplying.
        factor = (magic_pair(bytes, i & 1) - (half2v){1028, 1028}) * (half2v){sc, sc};
      }
    }
    pairs[i] = __builtin_bit_cast(uint32_t, factor * scale);
  }
  return __builtin_bit_cast(half8, pairs);
}

__device__ __forceinline__ half8 iq1_half8(uint32_t grid, uint32_t s, bool neg, _Float16 bd) {
  _Float16 a = __builtin_bit_cast(_Float16, (uint16_t)(0x6401u | (s << 1))) - (_Float16)1024;
  _Float16 alpha = a * (_Float16)0.125f, bias = a * (_Float16)-130;
  uint32_t add = neg ? 0x07070707u : 0x09090909u;
  vu4 pairs;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t g = ((grid >> (i < 2 ? 0 : 4)) & 0x0f0f0f0fu);
    half2v m = magic_pair((g << 3) + add, i & 1);
    // Single rounding of (1024 + 8*g + 8 +/- 1) * a/8 - 130*a.
    half2v factor = __builtin_elementwise_fma(m, (half2v){alpha, alpha}, (half2v){bias, bias});
    pairs[i] = __builtin_bit_cast(uint32_t, factor * (half2v){bd, bd});
  }
  return __builtin_bit_cast(half8, pairs);
}

__device__ __forceinline__ half8 mask_half8(bool valid, half8 v) {
  return __builtin_bit_cast(half8, __builtin_bit_cast(vu4, v) & (0u - (uint32_t)valid));
}

// Decode only. Select an exact half factor and multiply by the FP32
// scale, preserving the sign of zero. The activation FMA stays separate.
template<int High>
__device__ __forceinline__ float mix_factor(uint32_t pair, float d) {
  float w;
  if constexpr (High)
    asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]"
        : "=v"(w) : "v"(pair), "v"(d));
  else
    asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[0,0,0] op_sel_hi:[1,0,0]"
        : "=v"(w) : "v"(pair), "v"(d));
  return w;
}

// The two subgroups share one pair of exact integer scale factors.
template<int Bias>
__device__ __forceinline__ float mix_scale(uint32_t bytes, int pair, int sub, float d) {
  half2v sc = magic_pair(bytes, pair) - (half2v){1024 + Bias, 1024 + Bias};
  uint32_t bits = __builtin_bit_cast(uint32_t, sc);
  return sub ? mix_factor<1>(bits, d) : mix_factor<0>(bits, d);
}

template<class Fn>
__device__ __forceinline__ void emit_factors(int u, half8 factors, float d, Fn&& fn) {
  vu4 pairs = __builtin_bit_cast(vu4, factors);
  float w[8];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    w[2*j] = mix_factor<0>(pairs[j], d);
    w[2*j+1] = mix_factor<1>(pairs[j], d);
  }
  fn(u, w);
}

// The half pair holds 1152 + q. Since d came from FP16, both 1152*d
// and (1152+q)*d are exact FP32 values. Subtract the bias in MIX.
template<class Fn>
__device__ __forceinline__ void emit_q8(int u, uint32_t lo, uint32_t hi, float d, Fn&& fn) {
  float w[8], bias = -1152.f * d;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    half2v factors = magic_pair((i < 2 ? lo : hi) ^ 0x80808080u, i & 1);
    uint32_t pair = __builtin_bit_cast(uint32_t, factors);
    asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[0,0,0] op_sel_hi:[1,0,0]"
        : "=v"(w[2*i]) : "v"(pair), "v"(d), "v"(bias));
    asm("v_fma_mix_f32 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]"
        : "=v"(w[2*i+1]) : "v"(pair), "v"(d), "v"(bias));
  }
  fn(u, w);
}

// One producer stripe covers ib = z, z+2, z+4, z+6. Only the fields for QT
// survive in registers. The common planes have identical addresses for both z.
struct LaneBlock {
  vu4 q0, q1, mask, indices, aux;
  vu2 pairs;
  uint32_t high, scales;
  uint16_t bd;
};

template <int QT, bool Stream = false>
__device__ __forceinline__ LaneBlock load_lane_r16(const uint16_t* g, int h, int c, int z) {
  LaneBlock b = {};
  int lane = 16 * h + c, C = 16 * z + c, Z = 32 * z + lane;
  if constexpr (QT == 11 || QT == 10) {
    b.q0 = Codes::load<Stream>(g, lane);
    b.q1 = Codes::load<Stream>(g, 32 + lane);
    if constexpr (QT == 11) {
      b.mask = Q3Mask::load<Stream>(g, lane);
      b.pairs = Q3Low::load<Stream>(g, c);
      b.high = Q3High::load<Stream>(g, c);
      b.bd = Q3D::load<Stream>(g, c);
    } else {
      b.pairs = Q2Scales::load<Stream>(g, C);
      b.scales = Q2D::load<Stream>(g, c);
    }
  } else if constexpr (QT == 8) {
    b.pairs = Q8Scales::load<Stream>(g, C);
  } else if constexpr (QT == 21 || QT == 18 || QT == 22) {
    b.indices = Codes::load<Stream>(g, Z);
    if constexpr (QT == 21) {
      b.pairs = I3Signs::load<Stream>(g, Z);
      b.high = I3High::load<Stream>(g, C);
      b.scales = I3Scales::load<Stream>(g, c);
      b.bd = I3D::load<Stream>(g, c);
    } else if constexpr (QT == 18) {
      b.aux = I3Aux::load<Stream>(g, C);
      b.bd = I3XxsD::load<Stream>(g, c);
    } else {
      b.pairs = I2Aux::load<Stream>(g, C);
      b.bd = I2D::load<Stream>(g, c);
    }
  }
  return b;
}

template <int QT, bool Packed, bool Stream = false, bool PerLane = false,
          bool ScaleLut = false, bool Gemv = false, typename Fn>
__device__ __forceinline__ void lane_ib_r16(const uint16_t* g, const LaneBlock& b, int j,
                                            int z, int h, int c, const uint32_t* grid,
                                            Fn&& fn, bool valid, uint2 lane_masks = {},
                                            uint32_t lane_scale_ab = 0) {
  int ib = 2 * j + z;
  uint16_t pair = (uint16_t)(b.pairs[j >> 1] >> (16 * (j & 1)));
  vu4 q;
  if constexpr (QT == 8) q = Codes::load<Stream>(g, 64 * j + 32 * z + 16 * h + c);
  if constexpr (QT == 11 || QT == 10) q = j < 2 ? b.q0 : b.q1;
  #pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    int u = 2 * ib + sub;
    if constexpr (QT == 8) {
      _Float16 d = __builtin_bit_cast(_Float16, pair);
      if constexpr (Packed) {
        fn(u, mask_half8(valid, quant_half8<8>(q[2 * sub], q[2 * sub + 1], d)));
      } else {
        emit_q8(u, q[2 * sub], q[2 * sub + 1], (float)d, fn);
      }
    } else if constexpr (QT == 11 || QT == 10) {
      int shift = 2 * (ib & 3);
      vu2 codes;
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        int i = 2 * sub + k;
        codes[k] = (q[i] >> shift) & 0x03030303u;
        if constexpr (QT == 11) codes[k] |= ((b.mask[i] >> ib) & 0x01010101u) << 2;
      }
      if constexpr (QT == 11 && Gemv && !Packed) {
        // Assemble four six-bit scales in byte positions. Stripe z selects
        // the adjacent pair for this ib, with the original FP32 multiplier.
        uint32_t low = b.pairs[j & 1] >> (4 * (j >> 1));
        uint32_t high = b.high >> (2 * j);
        uint32_t scales = (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4);
        float dl = mix_scale<32>(scales, z, sub, (float)__builtin_bit_cast(_Float16, b.bd));
        // Each byte is q + 4. Only the exact integers pass through FP16.
        vu4 factors;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          half2v values = magic_pair(codes[k / 2], k & 1) - (half2v){1028, 1028};
          factors[k] = __builtin_bit_cast(uint32_t, values);
        }
        emit_factors(u, __builtin_bit_cast(half8, factors), dl, fn);
      } else if constexpr (QT == 10 && Gemv && !Packed) {
        half2v dd = __builtin_bit_cast(half2v, b.scales);
        uint32_t sc = b.pairs[j >> 1];
        float dl = mix_scale<0>(sc & 0x0f0f0f0fu, j & 1, sub, (float)dd[0]);
        float ml = mix_scale<0>((sc >> 4) & 0x0f0f0f0fu, j & 1, sub, (float)dd[1]);
        float w[8];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
          uint32_t bytes = codes[k];
          // Keep the shared byte mask intact for four V_CVT_F32_UBYTEs.
#if defined(__AMDGCN__)
          __asm__("" : "+v"(bytes));
#endif
          #pragma unroll
          for (int i = 0; i < 4; ++i)
            w[4 * k + i] = dl * (float)(uint8_t)(bytes >> (8 * i)) - ml;
        }
        fn(u, w);
      } else if constexpr (QT == 11) {
        int pos = 8 * (2 * z + sub);
        uint32_t low = b.pairs[j & 1] >> (pos + 4 * (j >> 1));
        uint32_t high = b.high >> (pos + 2 * j);
        int us = (low & 15u) | ((high & 3u) << 4);
        _Float16 d = __builtin_bit_cast(_Float16, b.bd);
        if constexpr (Packed) {
          fn(u, mask_half8(valid, quant_half8<11>(codes[0], codes[1], d, us)));
        } else {
          float dl = (float)d * (float)(us - 32);
          float w[8];
          #pragma unroll
          for (int k = 0; k < 8; ++k)
            w[k] = dl * (float)((int)((codes[k / 4] >> (8 * (k & 3))) & 7u) - 4);
          fn(u, w);
        }
      } else {
        uint8_t sc = (uint8_t)(pair >> (8 * sub));
        half2v dd = __builtin_bit_cast(half2v, b.scales);
        float dl = (float)dd[0] * (float)(sc & 15u);
        float ml = (float)dd[1] * (float)(sc >> 4);
        float w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
          w[k] = dl * (float)((codes[k / 4] >> (8 * (k & 3))) & 3u) - ml;
        fn(u, w);
      }
    } else {
      int il = 2 * sub + h;
      uint32_t g0, g1, s;
      vu4 mag;
      uint8_t signs;
      if constexpr (QT == 22) {
        uint32_t qs = b.indices[j] >> (8 * sub);
        uint32_t idx = (qs & 255u) | ((pair << (8 - 2 * il)) & 0x300u);
        if constexpr (Packed) {
          uint64_t val = reinterpret_cast<const uint64_t*>(grid)[idx];
          g0 = (uint32_t)val;
          g1 = (uint32_t)(val >> 32);
        } else {
          mag = reinterpret_cast<const vu4*>(grid)[idx];
        }
        signs = (uint8_t)(qs >> 16);
        s = (pair >> (8 + 4 * sub)) & 15u;
      } else {
        uint16_t qp = (uint16_t)(b.indices[j] >> (16 * sub));
        uint32_t i0 = qp & 255u, i1 = qp >> 8;
        if constexpr (QT == 21) {
          // Share one lane shift across the stripe to free VGPRs for the scale LUT.
          uint32_t high = ScaleLut ? (b.high >> (2 * h)) >> (8 * j + 4 * sub)
                                   : b.high >> (8 * j + 2 * il);
          i0 |= (high & 1u) << 8;
          i1 |= (high & 2u) << 7;
          signs = (uint8_t)(pair >> (8 * sub));
          s = b.scales >> (4 * ib);
          if constexpr (!ScaleLut) s &= 15u; // permlane reads only the low nibble
        } else {
          signs = iq2xs_signs_alu((b.aux[j] >> (7 * il)) & 127u);
          s = b.aux[j] >> 28;
        }
        if constexpr (Packed) {
          g0 = grid[i0];
          g1 = grid[i1];
        } else {
          const auto* lut = reinterpret_cast<const uint2*>(grid);
          uint2 lo = lut[i0], hi = lut[i1];
          mag = {lo.x, lo.y, hi.x, hi.y};
        }
      }
      _Float16 bd = __builtin_bit_cast(_Float16, b.bd);
      if constexpr (Packed) {
        auto d = iq_scale_r16<QT, ScaleLut>(bd, s, lane_scale_ab);
        fn(u, mask_half8(valid, iq_half8_r16<PerLane>(d, g0, g1, signs, lane_masks)));
      } else {
        vu4 signed_mag = mag ^ gather_iq_sign_masks(signs, lane_masks);
        float d = iq_scale_r16<QT>((float)bd, s);
        float w[8];
        // Decode1: only src0 is FP16. Select each half in place and use FP32
        // neg(0) so a negative zero product keeps its sign.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[0,0,0] op_sel_hi:[1,0,0]"
              : "=v"(w[2 * i]) : "v"(signed_mag[i]), "v"(d));
          asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]"
              : "=v"(w[2 * i + 1]) : "v"(signed_mag[i]), "v"(d));
        }
        fn(u, w);
      }
    }
  }
}

// Lane-major readers here always consume the full superblock. Interleave
// the two stripes so the FP32 dot and the WMMA chain visit u=0..15 in order.
template <int QT, bool Packed = false, bool ScaleFirst = false, bool Gemv = false,
          bool Table = false, bool PerLane = false, bool ScaleLut = false, typename Fn>
__device__ __forceinline__ void for_each_u_r16(const uint16_t* __restrict__ sb_u16,
                                               int u_begin, int u_end, int h, int c,
                                               const uint32_t* __restrict__ grid_lds,
                                               Fn&& fn, bool valid = true, uint2 lane_masks = {},
                                               uint32_t lane_scale_ab = 0) {
  static_assert(!ScaleLut || (Packed && PerLane));
  if constexpr (lane_r16<QT>) {
    // The scheduler may overlap more independent loads in GEMV. Keep
    // the original order of all 16 fragments and their FP32 dot products.
    // IQ2_S keeps the default cache policy for its long rows.
    constexpr bool stream = Gemv && QT != 22;
    constexpr bool wide = Gemv && (QT == 10 || QT == 11 || QT == 21);
    LaneBlock even = load_lane_r16<QT, stream>(sb_u16, h, c, 0);
    LaneBlock odd  = load_lane_r16<QT, stream>(sb_u16, h, c, 1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      lane_ib_r16<QT, Packed, stream, PerLane, ScaleLut, Gemv>(
          sb_u16, even, j, 0, h, c, grid_lds, fn, valid, lane_masks, lane_scale_ab);
      if constexpr (!Gemv && (Packed || !GemvGridLds<QT>::expand)) __builtin_amdgcn_sched_barrier(0);
      lane_ib_r16<QT, Packed, stream, PerLane, ScaleLut, Gemv>(
          sb_u16, odd, j, 1, h, c, grid_lds, fn, valid, lane_masks, lane_scale_ab);
      if (!wide || (j & 1)) __builtin_amdgcn_sched_barrier(0);
    }
  } else if constexpr (QT == 42 && Packed) {
    // Two fragments per K32 producer, four per 18-byte block.
    #pragma unroll 2
    for (int u = u_begin; u < u_end; u += 2) {
      int boff = (u >> 2) * 18;
      const uint16_t* block = sb_u16;
      if constexpr (ScaleFirst) {
        // In the direct pipeline, reuse one R16 block base for the scale and
        // both codes. Issue the scale first so it needs no third VMEM wait.
        block += (boff >> 1) * 16;
        boff = 0;
      }
      _Float16 d = __builtin_bit_cast(_Float16, rd_u16_r16(block, boff, c));
      if constexpr (ScaleFirst) __builtin_amdgcn_sched_barrier(0);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        int off = boff + 2 + 4 * ((u & 3) + sub) + 2 * h;
        uint16_t bits = rd_u16_r16(block, off, c);
        fn(u + sub, mask_half8(valid, quant_half8<42>(bits, 0, d)));
      }
    }
  } else if constexpr (QT == 42) { // Q2_0: 4 blocks x 18 B
    // GEMV consumes the entire block. The other callers can use a subrange.
    #pragma clang loop unroll_count(Gemv ? 16 : 1)
    for (int u = u_begin; u < u_end; u++) {
      int ib = u >> 2;
      int boff = ib * 18;
      int off = ((u & 3) << 4) + (h << 3);
      float d = rd_f16_r16(sb_u16, boff, c);
      uint16_t b01 = rd_u16_r16<Gemv>(sb_u16, boff + 2 + (off >> 2), c);
      float w[8];
      #pragma unroll
      for (int j = 0; j < 8; j++) {
        w[j] = (float)((int)((b01 >> (2 * j)) & 3u) - 1) * d;
      }
      fn(u, w);
    }
  } else if constexpr (QT == 12) { // Q4_K: 144 B
    float dall = rd_f16_r16(sb_u16, 0, c);
    float dmin = rd_f16_r16(sb_u16, 2, c);
    #pragma clang loop unroll_count(Gemv ? 8 : 1)
    for (int ib = u_begin >> 1; ib < (u_end >> 1); ib++) {
      int il = ib >> 1;
      int hi32 = ib & 1;
      int is = ib;
      uint8_t sc, m;
      if (is < 4) {
        sc = rd_u8_r16(sb_u16, 4 + is, c) & 63u;
        m  = rd_u8_r16(sb_u16, 4 + is + 4, c) & 63u;
      } else {
        uint8_t b4 = rd_u8_r16(sb_u16, 4 + is + 4, c);
        sc = (b4 & 0xFu) | ((rd_u8_r16(sb_u16, 4 + is - 4, c) >> 6) << 4);
        m  = (b4 >> 4)   | ((rd_u8_r16(sb_u16, 4 + is, c)     >> 6) << 4);
      }
      float dl = dall * sc, ml = dmin * m;
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int qbase = 16 + 32 * il + (sub << 4) + (h << 3);
        float w[8];
        if (hi32 == 0) {
          #pragma unroll
          for (int j = 0; j < 4; j++) {
            uint16_t qp = rd_u16_r16<Gemv>(sb_u16, qbase + 2 * j, c);
            w[2 * j + 0] = dl * (float)(qp & 0xFu) - ml;
            w[2 * j + 1] = dl * (float)((qp >> 8) & 0xFu) - ml;
          }
        } else {
          #pragma unroll
          for (int j = 0; j < 4; j++) {
            uint16_t qp = rd_u16_r16<Gemv>(sb_u16, qbase + 2 * j, c);
            w[2 * j + 0] = dl * (float)((qp >> 4) & 0xFu) - ml;
            w[2 * j + 1] = dl * (float)(qp >> 12) - ml;
          }
        }
        fn(ib * 2 + sub, w);
      }
    }
  } else if constexpr (QT == 13) { // Q5_K: 176 B
    float dall = rd_f16_r16(sb_u16, 0, c);
    float dmin = rd_f16_r16(sb_u16, 2, c);
    #pragma unroll 1
    for (int ib = u_begin >> 1; ib < (u_end >> 1); ib++) {
      int il = ib >> 1;
      int hi32 = ib & 1;
      int is = ib;
      uint8_t sc, m;
      if (is < 4) {
        sc = rd_u8_r16(sb_u16, 4 + is, c) & 63u;
        m  = rd_u8_r16(sb_u16, 4 + is + 4, c) & 63u;
      } else {
        uint8_t b4 = rd_u8_r16(sb_u16, 4 + is + 4, c);
        sc = (b4 & 0xFu) | ((rd_u8_r16(sb_u16, 4 + is - 4, c) >> 6) << 4);
        m  = (b4 >> 4)   | ((rd_u8_r16(sb_u16, 4 + is, c)     >> 6) << 4);
      }
      float dl = dall * sc, ml = dmin * m;
      uint8_t hm = (uint8_t)(1u << ib);
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int off = (sub << 4) + (h << 3);
        int qbase = 48 + 32 * il + off;
        int hbase = 16 + off;
        float w[8];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          uint16_t qp = rd_u16_r16(sb_u16, qbase + 2 * j, c);
          uint16_t hp = rd_u16_r16(sb_u16, hbase + 2 * j, c);
          uint32_t q0 = hi32 ? ((qp >> 4) & 0xFu) : (qp & 0xFu);
          uint32_t q1 = hi32 ? (qp >> 12) : ((qp >> 8) & 0xFu);
          w[2 * j + 0] = dl * (float)(q0 + ((hp & hm) ? 16u : 0u)) - ml;
          w[2 * j + 1] = dl * (float)(q1 + (((hp >> 8) & hm) ? 16u : 0u)) - ml;
        }
        fn(ib * 2 + sub, w);
      }
    }
  } else if constexpr (QT == 14) { // Q6_K: 210 B
    float d_all = rd_f16_r16(sb_u16, 208, c);
    #pragma unroll 1
    for (int u = u_begin; u < u_end; u++) {
      int ip = u >> 3;
      int qidx = (u >> 1) & 3;
      int l0 = ((u & 1) << 4) + (h << 3);
      int is = 8 * ip + 2 * qidx + (l0 >> 4);
      float dl = d_all * (float)(int8_t)rd_u8_r16(sb_u16, 192 + is, c);
      int qbase = 64 * ip + ((qidx & 1) ? 32 : 0) + l0;
      int hbase = 128 + 32 * ip + l0;
      int qshift = 2 * qidx;
      int lo_shift = (qidx >= 2) ? 4 : 0;
      float w[8];
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        uint16_t qp = rd_u16_r16(sb_u16, qbase + 2 * j, c);
        uint16_t hp = rd_u16_r16(sb_u16, hbase + 2 * j, c);
        int q0 = (int)((((qp & 0xFFu) >> lo_shift) & 0xFu) | ((((hp & 0xFFu) >> qshift) & 3u) << 4)) - 32;
        int q1 = (int)((((qp >> 8) >> lo_shift) & 0xFu) | ((((hp >> 8) >> qshift) & 3u) << 4)) - 32;
        w[2 * j + 0] = dl * (float)q0;
        w[2 * j + 1] = dl * (float)q1;
      }
      fn(u, w);
    }
  } else if constexpr (QT == 16) { // IQ2_XXS: 66 B (2 KB LDS grid)
    const uint64_t* gl = reinterpret_cast<const uint64_t*>(grid_lds);
    auto bd = iq_bd_r16<Packed>(sb_u16, c);
    const int ib_begin = u_begin >> 1;
    const int ib_end = PerLane ? ib_begin + ((u_end - u_begin) >> 1) : u_end >> 1;
    #pragma clang loop unroll_count(Gemv ? 8 : 2)
    for (int ib = ib_begin; ib < ib_end; ib++) {
      int q2b = 2 + 8 * ib;
      uint16_t qw0 = rd_u16_r16<Gemv>(sb_u16, q2b + 0, c);
      uint16_t qw1 = rd_u16_r16<Gemv>(sb_u16, q2b + 2, c);
      uint32_t aux32 = (uint32_t)rd_u16_r16<Gemv>(sb_u16, q2b + 4, c) |
                       ((uint32_t)rd_u16_r16<Gemv>(sb_u16, q2b + 6, c) << 16);
      auto d = iq_scale_r16<QT, ScaleLut>(bd, aux32 >> 28, lane_scale_ab);
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int il = (sub << 1) | h;
        uint16_t qw = sub ? qw1 : qw0;
        uint8_t qidx = h ? (uint8_t)(qw >> 8) : (uint8_t)(qw & 0xFFu);
        uint64_t gval = gl[qidx];
        uint32_t g0 = (uint32_t)gval;
        uint32_t g1 = (uint32_t)(gval >> 32);
        uint8_t signs = iq2xs_signs_alu((aux32 >> (7 * il)) & 127u);
        if constexpr (Packed && PerLane) {
          fn(ib * 2 + sub, mask_half8(valid, iq_half8_r16<true>(d, g0, g1, signs, lane_masks)));
        } else if constexpr (Packed) {
          fn(ib * 2 + sub, valid ? iq_half8_r16<false>(d, g0, g1, signs, lane_masks) : (half8){});
        } else {
          float w[8];
          #pragma unroll
          for (int j = 0; j < 4; j++) {
            w[j]     = apply_sign_bit(d * (float)((g0 >> (8 * j)) & 0xFFu), (signs >> j) & 1u);
            w[j + 4] = apply_sign_bit(d * (float)((g1 >> (8 * j)) & 0xFFu), (signs >> (j + 4)) & 1u);
          }
          fn(ib * 2 + sub, w);
        }
      }
    }
  } else if constexpr (QT == 17) { // IQ2_XS: 74 B (4 KB LDS grid)
    const uint64_t* gl = reinterpret_cast<const uint64_t*>(grid_lds);
    auto bd = iq_bd_r16<Packed>(sb_u16, c);
    const int ib_begin = u_begin >> 1;
    const int ib_end = PerLane ? ib_begin + ((u_end - u_begin) >> 1) : u_end >> 1;
    #pragma clang loop unroll_count(Gemv ? 8 : 2)
    for (int ib = ib_begin; ib < ib_end; ib++) {
      uint8_t scb = rd_u8_r16(sb_u16, 66 + ib, c);
      uint16_t q2_0 = rd_u16_r16<Gemv>(sb_u16, 2 + 8 * ib + 2 * h, c);
      uint16_t q2_1 = rd_u16_r16<Gemv>(sb_u16, 2 + 8 * ib + 2 * (2 + h), c);
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        uint16_t q2 = sub ? q2_1 : q2_0;
        uint64_t gval = gl[q2 & 511u];
        uint32_t g0 = (uint32_t)gval;
        uint32_t g1 = (uint32_t)(gval >> 32);
        uint32_t s = scb >> (4 * sub);
        if constexpr (!ScaleLut) s &= 15u; // permlane reads only the low nibble
        auto d = iq_scale_r16<QT, ScaleLut>(bd, s, lane_scale_ab);
        uint8_t signs = iq2xs_signs_alu(q2 >> 9);
        if constexpr (Packed && PerLane) {
          fn(ib * 2 + sub, mask_half8(valid, iq_half8_r16<true>(d, g0, g1, signs, lane_masks)));
        } else if constexpr (Packed) {
          fn(ib * 2 + sub, valid ? iq_half8_r16<false>(d, g0, g1, signs, lane_masks) : (half8){});
        } else {
          float w[8];
          #pragma unroll
          for (int j = 0; j < 4; j++) {
            w[j]     = apply_sign_bit(d * (float)((g0 >> (8 * j)) & 0xFFu), (signs >> j) & 1u);
            w[j + 4] = apply_sign_bit(d * (float)((g1 >> (8 * j)) & 0xFFu), (signs >> (j + 4)) & 1u);
          }
          fn(ib * 2 + sub, w);
        }
      }
    }
  } else if constexpr (QT == 19) { // IQ1_S: 50 B (8 KB LDS grid!)
    auto bd = iq_bd_r16<Packed>(sb_u16, c);
    #pragma clang loop unroll_count(Gemv ? 8 : 2)
    for (int ib = u_begin >> 1; ib < (u_end >> 1); ib++) {
      uint16_t qhb = rd_u16_r16<Gemv>(sb_u16, 34 + 2 * ib, c);
      uint16_t qw0 = rd_u16_r16<Gemv>(sb_u16, 2 + 4 * ib + 0, c);
      uint16_t qw1 = rd_u16_r16<Gemv>(sb_u16, 2 + 4 * ib + 2, c);
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        int il = (sub << 1) | h;
        uint16_t qw = sub ? qw1 : qw0;
        uint8_t qsb = h ? (uint8_t)(qw >> 8) : (uint8_t)(qw & 0xFFu);
        uint32_t g0 = grid_lds[(uint32_t)qsb | ((((uint32_t)qhb >> (3 * il)) & 7u) << 8)];
        if constexpr (Packed) {
          fn(ib * 2 + sub, valid ? iq1_half8(g0, (qhb >> 12) & 7u, qhb & 0x8000u, bd) : (half8){});
        } else if constexpr (Gemv) {
          // Odd scale * (grid - 1 +/- 1/8) is an exact half. Only the
          // final multiply includes the GGUF block scale.
          half8 f = iq1_half8(g0, (qhb >> 12) & 7u, qhb & 0x8000u, (_Float16)1);
          emit_factors(2 * ib + sub, f, (float)bd, fn);
        } else {
          float delta = (qhb & 0x8000u) ? (-1.f - IQ1S_DELTA) : (-1.f + IQ1S_DELTA);
          float d = bd * (float)(2 * ((qhb >> 12) & 7u) + 1);
          uint32_t g1 = (g0 >> 4) & 0x0f0f0f0fu;
          g0 &= 0x0f0f0f0fu;
          float w[8];
          #pragma unroll
          for (int j = 0; j < 4; j++) {
            w[j]     = d * ((float)((g0 >> (8 * j)) & 0xFFu) + delta);
            w[j + 4] = d * ((float)((g1 >> (8 * j)) & 0xFFu) + delta);
          }
          fn(ib * 2 + sub, w);
        }
      }
    }
  } else if constexpr (QT == 29) { // IQ1_M: 56 B (8 KB LDS grid!)
    uint16_t sc0 = rd_u16_r16<Gemv>(sb_u16, 48, c), sc1 = rd_u16_r16<Gemv>(sb_u16, 50, c);
    uint16_t sc2 = rd_u16_r16<Gemv>(sb_u16, 52, c), sc3 = rd_u16_r16<Gemv>(sb_u16, 54, c);
    uint16_t u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
    _Float16 bd = __builtin_bit_cast(_Float16, u16);
    #pragma clang loop unroll_count(Gemv ? 8 : 2)
    for (int ib = u_begin >> 1; ib < (u_end >> 1); ib++) {
      uint16_t qh_pair = rd_u16_r16<Gemv>(sb_u16, 32 + 2 * ib, c);
      uint16_t qw0 = rd_u16_r16<Gemv>(sb_u16, 4 * ib + 0, c);
      uint16_t qw1 = rd_u16_r16<Gemv>(sb_u16, 4 * ib + 2, c);
      uint16_t scw = (ib < 2) ? sc0 : (ib < 4) ? sc1 : (ib < 6) ? sc2 : sc3;
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {
        uint8_t qhb = sub ? (uint8_t)(qh_pair >> 8) : (uint8_t)(qh_pair & 0xFFu);
        uint16_t qw = sub ? qw1 : qw0;
        uint8_t qsb = h ? (uint8_t)(qw >> 8) : (uint8_t)(qw & 0xFFu);
        int ib16_mod4 = ((ib & 1) << 1) | sub;
        uint32_t g0 = grid_lds[(uint32_t)qsb | ((((uint32_t)qhb >> (4 * h)) & 7u) << 8)];
        if constexpr (Packed) {
          uint32_t s = (scw >> (3 * ib16_mod4)) & 7u;
          fn(ib * 2 + sub, valid ? iq1_half8(g0, s, qhb & (8u << (4 * h)), bd) : (half8){});
        } else if constexpr (Gemv) {
          // Odd scale * (grid - 1 +/- 1/8) is an exact half. Only the
          // final multiply includes the GGUF block scale.
          half8 f = iq1_half8(g0, (scw >> (3 * ib16_mod4)) & 7u, qhb & (8u << (4 * h)), (_Float16)1);
          emit_factors(2 * ib + sub, f, (float)bd, fn);
        } else {
          float d = (float)bd * (float)(2 * ((scw >> (3 * ib16_mod4)) & 7u) + 1);
          float delta = (qhb & (0x08u << (4 * h))) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);
          uint32_t g1 = (g0 >> 4) & 0x0f0f0f0fu;
          g0 &= 0x0f0f0f0fu;
          float w[8];
          #pragma unroll
          for (int j = 0; j < 4; j++) {
            w[j]     = d * ((float)((g0 >> (8 * j)) & 0xFFu) + delta);
            w[j + 4] = d * ((float)((g1 >> (8 * j)) & 0xFFu) + delta);
          }
          fn(ib * 2 + sub, w);
        }
      }
    }
  } else if constexpr (QT == 23 && Table) {
    const float bd = rd_f16_r16(sb_u16, 0, c);
    const uint32_t sh = rd_u16_r16(sb_u16, 2, c);
    const uint32_t sl = rd_u16_r16(sb_u16, 4, c) | ((uint32_t)rd_u16_r16(sb_u16, 6, c) << 16);
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
      int ls = ((sl >> (4 * ib)) & 15u) | (((sh >> (2 * ib)) & 3u) << 4);
      uint16_t q[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) q[j] = rd_u16_r16(sb_u16, 8 + 16*ib + 8*h + 2*j, c);
      half8 lo, hi;
      v16::iq4_fragments(reinterpret_cast<const v16::H2*>(grid_lds), q, bd * (ls - 32), lo, hi);
      fn(2 * ib, lo);
      fn(2 * ib + 1, hi);
      if (ib & 1) __builtin_amdgcn_sched_barrier(0);
    }
  } else if constexpr (QT == 23) { // IQ4_XS: 136 B, paired GEMV table or scalar WMMA table
    const float* lut = reinterpret_cast<const float*>(grid_lds);
    float bd = rd_f16_r16(sb_u16, 0, c);
    // Cache the IQ4_XS scale words. In decode, stream the first of each
    // pair of adjacent 32-byte planes and cache the second. Streaming
    // both increased video memory reads on the 202,048-row output head.
    uint16_t sh = rd_u16_r16(sb_u16, 2, c);
    uint16_t sl01 = rd_u16_r16(sb_u16, 4, c);
    uint16_t sl23 = rd_u16_r16(sb_u16, 6, c);
    #pragma clang loop unroll_count(Gemv ? 8 : 1)
    for (int ib = u_begin >> 1; ib < (u_end >> 1); ib++) {
      uint16_t slw = (ib < 4) ? sl01 : sl23;
      int ls = (int)(((slw >> (4 * (ib & 3))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
      float d = bd * (float)(ls - 32);
      int qbase = 8 + 16 * ib + (h << 3);
      uint16_t qp0 = rd_u16_r16<Gemv>(sb_u16, qbase + 0, c);
      uint16_t qp1 = rd_u16_r16(sb_u16, qbase + 2, c);
      uint16_t qp2 = rd_u16_r16<Gemv>(sb_u16, qbase + 4, c);
      uint16_t qp3 = rd_u16_r16(sb_u16, qbase + 6, c);
      if constexpr (Gemv) {
        // Low nibbles precede high nibbles in K. Fetch each byte once,
        // select its half in MIX and leave both FP32 FMA chains ordered.
        uint16_t qp[4] = {qp0, qp1, qp2, qp3};
        float lo[8], hi[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t pair = grid_lds[(qp[j >> 1] >> (8 * (j & 1))) & 255];
          lo[j] = mix_factor<0>(pair, d);
          hi[j] = mix_factor<1>(pair, d);
        }
        fn(ib * 2, lo);
        fn(ib * 2 + 1, hi);
        // Bound the live code and activation loads to keep the head under 96 VGPRs.
        if (ib == 3) __builtin_amdgcn_sched_barrier(0);
      } else {
        float wlo[8] = {
          d * lut[qp0 & 0xFu], d * lut[(qp0 >> 8) & 0xFu],
          d * lut[qp1 & 0xFu], d * lut[(qp1 >> 8) & 0xFu],
          d * lut[qp2 & 0xFu], d * lut[(qp2 >> 8) & 0xFu],
          d * lut[qp3 & 0xFu], d * lut[(qp3 >> 8) & 0xFu]
        };
        fn(ib * 2 + 0, wlo);
        float whi[8] = {
          d * lut[(qp0 >> 4) & 0xFu], d * lut[qp0 >> 12],
          d * lut[(qp1 >> 4) & 0xFu], d * lut[qp1 >> 12],
          d * lut[(qp2 >> 4) & 0xFu], d * lut[qp2 >> 12],
          d * lut[(qp3 >> 4) & 0xFu], d * lut[qp3 >> 12]
        };
        fn(ib * 2 + 1, whi);
      }
    }
  }
}

__device__ __forceinline__ half8 floats_to_half8(const float w[8]) {
  half8 A;
  #pragma unroll
  for (int j = 0; j < 8; j++) A[j] = (_Float16)w[j];
  return A;
}

template <int QT>
inline constexpr bool packed_wmma_r16 = QT == 21 || QT == 18 || QT == 22 || QT == 17 || QT == 16 ||
                                        QT == 11 || QT == 8 || QT == 42 || QT == 19 || QT == 29;

// Guard each conversion at its point of use. Packed fragments are already
// zero for invalid rows. Keeping the FP32 conversion here preserves fallback codegen.
__device__ __forceinline__ half8 wmma_half8_r16(bool valid, const float w[8]) {
  return valid ? floats_to_half8(w) : (half8){};
}
__device__ __forceinline__ half8 wmma_half8_r16(bool, half8 w) { return w; }

// Decode shares only the IQ table. Prefill also shares Ash between waves.
__device__ __forceinline__ __attribute__((convergent)) void pre64_lds_barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// =========================================================================
// 1b. Coalesced Decode1 GEMV on W_r16 (64 or 128 rows/block, 16 rows/wave32)
//     FP32 dequant and ordered FMA, with hoisted headers and LDS IQ tables.
// =========================================================================
template <int QT>
__device__ __forceinline__ void ggml_gemv_r16_sk_impl(const float* __restrict__ x,
                                                      const uint8_t* __restrict__ w,
                                                      float* __restrict__ y,
                                                      int rows, int K, int nsk,
                                                      int group, int sk) {
  __shared__ alignas(16) uint32_t grid_lds[GemvGridLds<QT>::WORDS];
  constexpr int N16 = sb256_bytes<QT>() >> 1;
  int tid = threadIdx.x;
  if constexpr (GemvGridLds<QT>::WORDS > 1) {
    // The loaders expect logical thread IDs 0..255. With four waves,
    // each thread supplies its partner's words before the LDS barrier.
    GemvGridLds<QT>::load(grid_lds, tid);
    if (blockDim.x == 128) GemvGridLds<QT>::load(grid_lds, tid + 128);
    pre64_lds_barrier();
  }
  int warp = tid >> 5;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int rb = group * (blockDim.x >> 5) + warp;
  int row = rb * 16 + c;
  constexpr bool per_lane = GemvGridLds<QT>::expand;
  // R16 weights are padded to 16 rows. Keep every source lane in a tail wave
  // active for the gathers and guard the output store below.
  if ((per_lane ? rb * 16 : row) >= rows) return;
  const uint2 lane_masks = per_lane ? nibble_mask(c) : uint2{};

  int nsb = K >> 8;
  int sb0 = (sk * nsb) / nsk;
  int sb1 = ((sk + 1) * nsb) / nsk;

  const uint16_t* wrb = reinterpret_cast<const uint16_t*>(w) + (int64_t)rb * nsb * N16 * 16;
  float acc = 0.f;
  for (int sb = sb0; sb < sb1; sb++) {
    const uint16_t* sb_u16 = wrb + (int64_t)sb * N16 * 16;
    const float* xsb = x + (sb << 8);
    for_each_u_r16<QT, false, false, true, false, per_lane>(sb_u16, 0, 16, h, c, grid_lds, [&](int u, const float wv[8]) {
      int k0 = u * 16 + h * 8;
      float4 x0 = *(const float4*)(xsb + k0);
      float4 x1 = *(const float4*)(xsb + k0 + 4);
      acc = fmaf(wv[0], x0.x, acc);
      acc = fmaf(wv[1], x0.y, acc);
      acc = fmaf(wv[2], x0.z, acc);
      acc = fmaf(wv[3], x0.w, acc);
      acc = fmaf(wv[4], x1.x, acc);
      acc = fmaf(wv[5], x1.y, acc);
      acc = fmaf(wv[6], x1.z, acc);
      acc = fmaf(wv[7], x1.w, acc);
    }, true, lane_masks);
  }
  // The same output row occupies matching lanes in the two wave32 halves.
  acc += attn_xor16(acc);
  if (h == 0 && (!per_lane || row < rows)) {
    y[(int64_t)sk * rows + row] = acc;
  }
}

// One workgroup computes one existing split of either Q/gate or its Q8_0
// partner K/V. Both use the same input and disjoint FP32 partial buffers.
// Keep the original row assignment, reduction order and split boundaries.
template<int QT>
__device__ __forceinline__ void raw_project_pair(const float* x, const uint8_t* w, const uint8_t* w8,
                                                 float* y, float* y8) {
  constexpr int q_groups = Q_DIM / 128, kv_groups = KV_DIM / 128;
  constexpr int q_splits = 4, kv_splits = 26;
  int g = blockIdx.x;
  if (g < q_groups * q_splits) {
    ggml_gemv_r16_sk_impl<QT>(x, w, y, Q_DIM, H_DIM, q_splits, g % q_groups, g / q_groups);
  } else {
    g -= q_groups * q_splits;
    ggml_gemv_r16_sk_impl<8>(x, w8, y8, KV_DIM, H_DIM, kv_splits, g % kv_groups, g / kv_groups);
  }
}

// =========================================================================
// 2. Coalesced Verify16 GEMM (2 <= T <= 16) on W_r16: ZERO Wsh, ZERO Red!
//    Double-buffered Xsh[2][16*264] (16.9KB) + LDS IQ LUTs (0-8KB):
//    1 barrier/sb, overlapped Xh global loads with WMMA + dequant!
// =========================================================================
template <int QT, bool Full = false>
__device__ __forceinline__ void ggml_gemm_v16_sk_impl(const _Float16* __restrict__ xh,
                                                      const uint8_t* __restrict__ w,
                                                      float* __restrict__ y,
                                                      int T, int rows, int K, int nsk) {
  __shared__ alignas(16) _Float16 Xsh[2][16 * 264];
  constexpr bool per_lane = Full && (QT == 16 || QT == 17 || QT == 18 || QT == 21 || QT == 22);
  constexpr bool scale_lut = per_lane;
  __shared__ alignas(16) uint32_t grid_lds[IqGridLds<QT>::WORDS];
  constexpr int N16 = sb256_bytes<QT>() >> 1;

  int tid = threadIdx.x;
  if constexpr (IqGridLds<QT>::WORDS > 1) {
    IqGridLds<QT>::load(grid_lds, tid);
  }
  int warp = tid >> 5;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  const uint2 lane_masks = per_lane ? nibble_mask(c) : uint2{};
  const uint32_t lane_scale_ab = make_lane_scale_ab<QT, scale_lut>(c);
  int rb = blockIdx.x * 8 + warp;
  int row = rb * 16 + c;
  bool rowok = Full || row < rows;

  int nsb = K >> 8;
  int sk = (int)blockIdx.z;
  int sb0 = (sk * nsb) / nsk;
  int sb1 = ((sk + 1) * nsb) / nsk;
  if (sb0 >= sb1) return;

  const uint16_t* wrb = reinterpret_cast<const uint16_t*>(w) + (int64_t)(rowok ? rb : 0) * nsb * N16 * 16;
  float8 acc = {};

  int tok0 = tid >> 5;
  int tok1 = (tid + 256) >> 5;
  int k8_0 = (tid & 31) << 3;
  int k8_1 = ((tid + 256) & 31) << 3;

  auto load_x = [&](int sb_idx, int buf) {
    int kb = sb_idx << 8;
    uint4 v0 = (Full || tok0 < T) ? *(const uint4*)(xh + (int64_t)tok0 * K + kb + k8_0) : (uint4){0, 0, 0, 0};
    uint4 v1 = (Full || tok1 < T) ? *(const uint4*)(xh + (int64_t)tok1 * K + kb + k8_1) : (uint4){0, 0, 0, 0};
    *(uint4*)&Xsh[buf][tok0 * 264 + k8_0] = v0;
    *(uint4*)&Xsh[buf][tok1 * 264 + k8_1] = v1;
  };

  load_x(sb0, 0);
  if constexpr (!Full) __syncthreads();

  for (int sb = sb0; sb < sb1; sb++) {
    // Publish X and the IQ tables before their first read. On subsequent
    // trips this also retires all readers of the bank about to be refilled.
    // No barrier follows the final WMMA, even on single-block K/V splits.
    if constexpr (Full) pre64_lds_barrier();
    int buf = (sb - sb0) & 1;
    if (sb + 1 < sb1) load_x(sb + 1, buf ^ 1);
    const uint16_t* sb_u16 = wrb + (int64_t)sb * N16 * 16;
    for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, false, per_lane, scale_lut>(
        sb_u16, 0, 16, h, c, grid_lds, [&](int u, auto wv) {
      half8 A = wmma_half8_r16(rowok, wv);
      half8 B = *(const half8*)&Xsh[buf][c * 264 + u * 16 + h * 8];
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A, acc);
      if constexpr (lane_r16<QT>) {
        // Pin the dependency chain after each pair. Otherwise LLVM can sink
        // all 16 WMMAs past the row guards and keep every A and B live.
        if (u & 1) asm volatile("" : "+v"(acc));
      }
      // Limit overlap between dequant fragments while both sign-mask VGPRs are live.
      if constexpr (Full && QT == 21) {
        __builtin_amdgcn_sched_barrier(0);
      } else if constexpr (per_lane && !lane_r16<QT>) {
        if (u & 1) __builtin_amdgcn_sched_barrier(0);
      }
    }, rowok, lane_masks, lane_scale_ab);
    if constexpr (!Full) __syncthreads();
  }

  if (rowok) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int tok = h * 8 + i;
      if (Full || tok < T) y[((int64_t)sk * T + tok) * rows + row] = acc[i];
    }
  }
}

// These two full-width producers share the 256-thread X load. Only IQ4_XS
// stages a codebook. K/V has exactly one K256 per split and needs one bank.
template<int QT>
__device__ __forceinline__ void gemm_v16_paired(const _Float16* __restrict__ xh,
    const uint8_t* __restrict__ w, float* __restrict__ y, int rows, int K, int nsk,
    const uint8_t* wv = nullptr, float* yv = nullptr) {
  static_assert(QT == 8 || QT == 23);
  constexpr bool PairKV = QT == 8;
  constexpr int N16 = sb256_bytes<QT>() >> 1;
  __shared__ alignas(16) _Float16 Xsh[PairKV ? 1 : 2][16 * 264];
  __shared__ alignas(16) uint32_t grid_lds[PairKV ? 1 : 256];
  int tid = threadIdx.x;
  if constexpr (!PairKV)
    reinterpret_cast<v16::H2*>(grid_lds)[tid] = v16::iq4_pair(tid, kvalues_iq4nl);

  int warp = tid >> 5, lane = tid & 31;
  int c = lane & 15, h = lane >> 4;
  const bool value = PairKV && warp >= 4;
  int rb = PairKV ? blockIdx.x * 4 + (warp & 3) : blockIdx.x * 8 + warp;
  int row = rb * 16 + c;
  // The IQ4_XS head ends in four whole waves. Other waves read a legal
  // record and participate in every barrier, suppressing only their stores.
  bool rowok = PairKV || row < rows;
  int nsb = K >> 8, sk = blockIdx.z;
  auto boundary = [&](int s) {
    if constexpr (PairKV) return s;
    return (s * nsb) >> __builtin_ctz(nsk);  // IQ4_XS dispatch requires 1, 2 or 4
  };
  int sb0 = boundary(sk), sb1 = boundary(sk + 1);
  if (sb0 >= sb1) return;
  const uint16_t* wrb = reinterpret_cast<const uint16_t*>(value ? wv : w) +
                        (int64_t)(rowok ? rb : 0) * nsb * N16 * 16;
  float8 acc = {};
  int tok0 = tid >> 5;
  int tok1 = (tid + 256) >> 5;
  int k8_0 = (tid & 31) << 3;
  int k8_1 = ((tid + 256) & 31) << 3;
  auto load_x = [&](int sb, int buf) {
    int kb = sb << 8;
    uint4 v0 = *(const uint4*)(xh + (int64_t)tok0 * K + kb + k8_0);
    *(uint4*)&Xsh[buf][tok0 * 264 + k8_0] = v0;
    uint4 v1 = *(const uint4*)(xh + (int64_t)tok1 * K + kb + k8_1);
    *(uint4*)&Xsh[buf][tok1 * 264 + k8_1] = v1;
  };
  load_x(sb0, 0);
  for (int sb = sb0; sb < sb1; ++sb) {
    pre64_lds_barrier();
    int buf = (sb - sb0) & 1;
    if constexpr (!PairKV) {
      if (sb + 1 < sb1) load_x(sb + 1, buf ^ 1);
    }
    const uint16_t* sb_u16 = wrb + (int64_t)sb * N16 * 16;
    for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, !PairKV>(
        sb_u16, 0, 16, h, c, grid_lds, [&](int u, half8 A) {
      half8 B = *(const half8*)&Xsh[buf][c * 264 + u * 16 + h * 8];
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A, acc);
      if constexpr (PairKV) {
        if (u & 1) asm volatile("" : "+v"(acc));
      }
    });
  }
  if (rowok) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int tok = h * 8 + i;
      unsigned offset = (sk * 16 + tok) * (unsigned)rows + row;
      (value ? yv : y)[offset] = acc[i];
    }
  }
}

template<>
__device__ __forceinline__ void ggml_gemm_v16_sk_impl<23, true>(const _Float16* __restrict__ xh,
    const uint8_t* __restrict__ w, float* __restrict__ y, int, int rows, int K, int nsk) {
  gemm_v16_paired<23>(xh, w, y, rows, K, nsk);
}

// Verify16 FFN only. Keep the full-tile R16 lane mapping and both X banks
// live across the split. Only the WMMA accumulator restarts at K = 3328.
// Uses register-resident v_permlane16_var_b32 sign masks (W3-C) on IQ types.
template<int QT, bool Up>
__device__ __forceinline__ void gemm_v16_ffn(const _Float16* __restrict__ xh,
    const uint8_t* __restrict__ w, float* __restrict__ gate, _Float16* __restrict__ act) {
  constexpr int rows = 19968, split = 13, nsb = 2 * split;
  static_assert(H_DIM == nsb * 256 && rows % 128 == 0);
  constexpr int N16 = sb256_bytes<QT>() >> 1;
  constexpr bool per_lane = QT == 16 || QT == 17 || QT == 18 || QT == 21 || QT == 22;
  constexpr bool scale_lut = per_lane;
  constexpr int words = IqGridLds<QT>::WORDS;
  __shared__ alignas(16) _Float16 Xsh[2][16 * 264];
  __shared__ alignas(16) uint32_t grid[QT == 23 ? 256 : words];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int c = lane & 15, h = lane >> 4;
  const uint2 lane_masks = per_lane ? nibble_mask(c) : uint2{};
  const uint32_t lane_scale_ab = make_lane_scale_ab<QT, scale_lut>(c);
  if constexpr (QT == 23) {
    reinterpret_cast<v16::H2*>(grid)[tid] = v16::iq4_pair(tid, kvalues_iq4nl);
  } else if constexpr (words > 1) {
    IqGridLds<QT>::load(grid, tid);
  }

  int rb = blockIdx.x * 8 + warp;
  const auto* wrb = reinterpret_cast<const uint16_t*>(w) + rb * nsb * N16 * 16;
  auto load_x = [&](int sb, int buf) {
    int k = lane * 8;
    const auto* x = xh + warp * H_DIM + sb * 256 + k;
    *(uint4*)&Xsh[buf][warp * 264 + k] = *(const uint4*)x;
    *(uint4*)&Xsh[buf][(warp + 8) * 264 + k] = *(const uint4*)(x + 8 * H_DIM);
  };
  load_x(0, 0);
  auto partition = [&](int first) {
    float8 acc = {};
    #pragma unroll 1
    for (int sb = first; sb < first + split; ++sb) {
      pre64_lds_barrier();
      int buf = sb & 1;
      if (sb + 1 < nsb) load_x(sb + 1, buf ^ 1);
      for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, QT == 23, per_lane, scale_lut>(
          wrb + sb * N16 * 16, 0, 16, h, c, grid, [&](int u, auto wv) {
        half8 A = wmma_half8_r16(true, wv);
        half8 B = *(const half8*)&Xsh[buf][c * 264 + u * 16 + h * 8];
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A, acc);
        // Pin each Q5_K fragment so both dequantizations don't stay live.
        if constexpr (QT == 13) asm volatile("" : "+v"(acc));
        else if constexpr (lane_r16<QT>) {
          if (u & 1) asm volatile("" : "+v"(acc));
        }
      }, true, lane_masks, lane_scale_ab);
    }
    return acc;
  };
  float8 acc0 = partition(0);
  float8 acc1 = partition(split);

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int idx = (h * 8 + i) * rows + rb * 16 + c;
    float sum = acc0[i] + acc1[i];
    if constexpr (Up) {
      // Match r6::sum_silu, with one final conversion to row-major FP16.
      float g = gate[idx];
      act[idx] = (_Float16)((g / (1.0f + expf(-g))) * sum);
    } else {
      gate[idx] = sum;
    }
  }
}

// Two K128 banks. Each producer moves one half8 per token tile, swizzling
// the low three pack bits to distribute the column reads across LDS banks.
// Each wave owns 16 output columns. Both token tiles consume the very same
// decoded A fragment, retaining independent, ordered FP32 WMMA chains.
enum class V32Op { Linear, KV, Gate, Up };
template<int QT, V32Op Op>
__device__ __forceinline__ void gemm_v32(const _Float16* __restrict__ xh,
    const uint8_t* __restrict__ w, float* __restrict__ y, int rows, int K, int nsk,
    const uint8_t* wv = nullptr, float* yv = nullptr, _Float16* act = nullptr) {
  constexpr bool kv = Op == V32Op::KV;
  constexpr bool ffn = Op == V32Op::Gate || Op == V32Op::Up;
  constexpr bool per_lane = QT == 16 || QT == 17 || QT == 18 || QT == 21 || QT == 22;
  constexpr int words = QT == 23 ? 256 : IqGridLds<QT>::WORDS;
  constexpr int N16 = sb256_bytes<QT>() >> 1;
  __shared__ half8 Xsh[2][32][16];
  __shared__ alignas(16) uint32_t grid[words];
  static_assert(sizeof(Xsh) == 16384 && sizeof(grid) <= 8192);
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int c = lane & 15, h = lane >> 4;
  if constexpr (QT == 23)
    reinterpret_cast<v16::H2*>(grid)[tid] = v16::iq4_pair(tid, kvalues_iq4nl);
  else if constexpr (words > 1)
    IqGridLds<QT>::load(grid, tid);
  const uint2 masks = per_lane ? nibble_mask(c) : uint2{};
  const uint32_t scale = make_lane_scale_ab<QT, per_lane>(c);
  const bool value = kv && warp >= 4;
  const int rb = kv ? blockIdx.x * 4 + (warp & 3) : blockIdx.x * 8 + warp;
  const int row = rb * 16 + c, nsb = K >> 8;
  const int sk = ffn ? 0 : blockIdx.z;
  // The verifier dispatches 1, 2 or 4 partitions, except K/V where
  // there is exactly one K256 per split. Avoid two runtime divisions.
  auto boundary = [&](int s) {
    if constexpr (kv) return s;
    return nsk == nsb ? s : (s * nsb) >> __builtin_ctz(nsk);
  };
  const int first = boundary(sk), stop = boundary(sk + 1);
  // The vocabulary ends in four whole waves. All waves stage X and
  // rendezvous, even if the last workgroup has fewer than 128 outputs.
  const bool valid = ffn || kv || row < rows;
  const auto* wrb = reinterpret_cast<const uint16_t*>(value ? wv : w) +
                    (int64_t)(valid ? rb : 0) * nsb * N16 * 16;
  struct Pair { float8 lo, hi; };
  const int t = tid >> 4, col = c ^ (t & 7);
  const int last = ffn ? nsb : stop;
  struct Packs { half8 lo, hi; };
  auto fetch = [&](int k) {
    const auto* x = xh + t * K + k + c * 8;
    return Packs{*(const half8*)x, *(const half8*)(x + 16 * K)};
  };
  auto publish = [&](int bank, Packs x) {
    Xsh[bank][t][col] = x.lo;
    Xsh[bank][t + 16][col] = x.hi;
    pre64_lds_barrier();
  };
  // The barrier publishing one bank also retires readers of the other.
  // Carry the pipeline through the FFN split, restarting only the sums.
  if (first < last) publish(0, fetch(first * 256));
  auto partition = [&](int begin, int end) {
    Pair acc{};
    #pragma unroll 1
    for (int sb = begin; sb < end; ++sb) {
      Packs next = fetch(sb * 256 + 128);
      auto advance = [&] {
        publish(1, next);
        if (sb + 1 < last) next = fetch((sb + 1) * 256);
      };
      auto consume = [&](int u, auto wfrag) {
        half8 a = wmma_half8_r16(true, wfrag);
        const int bank = u >> 3, k8 = (2 * (u & 7) + h) ^ (c & 7);
        acc.lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Xsh[bank][c][k8], a, acc.lo);
        acc.hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(Xsh[bank][c+16][k8], a, acc.hi);
        if constexpr (lane_r16<QT> || QT == 13 || QT == 23) {
          if (QT == 13 || (u & 1)) asm volatile("" : "+v"(acc.lo), "+v"(acc.hi));
        }
        if constexpr (QT == 16 || QT == 17 || QT == 19 || QT == 29) {
          if (u & 1) __builtin_amdgcn_sched_barrier(0);
        }
      };
      const auto* weights = wrb + sb * N16 * 16;
      if constexpr (lane_r16<QT> || QT == 23) {
        // These unrolled readers always emit all 16 fragments, even when
        // passed a subrange. Switch banks inside their ordered callback.
        for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, QT == 23, per_lane, per_lane>(
            weights, 0, 16, h, c, grid, [&](int u, auto wfrag) {
          consume(u, wfrag);
          if (u == 7) advance();
        }, true, masks, scale);
      } else {
        auto half_block = [&](int start) {
          for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, false, per_lane, per_lane>(
              weights, start, start + 8, h, c, grid, consume, true, masks, scale);
        };
        half_block(0);
        advance();
        half_block(8);
      }
      if (sb + 1 < last) publish(0, next);
    }
    return acc;
  };
  Pair a = partition(first, stop);
  Pair b{};
  if constexpr (ffn) b = partition(stop, nsb);
  if (!valid) return;
  #pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int idx = (sk * 32 + tile * 16 + h * 8 + i) * rows + row;
      float sum = tile ? a.hi[i] : a.lo[i];
      if constexpr (ffn) sum += tile ? b.hi[i] : b.lo[i];
      if constexpr (Op == V32Op::Up) {
        float g = y[idx];
        act[idx] = (_Float16)((g / (1.0f + expf(-g))) * sum);
        if (i == 7) __builtin_amdgcn_sched_barrier(0);
      } else {
        (value ? yv : y)[idx] = sum;
      }
    }
  }
}

// =========================================================================
// 3. Cooperative 64x256 Prefill WMMA (T > 16) on W_r16!
//    1x weight reads & 1x dequant across ALL 256 tokens (4x less than 128x64)!
//    XOR-swizzled Ash[64*64] (8KB) + Bsh[256*64] (32KB) + LDS IQ LUT (0-8KB)!
//    Each warp runs 2x4 = 8 WMMAs per 6 LDS loads (1.67x better WMMA/LDS)!
// =========================================================================
template <int QT>
__device__ __forceinline__ void ggml_gemm_pre64_impl(const _Float16* __restrict__ xh,
                                                     const uint8_t* __restrict__ w,
                                                     float* __restrict__ y,
                                                     int T, int rows, int K, int nsk) {
  __shared__ alignas(16) _Float16 Ash[64 * 64];
  __shared__ alignas(16) _Float16 Bsh[256 * 64];
  __shared__ alignas(16) uint32_t grid_lds[IqGridLds<QT>::WORDS];
  constexpr int N16 = sb256_bytes<QT>() >> 1;
  constexpr bool per_lane = QT == 16 || QT == 17;

  int tid = threadIdx.x;
  if constexpr (IqGridLds<QT>::WORDS > 1) {
    IqGridLds<QT>::load(grid_lds, tid);
    __syncthreads();
  }
  int warp = per_lane ? __builtin_amdgcn_readfirstlane(tid >> 5) : tid >> 5;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  const uint2 lane_masks = per_lane ? nibble_mask(c) : uint2{};

  int GY = (T + 255) >> 8;
  int GX = (rows + 63) >> 6;
  int im = (int)blockIdx.x / GY;
  int in = (int)blockIdx.x % GY;
  int gr = (im < GX - GX % 8) ? 8 : max(1, GX % 8);
  int loc = in + (im % 8) * GY;
  int tokBlock = loc / gr;
  int rowBlock = (im / 8) * 8 + (loc % gr);

  int tok0 = tokBlock * 256;
  int nsb = K >> 8;
  int sk = (int)blockIdx.y;
  int sb0 = (sk * nsb) / nsk;
  int sb1 = ((sk + 1) * nsb) / nsk;
  if (sb0 >= sb1) return;

  // Cooperative dequant assignment: warps 0..3 handle u_base+0..1, warps 4..7 handle u_base+2..3
  int warp_rb = warp & 3;
  int warp_ib = warp >> 2;
  int rb_dq = rowBlock * 4 + warp_rb;
  int row_dq = rb_dq * 16 + c;
  bool dq_ok = row_dq < rows;
  const uint16_t* wrb_dq = reinterpret_cast<const uint16_t*>(w) + (int64_t)(dq_ok ? rb_dq : 0) * nsb * N16 * 16;

  // WMMA assignment: 2 row-groups (32 rows each) x 4 tok-groups (64 tokens each) = 8 WMMAs/u!
  int wr = warp >> 2;
  int wt = warp & 3;
  int a_row0 = wr * 32 + c;
  int a_row1 = a_row0 + 16;
  int a_row_dq = warp_rb * 16 + c;

  float8 acc0[4], acc1[4];
  #pragma unroll
  for (int t = 0; t < 4; t++) { acc0[t] = {}; acc1[t] = {}; }

  for (int sb = sb0; sb < sb1; sb++) {
    const uint16_t* sb_u16 = wrb_dq + (int64_t)sb * N16 * 16;
    LaneBlock stripe = load_lane_r16<QT>(sb_u16, h, c, warp_ib);
    constexpr int tiles = lane_r16<QT> ? 4 : 1;
    #pragma unroll tiles
    for (int q = 0; q < 4; q++) {
      int kb = (sb << 8) + (q << 6);
      // 1. Load Bsh[256 x 64] in two parallel 4-load clauses (zero serialized waits!)
      #pragma unroll
      for (int grp = 0; grp < 2; grp++) {
        uint4 btmp[4];
        #pragma unroll
        for (int it = 0; it < 4; it++) {
          int idx8 = tid + (grp * 4 + it) * 256;
          int tl = idx8 >> 3;
          int k8_idx = idx8 & 7;
          int gt = tok0 + tl;
          btmp[it] = (gt < T) ? *(const uint4*)(xh + (int64_t)gt * K + kb + (k8_idx << 3)) : (uint4){0, 0, 0, 0};
        }
        #pragma unroll
        for (int it = 0; it < 4; it++) {
          int idx8 = tid + (grp * 4 + it) * 256;
          int tl = idx8 >> 3;
          int k8_idx = idx8 & 7;
          *(uint4*)&Bsh[tl * 64 + ((k8_idx ^ (tl & 7)) << 3)] = btmp[it];
        }
      }
      // 2. Cooperatively dequant Ash[64 x 64] (all 8 warps active, 1 ib/warp)
      int u_base = q << 2;
      auto store_a = [&](int u, auto wv) {
        int k8_idx = ((u - u_base) << 1) | h;
        *(half8*)&Ash[a_row_dq * 64 + ((k8_idx ^ (a_row_dq & 7)) << 3)] =
            wmma_half8_r16(dq_ok, wv);
        if constexpr (per_lane) __builtin_amdgcn_sched_barrier(0);
      };
      if constexpr (lane_r16<QT>) {
        lane_ib_r16<QT, packed_wmma_r16<QT>>(sb_u16, stripe, q, warp_ib, h, c, grid_lds, store_a, dq_ok);
      } else {
        int u_lo = u_base + (warp_ib << 1);
        for_each_u_r16<QT, packed_wmma_r16<QT>, false, false, false, per_lane>(
            sb_u16, u_lo, u_lo + 2, h, c, grid_lds, store_a, dq_ok, lane_masks);
      }
      __syncthreads();

      // 3. 4 K-steps x (2 row-tiles x 4 tok-tiles) = 32 WMMAs per warp!
      #pragma unroll 1
      for (int u = 0; u < 4; u++) {
        int k8_idx = (u << 1) | h;
        int swz = (k8_idx ^ (c & 7)) << 3;
        half8 A0 = *(const half8*)&Ash[a_row0 * 64 + swz];
        half8 A1 = *(const half8*)&Ash[a_row1 * 64 + swz];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
          half8 B = *(const half8*)&Bsh[(wt * 64 + t * 16 + c) * 64 + swz];
          acc0[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A0, acc0[t]);
          acc1[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B, A1, acc1[t]);
        }
      }
      __syncthreads();
    }
  }

  int64_t sk_off = (int64_t)sk * T * rows;
  int out_row0 = rowBlock * 64 + a_row0;
  int out_row1 = rowBlock * 64 + a_row1;
  if (out_row0 < rows) {
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int gt = tok0 + wt * 64 + t * 16 + h * 8 + i;
        if (gt < T) y[sk_off + (int64_t)gt * rows + out_row0] = acc0[t][i];
      }
    }
  }
  if (out_row1 < rows) {
    #pragma unroll
    for (int t = 0; t < 4; t++) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int gt = tok0 + wt * 64 + t * 16 + h * 8 + i;
        if (gt < T) y[sk_off + (int64_t)gt * rows + out_row1] = acc1[t][i];
      }
    }
  }
}

enum class Pre64Out { Plain, SiluPack, SigPack };

// Formats used by the packed Q, attention gate, O and FFN-down projections.
template <int QT>
inline constexpr bool pre64_pipeline = QT != 8 && QT != 13 && QT != 14;

// Both schedules must refer to the same workgroup storage.
template <int QT> __device__ __forceinline__ auto& pre64_direct_ash() {
  __shared__ alignas(16) _Float16 Ash[2][64 * 64];
  return Ash;
}
template <int QT> __device__ __forceinline__ auto& pre64_direct_grid() {
  __shared__ alignas(16) uint32_t grid_lds[IqGridLds<QT>::WORDS];
  return grid_lds;
}

template <int QT>
inline constexpr bool pre64_four_wave = QT == 18 || QT == 21 || QT == 22;

template <int QT>
inline constexpr int pre64_direct_threads = pre64_four_wave<QT> ? 128 : 256;

// Preserve the FP32 operation order and single final half conversion for
// both schedules. SiLU gates the up projection, sigmoid gates attention.
template <Pre64Out Mode>
__device__ __forceinline__ _Float16 pre64_gate(float v, float a) {
  static_assert(Mode == Pre64Out::SiluPack || Mode == Pre64Out::SigPack);
  if constexpr (Mode == Pre64Out::SiluPack)
    return (_Float16)((v / (1.0f + expf(-v))) * a);
  else
    return (_Float16)(v * (1.0f / (1.0f + expf(-a))));
}

// Four waves share a 64x256 tile. Each produces both K32 stripes of its
// 16 rows and consumes all 64 rows for four consecutive 16-token groups.
template <int QT, Pre64Out Mode = Pre64Out::Plain, typename Out>
__device__ __forceinline__ void ggml_gemm_pre64_four_wave(const _Float16* __restrict__ xh,
                                                         const uint8_t* __restrict__ w,
                                                         Out* __restrict__ y, int rows, int K,
                                                         const float* __restrict__ other = nullptr) {
  static_assert(pre64_four_wave<QT> && lane_r16<QT> && packed_wmma_r16<QT>);
  int tid = threadIdx.x, lane = tid & 31;
  int wv = __builtin_amdgcn_readfirstlane(tid >> 5);
  int c = lane & 15, h = lane >> 4;
  int row0 = 64 * blockIdx.x, r = 16 * wv + c;
  // Each 16-lane row holds all 16 sign nibbles in two VGPRs for the entire K loop.
  const uint2 lane_masks = nibble_mask(c);
  // One packed scale entry per lane, replicated in both 16-lane rows.
  const _Float16 alpha = (_Float16)((2 * c + 1) * (float)iq_scale_unit<QT>);
  const half2v ab = {alpha, (_Float16)(-1024.0f * alpha)};
  const uint32_t lane_scale_ab = __builtin_bit_cast(uint32_t, ab);
  auto& ash = pre64_direct_ash<QT>();
  auto& grid = pre64_direct_grid<QT>();
  // Cover the two halves of the existing 256-thread IQ table loader.
  IqGridLds<QT>::load(grid, tid);
  IqGridLds<QT>::load(grid, tid + 128);
  pre64_lds_barrier();

  float8 acc[4][4] = {};
  half8 B[2][4];
  const half8* wave_b = reinterpret_cast<const half8*>(xh) + 4 * wv * 32 + lane;
  auto refill = [&](int slot, int64_t k16) {
    #pragma unroll
    for (int b = 3; b >= 0; --b)
      B[slot][b] = wave_b[k16 * 16 * 32 + b * 32];
  };
  refill(0, 0);
  refill(1, 1);
  auto consume = [&](int p, bool prefetch, auto produce_next) {
    auto load_a = [&](int u, int m) {
      int swz = (((u << 1) | h) ^ (c & 7)) << 3;
      return *reinterpret_cast<const half8*>(&ash[p & 1][(16 * m + c) * 64 + swz]);
    };
    // Publish p and retire p-1 before writing either stripe of p+1.
    pre64_lds_barrier();
    half8 a1 = load_a(0, 1), a0 = load_a(0, 0);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      int slot = u & 1;
      auto step = [&](int m, half8 a) {
        #pragma unroll
        for (int b = 0; b < 4; ++b)
          acc[m][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B[slot][b], a, acc[m][b]);
      };
      // Issue each A pair in reverse order to share its wait. Overlap
      // the following pair's LDS reads with eight independent WMMAs.
      __builtin_amdgcn_sched_barrier(0);
      half8 a3 = load_a(u, 3), a2 = load_a(u, 2);
      step(0, a0);
      step(1, a1);
      __builtin_amdgcn_sched_barrier(0);
      if (u < 3) {
        a1 = load_a(u + 1, 1);
        a0 = load_a(u + 1, 0);
      }
      step(2, a2);
      step(3, a3);
      __builtin_amdgcn_sched_barrier(0);
      // Let IQ dequant reuse the retired B slot's VGPRs before its refill.
      if (prefetch && (u == 1 || u == 2)) {
        produce_next(u - 1);
        __builtin_amdgcn_sched_barrier(0);
      }
      // The last tile only needs refills for its own K16 steps 2 and 3.
      if (prefetch || u < 2) refill(slot, (int64_t)p * 4 + u + 2);
    }
  };

  constexpr int group_words = 16 * (sb256_bytes<QT>() / 2);
  int nsb = K >> 8;
  const uint16_t* wrb = reinterpret_cast<const uint16_t*>(w) +
                        (int64_t)(4 * blockIdx.x + wv) * nsb * group_words;
  auto superblock = [&](int s, bool first) {
    const uint16_t* sb = wrb + (int64_t)s * group_words;
    LaneBlock even = load_lane_r16<QT>(sb, h, c, 0);
    LaneBlock odd  = load_lane_r16<QT>(sb, h, c, 1);
    auto produce = [&](int j, int z) {
      auto store_a = [&](int u, half8 a) {
        int k8 = ((u - 4 * j) << 1) | h;
        *reinterpret_cast<half8*>(&ash[j & 1][r * 64 + ((k8 ^ (r & 7)) << 3)]) = a;
      };
      lane_ib_r16<QT, true, false, /*PerLane=*/true, /*ScaleLut=*/true>(
          sb, z ? odd : even, j, z, h, c, grid, store_a, true, lane_masks, lane_scale_ab);
    };
    if (first) {
      produce(0, 0);
      __builtin_amdgcn_sched_barrier(0);
      produce(0, 1);
    } else {
      consume(4 * s - 1, true, [&](int z) { produce(0, z); });
    }
    #pragma unroll
    for (int j = 1; j < 4; ++j)
      consume(4 * s + j - 1, true, [&](int z) { produce(j, z); });
  };
  superblock(0, true);
  #pragma unroll 1
  for (int s = 1; s < nsb; ++s) superblock(s, false);
  consume(4 * nsb - 1, false, [](int) {});

  if constexpr (Mode != Pre64Out::Plain) {
    // All waves must finish reading A before the wave-local transposes.
    pre64_lds_barrier();
    __builtin_amdgcn_sched_barrier(0);
  }
  #pragma unroll
  for (int m = 0; m < 4; ++m) {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      int group = 4 * wv + b;
      _Float16* tile = &ash[0][wv * 256];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int tok = 16 * group + 8 * h + i;
        if constexpr (Mode == Pre64Out::Plain) {
          y[(int64_t)tok * rows + row0 + 16 * m + c] = acc[m][b][i];
        } else {
          // Limit live activation temporaries to half a fragment at a time.
          if (i == 4) __builtin_amdgcn_sched_barrier(0);
          int row = row0 + 16 * m + c;
          float v = other[(int64_t)tok * rows + row];
          int dst_lane = 16 * (c >> 3) + 8 * h + i;
          tile[8 * dst_lane + (c & 7)] = pre64_gate<Mode>(v, acc[m][b][i]);
        }
      }
      if constexpr (Mode != Pre64Out::Plain) {
        __syncwarp();
        int dst = ((4 * blockIdx.x + m) * 16 + group) * 32 + lane;
        reinterpret_cast<half8*>(y)[dst] = reinterpret_cast<const half8*>(tile)[lane];
        __syncwarp();
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
}

// Full 64x256 tile, no split-K. Each wave owns all 64 rows for 32 tokens.
template <int QT, Pre64Out Mode = Pre64Out::Plain,
          bool Rolling = Mode == Pre64Out::SigPack && pre64_pipeline<QT>, typename Out>
__device__ __forceinline__ void ggml_gemm_pre64_direct_impl(const _Float16* __restrict__ xh,
                                                            const uint8_t* __restrict__ w,
                                                            Out* __restrict__ y, int rows, int K,
                                                            const float* __restrict__ other = nullptr) {
  constexpr int N16 = sb256_bytes<QT>() >> 1;
  int tid = threadIdx.x;
  int wv = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
  int c = lane & 15, h = lane >> 4;
  constexpr bool per_lane = QT == 16 || QT == 17;
  const uint2 lane_masks = per_lane ? nibble_mask(c) : uint2{};
  int rowBlock = blockIdx.x;
  if constexpr (IqGridLds<QT>::WORDS > 1) {
    IqGridLds<QT>::load(pre64_direct_grid<QT>(), tid);
    pre64_lds_barrier();
  }

  // Waves 0..3 and 4..7 produce the low and high K32 of the same four row groups.
  int rb = 4 * rowBlock + (wv & 3);
  int r = 16 * (wv & 3) + c;
  const uint16_t* wrb = reinterpret_cast<const uint16_t*>(w) + (int64_t)rb * (K >> 8) * N16 * 16;
  auto produce = [&](const uint16_t* sb, const LaneBlock& stripe, int j, int bank) {
    int u_base = j << 2;
    auto store_a = [&](int u, auto values) {
      int k8 = ((u - u_base) << 1) | h;
      *reinterpret_cast<half8*>(&pre64_direct_ash<QT>()[bank][r * 64 + ((k8 ^ (r & 7)) << 3)]) =
          wmma_half8_r16(true, values);
    };
    if constexpr (lane_r16<QT>) {
      lane_ib_r16<QT, packed_wmma_r16<QT>>(sb, stripe, j, wv >> 2, h, c, pre64_direct_grid<QT>(), store_a, true);
    } else {
      int ib = 2 * j + (wv >> 2);
      for_each_u_r16<QT, packed_wmma_r16<QT>, QT == 42 && Mode != Pre64Out::SiluPack,
                     false, false, per_lane>(
          sb, 2 * ib, 2 * (ib + 1), h, c, pre64_direct_grid<QT>(), store_a, true, lane_masks);
    }
  };

  float8 acc[4][2] = {};
  // In half8 units the packed strides are 512 per K16 and 32 per token group.
  const half8* wave_b = reinterpret_cast<const half8*>(xh) + 2 * wv * 32 + lane;
  // Lane stripes and IQ need more dequantization temporaries. Keep their
  // fourth K16 out of the initial fill. All slot indices unroll to constants.
  constexpr int slots = (lane_r16<QT> || QT == 19 || QT == 29 ||
                         (per_lane && Mode == Pre64Out::Plain)) ? 3 : 4;
  constexpr int k16_stride = 16 * 32;
  half8 B[slots][2];
  if constexpr (Rolling) {
    #pragma unroll
    for (int u = 0; u < slots; ++u) {
      B[u][1] = wave_b[u * k16_stride + 32];
      B[u][0] = wave_b[u * k16_stride];
    }
  }
  auto consume = [&](int p, bool prefetch, auto produce_next) {
    if constexpr (Rolling) {
      auto load_a = [&](int u, int m) {
        int swz = (((u << 1) | h) ^ (c & 7)) << 3;
        return *reinterpret_cast<const half8*>(&pre64_direct_ash<QT>()[p & 1][(16 * m + c) * 64 + swz]);
      };
      // Publish p and retire p-1 before reusing that bank. Only B crosses
      // this barrier. Read each pair in reverse order to share its wait.
      pre64_lds_barrier();
      half8 a1 = load_a(0, 1);
      if (QT == 42 && prefetch) produce_next();
      __builtin_amdgcn_sched_barrier(0);
      half8 a0 = load_a(0, 0);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        int slot = u % slots;
        auto step = [&](int m, half8 a) {
          #pragma unroll
          for (int b = 0; b < 2; ++b)
            acc[m][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B[slot][b], a, acc[m][b]);
        };
        half8 a3 = load_a(u, 3), a2 = load_a(u, 2);
        if (QT == 12 && prefetch && u == 0) produce_next();
        step(0, a0);
        step(1, a1);
        __builtin_amdgcn_sched_barrier(0);
        // Keep the next two reads in flight during the last four WMMAs.
        if (u < 3) {
          a1 = load_a(u + 1, 1);
          a0 = load_a(u + 1, 0);
          __builtin_amdgcn_sched_barrier(0);
        }
        step(2, a2);
        step(3, a3);
        __builtin_amdgcn_sched_barrier(0);
        // For other word-transposed formats, dequantize while this slot
        // is free. Lane-major formats can refill first and hide more latency.
        if (!lane_r16<QT> && QT != 42 && QT != 12 && prefetch && u == 0) {
          produce_next();
          __builtin_amdgcn_sched_barrier(0);
        }
        // Drain without reading p+1. The three-slot ring still needs K16 #3.
        if (prefetch || u + slots < 4) {
          const half8* next = wave_b + ((int64_t)p * 4 + u + slots) * k16_stride;
          B[slot][1] = next[32];
          __builtin_amdgcn_sched_barrier(0);
          B[slot][0] = next[0];
        }
        __builtin_amdgcn_sched_barrier(0);
        if (lane_r16<QT> && prefetch && u == 2) {
          produce_next();
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      // Four K16 steps advance a three-slot ring by one. Rename registers
      // at the tile boundary so the next unrolled tile starts at slot zero.
      if constexpr (slots == 3) {
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
          half8 tmp = B[0][b];
          B[0][b] = B[1][b];
          B[1][b] = B[2][b];
          B[2][b] = tmp;
        }
      }
    } else {
      const half8* bp = wave_b + (int64_t)p * 4 * 16 * 32;
      half8 B[4][2];
      // Delay the second four B loads until K16 step 1 for the formats
      // with the highest simultaneous register demand from A and B.
      constexpr bool stagger = QT == 11 || QT == 21 || QT == 19 || QT == 29 || per_lane;
      #pragma unroll
      for (int u = 0; u < (stagger ? 2 : 4); ++u) {
        B[u][0] = bp[u * 16 * 32];
        B[u][1] = bp[u * 16 * 32 + 32];
      }
      // Publish p and retire all reads of p-1 before its bank is reused for p+1.
      pre64_lds_barrier();
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        // Scheduling boundaries limit simultaneous LDS fragments and dequant
        // temporaries. Only pre64_lds_barrier synchronizes waves.
        constexpr bool early = QT == 42 || QT == 12 || QT == 13 || QT == 14 ||
                               (Mode == Pre64Out::Plain && QT == 23);
        if constexpr (lane_r16<QT> || stagger) {
          if (u > 0) __builtin_amdgcn_sched_barrier(0);
          if (stagger && u == 1) {
            #pragma unroll
            for (int v = 2; v < 4; ++v) {
              B[v][0] = bp[v * 16 * 32];
              B[v][1] = bp[v * 16 * 32 + 32];
            }
          }
          if (prefetch && u == (QT == 21 ? 3 : 2)) produce_next();
        } else {
          if (prefetch && u == (early ? 0 : 1)) produce_next();
          // Bound the last tile's LDS reads in the shared plain entry point.
          constexpr bool split_drain = Mode == Pre64Out::Plain && QT == 42;
          if (!prefetch && (early || Mode == Pre64Out::Plain) && (split_drain ? u > 0 : u == 2))
            __builtin_amdgcn_sched_barrier(0);
        }
        int swz = (((u << 1) | h) ^ (c & 7)) << 3;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
          if constexpr (QT == 10 || stagger) {
            if (u == (stagger ? 1 : 0) && m == 2) __builtin_amdgcn_sched_barrier(0);
          }
          half8 A = *reinterpret_cast<const half8*>(&pre64_direct_ash<QT>()[p & 1][(16 * m + c) * 64 + swz]);
          #pragma unroll
          for (int b = 0; b < 2; ++b) {
            acc[m][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B[u][b], A, acc[m][b]);
          }
        }
      }
    }
  };

  // Peel the last tile so the steady-state dequant can overlap the four WMMA steps.
  int last = (K >> 6) - 1;
  if constexpr (lane_r16<QT>) {
    // The initial fill and the three same-superblock transitions use one
    // stripe. Later iterations produce j=0 while consuming the previous j=3.
    auto body = [&](int s, const uint16_t* sb, const LaneBlock& stripe) {
      #pragma unroll
      for (int j = 1; j < 4; ++j) {
        consume(4 * s + j - 1, true, [&]() { produce(sb, stripe, j, j & 1); });
        __builtin_amdgcn_sched_barrier(0);
      }
    };
    LaneBlock first = load_lane_r16<QT>(wrb, h, c, wv >> 2);
    produce(wrb, first, 0, 0);
    body(0, wrb, first);
    #pragma unroll 1
    for (int s = 1; s < (K >> 8); ++s) {
      const uint16_t* sb = wrb + (int64_t)s * N16 * 16;
      LaneBlock stripe = load_lane_r16<QT>(sb, h, c, wv >> 2);
      consume(4 * s - 1, true, [&]() { produce(sb, stripe, 0, 0); });
      __builtin_amdgcn_sched_barrier(0);
      body(s, sb, stripe);
    }
  } else {
    auto fill = [&](int p) {
      const uint16_t* sb = wrb + (int64_t)(p >> 2) * N16 * 16;
      produce(sb, {}, p & 3, p & 1);
    };
    fill(0);
    #pragma unroll 1
    for (int p = 0; p < last; ++p) consume(p, true, [&]() { fill(p + 1); });
  }
  consume(last, false, []() {});

  // Retire all waves' final A reads before repurposing Ash for wave-local transposes.
  if constexpr (Mode != Pre64Out::Plain) {
    pre64_lds_barrier();
    __builtin_amdgcn_sched_barrier(0);
  }
  #pragma unroll
  for (int m = 0; m < 4; ++m) {
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
      int row = 64 * rowBlock + 16 * m + c;
      _Float16* tile = &pre64_direct_ash<QT>()[0][wv * 256];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int tok = 32 * wv + 16 * b + 8 * h + i;
        int64_t idx = (int64_t)tok * rows + row;
        if constexpr (Mode != Pre64Out::Plain) {
          // Bound live expf/division temporaries while the remaining accumulators are live.
          if (i == 4) __builtin_amdgcn_sched_barrier(0);
          float v = other[idx], a = acc[m][b][i];
          // Transpose eight tokens per lane into eight adjacent rows per packed lane.
          int dst_lane = 16 * (c >> 3) + 8 * h + i;
          tile[8 * dst_lane + (c & 7)] = pre64_gate<Mode>(v, a);
        } else {
          y[idx] = acc[m][b][i];
        }
      }
      if constexpr (Mode != Pre64Out::Plain) {
        __syncwarp();
        int dst = ((4 * rowBlock + m) * 16 + 2 * wv + b) * 32 + lane;
        reinterpret_cast<half8*>(y)[dst] = reinterpret_cast<const half8*>(tile)[lane];
        __syncwarp();
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
}

// Split the last eight row tiles into quarters (O/down) or halves (gate/up).
// All waves still produce A. Only eight-wave quarters split the consumer rows.
template <int QT, bool Half, Pre64Out Mode = Pre64Out::Plain, typename Out>
__device__ __forceinline__ void pre64_tail(const _Float16* xh, const uint8_t* w, Out* y,
                                          int K, const float* other = nullptr) {
  static_assert(H_DIM == 6656);
  constexpr int rows = Half ? 3 * H_DIM : H_DIM, slices = Half ? 2 : 4;
  constexpr int first = rows / 64 - 8, group_words = 16 * (sb256_bytes<QT>() / 2);
  int nsb = Half ? H_DIM / 256 : K >> 8;
  constexpr bool four = pre64_four_wave<QT>;
  constexpr int fragments = four || Half ? 4 : 2, cols = four && Half ? 2 : 1;
  int tail = blockIdx.x - first, row_block = first + tail / slices;
  int tid = threadIdx.x, lane = tid & 31, c = lane & 15, h = lane >> 4;
  int wv = __builtin_amdgcn_readfirstlane(tid >> 5);
  int group = Half ? 8 * (tail & 1) + cols * wv : 4 * (tail & 3) + (wv & 3);
  int r = 16 * (wv & 3) + c, row = Half ? c : 32 * (wv >> 2) + c;
  const half8* wave_b = reinterpret_cast<const half8*>(xh) + group * 32 + lane;
  const uint16_t* wrb = reinterpret_cast<const uint16_t*>(w) +
                        (4 * row_block + (wv & 3)) * nsb * group_words;
  auto& ash = pre64_direct_ash<QT>();
  auto& grid = pre64_direct_grid<QT>();
  if constexpr (IqGridLds<QT>::WORDS > 1) {
    IqGridLds<QT>::load(grid, tid);
    if constexpr (four) IqGridLds<QT>::load(grid, tid + 128);
    pre64_lds_barrier();
  }
  constexpr bool per_lane = four || QT == 16 || QT == 17;
  const uint2 masks = per_lane ? nibble_mask(c) : uint2{};
  const _Float16 alpha = (_Float16)((2 * c + 1) * (float)iq_scale_unit<QT>);
  const half2v ab = {alpha, (_Float16)(-1024.0f * alpha)};
  float8 acc[fragments][cols] = {};
  #pragma unroll 1
  for (int s = 0; s < nsb; ++s) {
    const uint16_t* sb = wrb + s * group_words;
    LaneBlock stripe = load_lane_r16<QT>(sb, h, c, wv >> 2);
    LaneBlock odd = {};
    if constexpr (four) odd = load_lane_r16<QT>(sb, h, c, 1);
    // Q3_K needs constant stripe indices to keep LaneBlock out of scratch.
    constexpr int tiles = QT == 11 || (!Half && lane_r16<QT>) ? 4 : 1;
    #pragma unroll tiles
    for (int j = 0; j < 4; ++j) {
      half8 B[4][cols];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        #pragma unroll
        for (int b = 0; b < cols; ++b)
          B[u][b] = wave_b[(16 * s + 4 * j + u) * 16 * 32 + b * 32];
      }
      __builtin_amdgcn_sched_barrier(0);
      auto store_a = [&](int u, auto values) {
        int k8 = ((u - 4 * j) << 1) | h;
        *reinterpret_cast<half8*>(&ash[j & 1][r * 64 + ((k8 ^ (r & 7)) << 3)]) =
            wmma_half8_r16(true, values);
      };
      if constexpr (four) {
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
          lane_ib_r16<QT, true, false, true, true>(sb, z ? odd : stripe, j, z, h, c, grid,
                                                   store_a, true, masks, __builtin_bit_cast(uint32_t, ab));
          __builtin_amdgcn_sched_barrier(0);
        }
      } else if constexpr (lane_r16<QT>) {
        lane_ib_r16<QT, packed_wmma_r16<QT>>(sb, stripe, j, wv >> 2, h, c, grid, store_a, true);
      } else {
        int ib = 2 * j + (wv >> 2);
        for_each_u_r16<QT, packed_wmma_r16<QT>, QT == 42 && Mode != Pre64Out::SiluPack, false, false, per_lane>(
            sb, 2 * ib, 2 * (ib + 1), h, c, grid, store_a, true, masks);
      }
      // Publish this bank and retire all reads of the other bank.
      pre64_lds_barrier();
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        int swz = (((u << 1) | h) ^ (c & 7)) << 3;
        #pragma unroll
        for (int m = 0; m < fragments; ++m) {
          half8 a = *reinterpret_cast<const half8*>(&ash[j & 1][(row + 16 * m) * 64 + swz]);
          #pragma unroll
          for (int b = 0; b < cols; ++b)
            acc[m][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B[u][b], a, acc[m][b]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
  if constexpr (Mode == Pre64Out::SiluPack) pre64_lds_barrier();
  #pragma unroll
  for (int m = 0; m < fragments; ++m) {
    #pragma unroll
    for (int b = 0; b < cols; ++b) {
      int base = (16 * (group + b) + 8 * h) * rows + 64 * row_block + row + 16 * m;
      if constexpr (Mode == Pre64Out::Plain) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[base + i * rows] = acc[m][b][i];
      } else {
        static_assert(Half && Mode == Pre64Out::SiluPack);
        // Reuse A for a wave-local transpose. The two halves address disjoint
        // groups 0..7 and 8..15 within every packed 16-row block.
        _Float16* tile = &ash[0][wv * 256];
        #pragma unroll 2
        for (int i = 0; i < 8; ++i) {
          int dst_lane = 16 * (c >> 3) + 8 * h + i;
          tile[8 * dst_lane + (c & 7)] = pre64_gate<Mode>(other[base + i * rows], acc[m][b][i]);
        }
        __syncwarp();
        int dst = ((4 * row_block + m) * 16 + group + b) * 32 + lane;
        reinterpret_cast<half8*>(y)[dst] = reinterpret_cast<const half8*>(tile)[lane];
        __syncwarp();
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
}

template <int QT, Pre64Out Mode>
__device__ __forceinline__ void ggml_gemm_pre64_fused(const _Float16* xh, const uint8_t* w, _Float16* y,
                                                     int rows, int K, const float* other) {
#if defined(__AMDGCN__)
  // The CPU fiber replay executes one complete 64-row block at a time.
  // Only a device grid can dispatch the subdivided tail and end its waves.
  if constexpr (Mode == Pre64Out::SiluPack && pre64_pipeline<QT>) {
    if (gridDim.x == 320 && blockIdx.x >= 304 && rows == 3 * H_DIM && K == H_DIM) {
      pre64_tail<QT, true, Mode>(xh, w, y, K, other);
      __builtin_amdgcn_endpgm();
      return;
    }
  }
#endif
  if constexpr (pre64_four_wave<QT>)
    ggml_gemm_pre64_four_wave<QT, Mode>(xh, w, y, rows, K, other);
  else
    ggml_gemm_pre64_direct_impl<QT, Mode>(xh, w, y, rows, K, other);
}

// Q and the attention gate produce Q_DIM rows. O and FFN-down produce
// H_DIM rows. Keep the batched schedule for FFN gate/up and the head.
template <int QT>
__device__ __forceinline__ void ggml_gemm_pre64_plain(const _Float16* xh, const uint8_t* w,
                                                     float* y, int rows, int K) {
#if defined(__AMDGCN__)
  if constexpr (pre64_pipeline<QT>) {
    // Predicate order matters for gfx1201 scheduling. Broadcast only for
    // IQ4_XS to preserve both full-tile loops' instruction sequences.
    const bool output = rows == H_DIM && (K == Q_DIM || K == 3 * H_DIM);
    const bool tail = QT == 23
        ? __builtin_amdgcn_readfirstlane(blockIdx.x >= 96 && gridDim.x == 128 && output)
        : gridDim.x == 128 && blockIdx.x >= 96 && output;
    if (tail) {
      pre64_tail<QT, false>(xh, w, y, K);
      // The predicate is uniform across the workgroup. Give the tail its
      // own exit so LLVM need not keep its inputs live across the full loop.
      __builtin_amdgcn_endpgm();
      return;
    }
    if (gridDim.x == 320 && blockIdx.x >= 304 && rows == 3 * H_DIM && K == H_DIM) {
      pre64_tail<QT, true>(xh, w, y, K);
      __builtin_amdgcn_endpgm();
      return;
    }
  }
#endif
  if constexpr (pre64_four_wave<QT>) {
    ggml_gemm_pre64_four_wave<QT>(xh, w, y, rows, K);
    return;
  }
  if constexpr (pre64_pipeline<QT>) {
    const bool input = rows == Q_DIM && K == H_DIM;
    const bool output = rows == H_DIM && (K == Q_DIM || K == 3 * H_DIM);
    // Keep a single B pointer across each lane-major K256 iteration.
    constexpr bool broadcast = lane_r16<QT> || IqGridLds<QT>::WORDS > 1;
    if (broadcast ? __builtin_amdgcn_readfirstlane(input || output) : (input || output)) {
      ggml_gemm_pre64_direct_impl<QT, Pre64Out::Plain, true>(xh, w, y, rows, K);
      return;
    }
  }
  ggml_gemm_pre64_direct_impl<QT>(xh, w, y, rows, K);
}

// Keep ggml_dequant_f16_impl for diagnostics
template <int QT>
__device__ __forceinline__ void ggml_dequant_f16_impl(const uint8_t* __restrict__ w,
                                                      _Float16* __restrict__ wslab,
                                                      int row_off, int slab_rows, int K) {
  constexpr int SB_B = sb256_bytes<QT>();
  __shared__ alignas(16) _Float16 tmp[8][256];
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int lrow = blockIdx.x * 8 + warp;
  int nsb = K >> 8;
  int sb = blockIdx.y;
  _Float16* tdst = tmp[warp];
  if (lrow < slab_rows) {
    int grow = row_off + lrow;
    emit_sb256<QT>(w + ((int64_t)grow * nsb + sb) * SB_B, lane, [&](int idx, float wv) {
      tdst[idx] = (_Float16)wv;
    });
  }
  __syncthreads();
  if (lrow < slab_rows) {
    *(uint4*)(wslab + (int64_t)lrow * K + (sb << 8) + (lane << 3)) = *(const uint4*)&tdst[lane << 3];
  }
}

} // namespace ggml_hip

// Pure RDNA4 FP16 WMMA Prefill GEMM: 64 rows x 64 tokens, double-buffered K=32, 20 KB LDS -> 3 blocks/CU!
// 8 wave32s = 4 row-warps (16 rows each) x 2 tok-warps (32 toks each) -> only 16 VGPR accs, ZERO spills!
extern "C" __global__ void __launch_bounds__(256, 3)
gemm_f16_wmma_64x64(const _Float16* __restrict__ Xh,
                    const _Float16* __restrict__ Wslab,
                    float* __restrict__ Y,
                    int T, int slab_rows, int full_rows, int row_off, int K) {
  __shared__ alignas(16) _Float16 Ash[2][64 * 40];
  __shared__ alignas(16) _Float16 Bsh[2][64 * 40];

  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int c = lane & 15;
  int h = lane >> 4;
  int wr = warp >> 1; // 0..3 (16 rows each)
  int wt = warp & 1;  // 0..1 (32 toks each)

  int GY = (T + 63) >> 6;
  int tokBlock = (int)blockIdx.x % GY;
  int rowBlock = (int)blockIdx.x / GY;

  int rbase = rowBlock * 64;
  int tok0 = tokBlock * 64;
  int nkt = K >> 5;

  int tl = tid >> 2;
  int k8 = (tid & 3) << 3;
  int slr_ld = rbase + tl;
  int gt_ld = tok0 + tl;
  bool a_ok = slr_ld < slab_rows;
  bool b_ok = gt_ld < T;

  auto load_tile = [&](int kt, int buf) {
    int kb = kt << 5;
    *(uint4*)&Ash[buf][tl * 40 + k8] = a_ok
        ? *(const uint4*)(Wslab + (int64_t)slr_ld * K + kb + k8)
        : (uint4){0, 0, 0, 0};
    *(uint4*)&Bsh[buf][tl * 40 + k8] = b_ok
        ? *(const uint4*)(Xh + (int64_t)gt_ld * K + kb + k8)
        : (uint4){0, 0, 0, 0};
  };

  float8 acc0 = {}, acc1 = {};
  load_tile(0, 0);
  __syncthreads();

  int w_row = wr * 16 + c;
  int b_row0 = wt * 32 + c;
  int b_row1 = b_row0 + 16;

  for (int kt = 0; kt < nkt; kt++) {
    int buf = kt & 1;
    if (kt + 1 < nkt) load_tile(kt + 1, buf ^ 1);
    #pragma unroll
    for (int u = 0; u < 2; u++) {
      int kp = u * 16 + h * 8;
      half8 A = *(const half8*)&Ash[buf][w_row * 40 + kp];
      half8 B0 = *(const half8*)&Bsh[buf][b_row0 * 40 + kp];
      half8 B1 = *(const half8*)&Bsh[buf][b_row1 * 40 + kp];
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B0, A, acc0);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(B1, A, acc1);
    }
    __syncthreads();
  }

  int slr = rbase + w_row;
  if (slr < slab_rows) {
    int grow = row_off + slr;
    if (grow < full_rows) {
      #pragma unroll
      for (int i = 0; i < 8; i++) {
        int gt0 = tok0 + wt * 32 + h * 8 + i;
        if (gt0 < T) Y[(int64_t)gt0 * full_rows + grow] = acc0[i];
        int gt1 = gt0 + 16;
        if (gt1 < T) Y[(int64_t)gt1 * full_rows + grow] = acc1[i];
      }
    }
  }
}

// Load-time 16-row coalescing transpose: W[rows][nsb][n16] -> W_r16[rows/16][nsb][n16][16] (0 extra VRAM!)
extern "C" __global__ void repack_ggml_r16(const uint16_t* __restrict__ src,
                                           uint16_t* __restrict__ dst,
                                           int rows, int nsb, int n16) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = (int64_t)rows * nsb * n16;
  if (idx >= total) return;
  int w = (int)(idx % n16);
  int64_t tmp = idx / n16;
  int sb = (int)(tmp % nsb);
  int row = (int)(tmp / nsb);
  int rb = row >> 4;
  int c = row & 15;
  int64_t out_idx = (((int64_t)rb * nsb + sb) * n16 + w) * 16 + c;
  dst[out_idx] = src[idx];
}

#define INST_LANE_REPACK(NAME, QT) \
  extern "C" __global__ void repack_ggml_r16_##NAME( \
      const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int rows, int nsb) { \
    ggml_hip::repack_lane_r16<QT>(src, dst, rows, nsb); \
  }
INST_LANE_REPACK(Q3_K,    11)
INST_LANE_REPACK(Q2_K,    10)
INST_LANE_REPACK(IQ3_S,   21)
INST_LANE_REPACK(IQ3_XXS, 18)
INST_LANE_REPACK(IQ2_S,   22)
INST_LANE_REPACK(Q8_0,     8)
#undef INST_LANE_REPACK

// Plain activation prep kernels for GGUF (no Hadamard)
extern "C" __global__ void f32_to_f16_plain(const float* __restrict__ x,
                                            _Float16* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (_Float16)x[i];
}

extern "C" __global__ void sig_mul_f16(const float* __restrict__ attn,
                                       const float* __restrict__ gate,
                                       _Float16* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = gate[i];
    y[i] = (_Float16)(attn[i] * (1.0f / (1.0f + expf(-g))));
  }
}

extern "C" __global__ void silu_mul_f16(const float* __restrict__ m1,
                                        const float* __restrict__ m2,
                                        _Float16* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float g = m1[i];
    y[i] = (_Float16)((g / (1.0f + expf(-g))) * m2[i]);
  }
}

// One 256-thread block converts 16 tokens x 128 columns. Both offsets are in
// vectors of eight elements. A wave writes one contiguous [32][8] WMMA tile.
namespace ggml_hip {
struct Packed256Fragment { int64_t src, dst; };

__device__ __forceinline__ Packed256Fragment packed256_fragment(int n) {
  int K = n >> 8;
  int a = (blockIdx.x >> 4) * 8 + (threadIdx.x >> 5);
  int b = blockIdx.x & 15;
  int lane = threadIdx.x & 31;
  int t = 16 * b + (lane & 15);
  return {(int64_t)t * (K >> 3) + 2 * a + (lane >> 4), ((int64_t)a * 16 + b) * 32 + lane};
}
} // namespace ggml_hip

extern "C" __global__ void f32_to_f16_packed256(const float* __restrict__ x,
                                                _Float16* __restrict__ packed,
                                                _Float16* __restrict__ plain, int n) {
  auto [src, dst] = ggml_hip::packed256_fragment(n);
  half8 v = __builtin_convertvector(reinterpret_cast<const float8*>(x)[src], half8);
  reinterpret_cast<half8*>(packed)[dst] = v;
  if (plain) reinterpret_cast<half8*>(plain)[src] = v;
}

extern "C" __global__ void sig_mul_f16_packed256(const float* __restrict__ attn,
                                                 const float* __restrict__ gate,
                                                 _Float16* __restrict__ y, int n) {
  auto [src, dst] = ggml_hip::packed256_fragment(n);
  float8 x = reinterpret_cast<const float8*>(attn)[src];
  float8 g = reinterpret_cast<const float8*>(gate)[src];
  half8 v;
  #pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (_Float16)(x[j] * (1.0f / (1.0f + expf(-g[j]))));
  reinterpret_cast<half8*>(y)[dst] = v;
}

extern "C" __global__ void silu_mul_f16_packed256(const float* __restrict__ m1,
                                                  const float* __restrict__ m2,
                                                  _Float16* __restrict__ y, int n) {
  auto [src, dst] = ggml_hip::packed256_fragment(n);
  float8 g = reinterpret_cast<const float8*>(m1)[src];
  float8 x = reinterpret_cast<const float8*>(m2)[src];
  half8 v;
  #pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (_Float16)((g[j] / (1.0f + expf(-g[j]))) * x[j]);
  reinterpret_cast<half8*>(y)[dst] = v;
}

// Each of the 26 K/V splits is exactly one superblock. Waves 0..3
// and 4..7 read the same X tile and write the original two split planes.
extern "C" __global__ void __launch_bounds__(256, 4)
ver16_kv_q8_0(const _Float16* x, const uint8_t* wk, const uint8_t* wv, float* k, float* v) {
  static_assert(KV_DIM == 256 && H_DIM == 26 * 256);
  ggml_hip::gemm_v16_paired<8>(x, wk, k, KV_DIM, H_DIM, 26, wv, v);
}

extern "C" __global__ void __launch_bounds__(256, 4)
ver32_kv_q8_0(const _Float16* x, const uint8_t* wk, const uint8_t* wv, float* k, float* v) {
  ggml_hip::gemm_v32<8, ggml_hip::V32Op::KV>(x, wk, k, KV_DIM, H_DIM, 26, wv, v);
}

// Instantiate all 15 GGML quant types cleanly via X-macro
#define INST_GGML_KERNELS(NAME, QT) \
  extern "C" __global__ void __launch_bounds__(256, 4) ggml_gemv_sk_##NAME( \
      const float* __restrict__ x, const uint8_t* __restrict__ w, \
      float* __restrict__ y, int rows, int K, int nsk) { \
    ggml_hip::ggml_gemv_r16_sk_impl<QT>(x, w, y, rows, K, nsk, blockIdx.x, blockIdx.y); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) raw_pair_##NAME( \
      const float* x, const uint8_t* w, const uint8_t* w8, float* y, float* y8) { \
    ggml_hip::raw_project_pair<QT>(x, w, w8, y, y8); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ggml_gemm_v16_sk_##NAME( \
      const _Float16* __restrict__ xh, const uint8_t* __restrict__ w, \
      float* __restrict__ y, int T, int rows, int K, int nsk) { \
    ggml_hip::ggml_gemm_v16_sk_impl<QT>(xh, w, y, T, rows, K, nsk); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ggml_gemm_v16_full_##NAME( \
      const _Float16* __restrict__ xh, const uint8_t* __restrict__ w, \
      float* __restrict__ y, int /*T*/, int rows, int K, int nsk) { \
    ggml_hip::ggml_gemm_v16_sk_impl<QT, true>(xh, w, y, 16, rows, K, nsk); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ver16_ffn_gate_##NAME( \
      const _Float16* xh, const uint8_t* w, float* gate) { \
    ggml_hip::gemm_v16_ffn<QT, false>(xh, w, gate, nullptr); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ver16_ffn_up_##NAME( \
      const _Float16* xh, const uint8_t* w, float* gate, _Float16* act) { \
    ggml_hip::gemm_v16_ffn<QT, true>(xh, w, gate, act); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ggml_gemm_v32_full_##NAME( \
      const _Float16* x, const uint8_t* w, float* y, int, int rows, int K, int nsk) { \
    ggml_hip::gemm_v32<QT, ggml_hip::V32Op::Linear>(x, w, y, rows, K, nsk); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ver32_ffn_gate_##NAME( \
      const _Float16* x, const uint8_t* w, float* gate) { \
    ggml_hip::gemm_v32<QT, ggml_hip::V32Op::Gate>(x, w, gate, 19968, H_DIM, 2); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ver32_ffn_up_##NAME( \
      const _Float16* x, const uint8_t* w, float* gate, _Float16* act) { \
    ggml_hip::gemm_v32<QT, ggml_hip::V32Op::Up>(x, w, gate, 19968, H_DIM, 2, nullptr, nullptr, act); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 4) ggml_dequant_f16_##NAME( \
      const uint8_t* __restrict__ w, _Float16* __restrict__ wslab, \
      int row_off, int slab_rows, int K) { \
    ggml_hip::ggml_dequant_f16_impl<QT>(w, wslab, row_off, slab_rows, K); \
  } \
  extern "C" __global__ void __launch_bounds__(256, 1) ggml_gemm_pre64_##NAME( \
      const _Float16* __restrict__ xh, const uint8_t* __restrict__ w, \
      float* __restrict__ y, int T, int rows, int K, int nsk) { \
    ggml_hip::ggml_gemm_pre64_impl<QT>(xh, w, y, T, rows, K, nsk); \
  } \
  extern "C" __global__ void __launch_bounds__(ggml_hip::pre64_direct_threads<QT>, 1) ggml_gemm_pre64_direct_##NAME( \
      const _Float16* __restrict__ xh, const uint8_t* __restrict__ w, \
      float* __restrict__ y, int T, int rows, int K, int nsk) { \
    ggml_hip::ggml_gemm_pre64_plain<QT>(xh, w, y, rows, K); \
  } \
  extern "C" __global__ void __launch_bounds__(ggml_hip::pre64_direct_threads<QT>, 1) ggml_gemm_pre64_direct_silu_##NAME( \
      const _Float16* __restrict__ xh, const uint8_t* __restrict__ w, \
      const float* __restrict__ gate, _Float16* __restrict__ y, int rows, int K) { \
    ggml_hip::ggml_gemm_pre64_fused<QT, ggml_hip::Pre64Out::SiluPack>(xh, w, y, rows, K, gate); \
  } \
  extern "C" __global__ void __launch_bounds__(ggml_hip::pre64_direct_threads<QT>, 1) ggml_gemm_pre64_direct_sig_##NAME( \
      const _Float16* __restrict__ xh, const uint8_t* __restrict__ w, \
      const float* __restrict__ attn, _Float16* __restrict__ y, int rows, int K) { \
    ggml_hip::ggml_gemm_pre64_fused<QT, ggml_hip::Pre64Out::SigPack>(xh, w, y, rows, K, attn); \
  }

INST_GGML_KERNELS(Q8_0,    8)
INST_GGML_KERNELS(Q2_0,    42)
INST_GGML_KERNELS(Q2_K,    10)
INST_GGML_KERNELS(Q3_K,    11)
INST_GGML_KERNELS(Q4_K,    12)
INST_GGML_KERNELS(Q5_K,    13)
INST_GGML_KERNELS(Q6_K,    14)
INST_GGML_KERNELS(IQ2_XXS, 16)
INST_GGML_KERNELS(IQ2_XS,  17)
INST_GGML_KERNELS(IQ2_S,   22)
INST_GGML_KERNELS(IQ3_XXS, 18)
INST_GGML_KERNELS(IQ3_S,   21)
INST_GGML_KERNELS(IQ1_S,   19)
INST_GGML_KERNELS(IQ1_M,   29)
INST_GGML_KERNELS(IQ4_XS,  23)
#undef INST_GGML_KERNELS
