#pragma once

#include "common.h"
#include "batch_kv.h"
#include "batch_views.h"
#include "gguf_reader.h"
#include "safetensors.h"
#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rdna4 {

// Both GGML repackers permute bytes strictly within a 16-row group.
inline constexpr size_t kRepackStagingBytes = 8u << 20;

struct GgufWeight {
  uint8_t* data = nullptr;
  uint32_t type = 0;
  int rows = 0;
  int K = 0;
  size_t allocation_bytes = 0;
};

// P2PERM ternary weight: 100% BIT-EXACT to FP32 scales, ZERO LUT LDS!
struct TernaryWeight {
  uint8_t* p2 = nullptr;    // bit-striped 2-bit ternary [rowblock128][seg128][256][16B]
  uint32_t* gs = nullptr;   // packed g16 | (s8 << 16) [rowblock128][seg128][128]
  float* r = nullptr;       // per-row scale [rows] fp32
  float* d = nullptr;       // Hadamard diagonal [K] fp32
  int rows = 0;
  int K = 0;
};

struct QuantWeight {
  enum Mode { Q4, I8 };
  Mode mode = Q4;
  uint8_t* q = nullptr;     // packed nibbles (+16B tail pad) or int8
  void* s = nullptr;        // _Float16* (if f16_s) or float*
  bool f16_s = false;
  float* d = nullptr;       // Hadamard diagonal [K] fp32
  int rows = 0;
  int K = 0;
};

struct LayerWeights {
  TernaryWeight q_proj, gate_proj, o_proj;
  QuantWeight k_proj, v_proj;
  TernaryWeight mlp_gate, mlp_up, mlp_down;
  GgufWeight g_q, g_k, g_v, g_gate, g_o, g_mlp_gate, g_mlp_up, g_mlp_down;
  float* input_ln = nullptr;
  float* post_attn_ln = nullptr;
  float* pre_ffn_ln = nullptr;
  float* post_ffn_ln = nullptr;
};

// Host-resident embedding table (mmap zero-copy, 0 VRAM).
struct HostEmbed {
  HostEmbed();
  ~HostEmbed();

  bool is_bf16 = false;
  GgufFile gguf;
  const uint16_t* bf16 = nullptr; // [VOCAB, H] bf16 (GGUF)

  SafetensorsFile file;
  const uint8_t* q = nullptr;   // [VOCAB, 2496] 3-bit packed
  const uint16_t* s = nullptr;  // [VOCAB, 104] fp16
  std::vector<float> d;         // [H]
  size_t row_bytes = 0;         // H * 3 / 8 = 2496

  void embed_rows(const int* ids, int T, float* out) const;
  void close();

private:
  struct Bf16Pool;
  mutable std::mutex rows_mutex_;
  mutable std::unique_ptr<Bf16Pool> bf16_pool_;
};

struct ModelWeights {
  bool is_gguf = false;
  std::array<LayerWeights, LAYERS> layers;
  HostEmbed embed;
  QuantWeight head;             // lm_head (ternary model: q4, native F16 scales)
  GgufWeight g_head;            // lm_head (GGUF model)
  float* final_norm = nullptr;  // [H] fp32
  float* invf = nullptr;        // [64] fp32

  std::vector<void*> gpu_allocs;

  // Only decoder FFNs are eligible. Keep the sole copy alive even if a
  // subsequent HIP allocation fails and restoration must be retried.
  struct Parked {
    GgufWeight* weight;
    size_t owner;
    std::unique_ptr<uint8_t[]> bytes;
  };
  std::vector<Parked> parked;
  size_t plan_offload(size_t needed) const;
  void offload(size_t needed);
  void restore();

  static void upload_constants(hipModule_t mod);
  bool load(const std::string& model_path, hipModule_t mod, bool fp32_q4_scales, std::string* err = nullptr);
  bool load_gguf(const std::string& gguf_path, hipModule_t mod, std::string* err = nullptr);
  void free_all();
  ~ModelWeights() { free_all(); }
};

// Paged KV cache pool with NATIVELY TRANSPOSED V layout (zero transpose kernel, zero vt scratch!):
// - 39 sliding layers:
//     slide_k: [SLIDE_LAYERS][WINP=2304][KV_DIM=256] fp16
//     slide_v: [SLIDE_LAYERS][KVH=2][HD=128][WINP=2304] fp16  <-- native Vt!
// - 13 full layers (paged, PAGE_TOKENS=256):
//     full_k:  [cap_pages][PAGE_TOKENS=256][KV_DIM=256] int8
//     full_v:  [cap_pages][KVH=2][HD=128][PAGE_TOKENS=256] int8 <-- native Vt!
//     full_ks: [cap_pages][PAGE_TOKENS][KVH] fp16
//     full_vs: [cap_pages][KVH][PAGE_TOKENS] fp16
struct KVPool {
  _Float16* slide_k_slab = nullptr;
  _Float16* slide_v_slab = nullptr;
  std::array<_Float16*, SLIDE_LAYERS> slide_k{};
  std::array<_Float16*, SLIDE_LAYERS> slide_v{};

  int max_ctx = DEFAULT_MAX_CTX;
  int max_pages = 0;
  int cap_pages = 0;
  std::array<int8_t*, FULL_LAYERS> full_k{};
  std::array<int8_t*, FULL_LAYERS> full_v{};
  std::array<_Float16*, FULL_LAYERS> full_ks{};
  std::array<_Float16*, FULL_LAYERS> full_vs{};
  std::array<int*, FULL_LAYERS> d_ptable{};
  std::array<std::vector<int>, FULL_LAYERS> h_ptable;

  uint64_t generation = 0; // bumped whenever full_k/full_v are reallocated (invalidates HIP graphs)

  // Absent for the identity-only engine. The active binding always occupies
  // the original fields above so existing single-lane kernels need no branches.
  struct Shared {
    BatchPages pages;
    SlotDeviceView secondary;
    std::array<int, FULL_LAYERS * 4> plane_pages{};
    int bound = 0;
    explicit Shared(int capacity) : pages(capacity) { plane_pages.fill(capacity); }
  };
  std::unique_ptr<Shared> shared;
  void grow_physical(int pages);
  bool shrink_physical(int pages);
  void allocate_secondary(bool draft);
  void free_secondary(bool draft_only = false);
  void bind(int slot);
  void upload_map(int slot);
  SlotDeviceView view(int slot) const;
  void init(int max_ctx_tokens, int initial_tokens = 16384);
  bool ensure_tokens(int needed_tokens); // returns true if pool grew (pointers changed)
  int grow_target_pages(int needed_tokens) const; // pages after the next stepped growth (== cap_pages if none)
  bool shrink_to(int target_tokens);     // returns true if pool shrank (pointers changed)
  static constexpr size_t bytes_per_page_all() {
    return 2ull * FULL_LAYERS * PAGE_TOKENS * (KV_DIM * sizeof(int8_t) + KVH * sizeof(_Float16));
  }
  void save_sliding_to_host(std::vector<uint16_t>& dst_k, std::vector<uint16_t>& dst_v) const;
  void restore_sliding_from_host(const std::vector<uint16_t>& src_k, const std::vector<uint16_t>& src_v);
  void free_all();
  ~KVPool() { free_all(); }
};

} // namespace rdna4
