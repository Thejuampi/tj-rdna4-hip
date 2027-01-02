#pragma once

#include "engine.h"
#include "batch_views.h"
#include "sample_topk.h"
#include "selector.h"
#include <array>
#include <string>
#include <vector>

namespace rdna4 {

struct DraftLinear {
  enum Format { NpzQ4, Q4_K, BF16 } format = NpzQ4;
  uint8_t* data = nullptr;
  float* scales = nullptr; // NPZ only. Q4_K carries its own scales and minima.
  int rows = 0;
  int K = 0;
};

struct DraftLayer {
  float* attn_norm = nullptr;
  float* ffn_norm = nullptr;
  float* attn_q_norm = nullptr;
  float* attn_k_norm = nullptr;
  float* attn_conv_base = nullptr;
  float* ffn_conv_base = nullptr;
  DraftLinear attn_conv_proj, ffn_conv_proj;
  DraftLinear q, k, v, o;
  DraftLinear gate, up, down;
};

class DFlashDraft {
public:
  DFlashDraft() = default;
  ~DFlashDraft();
  DFlashDraft(const DFlashDraft&) = delete;
  DFlashDraft& operator=(const DFlashDraft&) = delete;

  bool load(Engine& eng, const std::string& path, std::string* err = nullptr);
  void free_all();

  // Encode teacher captured features [0..T) at positions [p0..p0+T) into draft KV rings.
  void inject(Engine& eng, int p0, int T, int feature_row = 0);

  // Propose 15 candidate tokens for positions [pos+1..pos+15] (row0 = anchor).
  // Uses a single HIP Graph for the entire 5-block draft + teacher lm_head + argmax!
  void propose_async(Engine& eng, int anchor_tok, int pos);
  void propose(Engine& eng, int anchor_tok, int pos, int out15[15]);

  // Borrow the caller's pinned batch. Only rows 1..15 are written. False
  // means unsupported, before any staging, graph launch or ring write.
  bool propose_tree(Engine& eng, int anchor_tok, int pos, topk::Batch* pinned_out);

  bool has_selector() const {
    return ready_ && d_sel_hidden_ && !sel_prev_.empty() && !sel_next_.empty() &&
           selector::env_enabled();
  }
  bool fast_head(Engine& eng) const;
  selector::SelectorView selector_view(const selector::SelectorBatch* batch) const {
    return has_selector() && batch ? selector::SelectorView{sel_prev_.data(), sel_next_.data(), batch}
                                   : selector::SelectorView{};
  }
  const selector::SelectorBatch* propose_selector(Engine& eng, int anchor_tok, int pos);

  void save_kv_to_host(std::vector<std::vector<uint16_t>>& dk, std::vector<std::vector<uint16_t>>& dv) const;
  void restore_kv_from_host(const std::vector<std::vector<uint16_t>>& dk, const std::vector<std::vector<uint16_t>>& dv);

  // The GPU owner drains and invalidates BatchGpu before releasing a binding.
  void bind_primary(SlotDeviceView& slot) const;
  bool bind_secondary(SlotDeviceView& slot);
  void release_secondary();

  float* d_feats() const { return d_feats_; }
  bool ready() const { return ready_; }

private:
  friend class BatchGpu;
  friend struct DraftSweep; // check_decode compares the sequential body on identical captures
  bool load_npz(const std::string& path, std::string* err);
  bool load_gguf(Engine& eng, const std::string& path, std::string* err);
  void upload_mask(const void* row);
  void ensure_graphs(Engine& eng);
  void destroy_graphs();
  void run_inject_body(Engine& eng, int T, const SlotDeviceView* slot = nullptr, int first = 0);
  enum class ProposeHead { Argmax, Top128, Selector };
  void run_propose_body(Engine& eng, bool tree = false, const SlotDeviceView* slot = nullptr);
  void run_propose_head(Engine& eng, ProposeHead head, const SlotDeviceView* slot = nullptr);
  void run_propose_selector_body(Engine& eng, const SlotDeviceView* slot = nullptr);
  void run_gguf_kv(Engine& eng, int layer, int T, float* input, bool prepared, const SlotDeviceView* slot = nullptr);
  void run_npz_gemm(Engine& eng, const DraftLinear& w, float* out, int T);
  // A null output leaves ordered split planes for the next consumer.
  int run_gguf_linear(Engine& eng, const DraftLinear& w, float* xin, float* out, int T, bool prepared);
  void run_lin(Engine& eng, const DraftLinear& w, float* xin, float* out, int T, bool prepared = false);
  void run_rms(Engine& eng, float* x, float* w, float* y, int T);

  bool ready_ = false;
  int maxt_ = DEFAULT_MAXT;
  int inject_group_ = 5; // fixed at load, before graph capture
  std::vector<void*> gpu_allocs_;

  DraftLinear fc_;
  float* enc_norm_ = nullptr;
  float* output_norm_ = nullptr;
  float* mask_rows_ = nullptr; // [16, H]
  std::array<DraftLayer, 5> layers_;
  std::array<_Float16*, 5> kvK_{}; // [WINP, 1024]
  std::array<_Float16*, 5> kvV_{}; // [WINP, 1024]
  _Float16* secondary_ = nullptr; // one contiguous K/V allocation, owned separately
  float* invf_ = nullptr;

  // Scratch buffers
  float* d_feats_ = nullptr; // [MAXT, 33280]
  _Float16* d_half_ = nullptr; // GGUF only, [MAXT, 5*H] including the wider encoder input
  std::array<int8_t*, 4> d_qa_{};   // K in {4096, 6656, 19968, 33280}
  std::array<float*, 4> d_asc_{};
  float* d_dx_ = nullptr;
  float* d_du_ = nullptr;
  float* d_du2_ = nullptr;
  float* d_dd_ = nullptr;
  float* d_dq_ = nullptr;
  float* d_dkn_ = nullptr;
  float* d_dk_ = nullptr;
  float* d_dv_ = nullptr;
  float* d_da_ = nullptr;
  float* d_dout_ = nullptr;
  float* d_dco_ = nullptr;
  float* d_dm1_ = nullptr;
  float* d_dm2_ = nullptr;
  float* d_dact_ = nullptr;
  float* d_dz_ = nullptr;
  float* d_denc_ = nullptr;
  float* d_dencn_ = nullptr;
  float* d_dkraw_ = nullptr;
  float* d_dknI_ = nullptr;
  float* d_dvraw_ = nullptr;
  float* d_part_ = nullptr; // reusable FP32 split-K partials
  size_t part_bytes_ = 0;
  int* d_pos_ = nullptr; // injection and BatchGpu positions
  int* d_prop_pos_ = nullptr; // single-slot proposal, same allocation
  int* h_pos_[2] = {nullptr, nullptr};
  hipEvent_t ev_h2d_[2] = {nullptr, nullptr};
  int h2d_slot_ = 0;
  struct ProposalStaging {
    int pos;
    int picks[15];
    float anchor[H];
  };
  // Slot 0 is synchronous / BatchGpu staging. Async calls alternate 1 and 2.
  ProposalStaging* h_proposal_ = nullptr;
  hipEvent_t ev_proposal_[2]{};
  int proposal_slot_ = 0;
  void upload_proposal(Engine& eng, int anchor_tok, int pos, ProposalStaging& host);
  void run_selector_copy(Engine& eng);
  hipGraphExec_t graph_propose_ = nullptr;
  hipGraphExec_t graph_propose_tree_ = nullptr;
  hipGraphExec_t graph_propose_sel_ = nullptr;
  uint16_t* d_sel_hidden_ = nullptr; // [256, H] BF16 on GPU (~3.25 MiB)
  std::vector<uint16_t> sel_prev_;   // [VOCAB, 256] BF16 in host RAM (~98.66 MiB)
  std::vector<uint16_t> sel_next_;   // [VOCAB, 256] BF16 in host RAM (~98.66 MiB)
  selector::SelectorBatch* h_selector_ = nullptr;
  topk::Batch* tree_output_ = nullptr; // borrowed D2H destination bound in the graph
  std::array<hipGraphExec_t, 16> graph_inject_{}; // exact width T at index T-1
  hipGraphExec_t graph_inject_max_ = nullptr;
};

} // namespace rdna4
