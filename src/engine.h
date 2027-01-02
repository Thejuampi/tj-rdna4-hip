#pragma once

#include "common.h"
#include "batch_api.h"
#include "disk_kv_cache.h"
#include "server.h"
#include "suffix_draft.h"
#include "weights.h"
#include "kernels/verify_tree.h"
#include <array>
#include <functional>
#include <initializer_list>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace rdna4 {

class DFlashDraft;
class BatchGpu;
class EngineBatchBackend;
struct SequenceState;

struct EngineConfig {
  std::string model_dir = R"(G:\models\Muse-Glimmer-1.5-30B)";
  std::string hsaco_path = "rdna4_kernels.hsaco";
  std::string draft_path;
  std::string weight_delta_path;
  int max_ctx = DEFAULT_MAX_CTX;
  int max_t = DEFAULT_MAXT;
  int initial_kv_tokens = 16384;
  bool fp32_q4_scales = false;
  bool use_graphs = true;
  bool use_spec = true;
  SpecSample spec_sample = SpecSample::Wmma; // --spec-sample=off keeps greedy speculation enabled
  const Tokenizer* tokenizer = nullptr; // Borrowed from the owning model session.
  bool strict_memory = false;
  bool cold_prefix_only = false; // Diagnostic comparisons against a fresh page prefill.
  int context_cache_mib = 2304; // host memory for inactive text conversations, 0 disables
  std::string kv_cache_dir; // empty disables all persistent cache I/O
  int kv_cache_mib = 8192;
  bool conditional_tree = true; // conditional Tree16 scoring in --spec-sample=reject
  int max_slots = 1;
  bool hash_base_for_patches = false;
};

class Engine {
public:
  Engine();
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool init(const EngineConfig& cfg, std::string* err = nullptr);
  size_t estimate_gguf_workspace(int max_t) { return workspace_layout(max_t, true, false); }
  void shutdown();
  void reset();

  // Forward a chunk of tokens (1 <= T <= max_t) starting at pos0.
  // Leaves final hidden states in d_x_ [T, H]. Uses HIP graphs for T==1, T==16, T==256.
  void forward_tokens(const int* ids, int T, int pos0);
  void forward_prompt_slice(const int* ids, const std::vector<ImageSpan>& spans, int pos0, int T);

  // Verify T=16 tokens with lossless FP16-WMMA forward + FP16-WMMA lm_head + GPU argmax.
  // Copies top-1 argmax IDs [16] to h_picks. If h_logits_out != nullptr, also copies [16, VOCAB].
  void verify16(const int* ids16, int pos0, int* h_picks, float* h_logits_out = nullptr);

  // The GGUF head borrows both consecutive FFN slots after the last layer.
  bool can_verify32() const {
    return weights_.is_gguf && cfg_.max_t >= 32 && 2ull * cfg_.max_t * INTER >= 32ull * VOCAB;
  }
  void verify32(const int* ids32, int pos0, int* h_picks, float* h_logits_out = nullptr);

  // Single decode step T=1: runs HIP graph (forward(1) + lm_head + draft_argmax), returns next token.
  // If h_logits_out != nullptr, copies [VOCAB] raw logits to host.
  int decode1(int tok, int pos0, float* h_logits_out = nullptr);

  // Compute lm_head logits for row T-1 of current d_x_.
  void compute_logits_last(int T, float* h_logits, bool raw = true);
  int argmax_last(int T);

  // Optional callback to hook DFlash draft feature capture (layers [1,13,25,37,49]).
  void set_draft_feats(float* d_feats_buf);

  // Prefix-cached generation with request-local suffix, edit and DFlash proposals.
  struct GenStats {
    int cached = 0;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int spec_accepted = 0;
    int spec_rounds = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tps() const { return prefill_ms > 0 ? (prompt_tokens - cached) * 1000.0 / prefill_ms : 0.0; }
    double decode_tps() const { return decode_ms > 0 ? std::max(0, gen_tokens - 1) * 1000.0 / decode_ms : 0.0; }
  };
  std::vector<int> generate_greedy(const std::vector<int>& prompt, int max_new, GenStats* stats = nullptr);
  GenResult generate(const GenRequest& req);
  BatchBackend* batch_backend() noexcept { return batch_.get(); }
  void set_use_spec(bool on) { cfg_.use_spec = on; }
  bool swap_weight_delta(const std::string& new_delta_path, bool new_use_spec, std::string* err = nullptr);
  void clear_prefix_ckpt();
  DFlashDraft* draft() const { return draft_.get(); }
  bool has_draft() const { return draft_ != nullptr; }
  void prepare_bench_prefix(int target_pos, bool with_draft);
  void bench_draft(int pos0);

  // Helpers used by Draft / Benchmarks
  void embed_to_gpu(const int* ids, int T, float* d_dst);
  void launch_kernel(const char* name, int gx, int gy, int gz, int bx, void** args, hipStream_t st = nullptr);
  hipFunction_t get_fn(const char* name);
  void run_lm_head_t16(float* d_in_normed);

  int pos() const { return pos_; }
  int max_ctx() const { return cfg_.max_ctx; }
  hipStream_t stream() const { return stream_; }
  hipModule_t module() const { return mod_; }
  const ModelWeights& weights() const { return weights_; }
  void park_for_vision(size_t bytes);
  void restore_after_vision();
  const EngineConfig& config() const { return cfg_; }
  KVPool& kv() { return kv_; }
  float* d_logits_batch() const { return d_logits_batch_; }
  float* d_xnorm() const { return d_xnorm_; }
  _Float16* d_zh() const { return d_zh_; }
  int* d_pos() const { return d_pos_; }
  int* d_pick_ids() const { return d_pick_ids_; }
  float* d_pick_vals() const { return d_pick_vals_; }
  void upload_pos(int pos0, int slot);
  void wait_h2d(int slot);
  void record_h2d(int slot);
  void ensure_graphs(bool need_ver32 = false, bool need_tree = false, bool sampled_top128 = false);
  void destroy_graphs();
  void profile_at(int pos0);

  // Prefix snapshot management (shared between Engine & Server/Draft)
  PrefixSnapshot& prefix_ckpt() { return ckpt_; }

  struct ProfileBuckets {
    static constexpr int N = 13;
    // 0:rms_norm 1:prep 2:tern_gemm 3:q4_kv 4:qk_rope_kv 5:attn_slide
    // 6:attn_full 7:attn_merge 8:sum_partials 9:lm_head 10:argmax 11:h2d_embed 12:other
    double ms[N] = {};
    int calls[N] = {};
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    int cur = -1;
    void reset() { for (int i = 0; i < N; i++) { ms[i] = 0.0; calls[i] = 0; } }
  };

private:
  friend class BatchGpu;
  friend class DFlashDraft;
  friend class EngineBatchBackend;
  friend struct SequenceState;
  std::unique_ptr<BatchBackend> batch_;
  void init_batch();
  SequenceState* running_ = nullptr;
  void yield_transfer();
  void evict_for(size_t bytes);
  template<bool Batch> GenResult generate_impl(const GenRequest&, SequenceState*);

  // BatchGpu supplies the two kernel ABIs. We own the shared V32 projections,
  // the delta chain, per-half attention/merge and the feature taps.
  using PairWriter = void (*)(Engine&, const PairInput&, int layer);
  void run_forward_pair(const PairInput& input, PairWriter writer);
  bool init_resources(std::string* err);
  void launch_timed(int bucket, const char* name, int gx, int gy, int gz, int bx, void** args);
  void alloc_workspace() { workspace_layout(cfg_.max_t, weights_.is_gguf, true); }
  size_t workspace_layout(int max_t, bool gguf, bool allocate);
  void free_workspace();
  void submit_prefill(int slot, int pos0, int T);
  void run_forward_body(int T, bool with_head, bool tree = false);
  template<bool Patched, bool Paired = false>
  void run_forward_impl(int T, bool with_head, bool tree, const PairInput* pair = nullptr,
                        PairWriter writer = nullptr);
  struct DeviceDelta;
  std::unique_ptr<DeviceDelta> delta_;
  bool load_weight_delta(std::string* err);
  void apply_weight_delta(int layer, int branch, int T, float* y, const float* x,
                          const _Float16* packed);
  void apply_weight_delta_split4(int layer, int branch, int T, float* y, const float* part,
                                 const float* x, const _Float16* packed);
  void run_head_t1(int T);
  void run_verify_head(int T, bool sampled_top128 = false, int first = 0);
  template<class Emit>
  int verify_copy(const int* ids, int width, int active, Emit emit, double& device_ms);
  void submit_verify(const int* ids, int pos0, int T, const VerifyPosition* layout = nullptr,
                     bool sampled_top128 = false, double exp_temp = 0.0);
  hipGraphExec_t& sampled_graph(bool tree);
  void ensure_top128_host(bool need_exp);
  void enqueue_top128(float* logits, topk::Batch& host, double temp, float* device_inv_temp);
  void finish_top128(double* out_exp_sum);
  void commit_tree(uint64_t path, int rows);
  void read_verify(int T, int* picks, float* logits);
  const topk::Batch* read_top128(double temp = 0.0, double* out_exp_sum = nullptr);
  void read_top128_into(float* logits, topk::Batch& host, double temp, double* out_exp_sum);
  float* read_logit_rows(int first, int count);

  void run_linear(const TernaryWeight& w, float* xin, float* out, int T);
  void run_linear_q(const QuantWeight& w, float* xin, float* out, int T);
  void run_o_proj(const TernaryWeight& w, float* attn, float* gate, float* out, int T);
  void run_linear_silu_down(const TernaryWeight& w, float* m1, float* m2, float* out, int T);
  const _Float16* prepare_gguf_input(const float* xin, int T, int K,
                                     std::initializer_list<const GgufWeight*> consumers);
  // T <= 16 or verify32. Write [split][token][row] and leave reduction to the caller.
  void launch_gguf_splitk(const GgufWeight& w, float* xin, float* dst, int T, int nsk, int bucket);
  void run_gguf_linear(const GgufWeight& w, float* xin, float* out, int T, bool x_already_f16 = false,
                       int bucket = 2, const _Float16* packed256 = nullptr, bool verify32 = false);

  EngineConfig cfg_;
  hipModule_t mod_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipStream_t cap_stream_ = nullptr;
  std::unordered_map<std::string, hipFunction_t> fn_cache_;

  ModelWeights weights_;
  KVPool kv_;
  PrefixSnapshot ckpt_;
  PrefixSnapshot replay_anchor_;  // earlier prompt boundary for edits and exact-prompt retries
  int last_prompt_ = 0;
  std::array<SuffixDraft, 2> cached_prompt_sam_{};
  std::list<PrefixSnapshot> inactive_;  // MRU first, scoped to this loaded model
  std::unique_ptr<DiskKVCache> disk_cache_;
  void forget_live_checkpoint();
  void assert_kv_writable(int pos0, int count, int lane = -1) const;
  void guard_prefix_write(int pos0);
  size_t inactive_bytes() const;
  void archive_prefix(bool flush = false);
  bool archive_snapshot(PrefixSnapshot& snapshot, bool flush);
  PrefixSnapshot take_prefix(const std::vector<int>& prompt, const std::vector<ImageSpan>& spans,
                             int longer_than, bool prefer_draft);
  bool transfer_full_prefix(PrefixSnapshot& snapshot, bool restore);
  float* d_draft_feats_ = nullptr;

  // HIP Graph handles (re-captured cleanly if kv_.generation changes)
  uint64_t graph_kv_gen_ = UINT64_MAX;
  bool graphs_warmed_ = false;
  hipGraphExec_t graph_dec1_ = nullptr;     // forward(1) + head(1) + argmax(1)
  hipGraphExec_t graph_ver16_tree_ = nullptr; // captured on first branched verify
  // SequenceState swaps the ordinary handles. Index lazy sampled handles by KV binding.
  hipGraphExec_t graph_ver16_sampled_[2]{};
  hipGraphExec_t graph_ver16_tree_sampled_[2]{};
  hipGraphExec_t graph_ver32_ = nullptr;    // captured on first wide verify
  hipGraphExec_t graph_ver16_ = nullptr;    // forward(16) FP16 + head(16) + argmax(16)
  hipGraphExec_t graph_pre256_ = nullptr;   // forward(256)

  // Single unified GPU scratch arena
  uint8_t* d_arena_ = nullptr;
  size_t arena_bytes_ = 0;
  _Float16* d_wslab_ = nullptr;
  static constexpr size_t WSLAB_HALFS = 32ull * 1024 * 1024; // 64 MiB FP16 dequant slab (1 slab for Q/Gate/O!)

  float* d_eraw_ = nullptr;
  float* d_x_ = nullptr;
  float* d_h_ = nullptr;
  float* d_obuf_ = nullptr;
  float* d_downbuf_ = nullptr;
  float* d_xnorm_ = nullptr;
  float* d_qbuf_ = nullptr;
  float* d_gatebuf_ = nullptr;
  float* d_attnbuf_ = nullptr;
  float* d_gatedbuf_ = nullptr;
  float* d_kbuf_ = nullptr;
  float* d_vbuf_ = nullptr;
  float* d_m1_ = nullptr;
  float* d_m2_ = nullptr;
  float* d_act_ = nullptr;
  float* d_z_ = nullptr;
  _Float16* d_zh_ = nullptr;
  int8_t* d_qa_ = nullptr;
  float* d_asc_ = nullptr;
  float* d_part_ = nullptr;
  float* d_attn_acc_ = nullptr;
  float* d_attn_m_ = nullptr;
  float* d_attn_l_ = nullptr;
  float* d_logits_batch_ = nullptr; // 16 rows, or 32 across both FFN slots
  float* d_inv_temp_ = nullptr;     // tail of the single-lane position upload
  int* d_pos_ = nullptr;            // one or two linear bases, or a VerifyPosition
  int* d_pick_ids_ = nullptr;       // [32]
  float* d_pick_vals_ = nullptr;    // [32]

  // Double-buffered pinned host staging + event fences (zero async race!)
  float* h_eraw_[2] = {nullptr, nullptr};
  int* h_pos_[2] = {nullptr, nullptr};
  hipEvent_t ev_h2d_[2] = {nullptr, nullptr};
  int h2d_slot_ = 0;
  int* h_pick_ids_ = nullptr;       // [32]
  // Lazy pinned staging. Greedy requests allocate neither buffer.
  topk::Batch* h_top128_ = nullptr;
  float* h_exp_parts_ = nullptr;
  float* h_verify_logits_ = nullptr;

  // Only ordinary text can trade a resident draft for memory headroom.
  bool can_shed_draft(bool protect_draft) const {
    return draft_ && !cfg_.strict_memory && !protect_draft;
  }
  void prepare_kv(int needed_tokens, bool allow_reload, bool protect_draft);
  void check_vram_pressure(int needed_tokens, bool protect_draft);
  void shed_draft();
  void maybe_reload_draft();
  void reload_admitted_draft();
  void defer_draft_reload();
  double draft_reload_after_ms_ = 0;
  double draft_cooldown_ms_ = 0;
  double draft_backoff_reset_ms_ = 0;

  int pos_ = 0;
  std::vector<int> resident_ids_;
  std::vector<ImageSpan> resident_spans_;
  // Includes uncommitted speculative rows and conservative snapshot bounds.
  RingWrites target_writes_, draft_writes_;
  std::unique_ptr<DFlashDraft> draft_;
  ProfileBuckets* prof_ = nullptr;
};

} // namespace rdna4
