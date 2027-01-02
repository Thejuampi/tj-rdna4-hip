#pragma once

#include "batch_views.h"
#include "sample_topk.h"
#include "selector.h"
#include <cstdint>
#include <memory>

namespace rdna4 {

class Engine;

// Frozen Phase 0 GPU paired-execution adapter (owned by Track 2).
class BatchGpu {
public:
  explicit BatchGpu(Engine& eng);
  ~BatchGpu();
  BatchGpu(const BatchGpu&) = delete;
  BatchGpu& operator=(const BatchGpu&) = delete;

  void submit_pair(const PairInput& input);

  void commit_tree(const SlotDeviceView& slot,
                   int base_position,
                   int first_feature_row,
                   uint64_t path,
                   int accepted_rows);

  void read_picks(int out32[32]);
  void read_top128(int first_row, topk::Batch& out, double temp = 0.0, double* out_exp_sum = nullptr);
  void read_logits(int global_row, float* dst);

  void inject(const SlotDeviceView& slot,
              int pos,
              int rows,
              int first_feature_row = 0);

  void propose_async(const SlotDeviceView& slot,
                     int anchor,
                     int pos);

  void propose(const SlotDeviceView& slot,
               int anchor,
               int pos,
               int out15[15]);

  bool propose_selector(const SlotDeviceView& slot,
                        int anchor,
                        int pos,
                        selector::SelectorBatch& out);

  // Returns false before any draft ring write when paired proposing is unsupported.
  bool propose_pair(const PairInput& input, int out[2][15]);

  void invalidate(uint64_t binding_generation);

private:
  struct Cache;
  Engine& eng_;
  std::unique_ptr<Cache> cache_;
  void verify_body(const PairInput& input);
  void proposal_body(const PairInput& input);
  void refresh();
};

} // namespace rdna4
