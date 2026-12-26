#pragma once

#include "engine.h"
#include "tokenizer.h"
#include <string>
#include <vector>

namespace rdna4 {

struct QualityGateResult {
  bool all_passed = false;
  int passed = 0;
  int total = 0;
};

// Runs Milestone 2 automated quality gates:
//   - Math / reasoning sanity ("2+2=?", multi-step arithmetic)
//   - Code generation sanity (merge sort)
//   - Multi-turn Pi tool-calling (read -> big log -> summary -> write <atem:function_calls>)
//   - Needle-in-a-haystack at specified context lengths (e.g. 16K, 80K, 160K, 256K)
QualityGateResult run_quality_gate(Engine& eng,
                                   const Tokenizer& tok,
                                   const std::vector<int>& needle_depths,
                                   bool run_tools = true,
                                   bool run_basic = true);

} // namespace rdna4
