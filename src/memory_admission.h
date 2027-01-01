#pragma once

#include "common.h"
#include "batch_api.h"

#include <cstdint>
#include <string>

namespace rdna4 {

inline constexpr uint64_t kNonLocalLimitBytes = 107374182ull;  // Exclusive, including pending bytes.
inline constexpr uint64_t kMaxNonLocalVramBytes = kNonLocalLimitBytes - 1;
inline constexpr uint64_t kVramSafetyReserveBytes = 256ull << 20;
inline constexpr uint64_t kRamSafetyReserveBytes = 512ull << 20;

// These estimators make no HIP calls. Invalid input, unreadable metadata and
// arithmetic overflow throw, so they cannot masquerade as a zero-byte plan.
uint64_t estimate_kv_vram_bytes(int max_ctx);
// Returns resident weights. The optional load peak includes the repack buffer
// while it is live and is an alternative phase total, not an additional charge.
uint64_t estimate_gguf_weights_vram_bytes(const std::string& path, uint64_t* load_peak_bytes = nullptr);
// DFlash weights, KV rings and device workspace. Graph/runtime costs are separate.
uint64_t estimate_draft_vram_bytes(const std::string& path, int max_t = DEFAULT_MAXT);

// Two active slots need extra LOCAL headroom. Pending NON_LOCAL charges
// also retain the guard even if only one slot is active.
inline constexpr uint64_t kBatchLocalReserve = 328ull << 20;
inline constexpr uint64_t kBatchNonLocalReserve = 4ull << 20;
inline constexpr uint64_t kBatchRuntimeAllowance = 64ull << 20;

struct BatchBudget {
  int max_ctx = DEFAULT_MAX_CTX;
  int capacity = 0;
  int peer_pages = 0;
  uint64_t peer_end = 0;
  bool peer_exclusive = false;
  bool need_secondary = false;
  bool draft = false;
  uint64_t pending_local = 0;
  uint64_t pending_nonlocal = 0;
  int shared_pages = 0;
};

struct TurnPlan {
  AdmitStatus status = AdmitStatus::Rejected;
  int end = 0; // logical horizon, before speculative slack
  int pages = 0, target = 0;
  uint64_t growth = 0, resize_peak = 0, rings = 0, tables = 0, additional = 0;
};
TurnPlan plan_turn(const MemStats&, const BatchBudget&, const TurnDemand&);
bool batch_resident(const MemStats&, bool concurrent, uint64_t extra = 0,
                    uint64_t pending_nonlocal = 0);

struct AdmissionRequest {
  std::string model_id;
  std::string device_label = "gpu";
  int max_ctx = 0;
  bool has_draft = false;
  // Only allocations not yet reflected in the live counters for this phase.
  uint64_t add_vram_local = 0;
  uint64_t add_vram_nonlocal = 0;
  uint64_t add_host_ram = 0;
  std::string phase_name = "pre_load";
  bool allow_fallback = false;
};

bool check_memory_admission(const MemStats& live, const AdmissionRequest& req, std::string& error_out);
bool check_post_load_residency(const MemStats& live, const std::string& model_id,
                               const std::string& device_label, int max_ctx, std::string& error_out);
// Use the request overload when the caller knows whether a draft is loaded.
bool check_post_load_residency(const MemStats& live, const AdmissionRequest& req, std::string& error_out);

} // namespace rdna4
