#include "memory_admission.h"

#include "gguf_reader.h"
#include "weights.h"
#ifdef RDNA4_HAS_NPZ_READER
#include "npz_reader.h"
#endif

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace rdna4 {
namespace {

constexpr uint64_t checked_add(uint64_t a, uint64_t b) {
  if (b > UINT64_MAX - a) throw std::overflow_error("VRAM estimate exceeds uint64_t");
  return a + b;
}

constexpr uint64_t checked_mul(uint64_t a, uint64_t b) {
  if (a && b > UINT64_MAX / a) throw std::overflow_error("VRAM estimate exceeds uint64_t");
  return a * b;
}

uint64_t round_up(uint64_t n, uint64_t alignment) {
  return checked_add(n, alignment - 1) / alignment * alignment;
}

// Payload sizes are known. Budget one extra page per HIP allocation for
// allocator bookkeeping, independently of the global WDDM safety reserve.
uint64_t allocation_bytes(uint64_t n) {
  constexpr uint64_t page = 4096;
  return checked_add(round_up(n, page), page);
}

GgufFile open_gguf(const std::string& path) {
  GgufFile file;
  std::string error;
  if (!file.open(path, &error)) throw std::runtime_error(error);
  if (file.tensors().empty()) throw std::invalid_argument("GGUF contains no tensors: " + path);
  return file;
}

// The reader reports zero for unknown GGML types. Also reject truncated
// blocks or wrapped dimensions before using nbytes in an admission plan.
uint64_t tensor_bytes(const GgufTensor& t) {
  const auto type = ggml_type_info(t.type);
  if (!t.nbytes || t.dims.empty() || !type.block_elems || t.dims[0] % type.block_elems != 0) {
    throw std::invalid_argument("Unknown or invalid GGUF tensor size: " + t.name);
  }
  uint64_t bytes = type.block_bytes;
  for (size_t i = 0; i < t.dims.size(); ++i) {
    if (t.dims[i] <= 0) throw std::invalid_argument("Invalid GGUF dimension: " + t.name);
    bytes = checked_mul(bytes, i == 0 ? t.dims[i] / type.block_elems : t.dims[i]);
  }
  if (bytes != t.nbytes) throw std::invalid_argument("Inconsistent GGUF tensor size: " + t.name);
  return t.nbytes;
}

struct DeviceAllocations {
  uint64_t total = 0;

  void add(uint64_t bytes, uint64_t count = 1) {
    total = checked_add(total, checked_mul(count, allocation_bytes(bytes)));
  }
};

// Mirrors DFlashDraft::load. The GGUF loader borrows d_feats for staging.
// Host-pinned positions and ProposalStaging are not device allocations.
void add_draft_workspace(DeviceAllocations& plan, uint64_t max_t, bool gguf) {
  constexpr uint64_t layers = 5, block = 16, kv_width = 8 * HD;
  constexpr uint64_t feature_width = layers * H;
  auto fp32 = [&](uint64_t rows, uint64_t width, uint64_t count = 1) {
    plan.add(checked_mul(checked_mul(rows, width), sizeof(float)), count);
  };

  fp32(block, H);  // expanded mask
  plan.add(WINP * kv_width * sizeof(_Float16), 2 * layers);
  fp32(1, HD / 2);  // inverse frequencies
  fp32(max_t, feature_width);
  const bool borrow = gguf && max_t == DEFAULT_MAXT;
  if (gguf) {
    if (!borrow) plan.add(checked_mul(max_t, feature_width * sizeof(_Float16)));
  } else {
    for (uint64_t width : {uint64_t(Q_DIM), uint64_t(H), uint64_t(INTER), feature_width}) {
      plan.add(checked_mul(max_t, width));
      fp32(max_t, width / 128);
    }
    fp32(block, Q_DIM);
    fp32(block, H, 3);  // du2, dco, dout
    fp32(block, kv_width, 3);
    fp32(block, INTER, 3);  // dm1, dm2, dact
    fp32(max_t, kv_width, 3);
  }
  fp32(block, H, 2);  // dx, du (also dq and dz)
  fp32(block, H / 4);  // dd
  if (!borrow) {
    fp32(max_t, H, 2);
    if (gguf) fp32(1, std::max(4 * block * INTER, checked_mul(4 * kv_width, max_t)));
    else fp32(39 * block, H);
  }
  plan.add(16);  // d_pos
}

} // namespace

bool batch_resident(const MemStats& m, bool concurrent, uint64_t extra, uint64_t pending) {
  if (m.vram_nonlocal_usage > kMaxNonLocalVramBytes) return false;
  if (!m.dxgi_ok || !m.hip_luid_matched)
    return !concurrent && !extra && !pending && !m.dxgi_ok;
  const auto limit = std::min(kMaxNonLocalVramBytes, m.vram_nonlocal_budget);
  if (m.vram_nonlocal_usage > limit || m.vram_local_usage >= m.vram_local_budget) return false;
  const auto nonlocal = limit - m.vram_nonlocal_usage;
  const auto local = m.vram_local_budget - m.vram_local_usage;
  const auto nonlocal_reserve = (concurrent || pending > 0) ? kBatchNonLocalReserve : 0;
  const auto local_reserve = concurrent ? kBatchLocalReserve : kVramSafetyReserveBytes;
  return pending <= nonlocal && nonlocal_reserve <= nonlocal - pending &&
         extra < local && local_reserve < local - extra;
}

TurnPlan plan_turn(const MemStats& m, const BatchBudget& b, const TurnDemand& demand) {
  TurnPlan p;
  if (b.max_ctx <= 0 || b.max_ctx > INT_MAX - WINP ||
      !demand.prompt_tokens || demand.prompt_tokens >= uint32_t(b.max_ctx) ||
      !demand.max_generated || b.capacity < 0 || b.peer_pages < 0) return p;
  const int limit = (b.max_ctx + PAGE_TOKENS - 1) / PAGE_TOKENS;
  if (b.capacity > 2 * limit || b.peer_pages > b.capacity || b.peer_pages > limit) return p;
  const uint64_t total = uint64_t(demand.prompt_tokens) + demand.max_generated + demand.max_inserted;
  p.end = int(std::min<uint64_t>(b.max_ctx, total));
  // Bound mapped lookahead, including handoffs. Concurrency and the
  // request contract still use the complete logical horizon above.
  const auto window = std::min(total, uint64_t(demand.prompt_tokens) + 4096);
  p.pages = (int(std::min<uint64_t>(b.max_ctx, window + 31)) + PAGE_TOKENS - 1) / PAGE_TOKENS;
  const bool pair = b.peer_pages != 0;
  if (b.shared_pages < 0 || b.shared_pages > b.peer_pages || b.shared_pages > p.pages)
    return TurnPlan{};
  constexpr int pair_limit = 100000;
  if (pair && (b.peer_exclusive || demand.exclusive || p.end > pair_limit || b.peer_end > pair_limit)) {
    p.status = AdmitStatus::RequiresSolo;
    return p;
  }
  const int required = b.peer_pages + p.pages - b.shared_pages;
  p.target = stepped_pages(b.capacity, required, limit * 2);
  DeviceAllocations overhead;
  constexpr uint64_t slide = uint64_t(SLIDE_LAYERS) * WINP * KV_DIM * sizeof(_Float16);
  constexpr uint64_t ring = uint64_t(WINP) * 1024 * sizeof(_Float16);
  if (b.need_secondary) {
    p.rings = 2 * slide + (b.draft ? 10 * ring : 0);
    p.tables = checked_mul(limit, FULL_LAYERS * sizeof(int));
    overhead.add(slide, 2);
    if (b.draft) overhead.add(ring, 10);
    overhead.add(limit * sizeof(int), FULL_LAYERS);
  }
  // Charge up to one alignment page plus metadata for each replacement.
  const bool grow = p.target > b.capacity;
  if (grow) overhead.add(4096, 4 * FULL_LAYERS);
  constexpr auto page = KVPool::bytes_per_page_all();
  // A trim need not retire the previous hipMalloc planes from DXGI. On
  // entering long solo sessions, amortize the 52 replacements and graph
  // captures. Buy spare capacity only if the ENTIRE new pool fits alongside
  // the old one, a future secondary and the larger concurrent reserves.
  // No slot owns or maps the spare pages. The pair limit constrains two
  // active requests, not the lifetime of a solo chat. A reclaimed pool
  // after compaction can also start above 128 pages.
  if (grow && !pair && b.draft && !b.need_secondary && !b.pending_local &&
      required > 128 && p.target < limit) {
    auto spare = overhead;
    spare.add(slide, 2);
    spare.add(ring, 10);
    spare.add(limit * sizeof(int), FULL_LAYERS);
    // Bound the search even for very large configured contexts. A failed
    // elective plan leaves the ordinary stepped/exact fallback unchanged.
    int hi = limit;
    while (p.target < hi) {
      const int n = p.target + (hi - p.target + 1) / 2;
      if (batch_resident(m, true, n * page + spare.total + kBatchRuntimeAllowance, b.pending_nonlocal))
        p.target = n;
      else
        hi = n - 1;
    }
  }
  p.growth = checked_mul(p.target - b.capacity, page);
  p.resize_peak = grow ? checked_mul(b.capacity, PAGE_TOKENS * KV_DIM) : 0;
  try {
    p.additional = checked_add(b.pending_local, checked_add(overhead.total, checked_add(p.growth, p.resize_peak)));
    if (pair || p.additional) p.additional = checked_add(p.additional, kBatchRuntimeAllowance);
  } catch (const std::overflow_error&) { return p; }
  // Under pressure, shed the unassigned growth step before shedding DFlash.
  if (grow && p.target > required && !batch_resident(m, pair, p.additional, b.pending_nonlocal)) {
    const auto padding = (p.target - required) * page;
    p.target = required;
    p.growth -= padding;
    p.additional -= padding;
  }
  if (batch_resident(m, pair, p.additional, b.pending_nonlocal)) p.status = AdmitStatus::Granted;
  else if (pair) p.status = AdmitStatus::Wait;
  return p;
}

uint64_t estimate_kv_vram_bytes(int max_ctx) {
  if (max_ctx <= 0) throw std::invalid_argument("max_ctx must be positive");
  constexpr uint64_t sliding = 2ull * SLIDE_LAYERS * WINP * KV_DIM * sizeof(_Float16);
  constexpr uint64_t per_page = KVPool::bytes_per_page_all() + FULL_LAYERS * sizeof(int32_t);
  const auto pages = (static_cast<uint64_t>(max_ctx) + PAGE_TOKENS - 1) / PAGE_TOKENS;
  return checked_add(sliding, checked_mul(pages, per_page));
}

uint64_t estimate_gguf_weights_vram_bytes(const std::string& path, uint64_t* load_peak_bytes) {
  const auto file = open_gguf(path);
  uint64_t resident = 0, final_norm = 0;
  for (const auto& [name, tensor] : file.tensors()) {
    if (name == "token_embd.weight") continue;  // HostEmbed is memory-mapped.
    uint64_t bytes = tensor_bytes(tensor);
    const bool norm = name.ends_with("norm.weight");
    const bool matrix = !norm && tensor.dims.size() >= 2;
    if (matrix) {
      // ModelWeights::load_gguf repacks groups of 16 rows with a 16-byte tail.
      const auto rows = static_cast<uint64_t>(tensor.dims[1]);
      bytes = checked_add(checked_mul(bytes / rows, round_up(rows, 16)), 16);
    } else if (norm) {
      bytes = std::max(bytes, checked_mul(tensor.dims[0], sizeof(float)));
    }
    const auto charge = allocation_bytes(bytes);
    resident = checked_add(resident, charge);
    if (name == "output_norm.weight") final_norm = charge;
  }
  if (!resident) throw std::invalid_argument("GGUF contains no device weights: " + path);
  // One staging buffer spans head and layers, up to the final norm.
  const auto invf = allocation_bytes(HD / 2 * sizeof(float));
  const auto total = checked_add(resident, invf);
  if (load_peak_bytes) {
    *load_peak_bytes = std::max(total, checked_add(resident - final_norm, allocation_bytes(kRepackStagingBytes + 16)));
  }
  return total;
}

uint64_t estimate_draft_vram_bytes(const std::string& path, int max_t) {
  if (max_t < 16) throw std::invalid_argument("DFlash max_t must accommodate a 16-token proposal");
  char magic[4];
  if (!std::ifstream(path, std::ios::binary).read(magic, sizeof(magic))) {
    throw std::runtime_error("Cannot read draft header: " + path);
  }
  const bool gguf = std::string_view(magic, sizeof(magic)) == "GGUF";
  DeviceAllocations plan;
  if (gguf) {
    const auto file = open_gguf(path);
    const auto* arch = file.get_str("general.architecture");
    if (!arch || *arch != "dflash") throw std::invalid_argument("Expected a DFlash GGUF: " + path);
    for (const auto& [name, tensor] : file.tensors()) {
      // Keep the two large selector lookup tables in host RAM; charge only
      // selector_hidden.weight on GPU when present.
      if (name == "selector_predecessor.weight" || name == "selector_successor.weight") continue;
      plan.add(tensor_bytes(tensor));
    }
  } else {
#ifdef RDNA4_HAS_NPZ_READER
    NpzFile file;
    std::string error;
    if (!file.open(path, &error)) throw std::runtime_error(error);
    // NPZ entries may be compressed. Read one at a time for the payload size.
    for (const auto& key : file.keys()) {
      if (key == "mask_row") continue;
      NpyArray array;
      if (!file.read_array(key, array, &error)) throw std::runtime_error(error);
      plan.add(checked_add(array.data.size(), key.ends_with("__q") ? 16 : 0));
    }
#else
    throw std::invalid_argument("Non-GGUF draft requires NPZ reader support: " + path);
#endif
  }
  if (!plan.total) throw std::invalid_argument("Draft contains no device weights: " + path);
  add_draft_workspace(plan, max_t, gguf);
  return plan.total;
}

namespace {

const char* draft_label(const AdmissionRequest& req) {
  return req.has_draft ? "required" : "none";
}

void print_bytes(std::ostream& out, uint64_t bytes) {
  out << bytes << " (" << std::fixed << std::setprecision(3)
      << bytes / 1048576.0 << " MiB, " << bytes / 1073741824.0 << " GiB)";
}

struct AdmissionCheck {
  const AdmissionRequest& req;
  std::string_view phase;
  const char* draft;
  std::string& error;

  bool fits(const char* resource, bool known, uint64_t usage, uint64_t budget,
            uint64_t additional, uint64_t reserve) const {
    // Compare by subtraction so even UINT64_MAX requests cannot wrap to fit.
    // Report the two operands of the failing comparison, including the case
    // where existing usage alone is already outside the allowed budget.
    uint64_t required = additional, available = 0;
    const char* reason;
    if (!known) {
      reason = "telemetry_unavailable";
    } else if (usage > budget) {
      required = usage;
      available = budget;
      reason = "current_usage_exceeds_limit";
    } else if (reserve > budget - usage) {
      required = reserve;
      available = budget - usage;
      reason = "insufficient_safety_reserve";
    } else {
      available = budget - usage - reserve;
      if (additional <= available) return true;
      reason = "insufficient_headroom";
    }

    std::ostringstream out;
    out << "MEMORY_ADMISSION_FAILED model=" << std::quoted(req.model_id)
        << " phase=" << phase << " device=" << req.device_label << " resource=" << resource
        << " reason=" << reason << " required_bytes=";
    print_bytes(out, required);
    out << " available_bytes=";
    if (known) {
      print_bytes(out, available);
      out << " deficit_bytes=" << required - available
          << " usage_bytes=" << usage << " budget_bytes=" << budget;
    } else {
      out << "unknown";
    }
    out << " reserve_bytes=" << reserve << " additional_bytes=" << additional
        << " max_ctx=" << req.max_ctx << " draft=" << draft
        << " fallback=" << (req.allow_fallback ? "not_used" : "disabled")
        << ". No silent context shrink or fallback was performed. "
        << (known ? "Free memory or explicitly change the configuration and retry."
                  : "Restore memory telemetry before retrying.");
    error = out.str();
    return false;
  }
};

bool check_residency(const MemStats& live, const AdmissionRequest& req, const char* draft,
                     std::string& error) {
  error.clear();
  const AdmissionCheck check{req, "post_load", draft, error};
  return check.fits("DXGI_LOCAL", live.dxgi_ok, live.vram_local_usage, live.vram_local_budget, 0, 0) &&
         check.fits("DXGI_NON_LOCAL", live.dxgi_ok, live.vram_nonlocal_usage, kMaxNonLocalVramBytes, 0, 0);
}

} // namespace

bool check_memory_admission(const MemStats& live, const AdmissionRequest& req, std::string& error_out) {
  error_out.clear();
  const AdmissionCheck check{req, req.phase_name, draft_label(req), error_out};
  if (req.add_vram_local &&
      !check.fits("DXGI_LOCAL", live.dxgi_ok, live.vram_local_usage, live.vram_local_budget,
                  req.add_vram_local, kVramSafetyReserveBytes)) return false;

  // Enforce the absolute cap even with no new non-local allocations. Only a
  // purely host-side phase can proceed without any DXGI target to measure.
  if (live.dxgi_ok || req.device_label != "cpu" || req.add_vram_local || req.add_vram_nonlocal) {
    const auto limit = std::min(live.vram_nonlocal_budget, kMaxNonLocalVramBytes);
    if (!check.fits("DXGI_NON_LOCAL", live.dxgi_ok, live.vram_nonlocal_usage, limit,
                    req.add_vram_nonlocal, 0)) return false;
  }
  if (req.add_host_ram || (req.device_label == "cpu" && !live.ram_ok)) {
    if (!check.fits("RAM_PHYSICAL", live.ram_ok, 0, live.ram_avail_phys_bytes,
                    req.add_host_ram, kRamSafetyReserveBytes)) return false;
    if (!check.fits("RAM_COMMIT", live.ram_ok, 0, live.ram_avail_commit_bytes,
                    req.add_host_ram, kRamSafetyReserveBytes)) return false;
  }
  return true;
}

bool check_post_load_residency(const MemStats& live, const std::string& model_id,
                               const std::string& device_label, int max_ctx, std::string& error_out) {
  AdmissionRequest req;
  req.model_id = model_id;
  req.device_label = device_label;
  req.max_ctx = max_ctx;
  return check_residency(live, req, "unknown", error_out);
}

bool check_post_load_residency(const MemStats& live, const AdmissionRequest& req, std::string& error_out) {
  return check_residency(live, req, draft_label(req), error_out);
}

} // namespace rdna4
