#pragma once

#include "common.h"
#include <array>
#include <vector>

namespace rdna4 {

// GLMDLT01: little-endian header, records and a SHA-256 trailer. Offsets
// point into the contiguous record payload, starting at the eight FP32 gains.
// Branch IDs are part of the file format. Residual factors follow the gains
// as FP16 B^T[rank, rows] then A[rank, k]. Projection stores only B^T.
enum DeltaBranch : int { DELTA_O = 0, DELTA_DOWN = 1, DELTA_ATTN_GATE = 2 };
struct DeltaShape { int rows, k; };
inline constexpr std::array<DeltaShape, 3> DELTA_SHAPES{{
    {H, Q_DIM}, {H, INTER}, {Q_DIM, H}
}};

struct DeltaSlot {
  size_t offset = 0;
  int rank = 0;
};
using DeltaSlots = std::array<std::array<DeltaSlot, DELTA_SHAPES.size()>, LAYERS>;

struct WeightDeltaFile {
  bool residual = false;
  DeltaSlots slots{};
  std::vector<uint8_t> payload;
};

// Entirely CPU-side. Throws before any device allocation on invalid input.
WeightDeltaFile read_weight_delta(const std::string& path, const std::string& base_path,
                                  const std::array<uint8_t, 32>* pinned_base_sha256 = nullptr);

} // namespace rdna4
