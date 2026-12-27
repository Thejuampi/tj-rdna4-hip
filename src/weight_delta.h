#pragma once

#include "common.h"
#include <array>
#include <vector>

namespace rdna4 {

// GLMDLT01: little-endian header, records and a SHA-256 trailer. Offsets
// point into the contiguous record payload, starting at the eight FP32 gains.
struct DeltaSlot {
  size_t offset = 0;
  int rank = 0;
};
using DeltaSlots = std::array<std::array<DeltaSlot, 2>, LAYERS>;

struct WeightDeltaFile {
  bool residual = false;
  DeltaSlots slots{};
  std::vector<uint8_t> payload;
};

// Entirely CPU-side. Throws before any device allocation on invalid input.
WeightDeltaFile read_weight_delta(const std::string& path, const std::string& base_path);

} // namespace rdna4
