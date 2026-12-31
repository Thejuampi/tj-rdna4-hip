#pragma once

#include "kernels/verify_tree.h"
#include <array>
#include <cstdint>

namespace rdna4 {

// Frozen Phase 0 GPU slot binding and paired-input views (owned by Track 1).

struct alignas(256) VerifyLanePosition {
  VerifyPosition value{};
};

struct alignas(256) VerifyBatch2Position {
  VerifyLanePosition lane[2]{};
};

static_assert(sizeof(VerifyLanePosition) == 256);
static_assert(sizeof(VerifyBatch2Position) == 512);

struct SlotDeviceView {
  _Float16* slide_k = nullptr;
  _Float16* slide_v = nullptr;

  std::array<int*, 13> pages{};

  std::array<_Float16*, 5> draft_k{};
  std::array<_Float16*, 5> draft_v{};

  uint64_t binding_generation = 0;
};

struct PairInput {
  std::array<int, 32> ids{};
  std::array<VerifyPosition, 2> positions{};
  std::array<SlotDeviceView, 2> slots{};
  // Bit 0: slot 0 is Tree16; Bit 1: slot 1 is Tree16.
  uint8_t tree_mask = 0;
};

} // namespace rdna4
