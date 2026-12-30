// Host-only reader for the independent fixtures in test_weight_delta.py.
#include "weight_delta.h"
#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    auto file = rdna4::read_weight_delta(argv[1], argv[2]);
    std::printf("%d %zu\n", int(file.residual), file.payload.size());
    for (size_t li = 0; li < file.slots.size(); ++li) {
      const auto& layer = file.slots[li];
      for (size_t b = 0; b < layer.size(); ++b) {
        const auto& s = layer[b];
        if (s.rank) std::printf("%zu %zu %d %zu\n", li, b, s.rank, s.offset);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
