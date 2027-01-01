#include "weight_delta.h"
#include <windows.h>
#include <bcrypt.h>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>

#pragma comment(lib, "bcrypt.lib")

namespace rdna4 {
namespace {

using Digest = std::array<uint8_t, 32>;

void check(bool ok, const char* error) {
  if (!ok) throw std::runtime_error(error);
}

Digest file_digest(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const auto canonical = fs::weakly_canonical(fs::path(path), ec);
  const auto size = fs::file_size(canonical, ec);
  const auto mtime = fs::last_write_time(canonical, ec);
  const bool cacheable = !ec;

  struct CachedDigest {
    fs::path path;
    uintmax_t size = 0;
    fs::file_time_type mtime{};
    Digest digest{};
    bool valid = false;
  };
  static std::mutex cache_mu;
  static CachedDigest cached;
  if (cacheable) {
    std::lock_guard lock(cache_mu);
    if (cached.valid && cached.path == canonical && cached.size == size && cached.mtime == mtime) {
      return cached.digest;
    }
  }

  std::ifstream f(path, std::ios::binary);
  check(f.good(), "cannot open Base for SHA-256");
  struct Hash {
    BCRYPT_HASH_HANDLE handle = nullptr;
    ~Hash() { if (handle) BCryptDestroyHash(handle); }
  } hash;
  check(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash.handle, nullptr, 0, nullptr, 0, 0) >= 0,
        "cannot initialize SHA-256");
  std::vector<uint8_t> block(4 << 20);
  while (f) {
    f.read(reinterpret_cast<char*>(block.data()), block.size());
    if (f.gcount())
      check(BCryptHashData(hash.handle, block.data(), static_cast<ULONG>(f.gcount()), 0) >= 0,
            "cannot hash Base");
  }
  Digest result;
  check(f.eof() && !f.bad() && BCryptFinishHash(hash.handle, result.data(), result.size(), 0) >= 0,
        "Base read or SHA-256 failed");
  if (cacheable) {
    std::lock_guard lock(cache_mu);
    cached = {canonical, size, mtime, result, true};
  }
  return result;
}

struct Header {
  char magic[8];
  uint32_t hidden, layers, mode, count;
  Digest base_hash;
};
struct Record {
  uint32_t layer, branch, rank, k;
  float gains[8];
};
static_assert(sizeof(Header) == 56 && sizeof(Record) == 48);

} // namespace

WeightDeltaFile read_weight_delta(const std::string& path, const std::string& base_path,
                                  const Digest* pinned_base_sha256) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  check(f.good(), "cannot open sidecar");
  const auto length = f.tellg();
  constexpr size_t max_bytes = [] {
    size_t bytes = sizeof(Header) + sizeof(Digest);
    for (auto [rows, k] : DELTA_SHAPES)
      bytes += LAYERS * (sizeof(Record) + 8 * (rows + k) * sizeof(uint16_t));
    return bytes;
  }();
  check(length >= std::streamoff(sizeof(Header) + sizeof(Record) + sizeof(Digest)) &&
        length <= std::streamoff(max_bytes), "invalid sidecar size");
  Header h{};
  WeightDeltaFile out;
  out.payload.resize(static_cast<size_t>(length) - sizeof(Digest));
  Digest trailer, digest;
  f.seekg(0);
  f.read(reinterpret_cast<char*>(out.payload.data()), out.payload.size());
  f.read(reinterpret_cast<char*>(trailer.data()), trailer.size());
  std::memcpy(&h, out.payload.data(), sizeof(h));
  check(f.good() && f.peek() == EOF && !std::memcmp(h.magic, "GLMDLT01", 8) &&
        h.hidden == H && h.layers == LAYERS && h.mode <= 1 && h.count &&
        h.count <= LAYERS * DELTA_SHAPES.size(),
        "invalid sidecar header");
  out.residual = h.mode == 1;
  // Hash header and payload exactly as serialized, excluding the trailing digest.
  check(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, out.payload.data(),
                   static_cast<ULONG>(out.payload.size()), digest.data(), digest.size()) >= 0 &&
        trailer == digest, "sidecar checksum mismatch");
  out.payload.erase(out.payload.begin(), out.payload.begin() + sizeof(h));

  size_t pos = 0;
  for (uint32_t i = 0; i < h.count; ++i) {
    Record r;
    check(sizeof(r) <= out.payload.size() - pos, "truncated record header");
    std::memcpy(&r, out.payload.data()+pos, sizeof(r));
    check(r.layer < LAYERS && r.branch < DELTA_SHAPES.size() && r.rank >= 1 && r.rank <= 8 &&
          r.k == uint32_t(DELTA_SHAPES[r.branch].k), "invalid layer, branch, rank or width");
    check(r.branch != DELTA_ATTN_GATE || out.residual, "attn_gate requires residual mode");
    auto& slot = out.slots[r.layer][r.branch];
    check(!slot.rank, "duplicate target");
    slot = {pos + offsetof(Record, gains), static_cast<int>(r.rank)};
    for (unsigned j = 0; j < 8; ++j)
      check(std::isfinite(r.gains[j]) && (j < r.rank ? r.gains[j] != 0 : r.gains[j] == 0),
            "invalid gain");
    pos += sizeof(r);
    const size_t values = r.rank * (DELTA_SHAPES[r.branch].rows + (out.residual ? r.k : 0));
    check(values * 2 <= out.payload.size() - pos, "truncated factors");
    for (size_t j = 0; j < values; ++j) {
      uint16_t half;
      std::memcpy(&half, out.payload.data() + pos + j * 2, 2);
      check((half & 0x7c00) != 0x7c00, "nonfinite factor");
    }
    pos += values * 2;
  }
  check(pos == out.payload.size(), "unexpected trailing data");
  check((pinned_base_sha256 ? *pinned_base_sha256 : file_digest(base_path)) == h.base_hash,
        "wrong Base GGUF (SHA-256 mismatch)");
  return out;
}

} // namespace rdna4
