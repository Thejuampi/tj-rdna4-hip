#include "disk_kv_cache.h"
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <condition_variable>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <stdexcept>
#include <unordered_map>
#if defined(__SHA__) || defined(__SSE4_2__)
#include <immintrin.h>
#endif

namespace rdna4 {

size_t PrefixSnapshot::host_bytes() const {
  size_t bytes = full_bytes() + prefix_ids.capacity() * sizeof(int) +
                 image_spans.capacity() * sizeof(ImageSpan);
  bytes += (slide_k.capacity() + slide_v.capacity()) * sizeof(uint16_t);
  for (const auto& k : draft_k) bytes += k.capacity() * sizeof(uint16_t);
  for (const auto& v : draft_v) bytes += v.capacity() * sizeof(uint16_t);
  return bytes;
}

bool PrefixSnapshot::valid_windows() const {
  if (slide_k.size() != disk_kv::slide_words || slide_v.size() != disk_kv::slide_words ||
      draft_k.size() != draft_v.size() ||
      (!draft_k.empty() && draft_k.size() != disk_kv::draft_layers)) return false;
  for (size_t i = 0; i < draft_k.size(); ++i)
    if (draft_k[i].size() != disk_kv::draft_words || draft_v[i].size() != disk_kv::draft_words) return false;
  return true;
}

namespace disk_kv {
namespace fs = std::filesystem;
static_assert(std::endian::native == std::endian::little && sizeof(int) == 4);
constexpr uint32_t version = 1;

// FIPS 180-4. The host build targets the local CPU. The scalar path gives
// identical keys on machines or replay builds without SHA instructions.
class Sha256 {
  uint32_t s[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                   0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  uint8_t tail[64]{};
  uint64_t length = 0;

  void compress(const uint8_t* p) {
    static constexpr uint32_t k[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
      0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
      0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
      0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
      0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#if defined(__SHA__)
    // SHA256RNDS2 interleaves ABEF and CDGH, low lane last.
    __m128i ab = _mm_set_epi32(s[0],s[1],s[4],s[5]);
    __m128i cd = _mm_set_epi32(s[2],s[3],s[6],s[7]);
    const auto ab0 = ab, cd0 = cd;
    __m128i w[4];
    for (int i = 0; i < 16; ++i) {
      auto& word = w[i % 4];
      if (i < 4) {
        word = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i*16)),
                               _mm_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12));
      } else {
        word = _mm_sha256msg1_epu32(word, w[(i+1)%4]);
        word = _mm_add_epi32(word, _mm_alignr_epi8(w[(i+3)%4], w[(i+2)%4], 4));
        word = _mm_sha256msg2_epu32(word, w[(i+3)%4]);
      }
      auto msg = _mm_add_epi32(word, _mm_loadu_si128(reinterpret_cast<const __m128i*>(k + 4*i)));
      cd = _mm_sha256rnds2_epu32(cd, ab, msg);
      ab = _mm_sha256rnds2_epu32(ab, cd, _mm_shuffle_epi32(msg, 0x0e));
    }
    ab = _mm_shuffle_epi32(_mm_add_epi32(ab, ab0), 0x1b);
    cd = _mm_shuffle_epi32(_mm_add_epi32(cd, cd0), 0x1b);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(s), _mm_unpacklo_epi64(ab, cd));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(s+4), _mm_unpackhi_epi64(ab, cd));
#else
    using std::rotr;
    uint32_t w[64];
    auto [a,b,c,d,e,f,g,h] = s;
    for (int i = 0; i < 64; ++i) {
      if (i < 16) {
        w[i] = uint32_t(p[0])<<24 | uint32_t(p[1])<<16 | uint32_t(p[2])<<8 | p[3];
        p += 4;
      } else {
        auto x = w[i-15], y = w[i-2];
        w[i] = w[i-16] + (rotr(x,7)^rotr(x,18)^(x>>3)) + w[i-7] + (rotr(y,17)^rotr(y,19)^(y>>10));
      }
      auto t = h + (rotr(e,6)^rotr(e,11)^rotr(e,25)) + ((e&f)^(~e&g)) + k[i] + w[i];
      auto u = (rotr(a,2)^rotr(a,13)^rotr(a,22)) + ((a&b)^(a&c)^(b&c));
      h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
    }
    s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
#endif
  }
public:
  void add(const void* data, size_t n) {
    auto p = static_cast<const uint8_t*>(data);
    size_t used = length % 64;
    length += n;
    if (used) {
      auto take = std::min(64 - used, n);
      std::memcpy(tail + used, p, take);
      if (used + take != 64) return;
      compress(tail);
      n -= take;
      p += take;
    }
    while (n >= 64) { compress(p); p += 64; n -= 64; }
    if (n) std::memcpy(tail, p, n);
  }
  template<class T> void field(const T& value) { add(&value, sizeof(value)); }
  Hash finish() {
    uint8_t pad[72] = {0x80};
    size_t n = 64 - (length + 8) % 64;
    for (int i = 0; i < 8; ++i) pad[n+7-i] = uint8_t((length * 8) >> (8*i));
    add(pad, n + 8);
    Hash out;
    for (int i = 0; i < 32; ++i) out[i] = uint8_t(s[i/4] >> (24 - (i%4)*8));
    return out;
  }
};

// CRC-32C (Castagnoli), incremental across discontiguous host rings.
uint32_t crc(uint32_t previous, const void* data, size_t n) {
  auto p = static_cast<const uint8_t*>(data);
  uint32_t c = ~previous;
#if defined(__SSE4_2__)
  while (n >= 8) {
    uint64_t word;
    std::memcpy(&word, p, 8);
    c = uint32_t(_mm_crc32_u64(c, word));
    p += 8; n -= 8;
  }
  while (n--) c = _mm_crc32_u8(c, *p++);
#else
  static constexpr auto table = [] {
    std::array<uint32_t, 256> t{};
    for (unsigned i = 0; i < 256; ++i) {
      auto v = i;
      for (int j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1) ? 0x82f63b78u : 0);
      t[i] = v;
    }
    return t;
  }();
  while (n--) c = (c >> 8) ^ table[(c ^ *p++) & 255];
#endif
  return ~c;
}

std::string hex(const Hash& h) {
  constexpr char alphabet[] = "0123456789abcdef";
  std::string name(64, '0');
  for (size_t i = 0; i < h.size(); ++i) {
    name[2*i] = alphabet[h[i] >> 4];
    name[2*i+1] = alphabet[h[i] & 15];
  }
  return name;
}

struct Handle {
  HANDLE h = INVALID_HANDLE_VALUE;
  Handle() = default;
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() { close(); }
  void close() {
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    h = INVALID_HANDLE_VALUE;
  }
  bool open(const fs::path& path) {
    h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                    FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    return h != INVALID_HANDLE_VALUE;
  }
  uint64_t bytes() const {
    LARGE_INTEGER size;
    return GetFileSizeEx(h, &size) ? uint64_t(size.QuadPart) : UINT64_MAX;
  }
  bool read(void* data, size_t n) const {
    DWORD got = 0;
    return n <= MAXDWORD && ReadFile(h, data, DWORD(n), &got, nullptr) && got == n;
  }
};

// Keep file I/O ordered. A bounded set of CPU workers checks and scatters
// disjoint pages while the calling thread reads ahead. On any failure the
// destructors drain all callbacks before the destination can be discarded.
struct Block {
  std::unique_ptr<uint8_t[]> data;
  size_t index = 0, n = 0;
  uint32_t checksum = 0;
};

template<class Read, class Consume>
bool read_blocks(size_t count, size_t width, Read read, Consume consume) {
  struct Slot : Block {
    PTP_WORK work = nullptr;
    Consume* action = nullptr;
    bool ok = true;
    static void CALLBACK run(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK) {
      auto& slot = *static_cast<Slot*>(context);
      slot.ok = (*slot.action)(slot);
    }
    bool wait() {
      if (work) WaitForThreadpoolWorkCallbacks(work, FALSE);
      return ok;
    }
    ~Slot() {
      if (work) { wait(); CloseThreadpoolWork(work); }
    }
  };
  Slot slots[4];
  for (size_t i = 0; i < count; ++i) {
    auto& slot = slots[i % std::size(slots)];
    if (!slot.wait()) return false;
    if (!slot.data) {
      slot.data = std::make_unique_for_overwrite<uint8_t[]>(width);
      slot.action = &consume;
      if (count > 1) slot.work = CreateThreadpoolWork(Slot::run, &slot, nullptr);
    }
    slot.index = i;
    if (!read(slot)) return false;
    if (slot.work) SubmitThreadpoolWork(slot.work);
    else if (!consume(slot)) return false;
  }
  for (auto& slot : slots) if (!slot.wait()) return false;
  return true;
}

struct ModelInput : Handle {
  Hash digest{};
  std::optional<Hash> whole;
  bool same_file(const ModelInput& old) const {
    // Both handles deny writes and deletes and overlap in lifetime. A path,
    // size or timestamp match alone is insufficient for a cache hit.
    FILE_ID_INFO a{}, b{};
    return old.h != INVALID_HANDLE_VALUE &&
           GetFileInformationByHandleEx(h, FileIdInfo, &a, sizeof(a)) &&
           GetFileInformationByHandleEx(old.h, FileIdInfo, &b, sizeof(b)) &&
           a.VolumeSerialNumber == b.VolumeSerialNumber &&
           std::memcmp(&a.FileId, &b.FileId, sizeof(a.FileId)) == 0;
  }
};

using ModelInputs = std::array<ModelInput, 3>;

Hash fingerprint(const Model& model, ModelInputs& inputs, const ModelInputs* previous,
                 uint64_t& bytes_read) {
  Sha256 sha;
  sha.field("TJ-KV-GGUF");
  sha.field(version);
  sha.field(uint64_t(model.kv_mode.size()));
  sha.add(model.kv_mode.data(), model.kv_mode.size());
  if (model.gguf.empty() || model.kv_mode.empty()) throw std::runtime_error("missing GGUF or KV mode");
  constexpr size_t chunk = 4 << 20;
  int i = 0;
  for (auto* path : {&model.gguf, &model.patch, &model.draft}) {
    auto& f = inputs[i++];
    sha.field(uint8_t(!path->empty()));
    if (path->empty()) continue;
    if (!f.open(*path)) throw std::runtime_error("cannot open model input");
    auto left = f.bytes();
    if (!left || left == UINT64_MAX) throw std::runtime_error("invalid model size");
    sha.field(left);
    const bool need_whole = path == &model.gguf && model.hash_base_for_patches;
    const auto* old = previous ? &(*previous)[i-1] : nullptr;
    if (old && path != &model.patch && (!need_whole || old->whole) && f.same_file(*old)) {
      f.digest = old->digest;
      f.whole = old->whole;
      sha.field(f.digest);
      continue;
    }
    bytes_read += left;
    Sha256 digest, whole;
    if (path != &model.patch && left > chunk) {
      // Large model files use an ordered list of SHA-256 leaves. Every
      // tensor byte participates, independent of path, timestamp or CPU.
      std::vector<Hash> leaves((left + chunk - 1) / chunk);
      auto read = [&](Block& b) {
        b.n = std::min<uint64_t>(left, chunk);
        left -= b.n;
        if (!f.read(b.data.get(), b.n)) return false;
        // GLMDLT01 needs the ordinary SHA-256 of the base. Feed it in
        // file order before dispatching the independent KV leaf hashes.
        if (need_whole) whole.add(b.data.get(), b.n);
        return true;
      };
      if (!read_blocks(leaves.size(), chunk, read, [&](const Block& b) noexcept {
        Sha256 leaf;
        leaf.add(b.data.get(), b.n);
        leaves[b.index] = leaf.finish();
        return true;
      })) throw std::runtime_error("cannot fingerprint model input");
      digest.add(leaves.data(), leaves.size() * sizeof(Hash));
      if (need_whole) f.whole = whole.finish();
    } else {
      auto block = std::make_unique_for_overwrite<uint8_t[]>(std::min<uint64_t>(left, chunk));
      while (left) {
        auto n = std::min<uint64_t>(left, chunk);
        if (!f.read(block.get(), n)) throw std::runtime_error("cannot fingerprint model input");
        digest.add(block.get(), n);
        left -= n;
      }
    }
    f.digest = digest.finish();
    if (need_whole && !f.whole) f.whole = f.digest; // Single chunk.
    sha.field(f.digest);
  }
  return sha.finish();
}

bool valid_spans(const int* ids, size_t n, std::span<const ImageSpan> spans) {
  size_t cursor = 0;
  for (const auto& sp : spans) {
    if (!sp.count || !sp.image || sp.image->width <= 0 || sp.image->rows <= 0) return false;
    const size_t width = size_t(sp.image->width);
    const size_t rows = size_t(sp.image->rows);
    if (rows > SIZE_MAX / width || sp.image->fp32.size() != rows * width) return false;
    if (sp.begin < cursor || sp.begin > n || sp.count > n - sp.begin) return false;
    if (sp.row0 > rows || sp.count > rows - sp.row0) return false;
    for (size_t i = cursor; i < sp.begin; ++i)
      if (ids[i] == kImageRow) return false;
    const size_t end = size_t(sp.begin) + sp.count;
    for (size_t i = sp.begin; i < end; ++i)
      if (ids[i] != kImageRow) return false;
    cursor = end;
  }
  for (size_t i = cursor; i < n; ++i)
    if (ids[i] == kImageRow) return false;
  return true;
}

std::vector<ImageSpan> clip_spans_kv(std::span<const ImageSpan> spans, uint32_t limit) {
  std::vector<ImageSpan> out;
  for (const auto& sp : spans) {
    if (sp.begin >= limit) break;
    ImageSpan c = sp;
    if (c.begin + c.count > limit) c.count = limit - c.begin;
    if (c.count) out.push_back(std::move(c));
  }
  return out;
}

std::vector<Hash> chain(Hash parent, const int* ids, std::span<const ImageSpan> spans, size_t count) {
  std::vector<Hash> pages(count);
  size_t si = 0;
  for (size_t p = 0; p < count; ++p) {
    const size_t p0 = p * tokens, p1 = p0 + tokens;
    Sha256 h;
    h.field(parent);
    h.add(ids + p0, tokens * sizeof(int));
    while (si < spans.size() && size_t(spans[si].begin) + spans[si].count <= p0) ++si;
    for (size_t j = si; j < spans.size() && spans[j].begin < p1; ++j) {
      const auto& sp = spans[j];
      const size_t lo = std::max(p0, size_t(sp.begin));
      const size_t hi = std::min(p1, size_t(sp.begin) + sp.count);
      const uint32_t width = uint32_t(sp.image->width);
      const uint32_t rel = uint32_t(lo - p0);
      const uint32_t len = uint32_t(hi - lo);
      h.field("TJ-KV-IMG");
      h.field(rel);
      h.field(len);
      h.field(width);
      const float* rows = sp.image->fp32.data() + (size_t(sp.row0) + (lo - sp.begin)) * width;
      h.add(rows, size_t(len) * width * sizeof(float));
    }
    pages[p] = parent = h.finish();
  }
  return pages;
}

// Keep the v1 file layout and the original cold namespace. The same token
// prefix can have different native KV after different batching/decoding paths.
// Bind each live page to its bytes so dedup cannot splice those paths together.
Hash live_page(const Hash& prefix, const uint8_t* bytes) {
  Sha256 h;
  h.field(prefix);
  h.add(bytes, page_bytes);
  return h.finish();
}

struct PageHeader {
  char magic[8] = "TJKVP01";
  uint32_t schema = version, index = 0;
  Hash hash{};
  uint32_t bytes = page_bytes, checksum = 0;
};
constexpr size_t page_file_bytes = page_bytes + sizeof(PageHeader);

struct TipHeader {
  char magic[8] = "TJKVT01";
  uint32_t schema = version, aligned = 0, has_draft = 0, ring_crc = 0;
  Hash model{}, manifest{};
  size_t count() const { return aligned / tokens; }
  uint64_t ring_bytes() const {
    return 4ull * (slide_words + (has_draft ? draft_layers * draft_words : 0));
  }
  uint64_t bytes() const {
    return sizeof(*this) + count() * sizeof(Hash) + uint64_t(aligned) * sizeof(int) + ring_bytes();
  }
  uint64_t total() const { return bytes() + count() * page_file_bytes; }
};
static_assert(sizeof(PageHeader) == 56 && sizeof(TipHeader) == 88);

struct Tip {
  TipHeader header;
  uint64_t stored_bytes = 0;
  std::vector<Hash> pages;
  fs::file_time_type used;
  Hash id() const {
    Sha256 h;
    h.field("TJ-KV-TIP");
    h.field(pages.back());
    h.field(header.has_draft);
    return h.finish();
  }
  Hash manifest() const {
    Sha256 h;
    h.add(&header, offsetof(TipHeader, manifest));
    h.add(pages.data(), pages.size() * sizeof(Hash));
    return h.finish();
  }
};

// One scratch page is enough in either direction. Native Vt and both scale
// planes are contiguous over one page despite their different inner strides.
void copy_page(const PrefixSnapshot& s, size_t index, uint8_t* page, bool restore) {
  const size_t count = s.aligned_pos / tokens;
  uint8_t* layer = s.full.get();
  for (int i = 0; i < layers; ++i) {
    auto copy = [&](size_t offset, size_t width) {
      auto* plane = layer + offset * count + index * width;
      if (restore) std::memcpy(plane, page, width);
      else std::memcpy(page, plane, width);
      page += width;
    };
    copy(0, values);                 // K
    copy(2 * values, scales);        // K scales
    copy(values, values);            // Vt
    copy(2 * values + scales, scales);
    layer += 2 * (values + scales) * count;
  }
}

template<class Snapshot, class Visit>
bool rings(Snapshot& s, Visit visit) {
  auto plane = [&](auto& v) { return visit(v.data(), v.size() * sizeof(uint16_t)); };
  if (!plane(s.slide_k) || !plane(s.slide_v)) return false;
  for (size_t i = 0; i < s.draft_k.size(); ++i)
    if (!plane(s.draft_k[i]) || !plane(s.draft_v[i])) return false;
  return true;
}

bool valid(const PrefixSnapshot& s) {
  return s.full && s.aligned_pos > 0 &&
         s.aligned_pos % tokens == 0 && s.prefix_ids.size() == size_t(s.aligned_pos) &&
         s.valid_windows() &&
         valid_spans(s.prefix_ids.data(), s.prefix_ids.size(), s.image_spans);
}

// File locks serialize admission, publication, lookup and GC across engines
// sharing a directory. The OS releases the lock if the writer disappears.
struct DirectoryLock {
  Handle file;
  explicit DirectoryLock(const fs::path& root) {
    file.h = CreateFileW((root / L".lock").c_str(), GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, 0, nullptr);
    OVERLAPPED offset{};
    if (file.h == INVALID_HANDLE_VALUE ||
        !LockFileEx(file.h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &offset))
      throw std::runtime_error("cannot lock directory");
  }
};

class Publication {
  fs::path dest, temp;
  Handle file;
public:
  explicit Publication(const fs::path& path) : dest(path), temp(path) {
    static std::atomic<uint64_t> sequence{0};
    temp += L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(++sequence);
    file.h = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, 0, nullptr);
    if (file.h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create temporary file");
  }
  ~Publication() {
    file.close();
    if (!temp.empty()) DeleteFileW(temp.c_str());
  }
  void write(const void* p, size_t n) const {
    DWORD wrote = 0;
    if (n > MAXDWORD || !WriteFile(file.h, p, DWORD(n), &wrote, nullptr) || wrote != n)
      throw std::runtime_error("short write");
  }
  void publish() {
    if (!FlushFileBuffers(file.h)) throw std::runtime_error("flush failed");
    file.close();
    if (!MoveFileExW(temp.c_str(), dest.c_str(), MOVEFILE_WRITE_THROUGH))
      throw std::runtime_error("atomic rename failed");
    temp.clear();
  }
};

// Only manage our own hash names, including abandoned PID/sequence temps.
template<class Visit>
void entries(const fs::path& dir, std::wstring_view suffix, Visit visit) {
  for (const auto& e : fs::directory_iterator(dir)) {
    auto name = e.path().filename().wstring();
    if (name.size() < 64 + suffix.size() || name.compare(64, suffix.size(), suffix) ||
        name.find_first_not_of(L"0123456789abcdef") != 64) continue;
    if (!fs::is_regular_file(e.symlink_status())) throw std::runtime_error("unexpected cache file type");
    auto rest = std::wstring_view(name).substr(64 + suffix.size());
    if (rest.empty()) {
      visit(e, std::string(name.begin(), name.begin() + 64));
    } else if (rest.starts_with(L".tmp.")) {
      rest.remove_prefix(5);
      auto dot = rest.find(L'.');
      if (dot > 0 && dot != rest.npos && dot+1 < rest.size() &&
          rest.find_first_not_of(L"0123456789") == dot &&
          rest.find_first_not_of(L"0123456789", dot+1) == rest.npos) fs::remove(e.path());
    }
  }
}

bool read_page(const fs::path& path, size_t index, const Hash& hash, uint8_t* page, uint32_t& checksum) {
  Handle file;
  PageHeader h;
  if (!file.open(path) || file.bytes() != page_file_bytes || !file.read(&h, sizeof(h)) ||
      std::memcmp(h.magic, "TJKVP01", 8) || h.schema != version ||
      h.index != index || h.hash != hash || h.bytes != page_bytes) return false;
  checksum = h.checksum;
  return file.read(page, page_bytes);
}

bool read_manifest(const fs::path& path, Tip& tip, uint64_t budget, const Hash& key, const Hash& live_key) {
  Handle file;
  if (!file.open(path)) throw std::runtime_error("cannot read tip manifest");
  auto& h = tip.header;
  if (!file.read(&h, sizeof(h)) || std::memcmp(h.magic, "TJKVT01", 8) || h.schema != version ||
      !h.aligned || h.aligned > INT32_MAX || h.aligned % tokens || h.has_draft > 1) return false;
  // The directory-wide sweep must count older namespaces without loading
  // their draft planes or collecting their pages as orphans.
  tip.stored_bytes = file.bytes();
  if (tip.stored_bytes != h.bytes()) {
    constexpr uint64_t legacy_draft_bytes = 42'270'720;
    if (!h.has_draft || h.model == key || h.model == live_key ||
        tip.stored_bytes != h.bytes() - 4ull * draft_layers * draft_words + legacy_draft_bytes) return false;
  }
  if (tip.stored_bytes + h.count() * page_file_bytes > budget) return false;
  tip.pages.resize(h.count());
  return file.read(tip.pages.data(), tip.pages.size() * sizeof(Hash)) && tip.manifest() == h.manifest;
}

// Recheck the manifest even on an indexed hit. IDs must match the caller
// exactly. When deduplicating a tip, verify its rings using the page scratch.
bool read_tip(const fs::path& path, const Tip& tip, const int* ids,
              PrefixSnapshot* out, uint8_t* scratch) {
  Handle file;
  TipHeader h;
  if (!file.open(path) || file.bytes() != tip.header.bytes() || !file.read(&h, sizeof(h)) ||
      std::memcmp(&h, &tip.header, sizeof(h))) return false;
  std::vector<Hash> refs(h.count());
  std::vector<int> saved(h.aligned);
  if (!file.read(refs.data(), refs.size() * sizeof(Hash)) || refs != tip.pages ||
      !file.read(saved.data(), saved.size() * sizeof(int)) ||
      !std::equal(saved.begin(), saved.end(), ids)) return false;

  uint32_t checksum = 0;
  auto read = [&](void* p, size_t n) {
    if (!file.read(p, n)) return false;
    checksum = crc(checksum, p, n);
    return true;
  };
  if (out) {
    out->aligned_pos = int(h.aligned);
    out->prefix_ids = std::move(saved);
    out->slide_k.resize(slide_words);
    out->slide_v.resize(slide_words);
    if (h.has_draft) {
      out->draft_k.resize(draft_layers);
      out->draft_v.resize(draft_layers);
      for (size_t i = 0; i < draft_layers; ++i) {
        out->draft_k[i].resize(draft_words);
        out->draft_v[i].resize(draft_words);
      }
    }
    if (!rings(*out, read)) return false;
  } else {
    for (uint64_t remaining = h.ring_bytes(); remaining;) {
      auto n = std::min<uint64_t>(remaining, page_bytes);
      if (!read(scratch, n)) return false;
      remaining -= n;
    }
  }
  return checksum == h.ring_crc;
}

struct Store {
  fs::path root;
  uint64_t budget = 0;
  ModelInputs inputs;
  Hash key, live_key;
  std::vector<Tip> tips; // All namespaces count toward the same directory budget.
  fs::file_time_type indexed{};
  DiskKVCache::Stats stats;

  fs::path tip_path(const Tip& tip) const { return root / "tips" / (hex(tip.id()) + ".kvt"); }
  fs::path page_path(const Hash& hash) const { return root / "pages" / (hex(hash) + ".kvp"); }

  void scan() {
    tips.clear();
    entries(root / "tips", L".kvt", [&](const auto& e, const auto& name) {
      Tip tip;
      if (!read_manifest(e.path(), tip, budget, key, live_key) || hex(tip.id()) != name) {
        fs::remove(e.path());
        return;
      }
      tip.used = e.last_write_time();
      tips.push_back(std::move(tip));
    });
    indexed = fs::last_write_time(root / "tips");
  }

  // Reserve the complete incoming union *before* creating a temp. Each
  // outstanding temp occupies its eventual file's slot in this calculation.
  void collect(const Tip* pending) {
    struct Page { size_t refs = 0; bool present = false; };
    std::unordered_map<std::string, Page> pages;
    entries(root / "pages", L".kvp", [&](const auto& e, const auto& name) {
      if (e.file_size() == page_file_bytes) pages[name].present = true;
      else { fs::remove(e.path()); ++stats.pages_collected; }
    });

    uint64_t used = 0;
    auto reserve = [&](const Tip& tip) {
      used += tip.stored_bytes;
      for (const auto& hash : tip.pages)
        if (!pages[hex(hash)].refs++) used += page_file_bytes;
    };
    if (pending) reserve(*pending);
    // A missing page makes a tip unusable. It need not displace a good tip.
    std::erase_if(tips, [&](const Tip& tip) {
      for (const auto& hash : tip.pages) {
        auto& p = pages[hex(hash)];
        if (!p.present && !p.refs) {
          fs::remove(tip_path(tip));
          return true;
        }
      }
      reserve(tip);
      return false;
    });
    std::sort(tips.begin(), tips.end(), [](const Tip& a, const Tip& b) { return a.used < b.used; });
    size_t drop = 0;
    while (used > budget) {
      const auto& oldest = tips.at(drop++);
      fs::remove(tip_path(oldest));
      used -= oldest.stored_bytes;
      ++stats.evictions;
      for (const auto& hash : oldest.pages)
        if (!--pages.at(hex(hash)).refs) used -= page_file_bytes;
    }
    tips.erase(tips.begin(), tips.begin() + drop);
    for (const auto& [name, page] : pages) {
      if (page.present && !page.refs) {
        fs::remove(root / "pages" / (name + ".kvp"));
        ++stats.pages_collected;
      }
    }
    indexed = fs::last_write_time(root / "tips");
  }

  void touch(Tip& tip) {
    tip.used = fs::file_time_type::clock::now();
    std::error_code ec;
    fs::last_write_time(tip_path(tip), tip.used, ec);
  }

  bool save(const PrefixSnapshot& s) {
    if (!valid(s) || (!s.draft_k.empty() && inputs[2].h == INVALID_HANDLE_VALUE)) return false;
    Tip tip;
    auto& h = tip.header;
    h.model = s.replayable ? key : live_key;
    h.aligned = uint32_t(s.aligned_pos);
    h.has_draft = !s.draft_k.empty();
    if (h.total() > budget) return false;
    tip.stored_bytes = h.bytes();
    tip.pages = chain(key, s.prefix_ids.data(), s.image_spans, h.count());
    auto page = std::make_unique_for_overwrite<uint8_t[]>(page_bytes);
    if (!s.replayable) {
      for (size_t i = 0; i < tip.pages.size(); ++i) {
        copy_page(s, i, page.get(), false);
        tip.pages[i] = live_page(tip.pages[i], page.get());
      }
    }
    rings(s, [&](const void* data, size_t n) {
      h.ring_crc = crc(h.ring_crc, data, n);
      return true;
    });
    DirectoryLock lock(root);
    scan();
    auto path = tip_path(tip);
    bool reuse = false;
    for (auto it = tips.begin(); it != tips.end(); ++it) {
      if (it->id() != tip.id()) continue;
      reuse = it->pages == tip.pages && it->header.model == h.model &&
              (s.replayable || it->header.ring_crc == h.ring_crc) &&
              read_tip(path, *it, s.prefix_ids.data(), nullptr, page.get());
      if (reuse) h = it->header;
      else fs::remove(path);
      tips.erase(it); // Count it only once, protected as the incoming tip.
      break;
    }
    collect(&tip);
    for (size_t i = 0; i < tip.pages.size(); ++i) {
      const auto& hash = tip.pages[i];
      auto file = page_path(hash);
      uint32_t checksum;
      if (read_page(file, i, hash, page.get(), checksum) && crc(0, page.get(), page_bytes) == checksum) continue;
      fs::remove(file); // Discard damaged bytes before consuming the reserved space.
      copy_page(s, i, page.get(), false);
      PageHeader ph;
      ph.index = uint32_t(i);
      ph.hash = hash;
      ph.checksum = crc(0, page.get(), page_bytes);
      Publication write(file);
      write.write(&ph, sizeof(ph));
      write.write(page.get(), page_bytes);
      write.publish();
      ++stats.pages_written;
      stats.page_bytes_written += page_file_bytes;
    }
    if (!reuse) {
      h.manifest = tip.manifest();
      Publication write(path);
      write.write(&h, sizeof(h));
      write.write(tip.pages.data(), tip.pages.size() * sizeof(Hash));
      write.write(s.prefix_ids.data(), s.prefix_ids.size() * sizeof(int));
      rings(s, [&](const void* p, size_t n) { write.write(p, n); return true; });
      write.publish();
      ++stats.tips_written;
      stats.tip_bytes_written += h.bytes();
    }
    touch(tip);
    tips.push_back(std::move(tip));
    indexed = fs::last_write_time(root / "tips");
    return true;
  }

  PrefixSnapshot load(const std::vector<int>& prompt, int floor, bool prefer_draft,
                      uint64_t* bytes, bool cold_only, const std::vector<ImageSpan>& spans) {
    if (prompt.size() <= tokens || !valid_spans(prompt.data(), prompt.size(), spans)) return {};
    DirectoryLock lock(root);
    if (fs::last_write_time(root / "tips") != indexed) {
      scan();
      collect(nullptr);
    }
    std::vector<Tip*> candidates;
    for (auto& t : tips) {
      const auto& h = t.header;
      if ((h.model == key || (!cold_only && h.model == live_key)) &&
          int(h.aligned) > floor && h.aligned < prompt.size()) candidates.push_back(&t);
    }
    if (candidates.empty()) return {};
    std::sort(candidates.begin(), candidates.end(), [prefer_draft](const Tip* a, const Tip* b) {
      if (a->header.aligned != b->header.aligned) return a->header.aligned > b->header.aligned;
      if (prefer_draft && a->header.has_draft != b->header.has_draft)
        return a->header.has_draft > b->header.has_draft;
      return a->used > b->used;
    });
    auto expected = chain(key, prompt.data(), spans, candidates.front()->pages.size());
    for (auto* tip : candidates) {
      const bool cold = tip->header.model == key;
      if (cold && !std::equal(tip->pages.begin(), tip->pages.end(), expected.begin())) continue;
      // A live page name also depends on its payload. read_tip checks all
      // token IDs before allocating rings or reading any full-attention page.
      PrefixSnapshot result;
      if (!read_tip(tip_path(*tip), *tip, prompt.data(), &result, nullptr)) continue;
      result.full = std::make_unique_for_overwrite<uint8_t[]>(result.full_bytes());
      auto read = [&](Block& b) {
        const auto& hash = tip->pages[b.index];
        return read_page(page_path(hash), b.index, hash, b.data.get(), b.checksum);
      };
      if (!read_blocks(tip->pages.size(), page_bytes, read, [&](const Block& b) noexcept {
        if (crc(0, b.data.get(), page_bytes) != b.checksum) return false;
        if (!cold && live_page(expected[b.index], b.data.get()) != tip->pages[b.index]) return false;
        copy_page(result, b.index, b.data.get(), true);
        return true;
      })) continue;
      touch(*tip);
      if (bytes) *bytes = tip->header.total();
      result.replayable = cold;
      result.image_spans = clip_spans_kv(spans, uint32_t(result.aligned_pos));
      return result;
    }
    return {};
  }
};
} // namespace disk_kv

struct DiskKVCache::Worker {
  struct Job {
    std::shared_ptr<Lookup> read;
    std::vector<int> prompt;
    int floor = 0;
    bool draft = false, cold = false;
    std::vector<ImageSpan> spans;
    PrefixSnapshot write;
  };
  DiskKVCache& cache;
  std::mutex mutex;
  std::condition_variable changed;
  std::list<Job> queue;
  bool stopping = false;
  std::thread thread;
  explicit Worker(DiskKVCache& c) : cache(c), thread([this] {
    for (;;) {
      Job job;
      {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return stopping || !queue.empty(); });
        if (queue.empty()) return;
        job = std::move(queue.front());
        queue.pop_front();
        changed.notify_one();
      }
      if (job.read) {
        if (job.read.use_count() == 1) continue; // cancelled before lookup
        auto& r = *job.read;
        r.snapshot = cache.load(job.prompt, job.floor, job.draft, &r.bytes, job.cold, job.spans);
        r.ready.store(true);
        r.ready.notify_all();
      } else cache.save(job.write);
    }
  }) {}
  ~Worker() {
    { std::lock_guard lock(mutex); stopping = true; }
    changed.notify_one();
    thread.join();
  }
  void submit(Job job) {
    std::unique_lock lock(mutex);
    // Bound detached buffers even under sustained write-back pressure.
    changed.wait(lock, [&] { return queue.size() < 2; });
    queue.push_back(std::move(job));
    changed.notify_one();
  }
};

std::shared_ptr<DiskKVCache::Lookup> DiskKVCache::lookup_async(
    std::vector<int> prompt, int floor, bool draft, bool cold, std::vector<ImageSpan> image_spans) {
  if (!worker_) worker_ = std::make_unique<Worker>(*this);
  auto result = std::make_shared<Lookup>();
  worker_->submit({result, std::move(prompt), floor, draft, cold, std::move(image_spans), {}});
  return result;
}

void DiskKVCache::save_async(PrefixSnapshot snapshot) {
  if (!worker_) worker_ = std::make_unique<Worker>(*this);
  Worker::Job job;
  job.write = std::move(snapshot);
  worker_->submit(std::move(job));
}

void DiskKVCache::drain_io() { worker_.reset(); }

DiskKVCache::DiskKVCache() : impl_(std::make_unique<disk_kv::Store>()) {}
DiskKVCache::~DiskKVCache() = default;
const disk_kv::Hash& DiskKVCache::model_key() const { return impl_->key; }
const disk_kv::Hash* DiskKVCache::base_sha256() const {
  const auto& digest = impl_->inputs[0].whole;
  return digest ? &*digest : nullptr;
}
const DiskKVCache::Stats& DiskKVCache::stats() const { return impl_->stats; }

bool DiskKVCache::fits(const PrefixSnapshot& s) const noexcept {
  disk_kv::TipHeader h;
  h.aligned = uint32_t(s.aligned_pos);
  h.has_draft = !s.draft_k.empty();
  return h.total() <= impl_->budget;
}

std::unique_ptr<DiskKVCache> DiskKVCache::open(const std::string& directory, int mib,
                                              const disk_kv::Model& model,
                                              const DiskKVCache* previous) noexcept {
  if (directory.empty() || mib <= 0) return {};
  try {
    auto cache = std::unique_ptr<DiskKVCache>(new DiskKVCache);
    auto& c = *cache->impl_;
    c.root = std::filesystem::absolute(directory);
    c.budget = uint64_t(mib) << 20;
    c.key = disk_kv::fingerprint(model, c.inputs, previous ? &previous->impl_->inputs : nullptr,
                                 c.stats.fingerprint_bytes);
    disk_kv::Sha256 live;
    live.field("TJ-KV-LIVE");
    live.field(c.key);
    c.live_key = live.finish();
    for (const auto* folder : {"pages", "tips"}) {
      const auto path = c.root / folder;
      std::filesystem::create_directories(path);
      if (GetFileAttributesW(path.c_str()) & FILE_ATTRIBUTE_REPARSE_POINT)
        throw std::runtime_error("cache subdirectory is a reparse point");
    }
    disk_kv::DirectoryLock lock(c.root);
    c.scan();
    c.collect(nullptr);
    return cache;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[KV-DISK] disabled: %s\n", e.what());
    return {};
  }
}

bool DiskKVCache::save(const PrefixSnapshot& snapshot) noexcept {
  try {
    return impl_->save(snapshot);
  } catch (const std::exception& e) {
    impl_->indexed = {};
    std::fprintf(stderr, "[KV-DISK] save failed: %s\n", e.what());
    return false;
  }
}

PrefixSnapshot DiskKVCache::load(const std::vector<int>& prompt, int longer_than, bool prefer_draft,
                                 uint64_t* bytes_read, bool cold_only,
                                 const std::vector<ImageSpan>& image_spans) noexcept {
  if (bytes_read) *bytes_read = 0;
  try {
    return impl_->load(prompt, longer_than, prefer_draft, bytes_read, cold_only, image_spans);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[KV-DISK] miss: %s\n", e.what());
    return {};
  }
}
} // namespace rdna4
