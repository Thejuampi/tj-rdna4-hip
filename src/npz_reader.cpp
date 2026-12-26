#include "npz_reader.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>

namespace rdna4 {

namespace {

inline bool set_err(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

inline uint16_t read_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64(const uint8_t* p) {
  return static_cast<uint64_t>(read_u32(p)) |
         (static_cast<uint64_t>(read_u32(p + 4)) << 32);
}

struct FileHandle {
  std::FILE* fp = nullptr;
  ~FileHandle() {
    if (fp) std::fclose(fp);
  }
  bool open(const std::string& path, std::string* err) {
#ifdef _WIN32
    if (fopen_s(&fp, path.c_str(), "rb") != 0) fp = nullptr;
#else
    fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) return set_err(err, "Failed to open file: " + path);
    return true;
  }
  bool seek(uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<int64_t>(offset), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
  }
  bool seek_end(uint64_t& size_out) {
#ifdef _WIN32
    if (_fseeki64(fp, 0, SEEK_END) != 0) return false;
    int64_t sz = _ftelli64(fp);
#else
    if (fseeko(fp, 0, SEEK_END) != 0) return false;
    off_t sz = ftello(fp);
#endif
    if (sz < 0) return false;
    size_out = static_cast<uint64_t>(sz);
    return true;
  }
  bool read_exact(void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
      size_t got = std::fread(p + done, 1, n - done, fp);
      if (got == 0) return false;
      done += got;
    }
    return true;
  }
};

// Slicing-by-4 CRC-32 (IEEE 802.3 / ZIP polynomial 0xEDB88320).
struct Crc32Tables {
  uint32_t t[4][256]{};
  constexpr Crc32Tables() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i) {
      t[1][i] = (t[0][i] >> 8) ^ t[0][t[0][i] & 0xFFu];
      t[2][i] = (t[1][i] >> 8) ^ t[0][t[1][i] & 0xFFu];
      t[3][i] = (t[2][i] >> 8) ^ t[0][t[2][i] & 0xFFu];
    }
  }
};

inline constexpr Crc32Tables kCrcTables{};

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
  uint32_t c = ~crc;
  size_t i = 0;
  while (i + 4 <= len) {
    c ^= read_u32(data + i);
    c = kCrcTables.t[3][c & 0xFFu] ^
        kCrcTables.t[2][(c >> 8) & 0xFFu] ^
        kCrcTables.t[1][(c >> 16) & 0xFFu] ^
        kCrcTables.t[0][(c >> 24) & 0xFFu];
    i += 4;
  }
  while (i < len) {
    c = kCrcTables.t[0][(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    ++i;
  }
  return ~c;
}

// ---------- RFC 1951 Deflate Inflate ----------

struct BitReader {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t pos = 0;
  uint64_t buf = 0;
  int cnt = 0;

  bool ensure(int n) {
    while (cnt < n) {
      if (pos >= size) return false;
      buf |= static_cast<uint64_t>(data[pos++]) << cnt;
      cnt += 8;
    }
    return true;
  }

  int read_bit() {
    if (cnt == 0) {
      if (pos >= size) return -1;
      buf = data[pos++];
      cnt = 8;
    }
    int b = static_cast<int>(buf & 1u);
    buf >>= 1;
    cnt -= 1;
    return b;
  }

  bool read_bits(int n, uint32_t& out) {
    if (n == 0) {
      out = 0;
      return true;
    }
    if (!ensure(n)) return false;
    out = static_cast<uint32_t>(buf & ((1ULL << n) - 1ULL));
    buf >>= n;
    cnt -= n;
    return true;
  }

  void align_byte() {
    int drop = cnt & 7;
    buf >>= drop;
    cnt -= drop;
  }

  bool read_aligned_bytes(uint8_t* dst, size_t n) {
    align_byte();
    while (cnt >= 8 && n > 0) {
      *dst++ = static_cast<uint8_t>(buf & 0xFFu);
      buf >>= 8;
      cnt -= 8;
      --n;
    }
    if (n == 0) return true;
    if (pos + n > size) return false;
    std::memcpy(dst, data + pos, n);
    pos += n;
    return true;
  }
};

struct HuffTree {
  static constexpr int kMaxBits = 15;
  static constexpr int kMaxSyms = 320;
  int counts[kMaxBits + 1]{};
  int symbols[kMaxSyms]{};

  bool build(const int* lengths, int num_syms, bool allow_incomplete) {
    std::fill(std::begin(counts), std::end(counts), 0);
    for (int i = 0; i < num_syms; ++i) {
      int l = lengths[i];
      if (l < 0 || l > kMaxBits) return false;
      if (l > 0) counts[l]++;
    }
    int left = 1;
    for (int len = 1; len <= kMaxBits; ++len) {
      left <<= 1;
      left -= counts[len];
      if (left < 0) return false;
    }
    if (!allow_incomplete && left > 0) {
      // Allow single-code tree of length 1 or completely empty tree only if caller allows.
      // Check if tree is empty:
      int total = 0;
      for (int len = 1; len <= kMaxBits; ++len) total += counts[len];
      if (total == 0) return false;
    }
    int offs[kMaxBits + 1]{};
    for (int len = 1; len < kMaxBits; ++len) {
      offs[len + 1] = offs[len] + counts[len];
    }
    for (int sym = 0; sym < num_syms; ++sym) {
      int l = lengths[sym];
      if (l != 0) symbols[offs[l]++] = sym;
    }
    return true;
  }

  int decode(BitReader& br) const {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      int b = br.read_bit();
      if (b < 0) return -1;
      code |= b;
      int count = counts[len];
      if (code - count < first) {
        return symbols[index + (code - first)];
      }
      index += count;
      first += count;
      first <<= 1;
      code <<= 1;
    }
    return -1;
  }
};

bool inflate_rfc1951(const uint8_t* src, size_t src_len,
                     uint64_t expected_size, std::vector<uint8_t>& out,
                     std::string* err) {
  static constexpr int kLenBase[29] = {
      3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
      35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr int kLenExtra[29] = {
      0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
      3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static constexpr int kDistBase[30] = {
      1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
      257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr int kDistExtra[30] = {
      0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
      7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  static constexpr int kClOrder[19] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

  out.clear();
  if (expected_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return set_err(err, "Uncompressed entry size exceeds addressable memory");
  }
  out.reserve(static_cast<size_t>(expected_size));

  BitReader br{src, src_len, 0, 0, 0};
  uint32_t bfinal = 0;

  do {
    uint32_t btype = 0;
    if (!br.read_bits(1, bfinal) || !br.read_bits(2, btype)) {
      return set_err(err, "Truncated deflate stream in block header");
    }

    if (btype == 0) {
      uint8_t hdr[4]{};
      if (!br.read_aligned_bytes(hdr, 4)) {
        return set_err(err, "Truncated deflate stored block header");
      }
      uint16_t len = read_u16(hdr);
      uint16_t nlen = read_u16(hdr + 2);
      if (static_cast<uint16_t>(len ^ 0xFFFFu) != nlen) {
        return set_err(err, "Invalid deflate stored block length check");
      }
      size_t old_sz = out.size();
      if (old_sz + len > expected_size) {
        return set_err(err, "Deflate output exceeds expected uncompressed size");
      }
      out.resize(old_sz + len);
      if (len > 0 && !br.read_aligned_bytes(out.data() + old_sz, len)) {
        return set_err(err, "Truncated deflate stored block payload");
      }
      continue;
    }

    if (btype == 3) {
      return set_err(err, "Reserved deflate block type 3");
    }

    HuffTree lit_tree;
    HuffTree dist_tree;

    if (btype == 1) {
      int lit_lens[288]{};
      for (int i = 0; i <= 143; ++i) lit_lens[i] = 8;
      for (int i = 144; i <= 255; ++i) lit_lens[i] = 9;
      for (int i = 256; i <= 279; ++i) lit_lens[i] = 7;
      for (int i = 280; i <= 287; ++i) lit_lens[i] = 8;
      int dist_lens[32]{};
      for (int i = 0; i < 32; ++i) dist_lens[i] = 5;
      if (!lit_tree.build(lit_lens, 288, false) ||
          !dist_tree.build(dist_lens, 32, false)) {
        return set_err(err, "Internal error building fixed Huffman trees");
      }
    } else {
      uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
      if (!br.read_bits(5, hlit_r) || !br.read_bits(5, hdist_r) || !br.read_bits(4, hclen_r)) {
        return set_err(err, "Truncated dynamic Huffman header");
      }
      int hlit = static_cast<int>(hlit_r) + 257;
      int hdist = static_cast<int>(hdist_r) + 1;
      int hclen = static_cast<int>(hclen_r) + 4;
      if (hlit > 286 || hdist > 30) {
        return set_err(err, "Invalid HLIT/HDIST in dynamic Huffman header");
      }

      int cl_lens[19]{};
      for (int i = 0; i < hclen; ++i) {
        uint32_t v = 0;
        if (!br.read_bits(3, v)) {
          return set_err(err, "Truncated code-length alphabet");
        }
        cl_lens[kClOrder[i]] = static_cast<int>(v);
      }
      HuffTree cl_tree;
      if (!cl_tree.build(cl_lens, 19, true)) {
        return set_err(err, "Invalid code-length Huffman tree");
      }

      int all_lens[286 + 32]{};
      int total = hlit + hdist;
      int idx = 0;
      while (idx < total) {
        int sym = cl_tree.decode(br);
        if (sym < 0) return set_err(err, "Invalid code-length symbol in deflate stream");
        if (sym < 16) {
          all_lens[idx++] = sym;
        } else {
          int rep = 0;
          int val = 0;
          uint32_t extra = 0;
          if (sym == 16) {
            if (idx == 0) return set_err(err, "Deflate repeat code 16 at index 0");
            if (!br.read_bits(2, extra)) return set_err(err, "Truncated deflate extra bits");
            rep = 3 + static_cast<int>(extra);
            val = all_lens[idx - 1];
          } else if (sym == 17) {
            if (!br.read_bits(3, extra)) return set_err(err, "Truncated deflate extra bits");
            rep = 3 + static_cast<int>(extra);
            val = 0;
          } else {
            if (!br.read_bits(7, extra)) return set_err(err, "Truncated deflate extra bits");
            rep = 11 + static_cast<int>(extra);
            val = 0;
          }
          if (idx + rep > total) {
            return set_err(err, "Deflate code-length repeat overflows HLIT+HDIST");
          }
          for (int k = 0; k < rep; ++k) all_lens[idx++] = val;
        }
      }

      if (all_lens[256] == 0) {
        return set_err(err, "Deflate dynamic block missing end-of-block symbol");
      }
      if (!lit_tree.build(all_lens, hlit, true) ||
          !dist_tree.build(all_lens + hlit, hdist, true)) {
        return set_err(err, "Invalid dynamic Huffman tree in deflate stream");
      }
    }

    for (;;) {
      int sym = lit_tree.decode(br);
      if (sym < 0) return set_err(err, "Invalid literal/length Huffman symbol");
      if (sym < 256) {
        if (out.size() >= expected_size) {
          return set_err(err, "Deflate output exceeds expected uncompressed size");
        }
        out.push_back(static_cast<uint8_t>(sym));
      } else if (sym == 256) {
        break;
      } else {
        if (sym > 285) return set_err(err, "Invalid length symbol > 285");
        int lidx = sym - 257;
        uint32_t lextra = 0;
        if (!br.read_bits(kLenExtra[lidx], lextra)) {
          return set_err(err, "Truncated deflate length extra bits");
        }
        size_t match_len = static_cast<size_t>(kLenBase[lidx] + lextra);

        int dsym = dist_tree.decode(br);
        if (dsym < 0 || dsym > 29) {
          return set_err(err, "Invalid distance Huffman symbol");
        }
        uint32_t dextra = 0;
        if (!br.read_bits(kDistExtra[dsym], dextra)) {
          return set_err(err, "Truncated deflate distance extra bits");
        }
        size_t dist = static_cast<size_t>(kDistBase[dsym] + dextra);
        if (dist == 0 || dist > out.size()) {
          return set_err(err, "Deflate back-reference distance out of bounds");
        }
        if (out.size() + match_len > expected_size) {
          return set_err(err, "Deflate output exceeds expected uncompressed size");
        }
        size_t cur = out.size();
        out.resize(cur + match_len);
        for (size_t k = 0; k < match_len; ++k) {
          out[cur + k] = out[cur + k - dist];
        }
      }
    }
  } while (!bfinal);

  if (out.size() != expected_size) {
    return set_err(err, "Deflate output size mismatch");
  }
  return true;
}

// ---------- .npy Header Parser ----------

void skip_ws(const std::string& s, size_t& i) {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
    ++i;
  }
}

bool parse_py_string(const std::string& s, size_t& i, std::string& out) {
  skip_ws(s, i);
  if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) return false;
  char quote = s[i++];
  out.clear();
  while (i < s.size()) {
    char c = s[i++];
    if (c == quote) return true;
    if (c == '\\') {
      if (i >= s.size()) return false;
      out.push_back(s[i++]);
    } else {
      out.push_back(c);
    }
  }
  return false;
}

bool parse_py_bool(const std::string& s, size_t& i, bool& out) {
  skip_ws(s, i);
  if (s.compare(i, 4, "True") == 0 &&
      (i + 4 == s.size() || !std::isalnum(static_cast<unsigned char>(s[i + 4])))) {
    i += 4;
    out = true;
    return true;
  }
  if (s.compare(i, 5, "False") == 0 &&
      (i + 5 == s.size() || !std::isalnum(static_cast<unsigned char>(s[i + 5])))) {
    i += 5;
    out = false;
    return true;
  }
  return false;
}

bool parse_py_int_tuple(const std::string& s, size_t& i, std::vector<int64_t>& out) {
  skip_ws(s, i);
  if (i >= s.size() || s[i] != '(') return false;
  ++i;
  out.clear();
  for (;;) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == ')') {
      ++i;
      return true;
    }
    if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    int64_t val = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
      int d = s[i++] - '0';
      if (val > (std::numeric_limits<int64_t>::max() - d) / 10) return false;
      val = val * 10 + d;
    }
    out.push_back(val);
    skip_ws(s, i);
    if (i < s.size() && s[i] == ',') {
      ++i;
      continue;
    }
    if (i < s.size() && s[i] == ')') {
      ++i;
      return true;
    }
    return false;
  }
}

bool descr_itemsize(const std::string& descr, size_t& itemsize) {
  if (descr.size() < 3) return false;
  char order = descr[0];
  if (order != '<' && order != '>' && order != '|' && order != '=') return false;
  char kind = descr[1];
  if (kind != 'b' && kind != 'i' && kind != 'u' && kind != 'f' &&
      kind != 'c' && kind != 'm' && kind != 'M' && kind != 'S' &&
      kind != 'U' && kind != 'V') {
    return false;
  }
  size_t count = 0;
  for (size_t i = 2; i < descr.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(descr[i]))) return false;
    size_t d = static_cast<size_t>(descr[i] - '0');
    if (count > (std::numeric_limits<size_t>::max() - d) / 10) return false;
    count = count * 10 + d;
  }
  if (count == 0 && kind != 'S' && kind != 'U' && kind != 'V') return false;
  if (kind == 'U') {
    if (count > std::numeric_limits<size_t>::max() / 4) return false;
    itemsize = count * 4;
  } else {
    itemsize = count;
  }
  return true;
}

bool parse_npy_prefix(const uint8_t* prefix, size_t prefix_len,
                      size_t& header_offset, uint32_t& header_len,
                      std::string* err) {
  static constexpr uint8_t kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
  if (prefix_len < 10 || std::memcmp(prefix, kMagic, 6) != 0) {
    return set_err(err, "Invalid .npy magic bytes");
  }
  uint8_t major = prefix[6];
  if (major == 1) {
    header_offset = 10;
    header_len = read_u16(prefix + 8);
  } else if (major == 2 || major == 3) {
    if (prefix_len < 12) return set_err(err, "Truncated .npy v2/v3 prefix");
    header_offset = 12;
    header_len = read_u32(prefix + 8);
  } else {
    return set_err(err, "Unsupported .npy major version");
  }
  if (header_len > (16u << 20)) {
    return set_err(err, "Unreasonably large .npy header");
  }
  return true;
}

bool parse_npy_header_dict(const std::string& hdr, std::string& descr,
                           std::vector<int64_t>& shape, size_t& itemsize,
                           std::string* err) {
  size_t i = 0;
  skip_ws(hdr, i);
  if (i >= hdr.size() || hdr[i] != '{') {
    return set_err(err, "Malformed .npy header dict: missing '{'");
  }
  ++i;

  bool has_descr = false;
  bool has_fortran = false;
  bool has_shape = false;
  bool fortran_order = false;

  for (;;) {
    skip_ws(hdr, i);
    if (i >= hdr.size()) return set_err(err, "Malformed .npy header dict: unexpected EOF");
    if (hdr[i] == '}') {
      ++i;
      break;
    }
    std::string k;
    if (!parse_py_string(hdr, i, k)) {
      return set_err(err, "Malformed .npy header dict key");
    }
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != ':') {
      return set_err(err, "Malformed .npy header dict: missing ':'");
    }
    ++i;
    if (k == "descr") {
      if (!parse_py_string(hdr, i, descr)) {
        return set_err(err, "Malformed .npy 'descr' value");
      }
      has_descr = true;
    } else if (k == "fortran_order") {
      if (!parse_py_bool(hdr, i, fortran_order)) {
        return set_err(err, "Malformed .npy 'fortran_order' value");
      }
      has_fortran = true;
    } else if (k == "shape") {
      if (!parse_py_int_tuple(hdr, i, shape)) {
        return set_err(err, "Malformed .npy 'shape' value");
      }
      has_shape = true;
    } else {
      return set_err(err, "Unsupported key in .npy header dict: " + k);
    }

    skip_ws(hdr, i);
    if (i < hdr.size() && hdr[i] == ',') {
      ++i;
      continue;
    }
    if (i < hdr.size() && hdr[i] == '}') {
      ++i;
      break;
    }
    return set_err(err, "Malformed .npy header dict separator");
  }

  if (!has_descr || !has_fortran || !has_shape) {
    return set_err(err, "Incomplete .npy header dict");
  }
  if (fortran_order) {
    return set_err(err, "Unsupported .npy fortran_order=True");
  }
  if (!descr_itemsize(descr, itemsize)) {
    return set_err(err, "Unsupported .npy descr: " + descr);
  }
  return true;
}

bool compute_payload_bytes(const std::vector<int64_t>& shape, size_t itemsize,
                           uint64_t& bytes_out, std::string* err) {
  uint64_t elems = 1;
  for (int64_t d : shape) {
    if (d < 0) return set_err(err, "Negative dimension in .npy shape");
    uint64_t ud = static_cast<uint64_t>(d);
    if (ud != 0 && elems > std::numeric_limits<uint64_t>::max() / ud) {
      return set_err(err, ".npy element count overflow");
    }
    elems *= ud;
  }
  if (elems != 0 && itemsize > std::numeric_limits<uint64_t>::max() / elems) {
    return set_err(err, ".npy byte size overflow");
  }
  bytes_out = elems * static_cast<uint64_t>(itemsize);
  return true;
}

std::string strip_npy_suffix(const std::string& filename) {
  if (filename.size() >= 4 &&
      filename.compare(filename.size() - 4, 4, ".npy") == 0) {
    return filename.substr(0, filename.size() - 4);
  }
  return filename;
}

} // namespace

int64_t NpyArray::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

bool NpzFile::open(const std::string& path, std::string* err) {
  path_.clear();
  entries_.clear();
  index_.clear();

  FileHandle fh;
  if (!fh.open(path, err)) return false;

  uint64_t file_size = 0;
  if (!fh.seek_end(file_size)) {
    return set_err(err, "Failed to determine file size: " + path);
  }
  if (file_size < 22) {
    return set_err(err, "File too small to be a ZIP/NPZ archive: " + path);
  }

  // Locate End of Central Directory (EOCD).
  const uint64_t max_tail = std::min<uint64_t>(file_size, 65535ULL + 22ULL);
  const uint64_t tail_offset = file_size - max_tail;
  std::vector<uint8_t> tail(static_cast<size_t>(max_tail));
  if (!fh.seek(tail_offset) || !fh.read_exact(tail.data(), tail.size())) {
    return set_err(err, "Failed to read ZIP tail");
  }

  size_t eocd_pos = std::string::npos;
  for (size_t pos = tail.size() - 22;; --pos) {
    if (read_u32(tail.data() + pos) == 0x06054b50u) {
      uint16_t comment_len = read_u16(tail.data() + pos + 20);
      if (pos + 22 + comment_len == tail.size()) {
        eocd_pos = pos;
        break;
      }
    }
    if (pos == 0) break;
  }
  if (eocd_pos == std::string::npos) {
    return set_err(err, "ZIP End of Central Directory not found");
  }

  const uint8_t* eocd = tail.data() + eocd_pos;
  uint16_t disk_num = read_u16(eocd + 4);
  uint16_t cd_disk = read_u16(eocd + 6);
  if (disk_num != 0 || cd_disk != 0) {
    return set_err(err, "Multi-disk ZIP archives are not supported");
  }

  uint64_t total_entries = read_u16(eocd + 10);
  uint64_t cd_size = read_u32(eocd + 12);
  uint64_t cd_offset = read_u32(eocd + 16);

  // Check for Zip64 EOCD Locator immediately before EOCD.
  const uint64_t eocd_abs = tail_offset + eocd_pos;
  if (eocd_abs >= 20) {
    uint8_t loc[20]{};
    const uint64_t loc_abs = eocd_abs - 20;
    if (loc_abs >= tail_offset) {
      std::memcpy(loc, tail.data() + (loc_abs - tail_offset), 20);
    } else {
      if (!fh.seek(loc_abs) || !fh.read_exact(loc, 20)) {
        return set_err(err, "Failed to read Zip64 EOCD locator");
      }
    }
    if (read_u32(loc) == 0x07064b50u) {
      uint64_t z64_eocd_off = read_u64(loc + 8);
      uint8_t z64[56]{};
      if (!fh.seek(z64_eocd_off) || !fh.read_exact(z64, 56)) {
        return set_err(err, "Failed to read Zip64 EOCD");
      }
      if (read_u32(z64) != 0x06064b50u) {
        return set_err(err, "Invalid Zip64 EOCD signature");
      }
      total_entries = read_u64(z64 + 32);
      cd_size = read_u64(z64 + 40);
      cd_offset = read_u64(z64 + 48);
    }
  }

  if (cd_offset > file_size || cd_size > file_size - cd_offset) {
    return set_err(err, "ZIP Central Directory extends past end of file");
  }
  if (cd_size > (256ULL << 20)) {
    return set_err(err, "ZIP Central Directory exceeds 256 MB safety limit");
  }

  std::vector<uint8_t> cd(static_cast<size_t>(cd_size));
  if (cd_size > 0 && (!fh.seek(cd_offset) || !fh.read_exact(cd.data(), cd.size()))) {
    return set_err(err, "Failed to read ZIP Central Directory");
  }

  entries_.reserve(static_cast<size_t>(total_entries));
  index_.reserve(static_cast<size_t>(total_entries));

  size_t off = 0;
  for (uint64_t idx = 0; idx < total_entries; ++idx) {
    if (off + 46 > cd.size()) {
      return set_err(err, "Truncated ZIP Central Directory entry");
    }
    const uint8_t* h = cd.data() + off;
    if (read_u32(h) != 0x02014b50u) {
      return set_err(err, "Invalid ZIP Central Directory entry signature");
    }

    uint16_t flags = read_u16(h + 8);
    uint16_t method = read_u16(h + 10);
    uint32_t crc = read_u32(h + 16);
    uint64_t comp_size = read_u32(h + 20);
    uint64_t uncomp_size = read_u32(h + 24);
    uint16_t name_len = read_u16(h + 28);
    uint16_t extra_len = read_u16(h + 30);
    uint16_t comment_len = read_u16(h + 32);
    uint64_t lfh_offset = read_u32(h + 42);

    size_t next_off = off + 46 + name_len + extra_len + comment_len;
    if (next_off > cd.size()) {
      return set_err(err, "ZIP Central Directory entry extends past CD");
    }

    std::string filename(reinterpret_cast<const char*>(h + 46), name_len);

    // Parse Zip64 Extended Information extra field (tag 0x0001) if needed.
    if (uncomp_size == 0xFFFFFFFFu || comp_size == 0xFFFFFFFFu ||
        lfh_offset == 0xFFFFFFFFu) {
      const uint8_t* ex = h + 46 + name_len;
      size_t ex_pos = 0;
      while (ex_pos + 4 <= extra_len) {
        uint16_t tag = read_u16(ex + ex_pos);
        uint16_t sz = read_u16(ex + ex_pos + 2);
        ex_pos += 4;
        if (ex_pos + sz > extra_len) break;
        if (tag == 0x0001u) {
          size_t p = 0;
          if (uncomp_size == 0xFFFFFFFFu && p + 8 <= sz) {
            uncomp_size = read_u64(ex + ex_pos + p);
            p += 8;
          }
          if (comp_size == 0xFFFFFFFFu && p + 8 <= sz) {
            comp_size = read_u64(ex + ex_pos + p);
            p += 8;
          }
          if (lfh_offset == 0xFFFFFFFFu && p + 8 <= sz) {
            lfh_offset = read_u64(ex + ex_pos + p);
            p += 8;
          }
          break;
        }
        ex_pos += sz;
      }
    }

    off = next_off;

    // Skip directory entries.
    if (!filename.empty() && filename.back() == '/') continue;

    ZipEntry e;
    e.key = strip_npy_suffix(filename);
    e.local_header_offset = lfh_offset;
    e.comp_size = comp_size;
    e.uncomp_size = uncomp_size;
    e.crc32 = crc;
    e.method = method;
    e.flags = flags;

    size_t pos = entries_.size();
    entries_.push_back(std::move(e));
    index_[entries_.back().key] = pos;
  }

  path_ = path;
  return true;
}

bool NpzFile::has(const std::string& key) const {
  if (index_.find(key) != index_.end()) return true;
  if (key.size() >= 4 && key.compare(key.size() - 4, 4, ".npy") == 0) {
    return index_.find(key.substr(0, key.size() - 4)) != index_.end();
  }
  return false;
}

std::vector<std::string> NpzFile::keys() const {
  std::vector<std::string> out;
  out.reserve(entries_.size());
  for (const auto& e : entries_) out.push_back(e.key);
  return out;
}

bool NpzFile::read_array(const std::string& key, NpyArray& out, std::string* err) const {
  if (path_.empty()) {
    return set_err(err, "NpzFile is not open");
  }

  auto it = index_.find(key);
  if (it == index_.end() && key.size() >= 4 &&
      key.compare(key.size() - 4, 4, ".npy") == 0) {
    it = index_.find(key.substr(0, key.size() - 4));
  }
  if (it == index_.end()) {
    return set_err(err, "Key not found in NPZ: " + key);
  }

  const ZipEntry& e = entries_[it->second];
  if ((e.flags & 0x0001u) != 0) {
    return set_err(err, "Encrypted ZIP entries are not supported: " + e.key);
  }
  if (e.method != 0 && e.method != 8) {
    return set_err(err, "Unsupported ZIP compression method (" +
                            std::to_string(e.method) + ") for: " + e.key);
  }

  FileHandle fh;
  if (!fh.open(path_, err)) return false;

  uint8_t lfh[30]{};
  if (!fh.seek(e.local_header_offset) || !fh.read_exact(lfh, 30)) {
    return set_err(err, "Failed to read local file header for: " + e.key);
  }
  if (read_u32(lfh) != 0x04034b50u) {
    return set_err(err, "Invalid local file header signature for: " + e.key);
  }
  uint16_t lfh_name_len = read_u16(lfh + 26);
  uint16_t lfh_extra_len = read_u16(lfh + 28);
  uint64_t data_offset = e.local_header_offset + 30ULL + lfh_name_len + lfh_extra_len;
  if (!fh.seek(data_offset)) {
    return set_err(err, "Failed to seek to payload for: " + e.key);
  }

  out.name = e.key;
  out.descr.clear();
  out.shape.clear();
  out.data.clear();

  if (e.method == 0) {
    if (e.comp_size != e.uncomp_size) {
      return set_err(err, "Stored ZIP entry comp_size != uncomp_size for: " + e.key);
    }
    if (e.uncomp_size < 10) {
      return set_err(err, "Truncated .npy entry: " + e.key);
    }

    uint8_t prefix[12]{};
    if (!fh.read_exact(prefix, 10)) {
      return set_err(err, "Failed to read .npy prefix for: " + e.key);
    }
    size_t hdr_off = 0;
    uint32_t hdr_len = 0;
    if (prefix[6] == 2 || prefix[6] == 3) {
      if (e.uncomp_size < 12) {
        return set_err(err, "Truncated .npy v2/v3 entry: " + e.key);
      }
      if (!fh.read_exact(prefix + 10, 2)) {
        return set_err(err, "Failed to read .npy v2/v3 header length for: " + e.key);
      }
      if (!parse_npy_prefix(prefix, 12, hdr_off, hdr_len, err)) return false;
    } else {
      if (!parse_npy_prefix(prefix, 10, hdr_off, hdr_len, err)) return false;
    }

    if (static_cast<uint64_t>(hdr_off) + hdr_len > e.uncomp_size) {
      return set_err(err, ".npy header exceeds entry size for: " + e.key);
    }

    std::string hdr(hdr_len, '\0');
    if (hdr_len > 0 && !fh.read_exact(hdr.data(), hdr_len)) {
      return set_err(err, "Failed to read .npy header for: " + e.key);
    }

    size_t itemsize = 0;
    if (!parse_npy_header_dict(hdr, out.descr, out.shape, itemsize, err)) {
      return false;
    }

    uint64_t payload_bytes = 0;
    if (!compute_payload_bytes(out.shape, itemsize, payload_bytes, err)) {
      return false;
    }
    if (static_cast<uint64_t>(hdr_off) + hdr_len + payload_bytes != e.uncomp_size) {
      return set_err(err, ".npy payload size does not match ZIP entry size for: " + e.key);
    }
    if (payload_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return set_err(err, ".npy payload exceeds addressable memory for: " + e.key);
    }

    out.data.resize(static_cast<size_t>(payload_bytes));
    if (payload_bytes > 0 && !fh.read_exact(out.data.data(), out.data.size())) {
      return set_err(err, "Failed to read .npy payload for: " + e.key);
    }

    uint32_t crc = 0;
    crc = crc32_update(crc, prefix, hdr_off);
    crc = crc32_update(crc, reinterpret_cast<const uint8_t*>(hdr.data()), hdr.size());
    crc = crc32_update(crc, out.data.data(), out.data.size());
    if (crc != e.crc32) {
      return set_err(err, "CRC-32 mismatch for: " + e.key);
    }
    return true;
  }

  // method == 8 (Deflate)
  if (e.comp_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return set_err(err, "Compressed entry exceeds addressable memory for: " + e.key);
  }
  std::vector<uint8_t> comp(static_cast<size_t>(e.comp_size));
  if (!comp.empty() && !fh.read_exact(comp.data(), comp.size())) {
    return set_err(err, "Failed to read compressed payload for: " + e.key);
  }

  std::vector<uint8_t> raw;
  if (!inflate_rfc1951(comp.data(), comp.size(), e.uncomp_size, raw, err)) {
    return false;
  }
  std::vector<uint8_t>().swap(comp);  // release compressed buffer before allocating final array

  if (crc32_update(0, raw.data(), raw.size()) != e.crc32) {
    return set_err(err, "CRC-32 mismatch after inflate for: " + e.key);
  }

  size_t hdr_off = 0;
  uint32_t hdr_len = 0;
  if (!parse_npy_prefix(raw.data(), raw.size(), hdr_off, hdr_len, err)) {
    return false;
  }
  if (static_cast<uint64_t>(hdr_off) + hdr_len > raw.size()) {
    return set_err(err, ".npy header exceeds inflated size for: " + e.key);
  }
  std::string hdr(reinterpret_cast<const char*>(raw.data() + hdr_off), hdr_len);
  size_t itemsize = 0;
  if (!parse_npy_header_dict(hdr, out.descr, out.shape, itemsize, err)) {
    return false;
  }

  uint64_t payload_bytes = 0;
  if (!compute_payload_bytes(out.shape, itemsize, payload_bytes, err)) {
    return false;
  }
  if (static_cast<uint64_t>(hdr_off) + hdr_len + payload_bytes != raw.size()) {
    return set_err(err, ".npy payload size does not match inflated size for: " + e.key);
  }

  const size_t data_start = hdr_off + hdr_len;
  const size_t data_len = raw.size() - data_start;
  if (data_len > 0 && data_start > 0) {
    std::memmove(raw.data(), raw.data() + data_start, data_len);
  }
  raw.resize(data_len);
  out.data = std::move(raw);
  return true;
}

} // namespace rdna4
