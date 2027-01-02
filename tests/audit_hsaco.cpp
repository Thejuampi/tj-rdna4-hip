// CPU-only gfx1201 code-object audit. No HIP headers, driver or external parser.
// ELF and kernel descriptor layout: https://llvm.org/docs/AMDGPUUsage.html
#include <charconv>
#include <string>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

namespace {
using Bytes = std::string_view;
using U = uint64_t;

void require(bool ok, const char* why) {
  if (!ok) throw why;
}

Bytes slice(Bytes data, U pos, U n) {
  require(pos <= data.size() && n <= data.size() - pos, "truncated or invalid range");
  return data.substr(pos, n);
}

// This target is little endian. memcpy also handles unaligned bundle headers.
template<class T> T get(Bytes b, U pos) {
  T v;
  std::memcpy(&v, slice(b, pos, sizeof v).data(), sizeof v);
  return v;
}
uint16_t u16(Bytes b, U pos) { return get<uint16_t>(b, pos); }
uint32_t u32(Bytes b, U pos) { return get<uint32_t>(b, pos); }
U u64(Bytes b, U pos) { return get<U>(b, pos); }

std::vector<char> read_file(const char* path) {
#ifdef _MSC_VER
  FILE* f = nullptr;
  fopen_s(&f, path, "rb");
#else
  FILE* f = std::fopen(path, "rb");
#endif
  require(f != nullptr, "cannot open file");
  long n = std::fseek(f, 0, SEEK_END) ? -1 : std::ftell(f);
  std::rewind(f);
  std::vector<char> bytes(n > 0 ? n : 0);
  bool ok = n > 0 && std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
  std::fclose(f);
  require(ok, "cannot read file");
  return bytes;
}

Bytes image(Bytes file) {
  if (!file.starts_with("__CLANG_OFFLOAD_BUNDLE__")) return file;
  U count = u64(file, 24), pos = 32, start = 0;
  Bytes elf;
  for (U i = 0; i < count; ++i) {
    auto hdr = slice(file, pos, 24);
    Bytes id = slice(file, pos + 24, u64(hdr, 16));
    pos += 24 + id.size();
    Bytes body = slice(file, u64(hdr, 0), u64(hdr, 8));
    if (id.ends_with("amdgcn-amd-amdhsa--gfx1201")) {
      require(elf.empty() && !body.empty(), "duplicate or empty gfx1201 image");
      start = u64(hdr, 0);
      elf = body;
    }
  }
  require(!elf.empty() && start >= pos, "missing or overlapping gfx1201 image");
  return elf;
}

// Only materialize audit fields. Skip e.g. kernel argument maps in place.
struct MsgPack {
  Bytes data;
  Bytes take(U n) {
    Bytes b = slice(data, 0, n);
    data.remove_prefix(n);
    return b;
  }
  U be(unsigned n) {
    U x = 0;
    for (unsigned char c : take(n)) x = (x << 8) | c;
    return x;
  }
  unsigned tag() { return unsigned(be(1)); }
  static unsigned width(unsigned t) { return 1u << (t & 3); }
  U number() {
    auto t = tag();
    if (t < 128) return t;
    require(t >= 0xcc && t <= 0xd3, "expected integer");
    unsigned n = width(t);
    U v = be(n);
    require(t < 0xd0 || !(v >> (8*n - 1)), "negative metadata counter");
    return v;
  }
  Bytes str() {
    auto t = tag();
    if ((t & 0xe0) == 0xa0) return take(t & 31);
    require(t >= 0xd9 && t <= 0xdb, "expected string");
    return take(be(width(t - 0xd9)));
  }
  U count(bool map) {
    auto t = tag();
    if ((t & 0xf0) == (map ? 0x80 : 0x90)) return t & 15;
    require((t & 0xfe) == (map ? 0xde : 0xdc), "expected container");
    return be((t & 1) ? 4 : 2);
  }
  void skip(unsigned depth = 0) {
    require(depth < 32 && !data.empty(), "invalid nested MessagePack");
    auto t = (unsigned char)data.front();
    if ((t & 0xe0) == 0x80 || (t >= 0xdc && t <= 0xdf)) {
      bool map = (t & 0xf0) == 0x80 || t >= 0xde;
      for (U n = count(map) * (map ? 2 : 1); n; --n) skip(depth + 1);
    } else if ((t & 0xe0) == 0xa0 || (t >= 0xd9 && t <= 0xdb)) {
      str();
    } else {
      tag();
      if (t < 128 || t >= 224 || t == 0xc0 || t == 0xc2 || t == 0xc3) return;
      if (t >= 0xca && t <= 0xd3) take(width(t));
      else if (t >= 0xc4 && t <= 0xc6) take(be(width(t)));
      else throw "unsupported MessagePack value";
    }
  }
};

struct Kernel {
  Bytes name, symbol, body;
  U group, priv, args, vgpr, sgpr, vspill, sspill, wave, wgp, max_threads;
  U entry = 0, code = 0;
  bool exact_vgpr = false;
};
using Kernels = std::vector<Kernel>;

void check(bool ok, const Kernel& k, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "%.*s: ", int(k.name.size()), k.name.data());
    throw msg;
  }
}

Kernel kernel(MsgPack& m) {
  Kernel k{};
  struct Field { Bytes name; U* dst; };
  Field fields[] = {
    {".group_segment_fixed_size",&k.group}, {".private_segment_fixed_size",&k.priv},
    {".kernarg_segment_size",&k.args}, {".vgpr_count",&k.vgpr}, {".sgpr_count",&k.sgpr},
    {".vgpr_spill_count",&k.vspill}, {".sgpr_spill_count",&k.sspill},
    {".wavefront_size",&k.wave}, {".workgroup_processor_mode",&k.wgp},
    {".max_flat_workgroup_size",&k.max_threads}
  };
  for (U n = m.count(true); n; --n) {
    Bytes key = m.str();
    if (key == ".name" || key == ".symbol") {
      Bytes& dst = key == ".name" ? k.name : k.symbol;
      require(dst.empty(), "duplicate kernel name or symbol field");
      dst = m.str();
      require(!dst.empty() && dst.find('\0') == Bytes::npos, "invalid kernel name");
    } else if (key == ".uses_dynamic_stack") {
      require(m.tag() == 0xc2, "dynamic private stack");
    } else {
      bool found = false;
      for (auto& f : fields) if (f.name == key) {
        require(f.dst, "duplicate metadata field");
        *f.dst = m.number();
        f.dst = nullptr;
        found = true;
        break;
      }
      if (!found) m.skip();
    }
  }
  for (auto f : fields) check(!f.dst, k, "missing metadata field");
  check(!k.name.empty() && k.symbol.ends_with(".kd") &&
        k.symbol.substr(0, k.symbol.size()-3) == k.name, k, "descriptor symbol mismatch");
  if (k.vspill || k.sspill || k.priv) {
    std::fprintf(stderr, "%.*s: VGPR/SGPR spills %llu/%llu, private %llu bytes\n",
                 int(k.name.size()), k.name.data(), k.vspill, k.sspill, k.priv);
    throw "spill/private memory check failed";
  }
  check(k.vgpr <= 256 && k.sgpr <= 128 && k.wave == 32 && k.wgp <= 1, k, "invalid register or wave metadata");
  return k;
}

Kernels metadata(Bytes desc) {
  MsgPack m{desc};
  Kernels ks;
  bool target = false;
  for (U n = m.count(true); n; --n) {
    Bytes key = m.str();
    if (key == "amdhsa.target") {
      require(!target && m.str() == "amdgcn-amd-amdhsa--gfx1201", "wrong or duplicate amdhsa.target");
      target = true;
    } else if (key == "amdhsa.kernels") {
      U size = m.count(false);
      require(ks.empty() && size && size <= desc.size()/32, "invalid kernel array");
      ks.reserve(size);
      for (U i = 0; i < size; ++i) {
        Kernel k = kernel(m);
        for (const auto& other : ks) check(other.name != k.name, k, "duplicate metadata record");
        ks.push_back(k);
      }
    } else m.skip();
  }
  require(target && !ks.empty() && m.data.empty(), "incomplete or trailing metadata");
  return ks;
}

struct Elf {
  Bytes file, headers;
  unsigned count;
  explicit Elf(Bytes e) : file(e), count(u16(e, 60)) {
    require(e.starts_with("\177ELF\2\1\1\100") && u16(e, 16) == 3 && u16(e, 18) == 224 &&
            (u32(e, 48) & 0xff) == 0x4e, "expected gfx1201 AMDHSA ELF64");
    require(u16(e, 58) == 64, "invalid section header size");
    headers = slice(e, u64(e, 40), count * 64ull);
  }
  Bytes section(unsigned i) const { return slice(headers, 64ull*i, 64); }
  Bytes contents(Bytes h) const { return slice(file, u64(h, 24), u64(h, 32)); }

  Kernels notes() const {
    Bytes desc;
    for (unsigned i = 0; i < count; ++i) {
      auto h = section(i);
      if (u32(h, 4) != 7) continue; // SHT_NOTE
      auto b = contents(h);
      auto padded = [](U n) { return (n + 3) & ~U(3); };
      for (U p = 0; p < b.size();) {
        auto hdr = slice(b, p, 12);
        U ns = u32(hdr, 0), ds = u32(hdr, 4);
        Bytes name = slice(b, p+12, ns);
        Bytes body = slice(b, p+12+padded(ns), ds);
        p += 12 + padded(ns) + padded(ds);
        require(p <= b.size(), "truncated ELF note padding");
        if (u32(hdr, 8) == 32 && name == Bytes("AMDGPU\0", 7)) {
          require(desc.empty() && !body.empty(), "duplicate or empty NT_AMDGPU_METADATA");
          desc = body;
        }
      }
    }
    require(!desc.empty(), "missing NT_AMDGPU_METADATA");
    return metadata(desc);
  }

  void symbols(Bytes h, Kernels& ks) const {
    auto sym = contents(h), strings = section(u32(h, 40));
    require(u64(h, 56) == 24 && !(sym.size()%24) && u32(strings, 4) == 3, "invalid ELF symbol table");
    auto str = contents(strings);
    for (auto& k : ks) { k.entry = k.code = 0; k.exact_vgpr = false; }
    for (U p = 0; p < sym.size(); p += 24) {
      U off = u32(sym, p);
      require(off < str.size(), "bad symbol string offset");
      U end = str.find('\0', off);
      require(end != Bytes::npos, "unterminated symbol");
      Bytes name = str.substr(off, end-off);
      bool kd = name.ends_with(".kd"), reg = name.ends_with(".num_vgpr");
      auto type = sym[p+4] & 15;
      if (!kd && !reg && type != 2) continue;
      Bytes key = name.substr(0, name.size() - (kd ? 3 : reg ? 9 : 0));
      Kernel* match = nullptr;
      for (auto& k : ks) if (key == k.name) { match = &k; break; }
      require(!kd || match, "orphan kernel descriptor");
      if (!match) continue; // e.g. non-kernel device function
      auto& k = *match;
      unsigned idx = u16(sym, p+6);
      U addr = u64(sym, p+8), len = u64(sym, p+16);
      if (reg) {
        check(!k.exact_vgpr && idx == 0xfff1 && addr == k.vgpr, k, "VGPR symbol mismatch");
        k.exact_vgpr = true;
        continue;
      }
      auto sh = section(idx);
      check(idx && u32(sh, 4) == 1 && addr >= u64(sh, 16) && len, k, "invalid symbol section");
      auto d = slice(contents(sh), addr - u64(sh, 16), len);
      if (!kd) {
        check(!k.code && addr && addr%256 == 0 && (u64(sh, 8)&4), k, "invalid kernel entry");
        k.code = addr;
        k.body = d;
        continue;
      }
      check(!k.entry && type == 1 && len == 64 && addr%64 == 0 && !(u64(sh, 8)&4),
            k, "invalid or duplicate kernel descriptor");
      check(u32(d, 0) == k.group && u32(d, 4) == k.priv && u32(d, 8) == k.args,
            k, "LDS/private/kernarg size mismatch");
      // GFX12 wave32 encodes VGPRs in eights. LLVM can pad the allocation
      // for occupancy. The local .num_vgpr symbol reports the exact count.
      unsigned rsrc1 = u32(d, 48), blocks = (rsrc1 & 63) + 1;
      check(blocks <= 32 && blocks*8 >= k.vgpr && !(rsrc1 & 0x3c0) &&
            ((rsrc1 >> 29)&1) == k.wgp && (u16(d, 56)&0x400) && !(u32(d, 52)&1),
            k, "register, scratch or wave descriptor mismatch");
      k.entry = addr + u64(d, 16); // signed PC-relative displacement, modulo 2^64
      check(k.entry != 0, k, "empty entry point");
    }
    for (auto& k : ks) {
      check(k.code && k.entry == k.code, k, "missing descriptor or wrong entry point");
      if (u32(h, 4) == 2) check(k.exact_vgpr, k, "missing .num_vgpr symbol");
    }
  }

  Kernels audit() const {
    auto ks = notes();
    bool checked = false;
    for (unsigned i = 0; i < count; ++i) {
      auto h = section(i);
      if (u32(h, 4) == 2 || u32(h, 4) == 11) { // SYMTAB and DYNSYM
        symbols(h, ks);
        checked = true;
      }
    }
    require(checked, "missing ELF symbol table");
    return ks;
  }
};

// Verify the address and encoding of every instruction against the ELF.
// llvm-objdump prints the words in its AMDGPU comments even with
// --no-show-raw-insn. Exclude alignment padding beyond the symbol's size.
Bytes disassembly(const Kernel& k, Bytes text) {
  std::string key = "<" + std::string(k.name) + ">:";
  size_t start = text.find(key);
  check(start != Bytes::npos, k, "missing disassembly");
  start = text.find('\n', start);
  check(start != Bytes::npos, k, "missing instruction body");
  text.remove_prefix(start + 1);
  size_t pos = 0, bytes = 0;
  while (bytes < k.body.size()) {
    size_t end = text.find('\n', pos);
    auto line = text.substr(pos, end - pos);
    auto comment = line.rfind("// ");
    check(comment != Bytes::npos && line.find("<unknown>") == Bytes::npos, k, "undecoded instruction");
    auto words = line.substr(comment + 3);
    auto hex = [&]() {
      U n = 0;
      auto result = std::from_chars(words.data(), words.data() + words.size(), n, 16);
      check(result.ec == std::errc{}, k, "invalid disassembly word");
      words.remove_prefix(result.ptr - words.data());
      return n;
    };
    check(hex() == k.code + bytes && words.starts_with(": "), k, "wrong disassembly address");
    words.remove_prefix(2);
    do {
      check(hex() == u32(k.body, bytes), k, "disassembly does not match HSACO");
      bytes += 4;
      while (words.starts_with(" ")) words.remove_prefix(1);
    } while (!words.empty() && words.front() != '\r' && words.front() != '<');
    check(end != Bytes::npos || bytes == k.body.size(), k, "truncated disassembly");
    pos = end == Bytes::npos ? text.size() : end + 1;
  }
  auto body = text.substr(0, pos);
  check(body.find("s_endpgm") != Bytes::npos, k, "missing s_endpgm");
  return body;
}

constexpr Bytes paired_kernels[] = {
  "batch2_qk_write_slide", "batch2_qk_write_q8", "draft_bf16_conv_pair",
  "draft_qkv32_pair", "draft_out32_pair", "draft_pick_final_pair", "draft_gate_up32_pair", "draft_head_iq4_xs_pair"
};

void audit_isa(const Kernels& ks, const char* path, bool delta) {
  auto data = read_file(path);
  Bytes text(data.data(), data.size());
  require(delta == (ks.size() == 2), "wrong ISA module");
  if (delta) {
    for (const auto& k : ks) {
      require(k.name == "weight_delta" || k.name == "weight_delta_split4", "unexpected delta kernel");
      check(disassembly(k, text).find("global_inv") == Bytes::npos, k, "unexpected global_inv");
    }
    std::puts("ISA: weight_delta + weight_delta_split4 with 0 global_inv");
    return;
  }
  // Include optional taps and fallback paths, even when this GGUF uses
  // only raw_input_* and the specialized decode attention kernels.
  constexpr Bytes required[] = {
    "rms_norm", "rms_norm_add", "sum_partials", "raw_norm_split4", "raw_norm_delta",
    "raw_input_full", "raw_input_slide", "raw_merge_gate", "ggml_sum_silu_f32",
    "raw_pick_blocks", "raw_pick_final", "lc_attn_dec1_q8", "lc_attn_dec1_slide",
    "lc_attn_dec1_fp16", "qk_norm_rope_kv_write", "qk_norm_rope_kv_write_q8",
    "attention_vt_sk", "attention_vt_sk_q8", "attention_merge_gqa", "ggml_sum_qkvg",
    "draft_argmax", "capture_feat", "sigmoid_mul", "silu_mul", "sig_mul_f16", "sig_mul_f16_packed256",
    "prep_hadamard2_f16", "prep_hadamard2_v2", "prep_hadamard_v2", "prep_hadamard_f16",
    "prep_hadamard_sig_f16", "prep_hadamard_silu_f16", "gemv_p2_f16z_sk",
    "gemv_q4_nosk_f16", "gemv_q4_nosk_f32", "gemv_q4_f16", "gemv_q4_f32",
    "r3_qk_write256", "r3_qk_write256_q8", "ver16_qk_write", "ver16_qk_write_q8",
    "ver16_kv_q8_0", "lc_attn_ver16_q8", "lc_attn_ver16_slide", "ver16_merge_gate",
    "ver16_norm_split4", "ver16_norm_delta", "f32_to_f16_plain", "ggml_sum_silu_f16",
    "r3_norm_pack256", "r3_add_norm_pack256", "r3_q8_kv256",
    "prefill_wmma_full_q8", "prefill_wmma_full_f16", "prefill_wmma_slide_q8", "prefill_wmma_slide_f16",
    "sample_top128_tiles", "sample_top128_rows", "sample_exp_sum", "draft_inject_kv16", "draft_inject_finish",
    "lc_attn_ver32_q8", "lc_attn_ver32_slide", "sample_exp_sum_dev", "draft_rms_bf16_layer0", "draft_selector_hidden", "draft_top16_tiles", "draft_top16_rows"
  };
  // Check the launch bound in the object independently of the host grid in replay.
  constexpr struct { Bytes name; U vgpr, lds; } original[] = {
    {"ggml_gemm_v16_full_IQ3_XXS", 72, 17920},
    {"ggml_gemm_v16_full_IQ3_S",   64, 18944},
    {"ggml_gemm_v16_full_IQ2_S",   70, 25088},
  };
  unsigned compact = 0, direct = 0, four = 0, fused = 0;
  unsigned found = 0, gemv = 0, pairs = 0, mix = 0, tiles = 0, draft = 0;
  for (const auto& k : ks) {
    Bytes n = k.name;
    bool pair = n.starts_with("raw_pair_"), single = n.starts_with("ggml_gemv_sk_");
    bool full = n.starts_with("ggml_gemm_v16_full_"), drafter = n.starts_with("draft_");
    bool listed = false;
    for (auto name : required) listed |= name == n;
    for (auto name : paired_kernels) listed |= name == n;
    const bool packed = n.starts_with("ggml_gemm_pre64_direct_");
    if (!listed && !pair && !single && !full && !drafter && !packed) continue;
    auto body = disassembly(k, text);
    check(body.find("global_inv") == Bytes::npos, k, "unexpected global_inv");
    check(body.find("scratch_") == Bytes::npos, k, "unexpected scratch access");
    if (n == "draft_inject_kv16") {
      unsigned wmma = 0;
      for (size_t i = 0; (i = body.find("v_wmma_f32_16x16x16_f16", i)) != Bytes::npos; ++i) ++wmma;
      check(wmma == 16, k, "expected sixteen K16 WMMAs per injection split");
    }
    for (const auto& ref : original) if (n == ref.name) {
      check(k.max_threads == 256 && k.vgpr == ref.vgpr && k.group == ref.lds,
            k, "verify16 workgroup size or VGPR/LDS mismatch");
      std::printf("%.*s: max threads %llu, VGPR %llu, LDS %llu B\n",
                  int(n.size()), n.data(), k.max_threads, k.vgpr, k.group);
      ++compact;
    }
    if (n.starts_with("prefill_wmma_")) {
      const auto exp = body.find("v_exp_f32");
      check(exp != Bytes::npos, k, "missing FP32 exponential");
      unsigned qk = 0, pv = 0;
      for (size_t pos = 0; (pos = body.find("v_wmma_f32_16x16x16_f16", pos)) != Bytes::npos; ++pos)
        ++(pos < exp ? qk : pv);
      check(qk >= 16 && pv >= 16, k, "missing QK or PV FP16 WMMAs around softmax");
    }
    if (packed) {
      ++direct;
      const bool iq = n.ends_with("_IQ2_S") || n.ends_with("_IQ3_S") || n.ends_with("_IQ3_XXS");
      check(k.max_threads == (iq ? 128 : 256), k, "incorrect direct launch bound");
      if (iq) {
        ++four;
        check(body.find("v_wmma_f32_16x16x16_f16") != Bytes::npos, k, "missing WMMA");
        if (n.starts_with("ggml_gemm_pre64_direct_silu_") || n.starts_with("ggml_gemm_pre64_direct_sig_")) {
          ++fused;
          check(body.find("v_exp_f32") != Bytes::npos, k, "missing fused activation");
        }
      }
    }
    found += listed;
    tiles += full;
    draft += drafter;
    pairs += pair;
    gemv += single;
    if (pair || single) {
      bool mixed = n.ends_with("_IQ2_S") || n.ends_with("_IQ3_S") || n.ends_with("_IQ3_XXS") ||
                   n.ends_with("_IQ4_XS") || n.ends_with("_IQ1_S") || n.ends_with("_IQ1_M") ||
                   n.ends_with("_Q8_0");
      // Every raw pair has a second, independent Q8_0 GEMV. Counting
      // only 128 here would let its MIX sites hide a broken IQ loop.
      unsigned count = 0;
      for (size_t i = 0; (i = body.find("v_fma_mix_f32", i)) != Bytes::npos; ++i) ++count;
      check(count >= 128u * (unsigned(mixed) + unsigned(pair)), k, "missing v_fma_mix_f32");
      mix += mixed;
    }
  }
  require(found == std::size(required) + std::size(paired_kernels) && gemv == 15 && pairs == 15 &&
          mix == 14 && tiles == 15 && draft == 38 && compact == std::size(original) &&
          direct == 45 && four == 9 && fused == 6, "incomplete ISA coverage");
  std::printf("ISA: 0 global_inv in %u stages (decode, verify, prefill, sampling and fallbacks), "
              "%u GEMV, %u pairs, %u V16 full, %u direct (%u four-wave, %u fused) and %u draft kernels. "
              "MIX checked in %u main loops + %u Q8 partners\n",
              found, gemv, pairs, tiles, direct, four, fused, draft, mix, pairs);
}

unsigned audit(const char* path, const char* isa = nullptr, bool delta = false) {
  auto bytes = read_file(path);
  Bytes file(bytes.data(), bytes.size());
  auto ks = Elf(image(file)).audit();
  if (isa) audit_isa(ks, isa, delta);
  U vg = 0, sg = 0;
  unsigned drafts = 0, inject = 0, paired = 0;
  for (auto& k : ks) {
    drafts += k.name.starts_with("draft_");
    bool batch = false;
    for (auto name : paired_kernels) batch |= k.name == name;
    paired += batch;
    bool grouped = k.name == "draft_inject_kv16" || k.name == "draft_inject_finish";
    inject += grouped;
    if (batch || grouped || k.name == "sample_exp_sum" || k.name == "sample_exp_sum_dev" || k.name == "draft_selector_hidden" || k.name == "draft_rms_bf16_layer0" || k.name == "lc_attn_ver32_q8" || k.name == "lc_attn_ver32_slide") {
      std::printf("%.*s: VGPR %llu, SGPR %llu, LDS %llu B, spills 0/0, private 0 B\n",
                  int(k.name.size()), k.name.data(), k.vgpr, k.sgpr, k.group);
    }
    if (k.vgpr > vg) vg = k.vgpr;
    if (k.sgpr > sg) sg = k.sgpr;
  }
  if (!(ks.size() == 2 && (ks[0].name == "weight_delta" || ks[0].name == "weight_delta_split4"))) {
    require(ks.size() == 355 + std::size(paired_kernels) && drafts == 38, "unexpected main or draft kernel count");
    require(paired == std::size(paired_kernels), "missing mandatory paired kernel");
    require(inject == 2, "missing mandatory draft injection kernel");
  }
  U hash = 14695981039346656037ull;
  for (unsigned char c : file) hash = (hash ^ c) * 1099511628211ull;
  std::printf("%s gfx1201: %zu kernels, peak VGPR/SGPR %llu/%llu, spills 0/0, private 0 B, "
              "FNV-1a64 %016llx (%zu bytes)\n", path, ks.size(), vg, sg, hash, file.size());
  return unsigned(ks.size());
}
} // namespace

int main(int argc, char** argv) {
  const char* path = "audit_hsaco";
  try {
    unsigned count = 0;
    int first = 1;
    const char* isa = nullptr;
    if (argc > 1 && Bytes(argv[1]) == "--isa") {
      path = argv[1];
      require(argc > 2, "expected llvm-objdump disassembly path");
      isa = argv[2];
      first = 3;
    }
    const char* delta_isa = nullptr;
    if (argc > first && Bytes(argv[first]) == "--delta-isa") {
      require(isa && argc > first+1, "expected main and delta disassembly paths");
      delta_isa = argv[first+1];
      first += 2;
    }
    // The default command certifies both modules. Explicit HSACO paths
    // without --isa retain the metadata-only mode for standalone tooling.
    if (argc == 1) {
      isa = "build/rdna4_kernels.isa";
      delta_isa = "build/weight_delta.isa";
    }
    if (argc == first) {
      count += audit(path = "build/rdna4_kernels.hsaco", isa);
      count += audit(path = "build/weight_delta.hsaco", delta_isa, true);
    } else {
      require(!delta_isa || argc == first + 2, "expected two HSACO files");
      for (int i = first; i < argc; ++i)
        count += audit(path = argv[i], i == first ? isa : delta_isa, i != first);
    }
    std::printf("PASS %u kernel descriptors, VGPR/SGPR spills 0/0, private 0 B\n", count);
    return 0;
  } catch (const char* why) {
    std::fprintf(stderr, "%s: %s\n", path, why);
    return 1;
  }
}
