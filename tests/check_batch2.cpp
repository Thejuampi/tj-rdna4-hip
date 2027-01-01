// GPU qualification only. Compile through run_batch2_gpu.ps1. Include the
// engine exactly once so the test exercises the integration translation unit.
#include "engine.cpp"
#include "batch_gpu.inl"
#include "sample_tree.h"
#include <numeric>

namespace {
using namespace rdna4;
using Half = _Float16;
constexpr size_t slide_words = SLIDE_LAYERS*WINP*KV_DIM;
constexpr size_t draft_words = WINP*1024;

template<class T> void copy_out(T* host, const T* dev, size_t n) {
  CK_HIP(hipMemcpy(host, dev, n*sizeof(T), hipMemcpyDeviceToHost));
}
template<class T> void copy_in(T* dev, const T* host, size_t n) {
  CK_HIP(hipMemcpy(dev, host, n*sizeof(T), hipMemcpyHostToDevice));
}
template<class T> void equal_bits(const char* label, const T* ref, const T* got, size_t n) {
  if (!std::memcmp(ref, got, n*sizeof(T))) return;
  size_t first = n, bad = 0;
  for (size_t i = 0; i < n; ++i) if (std::memcmp(ref+i, got+i, sizeof(T))) {
    first = std::min(first,i);
    ++bad;
  }
  throw std::runtime_error(std::string(label)+" first="+std::to_string(first)+" differing="+
                           std::to_string(bad)+"/"+std::to_string(n));
}

// Only test code redirects the single-request engine. It runs eager, with
// no B=1 graphs bound to a different ring and no warmup on a live prefix.
struct Reference {
  Engine& e;
  SlotDeviceView old;
  bool graphs;
  void bind(const SlotDeviceView& slot) {
    e.kv_.slide_k_slab = slot.slide_k;
    e.kv_.slide_v_slab = slot.slide_v;
    for (int i = 0; i < SLIDE_LAYERS; ++i) {
      e.kv_.slide_k[i] = slot.slide_k + i*WINP*KV_DIM;
      e.kv_.slide_v[i] = slot.slide_v + i*WINP*KV_DIM;
    }
    e.kv_.d_ptable = slot.pages;
    if (auto* d = e.draft()) { d->kvK_ = slot.draft_k; d->kvV_ = slot.draft_v; }
  }
  Reference(Engine& engine, const SlotDeviceView& slot) : e(engine), graphs(e.cfg_.use_graphs) {
    old.slide_k = e.kv_.slide_k_slab;
    old.slide_v = e.kv_.slide_v_slab;
    old.pages = e.kv_.d_ptable;
    if (e.draft()) e.draft()->bind_primary(old);
    e.cfg_.use_graphs = false;
    bind(slot);
  }
  ~Reference() { bind(old); e.cfg_.use_graphs = graphs; }
};

struct Snapshot {
  struct Plane { uint8_t* ptr; std::vector<uint8_t> bytes; };
  std::vector<Plane> planes;
  template<class T> void add(T* ptr, size_t n) {
    auto& p = planes.emplace_back(Plane{reinterpret_cast<uint8_t*>(ptr), std::vector<uint8_t>(n*sizeof(T))});
    copy_out(p.bytes.data(), p.ptr, p.bytes.size());
  }
  void restore() const {
    for (auto& p : planes) copy_in(p.ptr, p.bytes.data(), p.bytes.size());
  }
  void check(const char* label) const {
    std::vector<uint8_t> actual;
    for (auto& p : planes) {
      actual.resize(p.bytes.size());
      copy_out(actual.data(), p.ptr, actual.size());
      equal_bits(label, p.bytes.data(), actual.data(), actual.size());
    }
  }
};

VerifyPosition topology(int pos, bool branch) {
  auto p = linear_position(pos);
  // Path 0,2,3,... skips a sibling, crossing page and ring boundaries.
  if (branch) for (int i = 2; i < 16; ++i) {
    p.depth[i] = i-1;
    p.path[i] = (i == 2 ? 0 : p.path[i-1]) | (uint64_t(i) << (4*p.depth[i]));
  }
  return p;
}

struct Fixture {
  Engine e;
  BatchGpu gpu{e};
  PairInput input;
  Half* secondary = nullptr;
  int* table = nullptr;
  int pages[2]{};
  int repeats = 10, long_pos = 0;
  bool graphs = true;
  Fixture(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("MODEL DRAFT|- HSACO [--no-graphs] [--weight-delta PATH] [--long POS] [--repeats N]");
    EngineConfig cfg;
    cfg.model_dir = argv[1];
    if (std::strcmp(argv[2],"-")) cfg.draft_path = argv[2];
    cfg.hsaco_path = argv[3];
    cfg.use_graphs = false;
    for (int i = 4; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--no-graphs") graphs = false;
      else if (a == "--weight-delta" && i+1 < argc) cfg.weight_delta_path = argv[++i];
      else if (a == "--long" && i+1 < argc) long_pos = std::stoi(argv[++i]);
      else if (a == "--repeats" && i+1 < argc) repeats = std::stoi(argv[++i]);
      else throw std::invalid_argument(a);
    }
    if (long_pos < 0 || long_pos > cfg.max_ctx-4096 || repeats < 1) throw std::invalid_argument("test range");
    pages[0] = (std::max(2304,long_pos)+32+255)/256;
    pages[1] = (2304+32+255)/256;
    cfg.initial_kv_tokens = (pages[0]+pages[1])*256;
    std::string err;
    if (!e.init(cfg,&err)) throw std::runtime_error(err);
    auto& a = input.slots[0];
    auto& b = input.slots[1];
    a.slide_k = e.kv_.slide_k_slab;
    a.slide_v = e.kv_.slide_v_slab;
    a.pages = e.kv_.d_ptable;
    CK_HIP(::hipMalloc(reinterpret_cast<void**>(&secondary),2*slide_words*sizeof(Half)));
    CK_HIP(hipMemset(secondary,0,2*slide_words*sizeof(Half)));
    b.slide_k = secondary;
    b.slide_v = secondary+slide_words;
    CK_HIP(::hipMalloc(reinterpret_cast<void**>(&table),pages[1]*sizeof(int)));
    b.pages.fill(table);
    if (auto* d = e.draft()) {
      d->bind_primary(a);
      if (!d->bind_secondary(b)) throw std::runtime_error("secondary draft allocation");
    }
    e.cfg_.use_graphs = graphs;
  }
  ~Fixture() {
    CK_HIP(hipStreamSynchronize(e.stream()));
    gpu.invalidate(0);
    if (secondary) (void)::hipFree(secondary);
    if (table) (void)::hipFree(table);
  }
  void sync() { CK_HIP(hipStreamSynchronize(e.stream())); }
  void prefix(int a, int b, int mapping) {
    sync();
    // Both contiguous and interleaved/recycled physical ownership. Keep
    // the actual table addresses stable across mapping changes.
    std::vector<int> map(pages[0]+pages[1]);
    std::iota(map.begin(),map.end(),0);
    if (mapping == 1) std::reverse(map.begin(),map.end());
    if (mapping >= 2) {
      std::mt19937 rng(1901+mapping);
      std::shuffle(map.begin(),map.end(),rng);
    }
    for (int f = 0; f < FULL_LAYERS; ++f) copy_in(input.slots[0].pages[f],map.data(),pages[0]);
    copy_in(table,map.data()+pages[0],pages[1]);
    for (int s : {0,1}) {
      Reference ref(e,input.slots[s]);
      int pos = s ? b : a;
      input.positions[s] = linear_position(pos);
      e.reset();
      int ids[256];
      for (int p = 0; p < pos; p += 256) {
        int n = std::min(256,pos-p);
        for (int t = 0; t < n; ++t) ids[t] = 256+(7919ll*(p+t)+791*s)%100000;
        e.forward_tokens(ids,n,p);
        if (e.draft()) e.draft()->inject(e,p,n);
      }
      for (int i = 0; i < 16; ++i) input.ids[s*16+i] = 435+139*i+817*s;
      sync();
    }
  }
  Snapshot snapshot(bool draft_only = false) {
    sync();
    Snapshot saved;
    for (auto& s : input.slots) {
      if (!draft_only) {
        saved.add(s.slide_k,slide_words); saved.add(s.slide_v,slide_words);
      }
      if (e.has_draft()) for (int i = 0; i < 5; ++i) {
        saved.add(s.draft_k[i],draft_words); saved.add(s.draft_v[i],draft_words);
      }
    }
    if (!draft_only) for (int f = 0; f < FULL_LAYERS; ++f) {
      size_t n = size_t(e.kv_.cap_pages)*256;
      saved.add(e.kv_.full_k[f],n*KV_DIM); saved.add(e.kv_.full_v[f],n*KV_DIM);
      saved.add(e.kv_.full_ks[f],n*KVH); saved.add(e.kv_.full_vs[f],n*KVH);
    }
    return saved;
  }
  void sequential(int out[2][15]) {
    for (int s : {0,1}) gpu.propose(input.slots[s],input.ids[16*s],input.positions[s].pos,out[s]);
  }
  void paired(int out[2][15]) {
    if (!gpu.propose_pair(input,out)) throw std::runtime_error("paired proposal unavailable");
  }
};
#ifndef BATCH2_BENCH
void check_draft(Fixture& f) {
  auto& e = f.e;
  auto& in = f.input;
  if (!e.has_draft()) return;
  auto initial = f.snapshot(true);
  int ref[2][15], got[2][15];
  topk::Batch ref_top[2]{}, got_top{};
  std::vector<float> logits(30*VOCAB), row(VOCAB);
  for (int s : {0,1}) {
    Reference one(e,in.slots[s]);
    e.draft()->propose(e,in.ids[s*16],in.positions[s].pos,ref[s]);
    copy_out(logits.data()+s*15*VOCAB,e.d_logits_batch()+VOCAB,15*VOCAB);
    ref_top[s] = *e.read_top128();
  }
  auto expected = f.snapshot(true);
  initial.restore();
  for (int s : {0,1}) {
    f.gpu.propose(in.slots[s],in.ids[16*s],in.positions[s].pos,got[s]);
    for (int i = 1; i < 16; ++i) {
      f.gpu.read_logits(i,row.data());
      equal_bits("sequential draft",logits.data()+(15*s+i-1)*VOCAB,row.data(),VOCAB);
    }
    equal_bits("sequential picks",ref[s],got[s],15);
  }
  expected.check("sequential rings");
  initial.restore();
  if (e.draft()->fast_head(e)) {
    auto ordered = [](const topk::Row& r) {
      std::array<topk::Entry,topk::width> entries;
      for (int i = 0; i < topk::width; ++i) entries[i] = r.load(i);
      std::sort(entries.begin(),entries.end(),[](auto a, auto b) {
        return topk::key(a.raw,a.id) > topk::key(b.raw,b.id);
      });
      return entries;
    };
    f.paired(got);
    for (int s : {0,1}) {
      equal_bits("paired draft picks",ref[s],got[s],15);
      for (int i = 1; i < 16; ++i) {
        f.gpu.read_logits(16*s+i,row.data());
        equal_bits("paired draft",logits.data()+(15*s+i-1)*VOCAB,row.data(),VOCAB);
      }
      f.gpu.read_top128(16*s,got_top);
      for (int i = 1; i < 16; ++i) {
        equal_bits("paired draft top128",ordered(ref_top[s].row[i]).data(),
                   ordered(got_top.row[i]).data(),topk::width);
        equal_bits("paired draft rank129",&ref_top[s].row[i].excluded,
                   &got_top.row[i].excluded,1);
      }
    }
    expected.check("paired rings");
  } else if (f.gpu.propose_pair(in,got)) throw std::runtime_error("unsupported pair accepted");
  initial.restore();
}

void check_target(Fixture& f, int mask, int width) {
  auto& e = f.e;
  auto& in = f.input;
  auto& gpu = f.gpu;
  in.tree_mask = mask;
  int n[2] = {width,17-width};
  int picks[32], actual[32];
  std::vector<float> logits(32*VOCAB), follow(32*VOCAB), row(VOCAB);
  std::vector<float> features(32*5*H), compact(features.size()), got(features.size());
  topk::Batch top[2]{}, result{};
  auto initial = f.snapshot();
  for (int s : {0,1}) {
    int pos = in.positions[s].pos;
    auto& p = in.positions[s];
    bool tree = mask & (1<<s);
    p = topology(pos,tree && n[s] < 16);
    Reference one(e,in.slots[s]);
    e.submit_verify(in.ids.data()+s*16,pos,16,tree ? &p : nullptr);
    e.read_verify(16,picks+s*16,logits.data()+s*16*VOCAB);
    top[s] = *e.read_top128();
    if (e.has_draft()) copy_out(features.data()+s*16*5*H,e.d_draft_feats_,16*5*H);
  }
  // Compaction could hide an incorrect write to a skipped sibling.
  // Restore each reference tap block at row zero for the B=1 commit.
  auto written = f.snapshot();
  for (int s : {0,1}) {
    auto& p = in.positions[s];
    int pos = p.pos;
    Reference one(e,in.slots[s]);
    if (e.has_draft()) copy_in(e.d_draft_feats_,features.data()+s*16*5*H,16*5*H);
    e.pos_ = pos;
    if (mask & (1<<s)) e.commit_tree(p.path[n[s] == 16 ? 15 : n[s] == 1 ? 0 : n[s]],n[s]);
    f.sync();
    if (e.has_draft()) {
      copy_out(compact.data()+s*16*5*H,e.d_draft_feats_,16*5*H);
      e.draft()->inject(e,pos,n[s]);
      f.sync();
    }
  }
  auto expected = f.snapshot();
  std::vector<float> following(16*VOCAB);
  auto next = [&](bool compare) {
    for (int s : {0,1}) {
      Reference one(e,in.slots[s]);
      int ids[16];
      auto* ref = follow.data()+s*16*VOCAB;
      e.verify16(in.ids.data()+s*16,in.positions[s].pos+n[s],ids,compare ? following.data() : ref);
      if (compare) equal_bits("following verify",ref,following.data(),16*VOCAB);
    }
  };
  next(false);
  initial.restore();
  gpu.submit_pair(in);
  gpu.read_picks(actual);
  equal_bits("target picks",picks,actual,32);
  written.check("pre-commit KV");
  for (int i = 0; i < 32; ++i) {
    gpu.read_logits(i,row.data());
    equal_bits("target logits",logits.data()+i*VOCAB,row.data(),VOCAB);
  }
  if (e.has_draft()) {
    copy_out(got.data(),e.d_draft_feats_,got.size());
    equal_bits("features",features.data(),got.data(),got.size());
  }
  for (int s : {1,0}) {
    gpu.read_top128(s*16,result);
    // Atomic scatter order is unspecified. Compare the complete ranked set
    // and rank-129 cutoff, retaining the raw FP32 bit patterns.
    auto ordered = [](const topk::Row& r) {
      std::array<topk::Entry,topk::width> entries;
      for (int i = 0; i < topk::width; ++i) entries[i] = r.load(i);
      std::sort(entries.begin(),entries.end(),[](auto a, auto b) {
        return topk::key(a.raw,a.id) > topk::key(b.raw,b.id);
      });
      return entries;
    };
    for (int i = 0; i < 16; ++i) {
      equal_bits("top128",ordered(top[s].row[i]).data(),ordered(result.row[i]).data(),topk::width);
      equal_bits("rank129",&top[s].row[i].excluded,&result.row[i].excluded,1);
    }
    auto& p = in.positions[s];
    if (mask & (1<<s)) gpu.commit_tree(in.slots[s],p.pos,s*16,
                                      p.path[n[s] == 16 ? 15 : n[s] == 1 ? 0 : n[s]],n[s]);
    if (e.has_draft()) gpu.inject(in.slots[s],p.pos,n[s],s*16);
  }
  f.sync();
  expected.check("post-commit KV");
  if (e.has_draft()) {
    copy_out(got.data(),e.d_draft_feats_,got.size());
    equal_bits("compacted features",compact.data(),got.data(),got.size());
  }
  next(true);
  initial.restore();
  std::printf("PASS mask=%d pos=%d/%d widths=%d/%d graphs=%d 6465536 logits, picks, top128, KV, features and follow-up\n",
              mask,in.positions[0].pos,in.positions[1].pos,n[0],n[1],f.graphs);
}
#endif
} // namespace

#ifndef BATCH2_BENCH
int main(int argc, char** argv) {
  try {
    Fixture f(argc,argv);
    constexpr int edge[] = {0,1,15,16,31,32,249,255,256,2047,2048,2288,2289,2299,2303,2304};
    static_assert(std::size(edge) == 16);
    for (int i = 0; i < 16; ++i) {
      f.prefix(edge[i],edge[15-i],i%4);
      check_draft(f);
      for (int mask = 0; mask < 4; ++mask) check_target(f,mask,i+1);
    }
    if (f.long_pos) {
      f.prefix(f.long_pos,WINP-1,3);
      check_draft(f);
      for (int mask = 0; mask < 4; ++mask) check_target(f,mask,9);
    }
    return 0;
  } catch (const std::exception& ex) { std::fprintf(stderr,"FAIL %s\n",ex.what()); return 1; }
}
#endif
