// Build with pwsh -File tests/build_raw_checks.ps1 -SampleTree
#include "engine.h"
#include "sample_tree.h"
#include <cstring>
#include "draft.h"

// Compile with -fno-access-control. Compare every node against an independent
// linear verify16 on the same prefix, then verify the compacted cache.
static void check_tree_gpu(rdna4::Engine& e) {
  using namespace rdna4;
  int ids[16], picks[16], path[16];
  for (int i=0; i<16; ++i) ids[i] = 435 + i*139;
  std::vector<float> expected(16*VOCAB), follow(VOCAB), features(16*5*H), got(16*5*H);
  for (int pos : {175, 249, 255, 2043, 2299}) {
    e.prepare_bench_prefix(pos, true);
    VerifyPosition v{};
    v.pos = pos;
    for (int i=1; i<16; ++i) {
      const int parent = i < 4 ? 0 : i-3;
      v.depth[i] = v.depth[parent]+1;
      v.path[i] = v.path[parent] | (uint64_t(i) << (4*v.depth[i]));
    }
    auto compare = [&](const float* a, const float* b, int n, int node) {
      if (std::memcmp(a,b,n*sizeof(float))) {
        int bad=0; double maxerr=0;
        for (int i=0;i<n;++i) {
          bad += a[i]!=b[i];
          maxerr=std::max(maxerr, std::abs(double(a[i])-b[i]));
        }
        std::printf("FAIL pos=%d node=%d mismatch=%d/%d max=%g\n",pos,node,bad,n,maxerr);
        throw std::runtime_error("tree verification differs from linear");
      }
    };
    for (int node=0;node<16;++node) {
      std::fill_n(path,16,54);
      for (int i=0;i<=v.depth[node];++i) path[i]=ids[(v.path[node]>>(4*i))&15];
      e.submit_verify(path,pos,16);
      std::copy_n(e.read_logit_rows(v.depth[node],1),VOCAB,expected.data()+node*VOCAB);
    }
    const int n = v.depth[15]+1;
    CK_HIP(hipMemcpy(features.data(),e.d_draft_feats_,n*5*H*4,hipMemcpyDeviceToHost));
    e.verify16(ids,pos+n,picks);
    std::copy_n(e.read_logit_rows(0,1),VOCAB,follow.data());
    e.submit_verify(ids,pos,16,&v);
    const auto* logits=e.read_logit_rows(0,16);
    for (int node=0;node<16;++node)
      compare(expected.data()+node*VOCAB,logits+node*VOCAB,VOCAB,node);
    e.commit_tree(v.path[15],n);
    CK_HIP(hipStreamSynchronize(e.stream()));
    CK_HIP(hipMemcpy(got.data(),e.d_draft_feats_,n*5*H*4,hipMemcpyDeviceToHost));
    compare(features.data(),got.data(),n*5*H,-1);
    e.verify16(ids,pos+n,picks);
    compare(follow.data(),e.read_logit_rows(0,1),VOCAB,-2);
    std::printf("PASS pos=%d all 16 x %d logits, features, post-commit KV\n",pos,VOCAB);
    std::fflush(stdout);
  }
  e.reset();
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "Usage: check_sample_tree MODEL DRAFT HSACO\n");
    return 2;
  }
  try {
    rdna4::Engine e;
    rdna4::EngineConfig cfg;
    cfg.model_dir = argv[1];
    cfg.draft_path = argv[2];
    cfg.hsaco_path = argv[3];
    std::string error;
    if (!e.init(cfg, &error)) throw std::runtime_error(error);
    check_tree_gpu(e);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
  }
}
