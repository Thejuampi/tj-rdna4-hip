#ifdef BATCH2_WRITERS
// Host-only build using the same wave/LDS simulator as replay_attention.
#include "writer_host.inc"
#include "batch_views.h"
#include "kernels/batch2_verify.hip"

int main() {
  constexpr int plane = 8*Q_DIM + 52*KV_DIM;
  std::vector<float> full(32*plane), narrow(16*plane);
  std::mt19937 rng(1201);
  for (auto& v : full) v = (int(rng()%2049)-1024)/1024.f;
  float freq[64];
  for (int i = 0; i < 64; ++i) freq[i] = std::pow(500000.,-i/64.);
  int pt[2][10]{};
  pt[0][0] = 2; pt[0][1] = 0;
  pt[1][8] = 1; pt[1][9] = 3;
  struct Output {
    std::vector<float> q, g;
    std::vector<Half> k, v, ks, vs;
    std::vector<int8_t> k8, v8;
    Output() : q(32*Q_DIM,NAN), g(q), k(2*ring*KV_DIM,-999), v(k),
               ks(4*256*2,-1), vs(ks), k8(4*256*KV_DIM,-128), v8(k8) {}
  };
  for (int mask = 0; mask < 4; ++mask) for (bool q8 : {false,true}) {
    Output ref, got;
    rdna4::VerifyBatch2Position pos{};
    auto* base = reinterpret_cast<int*>(&pos);
    for (int s : {0,1}) {
      auto& p = pos.lane[s].value;
      p.pos = s ? 2303 : 249;
      bool tree = mask & (1<<s);
      for (int i = 0; i < 16; ++i) p.depth[i] = tree ? (i+2)/3 : i;
      int offset = 0;
      for (int width : {Q_DIM,KV_DIM,KV_DIM,Q_DIM})
        for (int j = 0; j < (width == Q_DIM ? 4 : 26); ++j) {
          std::copy_n(full.data()+32*offset+s*16*width,16*width,narrow.data()+16*offset);
          offset += width;
        }
      auto* q = ref.q.data()+s*16*Q_DIM;
      auto* g = ref.g.data()+s*16*Q_DIM;
      auto* k = ref.k.data()+s*ring*KV_DIM;
      auto* v = ref.v.data()+s*ring*KV_DIM;
      for (int b = 0; b < 16*34; ++b) group(b,HD,[&] {
        if (q8) ver16_qk_write_q8(narrow.data(),q,g,ref.k8.data(),ref.v8.data(),
                                   ref.ks.data(),ref.vs.data(),pt[s],&p.pos,qs);
        else if (tree) tree_ver16_qk_write(narrow.data(),q,g,k,v,freq,&p.pos,ring,qs);
        else ver16_qk_write(narrow.data(),q,g,k,v,freq,&p.pos,ring,qs);
      });
    }
    for (int b = 0; b < 32*34; ++b) group(b,HD,[&] {
      if (q8) batch2_qk_write_q8(full.data(),got.q.data(),got.g.data(),got.k8.data(),got.v8.data(),
                                 got.ks.data(),got.vs.data(),pt[0],pt[1],base,qs);
      else batch2_qk_write_slide(full.data(),got.q.data(),got.g.data(),got.k.data(),got.v.data(),
                                 got.k.data()+ring*KV_DIM,got.v.data()+ring*KV_DIM,freq,base,ring,qs);
    });
    auto exact = [](auto& a, auto& b) { CHECK(!std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0]))); };
    exact(ref.q,got.q); exact(ref.g,got.g); exact(ref.k,got.k); exact(ref.v,got.v);
    exact(ref.k8,got.k8); exact(ref.v8,got.v8); exact(ref.ks,got.ks); exact(ref.vs,got.vs);
  }
  std::puts("PASS paired Q/gate, sliding RoPE, fragmented Q8 K/V and scales vs two V16 writers, all four masks");
}
#else
// Compile the real private host bodies with the same no-HIP recorder used
// by the single-request suite. The only device data emulated here are copies.
#define REPLAY_BATCH2
#include "replay_dispatch.cpp"

namespace {
void batch_replay(const char* model, const char* delta) {
  GgufFile gguf;
  std::string error;
  CHECK(gguf.open(model, &error));
  auto patch = read_weight_delta(delta, model);
  Engine e;
  bind_model(e, gguf);
  e.weights_.embed.is_bf16 = true;
  e.weights_.embed.bf16 = reinterpret_cast<const uint16_t*>(gguf.require("token_embd.weight").data);
  std::vector<float> x(32*H), h(32*H), raw(32*H), host(2*33*H), q(32*Q_DIM), gate(32*Q_DIM),
                     logits(2*256*INTER), part(8*16*INTER), dyn(32*1664), features(32*5*H);
  std::vector<_Float16> zh(32*INTER), sliding(4ull*SLIDE_LAYERS*WINP*KV_DIM);
  e.d_x_ = x.data(); e.d_h_ = h.data(); e.d_eraw_ = raw.data(); e.d_qbuf_ = q.data();
  e.d_zh_ = zh.data(); e.d_gatebuf_ = gate.data(); e.d_part_ = part.data();
  e.d_m1_ = e.d_logits_batch_ = logits.data(); e.d_m2_ = logits.data()+256*INTER;
  e.d_obuf_ = e.d_downbuf_ = dyn.data();
  alignas(256) int positions[192]{};
  int picks[32]{}, tables[2][13]{};
  float values[32]{};
  e.d_pos_ = positions; e.d_pick_ids_ = positions+64; e.h_pick_ids_ = picks; e.d_pick_vals_ = values;
  PairInput in;
  for (int s : {0,1}) {
    e.h_eraw_[s] = host.data()+s*33*H;
    auto& slot = in.slots[s];
    slot.slide_k = sliding.data()+s*2*SLIDE_LAYERS*WINP*KV_DIM;
    slot.slide_v = slot.slide_k+SLIDE_LAYERS*WINP*KV_DIM;
    for (int f = 0; f < 13; ++f) slot.pages[f] = &tables[s][f];
    slot.binding_generation = 4+s;
    in.positions[s].pos = s ? 2303 : 249;
    for (int i = 0; i < 16; ++i) {
      in.ids[16*s+i] = 110*s+i;
      in.positions[s].depth[i] = i/2;
    }
  }
  BatchGpu gpu(e);
  for (bool patched : {false,true}) {
    if (patched) {
      e.delta_ = std::make_unique<Engine::DeviceDelta>();
      e.delta_->slots = patch.slots;
      e.delta_->data = patch.payload.data();
      e.delta_->residual = patch.residual;
    }
    for (bool taps : {false,true}) {
      e.d_draft_feats_ = taps ? features.data() : nullptr;
      int start = captures;
      for (int mask = 0; mask < 4; ++mask) {
        in.tree_mask = mask;
        trace.clear();
        gpu.submit_pair(in);
        const auto ref = trace;
        CHECK(captures == start+mask+1);
        CHECK(count("batch2_qk_write_slide") == 39 && count("batch2_qk_write_q8") == 13);
        CHECK(count("ggml_gemm_v32_full_") == 209 && count("ver32_ffn_gate_") == 52);
        CHECK(count("ver32_ffn_up_") == 52 && count("ver32_kv_q8_0") == 52);
        CHECK(count("ver16_merge_gate") == 104 && count("capture_feat") == 5*taps);
        CHECK(count("tree_attn_ver16_") == 52*std::popcount(unsigned(mask)));
        CHECK(trace[trace.size()-3].name == "ggml_gemm_v32_full_IQ4_XS");
        if (patched) check_slots(e,32);
        int li = -1, lane = 0, tap = 0;
        for (size_t i = 0; i < trace.size(); ++i) {
          auto& l = trace[i];
          if (l.name.starts_with("batch2_")) {
            ++li;
            CHECK(l.dst == positions);
            if (is_full_layer(li)) {
              CHECK(l.buffer == in.slots[0].pages[li/4] && l.side == in.slots[1].pages[li/4]);
            } else {
              int off = slide_layer_idx(li)*WINP*KV_DIM;
              CHECK(l.buffer == in.slots[0].slide_k+off && l.side == in.slots[1].slide_k+off);
              CHECK(l.weight == in.slots[0].slide_v+off && l.gains == in.slots[1].slide_v+off);
            }
          }
          if (l.name.find("_attn_ver16_") != std::string::npos) {
            int s = lane++%2;
            CHECK(l.name.starts_with("tree_") == bool(mask & (1<<s)));
            CHECK(l.buffer == q.data()+s*16*Q_DIM && l.side == positions+s*64);
            auto& slot = in.slots[s];
            if (is_full_layer(li)) CHECK(l.weight == slot.pages[li/4]);
            else CHECK(l.weight == slot.slide_k + slide_layer_idx(li)*WINP*KV_DIM &&
                       l.gains == slot.slide_v + slide_layer_idx(li)*WINP*KV_DIM);
            CHECK(trace[i+1].name == "ver16_merge_gate" && trace[i+1].dst == zh.data()+s*16*Q_DIM);
          }
          if (l.name == "capture_feat") CHECK(l.dst == features.data() && l.rows == tap++ && li == 1+12*l.rows);
        }
        CHECK(lane == 104);
        for (int s : {0,1}) {
          auto* desc = reinterpret_cast<VerifyPosition*>(positions+64*s);
          CHECK(desc->pos == in.positions[s].pos && desc->depth[15] == (mask&(1<<s) ? 7 : 15));
        }
        ++in.positions[1].pos;
        trace.clear(); gpu.submit_pair(in);
        CHECK(trace == ref && captures == start+mask+1 && positions[64] == in.positions[1].pos);
        e.cfg_.use_graphs = false;
        trace.clear(); gpu.submit_pair(in);
        CHECK(trace == ref);
        e.cfg_.use_graphs = true;
      }
      for (int mask = 0; mask < 4; ++mask) { in.tree_mask = mask; gpu.submit_pair(in); }
      CHECK(captures == start+4);
    }
  }
  // SVD only covers O/down. Add a residual gate in the final full layer
  // and check that it sees the packed input before either attention merge.
  e.delta_->residual = true;
  e.delta_->slots.back()[DELTA_ATTN_GATE] = {0,1};
  gpu.invalidate(98);
  trace.clear();
  gpu.submit_pair(in);
  auto gate_delta = std::find_if(trace.begin(),trace.end(),[&](const auto& l) {
    return l.name == "weight_delta" && l.dst == gate.data();
  });
  CHECK(gate_delta != trace.end() && gate_delta->layout == 2 && gate_delta->rows == Q_DIM);
  CHECK(gate_delta->buffer == zh.data() && gate_delta->k == H && gate_delta->grid == 32);
  CHECK(gate_delta[-1].name == "batch2_qk_write_q8" && gate_delta[1].name == "tree_attn_ver16_q8");
  int readback[32]{};
  for (int i = 0; i < 32; ++i) e.d_pick_ids_[i] = 219+i;
  gpu.read_picks(readback);
  for (int i = 0; i < 32; ++i) CHECK(readback[i] == 219+i);
  for (const auto& launch : trace)
    CHECK(launch.name == "weight_delta" || e.fn_cache_.contains(launch.name));
  int before = captures;
  ++in.slots[1].binding_generation;
  gpu.submit_pair(in);
  ++e.kv_.generation;
  gpu.submit_pair(in);
  gpu.invalidate(99);
  fail_capture = true;
  trace.clear(); gpu.submit_pair(in);
  CHECK(count("batch2_") == 52 && captures == before+2);
  fail_capture = false;
  gpu.submit_pair(in);
  CHECK(captures == before+3);
  for (int s : {0,1}) {
    gpu.commit_tree(in.slots[s], 249+s, s*16, 0x730, 3);
    auto& l = trace.back();
    CHECK(l.name == "tree_commit" && l.rows == 3 && l.rank == 0x30 && l.k == 249+s);
    CHECK(l.buffer == in.slots[s].slide_k && l.dst == &tables[s][12] && l.side == features.data()+s*16*5*H);
    topk::Batch top{};
    gpu.read_top128(s*16,top);
    CHECK(trace[trace.size()-2].buffer == logits.data()+s*16*VOCAB);
    std::vector<float> row(VOCAB);
    logits[(s*16+15)*VOCAB+5] = float(31+s);
    gpu.read_logits(s*16+15,row.data());
    CHECK(row[5] == float(31+s));
  }
  std::puts("PASS LL/TL/LT/TT eager and graph, bindings, generation, capture failure, taps, delta, commit and reads");

  e.draft_ = std::make_unique<DFlashDraft>();
  auto& d = *e.draft_;
  d.ready_ = true;
  d.fc_ = {DraftLinear::Q4_K, nullptr, nullptr, H, 5*H};
  std::vector<_Float16> work(256*5*H);
  std::vector<float> masks(16*H), dx(16*H), enc(16*H), norm(16*H);
  int pos[4]{}, staging[2]{};
  DFlashDraft::ProposalStaging proposal{};
  d.h_proposal_ = &proposal;
  d.d_half_ = work.data(); d.d_feats_ = features.data(); d.d_pos_ = pos;
  d.d_dx_ = dx.data(); d.d_denc_ = enc.data(); d.d_dencn_ = norm.data(); d.mask_rows_ = masks.data();
  d.h_pos_[0] = staging; d.h_pos_[1] = staging+1;
  _Float16 primary[10]{};
  float norms[5]{};
  for (int i = 0; i < 5; ++i) {
    d.kvK_[i] = primary+i;
    d.kvV_[i] = primary+5+i;
    auto& l = d.layers_[i];
    expected_kv.k_norm[i] = l.attn_k_norm = norms+i;
    l.attn_conv_proj = l.ffn_conv_proj = {DraftLinear::BF16,nullptr,nullptr,1664,H};
    l.o.K = Q_DIM; l.down.K = INTER;
    l.k = l.v = {DraftLinear::Q4_K,nullptr,nullptr,1024,H};
  }
  d.bind_primary(in.slots[0]);
  CHECK(!d.secondary_ && d.bind_secondary(in.slots[1]) && uploaded.size() == 47185920);
  int out[2][15]{};
  for (int s : {0,1}) {
    auto& slot = in.slots[s];
    for (int i = 0; i < 5; ++i) {
      expected_kv.ring[i] = slot.draft_k[i];
      expected_kv.ring[5+i] = slot.draft_v[i];
    }
    for (int first : {0,16}) for (int n = 1; n <= 16; ++n) {
      trace.clear();
      gpu.inject(slot,2303,n,first);
      CHECK(pos[0] == 2303 && count("draft_inject_finish") == (n > 1 ? 2 : 0));
      if (n > 1) CHECK(trace.front().buffer == features.data()+first*5*H && trace.size() == 9);
      auto ref = trace;
      before = captures;
      trace.clear(); gpu.inject(slot,255,n,first);
      CHECK(pos[0] == 255 && captures == before && trace == ref);
    }
    trace.clear(); gpu.propose(slot, s, 2303, out[s]);
    CHECK(count("draft_qkv16") == 5 && count("draft_head_iq4_xs") == 1);
    int i = 0;
    for (auto& l : trace) if (l.name == "draft_qkv_finish") {
      CHECK(l.weight == slot.draft_k[i] && l.gains == slot.draft_v[i]);
      ++i;
    }
  }
  before = captures;
  gpu.propose(in.slots[0], 0, 2000, out[0]);
  CHECK(captures == before);
  _putenv_s("TJ_DFLASH_PROPOSE_PAIR","0");
  trace.clear();
  CHECK(!gpu.propose_pair(in,out) && trace.empty());
  _putenv_s("TJ_DFLASH_PROPOSE_PAIR","1");
  auto bad = in;
  bad.slots[1].draft_k[4] = nullptr;
  CHECK(!gpu.propose_pair(bad,out) && trace.empty());
  for (int i = 0; i < 32; ++i) e.d_pick_ids_[i] = i;
  CHECK(gpu.propose_pair(in,out));
  CHECK(out[0][14] == 15 && out[1][0] == 17 && out[1][14] == 31);
  CHECK(count("draft_qkv32_pair") == 5 && count("draft_att_half") == 10 &&
        count("draft_head_iq4_xs_pair") == 1 && count("draft_out32_pair") == 10 &&
        count("draft_gate_up32_pair") == 5 && count("draft_bf16_conv_pair") == 10);
  int att = 0, conv = 0;
  for (auto& l : trace) {
    if (l.name == "draft_qkv_finish") {
      int s = att%2;
      CHECK(l.weight == in.slots[s].draft_k[att/2] && l.gains == in.slots[s].draft_v[att/2]);
      CHECK(l.side == pos+s && l.buffer == logits.data()+s*16*(8*Q_DIM+52*1024));
      ++att;
    }
    if (l.name == "draft_sum_conv_add") {
      int s = conv++%2;
      CHECK(l.buffer == part.data()+s*8*16*H && l.dst == x.data()+s*16*H && l.side == dyn.data()+s*16*1664);
    }
  }
  CHECK(att == 10 && conv == 20);
  for (const auto& launch : trace) CHECK(e.fn_cache_.contains(launch.name));
  auto ref = trace;
  trace.clear(); CHECK(gpu.propose_pair(in,out) && trace == ref && captures == before+1);
  ++in.slots[0].binding_generation;
  CHECK(gpu.propose_pair(in,out) && captures == before+2);
  e.cfg_.use_graphs = false;
  trace.clear(); CHECK(gpu.propose_pair(in,out) && trace == ref);
  gpu.invalidate(100);
  CHECK(d.kvK_[0] == primary && d.d_feats_ == features.data() && !e.graph_ver32_);
  std::puts("PASS slot-local grouped inject widths 1..16, proposal caches, paired draft, toggle and fallback");
}
} // namespace

int main(int argc, char** argv) {
  try {
    CHECK(argc >= 3);
    batch_replay(argv[1], argv[2]);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
#endif
