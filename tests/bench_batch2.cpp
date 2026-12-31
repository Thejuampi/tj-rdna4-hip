// Same bindings and asymmetric real prefixes as the bitwise gate.
#define BATCH2_BENCH
#include "check_batch2.cpp"

int main(int argc, char** argv) {
  try {
    Fixture f(argc,argv);
    if (!f.e.has_draft()) throw std::invalid_argument("benchmark requires DFlash");
    int ids[2][15], picks[32];
    for (int p : {256, 2063, f.long_pos}) {
      if (!p) continue;
      f.prefix(p,p == 256 ? 249 : 2303,2);
      auto& in = f.input;
      auto measure = [&](auto body) {
        body();
        f.sync();
        double t = now_ms();
        for (int i = 0; i < f.repeats; ++i) body();
        f.sync();
        return (now_ms()-t)/f.repeats;
      };
      auto verify = [&] {
        f.gpu.submit_pair(in);
        f.gpu.read_picks(picks);
      };
      for (int mask = 0; mask < 4; ++mask) {
        in.tree_mask = mask;
        for (int s : {0,1}) in.positions[s] = topology(in.positions[s].pos,mask & (1<<s));
        std::printf("pos=%d/%d mask=%d verify_ms=%.4f\n",p,in.positions[1].pos,mask,measure(verify));
      }
      in.tree_mask = 0;
      for (auto& pos : in.positions) pos = linear_position(pos.pos);
      for (int pair : {0,1,1,0}) {
        _putenv_s("TJ_DFLASH_PROPOSE_PAIR",pair ? "1" : "0");
        auto propose = [&] {
          if (pair) f.paired(ids); else f.sequential(ids);
          for (int s : {0,1}) std::copy_n(ids[s],15,in.ids.data()+s*16+1);
        };
        double draft_ms = measure(propose);
        double cycle_ms = measure([&] {
          propose();
          verify();
          for (int s : {0,1}) f.gpu.inject(in.slots[s],in.positions[s].pos, s ? 7 : 12,s*16);
        });
        std::printf("pos=%d/%d graphs=%d pair=%d repeats=%d draft_ms=%.4f cycle_ms=%.4f "
                    "fixed_12plus7_rows_per_s=%.2f\n",p,in.positions[1].pos,f.graphs,pair,f.repeats,
                    draft_ms,cycle_ms,19000.0/cycle_ms);
        std::fflush(stdout);
      }
    }
    return 0;
  } catch (const std::exception& ex) { std::fprintf(stderr,"FAIL %s\n",ex.what()); return 1; }
}
