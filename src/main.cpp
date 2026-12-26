#include "engine.h"
#include "chat_template.h"
#include "json.h"
#include "quality_gate.h"
#include "server.h"
#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {
uint64_t fnv64_ids(const std::vector<int>& v) {
  uint64_t h = 14695981039346656037ull;
  for (int x : v) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(x));
    h *= 1099511628211ull;
  }
  return h;
}

std::vector<int> plain_ids(const rdna4::Tokenizer& tok, const std::string& user_msg) {
  rdna4::json::Value req = rdna4::json::Value::object();
  rdna4::json::Value msgs = rdna4::json::Value::array();
  rdna4::json::Value m = rdna4::json::Value::object();
  m.set("role", "user");
  m.set("content", user_msg);
  msgs.push_back(std::move(m));
  req.set("messages", std::move(msgs));
  return tok.encode(rdna4::render_plain(req), true);
}

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::atoi(item.c_str()));
  }
  return out;
}

void write_f32_file(const std::string& path, const float* data, size_t n) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "Cannot open output file: %s\n", path.c_str());
    std::exit(1);
  }
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(float)));
}
} // namespace

int main(int argc, char** argv) {
  rdna4::EngineConfig cfg;
  std::string exe_path = argv[0];
  size_t slash = exe_path.find_last_of("\\/");
  if (slash != std::string::npos) {
    cfg.hsaco_path = exe_path.substr(0, slash + 1) + "rdna4_kernels.hsaco";
  }

  std::string ids_str;
  std::string prompt_str;
  std::string tokenizer_path;
  std::string dump_logits_path;
  std::string needles_str = "16,80";
  int max_new = 0;
  bool bench_mode = false;
  bool bench_draft_mode = false;
  bool profile_mode = false;
  bool verify_spec_exact = false;
  bool serve_mode = false;
  std::string serve_host = "127.0.0.1";
  int serve_port = 8090;
  rdna4::SamplerParams serve_defaults;
  int bench_pos = 0;
  bool quality_gate = false;
  bool gate_no_basic = false;
  bool gate_no_tools = false;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (a == "--model-dir" || a == "--model") cfg.model_dir = next();
    else if (a == "--tokenizer") tokenizer_path = next();
    else if (a == "--hsaco") cfg.hsaco_path = next();
    else if (a == "--draft") cfg.draft_path = next();
    else if (a == "--no-spec") cfg.use_spec = false;
    else if (a == "--max-ctx") cfg.max_ctx = std::atoi(next());
    else if (a == "--init-kv") cfg.initial_kv_tokens = std::atoi(next());
    else if (a == "--fp32-scales") cfg.fp32_q4_scales = true;
    else if (a == "--no-graphs") cfg.use_graphs = false;
    else if (a == "--ids") ids_str = next();
    else if (a == "--prompt") prompt_str = next();
    else if (a == "--dump-logits") dump_logits_path = next();
    else if (a == "--max-new") max_new = std::atoi(next());
    else if (a == "--bench") bench_mode = true;
    else if (a == "--bench-draft") bench_draft_mode = true;
    else if (a == "--profile") profile_mode = true;
    else if (a == "--verify-spec-exact") verify_spec_exact = true;
    else if (a == "--bench-pos") bench_pos = std::atoi(next());
    else if (a == "--quality-gate") quality_gate = true;
    else if (a == "--needles") needles_str = next();
    else if (a == "--no-basic") gate_no_basic = true;
    else if (a == "--no-tools") gate_no_tools = true;
    else if (a == "--serve") serve_mode = true;
    else if (a == "--host") serve_host = next();
    else if (a == "--port") serve_port = std::atoi(next());
    else if (a == "--default-temp") serve_defaults.temp = std::atof(next());
    else if (a == "--default-top-p") serve_defaults.top_p = std::atof(next());
    else if (a == "--default-min-p") serve_defaults.min_p = std::atof(next());
    else if (a == "--default-top-k") serve_defaults.top_k = std::atoi(next());
    else if (a == "--default-rep-penalty") serve_defaults.penalty = std::atof(next());
    else if (a == "--help" || a == "-h") {
      std::printf("tj-rdna4-hip: native C++20 + HIP/gfx1201 inference engine for Muse-Glimmer-1.5-30B\n"
                  "Options:\n"
                  "  --model-dir PATH      (default %s)\n"
                  "  --hsaco PATH          (default rdna4_kernels.hsaco next to exe)\n"
                  "  --max-ctx N           (default %d)\n"
                  "  --init-kv N           (default 16384)\n"
                  "  --fp32-scales         (store ternary/q4 scales in FP32 instead of FP16)\n"
                  "  --ids id0,id1,...     (token IDs for forward/generate)\n"
                  "  --prompt TEXT         (plain chat user prompt using native C++ tokenizer/template)\n"
                  "  --dump-logits FILE    (write raw fp32 logits [202048] after prompt)\n"
                  "  --max-new N           (greedy generate N tokens)\n"
                  "  --quality-gate        (run math/code/tools/needle quality gates)\n"
                  "  --needles 16,80,160,256 (needle depths in K tokens; empty for none)\n"
                  "  --bench               (run raw prefill/decode bench)\n"
                  "  --bench-pos N         (advance KV to N before bench)\n",
                  cfg.model_dir.c_str(), cfg.max_ctx);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 1;
    }
  }

  rdna4::Tokenizer tok;
  std::string err;
  bool need_tok = quality_gate || !prompt_str.empty() || verify_spec_exact || serve_mode;
  if (need_tok) {
    double tt0 = rdna4::now_ms();
    std::string tpath = tokenizer_path;
    if (tpath.empty()) {
      bool is_gguf = cfg.model_dir.size() >= 5 &&
                     (cfg.model_dir.substr(cfg.model_dir.size() - 5) == ".gguf" ||
                      cfg.model_dir.substr(cfg.model_dir.size() - 5) == ".GGUF");
      if (is_gguf) {
        size_t sl = cfg.model_dir.find_last_of("\\/");
        std::string dir = (sl != std::string::npos) ? cfg.model_dir.substr(0, sl) : ".";
        std::string cand = dir + "\\tokenizer.json";
        std::ifstream fcheck(cand);
        tpath = fcheck.good() ? cand : std::string(R"(G:\models\Muse-Glimmer-1.5-30B-GGUF\tokenizer.json)");
      } else {
        tpath = cfg.model_dir + "\\tokenizer.json";
      }
    }
    if (!tok.load(tpath, &err)) {
      std::fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str());
      return 1;
    }
    std::printf("[TOK] loaded %s (%d vocab) in %.1f ms\n", tpath.c_str(), tok.vocab_size(), rdna4::now_ms() - tt0);
  }

  rdna4::Engine eng;
  if (!eng.init(cfg, &err)) {
    std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
    return 1;
  }

  int rc = 0;

  if (quality_gate) {
    std::vector<int> depths_k = parse_ints(needles_str);
    std::vector<int> depths;
    for (int dk : depths_k) if (dk > 0) depths.push_back(dk * 1024);
    auto qr = rdna4::run_quality_gate(eng, tok, depths, !gate_no_tools, !gate_no_basic);
    if (!qr.all_passed) rc = 2;
  }

  if (!prompt_str.empty()) {
    rdna4::json::Value req = rdna4::json::Value::object();
    rdna4::json::Value msgs = rdna4::json::Value::array();
    rdna4::json::Value m = rdna4::json::Value::object();
    m.set("role", "user");
    m.set("content", prompt_str);
    msgs.push_back(std::move(m));
    req.set("messages", std::move(msgs));
    std::string rendered = rdna4::render_plain(req);
    std::vector<int> ids = tok.encode(rendered, true);
    int n_gen = max_new > 0 ? max_new : 128;
    rdna4::Engine::GenStats st;
    std::vector<int> out = eng.generate_greedy(ids, n_gen, &st);
    std::printf("[GEN] prompt=%d gen=%d prefill=%.1fms (%.0f tok/s) decode=%.1fms (%.2f tok/s)\n",
                st.prompt_tokens, st.gen_tokens, st.prefill_ms, st.prefill_tps(), st.decode_ms, st.decode_tps());
    std::printf("OUT_TEXT:\n%s\n", tok.decode(out, true).c_str());
  }

  if (!ids_str.empty()) {
    std::vector<int> ids = parse_ints(ids_str);
    if (!dump_logits_path.empty()) {
      double t0 = rdna4::now_ms();
      int pos = 0, last_T = 1;
      for (int s = 0; s < (int)ids.size(); s += cfg.max_t) {
        int seg = std::min(cfg.max_t, (int)ids.size() - s);
        eng.forward_tokens(ids.data() + s, seg, pos);
        pos += seg;
        last_T = seg;
      }
      std::vector<float> logits(rdna4::VOCAB);
      eng.compute_logits_last(last_T, logits.data(), true);
      int top = 0;
      for (int i = 1; i < rdna4::VOCAB; i++) if (logits[i] > logits[top]) top = i;
      write_f32_file(dump_logits_path, logits.data(), rdna4::VOCAB);
      std::printf("[DUMP] prompt=%zu tokens, time=%.1fms, top=%d (%.4f), saved=%s\n",
                  ids.size(), rdna4::now_ms() - t0, top, logits[top], dump_logits_path.c_str());
    }
    if (max_new > 0) {
      rdna4::Engine::GenStats st;
      std::vector<int> out = eng.generate_greedy(ids, max_new, &st);
      std::printf("[GEN] prompt=%d gen=%d prefill=%.1fms (%.0f tok/s) decode=%.1fms (%.2f tok/s)\n",
                  st.prompt_tokens, st.gen_tokens, st.prefill_ms, st.prefill_tps(), st.decode_ms, st.decode_tps());
      std::printf("OUT_IDS:");
      for (size_t i = 0; i < out.size(); i++) std::printf("%s%d", i ? "," : "", out[i]);
      std::printf("\n");
    }
  }

  if (profile_mode) {
    eng.profile_at(bench_pos);
  }

  if (bench_draft_mode) {
    eng.bench_draft(bench_pos);
  }

  if (verify_spec_exact) {
    struct Case { const char* name; const char* prompt; int max_n; };
    static const Case CASES[] = {
      {"math",  "What is 2+2? Answer with just the number.", 32},
      {"math2", "A store has 17 boxes. Each box holds 12 apples. It sells 49 apples. How many apples remain? Show the answer number clearly.", 128},
      {"code",  "Write a complete Python implementation of merge_sort(arr) with docstrings, type hints, and a brief unit test.", 256},
      {"prose", "Explain clearly how paged KV caches prevent VRAM fragmentation during long-context LLM inference in three concise paragraphs.", 256},
      {"edit",  "Copy the following Python class verbatim, changing only timeout=30 to timeout=60:\n\nclass HttpClient:\n    def __init__(self, base_url: str, timeout: int = 30, retries: int = 3):\n        self.base_url = base_url.rstrip('/')\n        self.timeout = timeout\n        self.retries = retries\n\n    def build_url(self, path: str) -> str:\n        return f\"{self.base_url}/{path.lstrip('/')}\"\n\n    def headers(self) -> dict:\n        return {\"Accept\": \"application/json\", \"User-Agent\": \"rdna4-client/1.0\"}\n", 220},
    };
    int exact_all = 0, n_cases = 5;
    for (const auto& cs : CASES) {
      auto ids = plain_ids(tok, cs.prompt);
      eng.clear_prefix_ckpt(); eng.reset(); eng.set_use_spec(false);
      rdna4::GenRequest r0; r0.prompt_ids = ids; r0.max_new = cs.max_n; r0.external = false;
      auto o0 = eng.generate(r0);
      eng.clear_prefix_ckpt(); eng.reset(); eng.set_use_spec(true);
      rdna4::GenRequest r1; r1.prompt_ids = ids; r1.max_new = cs.max_n; r1.external = false;
      auto o1 = eng.generate(r1);
      uint64_t h0 = fnv64_ids(o0.out_ids), h1 = fnv64_ids(o1.out_ids);
      bool eq = (o0.out_ids == o1.out_ids);
      if (eq) exact_all++;
      double tps0 = o0.decode_ms > 0 ? std::max(0, (int)o0.out_ids.size() - 1) * 1000.0 / o0.decode_ms : 0.0;
      double tps1 = o1.decode_ms > 0 ? std::max(0, (int)o1.out_ids.size() - 1) * 1000.0 / o1.decode_ms : 0.0;
      std::printf("[SPEC-EXACT %-5s] match=%s | tok=%zu/%zu | fnv=%016llx/%016llx | acc=%d | plain=%.1f spec=%.1f tok/s (%.2fx)\n",
                  cs.name, eq ? "EXACT" : "DIFF ", o0.out_ids.size(), o1.out_ids.size(),
                  (unsigned long long)h0, (unsigned long long)h1, o1.spec_accepted,
                  tps0, tps1, tps0 > 0 ? tps1 / tps0 : 0.0);
      if (!eq) {
        size_t lim = std::min(o0.out_ids.size(), o1.out_ids.size());
        size_t d = 0; while (d < lim && o0.out_ids[d] == o1.out_ids[d]) d++;
        std::printf("  first diff @%zu: plain=%d (%s) vs spec=%d (%s)\n", d,
                    d < o0.out_ids.size() ? o0.out_ids[d] : -1,
                    d < o0.out_ids.size() ? tok.decode({o0.out_ids[d]}, false).c_str() : "",
                    d < o1.out_ids.size() ? o1.out_ids[d] : -1,
                    d < o1.out_ids.size() ? tok.decode({o1.out_ids[d]}, false).c_str() : "");
      }
      std::fflush(stdout);
    }
    eng.set_use_spec(cfg.use_spec);
    std::printf("[SPEC-EXACT SUMMARY] %d/%d EXACT MATCH\n", exact_all, n_cases);
    if (exact_all != n_cases) rc = 3;
  }

  if (serve_mode) {
    rdna4::ServerCallbacks cb;
    cb.model_id = "muse-glimmer-1.5-30b";
    cb.context_length = cfg.max_ctx;
    cb.max_output_tokens = 32768;
    cb.sampling_defaults = serve_defaults;
    cb.encode = [&](const std::string& text, bool add_bos) { return tok.encode(text, add_bos); };
    cb.decode = [&](const std::vector<int>& ids, bool skip_special) { return tok.decode(ids, skip_special); };
    cb.generate = [&](const rdna4::GenRequest& req) { return eng.generate(req); };
    rdna4::HttpServer srv(cb);
    std::printf("[SERVE] listening on http://%s:%d (model=%s, ctx=%d, draft=%s, spec=%s)\n",
                serve_host.c_str(), serve_port, cb.model_id.c_str(), cb.context_length,
                eng.has_draft() ? cfg.draft_path.c_str() : "none", cfg.use_spec ? "on" : "off");
    std::fflush(stdout);
    if (!srv.serve(serve_host, serve_port, &err)) {
      std::fprintf(stderr, "Server error: %s\n", err.c_str());
      rc = 1;
    }
  }

  if (bench_mode) {
    eng.kv().ensure_tokens(bench_pos + 512);
    if (cfg.use_graphs) eng.ensure_graphs();
    std::vector<int> dummy(cfg.max_t, 954);
    int pos = 0;
    while (pos < bench_pos) {
      int seg = std::min(cfg.max_t, bench_pos - pos);
      eng.forward_tokens(dummy.data(), seg, pos);
      pos += seg;
    }
    CK_HIP(hipStreamSynchronize(eng.stream()));
    rdna4::print_mem_stats("bench-at-pos");
    // Prefill T=256 (graphed)
    eng.forward_tokens(dummy.data(), 256, pos);
    CK_HIP(hipStreamSynchronize(eng.stream()));
    double t0 = rdna4::now_ms();
    int npre = 5;
    for (int i = 0; i < npre; i++) eng.forward_tokens(dummy.data(), 256, pos);
    CK_HIP(hipStreamSynchronize(eng.stream()));
    double pre_ms = (rdna4::now_ms() - t0) / npre;
    // Verify T=16 (graphed, lossless FP16-WMMA)
    int picks[16];
    eng.verify16(dummy.data(), pos, picks);
    t0 = rdna4::now_ms();
    int nver = 8;
    for (int i = 0; i < nver; i++) eng.verify16(dummy.data(), pos, picks);
    double ver_ms = (rdna4::now_ms() - t0) / nver;
    // Decode T=1 (graphed)
    eng.decode1(954, pos);
    t0 = rdna4::now_ms();
    int ndec = 10;
    for (int i = 0; i < ndec; i++) eng.decode1(954, pos);
    double dec_ms = (rdna4::now_ms() - t0) / ndec;
    std::printf("[BENCH pos=%6d] prefill256=%.2fms (%.0f tok/s) | verify16=%.2fms | decode1=%.2fms (%.2f tok/s)\n",
                pos, pre_ms, 256000.0 / pre_ms, ver_ms, dec_ms, 1000.0 / dec_ms);
  }

  eng.shutdown();
  return rc;
}
