#include "quality_gate.h"
#include "chat_template.h"
#include "json.h"
#include "sampler.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace rdna4 {

namespace {

std::vector<int> build_plain_prompt(const Tokenizer& tok, const std::string& user_msg) {
  json::Value req = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value m = json::Value::object();
  m.set("role", "user");
  m.set("content", user_msg);
  msgs.push_back(std::move(m));
  req.set("messages", std::move(msgs));
  // These single-round gates score the answer from generate_greedy.
  std::string rendered = render_plain(req).append(kUserRoute);
  return tok.encode(rendered, true);
}

std::string gen_text(Engine& eng, const Tokenizer& tok, const std::vector<int>& prompt, int max_new,
                     Engine::GenStats* st_out = nullptr) {
  eng.reset();
  Engine::GenStats st{};
  std::vector<int> out = eng.generate_greedy(prompt, max_new, &st);
  if (st_out) *st_out = st;
  return tok.decode(out, true);
}

bool contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

bool test_needle(Engine& eng, const Tokenizer& tok, int target_tokens, double frac, const std::string& passkey) {
  std::string header = "Below is a chronological archive of unique sensor log entries. One entry contains a secret verification code for station ALPHA-9.\n\n";
  std::string needle = "LOG_ENTRY[SPECIAL]: CRITICAL RECORD — The exact secret verification code for station ALPHA-9 is " +
                       passkey + ". Store this code.\n";
  std::string question = "\nEnd of archive.\nQuestion: What is the exact secret verification code for station ALPHA-9? Reply with only the code itself.";

  auto make_line = [](int idx) {
    static const char* SITES[] = {"NorthDock", "EastPier", "WestGate", "SouthBay", "Beacon4", "Silo7", "Cove11", "Ridge3"};
    static const char* STATS[] = {"nominal", "steady", "rising", "calm", "clear", "checked", "logged", "verified"};
    char buf[160];
    std::snprintf(buf, sizeof(buf), "Entry %05d | site=%s | temp=%.1fC | wind=%dkts | tide=%.2fm | status=%s\n",
                  idx, SITES[idx & 7], 8.0 + (idx * 7 % 210) * 0.1, 3 + (idx * 13 % 28),
                  0.4 + (idx * 19 % 340) * 0.01, STATS[(idx * 3) & 7]);
    return std::string(buf);
  };

  std::string sample = make_line(123);
  int line_toks = std::max(1, (int)tok.encode(sample, false).size());
  int overhead = (int)tok.encode(header + needle + question, false).size() + 64;
  int n_lines = std::max(10, (target_tokens - overhead) / line_toks);
  int split_at = std::clamp((int)(n_lines * frac), 1, n_lines - 1);

  std::string doc;
  doc.reserve((size_t)target_tokens * 6);
  doc += header;
  for (int i = 0; i < split_at; i++) doc += make_line(i);
  doc += needle;
  for (int i = split_at; i < n_lines; i++) doc += make_line(i);
  doc += question;

  std::vector<int> prompt = build_plain_prompt(tok, doc);
  Engine::GenStats st{};
  std::string ans = gen_text(eng, tok, prompt, 48, &st);
  // Trim newlines for log readability
  std::string ans_log = ans;
  for (char& ch : ans_log) if (ch == '\n' || ch == '\r') ch = ' ';
  bool ok = contains(ans, passkey);
  std::printf("[GATE NEEDLE %dK @%.0f%%] %s | prompt=%d tok | prefill=%.0f tok/s | dec=%.1f tok/s | exp=%s | got=\"%s\"\n",
              target_tokens / 1024, frac * 100.0, ok ? "PASS" : "FAIL",
              st.prompt_tokens, st.prefill_tps(), st.decode_tps(), passkey.c_str(), ans_log.c_str());
  print_mem_stats("after-needle");
  std::fflush(stdout);
  return ok;
}

bool test_tools_flow(Engine& eng, const Tokenizer& tok) {
  json::Value tools = json::Value::array();
  auto make_tool = [](const char* name, const char* desc, const char* prop, const char* pdesc) {
    json::Value t = json::Value::object();
    t.set("type", "function");
    json::Value fn = json::Value::object();
    fn.set("name", name);
    fn.set("description", desc);
    json::Value params = json::Value::object();
    params.set("type", "object");
    json::Value props = json::Value::object();
    json::Value pr = json::Value::object();
    pr.set("type", "string");
    pr.set("description", pdesc);
    props.set(prop, std::move(pr));
    params.set("properties", std::move(props));
    json::Value req = json::Value::array();
    req.push_back(prop);
    params.set("required", std::move(req));
    fn.set("parameters", std::move(params));
    t.set("function", std::move(fn));
    return t;
  };
  tools.push_back(make_tool("read", "Read a file by absolute path.", "path", "Absolute path"));
  tools.push_back(make_tool("bash", "Execute a shell command.", "command", "Command"));

  json::Value msgs = json::Value::array();
  json::Value sys = json::Value::object();
  sys.set("role", "system");
  sys.set("content", "You are an expert coding assistant. Use tools when needed.");
  msgs.push_back(std::move(sys));
  json::Value usr = json::Value::object();
  usr.set("role", "user");
  usr.set("content", "Use the read tool to open G:\\dev\\notes.txt and report what it says.");
  msgs.push_back(std::move(usr));

  json::Value req = json::Value::object();
  req.set("messages", msgs);
  req.set("tools", tools);

  std::string prompt_str = render_tools(req);
  std::vector<int> ids = tok.encode(prompt_str, true);
  std::vector<std::string> names = {"user", "read", "bash", "commentary", "self"};
  std::vector<std::vector<int>> routes;
  for (const auto& n : names) {
    auto r = tok.encode(" to=" + n + "<|message|>", false);
    if (r.size() > 1) r.erase(r.begin()); // match muse_tools.py [1:]
    routes.push_back(std::move(r));
  }

  eng.reset();
  std::vector<int> cur_ids = ids;
  bool tool_ok = false;
  for (int round = 0; round < 5; round++) {
    Engine::GenStats st{};
    std::vector<int> out = eng.generate_greedy(cur_ids, 256, &st);
    std::string text = tok.decode(out, false);
    auto [rcp, body] = split_recipient(text);
    std::printf("[GATE TOOL round=%d] rcp=%s len=%zu prefill=%.0f tok/s dec=%.1f tok/s\n",
                round, rcp.c_str(), out.size(), st.prefill_tps(), st.decode_tps());
    if (rcp == "self" || rcp == "commentary") {
      auto cont = tok.encode("<|start|>assistant to", false);
      cur_ids.insert(cur_ids.end(), out.begin(), out.end());
      cur_ids.insert(cur_ids.end(), cont.begin(), cont.end());
      continue;
    }
    if (rcp == "read") {
      try {
        json::Value call = parse_tool_call(rcp, body, tools);
        std::string args = call.get("function") ? call.get("function")->get_str("arguments") : "";
        std::printf("[GATE TOOL parse OK] %s\n", args.c_str());
        tool_ok = contains(args, "notes.txt");
      } catch (const std::exception& ex) {
        std::printf("[GATE TOOL parse FAIL] %s | body=%s\n", ex.what(), body.c_str());
      }
      break;
    }
    std::printf("[GATE TOOL unexpected rcp=%s] body=%.120s\n", rcp.c_str(), body.c_str());
    break;
  }
  std::printf("[GATE TOOL] %s\n", tool_ok ? "PASS" : "FAIL");
  std::fflush(stdout);
  return tool_ok;
}

} // namespace

QualityGateResult run_quality_gate(Engine& eng,
                                   const Tokenizer& tok,
                                   const std::vector<int>& needle_depths,
                                   bool run_tools,
                                   bool run_basic) {
  QualityGateResult res{};
  auto record = [&](bool ok) {
    res.total++;
    if (ok) res.passed++;
  };

  if (run_basic) {
    // 1. Basic arithmetic
    {
      auto p = build_plain_prompt(tok, "What is 2+2? Answer with just the number.");
      std::string a = gen_text(eng, tok, p, 32);
      bool ok = contains(a, "4");
      std::printf("[GATE MATH 2+2] %s | got=\"%s\"\n", ok ? "PASS" : "FAIL", a.c_str());
      record(ok);
    }
    // 2. Multi-step arithmetic
    {
      auto p = build_plain_prompt(tok, "A store has 17 boxes. Each box holds 12 apples. It sells 49 apples. How many apples remain? Show the answer number clearly.");
      std::string a = gen_text(eng, tok, p, 128);
      bool ok = contains(a, "155"); // 17*12 - 49 = 204 - 49 = 155
      std::printf("[GATE MATH multi-step] %s | exp=155 | got=\"%.140s\"\n", ok ? "PASS" : "FAIL", a.c_str());
      record(ok);
    }
    // 3. Python merge sort sanity
    {
      auto p = build_plain_prompt(tok, "Write a concise Python function merge_sort(arr).");
      Engine::GenStats st{};
      std::string a = gen_text(eng, tok, p, 220, &st);
      bool ok = contains(a, "def merge_sort") && contains(a, "return");
      std::printf("[GATE CODE] %s | dec=%.1f tok/s | len=%zu chars\n", ok ? "PASS" : "FAIL", st.decode_tps(), a.size());
      record(ok);
    }
  }

  if (run_tools) {
    record(test_tools_flow(eng, tok));
  }

  static const char* PASSKEYS[] = {
    "KESTREL-7419", "ORBITAL-3826", "COBALT-9154", "QUARTZ-5281",
    "FJORD-6637", "BASALT-2094", "TITAN-8472", "CYPRESS-1963"
  };
  int ki = 0;
  for (int depth : needle_depths) {
    record(test_needle(eng, tok, depth, 0.50, PASSKEYS[ki++ % 8]));
  }

  res.all_passed = (res.passed == res.total);
  std::printf("[QUALITY GATE SUMMARY] %d/%d PASSED (%s)\n",
              res.passed, res.total, res.all_passed ? "ALL PASS" : "FAILURES PRESENT");
  std::fflush(stdout);
  return res;
}

} // namespace rdna4
