// Standalone CPU replay. Link only suffix_draft.cpp, tokenizer.cpp and
// chat_template.cpp. No inference runtime, kernel module or model weights.
#include "chat_template.h"
#include "suffix_draft.h"
#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Single-threaded test-only allocation meter. Include transient C++ heap
// requests while indexing, including tokenizer scratch, in the high water mark.
namespace meter {
struct alignas(std::max_align_t) Header { size_t size; };
size_t live = 0, peak = 0, calls = 0;
}
void* operator new(size_t n) {
  if (n > SIZE_MAX - sizeof(meter::Header)) throw std::bad_alloc();
  auto* h = static_cast<meter::Header*>(std::malloc(n + sizeof(meter::Header)));
  if (!h) throw std::bad_alloc();
  h->size = n + sizeof(*h);
  meter::live += h->size;
  ++meter::calls;
  meter::peak = std::max(meter::peak, meter::live);
  return h + 1;
}
void operator delete(void* p) noexcept {
  if (!p) return;
  auto* h = static_cast<meter::Header*>(p) - 1;
  meter::live -= h->size;
  std::free(h);
}
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void* operator new[](size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }

namespace {
using namespace rdna4;
using IDs = std::vector<int>;
constexpr size_t MiB = 1024 * 1024;
#define REQUIRE(expr) do { if (!(expr)) throw std::runtime_error( \
  "line " + std::to_string(__LINE__) + " failed: " #expr); } while (false)

uint64_t fingerprint(const IDs& ids) {
  uint64_t h = 14695981039346656037ull;
  for (int x : ids) h = (h ^ uint32_t(x)) * 1099511628211ull;
  return h;
}

IDs plain(const Tokenizer& tok, const std::string& user) {
  auto req = json::Value::object(), msg = json::Value::object(), messages = json::Value::array();
  msg.set("role", "user");
  msg.set("content", user);
  messages.push_back(std::move(msg));
  req.set("messages", std::move(messages));
  return tok.encode(render_plain(req), true);
}

// Same latest 4-gram and cyclic filling as the removed no-DFlash path.
// Searching backwards gives the table's last exact occurrence without hashing.
DraftProposal legacy(const IDs& history) {
  const int n = static_cast<int>(history.size()); // includes the pending anchor
  for (int i = n - 5; i >= 0; --i) {
    if (!std::equal(history.end() - 4, history.end(), history.begin() + i)) continue;
    DraftProposal p;
    p.route = DraftRoute::Suffix;
    p.size = 15;
    const int span = n - (i + 4);
    for (int j = 0; j < 15; ++j) p.ids[j] = history[i + 4 + j % span];
    return p;
  }
  return {};
}

struct Stats {
  int singles = 0, rounds = 0, accepted = 0, misses = 0;
  DraftRoute first = DraftRoute::None;
};

// A fixed target trace supplies picks only for reached prefixes. Poison
// all rows after a mismatch. The drafter sees just prompt + emitted IDs.
Stats replay(const Tokenizer& tok, const IDs& prompt, const IDs& target, int max_new, bool old) {
  REQUIRE(!target.empty() && int(target.size()) <= max_new);
  SuffixDraft index;
  SpeculationGate gate(static_cast<int>(prompt.size()));
  if (!old) index.reset(prompt, max_new, &tok);
  Stats stats;
  IDs output, history = prompt;
  auto emit = [&](int id) {
    REQUIRE(output.size() < target.size() && target[output.size()] == id);
    output.push_back(id);
    history.push_back(id);
    if (!old) index.append(id);
    return id != 200008 && id != 200007 && id != tok.eos_id() && int(output.size()) < max_new;
  };
  bool more = emit(target.front()); // target prefill
  while (more) {
    const int rem = max_new - static_cast<int>(output.size());
    DraftProposal p = old ? legacy(history) : index.propose();
    const auto route = old ? p.route : gate.choose(p, false, rem);
    if (output.size() == 1) stats.first = route;
    if (rem < 2 || route == DraftRoute::None) {
      REQUIRE(output.size() < target.size());
      more = emit(target[output.size()]);
      ++stats.singles;
      if (!old) gate.observe_decode(prompt.size() < 16384 ? 21.16 : prompt.size() < 100000 ? 22.54 : 23.25);
      continue;
    }
    REQUIRE(p.size > 0 && p.size <= kMaxDraft);
    const int width = old ? 16 : gate.width(p, rem);
    p.size = std::min(p.size, width - 1);
    int picks[32];
    std::fill_n(picks, 32, -123456);
    for (int j = 0; j <= p.size && output.size() + j < target.size(); ++j) {
      picks[j] = target[output.size() + j];
      if (j == p.size || picks[j] != p.ids[j]) break;
    }
    const int n = commit_verified(p, picks, [&](int id) { return more = emit(id); });
    ++stats.rounds;
    stats.accepted += n - 1;
    stats.misses += n == 1;
    if (!old) gate.observe_verify(p, n, width == 32 ? 28.5 : prompt.size() < 16384 ? 22.95 : prompt.size() < 100000 ? 26.26 : 28.23);
  }
  REQUIRE(output == target);
  REQUIRE(1 + stats.singles + stats.rounds + stats.accepted == int(target.size()));
  return stats;
}

std::pair<Stats, Stats> compare(const char* name, const Tokenizer& tok, const IDs& prompt,
                                const IDs& target, int max_new) {
  auto old = replay(tok, prompt, target, max_new, true);
  auto now = replay(tok, prompt, target, max_new, false);
  std::printf("%-18s prompt=%zu out=%zu fnv=%016llx  singles/verify/accepted %d/%d/%d -> %d/%d/%d  zero-accept=%d exact\n",
              name, prompt.size(), target.size(), (unsigned long long)fingerprint(target),
              old.singles, old.rounds, old.accepted, now.singles, now.rounds, now.accepted, now.misses);
  return {old, now};
}

// src/main.cpp --verify-spec-exact, including its final newline.
const std::string native_edit = R"(Copy the following Python class verbatim, changing only timeout=30 to timeout=60:

class HttpClient:
    def __init__(self, base_url: str, timeout: int = 30, retries: int = 3):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.retries = retries

    def build_url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def headers(self) -> dict:
        return {"Accept": "application/json", "User-Agent": "rdna4-client/1.0"}
)";

void edits(const Tokenizer& tok) {
  auto expected = native_edit.substr(native_edit.find("class HttpClient:"));
  expected.pop_back();
  expected.replace(expected.find("30"), 2, "60");
  const IDs target = tok.encode(expected + "<|eot|>");
  REQUIRE(target.size() == 112 && fingerprint(target) == 0xa8b881367a95e19aull);
  auto [a,b] = compare("native edit", tok, plain(tok, native_edit), target, 220);
  REQUIRE(a.singles == 8 && a.rounds == 8 && a.accepted == 95);
  REQUIRE(b.first == DraftRoute::Edit && !b.singles && b.rounds == 4 && b.accepted == 107);

  auto check = [&](const char* name, std::string instruction, std::string source, std::string answer) {
    auto p = plain(tok, instruction + ":\n\n" + source);
    auto out = tok.encode(answer + "<|eot|>");
    auto s = compare(name, tok, p, out, 160).second;
    REQUIRE(s.first == DraftRoute::Edit && !s.singles && !s.misses);
  };
  check("literal replace", "Replace all 'blue' with 'green'",
        "The blue door opened onto a narrow blue staircase in the hall.",
        "The green door opened onto a narrow green staircase in the hall.");
  check("patch", "Patch retries=4 -> retries=9",
        "def start(timeout: int = 4, retries: int = 4):\n    return run(timeout, retries)",
        "def start(timeout: int = 4, retries: int = 9):\n    return run(timeout, retries)");
  check("unified hunk", "Apply the following patch",
        "def get():\n    count = 3\n    return count\n\n--- a/demo.py\n+++ b/demo.py\n"
        "@@ -1,3 +1,3 @@\n def get():\n-    count = 3\n+    count = 17\n     return count",
        "def get():\n    count = 17\n    return count");
  check("fenced edit", "Please replace `café` with `té` in the following text",
        "```text\nUna taza de café cerca de la ventana.\n```", "Una taza de té cerca de la ventana.");
  check("verbatim copy", "Copy the following sentence verbatim",
        "A hummingbird flew sideways through the rain.", "A hummingbird flew sideways through the rain.");
  const auto wrong = tok.encode("class HttpClient:\n    pass  # A deliberately different answer.<|eot|>");
  auto miss = compare("rejected edit", tok, plain(tok, native_edit), wrong, 64).second;
  REQUIRE(miss.first == DraftRoute::Edit && miss.accepted < int(wrong.size()) - 2);
  for (auto instruction : {"Replace 'x' with 'y':\n\nThe x and x both stay.", "Patch a -> b:\n\nNothing here.",
                           "Replace 'x' with 'y':\n\n", "Apply patch:\n\na\n@@ -1 +1 @@\n-q\n+r"}) {
    SuffixDraft index;
    index.reset(plain(tok, instruction), 64, &tok);
    index.append(tok.encode("The").front());
    REQUIRE(index.propose().route != DraftRoute::Edit);
  }
}

void rename_replay(const Tokenizer& tok) {
  // An unexpected timeout change precedes the requested renames. SAM
  // alone sees the old function name at each call site in the prompt.
  std::string source = "timeout=30\n\ndef refresh(cache):\n";
  std::string target = "timeout=60\n\ndef refresh(cache):\n";
  for (int i = 0; i < 20; ++i) {
    const auto dest = "    cache[" + std::to_string(i) + "] = ";
    const auto args = "(client, path_" + std::to_string(i) + ", timeout)\n";
    source += dest + "fetch" + args;
    target += dest + "load" + args;
  }
  target.pop_back();
  const auto prompt = plain(tok, "Replace all 'fetch' with 'load':\n\n" + source);
  const auto ids = tok.encode(target + "<|eot|>");
  const auto s = replay(tok, prompt, ids, int(ids.size()), false);
  std::printf("rename replay: %zu IDs, fnv=%016llx, %d singles, %d verifies, %d accepted, exact\n",
              ids.size(), (unsigned long long)fingerprint(ids), s.singles, s.rounds, s.accepted);
  REQUIRE(s.first == DraftRoute::Edit && s.accepted > int(ids.size()) * 9 / 10);
}

void realignment(const Tokenizer& tok) {
  // Use a verbatim request so the grammar cannot pre-apply any of these edits.
  std::string text = "timeout=30, retries=4, backoff=2\n";
  for (int n = 100; n < 200; ++n) text += " " + std::to_string(n);
  const auto source = tok.encode(text);
  const auto prompt = plain(tok, "Copy verbatim:\n" + text);
  const auto before = tok.encode("timeout=30"), after = tok.encode("timeout=60");
  REQUIRE(source.size() > 160);
  REQUIRE(before.size() == after.size() && before.back() != after.back());
  REQUIRE(std::equal(before.begin(), before.end(), source.begin()));
  REQUIRE(std::equal(before.begin(), before.end()-1, after.begin()));
  SuffixDraft index;
  index.reset(prompt, 512, &tok);
  IDs output;
  output.reserve(512);
  size_t pos = 0;
  auto append = [&](int id) {
    output.push_back(id);
    index.append(id);
  };
  auto copy_to = [&](size_t end) {
    while (pos < end) append(source[pos++]);
  };
  auto check_tail = [&] {
    const auto p = index.propose();
    REQUIRE(p.route == DraftRoute::Edit && p.size == std::min(kMaxDraft, int(source.size()-pos)));
    REQUIRE(p.has_more == (source.size()-pos >= 16));
    REQUIRE(std::equal(p.ids.begin(), p.ids.begin()+p.size, source.begin()+pos));
  };
  auto change = [&](int removed, std::initializer_list<int> added) {
    check_tail();
    pos += removed;
    for (int id : added) {
      append(id);
      REQUIRE(index.propose().route != DraftRoute::Edit);
    }
    copy_to(pos + 2);
    REQUIRE(index.propose().route != DraftRoute::Edit);
    copy_to(pos + 1);
    check_tail();
  };
  const auto allocations = meter::calls;
  copy_to(before.size()-1);
  change(1, {after.back()});
  copy_to(24);
  change(0, {7001,7002,7003,7004}); // no source consumed
  copy_to(40);
  change(8, {});                    // mismatch starts the anchor
  copy_to(60);
  change(1, {7005,7006,7007});
  copy_to(80);
  change(61, {});                   // anchor ends at the last position in the window
  copy_to(source.size()-16);
  check_tail();
  copy_to(source.size()-15);
  check_tail();
  copy_to(source.size());
  REQUIRE(index.propose().route != DraftRoute::Edit);
  REQUIRE(meter::calls == allocations);
  output.push_back(200008);
  const auto stats = replay(tok, prompt, output, int(output.size()), false);
  REQUIRE(stats.first == DraftRoute::Edit && stats.accepted > int(output.size()) / 2);

  // No jump beyond the source window or late resurrection after 64 new IDs.
  for (bool expire : {false,true}) {
    index.reset(prompt, 128, &tok);
    for (int i = 0; i < 24; ++i) index.append(source[i]);
    if (expire) for (int i = 0; i < 64; ++i) {
      index.append(8000+i);
      REQUIRE(index.propose().route != DraftRoute::Edit);
    }
    const int at = expire ? 24 : 24 + 62;
    for (int i = at; i < at + 8; ++i) {
      index.append(source[i]);
      REQUIRE(index.propose().route != DraftRoute::Edit);
    }
    REQUIRE(index.propose().route == DraftRoute::Suffix);
  }
  // Repeated three-token anchors cannot choose between two different tails.
  const std::string line = "begin old one two three red one two three blue end";
  const auto repeated = tok.encode(line);
  index.reset(plain(tok, "Copy verbatim:\n" + line), 32, &tok);
  REQUIRE(repeated.size() == 11);
  index.append(repeated[0]);
  for (int i = 6; i <= 8; ++i) index.append(repeated[i]);
  REQUIRE(index.propose().route != DraftRoute::Edit);
  index.append(repeated[9]);
  REQUIRE(index.propose().route == DraftRoute::Edit && index.propose().ids[0] == repeated[10]);
  std::puts("edit: replacement, insertion, deletion, repeated edits, ambiguity and expiry OK");
}

// Native src/quality_gate.cpp sensor archive. The synthetic performance run
// below trims some late filler for a precise 142 * 1024 input length.
IDs archive(const Tokenizer& tok, int count) {
  const std::string header = "Below is a chronological archive of unique sensor log entries. One entry contains a secret verification code for station ALPHA-9.\n\n";
  const std::string needle = "LOG_ENTRY[SPECIAL]: CRITICAL RECORD — The exact secret verification code for station ALPHA-9 is ORBITAL-3826. Store this code.\n";
  const std::string question = "\nEnd of archive.\nQuestion: What is the exact secret verification code for station ALPHA-9? Reply with only the code itself.";
  auto line = [](int i) {
    static const char* sites[] = {"NorthDock","EastPier","WestGate","SouthBay","Beacon4","Silo7","Cove11","Ridge3"};
    static const char* states[] = {"nominal","steady","rising","calm","clear","checked","logged","verified"};
    char buf[160];
    std::snprintf(buf, sizeof(buf), "Entry %05d | site=%s | temp=%.1fC | wind=%dkts | tide=%.2fm | status=%s\n",
                  i, sites[i & 7], 8.0 + (i*7 % 210)*0.1, 3 + (i*13 % 28),
                  0.4 + (i*19 % 340)*0.01, states[(i*3) & 7]);
    return std::string(buf);
  };
  const int overhead = int(tok.encode(header + needle + question).size()) + 64;
  const int lines = (count - overhead) / int(tok.encode(line(123)).size());
  std::string doc = header;
  for (int i = 0; i < lines; ++i) {
    if (i == lines/2) doc += needle;
    doc += line(i);
  }
  return plain(tok, doc + question);
}

void retrieval(const Tokenizer& tok, const IDs& prompt, const char* name) {
  const auto spaced = tok.encode(" ORBITAL-3826");
  const auto target = tok.encode("ORBITAL-3826<|eot|>");
  REQUIRE(spaced.front() == 8233 && target.front() == 1325 && target.size() == 7);
  REQUIRE(std::search(prompt.begin(), prompt.end(), spaced.begin(), spaced.end()) != prompt.end());
  auto [a,b] = compare(name, tok, prompt, target, 48);
  REQUIRE(a.singles == 4 && a.rounds == 1);
  REQUIRE(b.first == DraftRoute::Bytes && b.singles == 0 && b.rounds == 1 && b.accepted == 5);
}

void byte_boundaries(const Tokenizer& tok) {
  SuffixDraft index;
  const auto answer = tok.encode("ORBITAL-3826");
  const auto source = plain(tok, "The IDs are ORBITAL-3826 and ORANGE-7540. Which was first?");
  index.reset(source, 32, &tok);
  index.append(answer[0]);
  REQUIRE(index.propose().route != DraftRoute::Bytes); // ambiguous OR
  index.append(answer[1]);
  auto p = index.propose();
  REQUIRE(p.route == DraftRoute::Bytes && p.size == 4);
  REQUIRE(std::equal(answer.begin()+2, answer.end(), p.ids.begin()));
  index.reset(plain(tok, "The code is 'ORBITAL-3826'. Reply only with the code."), 48, &tok);
  // Split the first output piece into two valid subpieces with the same bytes.
  index.append(tok.encode("O").front());
  index.append(tok.encode("R").front());
  auto split = index.propose();
  REQUIRE(split.route == DraftRoute::Bytes && split.size == 5);
  REQUIRE(std::equal(answer.begin()+1, answer.end(), split.ids.begin()));
  for (const std::string id : {"KESTREL-7419", "QUARTZ-5281", "COBALT-9154", "AZ_9Spindle-841"}) {
    const auto ids = tok.encode(id);
    index.reset(plain(tok, "Find the label [" + id + "] and give it back."), 64, &tok);
    index.append(ids.front());
    p = index.propose();
    REQUIRE(p.route == DraftRoute::Bytes && p.size == int(ids.size())-1 && !p.has_more);
    REQUIRE(std::equal(ids.begin()+1, ids.end(), p.ids.begin()));
  }
  const std::string label = "ORB-123-456-789-012-345-678-901-234-567-890-123-456-789-012-345-678-901-234";
  const auto ids = tok.encode(label);
  REQUIRE(ids.size() > 32);
  index.reset(plain(tok, "Find the label [" + label + "]."), 64, &tok);
  index.append(ids[0]);
  p = index.propose();
  REQUIRE(p.route == DraftRoute::Bytes && p.size == 31 && p.has_more);
  REQUIRE(std::equal(p.ids.begin(), p.ids.end(), ids.begin()+1));
  std::puts("bytes: ambiguity, noncanonical split, alternate identifiers and punctuation OK");
}

void prose(const Tokenizer& tok) {
  const auto prompt = plain(tok, "Write a literary scene in which a night ferry loses power. Use original details and a quiet ending.");
  const auto target = tok.encode(R"(Halfway across the sound, the floor stopped trembling. Alma noticed it first in her teeth. The man asleep beside the vending machine went on nodding for several seconds, as if his neck had memorized the beat of the engines.

Outside, a dark ribbon of exhaust broke loose from the funnel and moved east without them. A child lifted the corner of the blind. Through the glass Alma could see the windows of a farmhouse on the island, four small squares of butter melting down the wet pane.

Someone in the cafeteria dropped a tray. In the sudden hush that followed she heard a voice at the far end of the lounge counting slowly in French. It took her a moment to work out that a woman was teaching her daughter how long to hold a note on a tiny green harmonica.

The steward came through with a flashlight held against his shirt. He said there was time to finish their coffee. Nobody asked how much time that meant. He left the door to the upper deck ajar, and a salt wind slipped into the room, turning the pages of a magazine abandoned on the bench.

Alma carried her paper cup up the iron stairs. The deck was slick with mist. Where the wake had been there was now a smooth lane in the water, wide enough for a truck, leading back toward the country she had decided to leave. She watched until a breeze drew fine gray lines across it.

Below her, the girl tried again. This time the thin, unsteady sound lasted all the way to ten.<|eot|>)");
  auto s = compare("creative prose", tok, prompt, target, 512).second;
  SuffixDraft index;
  index.reset(prompt, 512, &tok);
  int triggers = 0, false_starts = 0;
  for (size_t i = 0; i + 1 < target.size(); ++i) {
    index.append(target[i]);
    auto p = index.propose();
    triggers += p.size != 0;
    false_starts += p.size && p.ids[0] != target[i + 1];
  }
  std::printf("prose: %d candidate starts, %d wrong first IDs / %zu prefixes (%.3f%%), %d declined-at-row-0 verifies\n",
              triggers, false_starts, target.size()-1, 100.0 * false_starts / (target.size()-1), s.misses);
  REQUIRE(false_starts * 100 < int(target.size()-1) * 2);
}

void commit_boundaries() {
  int cases = 0;
  for (int width = 1; width <= kMaxDraft; ++width) {
    DraftProposal p;
    p.size = width;
    for (int j = 0; j < width; ++j) p.ids[j] = 7 + j;
    for (int mismatch = 0; mismatch <= width; ++mismatch) {
      for (int stop = 1; stop <= 32; ++stop) {
        int picks[32] = {}; // zeros deliberately match all padding
        for (int i = 0; i < mismatch; ++i) picks[i] = p.ids[i];
        int emitted = 0;
        const int count = commit_verified(p, picks, [&](int id) {
          REQUIRE(emitted <= mismatch && id == picks[emitted]);
          return ++emitted < stop;
        });
        REQUIRE(count == emitted && count == std::min(stop, mismatch + 1));
        ++cases;
      }
    }
  }
  std::printf("verify prefixes: %d width/mismatch/cancellation combinations exact, no padding emitted\n", cases);
}

void automaton() {
  SuffixDraft sam;
  sam.reset({}, 0);
  sam.append(1);
  REQUIRE(!sam.propose().size && !sam.longest_match());
  sam.reset({}, 1);
  sam.append(0);
  REQUIRE(!sam.propose().size);
  sam.reset(IDs{3,4,5,3,4}, 1);
  sam.append(5);
  auto p = sam.propose();
  REQUIRE(p.match == 3 && p.size == 3 && p.ids[0] == 3 && p.ids[2] == 5);
  sam.reset(IDs{1,2,3,7,8,1,2,3,7,9,1,2,3,6,0,1,2}, 1);
  sam.append(3);
  p = sam.propose();
  REQUIRE(p.support == 2 && p.total == 3 && p.ids[0] == 7 && p.ids[1] == 9);
  IDs long_copy(96);
  for (int i = 0; i < 96; ++i) long_copy[i] = i;
  sam.reset(long_copy, 128);
  for (int i = 0; i < 73; ++i) sam.append(i);
  p = sam.propose();
  REQUIRE(p.match == 73 && p.size == 31 && p.ids[0] == 73 && p.ids[22] == 95 && p.ids[30] == 7);
  REQUIRE(p.has_more);
  for (int n : {15,16,30,31,32}) {
    sam.reset(std::span<const int>(long_copy).first(n), 3);
    for (int i = 0; i < 3; ++i) sam.append(i);
    p = sam.propose();
    REQUIRE(p.size == std::min(n, 31) && p.has_more == (n >= 16));
  }

  std::mt19937 rng(0x2051);
  int tested = 0;
  for (int alphabet : {2, 3, 5, 11, 101}) {
    for (int run = 0; run < 6; ++run) {
      IDs hist(140);
      for (int& id : hist) id = int(rng() % alphabet);
      sam.reset(hist, 240);
      for (int i = 0; i < 240; ++i) {
        hist.push_back(int(rng() % alphabet));
        sam.append(hist.back());
        int len = 0;
        const auto end = hist.end() - 1;
        while (len + 1 < int(hist.size()) &&
               std::search(hist.begin(), end, hist.end() - len - 1, hist.end()) != end) ++len;
        REQUIRE(sam.longest_match() == len);
        p = sam.propose();
        if (len >= 3) {
          REQUIRE(p.match == len && p.size && p.size <= kMaxDraft);
          IDs observed(hist.end() - len, hist.end());
          observed.insert(observed.end(), p.ids.begin(), p.ids.begin() + p.size);
          REQUIRE(std::search(hist.begin(), hist.end(), observed.begin(), observed.end()) != hist.end());
        } else REQUIRE(!p.size);
        ++tested;
      }
    }
  }
  std::printf("SAM: %d incremental longest matches vs brute force, contiguous paths, frequency/recency and non-cyclic tails OK\n", tested);
}

void rewind(const Tokenizer& tok) {
  // Compare the production reuse decision with actual physical slot
  // contents, including shorter writes after a partially accepted verify.
  {
    constexpr int capacity = 2304;
    IDs ring(capacity, -1);
    RingWrites writes;
    auto write = [&](int pos, int count) {
      for (int i = pos; i < pos + count; ++i) ring[i % capacity] = i;
      writes.record(pos + count);
    };
    write(0, capacity);
    REQUIRE(writes.retains(1, 2048, capacity));
    write(capacity, 16);
    write(capacity + 1, 1);
    for (int pos = capacity + 2; pos > 0; --pos) {
      bool retained = true;
      for (int i = std::max(0, pos - 2048); i < pos; ++i)
        if (ring[i % capacity] != i) { retained = false; break; }
      REQUIRE(writes.retains(pos, 2048, capacity) == retained);
    }
  }
  std::mt19937 rng(407);
  IDs prompt(192), output(3328);
  for (int& id : prompt) id = int(rng() % 31);
  for (int& id : output) id = int(rng() % 7);
  SuffixDraft index;
  for (int pos : {255,256,2047,2048,2303,2304,2941}) {
    const int keep = pos - int(prompt.size());
    index.reset(prompt, int(output.size()), &tok);
    for (int id : output) index.append(id);
    // Same reset + retained target replay as cycle rollback in Engine.
    index.reset(prompt, int(output.size()), &tok);
    for (int i = 0; i < keep; ++i) index.append(output[i]);
    IDs clean = prompt;
    clean.insert(clean.end(), output.begin(), output.begin() + keep);
    SuffixDraft ref;
    ref.reset(clean, 64, &tok);
    for (int i = 0; i < 64; ++i) {
      const int id = i == 0 ? 4011 : output[i];
      ref.append(id);
      index.append(id);
      REQUIRE(index.longest_match() == ref.longest_match());
      auto a = index.propose(), b = ref.propose();
      REQUIRE(a.ids == b.ids && a.size == b.size && a.route == b.route);
    }
  }
  index.reset(plain(tok, native_edit), 220, &tok);
  index.append(tok.encode("class").front());
  REQUIRE(index.propose().route == DraftRoute::Edit);
  index.reset(plain(tok, "Describe a river."), 220, &tok);
  index.append(tok.encode("class").front());
  REQUIRE(index.propose().route != DraftRoute::Edit);
  std::puts("rollback: cold/reused prompt, changed branches, page and ring boundaries, deep rewind OK");
}

void extensions(const Tokenizer& tok) {
  IDs source(64);
  for (int i = 0; i < 64; ++i) source[i] = 1000 + i;
  SuffixDraft sam;
  sam.reset(source, 128);
  sam.append(999);
  DraftProposal neural;
  neural.route = DraftRoute::DFlash;
  neural.size = 15;
  std::copy_n(source.begin(), 15, neural.ids.begin());
  const auto before = sam.propose();
  const auto allocations = meter::calls;
  auto extended = neural;
  sam.extend_dflash(extended);
  REQUIRE(extended.size == 31 && extended.match == 15);
  REQUIRE(std::equal(extended.ids.begin(), extended.ids.end(), source.begin()));
  REQUIRE(sam.longest_match() == 0 && sam.propose().ids == before.ids && meter::calls == allocations);
  auto partial = neural;
  partial.ids[6] = 9000;
  sam.extend_dflash(partial);
  REQUIRE(partial.match == 8 && partial.size == 31 && partial.ids[15] == source[15]);
  auto weak = neural;
  weak.ids[7] = 9000;
  sam.extend_dflash(weak);
  REQUIRE(weak.size == 15);
  IDs ambiguous = source;
  ambiguous.insert(ambiguous.end(), source.begin(), source.begin() + 15);
  ambiguous.push_back(9999);
  sam.reset(ambiguous, 128);
  sam.append(999);
  auto disputed = neural;
  sam.extend_dflash(disputed);
  REQUIRE(disputed.size == 15);
  sam.reset(std::span<const int>(source).first(18), 128);
  sam.append(source[18]);
  auto short_tail = neural;
  sam.extend_dflash(short_tail);
  REQUIRE(short_tail.size == 19 && short_tail.ids[18] == source[18]);

  std::string body = "start";
  for (int i = 100; i < 150; ++i) body += " " + std::to_string(i);
  const IDs edit = tok.encode(body);
  sam.reset(plain(tok, "Copy verbatim:\n" + body), 128, &tok);
  sam.append(edit.front());
  const auto live = sam.propose();
  REQUIRE(live.route == DraftRoute::Edit && live.size == 31);
  const auto hypothetical = sam.continuation_after(std::span(edit).subspan(1, 12), 3);
  REQUIRE(hypothetical.size == 3 && hypothetical.ids[0] == edit[13]);
  REQUIRE(sam.propose().ids == live.ids && sam.propose().route == DraftRoute::Edit);
  std::copy_n(edit.begin() + 1, 15, neural.ids.begin());
  neural.ids[0] = 9999; // rejoin the edit cursor after this substitution
  sam.extend_dflash(neural);
  REQUIRE(neural.size == 31 && neural.match == 14 && neural.ids[0] == 9999);
  REQUIRE(std::equal(neural.ids.begin() + 15, neural.ids.end(), edit.begin() + 16));
  REQUIRE(sam.propose().ids == live.ids);
  sam.append(edit[1]);
  REQUIRE(sam.propose().ids[0] == edit[2]);
  std::puts("DFlash extensions: exact, partial, weak, ambiguous, short and edit resync OK");
}

void hypothetical_paths() {
  SuffixDraft sam;
  REQUIRE(!sam.continuation_after({}, 1).size);
  IDs source(64);
  for (int i = 0; i < 64; ++i) source[i] = 100+i;
  sam.reset(source, 128);
  for (int i = 0; i < 6; ++i) sam.append(source[i]);
  SuffixDraft control = sam;
  const auto path = std::span(source).subspan(6);
  const auto allocations = meter::calls;
  for (int i = 0; i < 100; ++i) {
    REQUIRE(!sam.continuation_after(path.first(1), 1).size);
    REQUIRE(!sam.continuation_after(path.first(2), -1).size);
    REQUIRE(!sam.continuation_after(path.first(2), 0).size);
    auto p = sam.continuation_after(path.first(2), 99);
    REQUIRE(p.match == 8 && p.support == 1 && p.total == 1 && p.has_more);
    REQUIRE(p.size == kMaxDraft && std::equal(p.ids.begin(), p.ids.end(), source.begin()+8));
    REQUIRE(sam.continuation_after(path.first(2), 1).size == 1);
    const int miss[] = {106, 107, 999};
    REQUIRE(!sam.continuation_after(miss, 1).size);
    const int rejoin[] = {999, 121,122,123,124,125,126,127,128};
    p = sam.continuation_after(rejoin, 2);
    REQUIRE(p.match == 8 && p.size == 2 && p.ids[0] == 129 && p.ids[1] == 130);
    REQUIRE(!sam.continuation_after(std::span(rejoin).subspan(2), 1).size);
  }
  REQUIRE(meter::calls == allocations);
  for (int i = 6; i < 64; ++i) {
    REQUIRE(sam.longest_match() == control.longest_match());
    auto a = sam.propose(), b = control.propose();
    REQUIRE(a.ids == b.ids && a.size == b.size && a.support == b.support && a.total == b.total);
    if (i == 8) REQUIRE(sam.continuation_after({}, 1).ids[0] == 108);
    sam.append(source[i]);
    control.append(source[i]);
  }
  sam.reset(IDs{1,2,3,4,5,6,7,8,9,0,1,2,3,4,5,6,7,8,9,10}, 1);
  sam.append(11);
  const IDs fork{1,2,3,4,5,6,7,8,9};
  auto p = sam.continuation_after(std::span(fork).first(8), 31);
  REQUIRE(p.size == 1 && p.support == 2 && p.total == 2 && p.ids[0] == 9);
  REQUIRE(!sam.continuation_after(fork, 1).size);
  const int terminal[] = {1,2,3,4,5,6,7,8,9,10,11};
  REQUIRE(!sam.continuation_after(terminal, 1).size);
  sam.append(12);
  REQUIRE(!sam.continuation_after(std::span(fork).first(8), 1).size);
  std::puts("SAM hypothetical paths: history, rejoin, support, limits, forks and state preservation OK");
}

void neural_acceptance() {
  DraftProposal neural;
  neural.route = DraftRoute::DFlash;
  neural.size = 15;
  // Each round ends with one miss. Nine pairs have 22 hits in 40 trials.
  constexpr int hits[] = {0,2,0,3,0,2,0,4,0,2,0,2,0,3,0,2,0,2};
  auto probes = [&](int rounds, auto next_hits) {
    SpeculationGate gate(80*1024);
    int count = 0;
    for (int i=0; i<rounds; ++i) {
      if (gate.choose({}, true, 16) == DraftRoute::DFlash) {
        const int accepted = next_hits(i);
        gate.observe_verify(neural, 1 + accepted, 26.26, 5.19);
        ++count;
      } else gate.observe_decode(22.54);
    }
    return count;
  };
  const int enabled = probes(180, [&](int i) { return hits[i % std::size(hits)]; });
  const int trials = probes(128, [](int) { return 0; });
  REQUIRE(enabled * 100 >= 95 * 180);
  REQUIRE(trials > 1 && trials < 32);
  // Independent token trials also exercise natural clusters of misses.
  std::mt19937 rng(407);
  const int varied = probes(10000, [&](int) {
    int n = 0;
    while (n < neural.size && rng() % 100 < 55) ++n;
    return n;
  });
  REQUIRE(varied >= 9500);
  std::printf("80K DFlash: %d/180 alternating, %d/10000 independent at 55%%, %d/128 zero-accept probes\n",
              enabled, varied, trials);
}

void economics() {
  SpeculationGate gate(0);
  DraftProposal neural;
  neural.route = DraftRoute::DFlash;
  neural.size = 15;
  auto check_priors = [&](int k, double decode, double verify, double propose) {
    SpeculationGate fresh(k * 1024);
    REQUIRE(std::abs(fresh.expected_tps({}, 2) - 1000 / decode) < 1e-9);
    REQUIRE(std::abs(fresh.expected_tps(neural, 2, true) - 1680 / verify) < 1e-9);
    REQUIRE(std::abs(fresh.expected_tps(neural, 2) - 1680 / (verify + propose)) < 1e-9);
  };
  check_priors(40, 21.85, 24.605, 4.835);
  check_priors(142, 23.25, 28.23, 5.21);

  // Pair policies by output position. Each verification consumes a geometric
  // run of hits (at most 15), then one correction or bonus token.
  int failures = 0;
  auto sweep = [&](int context, double decode, double verify, double propose) {
    check_priors(context / 1024, decode, verify, propose);
    std::mt19937 rng(407);
    std::uniform_int_distribution<int> percent(0, 99);
    constexpr int tokens = 4000;
    for (int p : {0, 20, 45, 55, 70, 90}) {
      std::array<bool, tokens> hit;
      for (auto& h : hit) h = percent(rng) < p;
      auto committed = [&](int pos) {
        int n = 1;
        while (n <= neural.size && pos + n < tokens && hit[pos + n - 1]) ++n;
        return n;
      };

      double dflash_ms = 0;
      for (int pos = 0; pos < tokens; pos += committed(pos))
        dflash_ms += verify + propose;

      SpeculationGate adaptive(context);
      double gate_ms = 0;
      for (int pos = 0; pos < tokens;) {
        if (adaptive.choose({}, true, tokens - pos) == DraftRoute::DFlash) {
          const int n = committed(pos);
          adaptive.observe_verify(neural, n, verify, propose);
          gate_ms += verify + propose;
          pos += n;
        } else {
          adaptive.observe_decode(decode);
          gate_ms += decode;
          ++pos;
        }
      }
      const double raw_tps = 1000.0 / decode;
      const double dflash_tps = 1000.0 * tokens / dflash_ms;
      const double best_fixed_tps = std::max(raw_tps, dflash_tps);
      const double gate_tps = 1000.0 * tokens / gate_ms;
      std::printf("%dK p=%.2f tok/s: raw=%.6f dflash=%.6f gate=%.6f gate/best=%.6f\n",
                  context / 1024, p / 100.0, raw_tps, dflash_tps, gate_tps, gate_tps / best_fixed_tps);
      if (!(gate_tps >= 0.93 * best_fixed_tps)) {
        std::fprintf(stderr, "%dK p=%.2f below 93%% of best fixed policy\n", context / 1024, p / 100.0);
        ++failures;
      }
    }
  };
  sweep(0, 21.16, 22.95, 4.48);
  sweep(81920, 22.54, 26.26, 5.19);
  REQUIRE(failures == 0);

  DraftProposal weak;
  weak.route = DraftRoute::Suffix;
  weak.size = 1;
  weak.match = 3;
  weak.support = 1;
  weak.total = 4;
  REQUIRE(gate.choose(weak, false, 2) == DraftRoute::Suffix);
  REQUIRE(gate.choose(weak, true, 2) == DraftRoute::DFlash);
  REQUIRE(SpeculationGate(80*1024).choose(weak, false, 2) == DraftRoute::None);
  REQUIRE(gate.choose({}, true, 16) == DraftRoute::DFlash);
  REQUIRE(gate.expected_tps(neural, 16, true) > gate.expected_tps(neural, 16));
  for (int context : {0, 81920, 145408}) {
    SpeculationGate prices(context);
    DraftProposal copy;
    copy.route = DraftRoute::Edit;
    for (int n = 1; n <= 31; ++n) {
      copy.size = n;
      for (int rem = 1; rem <= 35; ++rem) {
        auto narrow = copy;
        narrow.size = std::min(n, 15);
        const bool win = prices.expected_tps(copy, rem, true, 32) >
                         prices.expected_tps(narrow, rem, true, 16);
        REQUIRE(prices.width(copy, rem) == (win ? 32 : 16));
      }
    }
    REQUIRE(prices.width(copy, 32) == 32 && prices.width(copy, 17) == 16);
    auto hybrid = neural;
    hybrid.size = 31;
    REQUIRE(prices.width(hybrid, 32) == 16);
    hybrid.match = 15;
    REQUIRE(prices.width(hybrid, 32) == 32);
    const auto narrow_ms = prices.expected_tps(neural, 16, true);
    for (int i = 0; i < 12; ++i) prices.observe_verify(copy, 32, 80);
    REQUIRE(prices.width(copy, 32) == 16);
    REQUIRE(prices.expected_tps(neural, 16, true) == narrow_ms);
    for (int i = 0; i < 12; ++i) prices.observe_verify(copy, 32, 25);
    REQUIRE(prices.width(copy, 32) == 32);
    prices.observe_verify(copy, 1, 25);
    REQUIRE(prices.width(copy, 32) == 16);
  }
  int trials = 0;
  for (int i = 0; i < 128; ++i) {
    if (gate.choose({}, true, 16) == DraftRoute::DFlash) {
      gate.observe_verify(neural, 1, 22.95, 4.48);
      ++trials;
    } else gate.observe_decode(21.16);
  }
  REQUIRE(trials > 1 && trials < 32);
  DraftProposal strong;
  strong.route = DraftRoute::Suffix;
  strong.size = 15;
  strong.match = 24;
  strong.support = strong.total = 1;
  REQUIRE(gate.choose(strong, true, 32) == DraftRoute::Suffix);
  REQUIRE(gate.choose(strong, true, 1) == DraftRoute::None);
  for (int i = 0; i < 64; ++i) gate.observe_decode(21.16);
  REQUIRE(gate.choose({}, true, 16) == DraftRoute::DFlash);
  for (int i = 0; i < 8; ++i) gate.observe_verify(neural, 12, 22.95, 4.48);
  REQUIRE(gate.expected_tps(neural, 16) > 120);
  SpeculationGate expensive(145408);
  for (int i = 0; i < 25; ++i) expensive.observe_verify(neural, 3, 60, 40);
  REQUIRE(expensive.choose({}, true, 16) == DraftRoute::None);
  std::printf("gate: %d/128 simulated zero-accept DFlash probes (legacy 32), recovery and strong-SAM bypass OK\n", trials);
}

void measure(const char* name, const IDs& input, int extra, const Tokenizer* tok, int runs) {
  std::vector<double> times;
  size_t peak = 0, capacity = 0;
  for (int rep = 0; rep < runs; ++rep) {
    SuffixDraft index;
    const size_t before = meter::peak = meter::live;
    const auto t = std::chrono::steady_clock::now();
    index.reset(input, extra, tok);
    const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - t).count();
    for (int i = 0; i < extra; ++i) index.append(50 + (i % 7));
    peak = std::max(peak, meter::peak - before + sizeof(index));
    capacity = std::max(capacity, index.reserved_bytes());
    REQUIRE(peak < 40 * MiB && index.peak_index_bytes() < 40 * MiB);
    index.append(0); // exhausted allocation, decline safely
    REQUIRE(!index.propose().size && !index.longest_match());
    times.push_back(ms);
  }
  const double first = times.front();
  std::sort(times.begin(), times.end());
  std::printf("%-18s N=%zu +%d runs=%d first=%.3f median=%.3f p90=%.3f ms  reserved=%.3f MiB  peak=%.3f MiB\n",
              name, input.size(), extra, runs, first, times[runs/2], times[(runs*9-1)/10],
              double(capacity)/MiB, double(peak)/MiB);
#ifndef R9_SANITIZER
  if (input.size() == 142 * 1024) REQUIRE(times[runs/2] < 30);
#endif
}

void benchmarks(const Tokenizer& tok, IDs logs) {
  constexpr int n = 142 * 1024;
  const size_t cut = logs.size() - 128;
  if (logs.size() > n) logs.erase(logs.begin() + cut - (logs.size() - n), logs.begin() + cut);
  else logs.insert(logs.begin() + cut, n - logs.size(), 100);
  REQUIRE(logs.size() == n);
  auto proposals = [&](const char* name, const IDs& prompt, const IDs& prefix,
                       const Tokenizer* tokenizer, DraftRoute route) {
    SuffixDraft index;
    index.reset(prompt, 256, tokenizer);
    for (int id : prefix) index.append(id);
    const auto first = index.propose();
    REQUIRE(first.route == route && first.size);
    constexpr int runs = 4096;
    int64_t sum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) sum += index.propose().ids[0];
    const double us = std::chrono::duration<double,std::micro>(
        std::chrono::steady_clock::now() - start).count() / runs;
    REQUIRE(sum == int64_t(runs) * first.ids[0]);
    std::printf("%-18s %d proposals, mean %.3f us\n", name, runs, us);
  };
  proposals("edit", plain(tok, native_edit), tok.encode("class"), &tok, DraftRoute::Edit);
  proposals("142K SAM", logs, IDs(logs.begin(), logs.begin()+32), nullptr, DraftRoute::Suffix);
  proposals("142K bytes", logs, tok.encode("OR"), &tok, DraftRoute::Bytes);
  measure("142K SAM", logs, 1024, nullptr, 11);
  measure("142K SAM + bytes", logs, 1024, &tok, 11);
  std::mt19937 rng(4719);
  IDs stress(SuffixDraft::max_tokens);
  for (int& id : stress) id = int(rng() & 1);
  measure("142K binary", IDs(stress.begin(), stress.begin()+n), 1024, nullptr, 11);
  measure("295K binary", IDs(stress.begin(), stress.begin()+294912), 0, &tok, 2);
  measure("295K generation", IDs(stress.begin(), stress.begin()+262144), 32768, &tok, 2);
  measure("capacity binary", stress, 0, &tok, 2);
  for (int& id : stress) id = int(rng() % 200000);
  measure("capacity random", stress, 0, &tok, 2);
  std::fill(stress.begin(), stress.end(), 11);
  measure("capacity same", stress, 0, &tok, 2);
  stress.push_back(100);
  SuffixDraft oversized;
  oversized.reset(stress, 1, &tok);
  oversized.append(10);
  REQUIRE(!oversized.propose().size);
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: test_suffix_draft.exe path/to/tokenizer.json");
    rdna4::Tokenizer tok;
    std::string error;
    if (!tok.load(argv[1], &error)) throw std::runtime_error(error);
    std::printf("CPU only, vocab=%d\n", tok.vocab_size());
    commit_boundaries();
    automaton();
    hypothetical_paths();
    rewind(tok);
    neural_acceptance();
    economics();
    extensions(tok);
    edits(tok);
    rename_replay(tok);
    realignment(tok);
    byte_boundaries(tok);
    retrieval(tok, archive(tok, 80*1024), "80K ORBITAL");
    auto logs = archive(tok, 142*1024);
    retrieval(tok, logs, "142K ORBITAL");
    prose(tok);
    benchmarks(tok, std::move(logs));
    std::puts("PASS: CPU-only suffix drafting and fixed-trace replay");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
