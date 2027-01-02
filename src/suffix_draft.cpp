#include "suffix_draft.h"
#include "sampler.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace rdna4 {

CrossSessionCorpus* CrossSessionCorpus::global() {
  static const bool enabled = [] {
#ifdef _WIN32
    char mode[8]{};
    size_t len = 0;
    if (!getenv_s(&len, mode, sizeof mode, "TJ_CROSS_SESSION_SAM") && len)
      return std::string_view(mode) == "1";
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    return GlobalMemoryStatusEx(&mem) && mem.ullTotalPhys >= (16ull << 30);
#else
    const char* mode = std::getenv("TJ_CROSS_SESSION_SAM");
    return mode && std::string_view(mode) == "1";
#endif
  }();
  if (!enabled) return nullptr;
  static CrossSessionCorpus corpus;
  return &corpus;
}

namespace {
constexpr size_t corpus_slots = 2 * CrossSessionCorpus::capacity;
size_t corpus_slot(std::span<const int> key) {
  uint32_t h = 2166136261u;
  for (int id : key) h = (h ^ uint32_t(id)) * 16777619u;
  return (h ^ (h >> 16)) & (corpus_slots - 1);
}
} // namespace

void CrossSessionCorpus::append(std::span<const int> tokens) {
  if (tokens.size() <= gram) return;
  if (tokens.size() > capacity) tokens = tokens.last(capacity);
  std::lock_guard lock(mutex_);
  // 1 MiB of IDs and 4 MiB of absolute continuation offsets. A collision
  // evicts an older hint. Stale offsets cannot alias after a ring wrap.
  if (positions_.empty()) {
    ring_.resize(capacity);
    positions_.resize(corpus_slots);
  }
  auto put = [&](int id) { ring_[end_++ & (capacity - 1)] = id; };
  put(-1);
  size_t run = 0;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const int id = tokens[i];
    if (id < 0 || id >= VOCAB || is_stop_token(id)) {
      put(-1);
      run = 0;
      continue;
    }
    if (run >= gram) positions_[corpus_slot(tokens.subspan(i-gram, gram))] = end_;
    put(id);
    ++run;
  }
}

// ChatResult owns the final visible bytes, including any rewind corrections.
// The HTTP worker cannot borrow a tokenizer from the scheduler's model lease.
// Bound the queue and encode on the next owner-thread lookup outside the lock.
void CrossSessionCorpus::enqueue(std::string_view completed) {
  constexpr size_t budget = 64 * 1024;
  if (completed.size() <= gram) return;
  if (completed.size() > budget) completed.remove_prefix(completed.size() - budget);
  std::lock_guard lock(mutex_);
  if (pending_bytes_ + completed.size() > budget || pending_.size() >= 32) {
    pending_.clear();
    pending_bytes_ = 0;
  }
  pending_.emplace_back(completed);
  pending_bytes_ += completed.size();
}

DraftProposal CrossSessionCorpus::lookup(std::span<const int> tail, const Tokenizer* tokenizer) {
  if (tail.size() < gram) return {};
  const auto key = tail.last(gram);
  std::unique_lock lock(mutex_);
  if (tokenizer && !pending_.empty()) {
    std::vector<std::string> replies;
    replies.swap(pending_);
    pending_bytes_ = 0;
    lock.unlock();
    for (const auto& reply : replies) append(tokenizer->encode(reply));
    lock.lock();
  }
  if (positions_.empty()) return {};
  const uint64_t at = positions_[corpus_slot(key)];
  if (at < gram || end_ - at > capacity - gram) return {};
  auto read = [&](uint64_t pos) { return ring_[pos & (capacity - 1)]; };
  for (size_t i = 0; i < gram; ++i) if (read(at-gram+i) != key[i]) return {};
  DraftProposal out;
  for (uint64_t i = at; i < end_ && out.size < kMaxDraft; ++i) {
    const int id = read(i);
    if (id < 0) break;
    out.ids[out.size++] = id;
  }
  if (!out.size) return {};
  out.route = DraftRoute::Suffix;
  out.match = int(gram);
  out.support = out.total = 1;
  out.has_more = out.size > 15;
  return out;
}

void SuffixDraft::seed_recent(std::span<const int> prompt) {
  const auto tail = prompt.last(std::min(prompt.size(), recent_.size()));
  std::copy(tail.begin(), tail.end(), recent_.end() - tail.size());
}

size_t SuffixDraft::slot(int from, int token) const {
  // Multiplicative range reduction lets us use exactly four slots per
  // position (<= 75% load). Compare both keys, never just a fingerprint.
  uint32_t key = uint32_t(from) * 0x9e3779b1u ^ uint32_t(token) * 0x85ebca77u;
  key = (key ^ (key >> 16)) * 0x7feb352du;
  size_t i = (uint64_t(key) * slots_.size()) >> 32;
  while (slots_[i] >= 0) {
    const Edge& edge = edges_[slots_[i]];
    if (edge.from == from && edge.token == token) break;
    if (++i == slots_.size()) i = 0;
  }
  return i;
}

// Most states have one edge. Hash only the branching states where a
// linear scan would otherwise cost more than the extra cache miss.
static constexpr int hash_degree = 5;

int SuffixDraft::find_edge(int from, int token) const {
  if (states_[from].degree >= hash_degree) return slots_[slot(from, token)];
  for (int i = states_[from].head; i >= 0; i = edges_[i].next)
    if (edges_[i].token == token) return i;
  return -1;
}

void SuffixDraft::add_edge(int from, int token, int to) {
  State& s = states_[from];
  const int index = static_cast<int>(edges_.size());
  edges_.push_back({from, token, to, s.head});
  s.head = index;
  if (++s.degree == hash_degree) {
    for (int i = index; i >= 0; i = edges_[i].next) slots_[slot(from, edges_[i].token)] = i;
  } else if (s.degree > hash_degree) {
    slots_[slot(from, token)] = index;
  }
}

void SuffixDraft::extend(int token, bool online) {
  const int cur = static_cast<int>(states_.size());
  const int length = states_[last_].length + 1;
  states_.push_back({length, 0, -1, 1, length, 0});
  if (!online) endpoint_.push_back(1);
  int p = last_;
  last_ = cur;
  while (p >= 0) {
    const int index = find_edge(p, token);
    if (index < 0) {
      add_edge(p, token, cur);
      p = states_[p].link;
      continue;
    }
    const int q = edges_[index].to;
    if (states_[p].length + 1 == states_[q].length) {
      states_[cur].link = q;
    } else {
      const int clone = static_cast<int>(states_.size());
      State copy = states_[q];
      copy.length = states_[p].length + 1;
      copy.head = -1;
      copy.degree = 0;
      if (!online) {
        copy.count = 0;
        endpoint_.push_back(0);
      }
      states_.push_back(copy);
      for (int i = states_[q].head; i >= 0; i = edges_[i].next) {
        const Edge e = edges_[i];
        add_edge(clone, e.token, e.to);
      }
      do {
        int edge = find_edge(p, token);
        if (edge < 0 || edges_[edge].to != q) break;
        edges_[edge].to = clone;
        p = states_[p].link;
      } while (p >= 0);
      states_[cur].link = states_[q].link = clone;
    }
    break;
  }
  if (online) {
    // Limit the ranking updates on runs such as aaaaa... . The SAM and
    // longest match stay exact. Counts for shorter ancestors beyond this
    // horizon are estimates, never used as evidence for acceptance.
    int v = states_[cur].link;
    for (int k = 0; v > 0 && k < 16; ++k, v = states_[v].link) {
      ++states_[v].count;
      states_[v].end = length;
    }
  }
}

void SuffixDraft::count_prompt() {
  // Leaf-to-root reduction over the suffix-link tree. Every prefix endpoint
  // contributes once to each endpos class, with one scratch integer per state.
  std::vector<int> children(states_.size());
  peak_bytes_ = reserved_bytes() + children.capacity() * sizeof(int);
  const int n = static_cast<int>(states_.size());
  for (int i = 1; i < n; ++i) ++children[states_[i].link];
  for (int i = 1; i < n; ++i) {
    int v = i;
    while (v && children[v] == 0) {
      children[v] = -1;
      const int parent = states_[v].link;
      states_[parent].count += states_[v].count;
      states_[parent].end = std::max(states_[parent].end, states_[v].end);
      --children[parent];
      v = parent;
    }
  }
}

size_t SuffixDraft::reserved_bytes() const {
  return sizeof(*this) + states_.capacity() * sizeof(State) + edges_.capacity() * sizeof(Edge)
       + (slots_.capacity() + edit_.capacity() + prompt_ids_.capacity()) * sizeof(int)
       + endpoint_.capacity() + identifiers_.capacity() + prefix_.capacity() + 2;
}

void SuffixDraft::reset(std::span<const int> prompt, int max_new, const Tokenizer* tokenizer) {
  *this = SuffixDraft{};
  if (prompt.size() > max_tokens || max_new < 0) return;
  limit_ = static_cast<int>(prompt.size()) +
           std::min(max_new, max_tokens - static_cast<int>(prompt.size()));
  cap_limit_ = limit_;
  if (!limit_) return;
  states_.reserve(2 * limit_ + 1);
  edges_.reserve(3 * limit_);
  slots_.assign(4 * limit_, -1);
  prompt_ids_.assign(prompt.begin(), prompt.end());
  seed_recent(prompt);
  endpoint_.reserve(2 * limit_ + 1);
  states_.push_back({0, -1, -1, 0, 0, 0});
  endpoint_.push_back(0);
  for (int token : prompt) extend(token, false);
  count_prompt();
  tokenizer_ = tokenizer;
  if (tokenizer_) prepare_text(prompt);
  peak_bytes_ = std::max(peak_bytes_, reserved_bytes());
}

void SuffixDraft::prepare_cached_prompt(std::span<const int> prompt, int max_new,
                                        const Tokenizer* tokenizer, int slack_tokens) {
  if (prompt.size() > max_tokens || max_new < 0) { *this = SuffixDraft{}; return; }
  const int exact = static_cast<int>(prompt.size()) +
                    std::min(max_new, max_tokens - static_cast<int>(prompt.size()));
  const int cap = std::min(max_tokens, exact + std::max(0, slack_tokens));
  *this = SuffixDraft{};
  if (!exact) return;
  limit_ = exact;
  cap_limit_ = cap;
  states_.reserve(2 * cap + 1);
  edges_.reserve(3 * cap);
  slots_.assign(4 * cap, -1);
  prompt_ids_.assign(prompt.begin(), prompt.end());
  endpoint_.reserve(2 * cap + 1);
  states_.push_back({0, -1, -1, 0, 0, 0});
  endpoint_.push_back(0);
  for (int token : prompt) extend(token, false);
  count_prompt();
  tokenizer_ = tokenizer;
  if (tokenizer_) prepare_text(prompt);
  peak_bytes_ = std::max(peak_bytes_, reserved_bytes());
}

bool SuffixDraft::try_extend_prompt(std::span<const int> prompt, int max_new,
                                    const Tokenizer* tokenizer, SuffixDraft& out) {
  if (generated_ || prompt_ids_.empty() || !cap_limit_ || prompt.size() > max_tokens || max_new < 0)
    return false;
  if (prompt.size() < prompt_ids_.size()) return false;
  const int needed = static_cast<int>(prompt.size()) +
                     std::min(max_new, max_tokens - static_cast<int>(prompt.size()));
  if (needed > cap_limit_) return false;
  const size_t added = prompt.size() - prompt_ids_.size();
  if (added > prompt_ids_.size() / 2) return false;
  if (!std::equal(prompt_ids_.begin(), prompt_ids_.end(), prompt.begin())) return false;
  if (added > 0) {
    for (int token : prompt.subspan(prompt_ids_.size())) extend(token, false);
    prompt_ids_.insert(prompt_ids_.end(), prompt.begin() + prompt_ids_.size(), prompt.end());
    const int n = static_cast<int>(states_.size());
    states_[0].count = 0;
    states_[0].end = 0;
    for (int i = 1; i < n; ++i) {
      states_[i].count = endpoint_[i];
      states_[i].end = endpoint_[i] ? states_[i].length : 0;
    }
    count_prompt();
  }
  limit_ = needed;
  if (added > 0 || tokenizer_ != tokenizer) {
    tokenizer_ = tokenizer;
    edit_.clear();
    edit_cursor_ = {};
    identifiers_.clear();
    prefix_.clear();
    prefix_ids_ = {};
    if (tokenizer_) prepare_text(prompt);
  }
  peak_bytes_ = std::max(peak_bytes_, reserved_bytes());
  out = *this;
  out.seed_recent(prompt);
  out.prompt_ids_.clear();
  out.endpoint_.clear();
  return true;
}

void SuffixDraft::advance_edit(Cursor& cursor, int token) const {
  if (cursor.pos >= int(edit_.size())) return;
  if (!cursor.gap && edit_[cursor.pos] == token) {
    ++cursor.pos;
    return;
  }

  // Freeze the source cursor while SAM/DFlash/decode supplies more target
  // tokens. Include the mismatch itself (it may start a deletion anchor)
  // and search from the cursor itself (the insertion case).
  constexpr int window = 128;
  constexpr int width = 3;
  const int end = std::min(cursor.pos + window, static_cast<int>(edit_.size()));
  cursor.anchor = {cursor.anchor[1], cursor.anchor[2], token};
  if (++cursor.gap >= width) {
    int resume = -1;
    for (int i = cursor.pos + width; i <= end; ++i) {
      if (edit_[i-1] != token || edit_[i-2] != cursor.anchor[1] || edit_[i-3] != cursor.anchor[0])
        continue;
      if (resume >= 0) { // repeated context: wait for a distinguishing token
        resume = -1;
        break;
      }
      resume = i;
    }
    if (resume >= 0) {
      cursor.pos = resume;
      cursor.gap = 0;
      return;
    }
  }
  if (cursor.gap == window || end - cursor.pos < width) cursor.pos = int(edit_.size());
}

void SuffixDraft::append(int token) {
  if (!limit_ || states_[last_].length >= limit_) {
    limit_ = 0;
    return;
  }
  extend(token, true);
  std::move(recent_.begin()+1, recent_.end(), recent_.begin());
  recent_.back() = token;
  advance_edit(edit_cursor_, token);
  if (!identifiers_.empty() && generated_ < int(prefix_ids_.size())) {
    prefix_ids_[generated_] = token;
    if (token < 0 || token >= tokenizer_->vocab_size()) {
      identifiers_.clear();
    } else {
      auto piece = tokenizer_->decode_token(token);
      if (piece.empty() || tokenizer_->is_special(token) || prefix_.size() + piece.size() > 96)
        identifiers_.clear();
      else
        prefix_.append(piece);
    }
  }
  ++generated_;
}

int SuffixDraft::longest_match() const {
  return limit_ && last_ ? states_[states_[last_].link].length : 0;
}

DraftProposal SuffixDraft::propose() const {
  if (!limit_ || !generated_) return {};
  DraftProposal out;
  if (!edit_cursor_.gap && edit_cursor_.pos < static_cast<int>(edit_.size())) {
    out.route = DraftRoute::Edit;
    const int available = static_cast<int>(edit_.size()) - edit_cursor_.pos;
    out.has_more = available > 15;
    out.size = std::min(kMaxDraft, available);
    std::copy_n(edit_.begin() + edit_cursor_.pos, out.size, out.ids.begin());
    return out;
  }
  if (!identifiers_.empty() && generated_ <= int(prefix_ids_.size())) {
    out = aligned();
    if (out.size) return out;
  }
  const int match = longest_match();
  if (match < 4 && states_[last_].length >= int(recent_.size())) {
    if (auto* corpus = CrossSessionCorpus::global()) {
      auto hint = corpus->lookup(recent_, tokenizer_);
      if (hint.size) return hint;
    }
  }
  if (match < 3) return {};

  // link(last) represents the longest *previously* occurring suffix. Every
  // path from it spells one contiguous observed continuation. A terminal
  // state ends the proposal; never restart a short path or wrap around.
  return continuation(states_[last_].link, match, kMaxDraft);
}

DraftProposal SuffixDraft::continuation(int v, int match, int limit) const {
  DraftProposal out;
  out.match = match;
  while (out.size < limit) {
    int best = states_[v].head;
    if (best < 0) break;
    if (!out.size) out.total = states_[edges_[best].to].count;
    for (int i = edges_[best].next; i >= 0; i = edges_[i].next) {
      const State& x = states_[edges_[i].to];
      if (!out.size) out.total += x.count;
      if (x.count > states_[edges_[best].to].count ||
          (x.count == states_[edges_[best].to].count && x.end > states_[edges_[best].to].end))
        best = i;
    }
    v = edges_[best].to;
    if (!out.size) out.support = states_[v].count;
    out.ids[out.size++] = edges_[best].token;
  }
  if (out.size) out.route = DraftRoute::Suffix;
  out.has_more = out.size > 15;
  return out;
}

// A transition may enter a state whose longest string is longer than
// the observed suffix. Only a suffix-link step resets the actual length.
int SuffixDraft::follow(int v, std::span<const int> path, int& match) const {
  match = states_[v].length;
  for (int id : path) {
    int e = find_edge(v, id);
    while (e < 0 && v) {
      v = states_[v].link;
      match = states_[v].length;
      e = find_edge(v, id);
    }
    if (e >= 0) {
      v = edges_[e].to;
      ++match;
    }
  }
  return v;
}

DraftProposal SuffixDraft::continuation_after(std::span<const int> path, int limit, int min_match) const {
  if (!limit_ || !last_ || limit <= 0) return {};
  int match;
  int v = follow(path.empty() ? states_[last_].link : last_, path, match);
  if (match < min_match) return {};
  DraftProposal out;
  // Unanimity is structural even where online occurrence counts are
  // approximate. Stop at the first fork or terminal, including in a tail.
  while (out.size < std::min(limit, kMaxDraft) && states_[v].degree == 1) {
    const auto& e = edges_[states_[v].head];
    v = e.to;
    if (!out.size) {
      out.route = DraftRoute::Suffix;
      out.match = match;
      out.support = out.total = states_[v].count;
    }
    out.ids[out.size++] = e.token;
  }
  out.has_more = out.size > 15;
  return out;
}

int SuffixDraft::propose_copy(int* out, int max_len) const {
  if (!limit_ || !generated_ || !out || max_len <= kMaxDraft) return 0;
  auto usable = [](int id) { return id >= 0 && id < VOCAB && !is_stop_token(id); };
  int n = 0;
  if (!edit_cursor_.gap && edit_cursor_.pos < int(edit_.size())) {
    const int available = std::min(max_len, int(edit_.size()) - edit_cursor_.pos);
    const int* src = edit_.data() + edit_cursor_.pos;
    while (n < available && usable(src[n])) ++n;
    if (n > kMaxDraft) std::copy_n(src, n, out);
  } else if (longest_match() >= 32) {
    // Require a proven 32-token verbatim streak before escalating past verify32
    // so short 12..31-token citations in long prompts never pay a 256-row prefill.
    // One outgoing edge proves unanimity even for approximate online counts.
    int v = states_[last_].link;
    while (n < max_len && states_[v].degree == 1) {
      const auto& edge = edges_[states_[v].head];
      if (!usable(edge.token)) break;
      out[n++] = edge.token;
      v = edge.to;
    }
  }
  return n > kMaxDraft ? n : 0;
}

void SuffixDraft::extend_dflash(DraftProposal& draft) const {
  if (!limit_ || !generated_ || draft.route != DraftRoute::DFlash || draft.size != 15) return;
  constexpr int extra = kMaxDraft - 15;
  Cursor cursor = edit_cursor_;
  for (int i = 0; i < 15; ++i) advance_edit(cursor, draft.ids[i]);
  int aligned = 0;
  if (!cursor.gap && cursor.pos < int(edit_.size())) {
    while (aligned < std::min(15, cursor.pos) &&
           draft.ids[14 - aligned] == edit_[cursor.pos - 1 - aligned]) ++aligned;
  }
  if (aligned >= 8) {
    const int n = std::min(extra, int(edit_.size()) - cursor.pos);
    std::copy_n(edit_.begin() + cursor.pos, n, draft.ids.begin() + 15);
    draft.size += n;
    draft.match = aligned;
    return;
  }

  // Match the longest suffix of the hypothetical 15 tokens in the live
  // SAM. Keep the actual match length, which can be shorter than state.len.
  int match;
  const int v = follow(0, std::span(draft.ids).first(15), match);
  if (match < 8) return;
  const auto tail = continuation(v, match, extra);
  if (!tail.size || tail.support != tail.total) return;
  std::copy_n(tail.ids.begin(), tail.size, draft.ids.begin() + 15);
  draft.size += tail.size;
  draft.match = match;
}

namespace {

using View = std::string_view;
constexpr size_t max_edit_bytes = 16 * 1024;
constexpr size_t max_identifier_bytes = 384 * 1024;

bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool digit(char c) { return c >= '0' && c <= '9'; }
bool name_char(char c) { return letter(c) || digit(c) || c == '_'; }

View trim(View s, View chars = " \t\r\n") {
  const size_t first = s.find_first_not_of(chars);
  if (first == View::npos) return {};
  return s.substr(first, s.find_last_not_of(chars) - first + 1);
}

View unquote(View s) {
  s = trim(s);
  if (s.size() >= 2 && (s.front() == '"' || s.front() == '\'' || s.front() == '`')
      && s.front() == s.back())
    return s.substr(1, s.size() - 2);
  return s;
}

// Interpret an assignment like "limit=8" even when the source uses
// "limit: int = 8". Only replace the value, preserving the annotation,
// formatting and other defaults with the same value.
bool replace_default(std::string& text, View before, View after) {
  const size_t eq = before.find('='), eq2 = after.find('=');
  if (eq == View::npos || eq2 == View::npos) return false;
  const View name = trim(before.substr(0, eq));
  if (name.empty() || !std::all_of(name.begin(), name.end(), name_char) ||
      name != trim(after.substr(0, eq2))) return false;
  const View old_value = trim(before.substr(eq + 1)), new_value = trim(after.substr(eq2 + 1));
  if (old_value.empty() || new_value.empty()) return false;
  for (size_t p = 0; (p = text.find(name, p)) != std::string::npos; p += name.size()) {
    if (p && name_char(text[p - 1])) continue;
    size_t at = text.find_first_not_of(" \t", p + name.size());
    if (at != View::npos && text[at] == ':') {
      at = text.find_first_of("=\r\n,)", at + 1);
    }
    if (at == View::npos || text[at] != '=') continue;
    at = text.find_first_not_of(" \t", at + 1);
    if (at == View::npos || text.compare(at, old_value.size(), old_value)) continue;
    const size_t end = at + old_value.size();
    if (end < text.size() && (name_char(text[end]) || text[end] == '.')) continue;
    text.replace(at, old_value.size(), new_value);
    return true;
  }
  return false;
}

// A single unified hunk after the source, applied by unique context. Paths
// and line offsets are ignored. Nothing ever touches the named file.
std::string apply_hunk(View body, size_t header) {
  View source = trim(body.substr(0, header), "\r\n");
  const size_t paths = source.rfind("\n--- ");
  if (paths != View::npos && source.find("\n+++ ", paths) != View::npos)
    source = trim(source.substr(0, paths), "\r\n");
  const size_t start = body.find('\n', header + 1);
  if (start == View::npos) return {};
  View lines = body.substr(start + 1);
  std::string old_text, new_text;
  while (!lines.empty()) {
    const size_t end = lines.find('\n');
    const View line = lines.substr(0, end);
    if (line.empty() || (line[0] != ' ' && line[0] != '-' && line[0] != '+')) return {};
    auto add = [&](std::string& dst) {
      dst.append(line.substr(1));
      dst.push_back('\n');
    };
    if (line[0] != '+') add(old_text);
    if (line[0] != '-') add(new_text);
    if (end == View::npos) break;
    lines.remove_prefix(end + 1);
  }
  if (old_text.empty() || old_text == new_text) return {};
  std::string text(source);
  text.push_back('\n');
  const size_t at = text.find(old_text);
  if (at == View::npos || (at && text[at-1] != '\n') || text.find(old_text, at + 1) != View::npos)
    return {};
  text.replace(at, old_text.size(), new_text);
  if (!text.empty()) text.pop_back();
  return text;
}

// Intentionally small grammar. Unsupported instructions or ambiguous edits
// fall back to ordinary suffix matching.
std::string edit_candidate(View message) {
  message = trim(message, "\r\n");
  const size_t line = message.find('\n');
  if (line == View::npos || line > 1024) return {};
  const View header = trim(message.substr(0, line), " \t\r:.");
  View body = trim(message.substr(line + 1), "\r\n");
  if (body.empty()) return {};
  constexpr View fence = "```";
  if (body.starts_with(fence) && body.ends_with(fence)) {
    const size_t begin = body.find('\n');
    if (begin == View::npos || begin + 4 > body.size()) return {};
    body = trim(body.substr(begin + 1, body.size() - begin - 4), "\r\n");
  }

  std::string lower(header);
  for (char& c : lower) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
  const View instruction = lower;
  if (instruction.find("patch") != View::npos) {
    const size_t hunk = body.find("\n@@ ");
    if (hunk != View::npos) return apply_hunk(body, hunk);
  }
  for (View verb : {"changing ", "replacing ", "replace ", "change ", "rename ", "patch "}) {
    size_t start = instruction.find(verb);
    if (start == View::npos || (start && name_char(instruction[start - 1]))) continue;
    start += verb.size();
    bool all = false;
    if (instruction.substr(start).starts_with("only ")) start += 5;
    if (instruction.substr(start).starts_with("all ")) { start += 4; all = true; }
    for (View separator : {" with ", " -> ", " => ", " to ", " → "}) {
      const size_t mid = instruction.find(separator, start);
      if (mid == View::npos) continue;
      const View before = unquote(header.substr(start, mid - start));
      const size_t value = mid + separator.size();
      size_t end = instruction.find(" in the following", value);
      if (end == View::npos) end = instruction.find(" in this ", value);
      const View after = unquote(header.substr(value, end - value));
      if (before.empty() || before == after) return {};
      std::string text(body);
      if (!all && replace_default(text, before, after)) return text;
      size_t at = text.find(before);
      if (at == View::npos) continue;
      if (!all && text.find(before, at + before.size()) != View::npos) return {};
      do {
        if (text.size() - before.size() + after.size() > max_edit_bytes) return {};
        text.replace(at, before.size(), after);
        at = text.find(before, at + after.size());
      } while (all && at != View::npos);
      return text;
    }
    return {};
  }
  if (instruction.starts_with("copy ") && instruction.find("verbatim") != View::npos)
    return std::string(body);
  return {};
}

} // namespace

void SuffixDraft::prepare_text(std::span<const int> prompt) {
  const Tokenizer& tok = *tokenizer_;
  // Scope edits to the last user turn, including in cached multi-turn chats.
  // Raw, untemplated prompts are supported too.
  const auto marker = tok.encode("<|start|>user<|message|>");
  const auto stop = tok.encode("<|eot|>");
  auto begin = std::find_end(prompt.begin(), prompt.end(), marker.begin(), marker.end());
  if (begin == prompt.end()) begin = prompt.begin();
  else begin += marker.size();
  auto end = std::search(begin, prompt.end(), stop.begin(), stop.end());
  std::string message;
  bool small = size_t(end - begin) <= max_edit_bytes;

  // Token pieces are decoded bytes, not the tokenizer's encoded vocabulary
  // spelling. Scan across BPE boundaries, including starts inside a piece.
  // Keep only identifier-shaped spans, not a second copy of a long prompt.
  prefix_.reserve(96);
  identifiers_.reserve(std::min(max_identifier_bytes, prompt.size() * 2));
  char word[96];
  int length = 0, letters = 0, capitals = 0;
  bool number = false, separator = false;
  auto finish = [&] {
    if (length <= 96) {
      while (length && (word[length - 1] == '-' || word[length - 1] == '.')) --length;
      if (length >= 6 && letters >= 2 && (number || capitals >= 3 || (separator && capitals)) &&
          identifiers_.size() + length + 1 <= max_identifier_bytes) {
        // Length prefix (6..96) avoids a strlen per word on each lookup.
        identifiers_.push_back(static_cast<char>(length));
        identifiers_.append(word, length);
      }
    }
    length = letters = capitals = 0;
    number = separator = false;
  };
  for (auto it = prompt.begin(); it != prompt.end(); ++it) {
    if (*it < 0 || *it >= tok.vocab_size() || tok.is_special(*it)) { finish(); continue; }
    const auto piece = tok.decode_token(*it);
    if (small && it >= begin && it < end) {
      if (message.size() + piece.size() <= max_edit_bytes) message += piece;
      else small = false;
    }
    for (char c : piece) {
      if (name_char(c) || (length && (c == '-' || c == '.'))) {
        if (length < 96) word[length] = c;
        ++length;
        letters += letter(c);
        capitals += (c >= 'A' && c <= 'Z');
        number |= digit(c);
        separator |= c == '-' || c == '_';
      } else if (length) finish();
    }
  }
  finish();
  if (small) {
    const auto text = edit_candidate(message);
    if (!text.empty() && text.size() <= max_edit_bytes) edit_ = tok.encode(text);
  }
}

DraftProposal SuffixDraft::aligned() const {
  const View key = trim(prefix_, " \t\r\n");
  if (key.empty() || !View(prefix_).ends_with(key)) return {};
  View found;
  int hits = 0;
  const char* p = identifiers_.data();
  const char* end = p + identifiers_.size();
  while (p < end) {
    const View word(p + 1, static_cast<unsigned char>(*p));
    p += 1 + word.size();
    if (!word.starts_with(key)) continue;
    if ((!found.empty() && found != word) || ++hits > 4) return {};
    found = word;
  }
  if (found.size() <= key.size()) return {};
  // Re-encode the whole identifier with the answer's leading whitespace.
  // A noncanonical but byte-equivalent generated prefix can also be
  // continued by encoding just the bytes after that fixed boundary.
  const auto rest = found.substr(key.size());
  auto ids = tokenizer_->encode(prefix_ + std::string(rest));
  int offset = generated_;
  if (int(ids.size()) < offset || !std::equal(ids.begin(), ids.begin() + offset, prefix_ids_.begin())) {
    ids = tokenizer_->encode(std::string(rest));
    offset = 0;
  }
  if (int(ids.size()) <= offset) return {};
  DraftProposal out;
  out.route = DraftRoute::Bytes;
  out.has_more = int(ids.size()) - offset > 15;
  out.size = std::min(kMaxDraft, static_cast<int>(ids.size()) - offset);
  std::copy_n(ids.begin() + offset, out.size, out.ids.begin());
  return out;
}

SpeculationGate::SpeculationGate(int context) {
  // W4AB paired timings. Keep the previous 2x depth cap beyond 142K.
  const double k = std::clamp(context / 1024.0, 0.0, 284.0);
  auto prior = [k](double start, double middle, double end) {
    return k <= 80 ? start + (middle - start) * (k / 80)
                   : middle + (end - middle) * ((k - 80) / 62);
  };
  decode_ms_ = prior(21.47, 23.21, 23.94);
  verify16_ms_ = prior(23.31, 26.52, 28.50);
  verify32_ms_ = prior(29.42, 35.58, 39.64);
  draft_ms_ = prior(4.67, 5.33, 5.40);
}

SpeculationGate::Band SpeculationGate::band(const DraftProposal& draft) {
  switch (draft.route) {
    case DraftRoute::Edit:   return Edit;
    case DraftRoute::Bytes:  return Rare;
    case DraftRoute::DFlash: return draft.match ? Extended : Neural;
    default:
      if (draft.match >= 12 && draft.support == draft.total) return Copy;
      return draft.match >= 6 ? Long : Short;
  }
}

int SpeculationGate::width(const DraftProposal& draft, int remaining) const {
  // DFlash is already paid for. Compare identical prefixes and include the
  // bonus pick only if the request can actually reach it.
  return draft.size > 15 && remaining > 16 &&
         expected_tps(draft, remaining, true, 32) > expected_tps(draft, remaining, true, 16)
             ? 32 : 16;
}

double SpeculationGate::expected_tps(const DraftProposal& draft, int remaining, bool paid, int width) const {
  if (draft.route == DraftRoute::None) return 1000.0 / decode_ms_;
  const double cost = (width == 32 ? verify32_ms_ : verify16_ms_) + (!paid && draft.route == DraftRoute::DFlash ? draft_ms_ : 0);
  double p = acceptance_[band(draft)];
  double reach = 1, commits = 1;
  // First-branch ambiguity is relevant only once. Later rows are reached
  // conditionally. Never price padding or rows beyond the selected width.
  if (draft.route == DraftRoute::Suffix && draft.total)
    reach = double(draft.support) / draft.total;
  for (int i = 0; i < draft.size && i + 1 < width && i + 1 < remaining; ++i) {
    reach *= p;
    commits += reach;
  }
  return 1000.0 * commits / cost;
}

DraftRoute SpeculationGate::choose(const DraftProposal& cpu, bool dflash, int remaining) const {
  if (remaining < 2) return DraftRoute::None;
  const double raw = expected_tps({}, remaining);
  const double local = expected_tps(cpu, remaining, false, width(cpu, remaining));
  if (local > raw && band(cpu) != Short) return cpu.route;
  if (dflash && !neural_retry_) {
    DraftProposal neural;
    neural.route = DraftRoute::DFlash;
    neural.size = 15;
    if (expected_tps(neural, remaining) > std::max(raw, local)) return neural.route;
  }
  return local > raw ? cpu.route : DraftRoute::None;
}

void SpeculationGate::observe_decode(double ms) {
  if (ms > 0) decode_ms_ += 0.15 * (ms - decode_ms_);
  if (neural_retry_) --neural_retry_;
  neural_s_ += 0.055 * (prior_[Neural] * neural_n_ - neural_s_);
  acceptance_[Neural] = neural_s_ / neural_n_;
  // Other routes only decay stale negative evidence.
  for (int i = 0; i < Bands; ++i)
    if (i != Neural && acceptance_[i] < prior_[i]) acceptance_[i] += 0.055 * (prior_[i] - acceptance_[i]);
}

void SpeculationGate::observe_verify(const DraftProposal& draft, int committed,
                                     double verify_ms, double proposal_ms) {
  // The caller truncates narrow candidates before submission.
  double& latency = draft.size > 15 ? verify32_ms_ : verify16_ms_;
  if (verify_ms > 0) latency += 0.15 * (verify_ms - latency);
  if (draft.route == DraftRoute::DFlash && proposal_ms > 0)
    draft_ms_ += 0.20 * (proposal_ms - draft_ms_);
  if (draft.size && committed > 0) {
    // One row advances even on a miss. The bonus after a fully accepted
    // proposal is not a failed trial. Ignore all unvisited target rows.
    const int trials = std::min(committed, draft.size);
    const int successes = committed - 1;
    const Band route = band(draft);
    if (route == Neural) {
      // Discount past trials, giving a first-row miss only one vote.
      neural_s_ = 0.80 * neural_s_ + successes;
      neural_n_ = 0.80 * neural_n_ + trials;
      acceptance_[Neural] = neural_s_ / neural_n_;
      // Prior recovery alone can retry every 2-3 steps on a dead stream.
      // Wait for eight misses (0.45^8 at 55% acceptance) before spacing
      // probes by at least five raw steps, until one hits.
      neural_misses_ = successes ? 0 : neural_misses_ + 1;
      neural_retry_ = neural_misses_ >= 8 ? 5 : 0;
    } else {
      double& p = acceptance_[route];
      p += 0.55 * (double(successes) / trials - p);
    }
  }
}

} // namespace rdna4
