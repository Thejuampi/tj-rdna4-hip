#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {

class Tokenizer;
enum class DraftRoute { None, Suffix, Bytes, Edit, DFlash };

// The physical ring may have been written beyond the committed prefix.
// Keep that high water mark across short rewinds until a full restore.
struct RingWrites {
  int end = 0;
  void record(int exclusive_end) { if (end < exclusive_end) end = exclusive_end; }
  bool retains(int position, int window, int capacity) const {
    return end <= capacity || end - position <= capacity - window;
  }
};

inline constexpr int kMaxDraft = 31;

struct DraftProposal {
  // Unused rows are valid input padding for the fixed width target. They
  // are never compared or committed, even when a target pick is zero.
  std::array<int, kMaxDraft> ids{};
  int size = 0;
  DraftRoute route = DraftRoute::None;
  int match = 0;     // previous suffix length or hypothetical DFlash match
  int support = 0;   // occurrences of the winning next token
  int total = 0;     // occurrences with a continuation
  bool has_more = false; // local source has at least 16 IDs (even if truncated)
};

// Host-only hints. Each append is a separate record. Hash hits must match
// all six IDs in the live ring before we copy a bounded proposal.
class CrossSessionCorpus {
public:
  static constexpr size_t capacity = 1u << 18;
  static constexpr size_t gram = 6;
  static CrossSessionCorpus* global();
  void append(std::span<const int> tokens);
  void enqueue(std::string_view completed);
  DraftProposal lookup(std::span<const int> tail, const Tokenizer* tokenizer = nullptr);

private:
  std::mutex mutex_;
  std::vector<int> ring_;
  std::vector<uint64_t> positions_;
  uint64_t end_ = 0;
  std::vector<std::string> pending_;
  size_t pending_bytes_ = 0;
};

// Snapshot of the last Engine::generate on this thread. Keep diagnostics
// out of the wire result and count actual work even across a rewind.
struct SpeculationStats {
  int rounds = 0;
  int local_16 = 0;        // available before routing, including declined proposals
  int accepted_15 = 0;     // all routes
  int local_16_hits = 0;   // verified that local path and accepted all 15
};
SpeculationStats last_speculation_stats();

// Row i is valid only if all earlier input hypotheses matched. This loop is
// shared by the engine and CPU replay. Always emit the TARGET pick, including
// the first mismatch or the bonus row after the last real hypothesis.
template<class PickRow, class Emit>
int commit_target_first(const DraftProposal& draft, PickRow pick_row, Emit emit) {
  for (int i = 0; ; ++i) {
    const int tok = pick_row(i);
    if (!emit(tok) || i == draft.size || tok != draft.ids[i]) return i + 1;
  }
}

template<size_t N, class Emit>
int commit_verified(DraftProposal draft, const int (&picks)[N], Emit emit) {
  static_assert(N == 16 || N == kMaxDraft + 1);
  if (draft.size >= int(N)) draft.size = int(N) - 1;
  return commit_target_first(draft, [&](int i) { return picks[i]; }, emit);
}

// One index per request. Append only target output, including the pending
// anchor. On a rewind, reset with the original prompt and replay the kept IDs.
class SuffixDraft {
public:
  static constexpr int max_tokens = 300 * 1024;
  void reset(std::span<const int> prompt, int max_new, const Tokenizer* tokenizer = nullptr);
  // Reuse this prompt-only SAM across turns when prompt extends prompt_ids_.
  // Updates *this to the extended prompt-only state and copies it into out.
  // Never call append() on the cached instance.
  bool try_extend_prompt(std::span<const int> prompt, int max_new, const Tokenizer* tokenizer,
                         SuffixDraft& out);
  void prepare_cached_prompt(std::span<const int> prompt, int max_new, const Tokenizer* tokenizer,
                             int slack_tokens = 8192);
  void append(int token);
  DraftProposal propose() const;
  // The pending anchor is already indexed. Only path is hypothetical.
  DraftProposal continuation_after(std::span<const int> path, int limit, int min_match = 8) const;
  // CopyVerify-256 accepts only long, contiguous edit or unanimous SAM runs.
  // Return zero if fewer than 32 usable tokens fit in out.
  int propose_copy(int* out, int max_len) const;
  // Follow a hypothetical neural prefix without adding edges or moving the live cursor.
  void extend_dflash(DraftProposal& draft) const;
  size_t reserved_bytes() const;
  size_t peak_index_bytes() const { return peak_bytes_; }
  int longest_match() const;

private:
  // The SAM has at most 2N states and 3N transitions. A flat hash index
  // handles large fan-out, while adjacency links allow enumeration/cloning.
  struct State { int length, link, head, count, end, degree; };
  struct Edge { int from, token, to, next; };
  std::vector<State> states_;
  std::vector<Edge> edges_;
  std::vector<int> slots_;
  std::vector<int> prompt_ids_;
  std::vector<uint8_t> endpoint_;
  int last_ = 0, limit_ = 0, cap_limit_ = 0, generated_ = 0;
  size_t peak_bytes_ = 0;
  size_t slot(int from, int token) const;
  int find_edge(int from, int token) const;
  DraftProposal continuation(int state, int match, int limit) const;
  int follow(int state, std::span<const int> path, int& match) const;
  void add_edge(int from, int token, int to);
  void extend(int token, bool online);
  void count_prompt();

  const Tokenizer* tokenizer_ = nullptr;  // borrowed from the active session
  std::vector<int> edit_;
  struct Cursor {
    int pos = 0, gap = 0;
    std::array<int, 3> anchor{};
  } edit_cursor_;
  void advance_edit(Cursor& cursor, int token) const;
  std::string identifiers_, prefix_;
  std::array<int, 8> prefix_ids_{};
  std::array<int, CrossSessionCorpus::gram> recent_{};
  void seed_recent(std::span<const int> prompt);
  void prepare_text(std::span<const int> prompt);
  DraftProposal aligned() const;
};

// Latencies in ms. Priors come from W4AB 0K/80K/142K timings and are
// updated from this request's synchronized calls. No extra device events.
class SpeculationGate {
public:
  explicit SpeculationGate(int context);
  DraftRoute choose(const DraftProposal& cpu, bool dflash, int remaining) const;
  bool neural_backing_off() const { return neural_retry_ > 0; }
  int width(const DraftProposal& draft, int remaining) const;
  double expected_tps(const DraftProposal& draft, int remaining, bool paid = false, int width = 16) const;
  void observe_decode(double ms);
  void observe_verify(const DraftProposal& draft, int committed, double verify_ms,
                      double proposal_ms = 0);

private:
  enum Band { Short, Long, Rare, Edit, Neural, Copy, Extended, Bands };
  static Band band(const DraftProposal& draft);
  static constexpr std::array<double, Bands> prior_ = {0.52, 0.84, 0.90, 0.97, 0.68, 0.96, 0.94};
  std::array<double, Bands> acceptance_ = prior_;
  double neural_s_ = prior_[Neural] * 6.0, neural_n_ = 6.0;
  int neural_misses_ = 0, neural_retry_ = 0;
  double decode_ms_, verify16_ms_, verify32_ms_, draft_ms_;
};

} // namespace rdna4
