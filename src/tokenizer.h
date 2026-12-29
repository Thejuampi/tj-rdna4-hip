#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4 {

inline constexpr int kGlimmerVocabSize = 202048;
inline constexpr int kStartToken = 200022;
inline constexpr int kMessageToken = 200023;

// Byte-level BPE pieces can end mid-codepoint. Consume complete UTF-8,
// retaining at most three bytes in pending for the next piece. Drop any
// remaining fragment at the end of a message, never across recipients.
std::string take_complete_utf8(std::string& pending);

class Tokenizer {
public:
  bool load(const std::string& path, std::string* err = nullptr);

  std::vector<int> encode(const std::string& text, bool add_bos = false) const;
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
  std::string decode_token(int id, bool skip_special = false) const;

  int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }
  int bos_id() const { return bos_id_; }
  int eos_id() const { return eos_id_; }
  bool is_special(int id) const;
  const std::string& id_to_piece(int id) const;

private:
  struct VocabSlot {
    uint32_t hash32 = 0;
    uint32_t id_plus_1 = 0;
  };

  struct MergeSlot {
    uint64_t key = UINT64_MAX;
    uint32_t rank = 0;
    int32_t merged_id = -1;
  };

  struct AddedToken {
    std::string content;
    int32_t id = -1;
    bool single_word = false;
    bool lstrip = false;
    bool rstrip = false;
    bool special = false;
  };

  struct TrieNode {
    int32_t terminal_idx = -1;
    uint32_t edge_offset = 0;
    uint16_t edge_count = 0;
  };

  struct TrieEdge {
    uint8_t ch = 0;
    uint32_t next = 0;
  };

  int32_t find_vocab(std::string_view piece) const;
  bool find_merge(int32_t id_a, int32_t id_b, uint32_t& out_rank, int32_t& out_merged) const;
  void build_vocab_table();
  void build_added_trie();
  void encode_plain_segment(std::string_view seg, std::vector<int>& out) const;
  void encode_bpe_piece(std::string_view raw_piece, std::vector<int>& out) const;

  std::vector<std::string> id_to_piece_;
  std::vector<std::string> decoded_piece_;
  std::vector<uint8_t> is_special_;

  std::vector<VocabSlot> vocab_table_;
  size_t vocab_mask_ = 0;

  std::vector<MergeSlot> merge_table_;
  size_t merge_mask_ = 0;

  int32_t byte_to_vocab_id_[256] = {};
  bool ignore_merges_ = true;
  int bos_id_ = 200000;
  int eos_id_ = 200001;

  std::vector<AddedToken> added_tokens_;
  std::vector<TrieNode> trie_nodes_;
  std::vector<TrieEdge> trie_edges_;
  uint8_t starts_added_[256] = {};
  int single_start_byte_ = -1;
};

} // namespace rdna4
