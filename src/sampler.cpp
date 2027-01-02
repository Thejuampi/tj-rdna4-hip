#include "sampler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace rdna4 {

namespace {

double read_req_double(const json::Value& req, const char* key, double def, bool none_is_def) {
  const json::Value* v = req.get(key);
  if (!v) return def;
  if (v->is_null()) {
    if (none_is_def) return def;
    throw std::invalid_argument("Invalid Muse sampling parameters");
  }
  if (!v->is_number()) {
    throw std::invalid_argument("Invalid Muse sampling parameters");
  }
  return v->as_double();
}

int read_req_int(const json::Value& req, const char* key, int def) {
  const json::Value* v = req.get(key);
  if (!v) return def;
  if (!v->is_int() || !std::in_range<int>(v->as_int())) {
    throw std::invalid_argument("Invalid Muse sampling parameters");
  }
  return static_cast<int>(v->as_int());
}

// Wide nuclei need all ranks. Stable radix passes preserve ascending ID
// ties, including signed zero. Use the back half of the reusable ID buffer.
void rank_scores(const float* scores, size_t n, std::vector<int>& ids) {
  auto key = [&](int i) {
    const float x = scores[i];
    if (std::isnan(x)) return 0xff800000u; // same as -infinity
    const uint32_t bits = x == 0 ? 0u : std::bit_cast<uint32_t>(x);
    return bits >> 31 ? bits : bits ^ 0x7fffffffu;
  };
  ids.resize(2*n);
  int *dst = ids.data() + n, *src = ids.data();
  for (int shift = 0; shift < 32; shift += 8) {
    size_t offsets[256]{};
    auto digit = [&](int i) { return (key(i) >> shift) & 255; };
    for (size_t i = 0; i < n; ++i) ++offsets[digit(int(i))];
    size_t sum = 0;
    for (auto& o : offsets) { const auto count = o; o = sum; sum += count; }
    for (size_t i = 0; i < n; ++i) {
      const int id = shift ? src[i] : int(i);
      dst[offsets[digit(id)]++] = id;
    }
    std::swap(src, dst);
  }
  ids.resize(n);
}

} // namespace

SamplerParams SamplerParams::from_json(const json::Value& req, SamplerParams p) {
  p.temp = read_req_double(req, "temperature", p.temp, true);
  p.top_p = read_req_double(req, "top_p", p.top_p, false);
  p.min_p = read_req_double(req, "min_p", p.min_p, false);
  p.top_k = read_req_int(req, "top_k", p.top_k);
  p.penalty = read_req_double(req, "repetition_penalty", p.penalty, false);
  p.frequency = read_req_double(req, "frequency_penalty", p.frequency, false);
  p.presence = read_req_double(req, "presence_penalty", p.presence, false);

  if (const json::Value* sv = req.get("seed"); sv && !sv->is_null()) {
    if (!sv->is_int() || sv->as_int() < 0) {
      throw std::invalid_argument("Invalid Muse sampling parameters");
    }
    p.seed = static_cast<uint64_t>(sv->as_int());
    p.has_seed = true;
  }

  if (!(0.0 <= p.temp && p.temp <= 10.0 &&
        0.0 < p.top_p && p.top_p <= 1.0 &&
        0.0 <= p.min_p && p.min_p <= 1.0 &&
        p.top_k >= 0 &&
        p.penalty > 0.0 && std::isfinite(p.penalty) &&
        std::isfinite(p.frequency) && std::isfinite(p.presence))) {
    throw std::invalid_argument("Invalid Muse sampling parameters");
  }
  return p;
}

Sampler::Sampler(const SamplerParams& params)
    : params_(params),
      rng_(params.has_seed ? params.seed : std::random_device{}()) {}

int Sampler::try_top128(const topk::Batch& batch, int row, double total_exp_gpu) {
  // Raw top-K and FP32 softcapped top-K can differ at ties. Rank 129
  // bounds every omitted logit. Fall back BEFORE drawing if
  // a tie can straddle the cutoff, including saturation of tanh.
  std::array<topk::Entry, topk::width> entries;
  for (int i = 0; i < topk::width; ++i) entries[i] = batch.row[row].load(i);
  std::sort(entries.begin(), entries.end(), [](auto a, auto b) { return a.id < b.id; });
  std::array<float, topk::width> scores;
  for (size_t i = 0; i < entries.size(); ++i) {
    scores[i] = softcap_logit(entries[i].raw);
    if (!std::isfinite(scores[i])) return -1;
  }
  const float bound = softcap_logit(batch.row[row].excluded);
  if (std::isnan(bound)) return -1;

  if (params_.top_k > 0 && params_.top_k <= topk::width) {
    if (std::count_if(scores.begin(), scores.end(), [bound](float x) { return x > bound; }) < params_.top_k)
      return -1;
    // Compact indices now have the original ID order. Reuse the exact same
    // double arithmetic, truncation, tie ordering and live generator as pick().
    return entries[pick(scores.data(), topk::width, {})].id;
  }

  if (params_.min_p <= 0.0 && params_.top_p >= 1.0) return -1;

  std::array<int, topk::width> ord;
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
  });
  const double max_x = static_cast<double>(scores[ord[0]]);
  if (!std::isfinite(max_x)) return -1;
  const double tail_one = std::exp((static_cast<double>(bound) - max_x) / params_.temp);
  if (!std::isfinite(tail_one)) return -1;

  // Exact min_p exclusion: every omitted logit is <= bound, so its weight is < min_p -> 0.
  if (params_.min_p > 0.0 && tail_one < params_.min_p) {
    if (scores[ord[0]] <= bound) return -1;
    return entries[pick(scores.data(), topk::width, {})].id;
  }

  // Exact top_p nucleus invariance using the rank-129 upper bound on total omitted mass.
  if (params_.top_p >= 1.0) return -1;
  std::array<double, topk::width> w;
  double sum_w = 0.0;
  for (size_t i = 0; i < topk::width; ++i) {
    double prob = std::exp((static_cast<double>(scores[ord[i]]) - max_x) / params_.temp);
    if (prob < params_.min_p) prob = 0.0;
    w[i] = prob;
    sum_w += prob;
  }
  if (sum_w <= 0.0 || !std::isfinite(sum_w)) return -1;
  const int limit = params_.top_k > 0 ? std::min(params_.top_k, VOCAB) : VOCAB;
  const int omitted = std::max(0, limit - topk::width);
  const double tail_max = (tail_one < params_.min_p) ? 0.0 : static_cast<double>(omitted) * tail_one;
  if (!std::isfinite(tail_max)) return -1;

  constexpr double kGuard = 1e-12;
  double raw_cum = 0.0;
  size_t cut = 0;
  if (total_exp_gpu > 0.0 && std::isfinite(total_exp_gpu) && params_.min_p == 0.0 && params_.top_k == 0) {
    // Both extremes of the GPU error interval must select the same nucleus.
    // Measured worst relative error 8.51e-6 over T=0.6..1.0. Keep the
    // wider interval outside the calibrated range.
    const double kGpuRelErr = params_.temp >= 0.6 && params_.temp <= 1.0 ? 5e-5 : 1e-3;
    const double total_upper = std::min(sum_w + tail_max, std::max(sum_w, total_exp_gpu * (1.0 + kGpuRelErr) + 1e-6));
    const double total_lower = std::max(sum_w, total_exp_gpu * (1.0 - kGpuRelErr) - 1e-6);
    for (size_t i = 0; i < topk::width; ++i) {
      const double prev_cum = raw_cum;
      raw_cum += w[i];
      if (raw_cum / total_lower >= params_.top_p) {
        if (scores[ord[i]] <= bound) return -1;
        if (i > 0 && prev_cum / total_lower >= params_.top_p - kGuard) return -1;
        if (raw_cum / total_upper < params_.top_p + kGuard) return -1;
        cut = i + 1;
        break;
      }
    }
  } else {
    for (size_t i = 0; i < topk::width; ++i) {
      const double prev_cum = raw_cum;
      raw_cum += w[i];
      if (raw_cum / sum_w >= params_.top_p) {
        if (scores[ord[i]] <= bound) return -1;
        if (i > 0 && prev_cum / sum_w >= params_.top_p - kGuard) return -1;
        if (raw_cum / (sum_w + tail_max) < params_.top_p + kGuard) return -1;
        cut = i + 1;
        break;
      }
    }
  }
  if (!cut) return -1;

  double cut_sum = 0.0;
  for (size_t i = 0; i < cut; ++i) cut_sum += w[i];
  if (cut_sum <= 0.0 || !std::isfinite(cut_sum)) return -1;

  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const double r = u01(rng_);
  double acc = 0.0;
  for (size_t i = 0; i + 1 < cut; ++i) {
    acc += w[i] / cut_sum;
    if (r < acc) return entries[ord[i]].id;
  }
  return entries[ord[cut - 1]].id;
}

int Sampler::pick(const float* scores,
                  int vocab,
                  const std::vector<int>& history,
                  const std::vector<int>* allowed_ids,
                  int avoid) {
  if (vocab <= 0 || !scores) {
    throw std::invalid_argument("Sampler::pick requires positive vocab and non-null scores");
  }

  const bool has_penalties = params_.has_penalties();

  // Fast path: greedy without penalties, allowed_ids, or avoid.
  if (params_.temp == 0.0 && !has_penalties && !allowed_ids && avoid < 0) {
    int best_id = 0;
    float best_val = scores[0];
    for (int i = 1; i < vocab; ++i) {
      if (scores[i] > best_val) {
        best_val = scores[i];
        best_id = i;
      }
    }
    return best_id;
  }

  auto& cands = cands_;
  cands.clear();
  if (allowed_ids) {
    cands.reserve(allowed_ids->size());
    for (int id : *allowed_ids) {
      if (id >= 0 && id < vocab && id != avoid) {
        cands.push_back(id);
      }
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    // A cycle escape cannot override a forced recipient token.
    if (cands.empty() && avoid >= 0 && avoid < vocab &&
        std::find(allowed_ids->begin(), allowed_ids->end(), avoid) != allowed_ids->end()) return avoid;
    if (cands.empty()) throw std::invalid_argument("No valid allowed token");
  }

  auto score_at = [&](int id) -> double {
    const float s = scores[id];
    return params_.temp > 0.0 && std::isnan(s)
               ? -std::numeric_limits<double>::infinity() : static_cast<double>(s);
  };

  // O(A) masked path without penalties: avoid copying the full 202K vocabulary.
  const bool compact_masked = allowed_ids && !has_penalties;
  const bool nucleus = !allowed_ids && avoid < 0 && !has_penalties && vocab > 256 &&
                       params_.temp > 0 && params_.top_k == 0 &&
                       params_.min_p == 0 && params_.top_p < 1;
  if (!compact_masked && !nucleus) {
    work_.resize(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) work_[i] = score_at(i);

    if (has_penalties && !history.empty()) {
      const size_t start = history.size() > 2048 ? history.size() - 2048 : 0;
      std::unordered_map<int, int> counts;
      counts.reserve(std::min<size_t>(history.size() - start, 1024));
      for (size_t i = start; i < history.size(); ++i) {
        int tok = history[i];
        if (tok >= 0 && tok < vocab) {
          ++counts[tok];
        }
      }
      for (const auto& [tok, n] : counts) {
        double v = work_[tok];
        v = (v > 0.0 ? v / params_.penalty : v * params_.penalty) -
            static_cast<double>(n) * params_.frequency - params_.presence;
        work_[tok] = v;
      }
    }

    if (avoid >= 0 && avoid < vocab) {
      work_[avoid] = -std::numeric_limits<double>::infinity();
    }
  }

  auto val = [&](int id) -> double { return compact_masked || nucleus ? score_at(id) : work_[id]; };

  if (params_.temp == 0.0) {
    if (!allowed_ids) {
      int best_id = 0;
      double best_val = work_[0];
      for (int i = 1; i < vocab; ++i) {
        if (work_[i] > best_val) {
          best_val = work_[i];
          best_id = i;
        }
      }
      return best_id;
    }
    int best_id = cands[0];
    double best_val = val(best_id);
    for (size_t i = 1; i < cands.size(); ++i) {
      int id = cands[i];
      double v = val(id);
      if (v > best_val) {
        best_val = v;
        best_id = id;
      }
    }
    return best_id;
  }

  if (!allowed_ids && !nucleus) {
    cands.resize(static_cast<size_t>(vocab));
    std::iota(cands.begin(), cands.end(), 0);
  }

  auto cmp_desc = [&](int a, int b) {
    const double va = val(a), vb = val(b);
    if (va != vb) return va > vb;
    return a < b;
  };

  if (nucleus) {
    double peak = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab; ++i) peak = std::max(peak, double(scores[i]));
    if (!std::isfinite(peak)) {
      for (int i = 0; i < vocab; ++i) if (score_at(i) == peak) return i;
    }
    const double temp = params_.temp;
    const double prefix = peak - 12 * temp;
    const double underflow = peak - 710 * temp;
    double total = 0;
    for (int i = 0; i < vocab; ++i) {
      const double x = scores[i];
      if (x >= prefix) cands.push_back(i);
      if (!(x >= underflow)) continue; // includes NaNs
      const double z = (x - peak) / temp;
      // Once the sum reaches one, exp(-40) is below half an ulp.
      // Earlier small terms must still be added in original ID order.
      if (z >= -40 || total < 1) total += std::exp(z);
    }
    // Only ranks are filtered. If the exact nucleus extends past this
    // prefix, restore every rank before continuing the reference walk.
    bool ranked = cands.size() > 8192;
    if (ranked) rank_scores(scores, vocab, cands);
    else {
      if (cands.size() > 256) {
        std::nth_element(cands.begin(), cands.begin()+256, cands.end(), cmp_desc);
        cands.resize(256);
      }
      std::sort(cands.begin(), cands.end(), cmp_desc);
    }
    double cumulative = 0;
    for (size_t i = 0; i < 256; ++i) {
      if (i == cands.size()) {
        rank_scores(scores, vocab, cands);
        ranked = true;
      }
      cumulative += std::exp((score_at(cands[i]) - peak) / temp) / total;
      if (cumulative >= params_.top_p) {
        cands.resize(i+1);
        break;
      }
      if (i == 255 && !ranked) rank_scores(scores, vocab, cands);
    }
  } else if (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < cands.size()) {
    const size_t k = static_cast<size_t>(params_.top_k);
    std::nth_element(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k), cands.end(), cmp_desc);
    cands.resize(k);
    std::sort(cands.begin(), cands.end(), cmp_desc);
  } else if (cands.size() > 256) {
    int best_id = cands[0];
    for (size_t i = 1; i < cands.size(); ++i) {
      if (cmp_desc(cands[i], best_id)) best_id = cands[i];
    }
    const double max_x = val(best_id);
    if (!std::isfinite(max_x)) return best_id;

    // Exact logit-space min_p prefilter avoids 202K exp() calls.
    if (params_.min_p > 0.0) {
      const double min_logit = max_x + params_.temp * std::log(params_.min_p) - 1e-9;
      size_t kept = 0;
      for (size_t i = 0; i < cands.size(); ++i) {
        const int id = cands[i];
        const double v = val(id);
        if (v >= min_logit && std::exp((v - max_x) / params_.temp) >= params_.min_p) {
          cands[kept++] = id;
        }
      }
      if (!kept) return best_id;
      cands.resize(kept);
    }

    if (params_.top_p < 1.0 && cands.size() > 256) {
      const double underflow_cut = max_x - 710.0 * params_.temp;
      double total_w = 0.0;
      for (int id : cands) {
        const double v = val(id);
        if (v < underflow_cut) continue;
        const double prob = std::exp((v - max_x) / params_.temp);
        if (prob >= params_.min_p) total_w += prob;
      }
      if (total_w <= 0.0 || !std::isfinite(total_w)) return best_id;
      constexpr size_t kFast = 256;
      std::nth_element(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(kFast), cands.end(), cmp_desc);
      std::sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(kFast), cmp_desc);
      auto& w = weights_;
      w.resize(kFast);
      double cum = 0.0;
      size_t cut = 0;
      for (size_t i = 0; i < kFast; ++i) {
        double prob = std::exp((val(cands[i]) - max_x) / params_.temp);
        if (prob < params_.min_p) prob = 0.0;
        w[i] = prob;
        cum += prob / total_w;
        if (cum >= params_.top_p) {
          cut = i + 1;
          break;
        }
      }
      if (cut > 0) {
        double cut_sum = 0.0;
        for (size_t i = 0; i < cut; ++i) cut_sum += w[i];
        if (cut_sum <= 0.0 || !std::isfinite(cut_sum)) return cands[0];
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double r = u01(rng_);
        double acc = 0.0;
        for (size_t i = 0; i + 1 < cut; ++i) {
          acc += w[i] / cut_sum;
          if (r < acc) return cands[i];
        }
        return cands[cut - 1];
      }
      std::sort(cands.begin() + static_cast<ptrdiff_t>(kFast), cands.end(), cmp_desc);
    } else {
      std::sort(cands.begin(), cands.end(), cmp_desc);
    }
  } else {
    std::sort(cands.begin(), cands.end(), cmp_desc);
  }

  const double max_x = val(cands[0]);
  if (!std::isfinite(max_x)) {
    return cands[0];
  }

  auto& w = weights_;
  w.resize(cands.size());
  double sum_w = 0.0;
  for (size_t i = 0; i < cands.size(); ++i) {
    double prob = std::exp((val(cands[i]) - max_x) / params_.temp);
    if (prob < params_.min_p) prob = 0.0;
    w[i] = prob;
    sum_w += prob;
  }
  if (sum_w <= 0.0 || !std::isfinite(sum_w)) {
    return cands[0];
  }

  // top_p cutoff: first index where cumsum >= top_p, inclusive (matching np.searchsorted(cumsum, top_p) + 1).
  double cum = 0.0;
  size_t cut = w.size();
  // The first 256 ranks used the ID-order denominator above. Repeating
  // top-p on that already truncated prefix would change the distribution.
  const bool already_cut = nucleus && cands.size() <= 256;
  for (size_t i = 0; !already_cut && i < w.size(); ++i) {
    cum += w[i] / sum_w;
    if (cum >= params_.top_p) {
      cut = i + 1;
      break;
    }
  }
  w.resize(cut);

  double cut_sum = 0.0;
  for (double p : w) cut_sum += p;
  if (cut_sum <= 0.0 || !std::isfinite(cut_sum)) {
    return cands[0];
  }

  std::uniform_real_distribution<double> u01(0.0, 1.0);
  double r = u01(rng_);
  double acc = 0.0;
  for (size_t i = 0; i + 1 < cut; ++i) {
    acc += w[i] / cut_sum;
    if (r < acc) return cands[i];
  }
  return cands[cut - 1];
}

namespace {

// Search only candidate ends with the same last token. Check the 16-token
// anchor before comparing a whole period (gram == 0) or a fixed-length gram.
int matching_suffix(const std::vector<int>& ids, int min_p, int max_p, int gram) {
  if (max_p < min_p) return 0;
  const int* end = ids.data() + ids.size();
  const int* stop = end - min_p;
  int nearest = 0;
  for (const int* it = end - 1 - max_p; it < stop; ++it) {
    it = std::find(it, stop, end[-1]);
    if (it == stop) break;
    if (!std::equal(end - 16, end, it - 15)) continue;
    const int p = static_cast<int>(end - 1 - it);
    const int len = gram ? gram : p;
    if (std::equal(end - len, end - 16, end - p - len)) nearest = p;
  }
  return nearest;
}

// Muse may split 0x1d8 into five IDs and 0x1dc into four. A counter is
// one wildcard for this check only. Keep its raw offsets for engine rewind.
std::string_view counter_piece(int id, char (&decimal)[3]);

struct Counter {
  int end = 0;
  int base = 0;
  uint64_t value = 0;
};

Counter read_counter(const std::vector<int>& ids, int begin) {
  char digits[20], decimal[3];
  int end = begin, base = 10;
  size_t used = 0;
  for (; end < static_cast<int>(ids.size()); ++end) {
    auto piece = counter_piece(ids[end], decimal);
    if (piece.empty()) break;
    if (piece.front() == 'x' || piece.front() == 'X') {
      if (base != 10 || used != 1 || digits[0] != '0') break;
      base = 16;
      used = 0;
      piece.remove_prefix(1); // also handles merged pieces like "xff"
    } else if (base == 10 && piece.front() > '9') {
      break; // never mask ordinary words like "a", "be", "def"
    }
    if (piece.size() > sizeof(digits) - used) return {};
    piece.copy(digits + used, piece.size());
    used += piece.size();
  }
  if (!used) return {};
  uint64_t value;
  const auto parsed = std::from_chars(digits, digits + used, value, base);
  if (parsed.ec != std::errc{} || parsed.ptr != digits + used) return {};
  return {end, base, value};
}

// The tool router emits "=self<|message|>" in out_ids, while plain
// generations can contain literal <thought> ... </thought> tags.
int thought_start(const std::vector<int>& ids) {
  const int n = static_cast<int>(ids.size());
  int start = n;
  for (int i = 0; i < n; ++i) {
    const int id = ids[i];
    if (id == 200023) { // <|message|>
      const bool self = i >= 1 && (ids[i-1] == 19669 || // "=self"
          (ids[i-1] == 2540 && (i == 1 || ids[i-2] == 41))); // split "=" "self"
      if (!self) return n;
      start = i + 1;
    } else if (is_stop_token(id)) {
      start = n;
    } else if (i >= 2 && (id == 42 || id == 460 || id == 2305 || id == 19700 ||
                          id == 59849 || id == 157198)) { // '>' with 0..5 newlines
      if (ids[i-2] == 26911 && ids[i-1] == 5587) start = i + 1; // "<th" "ought"
      if (ids[i-1] == 156037) { // "thought" after '<', ' <', or a closing tag
        start = (ids[i-2] == 40 || ids[i-2] == 440) ? i + 1 : n;
      }
    }
  }
  return start;
}

// A regular stride alone is common in real tables. Require the repeated
// unknown-value placeholder too, including Muse's merged " ?," token.
bool question_mark(int id) {
  switch (id) {
    case 43: case 1663: case 9296: case 16253: case 53269: case 77786:
    case 19509: case 48571: case 73697: // comma
    case 1044: case 8656: case 61303: case 139708: case 125585: case 188045: // newline
      return true;
    default: return false;
  }
}

bool has_placeholder(const int* begin, const int* end) {
  for (const int* it = begin; it < end; ++it) {
    if (!question_mark(*it)) continue;
    // A lone '?' before a word can be a question or a C++ conditional.
    // A split placeholder must instead end at a comma, newline or space.
    if (*it != 43 && *it != 1663) return true;
    if (it + 1 < end && (it[1] == 24 || it[1] == 198 || it[1] == 220)) return true;
  }
  return false;
}

struct CountingCycle {
  int period = 0;
  size_t keep = 0;
};

constexpr int kMinCountingPeriod = 3, kMaxCountingPeriod = 16;

CountingCycle counting_cycle(const std::vector<int>& ids) {
  constexpr int min_reps = 6, overshoot = 15;
  const int n = static_cast<int>(ids.size());
  if (n < min_reps * kMinCountingPeriod) return {};
  // At most one speculative batch past a completed period. Only inspect
  // the route and decode numbers after six markers in the trailing window.
  const int tail = std::max(0, n - 256); // six periods even with 20 split digits + 0x
  if (!has_placeholder(ids.data() + std::max(0, n - kMaxCountingPeriod - overshoot), ids.data() + n) ||
      std::count_if(ids.begin() + tail, ids.end(), question_mark) < min_reps) return {};
  const int start = std::max(tail, thought_start(ids));
  Counter prev;
  int reps = 1, pattern = 0, keep = 0;
  uint64_t step = 0;
  for (int i = start; i < n;) {
    const Counter cur = read_counter(ids, i);
    if (!cur.end) { ++i; continue; }
    const int gap = i - prev.end; // all nonnumeric IDs must match exactly
    if (prev.base == cur.base && cur.value > prev.value &&
        gap + 1 >= kMinCountingPeriod && gap + 1 <= kMaxCountingPeriod &&
        has_placeholder(ids.data() + prev.end, ids.data() + i)) {
      const uint64_t delta = cur.value - prev.value;
      if (reps >= 2 && step == delta && gap == keep - pattern &&
          std::equal(ids.begin() + pattern, ids.begin() + keep, ids.begin() + prev.end)) {
        ++reps;
      } else {
        reps = 2;
        step = delta;
        pattern = prev.end;
        keep = i; // ban the first token of the second number, not a changed digit
      }
      const int end = cur.end + gap;
      if (reps >= min_reps && end <= n && n - end <= overshoot &&
          std::equal(ids.begin() + pattern, ids.begin() + keep, ids.begin() + cur.end)) {
        return {gap + 1, static_cast<size_t>(keep)};
      }
    } else {
      reps = 1;
    }
    prev = cur;
    i = cur.end;
  }
  return {};
}

int exact_cycle(const std::vector<int>& ids) {
  const int n = static_cast<int>(ids.size());
  if (n < 36) return 0;
  const int max_p = std::min(80, n / 2);
  for (int p = 1; p <= max_p; ++p) {
    if (ids[n - 1] != ids[n - 1 - p]) continue;
    const int reps = (p <= 12) ? 4 : 3;
    const int span = std::max(36, p * reps);
    if (n >= span && std::equal(ids.data() + n - span, ids.data() + n - p,
                                ids.data() + n - span + p)) return p;
  }
  return matching_suffix(ids, 81, std::min(kMaxCyclePeriod, n / 2), 0);
}

} // namespace

int detect_cycle(const std::vector<int>& ids) {
  if (const int p = exact_cycle(ids)) return p;
  return counting_cycle(ids).period;
}

int detect_ngram_loop(const std::vector<int>& ids) {
  // Two disjoint runs. Even a 300-token paragraph crosses this threshold
  // before its last speculative batch, independent of the batch alignment.
  constexpr int kGram = 256;
  const int window = std::min(kMaxCyclePeriod, static_cast<int>(ids.size()));
  return matching_suffix(ids, kGram, window - kGram, kGram);
}

size_t cycle_rewind_target(const std::vector<int>& ids, int distance) {
  // A masked period is not a raw token distance. Reconstruct the boundary
  // only on escape, preserving the same exact-match precedence as detection.
  if (distance >= kMinCountingPeriod && distance <= kMaxCountingPeriod && !exact_cycle(ids)) {
    const auto loop = counting_cycle(ids);
    if (loop.period == distance) return loop.keep;
  }
  const size_t p = static_cast<size_t>(distance);
  size_t keep = ids.size();
  while (keep > p && ids[keep - 1] == ids[keep - 1 - p]) --keep;
  return keep;
}

namespace {

// detect_cycle receives IDs only. These tables come from Glimmer 1.5
// tokenizer.json model.vocab, just like the Muse stop and route IDs. No
// tokenizer construction, file I/O or allocations on the generation path.
std::string_view counter_piece(int id, char (&decimal)[3]) {
  // Decimal IDs in spelling order: 0..9, 00..99, 000..999.
  static constexpr uint16_t digits[] = {
    28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 412, 1761, 2974, 3167, 2468, 2253, 2561, 3022, 2834, 2961, 580,
    825, 738, 974, 981, 859, 923, 1087, 941, 656, 451, 1699, 1368, 1504, 1226, 963, 1742, 1704, 1675, 1813,
    1028, 2330, 1271, 1922, 2380, 2080, 2311, 2343, 2464, 2659, 1391, 4040, 3763, 4073, 2859, 2127, 3441,
    3299, 2768, 3302, 1175, 5219, 5023, 5229, 5179, 2742, 4329, 4104, 4238, 3933, 1642, 6670, 6561, 6536,
    1915, 3195, 3284, 3804, 3991, 4798, 2613, 7193, 6168, 7392, 7241, 2530, 5953, 3923, 4293, 6265, 1982,
    6879, 7090, 7236, 6601, 3681, 5181, 5448, 3442, 6189, 2310, 7572, 7290, 7850, 7897, 3461, 5411, 5128,
    4548, 1985, 1052, 6861, 11874, 13310, 17079, 13688, 20435, 19798, 21117, 23878, 12484, 18026, 20620,
    26542, 28181, 26152, 26788, 29251, 32922, 32695, 18921, 27869, 27474, 33084, 31790, 27626, 39371,
    39686, 38999, 39486, 22221, 33194, 33773, 26322, 40580, 37398, 42061, 41066, 43853, 38606, 24038,
    35927, 40645, 40477, 40725, 40548, 43212, 48024, 39923, 47541, 25131, 41742, 43543, 47772, 46942,
    43270, 46176, 50954, 46691, 49941, 28900, 42841, 35988, 48210, 41323, 48094, 46342, 50385, 52477,
    51897, 30281, 45293, 41095, 49254, 48718, 37480, 50271, 45942, 47251, 53553, 25107, 45260, 46803,
    44931, 53302, 45071, 53610, 51988, 47764, 55017, 33125, 47406, 48280, 46055, 52993, 50913, 49498,
    52111, 53222, 48474, 1135, 6169, 6368, 9859, 10035, 9133, 10840, 11176, 9105, 11025, 6539, 7901, 9815,
    12072, 12198, 10724, 12201, 12635, 13068, 12860, 5060, 11684, 12098, 7235, 13082, 8310, 13636, 10937,
    7325, 14336, 8552, 13336, 13348, 13714, 14587, 12571, 14186, 14935, 15309, 14919, 8371, 13944, 14375,
    14988, 12575, 14054, 16088, 15654, 15960, 15602, 4618, 14751, 14385, 14937, 15989, 14388, 15201, 16499,
    16535, 16214, 7851, 15520, 15030, 15515, 16102, 14401, 16224, 16089, 12844, 16320, 10581, 15742, 14755,
    16666, 16500, 12895, 15216, 15346, 14873, 14202, 6092, 12858, 13061, 13162, 12733, 11494, 11482, 11262,
    10576, 10185, 7083, 7284, 6363, 6749, 5948, 5969, 4867, 4002, 3153, 1990, 926, 703, 837, 11384, 12264,
    15259, 18751, 19001, 18182, 19970, 11413, 16881, 17003, 19861, 18360, 18238, 18557, 21486, 21856,
    22169, 11232, 19542, 15240, 20781, 18998, 16315, 22516, 22997, 22129, 22954, 13364, 19680, 19826,
    21422, 19414, 19944, 23736, 23482, 22515, 23637, 10968, 21936, 21100, 23151, 23266, 20091, 24391,
    23397, 24183, 23118, 6068, 22056, 20716, 21745, 21161, 5818, 6506, 25892, 23077, 25113, 15749, 25944,
    22883, 25845, 21462, 23173, 27077, 27278, 27817, 28315, 15381, 26759, 25655, 23926, 28723, 21803,
    28483, 27979, 28602, 28751, 15463, 24588, 27482, 26632, 29739, 24658, 28092, 28693, 25025, 28922,
    21011, 28814, 27940, 27610, 28986, 27243, 28590, 30111, 27176, 25492, 3813, 20084, 21966, 23117, 21517,
    23643, 23548, 25207, 25179, 27965, 18194, 24476, 21325, 26729, 27401, 24110, 25684, 29959, 29922,
    29007, 13579, 24234, 26067, 26957, 27586, 23325, 30287, 26245, 28653, 31395, 16818, 27378, 28932,
    12325, 30318, 27624, 29106, 29650, 30228, 29302, 20718, 28732, 29333, 28517, 29412, 22766, 29353,
    29966, 33803, 31754, 11123, 29373, 29738, 30747, 31509, 29394, 32622, 32610, 28022, 32822, 10037,
    31793, 33089, 31974, 29479, 16233, 32467, 34321, 32925, 34928, 22282, 32345, 33036, 31172, 32148,
    20171, 32528, 33122, 34108, 34993, 20137, 33605, 34408, 34942, 22356, 31290, 29393, 34915, 33925,
    34521, 24087, 35536, 35169, 27555, 33873, 33081, 33783, 36180, 35012, 30252, 4270, 15804, 26712, 24388,
    14857, 27432, 29724, 30810, 31192, 21435, 22901, 30728, 29699, 30943, 29695, 28785, 30929, 32552,
    35466, 33448, 19176, 31316, 29845, 33079, 32588, 26575, 34939, 37185, 31527, 30603, 22783, 33026,
    26892, 33088, 35496, 31137, 37118, 35436, 35980, 35730, 22709, 31886, 33178, 30078, 25085, 33506,
    39381, 38257, 34468, 38217, 13007, 34518, 35613, 32015, 34190, 33427, 19596, 37467, 37372, 38643,
    24704, 36176, 36304, 37602, 36585, 35023, 38352, 37280, 36907, 38780, 26569, 36514, 36378, 35738,
    37483, 31773, 36273, 38589, 38872, 38427, 17901, 37305, 38812, 37577, 36679, 33626, 38565, 40103,
    35756, 41441, 28450, 39464, 38636, 40143, 39301, 35448, 35418, 41732, 40281, 30280, 2932, 25533, 31288,
    31334, 31803, 29077, 34687, 37157, 34989, 25244, 24678, 32651, 14274, 37660, 37549, 32765, 35993,
    37926, 37166, 36135, 23228, 35952, 35311, 37941, 36311, 30354, 40788, 38856, 35679, 37782, 27689,
    35886, 35281, 36878, 40845, 37548, 36220, 34567, 40458, 40877, 24641, 37594, 40897, 35062, 38292,
    35895, 38947, 42359, 43364, 38745, 18060, 38693, 38808, 41351, 39062, 23128, 37246, 42200, 41646,
    36519, 23906, 40264, 33475, 42070, 40684, 37172, 41365, 34217, 40697, 42502, 27201, 35453, 39391,
    39053, 40294, 34998, 35035, 43211, 43558, 44952, 27429, 43072, 44205, 43073, 44010, 39182, 40253,
    40211, 41269, 39596, 32946, 45150, 28821, 42089, 43597, 39524, 43145, 39213, 43003, 36922, 5839, 31605,
    36070, 39063, 37358, 37203, 37421, 42851, 39139, 35325, 27795, 39228, 38193, 41884, 40082, 37679,
    39679, 38426, 40988, 42496, 27641, 32981, 37930, 43708, 40731, 23974, 41757, 42092, 42521, 43700,
    29245, 42029, 40361, 41978, 46164, 43157, 40786, 39390, 46350, 39789, 22596, 42943, 43312, 42262,
    35088, 37319, 45353, 44101, 41852, 45113, 18916, 41499, 42842, 40488, 42142, 30299, 40216, 45519,
    44865, 46572, 29043, 44848, 44877, 45986, 45461, 42375, 17597, 31348, 45871, 46707, 33673, 43069,
    40478, 45010, 45771, 38970, 45246, 46524, 36077, 44160, 27601, 47006, 46149, 45940, 43497, 42834,
    37948, 37950, 42394, 47774, 34053, 46983, 47591, 47059, 49394, 44943, 42004, 48950, 50756, 43180, 7996,
    36316, 41046, 39761, 40145, 41595, 45122, 38645, 42224, 46566, 32561, 41173, 40408, 43928, 41707,
    42384, 42989, 45974, 40234, 43138, 19510, 33100, 42699, 47110, 45580, 41727, 46349, 42027, 42231,
    42314, 33761, 47470, 43728, 46699, 44347, 43965, 44697, 35655, 32969, 47228, 32415, 45012, 47278,
    47060, 45087, 42103, 48188, 43544, 39130, 44871, 14858, 40486, 43596, 46245, 42626, 40844, 44960,
    42608, 47442, 48083, 29944, 47770, 43919, 48121, 45692, 37434, 49593, 42347, 30047, 46814, 33203,
    45993, 42691, 46063, 48382, 42849, 43755, 25522, 47328, 48878, 32814, 42880, 46335, 52238, 42820,
    43012, 46730, 42727, 51039, 30054, 37330, 50044, 44729, 48853, 52761, 48866, 48506, 46915, 49034,
    43040, 6290, 36226, 25110, 41301, 40710, 40544, 41900, 45043, 20849, 43499, 32162, 41893, 36418, 47053,
    40314, 44741, 41968, 46786, 41050, 32924, 31740, 40266, 40712, 47405, 46661, 40812, 39539, 51166,
    44162, 52831, 37016, 49769, 47333, 38972, 41192, 46387, 50382, 50053, 46805, 45683, 30817, 47047,
    49465, 33634, 46032, 45869, 44235, 50492, 45457, 52114, 20981, 49469, 47939, 49949, 46213, 44329,
    41089, 36741, 44233, 47199, 31231, 50541, 47730, 51507, 37097, 46195, 46386, 52757, 48885, 53013,
    32801, 47947, 49781, 48352, 48387, 31004, 45777, 47530, 49196, 46317, 31308, 51863, 46801, 50010,
    45962, 34533, 51699, 50086, 22941, 49123, 37425, 50624, 51389, 52815, 50849, 47121, 49212, 50894,
    50187, 44756, 9167, 36561, 40411, 43345, 46518, 44760, 41793, 44083, 48865, 39696, 34666, 34296, 42545,
    46260, 46133, 44496, 48053, 49762, 51833, 45984, 32090, 44041, 46375, 46057, 50851, 43082, 51415,
    54682, 47551, 49900, 37452, 48587, 50548, 50298, 49505, 45132, 48984, 44886, 49927, 48213, 36524,
    48225, 53242, 49042, 48595, 49159, 50293, 51896, 53570, 47039, 26863, 45482, 49005, 44875, 50770,
    50264, 51868, 52398, 52501, 50174, 25421, 47833, 48241, 50081, 53172, 47886, 46404, 49202, 48070,
    47662, 36954, 49666, 46939, 50494, 52056, 45108, 42720, 51623, 25560, 49063, 32596, 49389, 52545,
    47997, 46284, 47625, 52227, 41834, 47734, 47153, 30284, 45950, 44900, 44398, 48466, 38721, 37347,
    38348, 32748, 7406,
  };
  static constexpr auto by_id = [] {
    std::array<std::pair<uint16_t, uint16_t>, std::size(digits)> entries{};
    for (uint16_t i = 0; i < entries.size(); ++i) entries[i] = {digits[i], i};
    std::sort(entries.begin(), entries.end());
    return entries;
  }();
  if (id >= by_id.front().first && id <= by_id.back().first) {
    const auto it = std::lower_bound(by_id.begin(), by_id.end(), id,
                                     [](auto entry, int key) { return entry.first < key; });
    if (it->first == id) {
      int index = it->second;
      const int width = index < 10 ? 1 : index < 110 ? 2 : 3;
      index -= width == 1 ? 0 : width == 2 ? 10 : 110;
      for (int d = width - 1; d >= 0; --d, index /= 10) decimal[d] = char('0' + index % 10);
      return {decimal, static_cast<size_t>(width)};
    }
  }

  // The remaining pieces matching [xX]?[a-fA-F]*, sorted by token ID.
  struct HexPiece { int id; char text[17]; };
  static constexpr HexPiece hex[] = {
    {45,"A"}, {46,"B"}, {47,"C"}, {48,"D"}, {49,"E"}, {50,"F"}, {68,"X"}, {77,"a"}, {78,"b"}, {79,"c"},
    {80,"d"}, {81,"e"}, {82,"f"}, {100,"x"}, {303,"ed"}, {331,"ad"}, {361,"ce"}, {378,"ab"}, {399,"ac"},
    {454,"de"}, {620,"ff"}, {692,"cc"}, {701,"ec"}, {760,"ace"}, {1047,"add"}, {1077,"ade"}, {1140,"eb"},
    {1157,"ada"}, {1251,"def"}, {1264,"be"}, {1274,"dd"}, {1349,"ca"}, {1392,"ef"}, {1947,"ced"},
    {1959,"af"}, {2002,"DE"}, {2156,"face"}, {2177,"AC"}, {2292,"De"}, {2321,"AD"}, {2382,"da"},
    {2484,"ED"}, {2527,"fe"}, {2923,"AB"}, {2983,"Add"}, {3191,"ba"}, {3225,"ee"}, {3285,"Ad"},
    {3386,"acc"}, {3599,"ede"}, {3627,"FF"}, {3654,"Be"}, {3679,"df"}, {3722,"Ed"}, {3732,"bed"},
    {3761,"Def"}, {3892,"CC"}, {4194,"db"}, {4508,"CE"}, {5112,"cd"}, {5251,"fa"}, {5337,"FA"},
    {5436,"abe"}, {5491,"aff"}, {5531,"Acc"}, {5637,"DB"}, {5641,"bb"}, {5688,"EC"}, {5870,"DF"},
    {6086,"DA"}, {6194,"aa"}, {6285,"AA"}, {6330,"aba"}, {6407,"EE"}, {6656,"Dec"}, {6774,"ceed"},
    {7081,"Fe"}, {7409,"Ab"}, {7481,"bf"}, {7675,"ead"}, {7734,"CD"}, {8045,"CA"}, {8444,"eda"},
    {8659,"aca"}, {8709,"afe"}, {9937,"ACE"}, {9983,"BA"}, {10253,"FC"}, {10308,"DD"}, {10658,"BC"},
    {11182,"Ac"}, {11431,"ea"}, {11466,"dec"}, {12773,"feed"}, {12781,"DC"}, {12959,"EB"}, {13056,"dc"},
    {13344,"cf"}, {13367,"CF"}, {13373,"edef"}, {13843,"ded"}, {14226,"ffff"}, {14314,"AF"}, {14373,"ae"},
    {14527,"Db"}, {15478,"fd"}, {15641,"bc"}, {15970,"BB"}, {16467,"fc"}, {16774,"bd"}, {17592,"cb"},
    {17686,"deed"}, {17875,"abb"}, {17888,"BD"}, {18116,"EEE"}, {18448,"FFFF"}, {20088,"BE"},
    {20278,"Fac"}, {20591,"ACC"}, {21004,"FE"}, {22285,"CB"}, {22304,"fff"}, {22667,"Da"}, {23358,"abc"},
    {23758,"afa"}, {24465,"AE"}, {24635,"fb"}, {24939,"dbc"}, {24957,"eca"}, {25288,"aded"}, {25440,"bec"},
    {26527,"Ce"}, {26795,"fac"}, {27090,"abad"}, {27450,"ffe"}, {28719,"FD"}, {28767,"FB"}, {28884,"AAAA"},
    {28996,"eba"}, {29330,"ADD"}, {29426,"xe"}, {29586,"aced"}, {30617,"bad"}, {30729,"Face"},
    {31186,"DED"}, {31309,"Bad"}, {32042,"eff"}, {32100,"ebab"}, {32187,"bbe"}, {32231,"Bed"},
    {32742,"Ca"}, {32763,"ADA"}, {32811,"Deb"}, {33355,"efe"}, {33770,"Added"}, {33878,"adec"},
    {34271,"ABC"}, {34412,"Fee"}, {35488,"BF"}, {35611,"xff"}, {35615,"added"}, {36410,"Ba"},
    {36836,"cca"}, {37207,"EF"}, {37547,"aaaa"}, {37680,"xa"}, {38034,"DEF"}, {39021,"Feed"}, {39059,"EA"},
    {39602,"Af"}, {39873,"FACE"}, {40777,"cade"}, {41047,"fade"}, {41297,"xf"}, {41303,"dad"},
    {41376,"xc"}, {41691,"Fa"}, {41866,"ffffff"}, {42288,"CADE"}, {42906,"ebb"}, {43453,"edad"},
    {44746,"ece"}, {45311,"Feb"}, {47354,"cad"}, {47397,"adece"}, {47596,"caff"}, {47720,"dea"},
    {48256,"xb"}, {49043,"fab"}, {49135,"Dead"}, {49446,"FFFFFF"}, {49814,"BAB"}, {50326,"Aff"},
    {51436,"ccc"}, {51456,"xd"}, {52296,"beda"}, {52382,"deb"}, {52484,"fee"}, {52648,"ADC"},
    {53893,"AAA"}, {54139,"ACA"}, {54561,"Abb"}, {54955,"bee"}, {56926,"Cad"}, {58196,"Cd"},
    {58894,"Baca"}, {59573,"Cb"}, {59599,"cea"}, {61032,"DEC"}, {61129,"cccc"}, {61143,"edd"},
    {61324,"xffff"}, {61463,"CAD"}, {61480,"DBC"}, {61757,"aaa"}, {62557,"ECD"}, {62902,"eded"},
    {63489,"Eff"}, {64763,"CCC"}, {64867,"bef"}, {65089,"ebe"}, {66318,"FFF"}, {66898,"bab"},
    {68523,"CCCC"}, {68890,"XC"}, {69501,"Facade"}, {69981,"eeee"}, {70185,"adb"}, {70268,"adda"},
    {71589,"fed"}, {72498,"becca"}, {72719,"Fade"}, {72889,"dead"}, {73917,"ecd"}, {75410,"eee"},
    {76870,"aceae"}, {78391,"ABA"}, {79844,"AAAAAAAA"}, {80306,"ddd"}, {82103,"Fab"}, {82351,"CED"},
    {84715,"aaaaaaaa"}, {86998,"eed"}, {87616,"ffee"}, {88206,"ABB"}, {89312,"CDC"}, {90897,"adc"},
    {92512,"FFFFFFFF"}, {94045,"Cab"}, {94581,"Xd"}, {94817,"abd"}, {95547,"affe"}, {96087,"EEEE"},
    {96827,"Xe"}, {96985,"Ace"}, {97411,"dda"}, {97774,"ffa"}, {98918,"abcdef"}, {99174,"bac"},
    {99216,"efa"}, {99427,"Fd"}, {100922,"cab"}, {101423,"Cc"}, {103337,"dee"}, {103549,"Fed"},
    {104934,"ffffffff"}, {105153,"Ec"}, {105457,"dade"}, {105849,"AFE"}, {107203,"ADE"}, {108162,"dddd"},
    {109092,"aad"}, {109587,"Ef"}, {109999,"CAC"}, {110021,"Ada"}, {111326,"Cada"}, {111856,"CDF"},
    {112217,"Cabe"}, {112366,"CCA"}, {115419,"EDA"}, {116916,"Fc"}, {117182,"abab"}, {117594,"ABD"},
    {117860,"cdf"}, {117949,"AAC"}, {118517,"edade"}, {118729,"bbb"}, {121468,"BED"}, {121701,"acea"},
    {123169,"acca"}, {125086,"Bb"}, {125475,"beb"}, {126396,"ADAD"}, {126621,"cac"}, {128298,"EEDED"},
    {128300,"Bee"}, {128598,"adf"}, {128884,"XF"}, {129921,"cee"}, {130640,"BAD"}, {131793,"Eb"},
    {132619,"Dc"}, {133591,"XA"}, {133719,"faced"}, {133886,"Df"}, {134352,"BBBB"}, {134397,"ECE"},
    {134398,"cada"}, {134558,"ceeded"}, {134616,"Cf"}, {136177,"dab"}, {137416,"Bab"}, {137865,"caf"},
    {142012,"FDA"}, {142733,"XD"}, {142735,"cec"}, {143406,"Aa"}, {143435,"cef"}, {143624,"ceb"},
    {143743,"DAC"}, {143934,"CBA"}, {143963,"fdd"}, {144779,"abcd"}, {145405,"BCD"}, {145532,"EFF"},
    {146172,"xed"}, {146427,"cede"}, {148261,"XB"}, {148554,"bdd"}, {150728,"caa"}, {152000,"BBC"},
    {152788,"xfffffd"}, {152886,"daad"}, {153155,"bbbb"}, {153492,"CAAC"}, {153675,"faf"}, {154278,"Ee"},
    {154510,"xffffffff"}, {154654,"fec"}, {154721,"dff"}, {154917,"FAC"}, {154995,"dde"}, {155211,"Ae"},
    {155461,"Abd"}, {156035,"Bc"}, {156957,"ccd"}, {157236,"feb"}, {160558,"cdc"}, {161247,"acf"},
    {161631,"baa"}, {162146,"FFE"}, {162688,"ADED"}, {163277,"ecc"}, {163523,"Bd"}, {164293,"ABE"},
    {165436,"fad"}, {165492,"ffc"}, {165871,"Ced"}, {167086,"Fb"}, {167094,"ABCD"}, {168773,"efd"},
    {168929,"CCD"}, {169039,"BAC"}, {169431,"AEA"}, {170040,"CAF"}, {170164,"aec"}, {172016,"acd"},
    {172020,"ffd"}, {172820,"ffb"}, {173088,"ebd"}, {173428,"Dd"}, {173598,"aaaaaaaaaaaaaaaa"},
    {173816,"bea"}, {175507,"CFD"}, {176563,"bcc"}, {176660,"bfd"}, {177845,"BBB"}, {178501,"Debe"},
    {178878,"XE"}, {178957,"ADB"}, {179235,"afd"}, {179301,"AAAAAAAAAAAAAAAA"}, {179383,"cafe"},
    {179647,"CEE"}, {180279,"dac"}, {180519,"Edd"}, {181118,"AAAC"}, {181951,"Ea"}, {183264,"fdf"},
    {183465,"aac"}, {183586,"adea"}, {183667,"xec"}, {183871,"fcc"}, {185291,"cccccccc"}, {188488,"dae"},
    {189109,"eea"}, {189229,"bae"}, {189367,"fea"}, {190047,"edb"}, {190079,"Edad"}, {191317,"Bbb"},
    {193190,"CCEEDED"}, {193249,"DDDD"}, {193637,"dce"}, {194643,"AAF"}, {194921,"CCE"}, {195237,"cff"},
    {197413,"fce"}, {198810,"fef"},
  };
  const auto it = std::lower_bound(std::begin(hex), std::end(hex), id,
                                   [](const HexPiece& p, int key) { return p.id < key; });
  return it != std::end(hex) && it->id == id ? std::string_view(it->text) : std::string_view{};
}

} // namespace

} // namespace rdna4
