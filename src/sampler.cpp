#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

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
  if (!v->is_number()) {
    throw std::invalid_argument("Invalid Muse sampling parameters");
  }
  return static_cast<int>(v->as_int());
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
        p.penalty > 0.0)) {
    throw std::invalid_argument("Invalid Muse sampling parameters");
  }
  return p;
}

Sampler::Sampler(const SamplerParams& params)
    : params_(params),
      rng_(params.has_seed ? params.seed : std::random_device{}()) {}

int Sampler::pick(const float* scores,
                  int vocab,
                  const std::vector<int>& history,
                  const std::vector<int>* allowed_ids,
                  int avoid) {
  if (vocab <= 0 || !scores) {
    throw std::invalid_argument("Sampler::pick requires positive vocab and non-null scores");
  }

  const bool has_penalties =
      (params_.frequency != 0.0 || params_.presence != 0.0 || params_.penalty != 1.0);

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

  work_.resize(static_cast<size_t>(vocab));
  for (int i = 0; i < vocab; ++i) {
    work_[i] = static_cast<double>(scores[i]);
  }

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

  // Build candidate index list.
  std::vector<int> cands;
  if (allowed_ids) {
    cands.reserve(allowed_ids->size());
    for (int id : *allowed_ids) {
      if (id >= 0 && id < vocab && id != avoid) {
        cands.push_back(id);
      }
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    if (cands.empty()) {
      // Fallback if allowed_ids yielded no valid candidate.
      cands.resize(static_cast<size_t>(vocab));
      std::iota(cands.begin(), cands.end(), 0);
    }
  }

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
    double best_val = work_[best_id];
    for (size_t i = 1; i < cands.size(); ++i) {
      int id = cands[i];
      if (work_[id] > best_val) {
        best_val = work_[id];
        best_id = id;
      }
    }
    return best_id;
  }

  if (!allowed_ids) {
    cands.resize(static_cast<size_t>(vocab));
    std::iota(cands.begin(), cands.end(), 0);
  }

  auto cmp_desc = [&](int a, int b) {
    if (work_[a] != work_[b]) return work_[a] > work_[b];
    return a < b;
  };

  if (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < cands.size()) {
    const size_t k = static_cast<size_t>(params_.top_k);
    std::nth_element(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k), cands.end(), cmp_desc);
    cands.resize(k);
  }
  std::sort(cands.begin(), cands.end(), cmp_desc);

  const double max_x = work_[cands[0]];
  if (!std::isfinite(max_x)) {
    return cands[0];
  }

  std::vector<double> w(cands.size());
  double sum_w = 0.0;
  for (size_t i = 0; i < cands.size(); ++i) {
    double prob = std::exp((work_[cands[i]] - max_x) / params_.temp);
    if (prob < params_.min_p) prob = 0.0;
    w[i] = prob;
    sum_w += prob;
  }
  if (sum_w <= 0.0 || !std::isfinite(sum_w)) {
    return cands[0];
  }
  for (double& p : w) p /= sum_w;

  // top_p cutoff: first index where cumsum >= top_p, inclusive (matching np.searchsorted(cumsum, top_p) + 1).
  double cum = 0.0;
  size_t cut = w.size();
  for (size_t i = 0; i < w.size(); ++i) {
    cum += w[i];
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
  for (double& p : w) p /= cut_sum;

  std::uniform_real_distribution<double> u01(0.0, 1.0);
  double r = u01(rng_);
  double acc = 0.0;
  for (size_t i = 0; i + 1 < cut; ++i) {
    acc += w[i];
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

} // namespace

int detect_cycle(const std::vector<int>& ids) {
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

int detect_ngram_loop(const std::vector<int>& ids) {
  // Two disjoint runs. Even a 300-token paragraph crosses this threshold
  // before its last speculative batch, independent of the batch alignment.
  constexpr int kGram = 256;
  const int window = std::min(kMaxCyclePeriod, static_cast<int>(ids.size()));
  return matching_suffix(ids, kGram, window - kGram, kGram);
}

size_t cycle_rewind_target(const std::vector<int>& ids, int distance) {
  const size_t p = static_cast<size_t>(distance);
  size_t keep = ids.size();
  while (keep > p && ids[keep - 1] == ids[keep - 1 - p]) --keep;
  return keep;
}

} // namespace rdna4
