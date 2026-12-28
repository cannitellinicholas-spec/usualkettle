// UsualKettle | two-stage output head. Stage 1 streams a 2-bit copy of every row (existing R8K4 kernel). Stage 2 reads
// exact rows only where they can still win. Branch and bound: the shortlist grows until no unread row can beat the best.
//   bound:  |w_r.h - c_r.h| <= z * ||w_r - c_r|| * ||h|| / sqrt(K)
// This is a z-sigma bound for incoherent (rotated or near-Gaussian) errors, not a worst-case Cauchy-Schwarz proof.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>
namespace kettle {
struct HeadPick { int token = -1; float logit = -INFINITY; int rows_read = 0; bool certified = false; };
template <class Exact>
HeadPick two_stage_argmax(std::span<const float> coarse, std::span<const float> enorm, float hnorm, int K, Exact exact, std::vector<int>& idx, float z = 6.f, int first = 32, int max_rows = 4096) {
  const int V = int(coarse.size()); const float q = z * hnorm / std::sqrt(float(K)); HeadPick p; idx.resize(size_t(V));
  for (int i = 0; i < V; ++i) idx[size_t(i)] = i;
  auto ub = [&](int r) { return coarse[size_t(r)] + q * enorm[size_t(r)]; };
  auto read = [&](int r) { const float l = exact(r); ++p.rows_read; if (l > p.logit) { p.logit = l; p.token = r; } };
  first = std::min(first, V); std::nth_element(idx.begin(), idx.begin() + first - 1, idx.end(), [&](int a, int b) { return ub(a) > ub(b); });
  for (int i = 0; i < first; ++i) read(idx[size_t(i)]);
  int n = 0; for (int i = first; i < V; ++i) if (ub(idx[size_t(i)]) > p.logit) idx[size_t(first + n++)] = idx[size_t(i)];
  p.certified = n <= max_rows - first; for (int i = 0; i < std::min(n, max_rows - first); ++i) read(idx[size_t(first + i)]);
  return p;                       // !certified -> caller falls back to the full exact head
}
// Grammar-first greedy decoding only. The caller must provide the complete
// legal set and exact final scores (including any per-token transforms).
// An unconstrained shortlist cannot certify the best *legal* token. On
// !certified use the full exact grammar path, never the unconstrained winner.
inline constexpr int kMaskedHeadMaxRows = 256;

// A callback cannot expose its vocabulary bound. Supply the actual row count
// or use the span overload below. Reject the entire mask before scoring if any
// ID is invalid or its unique row count exceeds the budget.
template <class Exact>
[[nodiscard]] HeadPick masked_argmax(std::span<const int> allowed, std::size_t vocab_size,
                                     Exact exact, int max_rows = kMaskedHeadMaxRows) {
    if (allowed.empty() || vocab_size == 0 || vocab_size > std::numeric_limits<int>::max()
            || max_rows <= 0 || max_rows > kMaskedHeadMaxRows) {
        return {};
    }

    // Keep the bounded set in token order, including when the caller supplied
    // repeated IDs. The first row wins equal scores, including signed zero.
    std::array<int, kMaskedHeadMaxRows> ids;
    auto end = ids.begin();
    for (int id : allowed) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab_size) return {};
        auto pos = std::lower_bound(ids.begin(), end, id);
        if (pos != end && *pos == id) continue;
        if (end - ids.begin() == max_rows) return {};
        std::move_backward(pos, end, end + 1);
        *pos = id;
        ++end;
    }

    HeadPick pick;
    for (auto it = ids.begin(); it != end; ++it) {
        const float score = exact(*it);
        ++pick.rows_read;
        if (!std::isfinite(score)) return {-1, -INFINITY, pick.rows_read, false};
        if (score > pick.logit) {
            pick.logit = score;
            pick.token = *it;
        }
    }
    pick.certified = true;
    return pick;
}

[[nodiscard]] inline HeadPick masked_argmax(std::span<const int> allowed, std::span<const float> logits,
                                            int max_rows = kMaskedHeadMaxRows) {
    return masked_argmax(allowed, logits.size(),
                         [logits](int id) { return logits[static_cast<std::size_t>(id)]; }, max_rows);
}
} // namespace kettle
