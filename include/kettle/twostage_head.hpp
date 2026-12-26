// UsualKettle | two-stage output head. Stage 1 streams a 2-bit copy of every row (existing R8K4 kernel). Stage 2 reads
// exact rows only where they can still win. Branch and bound: the shortlist grows until no unread row can beat the best.
//   bound:  |w_r.h - c_r.h| <= z * ||w_r - c_r|| * ||h|| / sqrt(K)
// This is a z-sigma bound for incoherent (rotated or near-Gaussian) errors, not a worst-case Cauchy-Schwarz proof.
#pragma once
#include <algorithm>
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
// Grammar mode (coop_ring): if the mask leaves few tokens, skip stage 1 completely.
template <class Exact> HeadPick masked_argmax(std::span<const int> allowed, Exact exact) { HeadPick p; p.certified = true; for (int r : allowed) { const float l = exact(r); ++p.rows_read; if (l > p.logit) { p.logit = l; p.token = r; } } return p; }
} // namespace kettle
