#pragma once
// Speculative sampling acceptance for chained drafts (header-only; qwen_worker, qwen_batch_tests).
// Drafts d[0..k) were drawn from the draft distributions q[t] (q[t] conditioned on d[0..t)); the target
// distributions p[0..k] come from one verify pass (p[t] conditioned on last + d[0..t)). Position t:
// accept d[t] with probability min(1, p[t](d) / q[t](d)); at the first rejection emit a token drawn
// from the residual norm(max(0, p[t] - q[t])) and stop; if all k are accepted emit a bonus token drawn
// from p[k]. The emitted tokens are distributed exactly as k+1 (or fewer) draws from the target model
// (Leviathan et al. 2023, applied per position). Greedy (p one-hot): longest exact-match prefix + the
// target's token at the first mismatch (or the bonus).
#include <algorithm>
#include <random>
#include <utility>
#include <vector>

namespace behemoth {

using SpecDist = std::vector<std::pair<int, double>>;  // (token, probability), probabilities sum to 1

inline double spec_prob(const SpecDist &d, int id) {
    for (auto &e : d)
        if (e.first == id) return e.second;
    return 0.0;
}
inline int spec_draw(const SpecDist &d, std::mt19937_64 &rng) {
    double tot = 0;
    for (auto &e : d) tot += e.second;
    double u = std::uniform_real_distribution<double>(0, tot)(rng);
    for (auto &e : d) {
        u -= e.second;
        if (u <= 0) return e.first;
    }
    return d.back().first;
}
// Returns the number j of accepted drafts; out <- the j + 1 emitted tokens (j drafts + residual / bonus).
// ok_depth (optional, size k): 1 where draft t was examined and accepted, 0 examined and rejected, -1 not
// examined (after a rejection).
inline int spec_verify(const std::vector<SpecDist> &p, const std::vector<int> &d, const std::vector<SpecDist> &q,
                       bool greedy, std::mt19937_64 &rng, std::vector<int> &out, std::vector<int> *ok_depth = nullptr) {
    const int k = int(d.size());
    out.clear();
    if (ok_depth) ok_depth->assign(size_t(k), -1);
    for (int t = 0; t < k; ++t) {
        const SpecDist &pt = p[size_t(t)], &qt = q[size_t(t)];
        bool ok;
        if (greedy) ok = pt[0].first == d[size_t(t)];
        else ok = std::uniform_real_distribution<double>(0, 1)(rng) <
                  std::min(1.0, spec_prob(pt, d[size_t(t)]) / std::max(spec_prob(qt, d[size_t(t)]), 1e-300));
        if (ok_depth) (*ok_depth)[size_t(t)] = ok ? 1 : 0;
        if (ok) {
            out.push_back(d[size_t(t)]);
            continue;
        }
        if (greedy) {
            out.push_back(pt[0].first);
        } else {
            SpecDist res;  // residual max(0, p - q)
            for (auto &e : pt) {
                const double v = e.second - spec_prob(qt, e.first);
                if (v > 0) res.push_back({e.first, v});
            }
            out.push_back(spec_draw(res.empty() ? pt : res, rng));
        }
        return t;
    }
    out.push_back(greedy ? p[size_t(k)][0].first : spec_draw(p[size_t(k)], rng));
    return k;
}

}  // namespace behemoth
