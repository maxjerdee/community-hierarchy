#include "diagnostics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace {

// Median of the non-NaN values (mean of the middle two for an even count); NaN
// if there are none.
double nan_median(std::vector<double> v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return std::isnan(x); }), v.end());
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

DiagnosticsResult summarise(const std::vector<Chains>& quantities) {
    DiagnosticsResult r;
    for (const auto& c : quantities) {
        r.ess_bulk.push_back(ess_bulk(c));
        r.rhat.push_back(rhat(c));
    }
    return r;
}

}  // namespace

Chains chains_of(const FitResult& result, double (*get)(const SampleState&)) {
    std::map<int, std::vector<double>> by_chain;
    for (const auto& s : result.samples()) by_chain[s.chain_id].push_back(get(s));
    std::size_t len = std::numeric_limits<std::size_t>::max();
    for (const auto& kv : by_chain) len = std::min(len, kv.second.size());
    Chains out;
    for (auto& kv : by_chain)
        out.emplace_back(kv.second.begin(), kv.second.begin() + static_cast<std::ptrdiff_t>(len));
    return out;
}

DiagnosticsResult network_diagnostics(const FitResult& result) {
    std::vector<Chains> q;
    std::vector<std::string> names;
    names.push_back("H_A_b");
    q.push_back(chains_of(result, [](const SampleState& s) { return s.H_A_b; }));
    for (const auto& p : network_parameters()) {
        names.push_back(p.name);
        q.push_back(chains_of(result, p.get));
    }
    const DiagnosticsResult params = summarise(q);
    const DiagnosticsResult scores = score_diagnostics(result, true);

    DiagnosticsResult r;
    r.quantity.push_back("relative_scores_median");
    r.ess_bulk.push_back(nan_median(scores.ess_bulk));
    r.rhat.push_back(nan_median(scores.rhat));
    r.quantity.insert(r.quantity.end(), names.begin(), names.end());
    r.ess_bulk.insert(r.ess_bulk.end(), params.ess_bulk.begin(), params.ess_bulk.end());
    r.rhat.insert(r.rhat.end(), params.rhat.begin(), params.rhat.end());
    r.num_samples = q.empty() || q.front().empty()
                        ? 0
                        : static_cast<int>(q.front().size() * q.front().front().size());
    return r;
}

DiagnosticsResult score_diagnostics(const FitResult& result, bool relative) {
    const int n = result.num_nodes();
    std::map<int, std::vector<const SampleState*>> by_chain;
    for (const auto& s : result.samples()) by_chain[s.chain_id].push_back(&s);
    std::size_t len = std::numeric_limits<std::size_t>::max();
    for (const auto& kv : by_chain) len = std::min(len, kv.second.size());
    if (by_chain.empty()) len = 0;
    std::vector<Chains> q(static_cast<std::size_t>(n),
                          Chains(by_chain.size(), std::vector<double>(len)));
    std::size_t m = 0;
    for (const auto& kv : by_chain) {
        for (std::size_t t = 0; t < len; ++t) {
            const auto& scores = kv.second[t]->scores;
            double shift = 0.0;
            if (relative) {
                for (double v : scores) shift += v;
                shift /= n;
            }
            for (int i = 0; i < n; ++i) q[i][m][t] = scores[i] - shift;
        }
        ++m;
    }
    return summarise(q);
}
