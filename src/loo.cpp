#include "loo.h"

#include "distributions.h"  // log_sum_exp
#include "helpers.h"        // davidson_log_z

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

DirectionLooResult direction_loo(const FitResult& result, const std::vector<int>& a,
                                 const std::vector<int>& b, const std::vector<bool>& draw,
                                 const std::vector<double>& weight, double r_eff,
                                 bool predict_neutral) {
    const std::size_t m = a.size();
    if (b.size() != m || draw.size() != m || weight.size() != m)
        throw std::invalid_argument(
            "direction_loo: a, b, draw and weight must have the same length");
    const int n = result.num_nodes();
    for (std::size_t i = 0; i < m; ++i)
        if (a[i] < 0 || a[i] >= n || b[i] < 0 || b[i] >= n || a[i] == b[i])
            throw std::out_of_range("direction_loo: interaction " + std::to_string(i) +
                                    " has a node index outside [0, " + std::to_string(n) +
                                    ") or a self-loop");
    const auto& samples = result.samples();
    const std::size_t S = samples.size();
    if (S == 0) throw std::invalid_argument("direction_loo: the fit has no samples");

    DirectionLooResult out;
    out.elpd.resize(m);
    out.pareto_k.resize(m);
    out.p_win.resize(m);
    std::vector<double> ll(S), neg(S);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t i = 0; i < m; ++i) {
        if (!predict_neutral && draw[i]) {  // draws are not predicted
            out.elpd[i] = out.pareto_k[i] = out.p_win[i] = nan;
            continue;
        }
        for (std::size_t s = 0; s < S; ++s) {
            const double sa = samples[s].scores[a[i]], sb = samples[s].scores[b[i]];
            if (predict_neutral) {
                const double log_nu = std::log(samples[s].draws_parameter);
                const double log_outcome = draw[i] ? davidson_log_draw(sa, sb, log_nu) : sa;
                ll[s] = weight[i] * (log_outcome - davidson_log_z(sa, sb, log_nu));
            } else {
                // log of the Bradley-Terry probability e^{sa} / (e^{sa} + e^{sb}): the
                // Davidson model without draws (log nu = -inf), as in
                // FitResult::direction_probabilities
                ll[s] = weight[i] *
                        (sa - davidson_log_z(sa, sb, -std::numeric_limits<double>::infinity()));
            }
            neg[s] = -ll[s];
        }
        PsisResult r = psis(neg, r_eff);
        std::vector<double> lw(S);
        double p = 0.0;
        for (std::size_t s = 0; s < S; ++s) {
            lw[s] = r.log_weights[s] + ll[s];
            const double d = samples[s].scores[a[i]] - samples[s].scores[b[i]];
            p += std::exp(r.log_weights[s]) / (1.0 + std::exp(-d));
        }
        out.elpd[i] = log_sum_exp(lw);
        out.pareto_k[i] = r.pareto_k;
        out.p_win[i] = draw[i] ? nan : p;
    }
    return out;
}
