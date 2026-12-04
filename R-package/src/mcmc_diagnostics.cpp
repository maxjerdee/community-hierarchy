// See mcmc_diagnostics.h.

#include "mcmc_diagnostics.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "distributions.h"  // gaussian_inv_cdf

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The first and the last half of every chain (the middle draw of an odd chain is
// dropped).
Chains split(const Chains& x) {
    Chains out;
    for (const auto& c : x) {
        const std::size_t h = c.size() / 2;
        out.emplace_back(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(h));
    }
    for (const auto& c : x) {
        const std::size_t h = c.size() / 2;
        out.emplace_back(c.end() - static_cast<std::ptrdiff_t>(h), c.end());
    }
    return out;
}

// Convert ranks to z-scores following Blom 1958: z = Phi^{-1}((rank - 3/8) / (S + 1/4)).
Chains z_scale(Chains x) {
    std::vector<std::pair<double, std::pair<std::size_t, std::size_t>>> all; // Sort into ranks
    for (std::size_t m = 0; m < x.size(); ++m)
        for (std::size_t t = 0; t < x[m].size(); ++t) all.push_back({x[m][t], {m, t}});
    std::sort(all.begin(), all.end());
    const double S = static_cast<double>(all.size());
    for (std::size_t i = 0; i < all.size();) {
        std::size_t j = i;
        while (j + 1 < all.size() && all[j + 1].first == all[i].first) ++j;
        const double rank = 0.5 * static_cast<double>(i + j) + 1.0;
        const double z = gaussian_inv_cdf((rank - 0.375) / (S + 0.25), 0.0, 1.0);
        for (std::size_t k = i; k <= j; ++k) x[all[k].second.first][all[k].second.second] = z;
        i = j + 1;
    }
    return x;
}

double mean(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

double var(const std::vector<double>& v) {  // ddof = 1
    const double m = mean(v);
    double s = 0.0;
    for (double x : v) s += (x - m) * (x - m);
    return s / static_cast<double>(v.size() - 1);
}

// Effective sample size of equal-length chains (arviz _ess): Geyer's initial
// positive then initial monotone sequence of the multi-chain autocorrelation.
double ess(const Chains& x) {
    const int M = static_cast<int>(x.size());
    const int N = static_cast<int>(x[0].size());
    double lo = x[0][0], hi = x[0][0];
    for (const auto& c : x)
        for (double v : c) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    if (hi - lo < 1e-15) return static_cast<double>(M) * N;  // numpy finfo(float).resolution

    std::vector<double> chain_mean(static_cast<std::size_t>(M));
    for (int m = 0; m < M; ++m) chain_mean[m] = mean(x[m]);
    auto acov = [&](int lag) {  // mean over chains of the biased autocovariance
        double s = 0.0;
        for (int m = 0; m < M; ++m) {
            double a = 0.0;
            for (int t = 0; t + lag < N; ++t)
                a += (x[m][t] - chain_mean[m]) * (x[m][t + lag] - chain_mean[m]);
            s += a / N;
        }
        return s / M;
    };
    const double mean_var = acov(0) * N / (N - 1.0);
    double var_plus = mean_var * (N - 1.0) / N;
    if (M > 1) var_plus += var(chain_mean);
    auto rho = [&](int lag) { return 1.0 - (mean_var - acov(lag)) / var_plus; };

    std::vector<double> r(static_cast<std::size_t>(N), 0.0);
    double even = 1.0, odd = rho(1);
    r[0] = even;
    r[1] = odd;
    int t = 1;
    while (t < N - 3 && even + odd > 0.0) {
        even = rho(t + 1);
        odd = rho(t + 2);
        if (even + odd >= 0.0) {
            r[t + 1] = even;
            r[t + 2] = odd;
        }
        t += 2;
    }
    const int max_t = t - 2;
    if (even > 0.0) r[max_t + 1] = even;
    for (int k = 1; k <= max_t - 2; k += 2)
        if (r[k + 1] + r[k + 2] > r[k - 1] + r[k]) r[k + 1] = r[k + 2] = 0.5 * (r[k - 1] + r[k]);
    double tau = -1.0;
    for (int k = 0; k <= max_t; ++k) tau += 2.0 * r[k];
    if (max_t + 1 < N) tau += r[max_t + 1];
    const double S = static_cast<double>(M) * N;
    tau = std::max(tau, 1.0 / std::log10(S));
    for (double v : r)
        if (std::isnan(v)) return kNaN;
    return S / tau;
}

// Split R-hat of chains that are already split (arviz _rhat).
double rhat_split(const Chains& x) {
    const double N = static_cast<double>(x[0].size());
    std::vector<double> chain_mean, chain_var;
    for (const auto& c : x) {
        chain_mean.push_back(mean(c));
        chain_var.push_back(var(c));
    }
    const double between = N * var(chain_mean);
    const double within = mean(chain_var);
    return std::sqrt((between / within + N - 1.0) / N);
}

}  // namespace

double ess_bulk(const Chains& x) {
    // Undefined without a chain, with a chain of fewer than 4 draws (its two halves
    // need 2 draws each for a variance) or with a NaN draw.
    if (x.empty() || std::any_of(x.begin(), x.end(), [](const std::vector<double>& c) {
            return c.size() < 4 ||
                   std::any_of(c.begin(), c.end(), [](double v) { return std::isnan(v); });
        }))
        return kNaN;
    return ess(z_scale(split(x)));
}

double rhat(const Chains& x) {
    // Undefined with fewer than 2 chains (it compares chains), with a chain of fewer
    // than 4 draws (its two halves need 2 draws each for a variance) or with a NaN
    // draw.
    if (x.size() < 2 || std::any_of(x.begin(), x.end(), [](const std::vector<double>& c) {
            return c.size() < 4 ||
                   std::any_of(c.begin(), c.end(), [](double v) { return std::isnan(v); });
        }))
        return kNaN;
    const Chains s = split(x);
    std::vector<double> all;  // the median of all the draws (none is NaN, checked above)
    for (const auto& c : s) all.insert(all.end(), c.begin(), c.end());
    std::sort(all.begin(), all.end());
    const std::size_t mid = all.size() / 2;
    const double med = all.size() % 2 ? all[mid] : 0.5 * (all[mid - 1] + all[mid]);
    Chains folded = s;
    for (auto& c : folded)
        for (double& v : c) v = std::abs(v - med);
    return std::max(rhat_split(z_scale(s)), rhat_split(z_scale(folded)));
}
