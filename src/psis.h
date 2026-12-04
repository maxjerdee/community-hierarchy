// Pareto-smoothed importance sampling (PSIS; Vehtari, Gelman and Gabry 2017,
// Stat. Comput. 27:1413), as in ArviZ's psislw and R's loo package.
//
// Model-free: needs only the standard library, so it can be copied into another
// sampler as it is.  Given one log importance ratio per posterior sample (for
// leave-one-out: minus that sample's log-likelihood of the left-out data), it
// smooths the largest ratios and returns normalised log weights.

#ifndef PSIS_H
#define PSIS_H

#include <vector>

struct PsisResult {
    std::vector<double> log_weights;  // smoothed and normalised: logsumexp = 0
    double pareto_k;                  // shape of the fitted tail; inf if not fitted
};

// PSIS of one vector of log importance ratios (one per sample), ported from ArviZ
// 0.23 (arviz.stats.psislw): the largest ceil(min(S / 5, 3 sqrt(S / r_eff))) ratios
// are replaced by the quantiles of a generalised Pareto distribution fitted to them
// (Zhang and Stephens 2009, Technometrics 51:316, with the weakly informative prior
// on k of Vehtari et al.), and capped at the largest raw ratio.
PsisResult psis(std::vector<double> log_ratios, double r_eff = 1.0);

#endif  // PSIS_H
