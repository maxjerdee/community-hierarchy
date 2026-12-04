// MCMC convergence diagnostics: the rank-normalised bulk
// effective sample size and R-hat of Vehtari, Gelman, Simpson, Carpenter and
// Buerkner (2021, Bayesian Analysis 16:667), ported from ArviZ 0.23
// (arviz.stats.diagnostics: ess(method="bulk"), rhat(method="rank")).
//
// In plain terms.  Successive MCMC samples are correlated, so S samples carry less
// information than S independent draws would; the effective sample size (ESS) is
// the number of independent draws they are worth.  It is S / tau, tau the
// integrated autocorrelation time: 1 + 2 * (sum of the autocorrelations at lags
// 1, 2, ...), the sum cut off where the estimates turn to noise (Geyer's initial
// monotone sequence).  "Bulk": before that, each chain is split into its two
// halves (so a chain that drifts looks like two chains that disagree), and all the
// draws are replaced by the normal scores of their ranks (so the result does not
// depend on heavy tails or on the scale of the quantity).  The autocorrelations
// are computed across all the half-chains together, so chains that sit in
// different places lower the ESS as well as slow mixing within a chain.  R-hat
// compares the spread between the half-chains with the spread within them; near 1
// (below ~1.01) when they agree.
//
// Model-free: needs only the standard library and distributions.h (for the normal
// quantile), so it can be copied into another sampler as it is.

#ifndef MCMC_DIAGNOSTICS_H
#define MCMC_DIAGNOSTICS_H

#include <vector>

// The draws of one quantity, one vector per chain, all of the same length.
using Chains = std::vector<std::vector<double>>;

// Each chain is split in half, the pooled halves are rank-normalised, and the
// effective sample size is Geyer's initial-monotone-sequence estimate over all the
// halves.  NaN with fewer than 4 draws per chain; the number of draws if they are
// all equal.
double ess_bulk(const Chains& chains);
// The larger of the split R-hat of the rank-normalised draws and of their distance
// from the median.  NaN with fewer than 2 chains or 4 draws per chain, or when
// the draws are all equal.
double rhat(const Chains& chains);

#endif  // MCMC_DIAGNOSTICS_H
