// The convergence diagnostics of a fit, shared by every binding: the bulk ESS and
// R-hat (mcmc_diagnostics.h) of its parameters, its partition and its scores.

#ifndef DIAGNOSTICS_H
#define DIAGNOSTICS_H

#include <string>
#include <vector>

#include "fit_result.h"
#include "mcmc_diagnostics.h"

// One quantity's draws from a fit, by chain (samples are stored chain by chain),
// each chain truncated to the length of the shortest.
Chains chains_of(const FitResult& result, double (*get)(const SampleState&));

struct DiagnosticsResult {
    std::vector<std::string> quantity;
    std::vector<double> ess_bulk, rhat;
    // Draws the statistics use: chains truncated to the shortest, times the
    // number of chains (network_diagnostics only).
    int num_samples = 0;
};

// Rows: relative_scores_median (the median over nodes of the statistics of each
// score minus the mean score of its sample, see score_diagnostics), H_A_b (the
// description length of the partition), then the network-level parameters
// (network_parameters(), fit_result.h).
DiagnosticsResult network_diagnostics(const FitResult& result);

// One entry per node (quantity is empty).  relative: of each score minus the mean
// score of its sample.  The mean level of the scores is pinned only by their prior
// and wanders slowly; the differences, which every prediction uses, mix faster.
DiagnosticsResult score_diagnostics(const FitResult& result, bool relative);

#endif  // DIAGNOSTICS_H
