#include "MCMC_core.h"
#include "globals.h"
#include "distributions.h"
#include "helpers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <string>

/**
 * propose_move: Select and execute one random MCMC proposal.
 *
 * The move type is drawn with the (state-independent) weights set in MCMC_sweep:
 * - single_site_move:   block-informed single-node move, Peixoto 2020 Eq. 15 (weight n)
 * - merge/split/merge_split_move: collective partition moves (MCMC_merge_split.cpp;
 *                       weight MERGE_SPLIT_WEIGHT each, see globals.h)
 * - score_move:         update one node's hierarchy score (weight n)
 * - parameter_move:     update one continuous parameter
 *                       (weight PARAMETER_MOVE_WEIGHT x # free parameters)
 * The group-score shift is not drawn here: MCMC_sweep ends every sweep with one
 * shift per group.
 */
void MCMC::propose_move() {
    double p = uniform_random(rng);
    double cumulative_weight = 0.0;
    double total_weight = 0.0;

    for (const auto& [proposal_type, weight] : proposal_weights) {
        total_weight += weight;
    }

    for (const auto& [proposal_type, weight] : proposal_weights) {
        cumulative_weight += weight;
        if (p < cumulative_weight / total_weight) {
            if (proposal_type == "single_site_move") {
                propose_single_site_move();
            } else if (proposal_type == "parameter_move") {
                propose_parameter_move();
            } else if (proposal_type == "score_move") {
                propose_score_move();
            } else if (proposal_type == "merge_move") {
                propose_merge_move();
            } else if (proposal_type == "split_move") {
                propose_split_move();
            } else if (proposal_type == "merge_split_move") {
                propose_merge_split_move();
            }

            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Block-informed partition proposals (Peixoto 2020, Phys. Rev. E 102, 012305;
// the graph-tool defaults).  Neighbours are neighbors_com (the graph that drives
// the groups), sorted by node id, so the draws are the same on every platform.
// ---------------------------------------------------------------------------

// Eq. 14: P_e(g | i, b) = sum_t (k_i^t / k_i) (e_tg + c) / (e_t + c B), with k_i^t
// the number of i's (non-self) neighbours in group t.  Isolated nodes: uniform.
// Binary edge counts, as graph-tool, also for the weighted SBM.
double MCMC::proposal_block_edges(int t, int g) const {
    return static_cast<double>(edge_counts[t][g]);
}

double MCMC::proposal_block_degree(int t) const {
    return static_cast<double>(edge_counts_sum[t]);
}

double MCMC::block_move_prob(int node, int g) const {
    const auto& nb = neighbors_com[static_cast<std::size_t>(node)];
    double k = 0.0;
    std::vector<double> kt(static_cast<std::size_t>(num_groups), 0.0);
    for (const auto& e : nb) {
        k += 1.0;
        kt[static_cast<std::size_t>(partition[e.first])] += 1.0;
    }
    if (k <= 0.0) return 1.0 / num_groups;
    const double c = BLOCK_SITE_EPS;
    double p = 0.0;
    for (int t = 0; t < num_groups; ++t)
        if (kt[static_cast<std::size_t>(t)] > 0.0)
            p += kt[static_cast<std::size_t>(t)] / k * (proposal_block_edges(t, g) + c) /
                 (proposal_block_degree(t) + c * num_groups);
    return p;
}

// Draw from Eq. 14: a neighbour j (uniform), t = b_j, then g with probability
// (e_tg + c) / (e_t + c B).
int MCMC::sample_block_move(int node) {
    const auto& nb = neighbors_com[static_cast<std::size_t>(node)];
    const double k = static_cast<double>(nb.size());
    if (k <= 0.0) return next_int(rng, 0, num_groups - 1);
    int t = -1;
    int idx = next_int(rng, 0, static_cast<int>(k) - 1);
    for (const auto& e : nb) {
        if (idx == 0) {
            t = partition[e.first];
            break;
        }
        --idx;
    }
    const double c = BLOCK_SITE_EPS;
    const double tot = proposal_block_degree(t) + c * num_groups;
    const double u = uniform_random(rng) * tot;
    double cum = 0.0;
    for (int g = 0; g < num_groups; ++g) {
        cum += proposal_block_edges(t, g) + c;
        if (u < cum) return g;
    }
    return num_groups - 1;
}

// Eq. 19: P(s | r, b) = (1/n_r) sum_{i in r} P_e(s|i,b) / (1 - P_e(r|i,b)).
double MCMC::partner_logprob(int r, int s) const {
    double acc = 0.0;
    for (int i : group_members[static_cast<std::size_t>(r)])
        acc += block_move_prob(i, s) / (1.0 - block_move_prob(i, r));
    return std::log(acc / static_cast<double>(node_counts[static_cast<std::size_t>(r)]));
}

// Draw s ~ P(s | r, b): a uniform member i of r, then P_e(.|i,b) conditioned on s != r.
int MCMC::sample_partner(int r) {
    const int i = group_members[static_cast<std::size_t>(r)][static_cast<std::size_t>(
        next_int(rng, 0, node_counts[static_cast<std::size_t>(r)] - 1))];
    for (;;) {
        const int s = sample_block_move(i);
        if (s != r) return s;
    }
}

// Probability of choosing the unordered pair {r, s} for a merge: r uniform, then
// s ~ P(s|r,b), or the other way round.
double MCMC::pair_logprob(int r, int s) const {
    const double a = partner_logprob(r, s), b = partner_logprob(s, r), mx = std::max(a, b);
    return mx + std::log(std::exp(a - mx) + std::exp(b - mx)) -
           std::log(static_cast<double>(num_groups));
}

/**
 * propose_single_site_move: Peixoto (2020) Eq. 15 single-node move.
 *
 * A uniform node i moves to a NEW group with probability d = BLOCK_NEW_GROUP_PROB,
 * otherwise to s ~ P_e(s | i, b) (Eq. 14; s = b_i is a no-op).  A singleton that
 * moves vacates its group.  The target is over PARTITIONS, q! exp(-H_b) x ...,
 * the same as the merge/split moves, so a move that changes q carries their
 * label factor: split_label_factor(K) when a new group opens (K -> K+1),
 * merge_label_factor(K) when one is vacated (K -> K-1).
 *
 * Hastings terms: forward d or (1-d) P_e(s|i,b) in the current state; reverse
 * evaluated after the move -- d for undoing a vacate (recreate the singleton),
 * (1-d) P_e(r|i,b') otherwise.  The partition prior H_b does NOT cancel here and
 * enters the acceptance; only the data likelihood is tempered.
 *
 * Rejection undo: after a vacate the labels were compacted, so recreate the
 * singleton as group num_groups; otherwise r is still valid.
 */
void MCMC::propose_single_site_move() {
    if (partition_fixed) return;
    const int node = next_int(rng, 0, n - 1);
    const int r = partition[static_cast<std::size_t>(node)], K = num_groups;
    const bool singleton = node_counts[static_cast<std::size_t>(r)] == 1;
    const bool to_new = uniform_random(rng) < BLOCK_NEW_GROUP_PROB;
    int s;
    double log_fwd;
    if (to_new) {
        if (singleton || num_groups_fixed) return;  // same partition / not allowed
        s = K;
        log_fwd = std::log(BLOCK_NEW_GROUP_PROB);
    } else {
        s = sample_block_move(node);
        if (s == r) return;
        if (singleton && num_groups_fixed) return;
        log_fwd = std::log(1.0 - BLOCK_NEW_GROUP_PROB) + std::log(block_move_prob(node, s));
    }

    const double H_b_old = H_b, H_A_G_b_old = H_A_G_b, H_s_old = H_s_G_b_depths;
    flip_nodes({node}, s);  // vacating r compacts the labels
    double log_rev, label = 0.0;
    if (singleton) {
        log_rev = std::log(BLOCK_NEW_GROUP_PROB);
        label = merge_label_factor(K);  // K -> K-1
    } else {
        log_rev = std::log(1.0 - BLOCK_NEW_GROUP_PROB) + std::log(block_move_prob(node, r));
        if (to_new) label = split_label_factor(K);  // K -> K+1
    }
    const double delta_H = (H_b - H_b_old) + beta * (H_A_G_b - H_A_G_b_old) +
                           (H_s_G_b_depths - H_s_old) + log_fwd - log_rev - label;
    if (uniform_random(rng) >= std::exp(-delta_H)) {
        if (singleton)
            flip_nodes({node}, num_groups);  // recreate the singleton
        else
            flip_nodes({node}, r);
    }
}

/**
 * propose_parameter_move: update one free continuous parameter.
 *
 * Proposals are random walks in the CDF space of each parameter's prior (reflected
 * at 0 and 1), so the prior cancels from the Hastings ratio:
 *   variation_in/out, degree_correction ~ Uniform(0,1)
 *   density_in/out                     ~ Exponential(mean 1)
 *   within_group_depth, between_group_depth, draws_parameter ~ half-Cauchy(DEPTH_PRIOR_WIDTH)
 * change_parameter() recomputes the affected entropy and accepts or restores.
 *
 * sigma_w and sigma_b each have several kernels, chosen by state-independent
 * coins (globals.h).  With scores_fixed only the kernels that leave the scores
 * unchanged are used -- the centred sigma_w move and the plain sigma_b move --
 * each a valid MH kernel for p(sigma | s, b) on its own, so the posterior of
 * the depths given the fixed scores is still targeted exactly.
 */
void MCMC::propose_parameter_move() {
    if (free_parameters.empty()) {
        return;  // No free parameters to update
    }

    // Randomly select a free parameter
    // next_int, not uniform_int_distribution: portable across standard libraries (rng.h)
    const auto& parameter = free_parameters[static_cast<std::size_t>(
        next_int(rng, 0, static_cast<int>(free_parameters.size()) - 1))];

    double new_value = 0.0;

    // Generate proposal based on parameter type
    if (parameter == "variation_in") {
        new_value = uniform_proposal(variation_in, variation_in_kernel.step, rng);
    } else if (parameter == "variation_out") {
        new_value = uniform_proposal(variation_out, variation_out_kernel.step, rng);
    } else if (parameter == "degree_correction") {
        new_value = uniform_proposal(degree_correction, degree_correction_kernel.step, rng);
    } else if (parameter == "density_in") {
        new_value = exponential_proposal(density_in, 1.0, density_in_kernel.step, rng);
    } else if (parameter == "density_out") {
        new_value = exponential_proposal(density_out, 1.0, density_out_kernel.step, rng);
    } else if (parameter == "within_group_depth") {
        // scores_fixed: the centred move only (the others rescale the scores).
        if (scores_fixed ||
            uniform_random(rng) < WITHIN_GROUP_DEPTH_CENTRED_PROB) {  // state-independent coin
            propose_within_group_depth_centred();
            return;
        }
        propose_within_group_depth_residual();
        return;
    } else if (parameter == "between_group_depth") {
        // State-independent coin first, so each of the two sigma_b kernels draws
        // from, and adapts, its own step size: the plain move touches only the
        // score prior and can step far; the rescale move moves the group means,
        // which the data constrain.  scores_fixed: the plain move only (the
        // rescale move moves the group means, i.e. the scores).
        if (!scores_fixed && uniform_random(rng) < BETWEEN_GROUP_DEPTH_RESCALE_PROB) {
            const double v = half_cauchy_proposal(between_group_depth, DEPTH_PRIOR_WIDTH,
                                                  between_group_depth_rescale_kernel.step, rng);
            if (depths_in_range(within_group_depth, v)) propose_between_group_depth_rescale(v);
            adapt_step(between_group_depth_rescale_kernel, between_group_depth == v, ADAPT_MAX_STEP_CDF);
            return;
        }
        new_value = half_cauchy_proposal(between_group_depth, DEPTH_PRIOR_WIDTH, between_group_depth_kernel.step, rng);
        if (!depths_in_range(within_group_depth, new_value)) {  // outside the truncated prior
            adapt_step(between_group_depth_kernel, false, ADAPT_MAX_STEP_CDF);
            return;
        }
    } else if (parameter == "draws_parameter") {
        new_value = half_cauchy_proposal(draws_parameter, DEPTH_PRIOR_WIDTH,
                                         draws_kernel.step, rng);  // Must remain positive
    } else {
        return;  // Unknown parameter
    }

    // Attempt parameter change (includes acceptance logic).  (The sigma_b rescale
    // move, taken with probability BETWEEN_GROUP_DEPTH_RESCALE_PROB, returned above.)
    change_parameter(parameter, new_value);

    if (parameter == "between_group_depth")
        adapt_step(between_group_depth_kernel, between_group_depth == new_value, ADAPT_MAX_STEP_CDF);
    else if (parameter == "draws_parameter")
        adapt_step(draws_kernel, draws_parameter == new_value, ADAPT_MAX_STEP_CDF);
    else if (parameter == "density_in")
        adapt_step(density_in_kernel, density_in == new_value, ADAPT_MAX_STEP_CDF);
    else if (parameter == "density_out")
        adapt_step(density_out_kernel, density_out == new_value, ADAPT_MAX_STEP_CDF);
    else if (parameter == "variation_in")
        adapt_step(variation_in_kernel, variation_in == new_value, ADAPT_MAX_STEP_CDF);
    else if (parameter == "variation_out")
        adapt_step(variation_out_kernel, variation_out == new_value, ADAPT_MAX_STEP_CDF);
    else if (parameter == "degree_correction")
        adapt_step(degree_correction_kernel, degree_correction == new_value, ADAPT_MAX_STEP_CDF);
}

/**
 * propose_between_group_depth_rescale: sigma_b -> sigma_b' (proposed in the CDF space of
 * its half-Cauchy prior, so the prior cancels) with every group's mean score m_r
 * scaled by lambda = sigma_b' / sigma_b about 0; deviations from the group means
 * are unchanged.  The plain sigma_b move holds the group means fixed, so sigma_b
 * can only move as far as the current means allow.  The deterministic map on the
 * q means has Jacobian lambda^q.  Not used with scores_fixed.  O(n + m).
 */
void MCMC::propose_between_group_depth_rescale(double new_value) {
    const double gd_old = between_group_depth, lam = new_value / gd_old;
    const double H_s_old = H_s_G_b_depths, H_A_old = H_Adir_G_A_s_nu;
    const std::vector<double> sc_old = scores, S_old = group_score_sums;
    for (int i = 0; i < n; i++) {
        const int r = partition[i];
        scores[i] += (lam - 1.0) * S_old[r] / node_counts[r];
    }
    std::fill(group_score_sums.begin(), group_score_sums.end(), 0.0);  // exact, no drift
    for (int i = 0; i < n; i++) group_score_sums[partition[i]] += scores[i];
    between_group_depth = new_value;
    H_s_G_b_depths = calculate_H_s_G_b_depths();
    H_Adir_G_A_s_nu = calculate_H_Adir_G_A_s_nu();
    // Only the direction likelihood is tempered (MCMC_core.h).
    const double log_acc = -((H_s_G_b_depths - H_s_old) + beta * (H_Adir_G_A_s_nu - H_A_old)) +
                           num_groups * std::log(lam);
    if (!(std::log(uniform_random(rng)) < log_acc)) {
        scores = sc_old;
        group_score_sums = S_old;
        between_group_depth = gd_old;
        H_s_G_b_depths = H_s_old;
        H_Adir_G_A_s_nu = H_A_old;
    }
}

/**
 * propose_within_group_depth_centred: sigma_w -> sigma_w' (CDF space of its
 * half-Cauchy prior, so the prior cancels) with the scores held fixed.  The
 * likelihood depends on the scores only, so it is unchanged; only the score prior
 * decides, and there is no Jacobian.  The sigma_w counterpart of the plain sigma_b
 * move (see WITHIN_GROUP_DEPTH_CENTRED_PROB).  O(n).
 */
void MCMC::propose_within_group_depth_centred() {
    const double id_old = within_group_depth;
    const double id_new = half_cauchy_proposal(within_group_depth, DEPTH_PRIOR_WIDTH,
                                               within_group_depth_centred_kernel.step, rng);
    if (!depths_in_range(id_new, between_group_depth)) {  // outside the truncated prior
        adapt_step(within_group_depth_centred_kernel, false, ADAPT_MAX_STEP_CDF);
        return;
    }
    const double H_s_old = H_s_G_b_depths;
    within_group_depth = id_new;
    H_s_G_b_depths = calculate_H_s_G_b_depths();
    const bool accepted = std::log(uniform_random(rng)) < -(H_s_G_b_depths - H_s_old);
    if (!accepted) {
        within_group_depth = id_old;
        H_s_G_b_depths = H_s_old;
    }
    adapt_step(within_group_depth_centred_kernel, accepted, ADAPT_MAX_STEP_CDF);
}

/**
 * propose_within_group_depth_residual: sigma_w -> sigma_w' (CDF space of its
 * half-Cauchy prior, so the prior cancels) with each score's deviation from its
 * group's mean scaled by lambda = sigma_w' / sigma_w and the group means (hence the
 * group score sums) held fixed.  The map acts on the n - q deviations: Jacobian
 * lambda^(n-q).  The counterpart of propose_between_group_depth_rescale (group means scaled,
 * deviations kept).  The scores change, so the direction likelihood is recomputed.
 * Not used with scores_fixed.  O(n + m).
 */
void MCMC::propose_within_group_depth_residual() {
    const double id_old = within_group_depth;
    const double id_new = half_cauchy_proposal(within_group_depth, DEPTH_PRIOR_WIDTH,
                                               within_group_depth_residual_kernel.step, rng);
    if (!depths_in_range(id_new, between_group_depth)) {  // outside the truncated prior
        adapt_step(within_group_depth_residual_kernel, false, ADAPT_MAX_STEP_CDF);
        return;
    }
    const double lam = id_new / id_old;
    const double H_s_old = H_s_G_b_depths, H_A_old = H_Adir_G_A_s_nu;
    const std::vector<double> sc_old = scores, S_old = group_score_sums;
    for (int i = 0; i < n; i++) {
        const int r = partition[i];
        const double m = S_old[r] / node_counts[r];
        scores[i] = m + lam * (scores[i] - m);
    }
    // The group sums are unchanged in exact arithmetic, but lam also scales the
    // rounding residue of the deviations' sum (lam up to ~1e12 far in the tails):
    // recompute them from the new scores, as the sigma_b rescale move does.
    std::fill(group_score_sums.begin(), group_score_sums.end(), 0.0);
    for (int i = 0; i < n; i++) group_score_sums[partition[i]] += scores[i];
    within_group_depth = id_new;
    H_s_G_b_depths = calculate_H_s_G_b_depths();
    H_Adir_G_A_s_nu = calculate_H_Adir_G_A_s_nu();
    // Only the direction likelihood is tempered (MCMC_core.h).
    const double log_acc = -((H_s_G_b_depths - H_s_old) + beta * (H_Adir_G_A_s_nu - H_A_old)) +
                           (n - num_groups) * std::log(lam);
    const bool accepted = std::log(uniform_random(rng)) < log_acc;
    if (!accepted) {
        within_group_depth = id_old;
        scores = sc_old;
        group_score_sums = S_old;
        H_s_G_b_depths = H_s_old;
        H_Adir_G_A_s_nu = H_A_old;
    }
    adapt_step(within_group_depth_residual_kernel, accepted, ADAPT_MAX_STEP_CDF);
}

// Robbins-Monro step adaptation (burn-in only): log s += gamma_t (accepted - target).
// Also counts the proposal, adapting or not.
void MCMC::adapt_step(Kernel& k, bool accepted, double max_step) {
    ++k.proposed;
    if (accepted) ++k.accepted;
    if (!adapting) return;
    ++k.adapt_t;
    const double gamma =
        ADAPT_GAIN / std::pow(1.0 + static_cast<double>(k.adapt_t) / ADAPT_T0, ADAPT_KAPPA);
    k.step *= std::exp(gamma * ((accepted ? 1.0 : 0.0) - ADAPT_TARGET));
    k.step = std::min(std::max(k.step, ADAPT_MIN_STEP), max_step);
}

/**
 * propose_score_move: update one uniformly chosen node's score s_i.
 *
 * Given the other scores, the score prior P(s | b, depths) makes s_i Gaussian with
 * mean f S_{-i} / (1 - f) and variance sigma_w^2 / (2 (1 - f)), where S_{-i} is the
 * sum of the other scores in i's group and f = f_r^2 sigma_b^2 / sigma_w^2.  The
 * proposal is a reflected random walk in the CDF space of that conditional
 * (gaussian_proposal), which is reversible with respect to it, so the prior
 * cancels and only the tempered direction likelihood decides.  This needs the CDF
 * and quantile to be exact inverses (distributions.cpp).  H_Adir is updated over the
 * node's own edges only; H_s by its node and group terms.  No-op if scores_fixed.
 */
void MCMC::propose_score_move() {
    if (scores_fixed) return;
    // Select a random node
    int node = next_int(rng, 0, n - 1);
    const double old_score = scores[node];
    // Propose new score according to the Gaussian distribution
    // Mean and standard deviation of the s_i dependence of P(s|b,depths):
    double f_normalization =
        1 / std::sqrt(1 + node_counts[partition[node]] * between_group_depth * between_group_depth /
                              (within_group_depth * within_group_depth));
    double f_combination = f_normalization * f_normalization * between_group_depth * between_group_depth /
                           (within_group_depth * within_group_depth);
    // 1 - f = (1 + (n_r - 1) rho) / (1 + n_r rho), rho = sigma_b^2 / sigma_w^2.  The
    // subtraction cancels to 0 once rho > ~1e16 (a lone node, sigma_b >> sigma_w);
    // only then use the closed form, so ordinary runs are unchanged to the bit.
    double one_minus_f = 1 - f_combination;
    if (!(one_minus_f > 0)) {
        const double rho = between_group_depth * between_group_depth / (within_group_depth * within_group_depth);
        const double nr = node_counts[partition[node]];
        one_minus_f = (1 + (nr - 1) * rho) / (1 + nr * rho);
    }
    double proposal_mean =
        (group_score_sums[partition[node]] - old_score) * f_combination / one_minus_f;
    double proposal_variance = 0.5 * within_group_depth * within_group_depth / one_minus_f;

    const double new_score = gaussian_proposal(old_score, proposal_mean,
                                               std::sqrt(proposal_variance), score_kernel.step, rng);
    // A non-finite proposal (overflow at extreme depths) is a rejection.  Undoing it
    // after the fact would leave inf - inf = NaN in group_score_sums.
    if (!std::isfinite(new_score)) {
        adapt_step(score_kernel, false, ADAPT_MAX_STEP_CDF);
        return;
    }

    // Store old entropy values for acceptance calculation
    double H_s_G_b_depths_old = H_s_G_b_depths;
    double H_Adir_G_A_s_nu_old = H_Adir_G_A_s_nu;

    // H_Adir_G_A_s_nu, subtract terms
    const double log_nu = std::log(draws_parameter);
    for (const auto& edge : wins[node]) {
        int j = edge.first;
        double Adir_ij = edge.second;
        double log_p_win_ij = scores[node] - davidson_log_z(scores[node], scores[j], log_nu);
        H_Adir_G_A_s_nu -= 0.0 - Adir_ij * log_p_win_ij;
    }
    for (const auto& edge : losses[node]) {
        int j = edge.first;
        double Adir_ji = edge.second;
        double log_p_win_ji = scores[j] - davidson_log_z(scores[j], scores[node], log_nu);
        H_Adir_G_A_s_nu -= 0.0 - Adir_ji * log_p_win_ji;
    }
    for (const auto& edge : draws[node]) {
        int j = edge.first;
        double Adraws_ij = edge.second;
        double log_p_draw_ij = davidson_log_draw(scores[node], scores[j], log_nu) -
                              davidson_log_z(scores[node], scores[j], log_nu);
        H_Adir_G_A_s_nu -= 0.0 - Adraws_ij * log_p_draw_ij;
    }

    // H_s_G_b_depths changes by its node term s^2 / sigma_w^2 and its group term
    // -f2 rho S^2 / sigma_w^2 (score_prior_group_term; f2 rho = 1 / (n_r + 1/rho)),
    // computed as the difference itself:
    //     dH_s = d [(s' + s) - f2 rho (2 S + d)] / sigma_w^2,  d = s' - s.
    // Subtracting and adding the whole terms instead loses their size in digits:
    // with sigma_b >> sigma_w (far in the depth priors' tails, rho ~ 1e30) the terms
    // reach ~1e25 while H_s is ~1e3, and the cache drifted by whole units.
    {
        const double d = new_score - old_score;
        const double nr = node_counts[partition[node]];
        const double rho = between_group_depth * between_group_depth / (within_group_depth * within_group_depth);
        const double f2_rho = 1.0 / (nr + 1.0 / rho);
        const double S = group_score_sums[partition[node]];
        H_s_G_b_depths += d * ((new_score + old_score) - f2_rho * (2.0 * S + d)) /
                          (within_group_depth * within_group_depth);
    }

    // Apply proposed change
    scores[node] = new_score;
    group_score_sums[partition[node]] += (new_score - old_score);

    // H_Adir_G_A_s_nu, add terms
    for (const auto& edge : wins[node]) {
        int j = edge.first;
        double Adir_ij = edge.second;
        double log_p_win_ij = scores[node] - davidson_log_z(scores[node], scores[j], log_nu);
        H_Adir_G_A_s_nu += 0.0 - Adir_ij * log_p_win_ij;
    }
    for (const auto& edge : losses[node]) {
        int j = edge.first;
        double Adir_ji = edge.second;
        double log_p_win_ji = scores[j] - davidson_log_z(scores[j], scores[node], log_nu);
        H_Adir_G_A_s_nu += 0.0 - Adir_ji * log_p_win_ji;
    }
    for (const auto& edge : draws[node]) {
        int j = edge.first;
        double Adraws_ij = edge.second;
        double log_p_draw_ij = davidson_log_draw(scores[node], scores[j], log_nu) -
                              davidson_log_z(scores[node], scores[j], log_nu);
        H_Adir_G_A_s_nu += 0.0 - Adraws_ij * log_p_draw_ij;
    }

    // Metropolis-Hastings acceptance
    // The proposal is reversible w.r.t. the score prior exp(-H_s_G_b_depths) (it is
    // a CDF-space random walk on the exact conditional of this node's score), so the
    // prior cancels and only the tempered direction likelihood remains.  This is why
    // H_s_G_b_depths must be UNtempered in every other move too (MCMC_core.h).
    double delta_H = H_Adir_G_A_s_nu - H_Adir_G_A_s_nu_old;
    double acceptance_prob = std::exp(-beta * delta_H);
    const bool accepted = uniform_random(rng) < acceptance_prob;
    adapt_step(score_kernel, accepted, ADAPT_MAX_STEP_CDF);
    if (!accepted) {
        // Reject: restore old score
        scores[node] = old_score;
        group_score_sums[partition[node]] -= (new_score - old_score);

        H_s_G_b_depths = H_s_G_b_depths_old;
        H_Adir_G_A_s_nu = H_Adir_G_A_s_nu_old;
    }
}

/**
 * propose_group_score_move: shift every node's score in group r (a random group
 * if r < 0) by a common offset delta ~ sigma_w N(0, group_score_kernel.step).  MCMC_sweep calls it once per group at the end of every sweep.
 *
 * This translates a whole group along the between-group (sigma_C) direction.
 * Within-group score differences are invariant under the shift, so the
 * orientation likelihood only changes for edges crossing the group boundary.
 * Both changes are computed BEFORE touching the state, and the state is changed
 * only on acceptance:
 *   score prior, O(1): sum_i (s_i + d)^2 = sum s^2 + 2 d S + n d^2 (over sigma_w^2), the group
 *     normaliser log f_r is unchanged, and S -> S + n d;
 *   direction likelihood: group_cross_dA, one pass over r's cross-group pairs.
 * Accept on the full delta_H (symmetric random walk on delta).
 */
void MCMC::propose_group_score_move(int r) {
    if (scores_fixed) return;
    if (num_groups <= 1) return;  // no between-group structure to move
    if (r < 0) r = next_int(rng, 0, num_groups - 1);
    if (group_members[r].empty()) return;
    const double delta =
        within_group_depth *
        next_normal(rng, group_score_kernel.step);  // symmetric; sigma_w is not moved here
    if (delta == 0.0 || !std::isfinite(delta)) return;

    const double nr = static_cast<double>(node_counts[r]);
    const double rho = between_group_depth * between_group_depth / (within_group_depth * within_group_depth);
    const double S0 = group_score_sums[r], S1 = S0 + nr * delta;
    const double f2 = 1.0 / (1.0 + nr * rho);
    const double dHs = ((2.0 * delta * S0 + nr * delta * delta) - f2 * rho * (S1 * S1 - S0 * S0)) /
                       (within_group_depth * within_group_depth);
    const double dA = group_cross_dA(r, delta);

    // Only the likelihood is tempered; the score prior enters at full weight.
    const double delta_H = beta * dA + dHs;
    const bool accepted = uniform_random(rng) < std::exp(-delta_H);
    adapt_step(group_score_kernel, accepted, ADAPT_MAX_STEP_GROUP_SCORE);
    if (accepted) {
        for (int i : group_members[r]) scores[i] += delta;
        group_score_sums[r] += nr * delta;
        H_s_G_b_depths += dHs;
        H_Adir_G_A_s_nu += dA;
    }
}

// Exact change of H_Adir when every raw score in group r shifts by d.  Within-group
// games are invariant (they depend on score differences only).  For each
// cross-group opponent pair (i in r, j not in r) the win, loss and draw counts share
// one denominator L = logsumexp(s_i, s_j, log nu + (s_i + s_j)/2), so
//   H_pair = -[w s_i + l s_j + t (log nu + (s_i + s_j)/2)] + (w + l + t) L,
// whose change is -(w + t/2) d + (w + l + t)(L1 - L0).  wins/losses/draws are sorted
// by node id, so a 3-way merge visits each opponent once (the result is exact in
// any order: the terms are linear in the counts).
double MCMC::group_cross_dA(int r, double d) const {
    const double lnu = std::log(draws_parameter);
    double dA = 0.0;
    for (int i : group_members[r]) {
        const auto &W = wins[i], &Lo = losses[i], &T = draws[i];
        std::size_t a = 0, b = 0, c = 0;
        const double si = scores[i], si1 = si + d;
        while (a < W.size() || b < Lo.size() || c < T.size()) {
            int j = std::numeric_limits<int>::max();
            if (a < W.size()) j = std::min(j, W[a].first);
            if (b < Lo.size()) j = std::min(j, Lo[b].first);
            if (c < T.size()) j = std::min(j, T[c].first);
            double w = 0, l = 0, t = 0;
            if (a < W.size() && W[a].first == j) w = W[a++].second;
            if (b < Lo.size() && Lo[b].first == j) l = Lo[b++].second;
            if (c < T.size() && T[c].first == j) t = T[c++].second;
            if (partition[j] == r) continue;
            const double sj = scores[j];
            const double L0 = davidson_log_z(si, sj, lnu);
            const double L1 = davidson_log_z(si1, sj, lnu);
            dA += -(w + 0.5 * t) * d + (w + l + t) * (L1 - L0);
        }
    }
    return dA;
}

/**
 * flip_nodes: Move a set of nodes from their current group to a new group
 *
 * This is the core function for partition updates.  It finds the groups whose
 * terms the move changes (before and after it), removes their description-length
 * terms (shift_group_terms), moves the nodes (remove_from_group / add_to_group),
 * and adds the terms back.
 * 
 * Key features:
 * - Handles group creation (when new_group == num_groups)
 * - Handles group deletion (when old group becomes empty)
 * - Uses swap-and-pop for O(1) node removal from groups
 * - Incrementally updates entropies (only recomputes affected terms)
 *
 * PRECONDITION: every node in `nodes` is in the same group, old_group =
 * partition[nodes[0]] (not checked).
 *
 * Labels after the move: when old_group is emptied, the last group is relabelled
 * into old_group's slot (swap_groups) and num_groups drops by one.  So a whole
 * group moved to a NEW group (new_group == num_groups) keeps the label
 * old_group, and a group merged into the last group ends up labelled old_group.
 * Callers that track groups across a flip must re-read partition[] afterwards.
 *
 * @param nodes: Vector of node IDs to move
 * @param new_group: Target group index (may be == num_groups for new group)
 */
void MCMC::flip_nodes(const std::vector<int>& nodes, int new_group) {
    int old_group = partition[nodes[0]];

    // Self-merge: the caller passed new_group == old_group while the group would be
    // emptied. Redirect to the last group so compaction renames it into old_group's slot.
    bool empty_old_group_check = (node_counts[old_group] == static_cast<int>(nodes.size()));
    if (empty_old_group_check && new_group == old_group) {
        new_group = num_groups - 1;
    }

    // Remove nodes that are already in the target group
    std::vector<int> filtered_nodes;
    for (int node : nodes) {
        if (partition[node] != new_group) {
            filtered_nodes.push_back(node);
        }
    }

    if (filtered_nodes.empty()) {
        return;  // No nodes to move
    }

    // Check if this move will empty the old group
    bool empty_old_group = (node_counts[old_group] == static_cast<int>(filtered_nodes.size()));

    // === Identify impacted groups ===
    // Initial: groups affected in the current partition
    // Final: groups affected in the proposed partition
    // std::set, not unordered_set: these are walked to accumulate the energy
    // terms, and a different iteration order changes the floating-point rounding,
    // which eventually flips a Metropolis decision (see rng.h).
    std::set<int> initial_impacted_groups;
    std::set<int> final_impacted_groups;

    initial_impacted_groups.insert(old_group);
    if (new_group != num_groups) {  // If not creating a new group
        initial_impacted_groups.insert(new_group);
    }
    final_impacted_groups.insert(old_group);
    final_impacted_groups.insert(new_group);

    // Relabel: empty_old_group with new_group == num_groups (whole group moves
    // to a BRAND-NEW group).  The freshly created group is immediately compacted
    // back into old_group's slot, so this is a pure relabelling no-op: num_groups
    // is unchanged and the nodes end up labelled old_group.  The transient index
    // `num_groups` must therefore NOT stay in final_impacted_groups -- after the
    // compaction it is out of range, and the Phase 3 re-add would read past the end
    // of node_counts/edge_counts, giving H_M=inf, H_k=nan, H_A_G_k_M_b=-inf.
    // The partition itself stays valid, so this would corrupt SILENTLY.
    if (new_group == num_groups && empty_old_group) {
        final_impacted_groups.erase(new_group);
    }

    // If emptying old_group, the last group will be moved to fill the gap
    if (new_group != num_groups && empty_old_group) {
        initial_impacted_groups.insert(num_groups - 1);  // Last group moves
        if (old_group == num_groups - 1) {
            final_impacted_groups.erase(old_group);
        }
        if (new_group == num_groups - 1) {
            final_impacted_groups.erase(new_group);
        }
    }

    const double H_b_old = H_b, H_k_old = H_k, H_M_old = H_M;
    const double H_A_G_k_M_b_old = H_A_G_k_M_b, H_W_old = H_W;

    // Remove the terms of the impacted groups, move the nodes, add the terms back.
    if (weighted_SBM) H_W -= H_W_totals(nonzero_pairs);
    const double nonzero_removed = shift_group_terms(initial_impacted_groups, -1.0);

    for (int node : filtered_nodes) {
        remove_from_group(node, old_group);
        partition[node] = new_group;
        if (new_group == num_groups) add_empty_group();
        add_to_group(node, new_group);
    }
    if (empty_old_group) {
        // Compact: the last group takes old_group's label.
        if (old_group != num_groups - 1) swap_groups(old_group, num_groups - 1);
        remove_last_group();
    }

    if (!assortative) density_out = density_in;  // the non-assortative constraint
    const double nonzero_added = shift_group_terms(final_impacted_groups, +1.0);
    if (weighted_SBM) {
        nonzero_pairs += static_cast<int>(std::lround(nonzero_added - nonzero_removed));
        H_W += H_W_totals(nonzero_pairs);
    }

    H_A_G_b +=
        (H_k - H_k_old) + (H_M - H_M_old) + (H_A_G_k_M_b - H_A_G_k_M_b_old) + (H_W - H_W_old);
    H_A_b += (H_b - H_b_old) + (H_k - H_k_old) + (H_M - H_M_old) + (H_A_G_k_M_b - H_A_G_k_M_b_old) +
             (H_W - H_W_old);
}

// The terms of H_b, H_k, H_M, H_A_G_k_M_b, H_W and H_s_G_b_depths that involve the
// groups in `groups`, added to the running totals (sign = +1) or removed from them
// (sign = -1).  A block pair (r, s) with both groups in the set is visited twice,
// hence the factor 1/2.  Returns the number of those block pairs with edges
// (weighted_SBM's nonzero_pairs bookkeeping); H_W_totals is the caller's.
double MCMC::shift_group_terms(const std::set<int>& groups, double sign) {
    // H(nb|q) and H(b|nb): partition count and group sizes
    H_b += sign * log_binom(n - 1, num_groups - 1);
    for (int r : groups) H_b -= sign * log_factorial(node_counts[r]);

    // H(k): degree sequences
    for (int r : groups) {
        if (degree_correction_concentration < MAX_CONCENTRATION) {
            H_k += sign * log_binom(edge_counts_sum[r] +
                                        node_counts[r] * degree_correction_concentration - 1,
                                    node_counts[r] * degree_correction_concentration - 1);
        } else {  // multinomial limit for large concentration
            H_k -= sign * log_factorial(edge_counts_sum[r]);
            H_k += sign * (edge_counts_sum[r] * std::log(node_counts[r]));
        }
    }

    // H(M) and H(A|k,M,b): block edge counts, and the adjacency given them
    for (int r : groups) {
        for (int s = 0; s < num_groups; s++) {
            if (r == s) {
                H_M -= sign * log_neg_binom(edge_counts[r][r] / 2.0,
                                            density_in * node_counts[r] * node_counts[r] / 2.0,
                                            concentration_in);
                H_A_G_k_M_b -= sign * log_factorial2(edge_counts[r][r]);
            } else {
                const double half = groups.count(s) ? 0.5 : 1.0;
                H_M -= sign * (half * log_neg_binom(edge_counts[r][s],
                                                    density_out * node_counts[r] * node_counts[s],
                                                    concentration_out));
                H_A_G_k_M_b -= sign * (half * log_factorial(edge_counts[r][s]));
            }
        }
        H_A_G_k_M_b += sign * log_factorial(edge_counts_sum[r]);
    }

    // H_W: block-pair weights (weighted SBM only)
    double nonzero = 0.0;
    if (weighted_SBM) {
        for (int r : groups) {
            H_W += sign * H_W_pair(r, r);
            if (edge_counts[r][r] > 0) nonzero += 1.0;
            for (int s = 0; s < num_groups; s++) {
                if (s == r) continue;
                const double half = groups.count(s) ? 0.5 : 1.0;
                H_W += sign * (half * H_W_pair(r, s));
                if (edge_counts[r][s] > 0) nonzero += half;
            }
        }
    }

    // H(s|b,depths): the score prior of each group
    for (int r : groups) H_s_G_b_depths += sign * score_prior_group_term(r);
    return nonzero;
}

// Add (sign = +1) or remove (sign = -1) node's edges to the counts of group g.
void MCMC::shift_edge_counts(int node, int g, int sign) {
    for (const auto& [j, A_ij] : neighbors_com[node]) {
        const int t = partition[j];
        const int count = (weighted_SBM || two_layer_mode) ? 1 : static_cast<int>(A_ij);
        edge_counts[g][t] += sign * count;
        edge_counts_sum[g] += sign * count;
        edge_counts[t][g] += sign * count;
        edge_counts_sum[t] += sign * count;
        if (weighted_SBM) {
            weight_counts[g][t] += sign * A_ij;
            weight_counts_sum[g] += sign * A_ij;
            weight_counts[t][g] += sign * A_ij;
            weight_counts_sum[t] += sign * A_ij;
        }
    }
}

// Take node out of group g (swap-and-pop, O(1)); partition[node] is still g.
void MCMC::remove_from_group(int node, int g) {
    const std::size_t i = node_indices_in_groups[g][node];
    const int last = group_members[g].back();
    group_members[g][i] = last;
    node_indices_in_groups[g][last] = i;
    group_members[g].pop_back();
    node_indices_in_groups[g].erase(node);
    node_counts[g]--;
    shift_edge_counts(node, g, -1);
    group_score_sums[g] -= scores[node];
}

// Put node into group g; partition[node] is already g.
void MCMC::add_to_group(int node, int g) {
    group_members[g].push_back(node);
    node_indices_in_groups[g][node] = group_members[g].size() - 1;
    node_counts[g]++;
    shift_edge_counts(node, g, +1);
    group_score_sums[g] += scores[node];
}

// A new, empty group with label num_groups.
void MCMC::add_empty_group() {
    group_members.emplace_back();
    node_indices_in_groups.emplace_back();
    node_counts.push_back(0);
    edge_counts_sum.push_back(0);
    edge_counts.push_back(std::vector<int>(num_groups, 0));
    for (auto& row : edge_counts) row.push_back(0);
    if (weighted_SBM) {
        weight_counts_sum.push_back(0.0);
        weight_counts.push_back(std::vector<double>(num_groups, 0.0));
        for (auto& row : weight_counts) row.push_back(0.0);
    }
    group_score_sums.push_back(0.0);
    num_groups += 1;
}

// Drop the last group, which must be empty.
void MCMC::remove_last_group() {
    group_members.pop_back();
    node_indices_in_groups.pop_back();
    node_counts.pop_back();
    edge_counts_sum.pop_back();
    edge_counts.pop_back();
    for (auto& row : edge_counts) row.pop_back();
    if (weighted_SBM) {
        weight_counts.pop_back();
        for (auto& row : weight_counts) row.pop_back();
        weight_counts_sum.pop_back();
    }
    group_score_sums.pop_back();
    num_groups -= 1;
}

// Exchange the labels of groups group1 and group2: members, counts, the rows
// and columns of edge_counts (and weight_counts), score sums and partition[].
// No entropy changes -- every term is symmetric under relabelling.
void MCMC::swap_groups(int group1, int group2) {
    // Swap entire group structures (O(1) pointer swap)
    std::swap(group_members[group1], group_members[group2]);
    std::swap(node_indices_in_groups[group1], node_indices_in_groups[group2]);
    std::swap(node_counts[group1], node_counts[group2]);

    // Swap edge_counts matrix rows and columns
    for (int s = 0; s < num_groups; s++) {
        std::swap(edge_counts[group1][s], edge_counts[group2][s]);
    }
    for (int r = 0; r < num_groups; r++) {
        std::swap(edge_counts[r][group1], edge_counts[r][group2]);
    }
    std::swap(edge_counts_sum[group1], edge_counts_sum[group2]);

    // Swap weight_counts matrix rows and columns (weighted mode only)
    if (weighted_SBM) {
        for (int s = 0; s < num_groups; s++) {
            std::swap(weight_counts[group1][s], weight_counts[group2][s]);
        }
        for (int r = 0; r < num_groups; r++) {
            std::swap(weight_counts[r][group1], weight_counts[r][group2]);
        }
        std::swap(weight_counts_sum[group1], weight_counts_sum[group2]);
    }

    // Swap group score sums
    std::swap(group_score_sums[group1], group_score_sums[group2]);

    // Update partition references for moved nodes
    for (int node : group_members[group1]) {
        partition[node] = group1;
    }
    for (int node : group_members[group2]) {
        partition[node] = group2;
    }
}