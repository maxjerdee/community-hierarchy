#define _USE_MATH_DEFINES
#include "MCMC_core.h"
#include "globals.h"
#include "distributions.h"
#include "helpers.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// cached := actual.  With throw_error, first throw if the sizes differ or an
// element differs by more than the tolerance (value_check's, for doubles).
template <class T>
void sync(std::vector<T>& cached, const std::vector<T>& actual, bool throw_error,
          const std::string& name, double tolerance = 0.0) {
    if (throw_error) {
        if (cached.size() != actual.size())
            throw std::runtime_error(name + " has " + std::to_string(cached.size()) +
                                     " entries, expected " + std::to_string(actual.size()));
        for (std::size_t r = 0; r < actual.size(); ++r)
            value_check(static_cast<double>(actual[r]), static_cast<double>(cached[r]), tolerance,
                        true, name + "[" + std::to_string(r) + "]");
    }
    cached = actual;
}

}  // namespace

/**
 * check_state_bookkeeping: recompute every cached quantity from the state
 * (partition, scores and parameters).  With throw_error, throw std::runtime_error
 * where a cached value differs from the recomputed one beyond the tolerance of
 * value_check, |cached - actual| <= tol + NUMERICAL_CHECK_REL_TOL |actual|; then
 * (or without throw_error, silently) replace the cache by the recomputed values.
 * The constructor calls it without throw_error to fill the cache, and MCMC_sweep
 * with throw_error after every sweep.
 */
void MCMC::check_state_bookkeeping(bool throw_error) {
    check_groups(throw_error);
    check_block_counts(throw_error);
    check_parameters(throw_error);
    check_entropies(throw_error);
}

// num_groups, node_counts, group_members, node_indices_in_groups, group_score_sums.
void MCMC::check_groups(bool throw_error) {
    const int q = *std::max_element(partition.begin(), partition.end()) + 1;
    num_groups = value_check(q, num_groups, NUMERICAL_CHECK_EPSILON, throw_error, "num_groups");

    std::vector<int> counts(num_groups, 0);
    std::vector<std::vector<int>> members(num_groups);
    std::vector<std::unordered_map<int, size_t>> positions(num_groups);
    std::vector<double> score_sums(num_groups, 0.0), abs_sums(num_groups, 0.0);
    for (int i = 0; i < n; i++) {
        const int r = partition[i];
        counts[r]++;
        members[r].push_back(i);
        positions[r][i] = members[r].size() - 1;  // for O(1) removal in flip_nodes
        score_sums[r] += scores[i];
        abs_sums[r] += std::abs(scores[i]);
    }

    sync(node_counts, counts, throw_error, "node_counts");
    if (throw_error) {  // the same members, in any order
        if (group_members.size() != members.size())
            throw std::runtime_error("group_members has " + std::to_string(group_members.size()) +
                                     " groups, expected " + std::to_string(members.size()));
        for (std::size_t r = 0; r < members.size(); r++) {
            std::vector<int> cached = group_members[r];
            std::sort(cached.begin(), cached.end());
            if (cached != members[r])
                throw std::runtime_error("group_members[" + std::to_string(r) +
                                         "] does not match the partition");
        }
    }
    group_members = members;
    node_indices_in_groups = positions;
    // Score sums accumulate += / -= round-off, relative to the size of the scores
    // summed, not of the sum: far in the depth priors' tails the scores of a group
    // are huge and nearly cancel (sigma_b >> sigma_w), so a sum of ~1 drifts by
    // ~1e-16 of scores ~1e12.
    if (throw_error) {
        if (group_score_sums.size() != score_sums.size())
            throw std::runtime_error("group_score_sums has the wrong length");
        for (std::size_t r = 0; r < score_sums.size(); r++)
            if (std::isnan(score_sums[r]) || std::isnan(group_score_sums[r]) ||
                std::abs(score_sums[r] - group_score_sums[r]) >
                    NUMERICAL_CHECK_EPSILON * std::max(1.0, std::abs(score_sums[r])) +
                        NUMERICAL_CHECK_REL_TOL * abs_sums[r])
                throw std::runtime_error(
                    "group_score_sums[" + std::to_string(r) +
                    "] mismatch: cached=" + std::to_string(group_score_sums[r]) +
                    ", actual=" + std::to_string(score_sums[r]));
    }
    group_score_sums = score_sums;
}

// edge_counts, edge_counts_sum; weighted_SBM: weight_counts, weight_counts_sum,
// nonzero_pairs.  Edge counts are binary (1 per neighbour) in weighted and
// two-layer mode, and multiplicities otherwise; weight_counts are the real sums.
void MCMC::check_block_counts(bool throw_error) {
    const int q = num_groups;
    std::vector<std::vector<int>> counts(q, std::vector<int>(q, 0));
    std::vector<std::vector<double>> weights(q, std::vector<double>(q, 0.0));
    for (int i = 0; i < n; i++)
        for (const auto& [j, w] : neighbors_com[i]) {
            const int r = partition[i], s = partition[j];
            counts[r][s] += (weighted_SBM || two_layer_mode) ? 1 : static_cast<int>(w);
            if (weighted_SBM) weights[r][s] += w;
        }
    std::vector<int> sums(q, 0);
    for (int r = 0; r < q; r++)
        for (int s = 0; s < q; s++) sums[r] += counts[r][s];

    if (throw_error && edge_counts.size() != static_cast<std::size_t>(q))
        throw std::runtime_error("edge_counts has " + std::to_string(edge_counts.size()) +
                                 " rows, expected num_groups=" + std::to_string(q));
    edge_counts.resize(q);
    for (int r = 0; r < q; r++)
        sync(edge_counts[r], counts[r], throw_error, "edge_counts[" + std::to_string(r) + "]");
    sync(edge_counts_sum, sums, throw_error, "edge_counts_sum");

    if (!weighted_SBM) return;
    // weight_counts accumulate += / -= in flip_nodes: tolerance relative to the
    // total weight.  nonzero_pairs is an integer and must match exactly.
    int nonzero = 0;
    std::vector<double> weight_sums(q, 0.0);
    for (int r = 0; r < q; r++) {
        for (int s = r; s < q; s++)
            if (counts[r][s] > 0) nonzero++;
        for (int s = 0; s < q; s++) weight_sums[r] += weights[r][s];
    }
    const double wtol = NUMERICAL_CHECK_EPSILON + NUMERICAL_CHECK_REL_TOL * 2.0 * w_total;
    if (throw_error && weight_counts.size() != static_cast<std::size_t>(q))
        throw std::runtime_error("weight_counts has the wrong number of rows");
    weight_counts.resize(q);
    for (int r = 0; r < q; r++)
        sync(weight_counts[r], weights[r], throw_error, "weight_counts[" + std::to_string(r) + "]",
             wtol);
    sync(weight_counts_sum, weight_sums, throw_error, "weight_counts_sum", wtol);
    if (throw_error && nonzero_pairs != nonzero)
        throw std::runtime_error(
            "Bookkeeping mismatch for nonzero_pairs: cached=" + std::to_string(nonzero_pairs) +
            ", actual=" + std::to_string(nonzero));
    nonzero_pairs = nonzero;
}

// Densities (initialised on the first call) and the concentrations of the
// variations.
void MCMC::check_parameters(bool throw_error) {
    // On first call, density_in < 0 indicates uninitialized state
    if (density_in < 0.0) {
        // Initialize to overall graph density
        density_in =
            static_cast<double>(m) / (static_cast<double>(n) * static_cast<double>(n) / 2.0);
        density_out = density_in;
    }

    // If not assortative, check density_out = density_in
    if (!assortative) {
        if (num_groups > 1) {
            density_out = value_check(density_in, density_out, NUMERICAL_CHECK_EPSILON, throw_error,
                                      "density_out");
        }
    }

    // === Validate concentration parameters ===
    // Convert variation parameters to concentration (for negative binomial)
    double concentration_in_actual = variation_to_concentration(variation_in);
    double concentration_out_actual = variation_to_concentration(variation_out);
    double degree_correction_concentration_actual = variation_to_concentration(degree_correction);

    concentration_in = value_check(concentration_in_actual, concentration_in,
                                   NUMERICAL_CHECK_EPSILON, throw_error, "concentration_in");
    concentration_out = value_check(concentration_out_actual, concentration_out,
                                    NUMERICAL_CHECK_EPSILON, throw_error, "concentration_out");
    degree_correction_concentration =
        value_check(degree_correction_concentration_actual, degree_correction_concentration,
                    NUMERICAL_CHECK_EPSILON, throw_error, "degree_correction_concentration");
}

// Every description-length term, recomputed from scratch.
void MCMC::check_entropies(bool throw_error) {
    // === Compute H_b: Partition entropy ===
    // H_b = -log P(b) with Peixoto's nonparametric partition prior (Peixoto 2017,
    // Phys. Rev. E 95, 012317), P(b) = P(b | n_r) P(n_r | q) P(q):
    //   log(n)                         P(q) uniform on 1..n
    //   log C(n-1, q-1)                P(n_r | q): uniform over the C(n-1, q-1)
    //                                  compositions of n into q non-empty group sizes
    //   log(n!) - sum_r log(n_r!)      P(b | n_r): uniform over labellings with those sizes
    double H_b_actual = std::log(n);
    H_b_actual += log_binom(n - 1, num_groups - 1);  // H(nb|q): Number of partitions
    H_b_actual += log_factorial(n);                  // H(b|nb): Group assignment entropy
    for (int r = 0; r < num_groups; r++) {
        H_b_actual -= log_factorial(node_counts[r]);  // Normalize by group size permutations
    }
    // Tolerance of the SBM entropies.  Their incremental updates add and subtract
    // log-factorial-sized terms, up to ~log((2m)!) + log(n!), and the round-off
    // scales with those terms, not with the total (H_M can be ~10 while its terms
    // are ~1e5).  So the relative part is taken of that term scale.
    const double sbm_tol =
        NUMERICAL_CHECK_EPSILON +
        NUMERICAL_CHECK_REL_TOL * (std::lgamma(2.0 * m + 1.0) + std::lgamma(n + 1.0));
    H_b = value_check(H_b_actual, H_b, sbm_tol, throw_error, "H_b");

    // === Compute H_M: Edge count distribution entropy ===
    // Sum of negative binomial entropies for within/between-group edge counts
    double H_M_actual = calculate_H_M();
    H_M = value_check(H_M_actual, H_M, sbm_tol, throw_error, "H_M");

    // === Compute H_k: Degree sequence entropy ===
    // Entropy of degree distribution given group structure
    double H_k_actual = calculate_H_k();
    H_k = value_check(H_k_actual, H_k, sbm_tol, throw_error, "H_k");

    // === Compute H_A_G_k_M_b: Adjacency matrix entropy ===
    // Entropy of specific edge placements given edge counts
    double H_A_G_k_M_b_actual = calculate_H_A_G_k_M_b();
    H_A_G_k_M_b = value_check(H_A_G_k_M_b_actual, H_A_G_k_M_b, sbm_tol, throw_error, "H_A_G_k_M_b");

    // === Compute total entropies ===
    // calculate_H_W returns -log P(W|A,μ̂,b): the description-length contribution
    // of the weight model, which is negative when the simplex fits well (density > 1).
    // Add it (not subtract) so that a good fit reduces total DL.
    if (weighted_SBM) {
        double H_W_actual = calculate_H_W();
        H_W = value_check(H_W_actual, H_W, sbm_tol, throw_error, "H_W");
    }
    double H_A_G_b_actual = H_A_G_k_M_b + H_k + H_M + H_W;
    H_A_G_b = value_check(H_A_G_b_actual, H_A_G_b, sbm_tol, throw_error, "H_A_G_b");

    // H(A,b) = H(A,G,b) + H(b)
    double H_A_b_actual = H_A_G_b + H_b;
    H_A_b = value_check(H_A_b_actual, H_A_b, sbm_tol, throw_error, "H_A_b");

    // === Compute hierarchy entropies ===
    // Entropy of the directed edges given the undirected edges and scores, Bradley-Terry
    double H_Adir_G_A_s_nu_actual = calculate_H_Adir_G_A_s_nu();
    H_Adir_G_A_s_nu = value_check(H_Adir_G_A_s_nu_actual, H_Adir_G_A_s_nu, NUMERICAL_CHECK_EPSILON,
                                  throw_error, "H_Adir_G_A_s_nu");
    // Entropy of the scores given the partition and depth parameters
    double H_s_G_b_depths_actual = calculate_H_s_G_b_depths();
    // H_s is a difference of sums of s_hat^2-sized terms; far in the depth priors'
    // tails (e.g. sigma_b ~ 1e5 on an edgeless graph, s_hat^2 ~ 1e10) rounding
    // alone exceeds an absolute 1e-6, so scale the tolerance with those terms.
    // One sweep of incremental updates was measured to drift by up to 1.4e-12
    // s_hat^2 (150 nodes, sigma_w ~ 0.02 << sigma_b, the terms ~ 1e6 cancelling
    // to H_s ~ -400); 1e-10 leaves a margin, and a real bookkeeping error is of the
    // order of a whole term.
    double s_hat_sq = 0.0;
    for (int i = 0; i < n; i++)
        s_hat_sq += scores[i] * scores[i] / (within_group_depth * within_group_depth);
    H_s_G_b_depths = value_check(H_s_G_b_depths_actual, H_s_G_b_depths,
                                 std::max(NUMERICAL_CHECK_EPSILON, 1e-10 * s_hat_sq), throw_error,
                                 "H_s_G_b_depths");
}

/**
 * calculate_H_k: Compute degree sequence entropy H(k|M,b)
 *
 * The e_r = edge_counts_sum[r] stubs of group r are spread over its n_r nodes by a
 * Dirichlet-multinomial with symmetric concentration kappa
 * (= degree_correction_concentration):
 *     P(k_r | e_r) = prod_{i in r} C(k_i + kappa - 1, k_i) / C(e_r + n_r kappa - 1, e_r).
 * kappa = 1 (degree_correction = 0.5) is the uniform distribution over the degree
 * sequences of each group, the uniform degree prior of the microcanonical DC-SBM
 * (Peixoto 2017, Phys. Rev. E 95, 012317).  kappa -> infinity (degree_correction
 * = 0) is the multinomial with equal node probabilities, i.e. no degree
 * correction; it is used beyond MAX_CONCENTRATION.  Higher degree_correction
 * allows more degree heterogeneity within groups (degree_correction is the Gini
 * coefficient of Gamma(kappa), helpers.h).
 *
 * @return H_k entropy value
 */
double MCMC::calculate_H_k() {
    double H_k_actual = 0.0;

    if (degree_correction_concentration < MAX_CONCENTRATION) {
        // For each group: multinomial coefficient for degree distribution
        for (int r = 0; r < num_groups; r++) {
            H_k_actual +=
                log_binom(edge_counts_sum[r] + node_counts[r] * degree_correction_concentration - 1,
                          node_counts[r] * degree_correction_concentration - 1);
        }

        // Subtract normalization for each node's degree
        for (int i = 0; i < n; i++) {
            H_k_actual -= log_binom(node_degrees[i] + degree_correction_concentration - 1,
                                    degree_correction_concentration - 1);
        }
    } else {
        // For very large concentration, approximate with multinomial
        for (int r = 0; r < num_groups; r++) {
            H_k_actual -= log_factorial(edge_counts_sum[r]);
            H_k_actual += edge_counts_sum[r] * std::log(node_counts[r]);
        }
        for (int i = 0; i < n; i++) {
            H_k_actual += log_factorial(node_degrees[i]);
        }
    }

    return H_k_actual;
}

/**
 * calculate_H_M: Compute edge count distribution entropy H(M|b)
 *
 * Each block-pair edge count is negative binomial, parameterised by its mean and a
 * concentration (shape) c -- the gamma-Poisson mixture: a Poisson count whose rate
 * is Gamma(shape c) with that mean, variance mean + mean^2 / c (log_neg_binom).
 * The means scale with the number of node pairs:
 * - Within-group: E[M_{rr}/2] = density_in * n[r]^2 / 2   (M_rr is stored doubled)
 * - Between-group: E[M_{rs}] = density_out * n[r] * n[s]
 * c is concentration_in / concentration_out, obtained from variation_in/out (the
 * Gini coefficient of Gamma(c), helpers.h):
 * - concentration=1 (variation 0.5): Geometric distribution
 * - concentration→∞ (variation 0): Poisson distribution (variance=mean)
 *
 * @return H_M entropy value
 */
double MCMC::calculate_H_M() {
    double H_M_actual = 0.0;

    // Sum over unique group pairs (r <= s to avoid double counting)
    for (int r = 0; r < num_groups; r++) {
        for (int s = r; s < num_groups; s++) {
            if (r == s) {
                // Within-group edges (undirected, so divide by 2)
                H_M_actual -= log_neg_binom(edge_counts[r][r] / 2.0,
                                            density_in * node_counts[r] * node_counts[r] / 2.0,
                                            concentration_in);
            } else {
                // Between-group edges
                H_M_actual -=
                    log_neg_binom(edge_counts[r][s], density_out * node_counts[r] * node_counts[s],
                                  concentration_out);
            }
        }
    }
    return H_M_actual;
}

/**
 * calculate_H_A_G_k_M_b: Compute adjacency matrix entropy H(A|k,M,b)
 *
 * The microcanonical degree-corrected SBM (Peixoto 2017, Phys. Rev. E 95, 012317):
 * the stubs are paired uniformly at random subject to the block edge counts e_rs,
 * giving
 *     P(A | k, e, b) = prod_{r<s} e_rs! prod_r e_rr!! prod_i k_i!
 *                      / ( prod_r e_r! prod_{i<j} A_ij! prod_i A_ii!! ),
 * so -log P = sum_{i<j} log A_ij! + sum_i log A_ii!! - sum_i log k_i!
 *             - sum_{r<s} log e_rs! - sum_r log e_rr!! + sum_r log e_r!.
 * Diagonal entries are stored doubled: e_rr = 2 x (edges inside r), hence the
 * double factorial.  The constructor rejects self-loops, so A_ii = 0 and its term
 * is dropped.
 *
 * The per-edge term sum_{i<j} log A_ij! is counted once per unordered pair (it
 * used to be counted for (i,j) and (j,i)).  It does not depend on the partition,
 * so it never affects the sampling, only H_A_G_k_M_b and the description length.
 * In weighted_SBM and two-layer mode the SBM graph is binary (A_ij in {0, 1}),
 * so the term is 0 and the loop is skipped (two-layer mode used to read the
 * group_adj weights here although the edge counts are binary).
 *
 * The incremental updates in flip_nodes carry only the partition-dependent terms.
 *
 * @return H_A_G_k_M_b entropy value
 */
double MCMC::calculate_H_A_G_k_M_b() {
    double H_A_G_k_M_b_actual = 0.0;

    // sum_{i<j} log A_ij!: multigraph mode only.
    if (!weighted_SBM && !two_layer_mode) {
        for (int i = 0; i < n; i++) {
            for (const auto& edge : neighbors_com[i]) {
                const int j = edge.first;
                const int A_ij = static_cast<int>(std::llround(edge.second));
                if (i < j) H_A_G_k_M_b_actual += log_factorial(A_ij);
            }
        }
    }
    for (int i = 0; i < n; i++) {
        // Normalize by degree factorial
        H_A_G_k_M_b_actual -= log_factorial(node_degrees[i]);
    }

    // Subtract group-level edge count factorials (unique pairs only)
    for (int r = 0; r < num_groups; r++) {
        for (int s = r; s < num_groups; s++) {
            if (r == s) {
                // Within-group: double factorial for undirected edges
                H_A_G_k_M_b_actual -= log_factorial2(edge_counts[r][r]);
            } else {
                // Between-group: regular factorial
                H_A_G_k_M_b_actual -= log_factorial(edge_counts[r][s]);
            }
        }
        // Add normalization for total group degree
        H_A_G_k_M_b_actual += log_factorial(edge_counts_sum[r]);
    }
    return H_A_G_k_M_b_actual;
}

/**
 * Weighted SBM entropy H_W = -log P(W|A,b).
 *
 * The weights between groups r and s are uniform on the simplex of their total
 * mu_rs, in the setting of Peixoto's nonparametric weighted SBM (Peixoto,
 * "Nonparametric weighted stochastic block models", Phys. Rev. E 97, 012306
 * (2018); the exact form below was not checked against an equation there),
 *     P(W_rs | mu_rs) = (m_rs - 1)! / mu_rs^(m_rs - 1),
 * and the totals of the Q block pairs joined by at least one edge are uniform on
 * the simplex of the total weight w,
 *     P(mu | w) = (Q - 1)! / w^(Q - 1).
 * A pair with no edges carries no weight (mu_rs = 0) and contributes no factor:
 * counting only the Q pairs with edges gives every partition a density over the
 * same m - 1 free weights, so the inferred partition does not depend on the unit
 * of weight.  (Counting all q(q+1)/2 pairs, as an earlier version did, makes it
 * depend on the unit: with weights below 1 it favours all-singleton partitions.)
 * Diagonal entries are stored doubled (2 m_rr, 2 mu_rr) and are halved on read.
 */
double MCMC::H_W_pair(int r, int s) const {
    const int m_rs = (r == s) ? edge_counts[r][r] / 2 : edge_counts[r][s];
    if (m_rs <= 0) return 0.0;
    const double mu_rs = (r == s) ? weight_counts[r][r] / 2.0 : weight_counts[r][s];
    return (m_rs - 1) * std::log(mu_rs) - log_factorial(m_rs - 1);
}

double MCMC::H_W_totals(int nonzero) const {
    if (w_total <= 0.0 || nonzero <= 1) return 0.0;
    return (nonzero - 1) * std::log(w_total) - log_factorial(nonzero - 1);
}

double MCMC::calculate_H_W() {
    double h = 0.0;
    int nonzero = 0;
    for (int r = 0; r < num_groups; r++) {
        for (int s = r; s < num_groups; s++) {
            h += H_W_pair(r, s);
            if (edge_counts[r][s] > 0) nonzero++;
        }
    }
    return h + H_W_totals(nonzero);
}

/**
 * calculate_H_Adir_G_A_s_nu: Compute the outcome entropy H(Adir|A,s,nu)
 *
 * Each unordered pair {i, j} with A^dir_ij = w_ij + w_ji + t_ij interactions has
 * multinomial outcome counts (w_ij wins of i, w_ji wins of j, t_ij draws):
 *     P(Adir|A,s) = prod_{i<j} A^dir_ij! / (w_ij! w_ji! t_ij!) p_ij^w_ij p_ji^w_ji p_draw^t_ij,
 * with Davidson's (1970, J. Am. Stat. Assoc. 65:317) extension of the
 * Bradley-Terry model to draws, pi_i = exp(s_i):
 *     p_ij  = pi_i / Z,   p_draw = nu sqrt(pi_i pi_j) / Z,
 *     Z     = pi_i + pi_j + nu sqrt(pi_i pi_j).
 * nu = 0 is plain Bradley-Terry; with draws_parameter fixed at 0 the draws are not
 * outcomes (draws_in_direction_model = false) and t_ij is dropped from A^dir.
 * The multinomial coefficients are the constant H_Adir_counts_term (constructor).
 */
double MCMC::calculate_H_Adir_G_A_s_nu() {
    double H_Adir_G_A_s_nu_actual = 0.0;
    const double log_nu = std::log(draws_parameter);
    // Iterate over all undirected edges
    for (int i = 0; i < n; i++) {
        for (const auto& edge : wins[i]) {
            int j = edge.first;
            double Awins_ij = edge.second;
            double log_p_win_ij =
                scores[i] - davidson_log_z(scores[i], scores[j], log_nu);  // P(i -> j|i - j)
            H_Adir_G_A_s_nu_actual -= Awins_ij * log_p_win_ij;
        }
        for (const auto& edge : draws[i]) {
            int j = edge.first;
            double Adraws_ij = edge.second;
            if (i < j) {
                double log_p_draw_ij =
                    davidson_log_draw(scores[i], scores[j], log_nu) -
                    davidson_log_z(scores[i], scores[j], log_nu);  // P(i <-> j|i - j)
                H_Adir_G_A_s_nu_actual -= Adraws_ij * log_p_draw_ij;
            }
        }
    }
    H_Adir_G_A_s_nu_actual += H_Adir_counts_term;
    return H_Adir_G_A_s_nu_actual;
}

/*
* calculate_H_s_G_b_depths: Compute score entropy H(s|b,depths)
*
* s_i = m_{b_i} + e_i with independent group means m_r ~ N(0, sigma_b^2/2) and
* deviations e_i ~ N(0, sigma_w^2/2); the group means are integrated out
* analytically, leaving a Gaussian density over the scores themselves (below).
*
* @return H_s_G_b_depths entropy value
*/
double MCMC::calculate_H_s_G_b_depths() {
    // -log P(s | b, sigma_w, sigma_b), a density over the scores themselves:
    // s ~ N(0, sigma_w^2/2 I + sigma_b^2/2 B), B the same-group indicator, with each
    // group's mean integrated out.  Per node log(sqrt(pi) sigma_w) + s_i^2 / sigma_w^2,
    // per group score_prior_group_term(r).
    double H = n * (std::log(std::sqrt(M_PI)) + std::log(within_group_depth));
    const double inv_var = 1.0 / (within_group_depth * within_group_depth);
    for (int i = 0; i < n; i++) H += scores[i] * scores[i] * inv_var;
    for (int r = 0; r < num_groups; r++) H += score_prior_group_term(r);
    return H;
}

double MCMC::score_prior_group_term(int r) const {
    const double rho = between_group_depth * between_group_depth / (within_group_depth * within_group_depth);
    const double f2 = 1.0 / (1.0 + node_counts[r] * rho);
    const double S = group_score_sums[r];
    return -(0.5 * std::log(f2) + f2 * rho * S * S / (within_group_depth * within_group_depth));
}
