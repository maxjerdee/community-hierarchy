#ifndef FIT_RESULT_H
#define FIT_RESULT_H

#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct SampleState {
    int chain_id;
    double beta;
    std::vector<int> partition;
    std::vector<double> scores;
    int num_groups;
    double density_in, density_out;
    double variation_in, variation_out;
    double degree_correction;
    double individual_depth, group_depth;
    double draws_parameter;
    double H_A_b;
    double H_b, H_M, H_k, H_A_G_k_M_b, H_A_G_b;
    double H_Adir_G_A_s_nu;
    double H_s_G_b_depths;
    bool two_layer_mode = false;
    bool weighted_SBM = false;
    double H_W = 0.0;
};

// The scalar fields of a SampleState (everything but partition and scores), in
// the order of the bindings' sample tables, each read and written as a double.
// The bindings loop over this list to copy samples to and from Python and R, so a
// new field is added here and in SampleState, and nowhere else.
struct SampleField {
    enum Type { Int, Double, Bool };
    const char* name;
    Type type;
    double (*get)(const SampleState&);
    void (*set)(SampleState&, double);
};
const std::vector<SampleField>& sample_fields();

// The description length of a sample, in nats: H_A_b + H_Adir_G_A_s_nu +
// H_s_G_b_depths, minus the log joint probability of the network, the partition
// and the scores given the continuous parameters.
double description_length(const SampleState& s);

// Return type for network_properties(): one row per parameter.
struct NetworkPropertiesResult {
    std::vector<std::string> parameter;
    std::vector<double> mean;
    std::vector<double> std;
    std::vector<double> hdi_lo;
    std::vector<double> hdi_hi;
};

// Return type for node_properties(): one row per node (integer-indexed).
struct NodePropertiesResult {
    std::string mode_used;  // "consensus" or "mdl"
    std::vector<double> score_mean;
    std::vector<double> score_std;
    std::vector<int> group;
    std::vector<double> group_score_mean;
};

// sigma_T = sqrt(sigma_G^2 + sigma_I^2), the spread of the scores, and
// alignment = sigma_G^2 / sigma_T^2, the share of it that the groups explain (0 if
// sigma_T = 0).
double sigma_T(const SampleState& s);
double alignment(const SampleState& s);

// The network-level parameters of a sample, in display order: num_groups, the
// hierarchy summaries sigma_T and alignment, the hierarchy parameters, the SBM
// densities, then the fixed model settings.  The rows of network_properties() and
// network_diagnostics() (diagnostics.h), and the columns the bindings add to
// their sample tables.
struct NetworkParameter {
    const char* name;
    double (*get)(const SampleState&);
};
const std::vector<NetworkParameter>& network_parameters();

class FitResult {
public:
    FitResult() = default;
    FitResult(int num_nodes, std::vector<SampleState> samples);

    double mdl_value() const;
    std::vector<int> mdl_partition() const;
    // Point estimate of the partition.
    //   method = "moc"    (default) maximum-overlap consensus (Peixoto 2021,
    //                     PRX 11:021003) over ALL partitions, the number of
    //                     groups free, as graph-tool's partition_overlap_center;
    //   method = "moc_modal_k" the same with the number of groups held at the
    //                     posterior mode;
    //   method = "binder" Dahl's method at the modal K, then (refine = true) a
    //                     greedy single-node descent on the Binder loss with K held.
    // All use the samples thinned to max(min_samples, ESS of H_A_b), evenly
    // spaced (all of them if there are fewer than min_samples).  refine is
    // ignored by the MOC methods.
    std::vector<int> consensus_partition(const std::string& method = "moc", bool refine = true,
                                         int min_samples = 1000) const;
    static void refine_consensus(std::vector<int>& p, const std::vector<double>& C, int n);
    // Indices of the samples the consensus uses (see consensus_partition).
    std::vector<int> consensus_sample_indices(int min_samples = 1000) const;
    // Rank-normalised split-chain bulk ESS (Vehtari et al. 2021) of the SBM
    // description length H_A_b, pooled over chains; the thinning reference.
    double partition_ess() const;
    int modal_num_groups() const;
    std::vector<double> coincidence_matrix() const;
    std::vector<double> score_means() const;
    std::vector<double> score_stds() const;
    std::vector<double> direction_probabilities(int node_a, int node_b,
                                                bool draws_allowed = true) const;

    // New posterior-summary methods (C++ core; language wrappers convert to DataFrames).
    NetworkPropertiesResult network_properties(double prob = 0.90) const;
    NodePropertiesResult node_properties(const std::string& mode = "auto",
                                         const std::string& consensus_method = "moc") const;

    // Relabel group ids so group 0 has the lowest mean score, group 1 the next, etc.
    // score_means[i] is the mean score of node i.
    static std::vector<int> sort_groups_by_score(const std::vector<int>& partition,
                                                 const std::vector<double>& score_means);

    int num_nodes() const { return num_nodes_; }
    int num_samples() const { return static_cast<int>(samples_.size()); }
    const std::vector<SampleState>& samples() const { return samples_; }

protected:
    int num_nodes_ = 0;
    std::vector<SampleState> samples_;

private:
    int best_index() const;
    std::vector<int> binder_consensus(const std::vector<int>& idx, int modal_k, bool refine) const;
    std::vector<int> moc_consensus(const std::vector<int>& idx, int modal_k) const;
    std::vector<int> moc_unrestricted(const std::vector<int>& idx) const;
    static std::pair<double, double> hdi_bounds(std::vector<double> arr, double prob);
};

#endif  // FIT_RESULT_H
