"""Fit the model to the citation network of 80 journals, as in the paper.

Reads network from examples/data/journal_citations.gml

Writes results of the coupled model to examples/paper/journal_citations/results/

The weighting network partitions mix slowly, so we use parallel tempering to improve convergence.
"""

import networkx as nx

import community_hierarchy as ch

# Run settings: 4 chains, each with 1,000 warm-up and 5,000 recorded samples (10 sweeps
# of the nodes per sample) and 8 parallel-tempering temperatures
SETTINGS = dict(num_chains=4, num_samples=5000, num_warmup=1000, num_tempering_chains=8, seed=1)

# The network: an edge from the citing journal to the cited one, weighted by the
# number of citations.
G = nx.read_gml("../../data/journal_citations.gml")

# The weighted SBM models the citation counts as connection strengths.
result = ch.fit(
    G,
    ch.Config(weighted_SBM=True),
    source_high_rank=False,  # an edge u -> v is a citation of v by u: v wins
    **SETTINGS,
)

# Posterior summaries: each journal's score and consensus group, and the network-level
# parameters (mean, sd and 90% interval).  plot.py draws the figure from these.
result.node_properties_df().to_csv("results/scores_coupled.csv", index=False)
result.network_properties_df().to_csv("results/parameters_coupled.csv", index=False)
print(result.network_properties_df().round(3).to_string(index=False))
