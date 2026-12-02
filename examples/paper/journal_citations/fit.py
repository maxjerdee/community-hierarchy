"""Fit the model to the citation network of 80 journals, as in the paper.

Edges point from the citing journal to the cited one, weighted by the citation
count (2019-2023, OpenAlex), so the group model is the weighted SBM and being
cited is the win (source_high_rank=False).  Writes results/scores_coupled.csv
(one row per journal) and results/parameters_coupled.csv (posterior means and
90% HDIs), and draws figures/journal_scores.png, the scores by group, with
community_hierarchy.plot_node_properties.

The weighted network mixes slowly between competing partitions, so each chain is
run with parallel tempering: copies at 8 temperatures that swap states, so the
beta = 1 chain can cross between partitions.  About 35 minutes on a 16-core
desktop, the four chains running in parallel.
"""

from pathlib import Path

import networkx as nx

import community_hierarchy as ch

HERE = Path(__file__).parent

# 4 chains x (1,000 warm-up + 5,000 recorded samples), 10 sweeps per sample,
# each at 8 temperatures.
SETTINGS = dict(num_chains=4, num_samples=5000, num_warmup=1000, num_tempering_chains=8, seed=1)

# The paper's colours for groups G1-G17 of this fit (one hue per field).
COLORS = ["#9ecae1", "#bc8f6f", "#01665e", "#f16913", "#f3dc72", "#a1d99b",
          "#4292c6", "#d4a300", "#238b45", "#9e9ac8", "#8c510a", "#08519c",
          "#54278f", "#fb8072", "#9a9a9a", "#3a3a3a", "#d7191c"]

OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES = HERE / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

G = nx.read_gml(HERE / "data" / "journal_citations.gml")
# Journals by name rather than OpenAlex id (the node order is kept).
G = nx.relabel_nodes(G, nx.get_node_attributes(G, "name"))

result = ch.fit(
    ch.Config(weighted_SBM=True),
    G,
    source_high_rank=False,  # an edge u -> v is a citation of v by u: v wins
    **SETTINGS,
)
result.node_properties_df().to_csv(OUT / "scores_coupled.csv", index=False)
result.network_properties_df().to_csv(OUT / "parameters_coupled.csv", index=False)
ch.plot_node_properties(result, colors=COLORS, output_filename=FIGURES / "journal_scores.png")
print(result.network_properties_df().round(3).to_string(index=False))
