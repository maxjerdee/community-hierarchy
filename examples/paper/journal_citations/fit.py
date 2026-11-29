"""Fit the model to the citation network of 80 journals, as in the paper.

Edges point from the citing journal to the cited one, weighted by the citation
count (2019-2023, OpenAlex), so the group model is the weighted SBM and being
cited is the win (source_high_rank=False).  Writes results/scores_coupled.csv
(one row per journal) and results/parameters_coupled.csv (posterior means and
90% HDIs).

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

OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

G = nx.read_gml(HERE / "data" / "journal_citations.gml")

result = ch.fit(
    ch.Config(weighted_SBM=True),
    G,
    source_high_rank=False,  # an edge u -> v is a citation of v by u: v wins
    **SETTINGS,
)
scores = result.node_properties_df()
scores["name"] = scores["node"].map(nx.get_node_attributes(G, "name"))
scores.to_csv(OUT / f"scores_coupled.csv", index=False)
result.network_properties_df().to_csv(OUT / f"parameters_coupled.csv", index=False)
print(result.network_properties_df().round(3).to_string(index=False))
