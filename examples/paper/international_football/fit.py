"""Fit the model to the international football network, as in the paper.

Writes to results/, for the coupled model and, for comparison, the independent
model: scores_<model>.csv (one row per nation), parameters_<model>.csv (posterior
means and 90% HDIs), knockouts_<model>.csv (predictions for the 32 knockout
matches of the 2026 World Cup) and loo_<model>.csv (leave-one-match-out
cross-validation of the group-stage results); see predict.py.

About 5 minutes per model on a 16-core desktop, the four chains running in parallel.
"""

from pathlib import Path

import networkx as nx

import community_hierarchy as ch

from predict import knockout_probabilities

HERE = Path(__file__).parent

# 4 chains x (1,000 warm-up + 5,000 recorded samples), 10 sweeps per sample.
SETTINGS = dict(num_chains=4, num_samples=5000, num_warmup=1000, seed=1)

OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

G = nx.read_gml(HERE / "data" / "football.gml")

for interaction in ("coupled", "independent"):
    result = ch.fit(
        ch.Config(interaction=interaction),
        G,
        **SETTINGS,
    )
    result.node_properties_df().to_csv(OUT / f"scores_{interaction}.csv", index=False)
    result.network_properties_df().to_csv(
        OUT / f"parameters_{interaction}.csv", index=False
    )
    knockout_probabilities(result).to_csv(OUT / f"knockouts_{interaction}.csv", index=False)
    loo = result.direction_loo_df()[["winner", "loser", "draw", "elpd", "pareto_k", "p_win"]]
    loo.to_csv(OUT / f"loo_{interaction}.csv", index=False)
    print(result.network_properties_df().round(3).to_string(index=False))
