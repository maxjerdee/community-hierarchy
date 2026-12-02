"""Fit the model to the international football network, as in the paper.

Writes to results/, for the coupled model and, for comparison, the independent
model: scores_<model>.csv (one row per nation), parameters_<model>.csv (posterior
means and 90% HDIs), knockouts_<model>.csv (predictions for the 32 knockout
matches of the 2026 World Cup) and loo_<model>.csv (leave-one-match-out
cross-validation of the group-stage results); see predict.py.  For the coupled
model it also writes ess_coupled.csv: the package's convergence diagnostics
(Result.diagnostics_df: bulk and tail ESS and R-hat), behind the paper's table of
Monte Carlo moves.
"""

from pathlib import Path

import networkx as nx

import community_hierarchy as ch

from predict import knockout_probabilities

HERE = Path(__file__).parent

# 4 chains x (500 warm-up + 2,500 recorded samples), 10 sweeps per sample.
SETTINGS = dict(num_chains=4, num_samples=2500, num_warmup=500, seed=1)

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
    if interaction == "coupled":
        result.diagnostics_df().to_csv(OUT / "ess_coupled.csv", index=False)
    print(result.network_properties_df().round(3).to_string(index=False))
