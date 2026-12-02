"""Fit the model to the international football network, as in the paper.

Writes to results/, for the coupled model and, for comparison, the independent
model: scores_<model>.csv (one row per nation), parameters_<model>.csv (posterior
means and 90% HDIs), knockouts_<model>.csv (predictions for the 32 knockout
matches of the 2026 World Cup) and loo_<model>.csv (leave-one-match-out
cross-validation of the group-stage results); see predict.py.  For the coupled
model it also writes ess_coupled.csv: the package's convergence diagnostics
(Result.diagnostics_df: bulk and tail ESS and R-hat), behind the paper's table of
Monte Carlo moves.  It also draws figures/football_scores.png, the coupled
model's scores by group, with community_hierarchy.plot_node_properties.
"""

from pathlib import Path

import networkx as nx

import community_hierarchy as ch

from predict import knockout_probabilities

HERE = Path(__file__).parent

# 4 chains x (500 warm-up + 2,500 recorded samples), 10 sweeps per sample.
SETTINGS = dict(num_chains=4, num_samples=2500, num_warmup=500, seed=1)

# The paper's colours for groups G1-G12 of this fit (by region and strength).
COLORS = ["#880e4f", "#558b2f", "#5d3a1a", "#1565c0", "#039be5", "#880e4f",
          "#0277bd", "#33691e", "#e07820", "#ffc107", "#7f0000", "#4a148c"]

OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES = HERE / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

G = nx.read_gml(HERE / "data" / "football.gml")

for interaction in ("coupled", "independent"):
    result = ch.fit(
        G,
        ch.Config(interaction=interaction),
        **SETTINGS,
    )
    result.node_properties_df().to_csv(OUT / f"scores_{interaction}.csv", index=False)
    result.network_properties_df().to_csv(
        OUT / f"parameters_{interaction}.csv", index=False
    )
    knockout_probabilities(result).to_csv(OUT / f"knockouts_{interaction}.csv", index=False)
    loo = result._direction_loo_edges()[["winner", "loser", "draw", "elpd", "pareto_k", "p_win"]]
    loo.to_csv(OUT / f"loo_{interaction}.csv", index=False)
    if interaction == "coupled":
        result.diagnostics_df().to_csv(OUT / "ess_coupled.csv", index=False)
        ch.plot_node_properties(result, colors=COLORS,
                                output_filename=FIGURES / "football_scores.png")
    print(result.network_properties_df().round(3).to_string(index=False))
