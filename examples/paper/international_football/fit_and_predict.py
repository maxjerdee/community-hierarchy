"""Fit the model to the international football network and compare its predictions, as in the paper.

Reads network from examples/data/international_football.gml

Writes results of both the coupled and independent models to examples/paper/international_football/results/

Also compares the predictions of the two models, writes predictive results for each model to results/knockouts_<model>.csv,
results/loo_summary_<model>.csv and results/loo_edges_<model>.csv

1. Out of dataset: the 32 knockout matches of the 2026 World Cup, which are out of sample (the network
   ends with the group stage).  KNOCKOUTS below lists each (winner, loser, round, p_market). 
   Market odds derived from betting market prices at match start sourced from OddsPortal (https://www.oddsportal.com/soccer/world/world-cup-2026/)

2. Leave-one-match-out cross-validation (PSIS-LOO; Vehtari, Gelman & Gabry 2017) of the
   decisive group-stage matches: for each, the probability that the winner beats the loser
   given that the match is decided, from the posterior with that result left out. 
   Reports average accuracy and log-probability.
"""

import networkx as nx
import numpy as np
import pandas as pd

import community_hierarchy as ch

# Numbers of chains, samples and warmup iterations for the MCMC sampler, and the random seed.
SETTINGS = dict(num_chains=4, num_samples=2500, num_warmup=500, seed=1)

# The 32 knockout matches of the 2026 World Cup
# (winner, loser, round, market_probability) Market odds
# derived from betting market prices at match start sourced from OddsPortal
# (https://www.oddsportal.com/soccer/world/world-cup-2026/)
KNOCKOUTS = [
    # Round of 32
    ("Canada", "South_Africa", "Round of 32", 0.7286),
    ("Brazil", "Japan", "Round of 32", 0.7498),
    ("Paraguay", "Germany", "Round of 32", 0.1132),
    ("Morocco", "Netherlands", "Round of 32", 0.4268),
    ("Norway", "Ivory_Coast", "Round of 32", 0.6336),
    ("France", "Sweden", "Round of 32", 0.8943),
    ("Mexico", "Ecuador", "Round of 32", 0.6471),
    ("England", "DR_Congo", "Round of 32", 0.9145),
    ("Belgium", "Senegal", "Round of 32", 0.6827),
    ("United_States", "Bosnia_and_Herzegovina", "Round of 32", 0.8679),
    ("Spain", "Austria", "Round of 32", 0.8861),
    ("Portugal", "Croatia", "Round of 32", 0.7703),
    ("Switzerland", "Algeria", "Round of 32", 0.6923),
    ("Egypt", "Australia", "Round of 32", 0.5902),
    ("Argentina", "Cape_Verde", "Round of 32", 0.9524),
    ("Colombia", "Ghana", "Round of 32", 0.8612),
    # Round of 16
    ("France", "Paraguay", "Round of 16", 0.9375),
    ("Morocco", "Canada", "Round of 16", 0.7337),
    ("Norway", "Brazil", "Round of 16", 0.2674),
    ("England", "Mexico", "Round of 16", 0.5390),
    ("Spain", "Portugal", "Round of 16", 0.6667),
    ("Belgium", "United_States", "Round of 16", 0.4669),
    ("Argentina", "Egypt", "Round of 16", 0.9002),
    ("Switzerland", "Colombia", "Round of 16", 0.4000),  # on penalties
    # Quarter-finals
    ("France", "Morocco", "Quarter-finals", 0.8043),
    ("Spain", "Belgium", "Quarter-finals", 0.7756),
    ("England", "Norway", "Quarter-finals", 0.7059),
    ("Argentina", "Switzerland", "Quarter-finals", 0.7751),
    # Semi-finals
    ("Spain", "France", "Semi-finals", 0.4590),
    ("Argentina", "England", "Semi-finals", 0.4750),
    # Third place
    ("England", "France", "Third place", 0.3214),
    # Final
    ("Spain", "Argentina", "Final", 0.6160),
]

G = nx.read_gml("../../data/international_football.gml")

# Consider both models
loo_summary = {}
for interaction in ("coupled", "independent"):
    result = ch.fit(G, ch.Config(interaction=interaction), **SETTINGS)

    # Posterior summaries
    result.node_properties_df().to_csv(f"results/scores_{interaction}.csv", index=False)
    result.network_properties_df().to_csv(f"results/parameters_{interaction}.csv", index=False)

    # Out-of-sample test on knockout bracket outcomes. draws_allowed=False since these matches must have a winner.
    knockouts = pd.DataFrame(KNOCKOUTS, columns=["winner", "loser", "round", "p_market"])
    knockouts["p"] = [result.direction_probabilities(w, l, draws_allowed=False)[w]
                      for w, l in zip(knockouts.winner, knockouts.loser)]
    knockouts.to_csv(f"results/knockouts_{interaction}.csv", index=False)
  
    # In-sample test: leave-one-match-out cross-validation. We will only consider decisive matches 
    # for consistency with the knockout matches, so exclude the possibility of predicting a draw.
    loo_summary[interaction] = result.direction_loo(predict_neutral=False)
    pd.DataFrame([loo_summary[interaction]]).to_csv(f"results/loo_summary_{interaction}.csv",
                                                    index=False)

    # In order to compute the statistics of the log-likelihood difference between the two models,
    # we also need the per-match log-likelihoods for each model, which we can get from the loo dataframe.
    loo_edges = result._direction_loo_edges(predict_neutral=False)
    loo_edges.to_csv(f"results/loo_edges_{interaction}.csv", index=False)

    # Convergence diagnostics: bulk and tail ESS, and R-hat across chains. 
    result.diagnostics_df().to_csv(f"results/ess_{interaction}.csv", index=False)

    print(interaction)
    print(result.network_properties_df().round(3).to_string(index=False))

# Predictive tests:

# 1. Knockouts: each model's probability for the actual winner, next to the market's.
df = pd.read_csv("results/knockouts_coupled.csv").rename(columns={"p": "coupled", "p_market": "market"})
df["independent"] = pd.read_csv("results/knockouts_independent.csv")["p"]

print(f"{len(df)} knockout matches of the 2026 World Cup: probability given to the winner")
print(
    df[["round", "winner", "loser", "coupled", "independent", "market"]]
    .round(3)
    .to_string(index=False)
)

# Performance summaries:
# Accuracy: fraction of matches where the model's favorite won.  
# Log-likelihood: average log-probability given to the winners.
print(f"\n{'':12s} {'accuracy':>8s} {'log-likelihood':>15s} {'mean per match':>15s}")
for model in ("coupled", "independent", "market"):
    p = df[model]
    print(
        f"{model:12s} {int((p > 0.5).sum()):5d}/{len(p)} {np.log(p).sum():15.2f} {np.log(p).mean():15.3f}"
    )

# 2. Leave-one-out cross validation assessed on the decisive matches in the data set.
print(f"\nLeave-one-match-out cross-validation (PSIS-LOO) of the "
      f"{loo_summary['coupled']['accuracy_num']} decisive group-stage matches")
print(f"{'':12s} {'accuracy':>15s} {'mean log-likelihood':>22s}")
for m, r in loo_summary.items():
    print(f"{m:12s} {r['accuracy']:8.1%} ± {r['accuracy_se']:.1%} "
          f"{r['log_likelihood']:14.3f} ± {r['log_likelihood_se']:.3f}")

# We look at the differences in predictions across the model edges between the two models,
# Uncertainty is based upon which edge is selected to be predicted in the leave-out-one sample
logp = {m: np.log(pd.read_csv(f"results/loo_edges_{m}.csv").p_win) for m in loo_summary}
diff = logp["coupled"] - logp["independent"]
print(f"coupled - independent, summed log-likelihood: {diff.sum():+.1f} ± "
      f"{np.sqrt(len(diff)) * diff.std():.1f}")
