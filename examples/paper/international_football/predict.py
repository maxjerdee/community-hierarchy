"""Predictive comparison of the coupled and independent models.

Two tests, both on matches the model scores from the fitted posterior:

1. The 32 knockout matches of the 2026 World Cup, which are out of sample (the network
   ends with the group stage).  KNOCKOUTS lists each (winner, loser, round, p_market); a
   match decided on penalties counts as won by the team that advanced.  p_market is
   the betting market's probability that the winner beats the loser: de-vigged
   pre-match 1X2 odds (OddsPortal, Pinnacle for some round-of-16 matches), with the
   draw probability split in proportion to the two win probabilities.  The model's
   probability is the Bradley-Terry probability with no draws,
   exp(s_w) / (exp(s_w) + exp(s_l)), averaged over the posterior samples.

2. Leave-one-match-out cross-validation (PSIS-LOO) of the 2,134 group-stage results.
   For every posterior sample and match, the log-probability of the observed result
   under the fitted model of directions with draws,
       P(a beats b) = e^{s_a} / Z,   P(draw) = nu e^{(s_a + s_b)/2} / Z,
       Z = e^{s_a} + e^{s_b} + nu e^{(s_a + s_b)/2};
   Pareto-smoothed importance sampling (Vehtari, Gelman & Gabry 2017; the package's
   Result._direction_loo_edges, which reproduces arviz.loo) turns these into each match's
   leave-one-out log predictive density without refitting (only the result is left
   out; the match stays in the network).  The same weights give each decisive match's
   leave-one-out probability that the winner beats the loser given that the match is
   decided (p_win): accuracy and mean log p(winner) are reported over the decisive
   matches, and the elpd and its coupled - independent difference (with its
   standard error) over all matches.

fit.py calls knockout_probabilities() and result._direction_loo_edges() on each fit (they
need the samples) and writes results/knockouts_<model>.csv and results/loo_<model>.csv;
    python predict.py
prints the comparison.
"""

from pathlib import Path

import numpy as np
import pandas as pd

KNOCKOUTS = [
    # Round of 32
    ("Canada", "South Africa", "Round of 32", 0.7286),
    ("Brazil", "Japan", "Round of 32", 0.7498),
    ("Paraguay", "Germany", "Round of 32", 0.1132),
    ("Morocco", "Netherlands", "Round of 32", 0.4268),
    ("Norway", "Ivory Coast", "Round of 32", 0.6336),
    ("France", "Sweden", "Round of 32", 0.8943),
    ("Mexico", "Ecuador", "Round of 32", 0.6471),
    ("England", "DR Congo", "Round of 32", 0.9145),
    ("Belgium", "Senegal", "Round of 32", 0.6827),
    ("United States", "Bosnia and Herzegovina", "Round of 32", 0.8679),
    ("Spain", "Austria", "Round of 32", 0.8861),
    ("Portugal", "Croatia", "Round of 32", 0.7703),
    ("Switzerland", "Algeria", "Round of 32", 0.6923),
    ("Egypt", "Australia", "Round of 32", 0.5902),
    ("Argentina", "Cape Verde", "Round of 32", 0.9524),
    ("Colombia", "Ghana", "Round of 32", 0.8612),
    # Round of 16
    ("France", "Paraguay", "Round of 16", 0.9375),
    ("Morocco", "Canada", "Round of 16", 0.7337),
    ("Norway", "Brazil", "Round of 16", 0.2674),
    ("England", "Mexico", "Round of 16", 0.5390),
    ("Spain", "Portugal", "Round of 16", 0.6667),
    ("Belgium", "United States", "Round of 16", 0.4669),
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


def knockout_probabilities(result):
    """One row per knockout: winner, loser, round, p_market and p, the model's
    probability that the winner beats the loser."""
    df = pd.DataFrame(KNOCKOUTS, columns=["winner", "loser", "round", "p_market"])
    winners = [w.replace(" ", "_") for w in df.winner]
    losers = [l.replace(" ", "_") for l in df.loser]
    df["p"] = [
        result.direction_probabilities(w, l, draws_allowed=False)[w] for w, l in zip(winners, losers)
    ]
    return df


if __name__ == "__main__":
    RESULTS = Path(__file__).parent / "results"

    df = pd.DataFrame(KNOCKOUTS, columns=["winner", "loser", "round", "market"])
    for model in ("coupled", "independent"):
        df[model] = pd.read_csv(RESULTS / f"knockouts_{model}.csv")["p"].values

    print(f"{len(df)} knockout matches of the 2026 World Cup: probability given to the winner")
    print(
        df[["round", "winner", "loser", "coupled", "independent", "market"]]
        .round(3)
        .to_string(index=False)
    )
    print(f"\n{'':12s} {'correct':>8s} {'log-likelihood':>15s} {'mean per match':>15s}")
    for model in ("coupled", "independent", "market"):
        p = df[model]
        print(
            f"{model:12s} {int((p > 0.5).sum()):5d}/{len(p)} {np.log(p).sum():15.2f} {np.log(p).mean():15.3f}"
        )

    loo = {m: pd.read_csv(RESULTS / f"loo_{m}.csv") for m in ("coupled", "independent")}
    decided = ~loo["coupled"].draw
    print(f"\nLeave-one-match-out cross-validation (PSIS-LOO) of {len(decided)} group-stage "
          f"matches; correct and log p over the {int(decided.sum())} decisive ones")
    rows = {m: {"elpd": d.elpd.sum(),
                "correct": f"{(d.p_win[decided] > 0.5).mean():.1%}",
                "mean log p(winner)": np.log(d.p_win[decided]).mean()}
            for m, d in loo.items()}
    diff = loo["coupled"].elpd - loo["independent"].elpd
    rows["difference"] = {"elpd": f"{diff.sum():+.1f} ± {np.sqrt(len(diff)) * diff.std():.1f}",
                          "correct": "", "mean log p(winner)": ""}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda x: f"{x:.3f}" if abs(x) < 1 else f"{x:.1f}"))
    bad = sum(int((d.pareto_k > 0.7).sum()) for d in loo.values())
    if bad:
        print(f"warning: {bad} matches with Pareto k > 0.7 (unreliable LOO estimates)")
