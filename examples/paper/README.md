# Paper figures

Code to reproduce the main figures of the paper for the two public datasets:
international football and journal citations. The high-school friendship
networks (Add Health) cannot be redistributed, so they are not included.

The networks are in [`examples/data/`](../data/), as GML.  Each folder has the same layout:

| File | What it does |
|---|---|
| `fit.py` (football: `fit_and_predict.py`) | loads the network, fits the model with the paper's settings, writes `results/` |
| `plot.py` | draws `figures/` from `results/`, without refitting |
| `results/` | the tables the fit writes (committed) |
| `figures/` | the paper's figures, drawn by `plot.py` (committed) |

```bash
pip install community-hierarchy
cd international_football
python fit_and_predict.py   # results/, and prints the predictions: 2026 knockouts vs the market, cross-validation
python plot.py              # figures/football_scores.png, figures/football_diffs.png
cd ../journal_citations
python fit.py            # about 35 minutes: results/
python plot.py           # figures/journal_scores.png
```

Each fit script holds the settings behind the committed results and the paper's
figures:

- football: 4 chains, 500 warm-up and 2,500 recorded samples, 10 sweeps per
  sample, seed 1 (about 2 minutes per model); `fit_and_predict.py` also writes each
  model's convergence diagnostics (bulk ESS, R-hat) to
  `results/ess_<model>.csv`;
- journals: 4 chains, 1,000 warm-up and 5,000 recorded samples, each chain run at
  8 temperatures (parallel tempering), seed 1 (about 35 minutes). The weighted network mixes slowly
  between competing partitions without tempering.

Times are for a 16-core desktop, with the four chains running in parallel. For a
fit in under a minute with the default settings, see the
[international football](../international_football/example.py) and
[journal citations](../journal_citations/example.py) examples.

The fit scripts save two tables per model (football fits the coupled and independent
models, the journals only the coupled one):

- `scores_<model>.csv` from `Result.node_properties_df()`: each node's posterior
  mean score and standard deviation, its group in the consensus partition
  (maximum-overlap consensus of Peixoto 2021, with the number of groups free),
  and the group's mean score.
- `parameters_<model>.csv` from `Result.network_properties_df()`: posterior
  means and 90% highest-density intervals of the network-level parameters
  (σ_b, σ_w, the alignment α, the draws parameter, densities, number of groups).

`<model>` is `coupled` (group mean scores and individual scores fitted jointly,
the model of the paper) or `independent` (the community and hierarchy models
fitted separately, for comparison).

## International football

[`examples/data/international_football.gml`](../data/international_football.gml): 216 national teams. One edge per match in
competitive international fixtures (World Cup, continental championships, Nations
Leagues and their qualifiers; no friendlies) from 1 September 2023 to the end of
the 2026 World Cup group stage. A decisive match is a `dominant` edge from winner
to loser; a draw is a `neutral` edge. Each edge also records the match's `date`,
`tournament` and `score` (the winner's goals first; a draw as home-away), and
`penalties`, the winner, for a draw decided by a shootout. The model uses only the
edge `type`. Node attribute `in_wc2026` marks the 48
teams in the 2026 World Cup. Source: M. Jürisoo, *International football results
from 1872*, https://github.com/martj42/international_results (CC0).

`fit_and_predict.py` also compares the coupled and independent models' predictions,
which need the posterior samples: it writes `results/knockouts_<model>.csv` and
`results/loo_summary_<model>.csv` and `results/loo_edges_<model>.csv`, and prints

- the 32 knockout matches of the 2026 World Cup, which are out of sample, against
  the betting market (its de-vigged pre-match probabilities are listed in
  `fit_and_predict.py`): the accuracy of each and the log-likelihood of the
  results;
- leave-one-match-out cross-validation of the 1,641 decisive group-stage results
  (PSIS-LOO, Vehtari, Gelman & Gabry 2017): accuracy and log-likelihood of
  each model, and the coupled − independent difference with its standard error.

`plot.py` draws the coupled model's scores with `community_hierarchy.plot_node_properties`,
in the paper's colours, with the strongest team of each group named; and each team's
coupled against its independent score, with the nations the paper names labelled.

## Journal citations

[`examples/data/journal_citations.gml`](../data/journal_citations.gml): 80 journals across fields. An edge u → v with
weight w means that articles u published in 2023 cite articles v published in
2019–2023 w times (1.7 million citations in all; pairs exchanging a single
citation are dropped). The journals are selected from the 90 most-cited of
2019–2023 by repeatedly removing the one exchanging the fewest citations with
the rest, until 80 remain; the first removed are the clinical journals (NEJM,
The Lancet, JAMA, BMJ and others), heavily cited from outside the set but barely
connected to it. Node attributes: `name`, `openalex_id`, `cited_by`. The model is fitted with
`weighted_SBM=True`. Source: OpenAlex (CC0), https://openalex.org.

Each edge is a citation from the citing journal to the cited one, and `fit.py`
passes `source_high_rank=False` so that being cited counts as the win: higher
scores are higher status, with no sign flip. `plot.py` draws the scores with
`community_hierarchy.plot_node_properties` in the paper's colours, with the
highest-status journal of each group named.
