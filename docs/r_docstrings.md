# R documentation

Everything the R package serves, by help topic: the README, the package page
(`?communityhierarchy`, from the DESCRIPTION and the package's roxygen block)
and each function's help page, in the order of the API page.  Edit the text
between a block's markers, then run `python tools/r_docstrings.py push` to write
it back into `R-package/` (`pull` regenerates this file from the sources), and
regenerate the help pages with
`python tools/sync_r_core.py && cd R-package && Rscript -e 'roxygen2::roxygenise()'`.

## `README.md`

### README

<!-- doc README -->
# communityhierarchy (R)

R interface to [community-hierarchy](https://github.com/maxjerdee/community-hierarchy):
joint inference of communities and ranks from a directed network, as well as the alignment between them. Implements a model that couples the stochastic block model of groups to the Bradley-Terry model of hierarchies ([Jerdee, Bruch, and Newman 2026](https://arxiv.org/abs/2612.13918)).

## Install

From R-universe (built distribution)
```r
install.packages("communityhierarchy",
                 repos = c("https://maxjerdee.r-universe.dev", "https://cloud.r-project.org"))
```
or from source (requires a C++ compiler)
```r
remotes::install_github("maxjerdee/community-hierarchy", subdir = "R-package")
```

## Example
Load library with
```r
library(communityhierarchy)
```

Load into [igraph](https://r.igraph.org/) the network of English football in 2024-25: the Premier League, the Championship and League One.  Edges run from the winner to the loser of each match or are labeled as a draw (`type = "neutral"`). 

More broadly, `G` is a directed igraph graph (from a data frame of edges, make one with
`igraph::graph_from_data_frame()`), whose edges can carry `type` and `weight`.  An edge u -> v means u beat v; pass
`source_high_rank = FALSE` when the target is the winner (citations, nominations).

```r
url <- paste0("https://raw.githubusercontent.com/maxjerdee/community-hierarchy/main/",
              "examples/data/english_football.gml")
gml <- tempfile(fileext = ".gml")
download.file(url, gml)
G <- igraph::read_graph(gml, format = "gml")
```

Fit model to data (Markov Chain Monte Carlo) and summarize the samples from the posterior distribution

```r
fit <- ch_fit(G, seed = 1)   # seed set for reproducibility; about 10 seconds
fit
#> <ch_fit>, 2000 samples: num_groups 3.0 [3, 3], total_depth 4.13 [1.22, 7.24], alignment 0.85 [0.66, 1.00]

network_properties(fit)          # posterior mean, sd and 90% interval of each parameter
#>     parameter   mean    std hdi_lo hdi_hi
#> 1  num_groups 3.0195 0.1383 3.0000 3.0000
#> 2 total_depth 4.1310 3.5955 1.2172 7.2432
#> 3   alignment 0.8514 0.1352 0.6604 0.9997
#> ...

node_properties(fit)             # score and consensus group of every node
#>              node score_mean score_std group group_score_mean
#> 1       Liverpool      2.981     2.419     3            1.823
#> 2         Arsenal      2.797     2.415     3            1.823
#> 3 Manchester City      2.629     2.420     3            1.823
#> ...
```

The three groups are the three leagues, numbered from the lowest mean score: group 3 is the Premier League, 2 the Championship and 1 League One.  The leagues meet only in cup matches, so how far apart they are is uncertain: every score has a standard deviation of about 2.4, while a club's score relative to its league's mean has one of about 0.35.

These results can also be used to make predictions, here of a match between the Premier League and Championship winners
```r
direction_probabilities(fit, "Liverpool", "Leeds United")
#>    Liverpool         draw Leeds United
#>         0.74         0.17         0.08
```

The model and its options are documented at
<https://community-hierarchy.readthedocs.io>; in R, see `?ch_fit` and `?ch_config`.

## Plots

Results can also be visualized
```r
plot_node_properties(fit, node_labels = "all")  # scatter plot of scores and groups, labelling every club
plot_adjacency_matrix(fit)                      # network's adjacency matrix ordered by ranked groups
plot_MCMC_entropy(fit)                          # description lengths across samples to observe MCMC mixing
```

## Development

Large language models have aided in developing this package. The core code has been read by the author and is checked against hand-coded analytic replication tests. For maintenance, details on the package code can be found at `docs/ARCHITECTURE.md`.

<!-- end -->
<sub>R-package/README.md</sub>

## `?communityhierarchy`

### DESCRIPTION:Title

<!-- doc DESCRIPTION:Title -->
Joint Inference of Communities and Hierarchy in Directed Networks
<!-- end -->
<sub>R-package/DESCRIPTION</sub>

### DESCRIPTION:Description

<!-- doc DESCRIPTION:Description -->
Joint inference of communities and ranks from a directed network, as well as
the alignment between them. Implements a model that couples the stochastic block model of groups to the Bradley-Terry model of hierarchies (Jerdee, Bruch, and Newman 2026) <arXiv:2612.13918>.
<!-- end -->
<sub>R-package/DESCRIPTION</sub>

### roxygen:communityhierarchy

<!-- doc roxygen:communityhierarchy -->
@includeRmd README.md
@keywords internal
@useDynLib communityhierarchy, .registration = TRUE
@importFrom Rcpp sourceCpp
<!-- end -->
<sub>R-package/R/communityhierarchy-package.R</sub>

## `?ch_config`

### roxygen:ch_config

<!-- doc roxygen:ch_config -->
Configuration of the community-hierarchy model, passed to [ch_fit()]

Default configuration `ch_config()` couples the
degree-corrected SBM of groups to the Bradley-Terry model of ranks. Internal model parameters can be fixed to passed values but are inferred by default. 

@param groups_model Community structure model.  `"traditional_SBM"`:
  stochastic block model where the connection rate between each pair of groups
  is independently inferred (exponential prior).  `"planted_partition"`: SBM
  where all nodes in the same group connect at rate `density_in` and all nodes
  in different groups connect at rate `density_out`.  Both are degree-corrected
  unless `degree_correction = FALSE`.  Default `"traditional_SBM"`.
@param hierarchy_model Model of the interaction outcomes:
  `"bradley_terry_draws"`, the Davidson model, or the standard Bradley-Terry
  `"bradley_terry"` (`draws_parameter` fixed at 0; a graph with neutral edges
  is then an error).  Default: `"bradley_terry_draws"` if neutral interactions
  are present, else `"bradley_terry"`.
@param interaction `"coupled"`: scores modeled as group score plus an
  individual residual, with `between_group_depth` inferred.  `"independent"`:
  `between_group_depth` is fixed at 0, so scores and groups are inferred independently
  (unaligned).  Default `"coupled"`.
@param assortative,mixing_variation,variation_in,variation_out Experimental;
  leave out.
@param degree_correction Whether to degree-correct the stochastic block model
  that identifies groups.  Default `TRUE`.
@param within_group_depth Typical variation of individual scores, sigma_w (> 0).
  Default: inferred.
@param between_group_depth Typical variation of group scores, sigma_b (>= 0).
  Default: inferred.
@param draws_parameter Draw propensity nu (>= 0): a draw between i and j has
  weight `nu * exp((s_i + s_j) / 2)` against `exp(s_i)` and `exp(s_j)` for the
  two wins.  Default: inferred.
@param num_groups Number of communities to identify.  Default: inferred.
@param group_attribute Name of a node attribute to treat as fixed community
  labels (any values).  The partition is then not sampled.  Default `NULL`.
@param hierarchy_attribute Name of a numeric node attribute to treat as fixed
  scores.  The scores are then not sampled.  Default `NULL`.
@param weighted_SBM Model edge weights as real-valued strengths instead of as
  numbers of interactions.  The binary mask of edge existence is modeled by the
  choice of `groups_model`, and the weight layer by the non-nested,
  microcanonical model of Peixoto (2018).  Default: `TRUE` if any edge of the
  network that drives the communities (`group_graph` if given, else `G`) has a
  weight not equal to 1.

@return An object of class `ch_config`.
@seealso [ch_fit()]
@examples
ch_config()
ch_config(interaction = "independent")
ch_config(num_groups = 4)
@export
<!-- end -->
<sub>R-package/R/config.R</sub>

## `?ch_fit`

### roxygen:ch_fit

<!-- doc roxygen:ch_fit -->
Sample the posterior of the configured community-hierarchy model fit to a directed network.

@param G Interactions between nodes: a directed [igraph][igraph::igraph]
  graph (from a data frame of edges, make one with
  [igraph::graph_from_data_frame()]).  An edge with
  `type = "neutral"` counts as a draw in the Davidson model (e.g. a tie in
  sports, a reciprocated nomination in a social network); if edges have a
  `type`, every edge must be `"dominant"` or `"neutral"`.  Edges can carry
  `weight` attributes, which are modeled by a weighted SBM by default unless `weighted_SBM = FALSE` in [ch_config()].
@param config Model specification, from [ch_config()].  Default `ch_config()`.
@param group_graph If given, the model is fit in two-layer mode: this graph
  (an undirected igraph graph on the same vertex names)
  determines the groups while `G` determines the ranks (still coupled by the
  model).  Default `NULL`.
@param source_high_rank `TRUE`: a directed edge u -> v is a win for u over v.
  `FALSE`: a win for v over u.  Either way, higher scores mean higher rank.
  Default `TRUE`.
@param num_chains Independent chains (>= 1), run in parallel threads.
  Default 4.
@param num_samples Samples recorded per chain after warm-up (>= 0).  0 records
  the state after warm-up once, without moving it: with `num_warmup = 0`, the
  description length of a given `initial_partition` / `initial_scores`.
  Default 500, enough to see how the model works; `ch_fit()` warns when the
  effective sample size of the partition (of `H_A_b`) is below 100.
@param num_warmup Warm-up samples per chain before samples are recorded
  (>= 0).  Default 200.
@param sweeps_per_sample Sweeps, one proposal per node, between recorded
  samples (>= 1).  Default 10.
@param num_tempering_chains Parallel tempering replicas per chain (>= 1) on a
  geometric ladder of inverse temperatures up to 1; only the replica at 1, the
  posterior, is recorded.  Default 1 (no parallel tempering).
@param merge_split_enabled Collective merge/split moves (Peixoto 2020):
  expensive moves that often improve mixing over partitions.  Default `TRUE`.
@param initial_partition Starting community labels, one per node (any
  labels).  Default: greedy modularity (Clauset, Newman and Moore 2004) on the
  undirected network (or on `group_graph`).
@param initial_scores Starting scores, one per node, used as given.  Default:
  (wins - losses) / (wins + losses + draws) over distinct opponents.
@param initial_within_group_depth Starting value of the inferred sigma_w (> 0).
  Default: drawn from the hyperprior.
@param initial_between_group_depth Starting value of the inferred sigma_b (>= 0).
  Default: drawn from the hyperprior.
@param num_groups_fixed Hold the number of groups at that of the initial
  partition (`ch_config(num_groups = q)` fixes it at q).  Default `FALSE`.
@param seed Random seed in \[0, 2^30); chain c uses `seed + c`.  With the same
  seed a fit is identical on every platform and to the 'Python' package's.
  Default: drawn from R's random number generator, so [set.seed()] makes a
  fit repeatable.
@param timeout Wall-clock limit in seconds (> 0).  When it expires the fit
  stops and returns the samples recorded so far, with a warning.  Default
  `NULL` (no limit).  Interrupting (Esc or Ctrl-C) stops a fit at any time.
@param show_progress Print progress (warm-up and sampling) to the console.
  Default: `interactive()`.

@return An object of class `ch_fit`: the recorded samples, read with
  [network_properties()], [node_properties()], [consensus_partition()],
  [samples()], [diagnostics()], [direction_loo()],
  [direction_probabilities()], [mdl()] and the plots.
@examples
# Four players: a beats b and c, b beats c, c and d draw twice.
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral"),
  weight = c(1, 1, 1, 2)))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
print(fit)
@export
<!-- end -->
<sub>R-package/R/fit.R</sub>

## `?network_properties`

### roxygen:network_properties

<!-- doc roxygen:network_properties -->
Posterior summary of the network-level parameters

@param fit A fit from [ch_fit()].
@param prob Probability mass of the highest-density intervals, in (0, 1):
  each is the smallest interval holding that fraction of the samples.
  Default 0.90.
@return A data frame with columns `parameter`, `mean`, `std` (sample standard
  deviation), `hdi_lo` and `hdi_hi` (the highest-density interval).  One row
  for each of, in order, `num_groups`, `total_depth` (sigma_T), `alignment`
  (the fraction of score variance explained by the groups), `within_group_depth`
  (sigma_w), `between_group_depth` (sigma_b), `draws_parameter`, `density_in`,
  `density_out`, `variation_in`, `variation_out` and `degree_correction`.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
network_properties(fit)
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?node_properties`

### roxygen:node_properties

<!-- doc roxygen:node_properties -->
Inferred groups and scores of the nodes

@inheritParams network_properties
@param sort `TRUE`: rows sorted by `score_mean`, highest first.  `FALSE`: rows
  in the order of the vertices of `G`.  Default `TRUE`.
@return A data frame with one row per node, with columns `node` (the name in
  `G`), `score_mean`, `score_std` (posterior standard deviation), `group` (of
  [consensus_partition()]) and `group_score_mean` (mean of `score_mean` over
  the node's group).
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
head(node_properties(fit))  # the highest scores
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?consensus_partition`

### roxygen:consensus_partition

<!-- doc roxygen:consensus_partition -->
Point estimate of the partition

The maximum-overlap consensus (Peixoto 2021), as graph-tool's
`partition_overlap_center`: a greedy search for the partition that agrees
with the most node labels across the samples, after optimally relabelling
each sample.

@inheritParams network_properties
@param min_samples Minimum number of samples the consensus is based on.  The
  samples are thinned for efficiency to max(min_samples, ESS), ESS being the
  effective sample size of `H_A_b`, a proxy for partition mixing (the `H_A_b`
  row of [diagnostics()]).  All samples are used when there are fewer than
  `min_samples`; 0 disables thinning.  Default 1000.
@return An integer vector of group labels, named by node, numbered from 1 in
  order of ascending mean posterior score.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
consensus_partition(fit)
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?mdl`

### roxygen:mdl

<!-- doc roxygen:mdl -->
Minimum description length


@inheritParams network_properties
@return A number.
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?direction_probabilities`

### roxygen:direction_probabilities

<!-- doc roxygen:direction_probabilities -->
Predicted outcome of an interaction

Posterior-predictive probabilities of the outcomes of an interaction between
`a` and `b`.

@inheritParams network_properties
@param a,b Node names as given in the graph.
@param draws_allowed `TRUE`: include draws as an outcome.  `FALSE`: exclude
  them.  Default `TRUE`.
@return A vector of probabilities named by outcome: the winner, `a` or `b`,
  or `"draw"`.  For example `c(Spain = 0.62, draw = 0.24, Morocco = 0.14)`.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
direction_probabilities(fit, "a", "b")
direction_probabilities(fit, "a", "b", draws_allowed = FALSE)
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?direction_loo`

### roxygen:direction_loo

<!-- doc roxygen:direction_loo -->
Leave-one-out cross-validation of the interaction outcomes

Leave-one-out cross-validation of the interaction outcomes by Pareto-smoothed
importance sampling (PSIS-LOO; Vehtari, Gelman and Gabry 2017), as ArviZ's
`loo` and the `loo` package.

@inheritParams network_properties
@param predict_neutral `TRUE`: predict every outcome, win, loss or draw, with
  the Davidson model.  `FALSE`: predict only who wins the decisive
  interactions, knowing that they are decisive: with Bradley-Terry (the Davidson
  probabilities given that the interaction is a win or loss), each interaction
  left out of the posterior by its Bradley-Terry likelihood, so only who won is
  left out.  Default `TRUE`.
@return A list with `accuracy`: the share of decisive interactions whose winner
  had leave-one-out probability above 1/2 of beating the loser; and
  `log_likelihood`: the mean leave-one-out log probability of the outcome (the
  elpd per interaction).  Both with standard errors (`accuracy_se`,
  `log_likelihood_se`) and the numbers of interactions considered
  (`accuracy_num`, `log_likelihood_num`).
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
suppressWarnings(direction_loo(fit))  # few samples: some Pareto k > 0.7
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?samples`

### roxygen:samples

<!-- doc roxygen:samples -->
All recorded samples

@inheritParams network_properties
@param what `"parameters"`: a data frame with one row per sample.  In order,
  the columns are
  - `chain_id` (from 1) and `beta` (inverse temperature of the recorded
    replica);
  - the network parameters `num_groups`, `total_depth`, `alignment`,
    `within_group_depth`, `between_group_depth`, `draws_parameter`, `density_in`,
    `density_out`, `variation_in`, `variation_out` and `degree_correction`;
  - the description-length terms in nats: `H_A_b` (full SBM description
    length), of which `H_b` is the partition prior; `H_Adir_G_A_s_nu` (edge
    directions); `H_s_G_b_depths` (scores given the partition).

  `"scores"` or `"groups"`: a samples x nodes matrix of scores or of group
  labels (the sampler's own, from 1: a permutation of them is meaningless).
  Default `"parameters"`.
@return A data frame or a matrix.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
head(samples(fit))
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?diagnostics`

### roxygen:diagnostics

<!-- doc roxygen:diagnostics -->
MCMC convergence diagnostics

MCMC convergence diagnostics (Vehtari et al. 2021), reproducing ArviZ's
`ess(method = "bulk")` and `rhat()` (and the `posterior` package's `ess_bulk()`
and `rhat()`).

The bulk effective sample size (`ess_bulk`) is the number of independent draws
the correlated MCMC samples are worth, with each chain split in half so that
chains which disagree, or drift, lower it too.  R-hat compares the spread
between those half-chains with the spread within them, and is near 1 (below
about 1.01) when they agree.

@inheritParams network_properties
@return A data frame with columns `quantity`, `num_samples`, `ess_bulk` and
  `rhat`.  The first row is the median over the individual
  scores (each relative to the mean score of its sample), the second the SBM
  description length `H_A_b`, and the rest the network-level parameters of
  [network_properties()].  R-hat is `NaN` if only one chain is used or if the
  parameter is fixed.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 2, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
diagnostics(fit)
@export
<!-- end -->
<sub>R-package/R/result.R</sub>

## `?plot_node_properties`

### roxygen:plot_node_properties

<!-- doc roxygen:plot_node_properties -->
Scatter plot of the inferred groups and scores

Scores are plotted vertically, each with an error bar of +-1 posterior
standard deviation.  The consensus groups are arranged horizontally in
ascending order of mean score, each in its own colour with a horizontal line
at its mean score.  Draws on the current device (wrap in [grDevices::png()] or [grDevices::pdf()]
to save).

@param fit A fit from [ch_fit()], or the table of its [node_properties()] (e.g.
  read back from a saved CSV).
@param node_labels Node names above the error bars: of the highest-scoring
  node in each group (`"top"`), of every node (`"all"`), or of none
  (`"none"`).  Default `"top"`.
@param colors One colour per group, in the order G1, G2, ... (ascending mean
  score).  Default `NULL`: matplotlib's tab10 (tab20 for more than 10 groups),
  the colours of [plot_adjacency_matrix()].
@return The table of [node_properties()], invisibly.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
plot_node_properties(fit)
plot_node_properties(fit, node_labels = "all")
@export
<!-- end -->
<sub>R-package/R/plots.R</sub>

## `?plot_adjacency_matrix`

### roxygen:plot_adjacency_matrix

<!-- doc roxygen:plot_adjacency_matrix -->
Plot the adjacency matrix ordered by inferred community

The fitted network's adjacency matrix (row: the winner, or the first end of a
draw; column: the loser).  Nodes are sorted by ascending community mean
score, then by ascending score within each community.  Coloured strips on the
top and left edges of the matrix mark the communities, in the colours of
[plot_node_properties()], and lines their boundaries.  The grey scale runs
from white (no edge) to black (the heaviest edge).  Draws on the current
device.

@inheritParams network_properties
@param log_scale_weights Shade the edges by log(weight) rather than by weight;
  empty cells stay white.  Default `FALSE`.
@return The ordered matrix, with rows and columns named by node, invisibly.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 1, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
plot_adjacency_matrix(fit)
@export
<!-- end -->
<sub>R-package/R/plots.R</sub>

## `?plot_MCMC_entropy`

### roxygen:plot_MCMC_entropy

<!-- doc roxygen:plot_MCMC_entropy -->
Trace plot of the description length over the samples

One line per chain.  The description length of a sample is
`H_A_b + H_Adir_G_A_s_nu + H_s_G_b_depths` in nats (see [samples()]).  A
trace that is still drifting, or chains that sit at different levels, mean
the fit has not converged.  Draws on the current device.

@inheritParams network_properties
@return A data frame with `chain_id`, `sample` (index within the chain) and
  `description_length`, invisibly.
@examples
G <- igraph::graph_from_data_frame(data.frame(
  winner = c("a", "a", "b", "c"), loser = c("b", "c", "c", "d"),
  type = c("dominant", "dominant", "dominant", "neutral")))
fit <- ch_fit(G, num_chains = 2, num_samples = 50, num_warmup = 20,
              seed = 1, show_progress = FALSE)
plot_MCMC_entropy(fit)
@export
<!-- end -->
<sub>R-package/R/plots.R</sub>
