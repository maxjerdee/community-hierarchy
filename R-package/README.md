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
