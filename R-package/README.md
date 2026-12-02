# communityhierarchy (R)

R interface to [community-hierarchy](https://github.com/maxjerdee/community-hierarchy):
joint inference of communities and ranks from a directed network, as well as the alignment between them. Implements the model of Jerdee, Bruch, Newman 2026 (link forthcoming) that couples the stochastic block model of groups to the Bradley-Terry model of hierarchies.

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

Load network into [igraph](https://r.igraph.org/) of international football outcomes 2023-2026, up to the World Cup knockout stage: edges run from the winner to the loser of each match or are labeled as a draw (`type = "neutral"`).

More broadly, `G` is a directed igraph graph (from a data frame of edges, make one with
`igraph::graph_from_data_frame()`), whose edges can carry `type` and `weight`.  An edge u -> v means u beat v; pass
`source_high_rank = FALSE` when the target is the winner (citations, nominations).

```r
url <- paste0("https://raw.githubusercontent.com/maxjerdee/community-hierarchy/main/",
              "examples/data/international_football.gml")
gml <- tempfile(fileext = ".gml")
download.file(url, gml)
G <- igraph::read_graph(gml, format = "gml")
```

Fit model to data (Markov Chain Monte Carlo) and summarize the samples from the posterior distribution

```r
fit <- ch_fit(G, seed = 1)   # seed set for reproducibility; about 20 seconds
#> Warning message:
#> The effective sample size of the partition is 13 (the bulk ESS of H_A_b; below 100), so
#> the groups may not be reliable. Pass a larger num_samples (and num_warmup) for results to report.
fit
#> <ch_fit>, 2000 samples: num_groups 12.1 [11, 13], total_depth 4.39 [3.18, 5.59], alignment 0.64 [0.47, 0.85]

network_properties(fit)          # posterior mean, sd and 90% interval of each parameter
#>     parameter    mean    std  hdi_lo  hdi_hi
#> 1  num_groups 12.1015 0.6159 11.0000 13.0000
#> 2 total_depth  4.3905 0.8131  3.1805  5.5875
#> 3   alignment  0.6394 0.1133  0.4750  0.8476
#> ...

node_properties(fit)             # score and consensus group of every node
#>        node score_mean score_std group group_score_mean
#> 1     Spain      6.010    1.1310    10            1.574
#> 2 Argentina      4.761    1.0760    12            2.987
#> 3    France      4.441    1.0447     9            1.572
#> ...
```

These results can also be used to make predictions (in this case the World Cup final, excluding possibility of a draw)
```r
direction_probabilities(fit, "Spain", "Argentina", draws_allowed = FALSE)
#>     Spain Argentina
#>      0.74      0.26
```

The model and its options are documented at
<https://community-hierarchy.readthedocs.io>; in R, see `?ch_fit` and `?ch_config`.

## Plots

Results can also be visualized
```r
plot_node_properties(fit)                       # scatter plot of scores and groups
plot_node_properties(fit, node_labels = "all")  # ... labelling every node
plot_adjacency_matrix(fit)                      # network's adjacency matrix ordered by ranked groups
plot_MCMC_entropy(fit)                          # description lengths across samples to observe MCMC mixing
```

## Development

Large language models have aided in developing this package. The core code has been read by the author and is checked against hand-coded analytic replication tests. For maintenance, details on the package code can be found at `docs/ARCHITECTURE.md`.
