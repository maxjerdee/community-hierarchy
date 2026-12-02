# communityhierarchy (R)

R interface to [community-hierarchy](https://github.com/maxjerdee/community-hierarchy):
joint inference of communities and ranking in directed networks of wins, losses and
draws, and of how much of the ranking the communities explain.  It runs the same C++
sampler as the Python package; with the same seed, the two give identical samples.

## Install

```r
# from R-universe (binaries for Windows, macOS and Linux)
install.packages("communityhierarchy",
                 repos = c("https://maxjerdee.r-universe.dev", "https://cloud.r-project.org"))
# or from source on GitHub (needs a C++17 compiler)
remotes::install_github("maxjerdee/community-hierarchy", subdir = "R-package")
```

## Example

International football 2023-2026, up to the World Cup knockout stage: an edge from the
winner to the loser of each competitive match, or a draw (`type = "neutral"`).

```r
library(communityhierarchy)

url <- paste0("https://raw.githubusercontent.com/maxjerdee/community-hierarchy/main/",
              "examples/paper/international_football/data/football.gml")
gml <- tempfile(fileext = ".gml")
download.file(url, gml)
G <- igraph::read_graph(gml, format = "gml")
igraph::V(G)$name <- igraph::V(G)$label   # GML keeps the team names in "label"

fit <- ch_fit(G, seed = 1)   # seed set for reproducibility; about a minute
fit
#> <ch_fit>, 4000 samples: num_groups 12.0 [11, 13], total_depth 4.33 [3.25, 5.46], alignment 0.63 [0.46, 0.82]

network_properties(fit)          # posterior mean, sd and 90% interval of each parameter
#>    parameter    mean    std  hdi_lo  hdi_hi
#> 1 num_groups 12.0445 0.5732 11.0000 13.0000
#> 2total_depth  4.3251 0.7577  3.2541  5.4638
#> 3  alignment  0.6345 0.1094  0.4641  0.8213
#> ...

node_properties(fit)             # score and consensus group of every node
#>        node score_mean score_std group group_score_mean
#> 1     Spain      5.883    1.0282    10            1.507
#> 2 Argentina      4.697    1.0165    12            2.904
#> 3    France      4.378    0.9846     9            1.504
#> ...

direction_probabilities(fit, "Spain", "Argentina", draws_allowed = FALSE)
#>     Spain Argentina
#>      0.73      0.27
```

The results are those of the Python package with the same seed; groups are numbered
from 1 rather than 0.

`G` is a directed igraph graph, as here, or a data frame of edges (winner, loser, and
optionally `type` and `weight`).  An edge u -> v means u beat v; pass
`source_high_rank = FALSE` when the target is the winner (citations, nominations).
Edges with `type = "neutral"` are draws.  When edges carry weights other than 1, the
communities use the weighted SBM by default (`ch_config(weighted_SBM = FALSE)` counts
weights as repeated interactions instead).
The model and its options are documented at
<https://community-hierarchy.readthedocs.io>; in R, see `?ch_fit` and `?ch_config`.

## Differences from the Python package

| Python | R |
|---|---|
| `fit(Config(...), G, ...)` | `ch_fit(G, ch_config(...), ...)` |
| groups numbered from 0 | groups numbered from 1 |
| `result.to_frame()` | `samples(fit)`, `samples(fit, "scores")`, `samples(fit, "groups")` |
| default seed from numpy | default seed from R's generator (`set.seed()` makes it repeatable) |

Both start from the same default state, computed by the C++ core (greedy-modularity
groups and win-fraction scores), so with the same seed they give identical samples
(Python 0.6.0 or later).

## Development

The C++ core in `src/` is a copy of the repository's `src/`.  Edit it there, then

```bash
python tools/sync_r_core.py               # copy into R-package/src/
Rscript -e 'Rcpp::compileAttributes("R-package"); roxygen2::roxygenise("R-package")'
R CMD build R-package && R CMD check --as-cran communityhierarchy_*.tar.gz
```

`tests/python/test_build.py` fails if the copy is out of date.  The parity
fixture in `tests/testthat/fixtures/` is made by `tools/make_r_parity_fixture.py`.
