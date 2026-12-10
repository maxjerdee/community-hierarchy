# community-hierarchy

[![Documentation Status][rtd-badge]][rtd-link]
[![PyPI version][pypi-version]][pypi-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

<!-- SPHINX-START -->

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/maxjerdee/community-hierarchy/workflows/CI/badge.svg
[actions-link]:             https://github.com/maxjerdee/community-hierarchy/actions
[conda-badge]:              https://img.shields.io/conda/vn/conda-forge/community-hierarchy
[conda-link]:               https://github.com/conda-forge/community-hierarchy-feedstock
[github-discussions-badge]: https://img.shields.io/static/v1?label=Discussions&message=Ask&color=blue&logo=github
[github-discussions-link]:  https://github.com/maxjerdee/community-hierarchy/discussions
[pypi-link]:                https://pypi.org/project/community-hierarchy/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/community-hierarchy
[pypi-version]:             https://img.shields.io/pypi/v/community-hierarchy
[rtd-badge]:                https://readthedocs.org/projects/community-hierarchy/badge/?version=stable
[rtd-link]:                 https://community-hierarchy.readthedocs.io/en/stable/

<!-- prettier-ignore-end -->

**Infer communities, hierarchies, and their connection in directed graphs**

*Maximilian Jerdee*

This package uses Bayesian inference to jointly infer communities and hierarchies of nodes in a directed network, as well as measure the interaction between those structures. We implement the method of [Jerdee, Bruch, and Newman (2026)](https://arxiv.org/abs/2612.13918) and reproduce [figures](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper) that analyze public networks of sports matches and citation flows.

## Installation
### Python
The package can be installed through [PyPI](https://pypi.org/project/community-hierarchy/)
```bash
pip install community-hierarchy
```
or built locally by cloning [this repository](https://github.com/maxjerdee/community-hierarchy) and running

```bash
pip install .
```

in the base directory (requires a C++ compiler).

### R
From R-universe (built distribution)
```r
install.packages("communityhierarchy",
                 repos = c("https://maxjerdee.r-universe.dev", "https://cloud.r-project.org"))
```
or from source (requires a C++ compiler)
```r
remotes::install_github("maxjerdee/community-hierarchy", subdir = "R-package")
```
Usage of the R package is detailed in [`R-package/`](https://github.com/maxjerdee/community-hierarchy/tree/main/R-package).

### Web
This code is ported to webassembly and can be run in browser as part of the [edgewise network explorer](https://maxjerdee.github.io/edgewise/?network=english-football.gml).

## Usage

Import the package as 
```python
import community_hierarchy as ch
```
note that the module name is `community_hierarchy` not `community-hierarchy` (Python module names cannot contain hyphens)


### Load a network
Networks are loaded with [NetworkX](https://networkx.org), here from a GML (Graph Modelling Language) file.
```python
import networkx as nx

# English football 2024-25: the Premier League, the Championship and League One.
# An edge runs from the winner to the loser of each match, or is a draw (type="neutral").
G = nx.read_gml("examples/data/english_football.gml")
```

### Fit

```python
result = ch.fit(G, seed=1) # seed set for reproducibility, random MCMC
print(result)
# Result, 2000 samples: num_groups 3.0 [3, 3], total_depth 4.13 [1.22, 7.24], alignment 0.85 [0.66, 1.00]
```

This runs the default model configuration, 4 chains of 500 posterior samples from the degree-corrected SBM coupled to the Davidson model of wins, losses and draws, in about 10 seconds.  The fit warns when the effective sample size of the partition is below 100, in which case results to report need a longer run (e.g. `num_samples=2500`).

Returns a `ch.Result()` object which prints the number of inferred groups, the `alignment` (the fraction of the variance in scores explained by the groups), the depth
`total_depth` that counts hierarchical tiers, and 90% uncertainities on these.  Here the three groups are the three leagues, which explain 85% of the variation in the clubs' scores.

### Summaries
We can further explore the model fit through functions on the `ch.Result()` object
```python
print(result.network_properties_df())   
#             parameter   mean    std  hdi_lo  hdi_hi
# 0          num_groups  3.020  0.138   3.000   3.000
# 1         total_depth  4.131  3.596   1.217   7.243
# 2           alignment  0.851  0.135   0.660   1.000
# ..                ...    ...    ...     ...     ...

print(result.node_properties_df())      
#                 node  score_mean  score_std  group  group_score_mean
# 0          Liverpool       2.981      2.419      2             1.823
# 1            Arsenal       2.797      2.415      2             1.823
# 2    Manchester City       2.629      2.420      2             1.823
# ..               ...         ...        ...    ...               ...
# 67   Shrewsbury Town      -2.429      2.373      0            -1.315
```

The groups are numbered from weakest to strongest, and model groups exactly recover the leagues: 0 is League One, 1 is the Championship, and 2 is the Premier league.

```python
# Predicted outcome of a match between the Premier League and Championship winners
print(result.direction_probabilities("Liverpool", "Leeds United"))
# {'Liverpool': 0.74, 'draw': 0.17, 'Leeds United': 0.08}

samples = result.to_frame()             # one row per sample
```

### Plots and export
Results can also be visualized and exported
```python
ch.plot_node_properties(result, node_labels="all") # scatter plot of scores and groups, labelling every club
ch.plot_adjacency_matrix(G, result)     # network's adjacency matrix ordered by ranked groups
ch.plot_MCMC_entropy(result)            # description lengths across samples to observe MCMC mixing
ch.write_gml_with_inferences(G, "english_football_inferred.gml", result) # Save the graph as gml including fit results
```

### Model options
Customize the model with a `ch.Config()`, passed to `ch.fit()` after the graph
```python
result = ch.fit(G, ch.Config(interaction="independent"))

ch.Config(interaction="independent")         # separately infer groups and ranks
ch.Config(groups_model="planted_partition")  # one density within groups, one between
ch.Config(degree_correction=False)           # remove degree-correction
ch.Config(group_attribute="league")          # groups fixed to a node attribute
ch.Config(num_groups=4)                      # fixed number of groups
ch.Config(weighted_SBM=False)                # weights as interaction counts, not strengths
```

Change sampling options in `ch.fit()`
```python
ch.fit(G, num_samples=5000) # Samples per chain (default 500)
ch.fit(G, timeout=10.0) # Maximum runtime (default unlimited)
ch.fit(G, num_chains=1) # One MCMC chain instead of the default 4 in parallel
```

Further options and API details may be found in the [documentation][rtd-link].


## Development

Large language models have aided in developing this package. The core code has been read by the author and is checked against hand-coded analytic replication tests. For maintenance, details on the package code can be found at `docs/ARCHITECTURE.md`.

