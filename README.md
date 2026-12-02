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

This package uses Bayesian inference to jointly infer communities and hierarchies of nodes in a directed network, as well as measure the interaction between those structures. We implement the method of Jerdee, Bruch, and Newman (add arxiv) and reproduce [figures](https://github.com/maxjerdee/community-hierarchy/tree/main/examples/paper) that analyze public networks of sports matches and and citation flows.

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

# International football 2023-2026, before World Cup bracket
G = nx.read_gml("examples/data/international_football.gml")
```

### Fit

```python
result = ch.fit(G, seed=1) # seed set for reproducibility, random MCMC
print(result)
# Result, 2000 samples: num_groups 12.1 [11, 13], total_depth 4.39 [3.18, 5.59], alignment 0.64 [0.47, 0.85]
```

This runs the default model configuration, 4 chains of 500 posterior samples from the degree-corrected SBM coupled to the Davidson model of wins, losses and draws.  These defaults are enough to see how the model works: the fit warns that the effective sample size of the partition is below 100, and results to report need a longer run (e.g. `num_samples=2500`).

Returns a `ch.Result()` object which prints the number of inferred groups, the `alignment` (the fraction of the variance in scores explained by the groups), the depth
`total_depth` that counts hierarchical tiers, and 90% uncertainities on these.

### Summaries
We can further explore the model fit through functions on the `ch.Result()` object
```python
print(result.network_properties_df())   
#          parameter    mean    std  hdi_lo  hdi_hi
# 0       num_groups  12.102  0.616  11.000  13.000
# 1      total_depth   4.390  0.813   3.181   5.587
# 2        alignment   0.639  0.113   0.475   0.848
# ..             ...     ...    ...     ...     ...

print(result.node_properties_df())      
#                              node  score_mean  ...  group  group_score_mean
# 0                           Spain       6.010  ...      9             1.574
# 1                       Argentina       4.761  ...     11             2.987
# 2                          France       4.441  ...      8             1.572
# ..                            ...         ...  ...    ...               ...
# 215      Turks_and_Caicos_Islands      -7.166  ...      0            -4.018

print(result.direction_probabilities("Spain", "Argentina", draws_allowed=False)) # Predicted outcome, here excluding draws
# {'Spain': 0.74, 'Argentina': 0.26}

samples = result.to_frame()             # one row per sample
```

### Plots and export
Results can also be visualized and exported
```python
ch.plot_node_properties(result)         # scatter plot of scores and groups
ch.plot_adjacency_matrix(G, result)     # network's adjacency matrix ordered by ranked groups
ch.plot_MCMC_entropy(result)            # description lengths across samples to observe MCMC mixing
ch.write_gml_with_inferences(G, "football_inferred.gml", result) # Save the graph as gml including fit results
```

### Model options
Customize the model with a `ch.Config()`, passed to `ch.fit()` after the graph
```python
result = ch.fit(G, ch.Config(interaction="independent"))

ch.Config(interaction="independent")         # separately infer groups and ranks
ch.Config(groups_model="planted_partition")  # one density within groups, one between
ch.Config(degree_correction=False)           # remove degree-correction
ch.Config(group_attribute="confederation")   # groups fixed to a node attribute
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

