# Model description

`community_hierarchy` implements the joint model of (Jerdee, Bruch, Newman 2026) (link forthcoming) to jointly infer communities, hierarchy, and their alignment within an observed network. This note summarizes the parameters of this model and the corresponding options in our implementation. See the [API reference](api.md) for direct documentation of these functions. 

<!-- See [here](explainer link TBD) for an accessible explanation of how the model works.  -->

The model assigns to each node $i$ a discrete group $b_i$ and hierarchical score $s_i$. Groups inform which edges appear, for instance that edges may be more likely within groups than between them, and scores inform the directions of these edges, for instance to flow from high to low ranks. The two aspects of each node are then coupled together by writing the score as the sum of two components: one due to group membership and one specific to each node. The relative variances of these effects reveal the degree of alignment between groups and ranks in the network. 

## Community model
  - Stochastic block models assume that the probability (or expected number) of edges between nodes is a function of their latent group memberships, 

    $$\bar{A}_{ij} \sim \text{Pois}(\omega_{b_ib_j}).$$

  - We default to the canonical SBM implemented in ([Riolo et al. 2017](https://arxiv.org/abs/1706.02324)), which allows us to infer both the probabilities $\omega_{rs}$ of connection between each pair of groups $r$ and $s$ as well as the number of such groups, {attr}`num_groups <community_hierarchy.Config.num_groups>`. If we specifically want to identify a certain number of groups, this attribute can be fixed. 
  - We can substitute this SBM for the planted partition model with {attr}`groups_model="planted_partition" <community_hierarchy.Config.groups_model>`. This group model assumes all nodes in the same group connect at fixed probability `density_in` and nodes of different groups connect at probability `density_out`. In the standard model these densities are set equal and just represent the overall network density.
  - By default we degree-correct these SBMs ([Karrer and Newman 2011](https://arxiv.org/abs/1008.3926)), so nodes in inferred groups can span wide ranges of degrees. This behavior can be disabled by {attr}`degree_correction=False <community_hierarchy.Config.degree_correction>`.
  - If edges carry weights, the model by default incorporates this information into the group structure following ([Peixoto 2018](https://arxiv.org/abs/1708.01432)). Disable with {attr}`weighted_SBM=False <community_hierarchy.Config.weighted_SBM>`.
  - If group structure is represented by a different layer of interaction than the hierarchical contests, pass this separate network to {func}`fit <community_hierarchy.fit>` as {attr}`group_graph <community_hierarchy.fit.group_graph>` (node sets must agree).
  - If groups are already known, pass the name of the node-level attribute to {attr}`group_attribute <community_hierarchy.Config.group_attribute>`.

## Hierarchy model
  - Each interaction between $i$ and $j$ is decided in favor of $i$ with the [Bradley–Terry](https://arxiv.org/abs/2312.13619) probability

    $$ p_{ij} = \frac{e^{s_i}}{e^{s_i} + e^{s_j}} = \frac{1}{1 + e^{-(s_i - s_j)}}, $$
    a logistic function of the difference in scores $s_i - s_j$ so that nodes with much higher scores than their opponents are likely to prevail.
  - By default a directed edge from $i$ to $j$ is interpreted as the source $i$ "winning" over the target $j$ so that $i$ likely has higher rank. We can flip this interpretation so this means that $j$ prevails over $i$ by setting {attr}`source_high_rank=False <community_hierarchy.fit.source_high_rank>`.
  - If the network contains neutral interactions indicated by edge attributes `type="neutral"`, we consider the Davidson extension ([Davidson 1970](https://doi.org/10.1080/01621459.1970.10481082)) of the Bradley–Terry model which models a third neutral outcome (draw) between participants which is more likely to occur between those of a similar score. This introduces an inferred {attr}`draws_parameter <community_hierarchy.Config.draws_parameter>` which controls the overall density of neutral interactions. 
  - If scores are already known, pass the name of the node-level attribute to {attr}`hierarchy_attribute <community_hierarchy.Config.hierarchy_attribute>`.

## Community-hierarchy coupling
  - By default we couple the communities $b_i$ and scores $s_i$ of the nodes together by modeling each node's score as the sum of an aspect $g_{b_i}$ attributable to its group and a residual $\epsilon_i$ specific to the individual 
  
    $$s_i = g_{b_i} + \epsilon_i, \qquad g_r \sim N(0, \sigma_b^2/2), \quad \epsilon_i \sim N(0, \sigma_w^2/2),$$
    respectively distributed with between-group depth $\sigma_b$ and within-group depth $\sigma_w$ parameters that control the sizes of typical differences in these score components. 
  - These depth parameters are inferred by the model unless their values {attr}`within_group_depth <community_hierarchy.Config.within_group_depth>` or {attr}`between_group_depth <community_hierarchy.Config.between_group_depth>` are set.
  - These depth parameters are combined as the alignment

    $$ \alpha = \frac{\sigma_b^2}{\sigma_b^2 + \sigma_w^2}, $$
    which quantifies the fraction of variance in scores that is attributable to group membership (statistically, the intraclass correlation coefficient of the scores within groups).
  - We can decouple these two facets of the model by setting {attr}`interaction="independent" <community_hierarchy.Config.interaction>`. This sets $\sigma_b = 0$, meaning that there are no group effects so the model infers the communities and hierarchy independently. 

## Sampling
  - Once the model configuration has been set using the above options in {class}`Config <community_hierarchy.Config>`, our sampler {func}`fit <community_hierarchy.fit>` uses Markov chain Monte Carlo to explore the posterior distribution of likely parameters given the network.
  - MCMC moves are organized into sweeps, each of which contains one proposal per node. The Markov chain needs to mix properly for samples to represent independent draws from the posterior, so we default to taking {attr}`sweeps_per_sample=10 <community_hierarchy.fit.sweeps_per_sample>` sweeps between each recorded sample.
  - The chain also needs time to equilibrate away from initial conditions, achieved during warmup samples that are not reported as posterior samples. We take {attr}`num_warmup=200 <community_hierarchy.fit.num_warmup>` warmup samples by default.
  - Once warmed up, we take {attr}`num_samples=500 <community_hierarchy.fit.num_samples>` samples by default.  These defaults are enough to see how the model works; `fit` warns when the effective sample size of the partition (of `H_A_b`) is below 100, and results to report usually need more samples.
  - Multiple Markov chains can be run in parallel; by default we combine samples from {attr}`num_chains=4 <community_hierarchy.fit.num_chains>` independent posterior chains. 
  - By default we enable merge-split moves that combine and split communities ([Peixoto 2020](https://arxiv.org/abs/2003.07070)). These are computationally expensive moves, although they typically improve MCMC mixing. They can be disabled with {attr}`merge_split_enabled=False <community_hierarchy.fit.merge_split_enabled>`.
  - Although not enabled by default, in some cases parallel tempering can improve MCMC mixing. This method introduces chains that sample between the posterior and prior distributions of parameters, the number of which is set by {attr}`num_tempering_chains <community_hierarchy.fit.num_tempering_chains>`.
  
## Summaries

### Network properties

{meth}`network_properties_df <community_hierarchy.Result.network_properties_df>` reports the posterior of each network-level parameter: its mean (`mean`), its standard deviation (`std`) and its highest-density interval (`hdi_lo`, `hdi_hi`), which holds 90% of the samples unless the {attr}`prob <community_hierarchy.Result.network_properties_df.prob>` argument is set to another threshold. 

For example, the function

```python
G = nx.read_gml("examples/data/international_football.gml")
result = ch.fit(G, seed=1)
print(result.network_properties_df())
#             parameter    mean    std  hdi_lo  hdi_hi
# 0          num_groups  12.102  0.616  11.000  13.000
# 1         total_depth   4.390  0.813   3.181   5.587
# 2           alignment   0.639  0.113   0.475   0.848
# 3    within_group_depth   2.533  0.201   2.193   2.859
# 4         between_group_depth   3.545  0.956   2.107   4.998
# 5     draws_parameter   0.934  0.056   0.847   1.029
# 6          density_in   0.158  0.019   0.129   0.189
# 7         density_out   0.158  0.019   0.129   0.189
# 8        variation_in   0.500  0.000   0.500   0.500
# 9       variation_out   0.500  0.000   0.500   0.500
# 10  degree_correction   0.500  0.000   0.500   0.500
```

summarizes the posterior of the network-level parameters

| `parameter` | Symbol | Meaning |
|---|---|---|
| `num_groups` | $q$ | number of groups |
| `total_depth` | $\sigma_T = \sqrt{\sigma_w^2 + \sigma_b^2}$ | total depth of the hierarchy |
| `alignment` | $\alpha = \sigma_b^2 / \sigma_T^2$ | fraction of the variance in scores attributable to the groups |
| `within_group_depth` | $\sigma_w$ | spread of scores within a group |
| `between_group_depth` | $\sigma_b$ | spread of the group scores |
| `draws_parameter` | $\nu$ | propensity for draws; 0 under `hierarchy_model="bradley_terry"` |
| `density_in` | $\rho_{\text{in}}$ | edge density within groups; equals `density_out` under `groups_model="traditional_SBM"` |
| `density_out` | $\rho_{\text{out}}$ | edge density between groups |
| `variation_in`, `variation_out`, `degree_correction` | | internal model settings: `degree_correction` is 0.5 with degree correction and 0 without, variations equal 0.5 for the standard SBM and equal 0 for the planted partition model |

### Node properties

{meth}`node_properties_df <community_hierarchy.Result.node_properties_df>` reports one row per node, highest score first (`sort=False` keeps the order of `G.nodes()`). For the same fit of the international football network:

```python
print(result.node_properties_df())
#                              node  score_mean  score_std  group  group_score_mean
# 0                           Spain       6.010      1.131      9             1.574
# 1                       Argentina       4.761      1.076     11             2.987
# 2                          France       4.441      1.045      8             1.572
# 3                         England       4.363      1.110      9             1.574
# 4                         Morocco       4.269      1.058      4             0.178
# ..                            ...         ...        ...    ...               ...
# 211        British_Virgin_Islands      -6.685      1.393      0            -4.018
# 212                       Bahamas      -6.687      1.429      0            -4.018
# 213  United_States_Virgin_Islands      -7.024      1.392      0            -4.018
# 214                      Anguilla      -7.075      1.425      0            -4.018
# 215      Turks_and_Caicos_Islands      -7.166      1.446      0            -4.018
```

where each row is a node, whose properties are represented by the columns

| Column | Meaning |
|---|---|
| `node` | the node's label |
| `score_mean` | posterior mean of the score $s_i$ |
| `score_std` | posterior standard deviation of the score |
| `group` | the node's group in the [maximum-overlap consensus](https://arxiv.org/abs/2005.13977) partition, numbered so that group 0 has the lowest mean score |
| `group_score_mean` | mean of `score_mean` over the node's group |
