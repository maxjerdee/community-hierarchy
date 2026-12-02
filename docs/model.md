# Model description

`community_hierarchy` implements the model of ([Jerdee, Bruch, Newman 2026](arxiv link TBD)), which jointly models communities, hierarchy, and their alignment within an observed network. This note summarizes the parameters of this model and options in our implementation. See [here](explainer link TBD) for an accessible explanation of how the model works. See the [API reference](api.md) for direct documentation of these functions. 

Each node $i$ belongs to a discrete group $b_i$ and has a hierarchical score $s_i$. In the model groups inform which edges appear, for instance that edges may be more likely within groups than between them, and scores inform the directions of these edges, for instance to flow from high to low ranks. The two aspects of each node are then coupled by a group-level random effects model where node scores are systematically raised or suppressed by their group membership. 

## Community model
  - Stochastic block models assume that the probability (or expected number) of edges between nodes is a function of their latent group memberships, 

    $$\bar{A}_{ij} \sim \text{Pois}(\omega_{b_ib_j}).$$

  - We default to the typical canonical SBM implemented in ([Riolo et al. 2017](https://arxiv.org/abs/1706.02324)), which allows us to infer both the probabilities $\omega_{rs}$ of connection between each pair of groups $r$ and $s$ as well as the number of such groups, {attr}`num_groups <community_hierarchy.Config.num_groups>`. If we specifically want to identify a certain number of groups, this attribute can be fixed. 
  - By setting {attr}`groups_model="planted_partition" <community_hierarchy.Config.groups_model>` we consider the planted partition variant of the SBM where all nodes in the same group connect at fixed probability `density_in` and nodes of different groups connect at probability `density_out`. In the standard model these densities are set equal and just represent the overall network density.
  - By default we degree-correct these SBMs ([Karrer and Newman 2011](https://arxiv.org/abs/1008.3926)), so nodes in found groups can span wide ranges of degrees. This behavior can be disabled by {attr}`degree_correction=False <community_hierarchy.Config.degree_correction>`.
  - If edges carry weights, the model by default incorporates this information into the group structure following ([Peixoto 2018](https://arxiv.org/abs/1708.01432)). Disable with {attr}`weighted_SBM=False <community_hierarchy.Config.weighted_SBM>`.
  - If group structure is represented by a different layer of interaction than the hierarchical contests, pass this separate network to {func}`fit <community_hierarchy.fit>` as {attr}`group_graph <community_hierarchy.fit.group_graph>` (node sets must agree).
  - If groups are already known, pass the name of the node-level attribute to {attr}`group_attribute <community_hierarchy.Config.group_attribute>`.

## Hierarchy model
  - Each interaction between $i$ and $j$ is decided in favor of $i$ with the [Bradley–Terry](https://arxiv.org/abs/2312.13619) probability

    $$ p_{ij} = \frac{e^{s_i}}{e^{s_i} + e^{s_j}} = \frac{1}{1 + e^{-(s_i - s_j)}}, $$
    a logistic function of the difference in scores $s_i - s_j$ so that nodes with much higher scores than their opponents are likely to prevail.
  - By default a directed edge from $i$ to $j$ is interpreted as the source $i$ "winning" over the target $j$ so that $i$ likely has higher rank. We can flip this interpretation so that $j$ prevails over $i$ by setting {attr}`source_high_rank=False <community_hierarchy.fit.source_high_rank>`.
  - If the network contains neutral interactions indicated by edge attributes `type="neutral"`, we consider the Davidson extension ([Davidson 1970](https://doi.org/10.1080/01621459.1970.10481082)) of the Bradley–Terry model which models a third neutral outcome (draw) between participants which is more likely to occur between those of a similar score. This introduces an inferred {attr}`draws_parameter <community_hierarchy.Config.draws_parameter>` which controls the overall density of neutral interactions. 
  - If scores are already known, pass the name of the node-level attribute to {attr}`hierarchy_attribute <community_hierarchy.Config.hierarchy_attribute>`.

## Community-hierarchy coupling
  - By default we couple the communities $b_i$ and scores $s_i$ of the nodes together by modeling each node's score as the sum of an aspect $g_{b_i}$ attributable to its group and a residual $\epsilon_i$ specific to the individual 
  
    $$s_i = g_{b_i} + \epsilon_i, \qquad g_r \sim N(0, \sigma_G^2/2), \quad \epsilon_i \sim N(0, \sigma_I^2/2),$$
    respectively distributed with group depth $\sigma_G$ and individual depth $\sigma_I$ parameters that control the sizes of typical differences in these score components. 
  - These depth parameters are inferred by the model unless their values {attr}`individual_depth <community_hierarchy.Config.individual_depth>` or {attr}`group_depth <community_hierarchy.Config.group_depth>` are set.
  - These depth parameters are combined as the alignment

    $$ \alpha = \frac{\sigma_G^2}{\sigma_G^2 + \sigma_I^2}, $$
    which quantifies the fraction of variance in scores that is attributable to group membership (statistically, the intraclass correlation coefficient of the scores within groups).
  - We can decouple these two facets of the model by setting {attr}`interaction="independent" <community_hierarchy.Config.interaction>`. This sets $\sigma_G = 0$, meaning that there are no group effects so the model infers the communities and hierarchy independently. 

## Sampling
  - Once the model configuration has been set using the above options in {class}`Config <community_hierarchy.Config>`, our sampler {func}`fit <community_hierarchy.fit>` uses Markov chain Monte Carlo to explore the posterior distribution of likely parameters given the network.
  - MCMC moves are organized into sweeps, each of which contains one proposal per node. The Markov chain needs to mix properly for samples to represent independent draws from the posterior, so we default to taking {attr}`sweeps_per_sample=10 <community_hierarchy.fit.sweeps_per_sample>` sweeps between each recorded sample.
  - The chain also needs time to equilibrate away from initial conditions, achieved during warmup samples that are not reported as posterior samples. We take {attr}`num_warmup=500 <community_hierarchy.fit.num_warmup>` warmup samples by default.
  - Once warmed up, we take {attr}`num_samples=1000 <community_hierarchy.fit.num_samples>` samples by default. 
  - Multiple Markov chains can be run in parallel; by default we combine samples from {attr}`num_chains=4 <community_hierarchy.fit.num_chains>` independent posterior chains. 
  - By default we enable merge-split moves that combine and split communities ([Peixoto 2020](https://arxiv.org/abs/2003.07070)). These are computationally expensive moves, although they typically improve MCMC mixing. They can be disabled with {attr}`merge_split_enabled=False <community_hierarchy.fit.merge_split_enabled>`.
  - Although not enabled by default, in some cases parallel tempering can improve MCMC mixing. This method introduces chains that sample between the posterior and prior distributions of parameters, the number of which is set by {attr}`num_tempering_chains <community_hierarchy.fit.num_tempering_chains>`.
  
## Summaries

### Network properties

{meth}`network_properties_df <community_hierarchy.Result.network_properties_df>` reports the posterior of each network-level parameter: its mean (`mean`), its standard deviation (`std`) and its highest-density interval (`hdi_lo`, `hdi_hi`), which holds 90% of the samples unless the {attr}`prob <community_hierarchy.Result.network_properties_df.prob>` argument is set to another threshold. 

For example, the function

```python
G = nx.read_gml("examples/paper/international_football/data/football.gml")
result = ch.fit(ch.Config(), G, seed=1)
print(result.network_properties_df())
#             parameter    mean    std  hdi_lo  hdi_hi
# 0          num_groups  12.044  0.573  11.000  13.000
# 1         total_depth   4.325  0.758   3.254   5.464
# 2           alignment   0.635  0.109   0.464   0.821
# 3    individual_depth   2.523  0.197   2.193   2.841
# 4         group_depth   3.475  0.894   2.079   4.749
# 5     draws_parameter   0.932  0.055   0.844   1.023
# 6          density_in   0.157  0.019   0.123   0.184
# 7         density_out   0.157  0.019   0.123   0.184
# 8        variation_in   0.500  0.000   0.500   0.500
# 9       variation_out   0.500  0.000   0.500   0.500
# 10  degree_correction   0.500  0.000   0.500   0.500
```

summarizes the posterior of the network-level parameters

| `parameter` | Symbol | Meaning |
|---|---|---|
| `num_groups` | $q$ | number of groups |
| `total_depth` | $\sigma_T = \sqrt{\sigma_I^2 + \sigma_G^2}$ | total depth of the hierarchy |
| `alignment` | $\alpha = \sigma_G^2 / \sigma_T^2$ | fraction of the variance in scores attributable to the groups |
| `individual_depth` | $\sigma_I$ | spread of scores within a group |
| `group_depth` | $\sigma_G$ | spread of the group scores |
| `draws_parameter` | $\nu$ | propensity for draws; 0 under `hierarchy_model="bradley_terry"` |
| `density_in` | $\rho_{\text{in}}$ | edge density within groups; equals `density_out` under `groups_model="traditional_SBM"` |
| `density_out` | $\rho_{\text{out}}$ | edge density between groups |
| `variation_in`, `variation_out`, `degree_correction` | | internal model settings: `degree_correction` is 0.5 with degree correction and 0 without, variations equal 0.5 for the standard SBM and equal 0 for the planted partition model |

### Node properties

{meth}`node_properties_df <community_hierarchy.Result.node_properties_df>` reports one row per node, highest score first (`sort=False` keeps the order of `G.nodes()`). For the same fit of the international football network:

```python
print(result.node_properties_df())
#                              node  score_mean  score_std  group  group_score_mean
# 0                           Spain       5.883      1.028      9             1.507
# 1                       Argentina       4.697      1.017     11             2.904
# 2                          France       4.378      0.985      8             1.504
# 3                         England       4.267      1.006      9             1.507
# 4                          Norway       4.201      1.069      8             1.504
# ..                            ...         ...        ...    ...               ...
# 211        British_Virgin_Islands      -6.766      1.324      0            -4.112
# 212                       Bahamas      -6.853      1.366      0            -4.112
# 213                      Anguilla      -7.158      1.381      0            -4.112
# 214      Turks_and_Caicos_Islands      -7.168      1.390      0            -4.112
# 215  United_States_Virgin_Islands      -7.222      1.371      0            -4.112
```

where each row is a node, whose properties are represented by the columns

| Column | Meaning |
|---|---|
| `node` | the node's label |
| `score_mean` | posterior mean of the score $s_i$ |
| `score_std` | posterior standard deviation of the score |
| `group` | the node's group in the [maximum-overlap consensus](https://arxiv.org/abs/2005.13977) partition, numbered so that group 0 has the lowest mean score |
| `group_score_mean` | mean of `score_mean` over the node's group |
