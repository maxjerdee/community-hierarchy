# API docstrings

Every docstring on the API page, in page order.  Edit the text between a
docstring's markers, then run `python tools/docstrings.py push` to write it back
into the Python sources (`pull` regenerates this file from them).

## Model and inference

### `Config`

<!-- docstring Config -->
Configuration of the community-hierarchy model.

By default ``Config()`` alone couples the degree-corrected SBM to the Bradley-Terry model of ranks. 

Attributes
----------
groups_model : {"traditional_SBM", "planted_partition"}
    Community structure model.  ``"traditional_SBM"``: stochastic block model where the connection rate between each pair of groups is independently inferred (exponential prior).  ``"planted_partition"``: SBM where all nodes in the same group connect at rate ``density_in`` and all nodes in different groups connect at rate ``density_out``.  Both are degree-corrected unless ``degree_correction=False``.  Default ``"traditional_SBM"``.
hierarchy_model : {"bradley_terry", "bradley_terry_draws"}, optional
    Model of the interaction outcomes: ``"bradley_terry_draws"``, the Davidson model, or the standard Bradley-Terry ``"bradley_terry"``.  Default: ``"bradley_terry_draws"`` if neutral interactions are present, else ``"bradley_terry"``.
interaction : {"coupled", "independent"}
    ``"coupled"``: scores modeled as group score plus an individual residual, with ``between_group_depth`` inferred.  ``"independent"``: ``between_group_depth`` is fixed at 0, so scores and groups are inferred independently (unaligned).  Default ``"coupled"``.
degree_correction : bool
    Whether to degree-correct the stochastic block model that identifies groups.  Default True.
within_group_depth : float, optional
    Typical variation of individual scores, sigma_w (> 0).  Default: inferred.
between_group_depth : float, optional
    Typical variation of group scores, sigma_b (>= 0).  Default: inferred.
draws_parameter : float, optional
    Draw propensity nu (>= 0): a draw between i and j has weight ``nu * exp((s_i + s_j) / 2)`` against ``exp(s_i)`` and ``exp(s_j)`` for the two wins.  Default: inferred.
num_groups : int, optional
    Number of communities to identify.  Default: inferred.
group_attribute : str, optional
    Name of a node attribute to treat as fixed community labels (any hashable values).  The partition is then not sampled.  Default None.
hierarchy_attribute : str, optional
    Name of a numeric node attribute to treat as fixed scores.  The scores are then not sampled.  Default None.
weighted_SBM : bool, optional
    Model edge weights as real-valued strengths instead of as numbers of interactions.  The binary mask of edge existence is modeled by the choice of ``groups_model``, and the weight layer by the non-nested, microcanonical model of Peixoto (2018).  Default: True if any edge has a weight not equal to 1.

Raises
------
ValueError
    On an unknown preset name, an invalid value, or an explicit value that the chosen preset would override.
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/config.py</sub>

### `fit`

<!-- docstring fit -->
Sample the posterior of the configured community-hierarchy model for a directed graph.

Parameters
----------
G : networkx.DiGraph or networkx.MultiDiGraph
    Interactions between nodes.  An edge with ``type="neutral"`` counts as a draw in the Davidson model (e.g. a tie in sports, a reciprocated nomination in a social network).  Edges can carry ``weight`` attributes, which can be modeled by a weighted SBM depending on the configuration.  Self-loops are not allowed.  
config : Config, optional
    Model specification.  Default ``None``: ``Config()``, the default model.
group_graph : networkx.Graph, optional
    If passed, the model is fit in two-layer mode: this graph determines the groups while ``G`` determines the ranks (still coupled by the model).  Should be undirected.
source_high_rank : bool
    True: a directed edge u -> v is a win for u over v.  False: a win for v over u.  Default True.
num_chains : int
    Independent chains (>= 1), run in parallel threads.  Default 4.
num_samples : int
    Samples recorded per chain after warm-up (>= 0).  0 records the state after warm-up once, without moving it: with ``num_warmup=0``, the description length of a given ``initial_partition`` / ``initial_scores``.  Default 500, enough to see how the model works; ``fit`` warns when the effective sample size of the partition (of ``H_A_b``) is below 100.
num_warmup : int
    Warm-up samples per chain before samples are recorded (>= 0).  Default 200.
sweeps_per_sample : int
    Sweeps, one proposal per node, between recorded samples (>= 1).  Default 10.
num_tempering_chains : int
    Parallel tempering replicas per chain (>= 1) on a geometric ladder of inverse temperatures up to 1; only the replica at 1, the posterior, is recorded.  Default 1 (no parallel tempering).
merge_split_enabled : bool
    Collective merge/split moves (Peixoto 2020): expensive moves that often improve mixing over partitions.  Default True.
initial_partition : sequence of int, optional
    Starting community labels in ``G.nodes()`` order, using every label 0..q-1 if q groups are present.  Default: greedy modularity (Clauset, Newman and Moore 2004) on the undirected network (or on ``group_graph``).
initial_scores : sequence of float, optional
    Starting scores in ``G.nodes()`` order, used as given.  Default: ``(wins - losses) / (wins + losses + draws)`` over distinct opponents.
initial_within_group_depth : float, optional
    Starting value of the inferred sigma_w (> 0).  Default: drawn from the hyperprior.
initial_between_group_depth : float, optional
    Starting value of the inferred sigma_b (>= 0).  Default: drawn from the hyperprior.
num_groups_fixed : bool
    Hold the number of groups at that of the initial partition (``Config(num_groups=q)`` fixes it at q).  Default False.
seed : int, optional
    Random seed in [0, 2**30); chain c uses ``seed + c``.  Default: drawn from numpy's global generator.
timeout : float, optional
    Wall-clock limit in seconds (> 0).  When it expires the fit stops and returns the samples recorded so far.  Default None (no limit).
show_progress : bool
    Print progress (warm-up and sampling) to stderr.  Default True.

Returns
-------
Result
    The recorded samples and their summaries.

Raises
------
TypeError, ValueError
    On invalid arguments (see each parameter).
KeyboardInterrupt
    If interrupted with Ctrl-C.

Examples
--------
>>> import networkx as nx
>>> import community_hierarchy as ch
>>> G = nx.read_gml("international_football.gml")
>>> result = ch.fit(G, seed=1)
>>> print(result)
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/fitting.py</sub>

## Results

### `Result`

<!-- docstring Result -->
Result of :func:`fit`, with methods to read the posterior samples and their summaries.

A Result can be pickled.
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.mdl`

<!-- docstring Result.mdl -->
Smallest description length among the recorded samples, in nats.
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.consensus_partition`

<!-- docstring Result.consensus_partition -->
Point estimate of the partition: the maximum-overlap consensus (Peixoto 2021), as graph-tool's ``partition_overlap_center``.

A greedy search for the partition that agrees with the most node labels across the samples, after optimally relabelling each sample.

Parameters
----------
min_samples : int
    Minimum number of samples the consensus is based on.  The samples are thinned for efficiency to max(min_samples, ESS), ESS being the effective sample size of ``H_A_b``, a proxy for partition mixing (the ``H_A_b`` row of :meth:`diagnostics_df`).  All samples are used when there are fewer than ``min_samples``; 0 disables thinning.  Default 1000.

Returns
-------
numpy.ndarray of int, shape (n_nodes,)
    Group label of each node, in ``G.nodes()`` order, relabelled in order of ascending mean posterior score.

Examples
--------
>>> groups = result.consensus_partition()
>>> print(dict(zip(G.nodes(), groups)))
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.network_properties_df`

<!-- docstring Result.network_properties_df -->
Posterior summary of the network-level parameters, with highest-density intervals.

Parameters
----------
prob : float
    Probability mass of the highest-density intervals, in (0, 1): each is the smallest interval holding that fraction of the samples.  Default 0.90.

Returns
-------
pandas.DataFrame
    Columns ``parameter``, ``mean``, ``std`` (sample standard deviation), ``hdi_lo`` and ``hdi_hi`` (the highest-density interval).  One row for each of, in order, ``num_groups``, ``total_depth`` (sigma_T), ``alignment`` (the fraction of score variance explained by the groups), ``within_group_depth`` (sigma_w), ``between_group_depth`` (sigma_b), ``draws_parameter``, ``density_in``, ``density_out``, ``variation_in``, ``variation_out`` and ``degree_correction``.

Raises
------
ValueError
    If ``prob`` is not in (0, 1).

Notes
-----
Computed in C++ without materialising :meth:`to_frame`, so efficient even for large networks.

Examples
--------
>>> print(result.network_properties_df())
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.node_properties_df`

<!-- docstring Result.node_properties_df -->
Inferred groups and scores of the nodes.

Parameters
----------
sort : bool
    True: rows sorted by ``score_mean``, highest first.  False: rows in ``G.nodes()`` order.  Default True.

Returns
-------
pandas.DataFrame
    One row per node, with columns ``node`` (the label in ``G``), ``score_mean``, ``score_std`` (posterior standard deviation), ``group`` (of :meth:`consensus_partition`) and ``group_score_mean`` (mean of ``score_mean`` over the node's group).

Examples
--------
>>> print(result.node_properties_df().head())  # the five highest scores
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.to_frame`

<!-- docstring Result.to_frame -->
All recorded samples.

Returns
-------
pandas.DataFrame
    One row per sample.  In order, the columns are

    - ``{node}_group`` and ``{node}_score`` for each node label of ``G`` (the group labels are the sampler's own: a permutation of them is meaningless);
    - the network parameters ``num_groups``, ``total_depth``, ``alignment``, ``within_group_depth``, ``between_group_depth``, ``draws_parameter``, ``density_in``, ``density_out``, ``variation_in``, ``variation_out`` and ``degree_correction``;
    - the description-length terms in nats: ``H_A_b`` (full SBM description length), of which ``H_b`` is the partition prior; ``H_Adir_G_A_s_nu`` (edge directions); ``H_s_G_b_depths`` (scores given the partition);
    - ``chain_id`` and ``beta`` (inverse temperature of the recorded replica).
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.diagnostics_df`

<!-- docstring Result.diagnostics_df -->
MCMC convergence diagnostics (Vehtari et al. 2021), reproducing ArviZ's ``ess(method="bulk")`` and ``rhat()``.

The bulk effective sample size (``ess_bulk``) is the number of independent draws the correlated MCMC samples are worth, with each chain split in half so that chains which disagree, or drift, lower it too.  R-hat compares the spread between those half-chains with the spread within them, and is near 1 (below about 1.01) when they agree.

Returns
-------
pandas.DataFrame
    Columns ``quantity``, ``num_samples``, ``ess_bulk`` and ``rhat``.  The first row is the median over the individual scores (each relative to the mean score of its sample), the second the SBM description length ``H_A_b``, and the rest the network-level parameters of :meth:`network_properties_df`.  R-hat is NaN if only one chain is used or if the parameter is fixed.

Examples
--------
>>> print(result.diagnostics_df())
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.direction_loo`

<!-- docstring Result.direction_loo -->
Leave-one-out cross-validation of the interaction outcomes by Pareto-smoothed importance sampling (PSIS-LOO; Vehtari, Gelman and Gabry 2017), as ArviZ's ``loo``.

Parameters
----------
predict_neutral : bool
    True: predict every outcome, win, loss or draw, with the Davidson model.  False: predict only who wins the decisive interactions, knowing that they are decisive: with Bradley-Terry (the Davidson probabilities given that the interaction is a win or loss), each interaction left out of the posterior by its Bradley-Terry likelihood, so only who won is left out.  Default True.

Returns
-------
dict
    ``accuracy``: the share of decisive interactions whose winner had leave-one-out probability above 1/2 of beating the loser; ``log_likelihood``: the mean leave-one-out log probability of the outcome (the elpd per interaction).  Both with standard errors (``accuracy_se``, ``log_likelihood_se``) and the numbers of interactions considered (``accuracy_num``, ``log_likelihood_num``).

Examples
--------
>>> print(result.direction_loo())
>>> print(result.direction_loo(predict_neutral=False))
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

### `Result.direction_probabilities`

<!-- docstring Result.direction_probabilities -->
Posterior-predictive probabilities of the outcomes of an interaction between ``node_a`` and ``node_b``.

Parameters
----------
node_a, node_b : hashable
    Node labels as given in the graph.
draws_allowed : bool
    True: include draws as an outcome.  False: exclude them.  Default True.

Returns
-------
dict
    Probabilities keyed by outcome: the winner, ``node_a`` or ``node_b``, or ``"draw"``.

Raises
------
ValueError
    If either node is not in the fitted graph, the two are the same node, or either is named ``"draw"``.

Examples
--------
>>> print(result.direction_probabilities("Spain", "Argentina"))
>>> print(result.direction_probabilities("Spain", "Argentina", draws_allowed=False))
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/result.py</sub>

## Plotting and export

### `plot_node_properties`

<!-- docstring plot_node_properties -->
Scatter plot of the inferred groups and scores.

Scores are plotted vertically, each with an error bar of +-1 posterior standard deviation.  The consensus groups are arranged horizontally in ascending order of mean score, each as a coloured band with a horizontal line at its mean score.

Parameters
----------
result : Result or pandas.DataFrame
    A fit from :func:`fit`, or the table of its :meth:`Result.node_properties_df` (e.g. read back from a saved CSV).
node_labels : {"top", "all", "none"}
    Node names above the error bars: of the highest-scoring node in each group, of every node, or of none.  Default ``"top"``.
colors : sequence, optional
    One colour per group, in the order G1, G2, ... (ascending mean score).  Default: ``tab10`` (``tab20`` for more than 10 groups), the colours of :func:`plot_adjacency_matrix`.
ax : matplotlib.axes.Axes, optional
    Axes to draw into.  Default: a new figure.
output_filename : str, optional
    If given, save the figure to this path.

Returns
-------
fig, ax : tuple

Examples
--------
>>> fig, ax = ch.plot_node_properties(result)
>>> fig, ax = ch.plot_node_properties(result, node_labels="all")
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/plots.py</sub>

### `plot_adjacency_matrix`

<!-- docstring plot_adjacency_matrix -->
Plot the adjacency matrix of ``G`` ordered by inferred community.

Nodes are sorted by ascending community mean score, then by ascending score within each community.  Coloured strips on the top and left edges of the matrix mark the communities, and lines their boundaries. 

Parameters
----------
G : networkx.Graph
    Graph whose adjacency to display.  Edge weights are taken from the ``weight`` attribute (default 1).
result : Result
    A fit from :func:`fit`, which provides the node order and communities.  It need not be a fit of ``G`` itself as long as it shares the node set.
ax : matplotlib.axes.Axes, optional
    Axes to draw into.  Default: a new figure.
log_scale_weights : bool
    Shade the edges by log(weight) rather than by weight; empty cells stay white.  Default False.
output_filename : str, optional
    If given, save the figure to this path.

Returns
-------
fig, ax : tuple

Examples
--------
>>> fig, ax = ch.plot_adjacency_matrix(G, result)
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/plots.py</sub>

### `plot_MCMC_entropy`

<!-- docstring plot_MCMC_entropy -->
Trace plot of the description length over the samples, one line per chain.

The description length of a sample is ``H_A_b + H_Adir_G_A_s_nu + H_s_G_b_depths`` in nats (see :meth:`Result.to_frame`).  A trace that is still drifting, or chains that sit at different levels, mean the fit has not converged.

Parameters
----------
result : Result
    A fit from :func:`fit`.
ax : matplotlib.axes.Axes, optional
    Axes to draw into.  Default: a new figure.
output_filename : str, optional
    If given, save the figure to this path.

Returns
-------
fig, ax : tuple

Examples
--------
>>> fig, ax = ch.plot_MCMC_entropy(result)
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/plots.py</sub>

### `write_gml_with_inferences`

<!-- docstring write_gml_with_inferences -->
Write the graph to GML with the inferred node and network attributes attached.

Parameters
----------
G : networkx.Graph
    Input network to write a copy of with added inferences.
output_filename : str
    Path of the GML file.
result : Result
    Results :func:`fit` to be written.
prob : float
    Probability mass of the highest-density intervals written to the graph.  Default 0.90.


Examples
--------
>>> ch.write_gml_with_inferences(G, "football_inferred.gml", result)
<!-- end -->
<sub>python/community_hierarchy/src/community_hierarchy/gml.py</sub>
