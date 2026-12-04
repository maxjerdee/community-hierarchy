"""fit(): from a graph (and a Config) to a Result."""

from __future__ import annotations

import logging
import math
import warnings
from typing import Optional

import networkx as nx
import numpy as np

from .checks import (
    _UNSET,
    _check_fit_arguments,
    _edges,
    _get_node_data,
    _group_graph_edges,
    _has_weights,
)
from .config import Config, _check_model_for_graph
from .MCMC_core import build_group_layer as _build_group_layer
from .MCMC_core import build_interactions as _build_interactions
from .MCMC_core import fit_backend as _fit_backend
from .MCMC_core import resolve_model as _resolve_model
from .result import Result

logger = logging.getLogger(__name__)


def fit(
    G: nx.DiGraph,
    config: Optional[Config] = None,
    *,
    group_graph: Optional[nx.Graph] = None,
    source_high_rank: bool = True,
    num_chains: int = 4,
    num_samples: int = 500,
    num_warmup: int = 200,
    sweeps_per_sample: int = 10,
    num_tempering_chains: int = 1,
    merge_split_enabled: bool = True,
    initial_partition: Optional[list] = None,
    initial_scores: Optional[list] = None,
    initial_within_group_depth: Optional[float] = None,
    initial_between_group_depth: Optional[float] = None,
    num_groups_fixed: bool = False,
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
    show_progress: bool = True,
) -> Result:
    """Sample the posterior of the configured community-hierarchy model for a directed graph.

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
    """
    if isinstance(G, Config):
        raise TypeError("fit(G, config): the graph comes first, then the Config")
    if config is None:
        config = Config()
    if not isinstance(config, Config):
        raise TypeError("config must be an instance of Config or None")
    if not isinstance(G, nx.Graph):
        raise TypeError("G must be a networkx.Graph")

    _check_fit_arguments(
        G,
        num_groups=None if config.num_groups is _UNSET else config.num_groups,
        initial_partition=initial_partition,
        initial_scores=initial_scores,
        initial_within_group_depth=initial_within_group_depth,
        initial_between_group_depth=initial_between_group_depth,
        seed=seed,
        num_chains=num_chains,
        num_samples=num_samples,
        num_warmup=num_warmup,
        sweeps_per_sample=sweeps_per_sample,
        num_tempering_chains=num_tempering_chains,
        timeout=timeout,
        show_progress=show_progress,
    )
    for name, val in (
        ("source_high_rank", source_high_rank),
        ("merge_split_enabled", merge_split_enabled),
        ("num_groups_fixed", num_groups_fixed),
    ):
        if not isinstance(val, bool):
            raise TypeError(f"{name} must be True or False, got {val!r}")
    if initial_partition is not None:
        initial_partition = [int(v) for v in initial_partition]
    if initial_scores is not None:
        initial_scores = [float(v) for v in initial_scores]

    node_group_list, node_score_list = _get_node_data(
        G,
        group_attribute=config.group_attribute,
        hierarchy_attribute=config.hierarchy_attribute,
    )

    partition_fixed = False
    if node_group_list is not None:
        if initial_partition is not None:
            logger.warning("initial_partition will be overwritten by node attribute data.")
        initial_partition = node_group_list
        partition_fixed = True

    scores_fixed = False
    if node_score_list is not None:
        if initial_scores is not None:
            logger.warning("initial_scores will be overwritten by node attribute data.")
        initial_scores = node_score_list
        scores_fixed = True

    # The interactions, summed into wins and draws in G's node order (C++ core,
    # src/interactions.h).
    # An unset weighted_SBM models the weights as strengths exactly when the network
    # that drives the communities has weights other than 1.
    if config.weighted_SBM is _UNSET:
        weighted_SBM = _has_weights(G if group_graph is None else group_graph)
    else:
        weighted_SBM = config.weighted_SBM

    node_order = tuple(G.nodes())
    index = {node: i for i, node in enumerate(node_order)}
    interactions = _build_interactions(
        len(node_order),
        *_edges(G, index, integer_weights=not weighted_SBM),
        source_high_rank=source_high_rank,
    )

    # The model's parameters from the presets and the explicit values (C++ core).
    # An unset hierarchy_model models draws only when the graph has neutral edges:
    # without one, draws are not an outcome the data could record.
    _check_model_for_graph(config, interactions.has_neutral, len(node_order))
    model = _resolve_model(**config._model_choice(), has_neutral=interactions.has_neutral)

    assortative = model["assortative"]
    variation_in, variation_out = model["variation_in"], model["variation_out"]
    degree_correction = model["degree_correction"]
    within_group_depth, between_group_depth = model["within_group_depth"], model["between_group_depth"]
    draws_parameter, num_groups = model["draws_parameter"], model["num_groups"]

    if seed is None:
        seed = int(np.random.randint(0, 1_000_000))
    seed = int(seed)

    # Two-layer mode: the group layer as an adjacency list in G's node order.
    if group_graph is not None:
        group_adj = _build_group_layer(len(node_order), *_group_graph_edges(G, group_graph, index))
    else:
        group_adj = []  # empty -> single-layer mode in C++

    # An empty initial_partition / initial_scores asks the C++ core for the default
    # starting state (greedy modularity; win fractions), the same in every binding.
    # Given scores that are not fixed start sigma_w at their RMS (also in C++).
    if initial_partition is None:
        initial_partition = []
    if initial_scores is None:
        initial_scores = []

    native_result = _fit_backend(
        wins=interactions.wins,
        draws=interactions.draws,
        group_adj=group_adj,
        initial_partition=list(initial_partition),
        partition_fixed=bool(partition_fixed),
        initial_scores=list(initial_scores),
        scores_fixed=bool(scores_fixed),
        assortative=bool(assortative),
        variation_in=None if variation_in is None else float(variation_in),
        variation_out=None if variation_out is None else float(variation_out),
        degree_correction=None if degree_correction is None else float(degree_correction),
        within_group_depth=None if within_group_depth is None else float(within_group_depth),
        initial_within_group_depth=None
        if initial_within_group_depth is None
        else float(initial_within_group_depth),
        between_group_depth=None if between_group_depth is None else float(between_group_depth),
        initial_between_group_depth=None if initial_between_group_depth is None else float(initial_between_group_depth),
        draws_parameter=None if draws_parameter is None else float(draws_parameter),
        num_groups=None if num_groups is None else int(num_groups),
        num_groups_fixed=bool(num_groups_fixed),
        num_chains=int(num_chains),
        num_samples=int(num_samples),
        num_warmup=int(num_warmup),
        sweeps_per_sample=int(sweeps_per_sample),
        num_tempering_chains=int(num_tempering_chains),
        merge_split_enabled=bool(merge_split_enabled),
        seed=seed,
        timeout=math.inf if timeout is None else float(timeout),
        show_progress=bool(show_progress),
        weighted_SBM=weighted_SBM,
    )

    # A timeout is enforced by simply breaking out of the sweep loops (see
    # fit.cpp), so an expired run returns normally, with fewer samples than
    # asked for -- or with NONE, if the clock ran out during burn-in. A
    # zero-sample result is built from nothing and comes back looking like a
    # converged fit: one group, every score exactly 0.0. That has to be said
    # out loud rather than left for the caller to notice.
    expected_samples = int(num_chains) * max(int(num_samples), 1)
    recorded_samples = int(getattr(native_result, "num_samples", expected_samples))
    if recorded_samples < expected_samples and timeout is not None:  # only a timeout cuts a run short
        if recorded_samples == 0:
            warnings.warn(
                f"community_hierarchy: the {timeout:g}s timeout expired during burn-in, "
                f"before a single sample was recorded. The returned result is NOT a fit: "
                f"it will show one group and all-zero scores. Pass a larger timeout= "
                f"(or None) or reduce num_warmup/num_samples.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"community_hierarchy: the {timeout:g}s timeout expired after "
                f"{recorded_samples} of {expected_samples} samples. The result is based "
                f"only on those, so it is noisier than requested and may not have "
                f"converged. Pass a larger timeout= to collect the full run.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Too few effective samples of the partition for reliable groups: the defaults
    # are enough to see how the model works, not for results to report.  The ESS is
    # that of H_A_b, the part of the description length the partition moves.  No
    # warning when the partition is fixed (group_attribute).
    if recorded_samples > 0 and config.group_attribute is None:
        partition_ess = native_result.partition_ess()
        if math.isfinite(partition_ess) and partition_ess < 100:
            warnings.warn(
                f"community_hierarchy: the effective sample size of the partition is "
                f"{partition_ess:.0f} (the bulk ESS of H_A_b; below 100), so the groups "
                f"may not be reliable. Pass a larger num_samples (and num_warmup) for "
                f"results to report.",
                UserWarning,
                stacklevel=2,
            )

    edges = {
        "a": interactions.a,
        "b": interactions.b,
        "draw": interactions.draw,
        "weight": interactions.weight,
    }
    return Result(native_result, node_order, config, edges)
