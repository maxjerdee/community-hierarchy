"""The result of a fit: the samples, held by the C++ FitResult, and their summaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import warnings

import numpy as np
import pandas as pd

from .MCMC_core import sort_groups_by_score as _sort_groups_by_score

if TYPE_CHECKING:
    from .config import Config


class Result:
    """Result of :func:`fit`, with methods to read the posterior samples and their summaries.

    A Result can be pickled.
    """

    def __init__(
        self,
        native_result,
        node_order: tuple,
        config: Config,
        interactions: dict | None = None,
    ) -> None:
        self._native = native_result
        self._node_order = node_order
        self._config = config
        # The edges of G, for direction_loo(): node indices a (the winner, or
        # the first end of a draw) and b, draw flags and weights.
        self._interactions = interactions

    # ------------------------------------------------------------------
    # Point estimates — delegated to C++
    # ------------------------------------------------------------------

    @property
    def mdl(self) -> float:
        """Smallest description length among the recorded samples, in nats."""
        return float(self._native.mdl_value)

    def consensus_partition(self, min_samples: int = 1000) -> np.ndarray:
        """Point estimate of the partition: the maximum-overlap consensus (Peixoto 2021), as graph-tool's ``partition_overlap_center``.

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
        """
        part = np.asarray(self._native.consensus_partition(int(min_samples)), dtype=int)
        return np.asarray(_sort_groups_by_score(part, self._score_means), dtype=int)

    @property
    def _score_means(self) -> np.ndarray:
        """Posterior mean score of each node, shape (n_nodes,), in ``G.nodes()`` order."""
        return np.asarray(self._native.score_means(), dtype=float)

    @property
    def _score_stds(self) -> np.ndarray:
        """Posterior standard deviation of each node's score, shape (n_nodes,),
        in ``G.nodes()`` order."""
        return np.asarray(self._native.score_stds(), dtype=float)

    def network_properties_df(self, prob: float = 0.90) -> pd.DataFrame:
        """Posterior summary of the network-level parameters, with highest-density intervals.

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
        """
        if not isinstance(prob, (int, float, np.floating)) or not 0.0 < float(prob) < 1.0:
            raise ValueError(f"prob must be in (0, 1), got {prob!r}")
        d = dict(self._native.network_properties(float(prob)))
        return pd.DataFrame(d, columns=["parameter", "mean", "std", "hdi_lo", "hdi_hi"])

    def node_properties_df(self, sort: bool = True) -> pd.DataFrame:
        """Inferred groups and scores of the nodes.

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
        """
        d = dict(self._native.node_properties())
        d["node"] = list(self._node_order)
        df = pd.DataFrame(
            d, columns=["node", "score_mean", "score_std", "group", "group_score_mean"]
        )
        if sort:
            df = df.sort_values("score_mean", ascending=False, kind="stable", ignore_index=True)
        return df

    # ------------------------------------------------------------------
    # Distribution summaries
    # ------------------------------------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """All recorded samples.

        Returns
        -------
        pandas.DataFrame
            One row per sample.  In order, the columns are

            - ``{node}_group`` and ``{node}_score`` for each node label of ``G`` (the group labels are the sampler's own: a permutation of them is meaningless);
            - the network parameters ``num_groups``, ``total_depth``, ``alignment``, ``within_group_depth``, ``between_group_depth``, ``draws_parameter``, ``density_in``, ``density_out``, ``variation_in``, ``variation_out`` and ``degree_correction``;
            - the description-length terms in nats: ``H_A_b`` (full SBM description length), of which ``H_b`` is the partition prior; ``H_Adir_G_A_s_nu`` (edge directions); ``H_s_G_b_depths`` (scores given the partition);
            - ``chain_id`` and ``beta`` (inverse temperature of the recorded replica).
        """
        df = self._native.samples_df()
        nodes = list(self._node_order)
        rename = {}
        for i, node in enumerate(nodes):
            rename[f"{i}_group"] = f"{node}_group"
            rename[f"{i}_score"] = f"{node}_score"
        return df.rename(columns=rename)

    def __getitem__(self, name: str) -> np.ndarray:
        """The draws of one quantity, as PyStan's ``fit[name]``: the last axis
        runs over the draws (chains concatenated, as in :meth:`to_frame`).

        ``"scores"`` and ``"groups"`` give arrays of shape (n_nodes, n_draws),
        nodes in ``G.nodes()`` order; the groups are the sampler's own labels,
        not aligned across draws (see :meth:`consensus_partition`).  Any other
        column of :meth:`to_frame` (a network parameter such as
        ``"within_group_depth"``, or a description-length term) gives shape
        (n_draws,).
        """
        df = self._native.samples_df()
        n = len(self._node_order)
        if name in ("scores", "groups"):
            suffix = "_score" if name == "scores" else "_group"
            return df[[f"{i}{suffix}" for i in range(n)]].to_numpy().T
        if name not in df.columns or name.endswith(("_score", "_group")):
            raise KeyError(
                f"{name!r} is not a quantity of the fit; use 'scores', 'groups' or a "
                "column of to_frame()."
            )
        return df[name].to_numpy()

    def diagnostics_df(self) -> pd.DataFrame:
        """MCMC convergence diagnostics (Vehtari et al. 2021), reproducing ArviZ's ``ess(method="bulk")`` and ``rhat()``.

        The bulk effective sample size (``ess_bulk``) is the number of independent draws the correlated MCMC samples are worth, with each chain split in half so that chains which disagree, or drift, lower it too.  R-hat compares the spread between those half-chains with the spread within them, and is near 1 (below about 1.01) when they agree.

        Returns
        -------
        pandas.DataFrame
            Columns ``quantity``, ``num_samples``, ``ess_bulk`` and ``rhat``.  The first row is the median over the individual scores (each relative to the mean score of its sample), the second the SBM description length ``H_A_b``, and the rest the network-level parameters of :meth:`network_properties_df`.  R-hat is NaN if only one chain is used or if the parameter is fixed.

        Examples
        --------
        >>> print(result.diagnostics_df())
        """
        return pd.DataFrame(
            self._native.diagnostics(),
            columns=["quantity", "num_samples", "ess_bulk", "rhat"],
        )

    def direction_loo(self, predict_neutral: bool = True) -> dict:
        """Leave-one-out cross-validation of the interaction outcomes by Pareto-smoothed importance sampling (PSIS-LOO; Vehtari, Gelman and Gabry 2017), as ArviZ's ``loo``.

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
        """
        d = self._direction_loo_edges(predict_neutral)
        w = d["weight"].to_numpy(dtype=float)
        dec = ~d["draw"].to_numpy(dtype=bool)
        k = d["pareto_k"].to_numpy(dtype=float)
        if predict_neutral:
            ll, lw, kk = d["elpd"].to_numpy(dtype=float) / w, w, k
        else:
            ll, lw, kk = np.log(d["p_win"].to_numpy(dtype=float)[dec]), w[dec], k[dec]
        if np.any(kk > 0.7):
            warnings.warn(
                f"{int(np.sum(kk > 0.7))} edges have Pareto k > 0.7: their leave-one-out "
                "estimates are unreliable.",
                UserWarning,
                stacklevel=2,
            )

        def mean_se(x, wt):
            n = wt.sum()
            if n == 0:
                return np.nan, np.nan, 0.0
            m = float(np.sum(wt * x) / n)
            var = float(np.sum(wt * (x - m) ** 2) / (n - 1)) if n > 1 else np.nan
            return m, float(np.sqrt(var / n)), n

        correct = (d["p_win"].to_numpy(dtype=float)[dec] > 0.5).astype(float)
        acc, _, n_dec = mean_se(correct, w[dec])
        ll_mean, ll_se, n_ll = mean_se(ll, lw)
        return {
            "accuracy": acc,
            "accuracy_se": float(np.sqrt(acc * (1 - acc) / n_dec)) if n_dec else np.nan,
            "accuracy_num": int(round(n_dec)),
            "log_likelihood": ll_mean,
            "log_likelihood_se": ll_se,
            "log_likelihood_num": int(round(n_ll)),
        }

    def _direction_loo_edges(self, predict_neutral: bool = True) -> pd.DataFrame:
        """Per-edge leave-one-out (src/loo.h): one row per edge of ``G``, in edge
        order, with ``winner``, ``loser`` (for a draw, as in ``G``), ``draw``,
        ``weight``, ``elpd`` (weight times the log predictive density of the
        outcome), ``pareto_k`` and ``p_win`` (decided edges: the leave-one-out
        probability that the winner beats the loser given a decision; NaN for
        draws).  ``predict_neutral`` as in :meth:`direction_loo`: with False, each
        decided edge is left out by its Bradley-Terry likelihood (so the posterior
        keeps the fact that it was decided) and only the decided edges are returned.
        Two models fitted to the same graph compare edge by edge: the difference of
        ``elpd`` sums has standard error ``sqrt(n) * std(elpd_1 - elpd_2)``."""
        if self._interactions is None:
            raise ValueError(
                "This result has no edges recorded (pickled by an older version); refit "
                "to cross-validate."
            )
        if self._native.num_samples == 0:
            raise ValueError("The fit has no samples.")
        e = self._interactions
        r = self._native.direction_loo(e["a"], e["b"], e["draw"], e["weight"], 1.0,
                                       predict_neutral)
        nodes = list(self._node_order)
        d = pd.DataFrame(
            dict(
                winner=[nodes[i] for i in e["a"]],
                loser=[nodes[i] for i in e["b"]],
                draw=np.asarray(e["draw"], dtype=bool),
                weight=np.asarray(e["weight"], dtype=float),
                elpd=r["elpd"],
                pareto_k=r["pareto_k"],
                p_win=r["p_win"],
            )
        )
        return d if predict_neutral else d[~d.draw].reset_index(drop=True)

    def direction_probabilities(
        self, node_a, node_b, draws_allowed: bool = True
    ) -> dict[str, float]:
        """Posterior-predictive probabilities of the outcomes of an interaction between ``node_a`` and ``node_b``.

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
        """
        nodes = list(self._node_order)
        for name, node in (("node_a", node_a), ("node_b", node_b)):
            if node not in nodes:
                raise ValueError(f"{name}={node!r} not found in fitted graph")
        if node_a == node_b:
            raise ValueError(f"node_a and node_b are the same node, {node_a!r}.")
        if draws_allowed and "draw" in (node_a, node_b):
            raise ValueError(
                'A node named "draw" clashes with the draw entry; pass draws_allowed=False.'
            )
        probs = self._native.direction_probabilities(
            nodes.index(node_a), nodes.index(node_b), draws_allowed
        )
        if draws_allowed:
            return {node_a: probs[0], "draw": probs[1], node_b: probs[2]}
        return {node_a: probs[0], node_b: probs[1]}

    def __getstate__(self) -> dict:
        return {
            "native": self._native,
            "node_order": self._node_order,
            "config": self._config,
            "interactions": self._interactions,
        }

    def __setstate__(self, state: dict) -> None:
        self._native = state["native"]
        self._node_order = state["node_order"]
        self._config = state["config"]
        self._interactions = state.get("interactions")  # absent in results pickled by 0.5

    def __repr__(self) -> str:
        """One line: the number of samples, and the posterior mean and 90% HDI of
        num_groups, total_depth and alignment (left out when the model fixes it)."""
        num_samples = self._native.num_samples
        head = f"Result, {num_samples} samples"
        if num_samples == 0:
            return head
        p = self.network_properties_df().set_index("parameter")
        g, t, a = p.loc["num_groups"], p.loc["total_depth"], p.loc["alignment"]
        parts = [
            f"num_groups {g['mean']:.1f} [{g['hdi_lo']:.0f}, {g['hdi_hi']:.0f}]",
            f"total_depth {t['mean']:.2f} [{t['hdi_lo']:.2f}, {t['hdi_hi']:.2f}]",
        ]
        if a["std"] > 0:
            parts.append(f"alignment {a['mean']:.2f} [{a['hdi_lo']:.2f}, {a['hdi_hi']:.2f}]")
        return f"{head}: " + ", ".join(parts)
