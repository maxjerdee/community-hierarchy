"""Plots of a fit."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .result import Result


def _group_order(node_df: pd.DataFrame) -> list:
    """Communities in ascending order of their members' mean score: the order of
    both plot_node_properties and plot_adjacency_matrix."""
    return node_df.groupby("group")["score_mean"].mean().sort_values().index.tolist()


def _group_colors(grp_order: list) -> dict:
    """``{group: colour}`` for communities in ``grp_order``: tab10, or tab20 for
    more than 10 communities, so every plot of a result colours a community the
    same way."""
    cmap, n_col = (plt.get_cmap("tab10"), 10) if len(grp_order) <= 10 else (plt.get_cmap("tab20"), 20)
    return {g: cmap(i % n_col) for i, g in enumerate(grp_order)}


def plot_node_properties(
    result,
    *,
    node_labels: str = "top",
    colors=None,
    ax=None,
    output_filename: Optional[str] = None,
):
    """Scatter plot of the inferred groups and scores.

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
    """
    if isinstance(result, Result):
        df = result.node_properties_df()
    elif isinstance(result, pd.DataFrame):
        missing = {"node", "score_mean", "score_std", "group"} - set(result.columns)
        if missing:
            raise ValueError(f"the table lacks the node_properties_df column(s) {sorted(missing)}")
        df = result
    else:
        raise TypeError("result must be a community_hierarchy.Result or the table of its "
                        "node_properties_df().")
    if node_labels not in ("top", "all", "none"):
        raise ValueError(f"node_labels must be 'top', 'all' or 'none', got {node_labels!r}")
    grp_order = _group_order(df)
    if colors is None:
        color_of = _group_colors(grp_order)
    elif len(colors) < len(grp_order):
        raise ValueError(f"colors has {len(colors)} entries for {len(grp_order)} groups")
    else:
        color_of = dict(zip(grp_order, colors))

    if ax is None:
        w = min(14.0, max(8.0, len(df) * 0.12))
        fig, ax = plt.subplots(figsize=(w, w / 2))
    else:
        fig = ax.get_figure()

    gap, pos, centres = 5.0, 0.0, []
    for g in grp_order:
        grp = df[df["group"] == g].sort_values("score_mean")
        n_g = len(grp)
        xs = pos + np.arange(n_g)
        c = color_of[g]
        alpha = max(0.25, 0.6 - 0.005 * n_g)
        ax.errorbar(xs, grp["score_mean"], yerr=grp["score_std"], fmt="none", color=c,
                    elinewidth=max(0.3, 0.6 - 0.004 * n_g), capsize=0, alpha=alpha, zorder=2)
        ax.scatter(xs, grp["score_mean"], s=10, color=c, alpha=min(alpha + 0.3, 1.0), zorder=3)
        ax.hlines(grp["score_mean"].mean(), xs[0] - 0.4, xs[-1] + 0.4, colors=c,
                  linewidth=1.6, zorder=4)
        shown = {"top": grp.tail(1), "all": grp, "none": grp.iloc[:0]}[node_labels]
        for x, row in zip(xs[n_g - len(shown):], shown.itertuples(index=False)):
            ax.annotate(str(row.node), xy=(x, row.score_mean + row.score_std),
                        xytext=(0, 2), textcoords="offset points", rotation=90,
                        # the letters (not the descenders) centred on the error bar
                        rotation_mode="anchor", ha="left", va="center_baseline",
                        fontsize=6, color="#222222",
                        annotation_clip=False, zorder=5)
        centres.append(float(xs.mean()))
        pos += n_g - 1 + gap

    ax.axhline(0, color="#aaaaaa", lw=0.7, alpha=0.6, zorder=1)
    ax.set_xlim(-gap / 2, pos - gap / 2)
    ax.set_xticks(centres)
    ax.set_xticklabels([f"G{i + 1}" for i in range(len(grp_order))])
    # A label that would overlap the one before it (narrow communities) drops a line.
    fig.canvas.draw()
    ticks = ax.get_xticklabels()
    boxes = [t.get_window_extent() for t in ticks]
    lowered = False
    for i in range(1, len(ticks)):
        lowered = not lowered and boxes[i].x0 < boxes[i - 1].x1
        if lowered:
            ticks[i].set_text("\n" + ticks[i].get_text())
    ax.set_xticklabels([t.get_text() for t in ticks])
    ax.set_xlabel("Community (inferred)")
    ax.set_ylabel(r"$s_i$ (score)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if output_filename is not None:
        fig.savefig(output_filename, bbox_inches="tight")
    return fig, ax


def plot_adjacency_matrix(
    G: nx.Graph,
    result: "Result",
    *,
    ax=None,
    log_scale_weights: bool = False,
    output_filename: Optional[str] = None,
):
    """Plot the adjacency matrix of ``G`` ordered by inferred community.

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
    """
    import matplotlib.patches as mpatches

    if isinstance(G, Result) and isinstance(result, nx.Graph):
        raise TypeError("plot_adjacency_matrix takes (G, result): the graph first.")
    if not isinstance(result, Result):
        raise TypeError("result must be a community_hierarchy.Result instance.")
    if not isinstance(G, nx.Graph):
        raise TypeError("G must be a NetworkX graph.")

    node_df = result.node_properties_df()

    # Communities in ascending mean score, nodes within by score: the order and
    # colours of plot_node_properties
    grp_order = _group_order(node_df)
    K = len(grp_order)

    sorted_df = (
        node_df.assign(_grp_rank=node_df["group"].map({g: i for i, g in enumerate(grp_order)}))
        .sort_values(["_grp_rank", "score_mean"])
        .reset_index(drop=True)
    )
    node_order = sorted_df["node"].tolist()
    grp_sizes = sorted_df.groupby("_grp_rank", sort=True).size().values
    boundaries = list(np.concatenate([[0], np.cumsum(grp_sizes)]))

    color_of = _group_colors(grp_order)
    colors = [color_of[g] for g in grp_order]

    # Build adjacency matrix
    n = len(node_order)
    idx = {nd: i for i, nd in enumerate(node_order)}
    A = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        if u in idx and v in idx:
            w = d.get("weight", 1.0)
            A[idx[u], idx[v]] += w
            if not G.is_directed():
                A[idx[v], idx[u]] += w

    # Axes
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.get_figure()

    if log_scale_weights and (A > 0).any():
        from matplotlib.colors import LogNorm

        lo, hi = float(A[A > 0].min()), float(A.max())
        norm = LogNorm(vmin=lo if lo < hi else hi / 10, vmax=hi)  # equal weights: black
        A = np.ma.masked_less_equal(A, 0)  # empty cells: masked, drawn white
    else:
        norm = plt.Normalize(vmin=0, vmax=float(A.max()) if (A > 0).any() else 1.0)
    ax.imshow(A, aspect="equal", cmap="Greys", norm=norm, interpolation="nearest", origin="upper")

    # Community grid lines
    for b in boundaries[1:-1]:
        ax.axvline(b - 0.5, color="black", lw=0.5, zorder=3)
        ax.axhline(b - 0.5, color="black", lw=0.5, zorder=3)

    # Diagonal
    ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color="black", lw=0.4, zorder=4)
    ax.set_xticks([])
    ax.set_yticks([])

    # Color strips — finalize layout first so get_position() is accurate
    fig.canvas.draw()
    pos = ax.get_position()
    sh = 0.06 * pos.height
    sw = 0.06 * pos.width

    ax_top = fig.add_axes([pos.x0, pos.y1, pos.width, sh])
    ax_left = fig.add_axes([pos.x0 - sw, pos.y0, sw, pos.height])

    for k, (s, e) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        c = colors[k]
        ax_top.add_patch(mpatches.Rectangle((s, 0), e - s, 1, color=c, ec="none"))
        ax_left.add_patch(mpatches.Rectangle((0, s), 1, e - s, color=c, ec="none"))

    ax_top.set_xlim(0, n)
    ax_top.set_ylim(0, 1)
    ax_top.axis("off")
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(n, 0)
    ax_left.axis("off")

    if output_filename is not None:
        fig.savefig(output_filename, bbox_inches="tight")

    return fig, ax


def plot_MCMC_entropy(
    result: "Result",
    *,
    ax=None,
    output_filename: Optional[str] = None,
):
    """Trace plot of the description length over the samples, one line per chain.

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
    """

    if not isinstance(result, Result):
        raise TypeError("result must be a community_hierarchy.Result instance.")

    samples_df = result.to_frame()
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.get_figure()
    dl = samples_df["H_A_b"] + samples_df["H_Adir_G_A_s_nu"] + samples_df["H_s_G_b_depths"]
    chains = samples_df["chain_id"].unique() if len(samples_df) else []
    for c in chains:
        sel = (samples_df["chain_id"] == c).to_numpy()
        ax.plot(
            np.arange(sel.sum()),
            dl[sel].to_numpy(),
            lw=1.0,
            label=f"chain {c}" if len(chains) > 1 else None,
        )
    if len(chains) > 1:
        ax.legend(frameon=False)
    ax.set_xlabel("Sample index within chain")
    ax.set_ylabel("Description length (nats)")
    ax.set_title("Convergence of MCMC")

    if output_filename is not None:
        fig.savefig(output_filename)

    return fig, ax
