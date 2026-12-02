"""Result: the draws, the summaries, the partition estimates, plots and GML output."""

from __future__ import annotations

import warnings

import community_hierarchy as ch
import networkx as nx
import numpy as np
import pytest
from community_hierarchy import Config, fit
from helpers import (
    _QUICK,
    _graph,
    _small_graph,
)


def test_result_to_frame_shape(small_result):
    result = small_result
    G = _small_graph()
    df = result.to_frame()
    assert len(df) > 0
    for node in G.nodes():
        assert f"{node}_group" in df.columns
        assert f"{node}_score" in df.columns
    for param in (
        "num_groups",
        "density_in",
        "density_out",
        "H_A_b",
        "H_Adir_G_A_s_nu",
        "H_s_G_b_depths",
    ):
        assert param in df.columns


def test_result_getitem_shapes(small_result):
    result = small_result
    n, d = _small_graph().number_of_nodes(), len(result.to_frame())
    assert result["scores"].shape == (n, d)
    assert result["groups"].shape == (n, d)
    assert result["individual_depth"].shape == (d,)
    with pytest.raises(KeyError):
        result["nope"]


def test_result_mdl(small_result):
    result = small_result
    assert isinstance(result.mdl, float)
    df = result.to_frame()
    total_dl = df["H_A_b"] + df["H_Adir_G_A_s_nu"] + df["H_s_G_b_depths"]
    assert result.mdl == pytest.approx(float(total_dl.min()))


# New API: network_properties_df and node_properties_df
def test_result_network_properties_df_columns(small_result):
    result = small_result
    npdf = result.network_properties_df()
    assert list(npdf.columns) == ["parameter", "mean", "std", "hdi_lo", "hdi_hi"]
    params = set(npdf["parameter"])
    assert "alignment" in params
    assert "total_depth" in params
    assert "group_depth" in params
    assert "num_groups" in params
    assert len(npdf) == 11  # 9 base + total_depth + alignment


def test_result_network_properties_df_prob():
    G = _small_graph()
    result = fit(G, num_samples=50, timeout=10.0)
    npdf90 = result.network_properties_df(prob=0.90)
    npdf50 = result.network_properties_df(prob=0.50)
    # Narrower interval for prob=0.50
    icc90 = npdf90[npdf90["parameter"] == "alignment"].iloc[0]
    icc50 = npdf50[npdf50["parameter"] == "alignment"].iloc[0]
    assert icc90["hdi_hi"] - icc90["hdi_lo"] >= icc50["hdi_hi"] - icc50["hdi_lo"]


def test_result_network_properties_df_agrees_with_draws():
    """network_properties_df means are the means of the draws."""
    G = _small_graph()
    result = fit(G, num_samples=20, timeout=10.0)
    npdf = result.network_properties_df().set_index("parameter")
    for p in (
        "num_groups",
        "density_in",
        "density_out",
        "variation_in",
        "variation_out",
        "degree_correction",
        "individual_depth",
        "group_depth",
        "draws_parameter",
        "total_depth",
        "alignment",
    ):
        np.testing.assert_allclose(npdf.loc[p, "mean"], result[p].mean(), rtol=1e-9)


def test_network_properties_df_validates_prob():
    r = fit(_graph(), **_QUICK)
    for bad in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="prob"):
            r.network_properties_df(prob=bad)


def test_result_node_properties_df_columns(small_result):
    result = small_result
    G = _small_graph()
    ndf = result.node_properties_df()
    assert list(ndf.columns) == ["node", "score_mean", "score_std", "group", "group_score_mean"]
    assert len(ndf) == G.number_of_nodes()
    assert set(ndf["node"]) == set(G.nodes())
    assert ndf["group"].dtype in (np.int32, np.int64, int)


def test_result_node_properties_df_sort(small_result):
    """Sorted by score_mean, highest first, by default; G.nodes() order with sort=False."""
    sorted_df = small_result.node_properties_df()
    plain = small_result.node_properties_df(sort=False)
    assert list(plain["node"]) == list(_small_graph().nodes())
    assert sorted_df["score_mean"].is_monotonic_decreasing
    assert list(sorted_df.index) == list(range(len(sorted_df)))
    back = sorted_df.set_index("node").loc[plain["node"]].reset_index()
    assert back.equals(plain)


def test_result_consensus_partition_shape(small_result):
    result = small_result
    G = _small_graph()
    cp = result.consensus_partition()
    assert isinstance(cp, np.ndarray)
    assert len(cp) == G.number_of_nodes()
    assert cp.dtype in (np.int32, np.int64, int)


# Default consensus is the maximum-overlap consensus (Peixoto 2021) with the
# number of groups free, as graph-tool's partition_overlap_center.
# The thinning keeps max(min_samples, ESS of H_A_b) evenly spaced samples.
def _overlap(c, b):
    from scipy.optimize import linear_sum_assignment

    c, b = np.asarray(c), np.asarray(b)
    _, c = np.unique(c, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    M = np.zeros((c.max() + 1, b.max() + 1))
    np.add.at(M, (c, b), 1)
    r, s = linear_sum_assignment(-M)
    return M[r, s].sum()


def _small_fit():
    G = nx.gnp_random_graph(40, 0.12, seed=4, directed=True)
    return fit(
        G,
        num_chains=2,
        num_samples=40,
        sweeps_per_sample=2,
        num_warmup=50,
        seed=3,
        show_progress=False,
    )


def test_consensus_is_deterministic():
    r = _small_fit()
    assert list(r.consensus_partition()) == list(r.consensus_partition())


def test_moc_overlap_no_worse_than_its_starts():
    """The MOC ascends from its starts, so its total overlap with the samples is
    no worse than theirs: the one-group partition and the first sample."""
    r = _small_fit()
    df = r.to_frame()
    P = df[[f"{v}_group" for v in r._node_order]].values
    total = lambda c: sum(_overlap(c, p) for p in P)
    free = total(r.consensus_partition())
    assert free >= total(P[0]) and free >= total(np.zeros(P.shape[1], int))


def test_unrestricted_moc_recovers_planted_partition():
    """Peixoto's (and graph-tool's documentation) example: noisy copies of one
    partition, each with a node given a random label among 5.  Run through a
    fit result whose samples are those copies."""
    rng = np.random.default_rng(0)
    x = np.array([5, 5, 2, 0, 1, 0, 1, 0, 0, 0, 0])
    nat = _small_fit()._native
    _, lst = nat.__getstate__()
    template = dict(lst[0])
    samples = []
    for _ in range(200):
        y = x.copy()
        y[rng.integers(len(y))] = rng.integers(5)
        d = dict(template)
        d.update(
            partition=[int(v) for v in y],
            scores=[0.0] * len(x),
            num_groups=len(set(y)),
            H_A_b=float(rng.normal()),
        )
        samples.append(d)
    res = type(nat).__new__(type(nat))
    res.__setstate__((len(x), samples))
    c = np.asarray(res.consensus_partition(1000))
    assert _overlap(c, x) == len(x) and len(set(c)) == len(set(x))


def test_consensus_thinning_floor_and_ess():
    G = nx.gnp_random_graph(40, 0.12, seed=4, directed=True)
    r = fit(
        G,
        num_chains=2,
        num_samples=200,
        sweeps_per_sample=1,
        num_warmup=20,
        seed=5,
        show_progress=False,
    )
    T = r._native.num_samples
    assert len(r._native.consensus_sample_indices(1000)) == T  # fewer than floor: all
    assert len(r._native.consensus_sample_indices(0)) == T  # 0 disables thinning
    d = r.diagnostics_df()
    ess = float(d.loc[d["quantity"] == "H_A_b", "ess_bulk"].iloc[0])
    assert ess == r._native.partition_ess()  # the row consensus_partition thins by
    m = len(r._native.consensus_sample_indices(50))
    assert m == min(T, max(50, int(np.ceil(ess))))
    idx = r._native.consensus_sample_indices(50)
    assert idx == sorted(set(idx)) and idx[0] == 0
    try:
        with warnings.catch_warnings():  # ArviZ announces its refactor on import
            warnings.simplefilter("ignore", FutureWarning)
            import arviz as az
    except ImportError:
        return
    df = r.to_frame()
    L = df.groupby("chain_id").size().min()
    x = np.stack([g["H_A_b"].values[:L] for _, g in df.groupby("chain_id")])
    assert abs(ess - float(az.ess(x, method="bulk"))) <= 0.02 * float(az.ess(x, method="bulk")) + 1


def test_direction_probabilities_draws_allowed(ranked_result):
    p = ranked_result.direction_probabilities("A", "D", draws_allowed=True)
    assert list(p) == ["A", "draw", "D"]
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["A"] > 0.5


def test_direction_probabilities_no_draws(ranked_result):
    p = ranked_result.direction_probabilities("A", "D", draws_allowed=False)
    assert list(p) == ["A", "D"]
    assert sum(p.values()) == pytest.approx(1.0)
    assert p["A"] > 0.5


def test_direction_probabilities_rejects_ambiguous_keys(ranked_result):
    with pytest.raises(ValueError, match="same node"):
        ranked_result.direction_probabilities("A", "A")


def test_direction_probabilities_agrees_with_samples(ranked_result):
    """C++ result must match the same formula applied to samples_df().

    Uses the same numerically stable shift as the C++ implementation to avoid
    exp overflow on samples with large score magnitudes.
    """
    samp = ranked_result.to_frame()
    for draws_allowed in (True, False):
        p_cpp = ranked_result.direction_probabilities("A", "D", draws_allowed=draws_allowed)
        sa = samp["A_score"].values
        sd = samp["D_score"].values
        # Subtract per-sample max to match C++ overflow-safe computation
        if draws_allowed:
            nu = samp["draws_parameter"].values
            shift = np.maximum(np.maximum(sa, sd), (sa + sd) / 2.0)
            draw = nu * np.exp((sa + sd) / 2.0 - shift)
        else:
            shift = np.maximum(sa, sd)
            draw = np.zeros(len(sa))
        ea = np.exp(sa - shift)
        ed = np.exp(sd - shift)
        Z = ea + ed + draw
        p_py = {"A": float((ea / Z).mean()), "D": float((ed / Z).mean())}
        if draws_allowed:
            p_py["draw"] = float((draw / Z).mean())
        for key in p_cpp:
            assert p_cpp[key] == pytest.approx(p_py[key], abs=1e-12)


def test_direction_probabilities_unknown_node(ranked_result):
    with pytest.raises(ValueError, match="node_a"):
        ranked_result.direction_probabilities("X", "D")
    with pytest.raises(ValueError, match="node_b"):
        ranked_result.direction_probabilities("A", "X")


def test_plot_adjacency_matrix(small_result):
    """plot_adjacency_matrix(G, result) draws; the arguments swapped raise a TypeError
    that says the graph comes first."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from community_hierarchy import plot_adjacency_matrix

    G = _small_graph()
    for log_scale in (False, True):
        fig, ax = plot_adjacency_matrix(G, small_result, log_scale_weights=log_scale)
        plt.close(fig)
    with pytest.raises(TypeError, match="graph first"):
        plot_adjacency_matrix(small_result, G)


def test_plot_node_properties_options(small_result):
    """plot_node_properties draws from a Result or a node_properties_df table, with
    every label mode and the per-node options."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from community_hierarchy import plot_node_properties

    K = small_result.node_properties_df().group.nunique()
    for labels, n_text in (("top", K), ("all", len(small_result.node_properties_df())), ("none", 0)):
        fig, ax = plot_node_properties(small_result, node_labels=labels)
        assert ax.get_ylabel() and len(ax.get_xticks()) == K
        assert len(ax.texts) == n_text
        plt.close(fig)
    with pytest.raises(ValueError):
        plot_node_properties(small_result, node_labels="some")
    fig, ax = plot_node_properties(small_result, colors=["black"] * K)
    plt.close(fig)
    with pytest.raises(ValueError, match="colors"):
        plot_node_properties(small_result, colors=[])
    # The saved table draws the same plot as the Result.
    table = small_result.node_properties_df()
    fig, ax = plot_node_properties(table, node_labels="all")
    assert sorted(t.get_text() for t in ax.texts) == sorted(map(str, table.node))
    plt.close(fig)
    with pytest.raises(ValueError, match="score_std"):
        plot_node_properties(table.drop(columns="score_std"))
    with pytest.raises(TypeError):
        plot_node_properties("not a result")


def test_plot_MCMC_entropy_draws_one_line_per_chain():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = fit(_graph(), **{**_QUICK, "num_chains": 3, "num_samples": 5})
    fig, ax = ch.plot_MCMC_entropy(r)
    assert len(ax.get_lines()) == 3
    plt.close(fig)


def test_write_gml_uses_network_properties(tmp_path):
    r = fit(_graph(), **{**_QUICK, "num_samples": 20})
    out = tmp_path / "out.gml"

    ch.write_gml_with_inferences(_graph(), str(out), r)  # filterwarnings=error: no deprecation
    H = nx.read_gml(out)
    for key in ("inferred_alignment_mean", "inferred_total_depth_hdi_lo", "inferred_group_depth_hdi_hi"):
        assert key in H.graph
    for row in r.node_properties_df().itertuples(index=False):
        attrs = H.nodes[str(row.node)]
        assert attrs["inferred_group"] == row.group
        assert attrs["inferred_score"] == pytest.approx(row.score_mean)


def test_diagnostics_match_arviz():
    """The C++ ESS and R-hat (src/diagnostics.h) reproduce ArviZ's, odd chain lengths included."""
    az = pytest.importorskip("arviz")
    r = fit(
        _graph(),
        num_chains=3,
        num_samples=151,
        num_warmup=10,
        seed=4,
        show_progress=False,
    )
    d = r.diagnostics_df().set_index("quantity")
    s = r.to_frame()
    chains = sorted(s.chain_id.unique())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for q in ("individual_depth", "group_depth", "num_groups", "alignment", "H_A_b"):
            x = np.stack([s[q][s.chain_id == c].to_numpy() for c in chains])
            for col, ref in (
                ("ess_bulk", az.ess(x, method="bulk")),
                ("ess_tail", az.ess(x, method="tail")),
                ("rhat", az.rhat(x)),
            ):
                assert d.loc[q, col] == pytest.approx(float(ref), rel=1e-8, nan_ok=True), (q, col)


def test_print_summarises_the_fit(ranked_result):
    """print(result): one line, the number of samples and three parameters."""
    text = repr(ranked_result)
    assert "\n" not in text
    assert text.startswith(f"Result, {ranked_result._native.num_samples} samples: num_groups ")
    assert ", total_depth " in text and ", alignment " in text


def test_print_leaves_out_a_fixed_alignment():
    """The independent model fixes group_depth, so the alignment, at 0."""
    r = fit(
        _graph(), Config(interaction="independent"), num_samples=20, seed=1, show_progress=False
    )
    assert "total_depth" in repr(r) and "alignment" not in repr(r)
