"""Running fit(): seeds, chains, tempering, sample counts and what reaches the C++ core."""

from __future__ import annotations

import community_hierarchy.MCMC_core as native
import networkx as nx
import numpy as np
import pytest
from community_hierarchy import Config, Result, fit
from helpers import (
    _graph,
    _small_graph,
)


# fit() argument forwarding
def _make_fake_native_result(G):
    """Return a minimal fake native result for monkeypatching _fit_backend."""
    # Use a real tiny fit so we have a valid native object to introspect
    # but capture the kwargs passed to it.
    pass  # implemented inline below


def _dl_trace(seed: int = 7, **kwargs) -> np.ndarray:
    args = dict(
        num_chains=4,
        num_samples=20,
        sweeps_per_sample=2,
        num_warmup=10,
        seed=seed,
        show_progress=False,
    )
    args.update(kwargs)
    return np.asarray(fit(_graph(), **args).to_frame()["H_A_b"], dtype=float)


def test_fit_returns_result():
    G = _small_graph()
    config = Config()
    result = fit(G, config, num_samples=20, timeout=10.0)
    assert isinstance(result, Result)


def test_fit_forwards_seed_and_chains_to_backend(monkeypatch):
    """fit() must pass seed, num_chains, num_warmup, num_samples to backend."""
    import community_hierarchy.fitting as core_mod

    captured = {}
    _real_backend = core_mod._fit_backend

    def _recording_backend(**kwargs):
        captured.update(kwargs)
        return _real_backend(**kwargs)

    monkeypatch.setattr(core_mod, "_fit_backend", _recording_backend)

    G = _small_graph()
    fit(G, num_chains=2, num_samples=5, num_warmup=10, seed=99, timeout=30.0)

    assert captured["num_chains"] == 2
    assert captured["num_samples"] == 5
    assert captured["num_warmup"] == 10
    assert captured["seed"] == 99


def test_fit_forwards_num_tempering_chains(monkeypatch):
    """fit() must forward num_tempering_chains to the backend when provided."""
    import community_hierarchy.fitting as core_mod

    captured = {}
    _real_backend = core_mod._fit_backend

    def _recording_backend(**kwargs):
        captured.update(kwargs)
        return _real_backend(**kwargs)

    monkeypatch.setattr(core_mod, "_fit_backend", _recording_backend)

    G = _small_graph()
    fit(G, num_samples=5, num_tempering_chains=4, seed=1, timeout=30.0)

    assert captured.get("num_tempering_chains") == 4, (
        f"num_tempering_chains was not forwarded to _fit_backend "
        f"(captured keys: {list(captured.keys())})"
    )


def test_initial_partition_explicit_is_used(monkeypatch):
    """An explicit initial_partition of the correct length is forwarded to the backend."""
    import community_hierarchy.fitting as core_mod

    captured = {}
    _real_backend = core_mod._fit_backend

    def _recording_backend(**kwargs):
        captured.update(kwargs)
        return _real_backend(**kwargs)

    monkeypatch.setattr(core_mod, "_fit_backend", _recording_backend)

    G = _small_graph()
    n = G.number_of_nodes()
    init_p = list(range(n))  # each node in its own group
    fit(G, initial_partition=init_p, num_samples=5, timeout=15.0)

    assert captured["initial_partition"] == init_p


# All chains used to share ONE global mt19937, drawn from concurrently by the
# std::async chain threads (each MCMC constructor also reseeded it).  Results
# with num_chains > 1 could not be reproduced from the seed.
@pytest.mark.parametrize("num_tempering_chains", [1, 3])
def test_multichain_fit_is_reproducible(num_tempering_chains):
    a = _dl_trace(num_tempering_chains=num_tempering_chains)
    b = _dl_trace(num_tempering_chains=num_tempering_chains)
    assert np.array_equal(a, b)


def test_different_seeds_give_different_chains():
    assert not np.array_equal(_dl_trace(seed=7), _dl_trace(seed=8))


# Tempering replicas were each built with their own seed, but every MCMC
# constructor reseeded the one thread_local generator, so only the last
# replica's seed counted.  fit() now seeds the generator once per chain and
# builds replicas with seed -1, which must leave the stream untouched.
def test_negative_seed_does_not_reseed_the_generator():

    G = nx.gnp_random_graph(12, 0.3, seed=5, directed=True)
    wins = [dict() for _ in range(12)]
    for u, v in G.edges():
        wins[u][v] = 1.0
    draws = [dict() for _ in range(12)]

    def make(seed):
        return native.MCMC(
            wins=wins,
            draws=draws,
            partition=[i % 3 for i in range(12)],
            scores=[0.0] * 12,
            num_groups=3,
            seed=seed,
            degree_correction=0.5,
            degree_correction_fixed=True,
        )

    def trace(m):
        out = []
        for _ in range(20):
            m.MCMC_sweep(1.0, 1, True)
            out.append(m.H_A_b)
        return out

    reference = trace(make(11))
    m = make(11)
    make(-1)  # must not disturb the stream m is about to use
    assert trace(m) == reference
    m = make(11)
    make(12)  # a non-negative seed does reseed it
    assert trace(m) != reference


def test_raw_mcmc_degree_correction_default_and_range():
    # The raw class used to default to degree_correction=1.0 (Dirichlet
    # concentration 0): H_k was NaN and the first sweep threw.

    kw = dict(
        wins=[{1: 1.0}, {}, {}],
        draws=[{}, {}, {}],
        partition=[0, 0, 1],
        scores=[0.0, 0.0, 0.0],
        num_groups=2,
    )
    m = native.MCMC(**kw)
    assert np.isfinite(m.H_k)
    m.MCMC_sweep(1.0, 1, True)
    with pytest.raises(ValueError, match="degree_correction"):
        native.MCMC(degree_correction=1.0, **kw)


def test_every_sampling_iteration_is_recorded():
    # num_samples iterations per chain, each one a sample: no separate thinning,
    # since sweeps_per_sample sets the spacing.
    G = _small_graph()
    r = fit(G, num_chains=2, num_samples=9, num_warmup=2, seed=1, show_progress=False)
    assert len(r.to_frame()) == 2 * 9
    with pytest.raises(TypeError):
        fit(G, num_thin=4)


def test_fit_has_no_time_limit_by_default():
    """timeout=None (the default) runs to completion; a number is a limit."""
    import inspect

    assert inspect.signature(fit).parameters["timeout"].default is None
    G = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    result = fit(G, num_samples=5, num_warmup=5, seed=1, timeout=None,
                 show_progress=False)
    assert len(result.to_frame()) == 4 * 5  # 4 chains by default
    with pytest.raises(ValueError, match="or None"):
        fit(G, timeout=0)


def test_score_move_survives_extreme_depths():
    """sigma_b >> sigma_w with a node alone in its group: 1 - f in the score
    proposal rounds to 0 or below in floating point (rho = 1e16).  The proposal must stay
    finite and the cached group sums free of NaN (inf - inf).  Seen on macOS arm64
    as "Bookkeeping mismatch for H_s_G_b_depths: cached=nan"."""
    wins = [{1: 1.0, 2: 1.0}, {2: 1.0}, {}]
    draws = [{}, {}, {}]
    n = 3
    state = native.MCMC(
        wins, draws, partition=list(range(n)), partition_fixed=True, scores=[0.0] * n,
        num_groups=n, num_groups_fixed=True,
        within_group_depth=1e-4, within_group_depth_fixed=True,
        between_group_depth=1e4, between_group_depth_fixed=True,
        draws_parameter=0.0, draws_parameter_fixed=True, seed=7,
    )
    for _ in range(500):
        state.propose_score_move()
    state.check_state_bookkeeping()
    assert all(np.isfinite(state.scores))


def test_score_prior_cache_stays_exact_far_in_the_depth_tails():
    """sigma_b / sigma_w = 1e24 (shared groups, large scores): the score prior is a
    difference of terms ~1e30 or more.  The score move must update its cache by the
    change itself; subtracting and adding the whole terms drifted by whole units (seen
    on Windows as "Bookkeeping mismatch for H_s_G_b_depths: cached=-4294978066,
    actual=-5760", one rounding step of a 1e25 term)."""
    wins = [{1: 1.0, 2: 1.0}, {2: 1.0, 3: 1.0}, {3: 1.0}, {0: 1.0}]
    draws = [{}, {}, {}, {}]
    n = 4
    state = native.MCMC(
        wins, draws, partition=[0, 0, 1, 1], partition_fixed=True,
        scores=[3e6, 2e6, -1e6, -2e6], num_groups=2, num_groups_fixed=True,
        within_group_depth=1e-12, within_group_depth_fixed=True,
        between_group_depth=1e12, between_group_depth_fixed=True,
        draws_parameter=0.0, draws_parameter_fixed=True, seed=3,
    )
    for _ in range(200):
        for _ in range(20):
            state.propose_score_move()
        state.check_state_bookkeeping()  # throws on a mismatch


def test_depths_stay_within_the_truncated_prior():
    """The sampler keeps sigma_b <= 1e6 sigma_w (MAX_DEPTH_RATIO, globals.h): beyond it
    the scores cannot be represented next to their group means.  A start outside the
    region is moved into it, and no sample leaves it."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fit(_graph(), num_chains=2, num_samples=200, num_warmup=20, seed=4,
                initial_within_group_depth=1e-3, initial_between_group_depth=1e5, show_progress=False)
    s = r.to_frame()
    assert (s.between_group_depth <= 1e6 * s.within_group_depth * (1 + 1e-12)).all()


def test_a_short_run_warns_that_the_partition_has_few_effective_samples():
    """fit warns when the bulk ESS of H_A_b (the partition) is below 100, and not
    when the partition is fixed (its ESS is then undefined)."""
    import warnings

    G = _graph()
    with pytest.warns(UserWarning, match="effective sample size of the partition"):
        fit(G, num_chains=2, num_samples=10, num_warmup=2, seed=1, show_progress=False)
    nx.set_node_attributes(G, {n: i % 2 for i, n in enumerate(G.nodes())}, "team")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(G, Config(group_attribute="team"), num_chains=2, num_samples=10, num_warmup=2,
            seed=1, show_progress=False)
    assert not [w for w in caught if "effective sample size" in str(w.message)]
