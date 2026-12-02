# Tests

## Native (C++) tests

Configure with tests on and run them through CTest. Run from the repository
root:

```bash
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

| test | what it checks |
|---|---|
| `mcmc_core_test` | Construction-time validation (self-loops, weights, symmetric draws, `num_groups`), the description length against an exact enumeration of stub matchings, fixed scores staying fixed under the σ moves, the accuracy of the Gaussian quantile and the Hastings ratio of the score proposal, plain Bradley–Terry with neutral edges, `value_check`, and n = 50,000 without overflow (about 2 s). |
| `weighted_bookkeeping_test` | Incremental weighted-SBM bookkeeping (H_W, weight counts) against a recount after 40,000 single-node flips and 4,000 sweeps, also in two-layer mode (under 1 s). |
| `flip_nodes_multi_test` | The multi-node path of `flip_nodes`, which merge and split use and single-site moves never touch. It is checked against two oracles: a from-scratch rebuild, and the same move made as single-node flips. |
| `merge_split_test` | Four checks (about 90 s). §1 bookkeeping after every collective move. §2 the β = 0 uniform-q prior. §2b the exact partition target `q! exp(-H_b - H_s)` over all 52 partitions of n = 5, with the score prior untempered. §3 single-site and merge/split agree at β = 1. |

All four have a plain `main()` and exit non-zero on failure; none needs data files. They can also be built by hand:

```bash
g++ -std=c++17 -O2 -Isrc tests/merge_split_test.cpp \
  src/MCMC_core.cpp src/MCMC_proposals.cpp src/MCMC_bookkeeping.cpp \
  src/MCMC_merge_split.cpp src/helpers.cpp src/globals.cpp -o build/merge_split_test
```

## Mathematica reference values

`tests/data/outputs/` holds values computed in Mathematica from the model's
definition, written out term by term independently of the C++ core:
- the entropy components of a 3-node network (`wins_draws_3node_point_eval_components.csv`);
- the exact partition posterior of a 6-node network, unweighted and weighted SBM, over all
  203 partitions (`exact6_partition_posterior.csv`);
- the coincidence matrices of small fits (`*_coincidence.csv`).

The first two come from [`tests/mathematica/fixtures.nb`](mathematica/fixtures.nb): the
model terms they use, with a note on each, and, in one subsection per fixture, the example
network it is computed on (`exampleWins3`, `exampleDraws3`, ..., `exampleWins6`, ...) and the
calculation (cells tagged `ch-fixtures`).  The notebook also writes each example network to
`tests/data/inputs/example3_*.csv` and `example6_*.csv`, which the Python tests read, so the
C++ core runs on exactly the inputs Mathematica used.  Evaluating the notebook top to bottom
writes the inputs and both fixtures; so does

```bash
wolframscript -file tests/mathematica/generate_fixtures.wls [path/to/notebook.nb]
```

which reads `tests/mathematica/fixtures.nb` without an argument and does not change the
notebook.  [`tests/mathematica/sbm_mcmc.nb`](mathematica/sbm_mcmc.nb) is the full model
notebook the terms are taken from (derivations, named models, synthetic tests).

## Python tests

```bash
pytest tests/python -q                     # everything
pytest tests/python -q -m "not statistical"  # without the slow sampling checks
```

| file | what it tests |
|---|---|
| `test_config.py` | `Config`: the model choices, their checks, and how they resolve for a graph |
| `test_input.py` | the input of `fit()`: the graph, its edges and attributes, the run arguments |
| `test_fit.py` | running `fit()`: seeds, chains, tempering, sample counts, what reaches the C++ core |
| `test_results.py` | `Result`: draws, summaries, partition estimates, direction probabilities, plots, GML |
| `test_loo.py` | leave-one-out cross-validation of the directions, against ArviZ |
| `test_weighted.py` | the weighted SBM's H_W against analytic and Mathematica values |
| `test_exactness.py` | the core energies and partition kernels against the exact posterior of a 6-node network |
| `test_reference_values.py` | Mathematica's entropy components, and the planted-partition, coincidence, tempering and prior checks |
| `test_build.py` | the installed version, imports, and that every compiled copy of the core is current |

`helpers.py` holds the graphs and settings the files share, and `conftest.py` the
shared fits.  `tests/test_wasm_parity.py` checks that a seeded wasm session runs the
native chain.

See `docs/ARCHITECTURE.md` for how each test maps to a property of the sampler.
