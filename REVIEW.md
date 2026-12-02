# Manual review checklist

The read-through before 0.6.0. Tick items as they are done; write findings under
**Notes** at the end of each part (file:line and what is wrong), not in the code.

## How to go through it

- **Read a fixed commit.** Tag the start (`git tag review-start`) and read that.
  Fixes are made in a batch at the end of each part, and you re-read only their
  diff (`git diff review-start`), not the files again.
- **Outside in for the API, inside out for the core.** Part 1 reads the package as a
  user meets it, so the API is judged by its documentation and behaviour before
  you know how it works. Part 2 then reads the core bottom-up, in the order of
  `docs/ARCHITECTURE.md`, so each file uses only what you have already read.
- **For each function, four questions:** does it do what its docstring says; are
  the name and defaults right; does every user error give a clear message; which
  test pins it (search `tests/` for the name).
- **Read R against Python, not on its own.** The R API mirrors the Python one, so
  read the two side by side and check names, defaults and errors agree.
- **Skip the generated and copied files:** `R-package/src/` other than
  `bindings.cpp` (a copy of `src/`, checked by `tools/sync_r_core.py --check`),
  `R-package/R/RcppExports.R`, `R-package/src/RcppExports.cpp`, `R-package/man/`.

Sizes are line counts, to plan sittings.

## Part 1: the API, as a user meets it (about 2,400 lines)

### 1a. Documentation and a first run
- [X] `README.md` (143): install, first example, what the model is
- [X] `docs/index.md`, `docs/api.md` (52): the documented surface
- [X] Run `examples/international_football/example.py` and `examples/journal_citations/example.py` (about 30 s each) and look at their figures
- [ ] `help(ch.fit)`, `help(ch.Config)`, `help(ch.Result)`: the docstrings read on their own

### 1b. Python API
- [ ] `__init__.py` (25): what is exported, and nothing else
- [ ] `config.py` (290): `Config`, the presets, what each field means and its default
- [ ] `fitting.py` (308): `fit()`, its run settings (PyStan names), what it checks
- [ ] `checks.py` (302): every user error (edges, weights, layers, fixed values)
- [ ] `result.py` (486): `Result`, `to_frame()`, `result[name]`, summaries, diagnostics, `direction_loo_df()`
- [ ] `plots.py` (442): each plot, its arguments and defaults
- [ ] `gml.py` (111): GML output and node attributes

### 1c. R API, against the Python
- [ ] `R/config.R` (224) against `config.py`
- [ ] `R/fit.R` (306) against `fitting.py` and `checks.py`
- [ ] `R/result.R` (278) against `result.py`
- [ ] `DESCRIPTION`, `NAMESPACE` (53): author, exports

### Notes (part 1)

## Part 2: the model and the core (about 5,000 lines)

In the reading order of `docs/ARCHITECTURE.md`. Check every energy term against
the paper's formula, and every move's acceptance ratio (proposal ratio, Jacobian,
tempering).

- [ ] `docs/model.md` (131), `docs/ARCHITECTURE.md` (193): the terms and where each is computed
- [ ] `src/globals.h` (158), `src/helpers.{h,cpp}` (470), `src/rng.h` (92): constants, special functions, prior-CDF proposals
- [ ] `src/model_presets.{h,cpp}` (130), `src/interactions.{h,cpp}` (91): presets, edges into wins and draws
- [ ] `src/fit.{h,cpp}` (274): `FitParams` to `FitResult`, `ChainRun`, tempering, warm-up
- [ ] `src/initial_state.{h,cpp}` (98), `src/modularity.{h,cpp}` (221): where a chain starts
- [ ] `src/MCMC_core.h` (346): the state, every term and move
- [ ] `src/MCMC_bookkeeping.cpp` (507): each term from scratch; `check_state_bookkeeping`
- [ ] `src/MCMC_proposals.cpp` (907): single-node, score, group-score, parameter moves; `flip_nodes`
- [ ] `src/MCMC_merge_split.cpp` (570): merge, split, merge-split
- [ ] `src/MCMC_core.cpp` (696): constructor, `MCMC_sweep`, `change_parameter`
- [ ] `src/fit_result.{h,cpp}` (879): samples, consensus partition, summaries
- [ ] `src/diagnostics.{h,cpp}` (322): ESS, R-hat (ports of ArviZ)
- [ ] `src/loo.{h,cpp}` (191): PSIS, leave-one-out of the directions

### Notes (part 2)

## Part 3: the bindings (about 1,900 lines)

- [ ] `bindings/python/bindings.cpp` (643), with `MCMC_core.pyi` (345) against it
- [ ] `R-package/src/bindings.cpp` (363)
- [ ] `bindings/wasm/src/ds_wasm.cpp` (447), `bindings/wasm/js/{index,runner,worker}.js` (480)

### Notes (part 3)

- Each binding keeps its own run defaults (`bindings/wasm/js/runner.js:104-119`,
  `config.py`/`fitting.py`, `R/config.R`/`R/fit.R`). This is deliberate: the
  browser may want lighter defaults than Python and R. Not a finding.

## Part 4: the tests (about 4,400 lines)

For each test: does it check what its name says, and would it fail if the code
were wrong? A test that cannot fail is a finding.

- [ ] `tests/python/test_exactness.py` (405): each move against an exact posterior
- [ ] `tests/python/test_reference_values.py` (443): hand-coded replications
- [ ] `tests/mcmc_core_test.cpp` (564), `merge_split_test.cpp` (247), `flip_nodes_multi_test.cpp` (174), `weighted_bookkeeping_test.cpp` (170)
- [ ] `tests/python/test_{config,input,fit,results,loo,weighted}.py` (1,670), `helpers.py`, `conftest.py`
- [ ] `tests/test_wasm_parity.py` (636), `bindings/wasm/js/test/smoke.test.mjs` (193)
- [ ] `R-package/tests/testthat/` (220)
- [ ] `tests/python/test_build.py` (145): build and version checks

### Notes (part 4)

## Part 5: build and release

- [ ] `pyproject.toml` (204), `CMakeLists.txt` (106), `noxfile.py` (117), `Makefile`
- [ ] `.github/workflows/`: what CI runs
- [ ] `TODO.md`: still current
- [ ] Release 0.6.0

### Notes (part 5)
