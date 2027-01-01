# MCE-001 – Numerical reference baselines

These are **frozen pre-refactoring results**, not analytical truth or performance
thresholds. The existing mathematical tests in `tests/pytests` and the
illustrations in `tests/pv_tests` and `tests/exposure_tests` remain independent
and are retained. The same frozen references validate graph execution with CSE enabled and disabled.

## Run comparisons

From the repository root with the project's Python environment:

```bash
python -m pytest -q tests/pytests/reference -m "reference and not slow"
python -m pytest -q tests/pytests/reference -m "reference and slow"
python -m pytest -q tests/pytests -m "not slow"
```

The first command runs compact valuation scenarios with and without CSE; the second runs larger
parameter grids; the third runs existing correctness tests and compact references.
Docker CI excludes the extended `slow` cases. Reference tests never write files.

## Generate references explicitly

```bash
python -m tests.benchmarks.generate --suite all --list
python -m tests.benchmarks.generate --suite compact --directory /tmp/mce-baselines
python -m tests.benchmarks.generate --scenario european_pv --directory /tmp/mce-baselines
```

The checked-in `baselines/v1` is the canonical snapshot of engine commit
`717f267`. Every scenario has a JSON manifest and compressed NumPy archive.
Replacements require both `--overwrite` and `--reason`. Prefer generating a
new baseline version for an intentional estimator change rather than replacing
the original one. Changing scenario inputs without updating/versioning the
baseline fails validation.

## Scenario contents

- Single points and multidimensional grids for European Black-Scholes numerical
  PV/Greeks/Hessians, analytical PV/Hessians, Heston Euler/QE, and Bermudan
  PV/exposure/Greeks.
- European analytical and regression-based exposure profiles, binary, Asian,
  barrier, basket, American, FlexiCall, bond, swap, storage under both
  Black-Scholes and Schwartz two-factor, and a mixed portfolio with duplicate
  and distinct contracts.
- CIR++/Vasicek credit cases with WWR, two netting sets, collateral, and AAD.
- Selected pathwise normalized cashflows, state transitions, netted and
  unsecured exposures for debugging. Full simulation paths are not persisted.
- Extended grids are deliberately smaller than the full illustrative plots to
  keep the checked-in snapshots and test duration manageable. Expand the scenario
  axes or create new named scenarios if a larger reference study is requested.

Each manifest contains the complete declarative inputs, coordinate axes and
order, per-point metric/parameter labels, numerical settings, phase seeds,
actual valuation route, tolerances, checksum, reference commit, source digest
and generating environment. Result archives contain values, MC standard errors,
gradient and Hessian components (including availability masks); arrays are
keyed by point index, metric/netting indices and named parameters. All arrays
are loaded with `allow_pickle=False`.

## Random draws and numerical comparison

The canonical run uses CPU, float64 and one PyTorch thread. The engine's existing
42/43 phase seeds are not changed. The test-only random tape records uncorrelated
PyTorch samples (`randn`, `rand` and their `_like` variants) and replays them
with exact draw operation, shape, dtype and order checks. Identical sample arrays
are deduplicated within each scenario archive. Correlation transforms, model
dynamics, regression and differentiation still execute normally. NumPy's
existing seeded barrier random generator remains unchanged. This reduces
platform RNG differences. Analytical-PV-only scenarios do not replay unused
legacy draws, allowing future graph pruning to remove irrelevant simulation.
Numerical BLAS/LAPACK and floating-point differences
can still occur; cross-platform parity has not been established by the Mac
generation alone. The tests do not treat Monte Carlo standard errors as
numerical equivalence tolerances.

Values are compared using rtol=1e-9, atol=1e-8; derivatives use 1e-7 for both.
Integer states and availability flags are compared exactly; nonfinite results,
shape/dtype changes, missing outputs, metadata changes and random tape
mismatches fail. The test-only scenario adapter in `runner.py` explicitly translates the v1
valuation choices into controller modes and observes native graph outputs.
The original baseline files remain unchanged.

## Measure performance (opt-in)

```bash
python -m tests.benchmarks.performance.run --scenario mixed_book --scenario cva_wwr --repeat 3
```

This reports the median and range of construction, valuation and total runtime
after warm-up, and the process RSS high-water mark. No diagnostics, draw replay,
plots or hardware-dependent CI timing assertions are used. The existing full
5,000-trade CVA performance study remains available as an opt-in script.

Illustrative scripts can continue to run as before. They may optionally reuse
the scenario configurations or the runner as their inputs in future; MCE-001
does not alter their production calculations or plots.

Read a saved surface without running the controller:

```python
from tests.benchmarks.baseline import metric_grid
from tests.benchmarks.scenarios import select_scenarios

scenario = select_scenarios(names=["european_pv"])[0]
axes, pv = metric_grid(scenario, netting_set="book", metric="pv")
# pv.shape == (len(axes["spot"]), len(axes["maturity"]), 1)
```

The measured compact CPU timing report is stored separately in
`performance/reference_cpu.jsonl` (three repetitions following warm-up).
