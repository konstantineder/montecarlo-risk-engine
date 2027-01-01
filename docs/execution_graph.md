# Execution architecture (MCE-002–MCE-009)

The controller supports both implementations. The graph path is the default
(`ExecutionMode.AUTO`) for registered built-in products. Custom product classes
must explicitly opt in; otherwise AUTO uses the legacy implementation for the
whole portfolio. GRAPH is strict and rejects an unregistered product.

## Controller API

```python
from common.enums import ExecutionMode, SimulationScheme, ValuationMode
from controller.controller import SimulationController

controller = SimulationController(
    netting_sets=netting_sets,
    model=model,
    risk_metrics=risk_metrics,
    num_paths_mainsim=20_000,
    num_paths_presim=10_000,
    num_steps=4,
    simulation_scheme=SimulationScheme.ANALYTICAL,
    execution_mode=ExecutionMode.GRAPH,
    valuation_mode=ValuationMode.ANALYTICAL_IF_AVAILABLE,
    differentiate=True,
)
results = controller.run_simulation()
```

| Valuation mode | Behavior |
|---|---|
| `None` (default) | Preserve the historical estimator, including metric-level analytical PV and European BS exposure shortcuts. |
| `MONTE_CARLO` | Always use numerical PV and LSM continuation instead of direct analytical valuation. Explicit product-level features such as control variates remain in place. |
| `ANALYTICAL_IF_AVAILABLE` | Use a supported analytical PV and/or conditional exposure formula and fall back to Monte Carlo where unavailable. Exposure distributions still require simulated paths. |
| `ANALYTICAL_ONLY` | Require an analytical PV and no path-dependent requests. Reject exposure metrics and unsupported product/model combinations rather than silently simulating. |

The valuation mode is independent of the path simulation scheme (exact,
Euler, QE). Explicit valuation modes require graph execution. The old
`ExecutionMode.LEGACY` remains available for comparisons.

## Layers and dependencies

- **MCE-002:** `execution.plan.ExecutionPlan` contains immutable simulation,
  reporting, collateral query and product timeline mappings, including
  backward LSM steps. `graph.requests.RequestPlanner` assigns typed atomic
  and composite handles, independent of resolution. Atomic identity includes
  observation time, asset, request type, request ID and contractual dates.
- **MCE-003:** `execution.context.RunContext` owns paths, a value store and a
  fresh model Cholesky cache. Bound product and metric copies isolate the
  legacy integer-handle API from the original contracts. Regression coefficients
  are normal node outputs, not mutable product fields. A compiled program can
  be executed with fresh contexts from its bindings.
- **MCE-004:** frozen, polymorphic nodes expose `evaluate(inputs, context)`.
  The registry performs safe structural common-subexpression elimination.
  The compiler validates dependencies, detects cycles and phase inversions,
  sorts topologically and prunes unused nodes. The executor does not dispatch
  by product, model or operation enum.
- **MCE-005:** European payoff, underlying/model requests, discounting,
  regression basis, regression fit and continuation are separate nodes.
- **MCE-006:** a single `AnalyticalValueNode` delegates to an
  explicit analytical formula; `AnalyticalValuation` selects the valuation policy. Conditional valuation uses resolved state
  inputs; static PV needs no simulated paths. The selected asset's model comes
  from ModelConfig, not a second parameter-node hierarchy.
- **MCE-007:** backward PRE fits consume later exercise fits; chronological MAIN
  state transitions consume the PRE coefficients explicitly. Bermudan, American,
  FlexiCall and Storage use the existing vectorized exercise/action formulas.
- **MCE-008:** Binary, Basket, Asian and discrete Barrier payoffs use payoff and
  discount nodes. Asian observation matrices and averages can be shared.
  Bonds, swaps and stochastic bridge barriers construct explicit valuation
  operations; their established cashflow mathematics are retained.
- **MCE-009:** metrics still inherit from Metric and declare their pathwise
  requirements. Their graph nodes delegate evaluation to the metric instance.
  Signed trade paths are summed before thresholds/MPoR and risk metrics.
  Analytical PV contributions are combined with numerical PV, whose standard
  error is computed from the aggregated numerical cashflows. CVA requests are
  explicit model request dependencies.

## Execution phases

```mermaid
flowchart TD
    Plan[Execution plan + request plan] --> Compile[Compile graph]
    Compile --> Static[STATIC analytical PV]
    Compile --> PrePaths[PRE model requests]
    PrePaths --> Fit[Backward LSM regression]
    Compile --> MainPaths[MAIN model requests]
    Fit --> Transition[Forward state transitions]
    MainPaths --> Transition
    MainPaths --> Conditional[Analytical conditional values]
    Transition --> Paths[Discounted cashflows and exposure paths]
    Conditional --> Paths
    Paths --> Net[Netting and collateral]
    Static --> Metric[Metric nodes]
    Net --> Metric
    Metric --> Result[SimulationResults + AAD]
```

## Structural common-subexpression elimination (MCE-011)

The registry interns frozen nodes directly by dataclass equality: operation
type, execution phase, dependency handles and immutable operation configuration.
No product-level CSE fields, equality keys or memoized `ProductOutputs` are
needed. Every trade constructs its graph independently; structurally identical
operations automatically receive the same handle. Trade output records remain
separate, even when all their handles match.

Contract inputs are represented by `ConstantNode` (exact immutable tensor
literal) or `ParameterNode` (identity of an independently bound tensor).
Equal constant values share; distinct differentiable tensors never merge
merely because their numerical values happen to agree. Non-differentiable
contract inputs are snapshotted at compilation. The phase and all input
handles are part of the node identity, including distinct PRE and MAIN paths.

Products construct payoff, discount, state transition, underlying valuation
and analytical operations with explicit dependencies. For example, a European
call constructs a vanilla payoff with the spot and strike handles plus call/put
and smoothing configuration. Equity underlyings return their spot request
directly; bonds and swaps construct value operations from payment terms and
discount requests. Analytical formulas likewise reference explicit contract
inputs and the model's asset ID. The resulting payoff and cashflow handles
propagate through regression targets, fits and continuation nodes automatically.

Bermudan and FlexiCall exercise decisions share an explicit discrete-exercise
operation. Storage uses a frozen one-step configuration (volume windows, rate
curves, period, costs and terminal condition) and an explicit continuation grid.
Brownian-bridge operations consume a run-local random stream and are deliberately
not interned, even for identical dependencies. Custom products and custom
underlyings may retain the legacy bound-node compatibility path; a custom
product that opts into graph execution and changes a formula should supply
the matching graph construction method.

Netting sums identical primitive handles with their position multiplicity
within each netting set, before nonlinear risk metrics and collateral. This
is a separate graph aggregation optimization; it prevents large chains of
repeated additions.

The old PRE float32 cashflow accumulation is preserved. Sharing adjoints and
grouping the final sum can cause minor floating-point rounding; frozen reference
tolerances are unchanged.

`SimulationController(enable_graph_cse=False)` disables node interning and
multiplicity grouping for A/B evaluation. The previous `enable_product_cse`
name remains a compatibility alias. Request planning still interns identical
atomic request identities, and local input bindings remain consistent.
The CVA benchmark supports:

```bash
python tests/exposure_tests/cva_perfprmance_large_netting_set.py
python tests/exposure_tests/cva_perfprmance_large_netting_set.py --no-graph-cse
python tests/exposure_tests/cva_perfprmance_large_netting_set.py --execution-mode legacy
```

The benchmark counts unique product outputs by their actual handles, not by
contract-level equivalence labels. Total time includes independent construction
of every product graph, so the removal of the product cache can increase
compilation time even when the execution schedule is equally compact.
The unoptimized full portfolio can require considerable memory because values
are retained for the entire execution.

## Numerical compatibility and scope

The frozen MCE-001 references are evaluated through both architectures on the
same recorded raw random draws. Existing illustration scripts are untouched.
The old PRE cashflow accumulation precision is deliberately retained; changing
it changes the reference estimator. Other historical cashflow conventions
(including monitoring-grid payment numeraires and swap leg request-index
mapping) are preserved for numerical parity rather than corrected as part of
the architecture migration.

The currently registered analytical formulas are European Black–Scholes PV
and conditional exposure, and single-asset Black–Scholes binary PV. A
ModelConfig formula is enabled only when the asset, discount and numeraire
roles resolve to the same submodel. Existing standalone Heston Fourier,
Vasicek bond-option and continuous-barrier formulas have not been registered
as general analytical graph strategies; Heston remains available numerically.
In particular, conditional Heston valuation needs the variance state and
the existing SciPy Heston reference does not support PyTorch AAD.

No regression batching, time vectorization, ValueStore lifetime management or
global plan cache is included; those are subsequent work. The controller compiles a fresh
program per run to avoid stale product configuration. The underlying
`compile_program` and `GraphBindings.new_context` APIs allow explicit reuse
of a program with its matching original contract configuration. CSE is
deliberately conservative for custom compatibility callbacks and stochastic events.

## Verify

```bash
PYTHONPATH=src python -m pytest -q tests/pytests
PYTHONPATH=src python -m pytest -q tests/pytests/reference -m reference
```
