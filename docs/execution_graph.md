# Graph-only valuation architecture

`SimulationController` always constructs and executes a valuation DAG. There is
no alternate controller, mutable request handle, request plan or composite
request registry. All built-in trade products implement native graph operations.
Equity implements the underlying-value interface rather than a standalone trade.

## Controller API

```python
from common.enums import SimulationScheme, ValuationMode
from controller.controller import SimulationController

controller = SimulationController(
    netting_sets=netting_sets,
    model=model,
    risk_metrics=risk_metrics,
    num_paths_mainsim=20_000,
    num_paths_presim=10_000,
    num_steps=4,
    simulation_scheme=SimulationScheme.ANALYTICAL,
    valuation_mode=ValuationMode.ANALYTICAL_IF_AVAILABLE,
    differentiate=True,
)
results = controller.run_simulation()
```

| Valuation mode | Behavior |
|---|---|
| `MONTE_CARLO` (default) | Numerical PV and LSM continuation. Explicit product features such as control variates remain in place. |
| `ANALYTICAL_IF_AVAILABLE` | Supported analytical PV and conditional exposure formulas; Monte Carlo where unavailable. Exposure distributions still require simulated paths. |
| `ANALYTICAL_ONLY` | Require analytical PV with no model path requests. Reject exposure metrics and unsupported product/model combinations. |

Valuation mode is independent of path simulation scheme (exact, Euler, QE).
The optional `exposure_valuation_mode` explicitly overrides the conditional
exposure method while leaving PV controlled by `valuation_mode`. For example,
`valuation_mode=MONTE_CARLO, exposure_valuation_mode=ANALYTICAL_IF_AVAILABLE`
selects numerical PV and conditional analytical exposures where supported.
Without an override, exposure valuation follows the controller mode.

### Migration from the previous API

- Remove `execution_mode`, `ExecutionMode`, `uses_graph`, and `graph_supported`.
- Move metric-level `evaluation_type` to controller-level `valuation_mode`.
  Metric classes still inherit `Metric` and reduce the requested quantities.
- Use `enable_graph_cse` instead of `enable_product_cse`.
- Build custom product and underlying graphs explicitly. New subclasses of a
  graph-native product can inherit its graph methods. If they change financial
  behavior, they must override the corresponding graph construction method.
  There is no callback fallback to the old cashflow or request routines.
- Model implementations receive the immutable `ModelRequestNode` directly in
  `resolve_request`. Its enum is `common.enums.ModelRequestType`.

## Layers

1. `execution.plan.ExecutionPlan`: immutable simulation, reporting and collateral
   date mappings, and backward LSM steps for each trade.
2. `ModelRequestBuilder` maps observation dates to model request nodes.
   `GraphInputBuilder` binds constants, parameters and random streams.
   Both use the same `GraphBuilder` as the product and metric builders.
3. `graph.product_graph.ProductGraphBuilder`: constructs backward regression and
   chronological state/cashflow operations. `Product.build_event_graph`,
   `build_payoff_graph`, `build_underlying_graph`, `build_analytical_graph`, and
   `build_state_lookup_graph` expose product-specific construction.
4. `graph.metric_graph.MetricGraphBuilder`: sums signed pathwise trade outputs,
   applies collateral and builds one sample handle per netting set and metric.
   Each `Metric.build_graph` declares its own dependencies, including the
   survival probabilities needed for CVA.
5. `graph.core.NodeRegistry` and `GraphCompiler`: structural deduplication,
   dependency validation, pruning of unreachable operations from the schedule,
   topological and phase ordering.
6. `GraphProgram`: compiled graph plus trade, netting and metric output handles.
   `GraphBindings`: snapshotted metric/netting templates, differentiable tensor
   bindings and random stream templates. No composite requests or request plan.
7. `execution.context.RunContext`: fresh model cache, values and lazily generated
   paths for one invocation. `GraphExecutor` evaluates the schedule. The
   controller calls each metric's `evaluate` method and computes requested AAD
   derivatives from the resulting estimates.

## Metric samples and statistical evaluation

`GraphProgram.metric_outputs[netting_index][metric_index]` holds a single
`NodeHandle`. After graph execution the controller retrieves its samples from
the run's value store and calls `metric.evaluate(samples)` in the same PyTorch
autograd context. The return value is a pair of tensors containing the estimates
and corresponding errors. The public `SimulationResults` layout is unchanged.

| Metric | Graph output | Evaluation |
|---|---|---|
| PV | Discounted cashflows `(N, 1)` including any analytical contribution, or a scalar for a fully analytical book | Path mean and standard error, or the analytical value with zero error |
| CVA | Total discounted loss per path `(N, 1)` | Path mean and standard error |
| EPE, ENE, CE | Positive or negative exposure `(T, N, 1)`, first date only for CE | Path mean and standard error per date |
| EEPE | Same positive exposure samples as EPE | Historical mean and standard error across dates of the per-date EPE |
| PFE | Signed unsecured exposures `(T, N, 1)` | Nearest rank and the existing finite-difference error estimate per date |

The default `Metric.evaluate` uses the penultimate axis for paths and computes
the sample standard deviation divided by the square root of the path count.
Override it for estimators such as PFE. Pathwise operations such as multiplying
CVA exposures by path-specific default probabilities stay in the graph.

## Model quantities and underlying values

`ModelRequestNode` is a frozen leaf identified by its phase, observation-time
index, asset ID, request type, optional request ID and contractual dates. It
resolves the appropriate model via `ModelConfig` when applicable. It is not
translated from a separate request object.

For example, an equity underlying is simply:

```python
def build_underlying_graph(self, builder, phase, observation_date):
    return builder.spot(phase, self.get_asset_id(), observation_date)
```

Bond underlyings construct their observation-date-dependent payment schedules,
model discount quantities and coupon value operations. Swaps compose the two
leg graphs with a subtraction. No composite handle or binding is needed.

## Execution phases

```mermaid
flowchart TD
    Plan[Execution plan] --> Build[Product and metric graph builders]
    Build --> Registry[One node registry]
    Registry --> Compile[Compile and schedule]
    Compile --> Static[STATIC analytical PV]
    Compile --> PrePaths[PRE model quantities]
    PrePaths --> Fit[Backward LSM regression]
    Compile --> MainPaths[MAIN model quantities]
    Fit --> Transition[Forward state transitions]
    MainPaths --> Transition
    MainPaths --> Conditional[Analytical conditional values]
    Transition --> Paths[Discounted cashflows and exposure paths]
    Conditional --> Paths
    Paths --> Net[Netting and collateral]
    Static --> Metric[Metric samples or deterministic value]
    Net --> Metric
    Metric --> Evaluate[Metric.evaluate]
    Evaluate --> Result[SimulationResults + AAD]
```

## Structural common-subexpression elimination

The registry interns frozen nodes directly by dataclass equality: operation
type, phase, dependency handles and immutable operation configuration. Every
trade constructs its graph independently. Identical model quantities and
operations receive the same handle; no product-level cache or request-level
cache is needed. Trade output records retain their positions even if their
handles match. PRE and MAIN paths are always distinct.

`ConstantNode` snapshots exact non-differentiable tensor literals. A
`ParameterNode` represents an independently bound tensor, so separate tensors
with identical numerical values are not conflated for AAD. Repeated use of the
same tensor object binds to the same input. Brownian-bridge operations consume
run-local random streams and are deliberately not interned.

Netting groups identical handles by position multiplicity within each netting
set before nonlinear metrics and collateral. `enable_graph_cse=False` disables
registry interning (including model request nodes) and multiplicity grouping;
shared tensor identity is still preserved.

```bash
python tests/exposure_tests/cva_perfprmance_large_netting_set.py --valuation-mode monte_carlo
python tests/exposure_tests/cva_perfprmance_large_netting_set.py --valuation-mode analytical_if_available
python tests/exposure_tests/cva_perfprmance_large_netting_set.py --no-graph-cse
```

The full unoptimized book may require considerable memory because values are
retained throughout execution. Total runtime includes graph construction.

## Numerical scope

All frozen MCE-001 scenarios are checked against the graph-only engine with CSE
both enabled and disabled using the original recorded random draws, tolerances
and pathwise diagnostics. Historical scenario valuation choices are translated
into explicit controller modes in the benchmark runner, not in production.
The original NPZ and JSON baselines are not regenerated. Existing illustration
scripts are retained and updated to use graph execution and diagnostics.

The established PRE accumulation precision, monitoring-grid payment numeraires
for Asian/barrier products, and bond coupon conventions are preserved for
numerical parity; they are not claims of mathematical correctness. Swap leg
model inputs now use the actual leg observation dates rather than indexing the
combined timeline with leg-local indices, which matters for different tenors.

Analytical graph formulas currently cover European Black-Scholes PV and
conditional exposure and single-asset Black-Scholes binary PV. A ModelConfig
formula requires asset, discount and numeraire roles to resolve to the same
submodel. Existing standalone Heston Fourier, Vasicek bond-option and continuous
barrier reference formulas are not newly integrated into analytical valuation.
Heston remains available for numerical valuation. By default the compiler
groups independent regressions with the same basis for a shared solve.
Set `enable_regression_batching=False` for separate solves. There is no
ValueStore lifetime management or global compiled-program cache.
Each controller run compiles afresh; `compile_program` and
`GraphBindings.new_context` allow explicit reuse with matching configuration.

## Verify

```bash
PYTHONPATH=src python -m pytest -q tests/pytests
PYTHONPATH=src python -m pytest -q tests/pytests/reference -m reference
```
