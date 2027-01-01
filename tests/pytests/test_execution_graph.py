"""Structural and behavioral checks beyond the frozen numerical benchmarks."""
from context import *

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest
import torch

from common.enums import SimulationScheme
from controller.controller import SimulationController
from engine.engine import MonteCarloEngine
from graph.core import GraphCompiler, GraphExecutor, Node, NodeHandle, NodeRegistry, Phase
from graph.nodes import PathAverageNode, RegressionNode, StateTransitionNode, DiscreteExerciseNode
from graph.program import compile_program
from graph.requests import AtomicRequestKey, ModelRequestNode, RequestNamespace, RequestPlanner
from graph.valuation import AnalyticalValueNode, ExecutionMode, ValuationMode
from metrics.epe_metric import EPEMetric
from metrics.metric import Metric
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from models.heston import HestonModel
from models.model_config import ModelConfig
from products.asian_option import AsianOption
from products.bermudan_option import BermudanOption
from products.binary_option import BinaryOption
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.netting_set import NettingSet
from request_interface.request_types import AtomicRequest, AtomicRequestType


def european(asset=None, strike=100.0):
    return EuropeanOption(Equity(asset), 1.0, strike, OptionType.CALL, asset_id=asset)


def bs(asset=None, spot=100.0):
    return BlackScholesModel(0., spot, .03, .2, asset_id=asset)


def controller(products, *, model=None, metrics=None, dates=None, mode=None, differentiate=False):
    return SimulationController(
        [NettingSet("portfolio", products)], model or bs(),
        RiskMetrics(metrics or [PVMetric()], dates),
        num_paths_mainsim=1024, num_paths_presim=1024, num_steps=2,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        execution_mode=ExecutionMode.GRAPH, valuation_mode=mode,
        differentiate=differentiate,
    )


@dataclass(frozen=True)
class Constant(Node):
    value: int = 0

    def evaluate(self, inputs, context):
        return self.value


def test_registry_cse_is_phase_sensitive_and_compiler_prunes():
    registry = NodeRegistry()
    node = Constant(Phase.PRE, value=2)
    a = registry.register(node)
    assert registry.register(node) == a
    main = registry.register(Constant(Phase.MAIN, value=2))
    unused = registry.register(Constant(Phase.MAIN, value=3))
    graph = GraphCompiler.compile(registry.nodes, [main, a])
    assert graph.schedule == (a, main)
    assert unused not in graph.schedule


def test_compiler_rejects_cycles_unknown_handles_and_phase_inversions():
    with pytest.raises(ValueError, match="Cycle"):
        GraphCompiler.compile([Constant(Phase.MAIN, (NodeHandle(0),))], [NodeHandle(0)])
    with pytest.raises(ValueError, match="Unknown"):
        GraphCompiler.compile([Constant(Phase.MAIN, (NodeHandle(9),))], [NodeHandle(0)])
    with pytest.raises(ValueError, match="later"):
        GraphCompiler.compile(
            [Constant(Phase.PRE, (NodeHandle(1),)), Constant(Phase.MAIN)],
            [NodeHandle(0)],
        )


def test_request_keys_include_asset_time_type_and_id():
    planner = RequestPlanner((0., 1.))
    request = AtomicRequest(AtomicRequestType.SPOT)
    handle = planner.register_atomic(0., "x", request)
    assert handle.namespace == RequestNamespace.ATOMIC
    assert planner.register_atomic(0., "x", AtomicRequest(AtomicRequestType.SPOT)) == handle
    assert planner.register_atomic(1., "x", AtomicRequest(AtomicRequestType.SPOT)) != handle
    assert planner.register_atomic(0., "y", AtomicRequest(AtomicRequestType.SPOT)) != handle
    assert planner.register_atomic(0., "x", AtomicRequest(AtomicRequestType.SPOT, id=1)) != handle
    assert planner.register_atomic(0., "x", AtomicRequest(AtomicRequestType.NUMERAIRE)) != handle


def test_identical_trades_share_requests_but_count_twice():
    first, second = european(), european()
    one = controller([first]).run_simulation()
    sc = controller([first, second])
    program, _ = compile_program(sc)
    requests = [node for node in program.graph.nodes if isinstance(node, ModelRequestNode)]
    assert len(requests) == 2  # one spot and one numeraire
    assert len(program.requests.composite) == 2  # separate bindings; shared graph operations
    result = sc.run_simulation()
    np.testing.assert_allclose(result.get_results("portfolio", "pv"), 2 * one.get_results("portfolio", "pv"))
    np.testing.assert_allclose(result.get_mc_error("portfolio", "pv"), 2 * one.get_mc_error("portfolio", "pv"))
    assert first.numeraire_requests[0].handle is None
    assert first.underlying_requests[0].get_handle() is None
    assert first.regression_coeffs is None


def test_analytical_only_avoids_path_generation_and_supports_model_config():
    trade = european("equity")
    model = ModelConfig([bs("equity"), bs("other", spot=80.)])
    sc = controller([trade], model=model, mode=ValuationMode.ANALYTICAL_ONLY, differentiate=True)
    with patch.object(MonteCarloEngine, "generate_paths", side_effect=AssertionError("unexpected simulation")):
        result = sc.run_simulation()
    expected = trade.compute_pv_analytically(model.models[0]).item()
    np.testing.assert_allclose(result.get_results("portfolio", "pv"), [expected])
    np.testing.assert_array_equal(result.get_mc_error("portfolio", "pv"), [0.])
    assert result.get_derivatives("portfolio", "pv", evaluation_idx=0)["other.spot"] is None


def test_analytical_only_rejects_missing_formula_and_pathwise_metrics():
    trade = european()
    heston = HestonModel(0., 100., .03, .2, -.5, 1., .04, .04)
    with pytest.raises(ValueError, match="No analytical PV"):
        controller([trade], model=heston, mode=ValuationMode.ANALYTICAL_ONLY).run_simulation()
    with pytest.raises(ValueError, match="pathwise exposure"):
        controller([trade], metrics=[EPEMetric()], dates=[0., .5],
                   mode=ValuationMode.ANALYTICAL_ONLY).run_simulation()


def test_monte_carlo_policy_overrides_analytic_metric_and_exposure_shortcut():
    trade = european()
    sc = controller(
        [trade], metrics=[PVMetric(Metric.EvaluationType.ANALYTICAL), EPEMetric()],
        dates=[0., .5, 1.], mode=ValuationMode.MONTE_CARLO,
    )
    program, _ = compile_program(sc)
    assert sc.requires_regression
    assert any(isinstance(node, RegressionNode) for node in program.graph.nodes)
    assert not any(isinstance(node, AnalyticalValueNode) for node in program.graph.nodes)
    assert sc.run_simulation().get_mc_error("portfolio", "pv")[0] > 0.


def test_mixed_analytical_and_mc_pv_uses_only_mc_variance():
    trade = european()
    asian = AsianOption(0., 1., 100., 5, OptionType.CALL)
    mode = ValuationMode.ANALYTICAL_IF_AVAILABLE
    sc = controller([trade, asian], mode=mode)
    result = sc.run_simulation()
    # Standalone MC uses the same timeline as the combined book in this case.
    mc = controller([asian], mode=mode).run_simulation()
    expected = trade.compute_pv_analytically(sc.model).item() + mc.get_results("portfolio", "pv")[0]
    np.testing.assert_allclose(result.get_results("portfolio", "pv"), [expected])
    np.testing.assert_allclose(result.get_mc_error("portfolio", "pv"), mc.get_mc_error("portfolio", "pv"))


def test_asian_path_average_cse_is_independent_of_strike():
    trades = [AsianOption(0., 1., strike, 5, OptionType.CALL) for strike in (90., 110.)]
    program, _ = compile_program(controller(trades))
    assert sum(isinstance(node, PathAverageNode) for node in program.graph.nodes) == 1


def test_reusable_plan_and_run_contexts_have_no_shared_coefficients():
    trade = BermudanOption(Equity(), [0.25, 0.5, 1.], 100., OptionType.PUT)
    sc = controller([trade], metrics=[PVMetric(), EPEMetric()], dates=[0., .5, 1.], differentiate=True)
    program, bindings = compile_program(sc)
    first, second = bindings.new_context(sc), bindings.new_context(sc)
    GraphExecutor().execute(program.graph, first)
    GraphExecutor().execute(program.graph, second)
    handle = program.metric_outputs[0][0]
    torch.testing.assert_close(first.values.get(handle)[0][0], second.values.get(handle)[0][0])
    assert first.paths[Phase.PRE] is not second.paths[Phase.PRE]
    assert first.model._cholesky is not second.model._cholesky
    assert first.products[0].regression_coeffs is None
    assert second.products[0].regression_coeffs is None
    assert trade.regression_coeffs is None
    assert any((isinstance(node, StateTransitionNode) and node.has_coefficients) or (isinstance(node, DiscreteExerciseNode) and len(node.dependencies) == 6) for node in program.graph.nodes)
    original = sc.run_simulation()
    repeated = sc.run_simulation()
    np.testing.assert_allclose(original.get_results("portfolio", "pv"), repeated.get_results("portfolio", "pv"))
    assert not sc.model._cholesky


def test_auto_falls_back_for_custom_unregistered_product_subclass():
    class CustomEuropean(EuropeanOption):
        pass

    trade = CustomEuropean(Equity(), 1., 100., OptionType.CALL)
    kwargs = dict(
        netting_sets=[NettingSet("portfolio", [trade])], model=bs(),
        risk_metrics=RiskMetrics([PVMetric()]), num_paths_mainsim=256,
        num_paths_presim=256, num_steps=2, simulation_scheme=SimulationScheme.ANALYTICAL,
    )
    assert not SimulationController(**kwargs).uses_graph
    with pytest.raises(ValueError, match="does not support"):
        SimulationController(**kwargs, execution_mode=ExecutionMode.GRAPH)


def test_binary_analytic_capability_does_not_require_new_node_type():
    trade = BinaryOption(1., 100., 10., OptionType.CALL)
    sc = controller([trade], mode=ValuationMode.ANALYTICAL_ONLY)
    with patch.object(MonteCarloEngine, "generate_paths", side_effect=AssertionError("unexpected simulation")):
        result = sc.run_simulation()
    np.testing.assert_allclose(result.get_results("portfolio", "pv"), [trade.compute_pv_analytically(sc.model).item()])


def test_analytic_pv_graph_prunes_all_main_simulation_nodes():
    sc = controller([european()], mode=ValuationMode.ANALYTICAL_ONLY)
    program, _ = compile_program(sc)
    assert all(program.graph.nodes[handle.index].phase == Phase.STATIC for handle in program.graph.schedule)


def test_analytic_conditional_exposure_uses_main_paths_but_no_pre_paths():
    trade = european()
    sc = controller(
        [trade], metrics=[PVMetric(), EPEMetric()], dates=[0., .5, 1.],
        mode=ValuationMode.ANALYTICAL_IF_AVAILABLE,
    )
    assert not sc.requires_regression
    program, bindings = compile_program(sc)
    context = bindings.new_context(sc)
    GraphExecutor().execute(program.graph, context)
    assert set(context.paths) == {Phase.MAIN}
    pv = sc.run_simulation()
    assert pv.get_mc_error("portfolio", "pv")[0] == 0.
    assert pv.get_results("portfolio", "epe")[0] > 0.


def test_analytical_model_config_rejects_mismatched_numeraire():
    trade = european("equity")
    model = ModelConfig([bs("equity"), bs("other")], numeraire_model_idx=1)
    sc = controller([trade], model=model, mode=ValuationMode.ANALYTICAL_ONLY)
    with pytest.raises(ValueError, match="No analytical PV"):
        sc.run_simulation()
