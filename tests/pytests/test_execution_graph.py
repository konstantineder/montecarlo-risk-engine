"""Structural and behavioral checks beyond the frozen numerical benchmarks."""
from context import *

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from common.enums import SimulationScheme
from controller.controller import SimulationController
from engine.engine import MonteCarloEngine
from graph.core import GraphBuilder, GraphCompiler, GraphExecutor, Node, NodeHandle, NodeRegistry, Phase
from graph.nodes import MeanNode, RegressionNode, DiscreteExerciseNode, ZeroNode
from graph.program import compile_program
from graph.model_requests import ModelRequestNode, ModelRequestBuilder
from graph.inputs import GraphInputBuilder
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from graph.product_graph import ProductGraphBuilder
from graph.valuation import AnalyticalValueNode, ValuationMode
from metrics.epe_metric import EPEMetric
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
from common.enums import ModelRequestType


def european(asset=None, strike=100.0):
    return EuropeanOption(Equity(asset), 1.0, strike, OptionType.CALL, asset_id=asset)


def bs(asset=None, spot=100.0):
    return BlackScholesModel(0., spot, .03, .2, asset_id=asset)


def controller(products, *, model=None, metrics=None, dates=None, mode=ValuationMode.MONTE_CARLO, differentiate=False):
    return SimulationController(
        [NettingSet("portfolio", products)], model or bs(),
        RiskMetrics(metrics or [PVMetric()], dates),
        num_paths_mainsim=1024, num_paths_presim=1024, num_steps=2,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        valuation_mode=mode,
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


def test_model_request_identity_includes_phase_asset_time_type_and_id():
    graph_builder = GraphBuilder()
    builder = ModelRequestBuilder(graph_builder, (0., 1.))
    handle = builder.spot(Phase.MAIN, "x", 0.)
    assert isinstance(handle, NodeHandle)
    assert builder.spot(Phase.MAIN, "x", 0.) == handle
    assert builder.spot(Phase.PRE, "x", 0.) != handle
    assert builder.spot(Phase.MAIN, "x", 1.) != handle
    assert builder.spot(Phase.MAIN, "y", 0.) != handle
    assert builder.model_request(Phase.MAIN, ModelRequestType.SPOT, "x", 0., request_id=1) != handle
    assert builder.numeraire(Phase.MAIN, 0.) != handle
    a = builder.model_request(Phase.MAIN, ModelRequestType.FORWARD_RATE, "x", 0., time1=0., time2=1.)
    b = builder.model_request(Phase.MAIN, ModelRequestType.FORWARD_RATE, "x", 0., time1=0., time2=2.)
    assert a != b
    no_cse = ModelRequestBuilder(GraphBuilder(deduplicate=False), (0.,))
    assert no_cse.spot(Phase.MAIN, "x", 0.) != no_cse.spot(Phase.MAIN, "x", 0.)


def test_identical_trades_share_requests_but_count_twice():
    first, second = european(), european()
    one = controller([first]).run_simulation()
    sc = controller([first, second])
    program, _ = compile_program(sc)
    requests = [node for node in program.graph.nodes if isinstance(node, ModelRequestNode)]
    assert len(requests) == 2  # one spot and one numeraire
    assert program.trades[0] == program.trades[1]
    result = sc.run_simulation()
    np.testing.assert_allclose(result.get_results("portfolio", "pv"), 2 * one.get_results("portfolio", "pv"))
    np.testing.assert_allclose(result.get_mc_error("portfolio", "pv"), 2 * one.get_mc_error("portfolio", "pv"))
    assert not hasattr(first, "numeraire_requests")
    assert not hasattr(first, "regression_coeffs")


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


def test_monte_carlo_policy_uses_regression_instead_of_analytical_nodes():
    trade = european()
    sc = controller(
        [trade], metrics=[PVMetric(), EPEMetric()],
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
    assert sum(isinstance(node, MeanNode) and node.dim == 1 for node in program.graph.nodes) == 1


def test_reusable_plan_and_run_contexts_have_no_shared_coefficients():
    trade = BermudanOption(Equity(), [0.25, 0.5, 1.], 100., OptionType.PUT)
    sc = controller([trade], metrics=[PVMetric(), EPEMetric()], dates=[0., .5, 1.], differentiate=True)
    program, bindings = compile_program(sc)
    first, second = bindings.new_context(sc), bindings.new_context(sc)
    GraphExecutor().execute(program.graph, first)
    GraphExecutor().execute(program.graph, second)
    handle = program.metric_outputs[0][0].value
    torch.testing.assert_close(first.values.get(handle), second.values.get(handle))
    assert first.paths[Phase.PRE] is not second.paths[Phase.PRE]
    assert first.model._cholesky is not second.model._cholesky
    assert not hasattr(trade, "regression_coeffs")
    assert any(isinstance(node, DiscreteExerciseNode) and len(node.dependencies) == 6 for node in program.graph.nodes)
    original = sc.run_simulation()
    repeated = sc.run_simulation()
    np.testing.assert_allclose(original.get_results("portfolio", "pv"), repeated.get_results("portfolio", "pv"))
    assert not sc.model._cholesky


def test_custom_product_subclass_uses_native_graph_without_opt_in():
    class CustomEuropean(EuropeanOption):
        pass

    trade = CustomEuropean(Equity(), 1., 100., OptionType.CALL)
    result = controller([trade]).run_simulation()
    expected = controller([european()]).run_simulation()
    np.testing.assert_allclose(result.get_results("portfolio", "pv"), expected.get_results("portfolio", "pv"))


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


def test_valuation_mode_switch_changes_both_pv_and_exposure_graphs():
    sc = controller([european()], metrics=[PVMetric(), EPEMetric()], dates=[0., .5, 1.])
    numerical, _ = compile_program(sc)
    assert sc.requires_regression
    assert any(isinstance(numerical.graph.nodes[h.index], RegressionNode) for h in numerical.graph.schedule)
    sc.valuation_mode = ValuationMode.ANALYTICAL_IF_AVAILABLE
    analytical, _ = compile_program(sc)
    assert not sc.requires_regression
    assert not any(isinstance(analytical.graph.nodes[h.index], RegressionNode) for h in analytical.graph.schedule)
    assert analytical.trades[0].analytical_pv is not None


def test_cva_model_inputs_are_direct_shared_nodes_at_reporting_dates():
    from metrics.cva_metric import CVAMetric
    graph_builder = GraphBuilder()
    dates = (0., .5, 1.)
    requests = ModelRequestBuilder(graph_builder, (0., .25, .5, 1.))
    builder = MetricGraphBuilder(
        SimpleNamespace(execution_plan=SimpleNamespace(reporting_dates=dates)),
        graph_builder, [], GraphInputBuilder(graph_builder), requests,
    )
    profile = graph_builder.register(ZeroNode(Phase.MAIN, shape=(len(dates), 1), path_axis=1))
    inputs = NettingOutputs(profile, profile, profile, profile, False)
    first = CVAMetric("credit", .4).build_graph(builder, inputs)
    second = CVAMetric("credit", .2).build_graph(builder, inputs)
    assert first != second
    nodes = [node for node in graph_builder.registry.nodes if isinstance(node, ModelRequestNode)]
    assert len(nodes) == 4
    survival, conditional = nodes[:2], nodes[2:]
    assert [node.time_index for node in survival] == [0, 2]
    assert [node.request_type for node in survival] == [ModelRequestType.SURVIVAL_PROBABILITY] * 2
    assert [(node.time1, node.time2) for node in conditional] == [(0., .5), (.5, 1.)]


def test_swap_leg_requests_use_actual_observation_dates_for_unequal_tenors():
    from models.vasicek import VasicekModel
    from products.swap import InterestRateSwap, IRSType
    swap = InterestRateSwap(0., 1., 1., .03, .5, .25, IRSType.PAYER, asset_id="rate")
    model = VasicekModel(0., .03, .04, 1.2, .02, asset_id="rate")
    sc = controller([swap], model=model)
    program, _ = compile_program(sc)
    libors = [program.graph.nodes[h.index] for h in program.graph.schedule
              if isinstance(program.graph.nodes[h.index], ModelRequestNode)
              and program.graph.nodes[h.index].request_type == ModelRequestType.LIBOR_RATE]
    assert len(libors) == 4
    for node in libors:
        assert sc.execution_plan.simulation_dates[node.time_index] == node.time2
    numeraire_dates = {sc.execution_plan.simulation_dates[node.time_index]
                       for node in program.graph.nodes if isinstance(node, ModelRequestNode)
                       and node.request_type == ModelRequestType.NUMERAIRE}
    assert numeraire_dates == {.25, .5, .75, 1.}


def test_bond_underlying_is_a_subgraph_and_observation_date_is_part_of_identity():
    from products.bond import Bond
    graph_builder = GraphBuilder()
    bond = Bond(0., 2., 1., .5, fixed_rate=.03, asset_id="rate")
    builder = ProductGraphBuilder(
        controller([bond]), [bond], graph_builder, GraphInputBuilder(graph_builder),
        ModelRequestBuilder(graph_builder, (0., .5)),
    )
    first = bond.build_underlying_graph(builder, Phase.MAIN, 0.)
    assert first == bond.build_underlying_graph(builder, Phase.MAIN, 0.)
    assert first != bond.build_underlying_graph(builder, Phase.MAIN, .5)
    requests = [node for node in graph_builder.registry.nodes if isinstance(node, ModelRequestNode)]
    assert {node.time_index for node in requests} == {0, 1}
    assert all(node.request_type == ModelRequestType.FORWARD_RATE for node in requests)
