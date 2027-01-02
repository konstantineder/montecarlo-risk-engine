"""Structural operation interning, input identity, and multiplicity checks."""
from context import *

from collections import Counter

import numpy as np
import pytest
import torch

from common.enums import SimulationScheme, ValuationMode
from controller.controller import SimulationController
from graph.core import GraphBuilder, GraphExecutor, Phase
from graph.inputs import ConstantNode, GraphInputBuilder, ParameterNode, RandomStreamNode
from graph.nodes import MultiplicityNode, MaximumNode, RegressionNode, BrownianBridgePayoffNode, SubtractNode
from graph.program import compile_program
from graph.structural_keys import constant_key
from metrics.epe_metric import EPEMetric
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from models.black_scholes_multi import BlackScholesMulti
from products.asian_option import AsianOption, AsianAveragingType
from products.barrier_option import BarrierOption, BarrierOptionType
from products.basket_option import BasketOption
from products.bermudan_option import BermudanOption
from products.binary_option import BinaryOption
from products.bond import Bond
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.flexicall import FlexiCall
from products.netting_set import NettingSet
from products.swap import InterestRateSwap, IRSType
from products.storage import Storage
from products.storage_helpers import StorageConfig


def european(strike=100., maturity=1., asset=None, option_type=OptionType.CALL):
    return EuropeanOption(Equity(asset), maturity, strike, option_type, asset_id=asset)


def controller(products=None, *, cse=True, exposures=False, differentiate=False,
               netting_sets=None, model=None, mode=ValuationMode.MONTE_CARLO):
    return SimulationController(
        netting_sets or [NettingSet("book", products)],
        model or BlackScholesModel(0., 100., .03, .2),
        RiskMetrics([PVMetric(), EPEMetric()] if exposures else [PVMetric()],
                    [0., .3, .7, 1., 1.2] if exposures else None),
        num_paths_mainsim=256,
        num_paths_presim=256,
        num_steps=2,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        valuation_mode=mode,
        enable_graph_cse=cse,
        differentiate=differentiate,
    )


def scheduled_counts(program):
    return Counter(type(program.graph.nodes[handle.index]) for handle in program.graph.schedule)


def assert_results_equal(first, second, *, metrics, netting="book"):
    for metric in metrics:
        np.testing.assert_allclose(first.get_results(netting, metric), second.get_results(netting, metric),
                                   rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(first.get_mc_error(netting, metric), second.get_mc_error(netting, metric),
                                   rtol=1e-8, atol=1e-8)


def compare_gradients(first, second, metric, *, rtol=1e-7, atol=1e-8):
    for date in range(len(first.get_results("book", metric))):
        left = first.get_derivatives("book", metric, evaluation_idx=date)
        right = second.get_derivatives("book", metric, evaluation_idx=date)
        for param in left:
            if right[param] is None:
                assert left[param] is None
            else:
                np.testing.assert_allclose(left[param], right[param], rtol=rtol, atol=atol)


def test_identical_trade_subgraphs_share_pre_regressions_and_main_values():
    def book():
        return [european() for _ in range(5)] + [european(strike=110.)]

    optimized = controller(book(), exposures=True, differentiate=True)
    reference = controller(book(), cse=False, exposures=True, differentiate=True)
    shared, _ = compile_program(optimized)
    separate, _ = compile_program(reference)
    assert shared.product_cse_hits == 4
    assert separate.product_cse_hits == 0
    assert len(shared.trades) == 6
    assert all(trade == shared.trades[0] for trade in shared.trades[:5])
    assert shared.trades[0] is not shared.trades[1]  # no product-output cache
    assert shared.trades[-1].exposures != shared.trades[0].exposures
    shared_counts = scheduled_counts(shared)
    separate_counts = scheduled_counts(separate)
    assert shared_counts[RegressionNode] < separate_counts[RegressionNode]
    assert shared_counts[MaximumNode] < separate_counts[MaximumNode]
    assert shared_counts[MultiplicityNode] > 0
    assert len(shared.graph.schedule) < len(separate.graph.schedule)

    actual = optimized.run_simulation()
    expected = reference.run_simulation()
    assert_results_equal(actual, expected, metrics=("pv", "epe"))
    compare_gradients(actual, expected, "pv")
    # PRE intentionally retains the historical float32 cashflow accumulation.
    # Shared adjoints are summed before that cast, instead of after independent
    # casts. Allow a few float32 rounding units; frozen reference tolerances are
    # unchanged.
    compare_gradients(actual, expected, "epe", rtol=2e-6, atol=2e-6)


def test_analytic_pv_shares_value_but_not_position_count_and_hessian():
    optimized = controller([european(), european()], mode=ValuationMode.ANALYTICAL_ONLY,
                           differentiate=True)
    reference = controller([european(), european()], mode=ValuationMode.ANALYTICAL_ONLY,
                           cse=False, differentiate=True)
    for sc in (optimized, reference):
        sc.compute_higher_derivatives()
    graph, _ = compile_program(optimized)
    assert graph.product_cse_hits == 1
    assert graph.trades[0].analytical_pv == graph.trades[1].analytical_pv
    assert all(graph.graph.nodes[h.index].phase == Phase.STATIC for h in graph.graph.schedule)
    actual, expected = optimized.run_simulation(), reference.run_simulation()
    assert_results_equal(actual, expected, metrics=("pv",))
    compare_gradients(actual, expected, "pv")
    left = actual.get_second_derivatives("book", "pv", evaluation_idx=0)
    right = expected.get_second_derivatives("book", "pv", evaluation_idx=0)
    for p1, row in left.items():
        for p2, value in row.items():
            np.testing.assert_allclose(value, right[p1][p2], rtol=1e-7, atol=1e-8)


def test_equal_leaf_tensor_values_do_not_merge_independent_contract_adjoints():
    first, second = european(), european()
    first.strike.requires_grad_()
    second.strike.requires_grad_()
    sc = controller([first, second], differentiate=True)
    program, bindings = compile_program(sc)
    assert program.product_cse_hits == 0
    assert program.trades[0].cashflows != program.trades[1].cashflows
    context = bindings.new_context(sc)
    GraphExecutor().execute(program.graph, context)
    samples = context.values.get(program.metric_outputs[0][0])
    value, _ = context.metrics[0].evaluate(samples)
    gradients = torch.autograd.grad(value, (first.strike, second.strike))
    assert gradients[0].abs().item() > 0.
    torch.testing.assert_close(*gradients)


def test_compiled_bindings_snapshot_non_differentiable_contract_values():
    first, second = european(), european()
    sc = controller([first, second])
    program, bindings = compile_program(sc)
    assert program.product_cse_hits == 1
    second.strike.fill_(110.)
    old_context = bindings.new_context(sc)
    assert old_context.netting_sets[0].products[1].strike.item() == 100.
    assert first.strike.item() == 100.
    fresh_program, _ = compile_program(sc)
    assert fresh_program.product_cse_hits == 0


def test_equivalence_includes_model_binding_type_maturity_and_strike():
    model = BlackScholesMulti(0., .03, ["a", "b"], [100., 110.], [.2, .3], np.eye(2))
    products = [
        european(asset="a"),
        european(asset="b"),
        european(asset="a", strike=90.),
        european(asset="a", maturity=.5),
        european(asset="a", option_type=OptionType.PUT),
        european(asset="a"),
    ]
    program, _ = compile_program(controller(products, model=model))
    assert program.product_cse_hits == 1
    assert len({trade.cashflows for trade in program.trades}) == 5
    assert program.trades[0] == program.trades[-1]


def test_generic_payoff_node_can_share_across_different_regression_bindings():
    # Both instruments pay on asset a, but use different regression factors.
    model = BlackScholesMulti(0., .03, ["a", "b"], [100., 110.], [.2, .3], np.eye(2))
    trades = [
        EuropeanOption(Equity("a"), 1., 100., OptionType.CALL, asset_id=asset)
        for asset in ("a", "b")
    ]
    program, _ = compile_program(controller(trades, model=model, exposures=True))
    assert program.product_cse_hits == 0
    assert program.trades[0].exposures != program.trades[1].exposures
    assert program.trades[0].cashflows == program.trades[1].cashflows


@pytest.mark.parametrize("factory", [
    lambda: BinaryOption(1., 100., 10., OptionType.CALL),
    lambda: AsianOption(0., 1., 100., 4, OptionType.CALL, AsianAveragingType.GEOMETRIC),
    lambda: BasketOption(1., ["a", "b"], [.4, .6], 100., OptionType.CALL),
    lambda: BarrierOption(0., 1., 100., 4, OptionType.CALL, 120., BarrierOptionType.UPANDOUT),
    lambda: BermudanOption(Equity(), [.25, .5, 1.], 100., OptionType.PUT),
    lambda: FlexiCall([european(maturity=.5), european(maturity=1.)], 1),
    lambda: Bond(0., 1., 10., .5, fixed_rate=.03),
    lambda: InterestRateSwap(0., 1., 100., .03, .5, .5, IRSType.PAYER),
])
def test_deterministic_operations_share_graph(factory):
    products = [factory(), factory()]
    program, _ = compile_program(controller(products))
    assert program.product_cse_hits == 1
    assert program.trades[0] == program.trades[1]


def test_stochastic_bridge_barriers_never_share_event_or_product():
    trades = [BarrierOption(0., 1., 100., 4, OptionType.CALL, 120., BarrierOptionType.UPANDOUT)
              for _ in range(2)]
    for trade in trades:
        trade.set_use_brownian_bridge()
    program, _ = compile_program(controller(trades))
    assert program.product_cse_hits == 0
    assert scheduled_counts(program)[BrownianBridgePayoffNode] == 2
    assert scheduled_counts(program)[RandomStreamNode] == 2
    assert program.trades[0].events != program.trades[1].events


def test_distinct_bond_underlyings_and_swap_directions_do_not_merge():
    options = [
        EuropeanOption(Bond(.5, 1., notional, .5, fixed_rate=.03), .5, 100., OptionType.CALL)
        for notional in (100., 200.)
    ]
    swaps = [InterestRateSwap(0., 1., 100., .03, .5, .5, direction)
             for direction in (IRSType.PAYER, IRSType.RECEIVER)]
    program, _ = compile_program(controller(options + swaps))
    assert program.product_cse_hits == 0
    assert len({trade.cashflows for trade in program.trades}) == 4


def test_stateful_contracts_share_only_when_rights_and_schedule_match():
    options = [
        FlexiCall([european(maturity=.25), european(maturity=.5), european(maturity=1.)], rights)
        for rights in (1, 2, 1)
    ]
    sc = controller(options, exposures=True)
    program, _ = compile_program(sc)
    assert program.product_cse_hits == 1
    assert program.trades[0] == program.trades[2]
    assert program.trades[0] != program.trades[1]


def test_cse_shares_across_netting_sets_but_multiplicity_is_local():
    sc = controller(netting_sets=[
        NettingSet("first", [european(), european()]),
        NettingSet("second", [european()]),
    ])
    program, _ = compile_program(sc)
    assert program.product_cse_hits == 2
    results = sc.run_simulation()
    for getter in (results.get_results, results.get_mc_error):
        np.testing.assert_allclose(getter("first", "pv"), 2 * getter("second", "pv"))


def test_constant_key_preserves_dtype_shape_and_signed_zero():
    assert constant_key(torch.tensor([1.], dtype=torch.float64)) != constant_key(torch.tensor([1.], dtype=torch.float32))
    assert constant_key(torch.tensor([1.])) != constant_key(torch.tensor([[1.]]))
    assert constant_key(torch.tensor([0.])) != constant_key(torch.tensor([-0.]))
    assert constant_key(torch.tensor([1.], requires_grad=True)) is None
    assert constant_key(torch.tensor([float("nan")])) is None


@pytest.mark.parametrize("factory", [
    lambda: BermudanOption(Equity(), [.25, .5, 1.], 100., OptionType.PUT),
    lambda: FlexiCall([european(maturity=.25), european(maturity=.5), european(maturity=1.)], 2),
])
def test_shared_lsm_exercise_policy_preserves_pathwise_results_and_aad(factory):
    sc = controller([factory(), factory()], exposures=True, differentiate=True)
    reference = controller([factory(), factory()], cse=False, exposures=True, differentiate=True)
    program, _ = compile_program(sc)
    assert program.product_cse_hits == 1
    actual, expected = sc.run_simulation(), reference.run_simulation()
    assert_results_equal(actual, expected, metrics=("pv", "epe"))
    compare_gradients(actual, expected, "pv")
    compare_gradients(actual, expected, "epe", rtol=2e-6, atol=2e-6)


def test_registry_recursively_interns_operations_using_only_handles():
    builder = GraphBuilder()
    inputs = GraphInputBuilder(builder)
    spot = inputs.tensor(torch.tensor([110.]))
    strike1 = inputs.tensor(torch.tensor([100.]))
    strike2 = inputs.tensor(torch.tensor([100.]))
    assert strike1 == strike2
    assert isinstance(builder.registry.nodes[strike1.index], ConstantNode)

    zero = inputs.tensor(torch.tensor(0.))
    call1 = builder.register(SubtractNode(Phase.MAIN, (spot, strike1)))
    call2 = builder.register(SubtractNode(Phase.MAIN, (spot, strike2)))
    first = builder.register(MaximumNode(Phase.MAIN, (call1, zero)))
    second = builder.register(MaximumNode(Phase.MAIN, (call2, zero)))
    assert first == second
    pre = builder.register(SubtractNode(Phase.PRE, (spot, strike2)))
    put = builder.register(SubtractNode(Phase.MAIN, (strike2, spot)))
    assert first != builder.register(MaximumNode(Phase.PRE, (pre, zero)))
    assert first != builder.register(MaximumNode(Phase.MAIN, (put, zero)))

    shared = torch.tensor([100.], requires_grad=True)
    param = inputs.tensor(shared)
    assert param == inputs.tensor(shared)
    assert param != inputs.tensor(torch.tensor([100.], requires_grad=True))
    assert param != strike1
    assert isinstance(builder.registry.nodes[param.index], ParameterNode)


def test_same_differentiable_tensor_is_a_single_graph_parameter():
    first, second = european(), european()
    first.strike.requires_grad_()
    second.strike = first.strike
    program, bindings = compile_program(controller([first, second], differentiate=True))
    assert scheduled_counts(program)[ParameterNode] == 1
    assert bindings.parameters[0] is first.strike
    assert program.trades[0] == program.trades[1]


def test_identical_bond_and_swap_underlying_valuations_share_without_composite_keys():
    def bond():
        return Bond(.5, 1.5, 100., .5, fixed_rate=.03)

    def swap():
        return InterestRateSwap(.5, 1.5, 100., .03, .5, .5, IRSType.PAYER)

    trades = [EuropeanOption(factory(), .5, 100., OptionType.CALL)
              for factory in (bond, bond, swap, swap)]
    program, _ = compile_program(controller(trades))
    assert program.trades[0] == program.trades[1]
    assert program.trades[2] == program.trades[3]
    assert program.trades[0] != program.trades[2]


def test_storage_shares_equal_event_configuration_but_not_different_costs():
    def storage(cost):
        config = StorageConfig()
        config.add_volume_constraint(0., 1., 0., 6.)
        config.add_injection_flexibility(0., 1., 0., 3.)
        config.add_withdrawal_flexibility(0., 1., 0., 3.)
        config.add_variable_injection_cost(0., cost)
        config.add_variable_withdrawal_cost(0., .1)
        return Storage("gas", 0., 1., 1., config, 4, .5)

    def book():
        return [storage(.1), storage(.1), storage(.2)]

    sc = controller(book(), exposures=True, differentiate=True)
    baseline = controller(book(), cse=False, exposures=True, differentiate=True)
    program, _ = compile_program(sc)
    assert program.trades[0] == program.trades[1]
    assert program.trades[0] != program.trades[2]
    actual, expected = sc.run_simulation(), baseline.run_simulation()
    assert_results_equal(actual, expected, metrics=("pv", "epe"))
    compare_gradients(actual, expected, "pv")
    compare_gradients(actual, expected, "epe", rtol=2e-6, atol=2e-6)


def test_stochastic_streams_are_fresh_on_each_run_context():
    trades = [BarrierOption(0., 1., 100., 4, OptionType.CALL, 120., BarrierOptionType.UPANDOUT)
              for _ in range(2)]
    for index, trade in enumerate(trades):
        trade.set_use_brownian_bridge()
        trade.rng = np.random.default_rng(index + 1)
    sc = controller(trades)
    program, bindings = compile_program(sc)
    first, second = bindings.new_context(sc), bindings.new_context(sc)
    assert first.random_streams[0] is not second.random_streams[0]
    GraphExecutor().execute(program.graph, first)
    GraphExecutor().execute(program.graph, second)
    for trade in program.trades:
        torch.testing.assert_close(first.values.get(trade.cashflows), second.values.get(trade.cashflows))
    assert not torch.equal(first.values.get(program.trades[0].cashflows),
                           first.values.get(program.trades[1].cashflows))
