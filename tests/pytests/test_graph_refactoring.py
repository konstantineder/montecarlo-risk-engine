"""Contract tests for column shapes, composable operations and regression batching."""
from context import *

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from common.enums import SimulationScheme
from common.packages import FLOAT
from controller.controller import SimulationController
from graph.core import GraphBuilder, GraphExecutor, Phase, ValueStore
from graph.inputs import GraphInputBuilder
from graph.model_requests import ModelRequestBuilder, ModelRequestNode
from graph.nodes import ContinuationNode, MaximumNode, MeanNode, RegressionNode, WhereNode
from graph.program import compile_program
from maths.maths import FuzzyLogicSmoothingType, compute_degree_of_truth, fuzzy_max
from metrics.epe_metric import EPEMetric
from metrics.pfe_metric import PFEMetric
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.netting_set import NettingSet


@pytest.mark.parametrize("smoothing", list(FuzzyLogicSmoothingType))
@pytest.mark.parametrize("eps", [None, .5])
def test_maximum_matches_fuzzy_max_with_aad(smoothing, eps):
    x = torch.tensor([[-2.], [-.1], [0.], [.1], [2.]], dtype=FLOAT, requires_grad=True)
    y = torch.tensor(.2, dtype=FLOAT, requires_grad=True)
    node = MaximumNode(Phase.MAIN, eps=eps, smoothing_type=smoothing)
    actual = node.evaluate((x, y), None)
    reference = y + fuzzy_max(x - y, eps, smoothing)
    torch.testing.assert_close(actual, reference)
    for result, expected in zip(torch.autograd.grad(actual.sum(), (x, y)),
                                torch.autograd.grad(reference.sum(), (x, y))):
        torch.testing.assert_close(result, expected)


def test_hard_maximum_can_preserve_relu_derivative_at_zero():
    x = torch.tensor([[-1.], [0.], [1.]], requires_grad=True)
    zero = torch.tensor(0.)
    actual = MaximumNode(Phase.MAIN, prefer_right_on_tie=True).evaluate((x, zero), None)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(x.relu().sum(), x)[0])


@pytest.mark.parametrize("smoothing", list(FuzzyLogicSmoothingType))
def test_where_numeric_and_boolean_conditions(smoothing):
    score = torch.tensor([[-1.], [0.], [1.]], dtype=FLOAT, requires_grad=True)
    yes = torch.tensor(2., dtype=FLOAT)
    no = torch.tensor(-1., dtype=FLOAT)
    hard = WhereNode(Phase.MAIN)
    torch.testing.assert_close(hard.evaluate((score, yes, no), None),
                               hard.evaluate((score > 0, yes, no), None))
    smooth = WhereNode(Phase.MAIN, eps=.5, smoothing_type=smoothing)
    actual = smooth.evaluate((score, yes, no), None)
    weight = compute_degree_of_truth(score, .5, smoothing_type=smoothing)
    expected = weight * yes + (1 - weight) * no
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), score)[0],
                               torch.autograd.grad(expected.sum(), score)[0])
    with pytest.raises(ValueError, match="floating-point"):
        smooth.evaluate((score > 0, yes, no), None)


@pytest.mark.parametrize("n_paths", [1, 7])
def test_request_normalizes_deterministic_and_pathwise_values(n_paths):
    paths = torch.arange(n_paths, dtype=FLOAT).reshape(n_paths, 1, 1)
    model = SimpleNamespace(resolve_request=lambda req, asset, state: state[:, 0])
    context = SimpleNamespace(model=model, get_paths=lambda phase: paths)
    requests = ModelRequestBuilder(GraphBuilder(), [0.])
    spot = requests.builder.registry.nodes[requests.spot(Phase.MAIN, None, 0.).index]
    value = spot.evaluate((), context)
    assert value.shape == (n_paths, 1)
    torch.testing.assert_close(value[:, 0], paths[:, 0, 0])
    context.model.resolve_request = lambda req, asset, state: torch.tensor(2., dtype=FLOAT)
    torch.testing.assert_close(spot.evaluate((), context), torch.full((n_paths, 1), 2., dtype=FLOAT))


def test_independent_regressions_share_solve_but_dependent_fit_waits():
    builder = GraphBuilder()
    inputs = GraphInputBuilder(builder)
    x = torch.linspace(-1., 1., 32, dtype=FLOAT, requires_grad=True)
    basis = inputs.tensor(torch.stack((torch.ones_like(x), x, x.square()), dim=1))
    targets = [inputs.tensor(torch.stack(tuple((x + offset).sin() for offset in range(width)), dim=1))
               for width in (1, 2, 3)]
    fits = tuple(builder.register(RegressionNode(Phase.PRE, (basis, target))) for target in targets)
    continuation = builder.register(ContinuationNode(Phase.PRE, (basis, fits[0])))
    dependent = builder.register(RegressionNode(Phase.PRE, (basis, continuation)))
    roots = (*fits, dependent)

    def evaluate(batching: bool):
        graph = builder.compile(roots, batch_regressions=batching)
        context = SimpleNamespace(values=ValueStore(), parameters=tuple(inputs.parameters))
        with patch("torch.linalg.lstsq", wraps=torch.linalg.lstsq) as solve:
            values = GraphExecutor().execute(graph, context)
        gradient = torch.autograd.grad(sum(value.square().sum() for value in values), x, retain_graph=True)[0]
        return graph, values, gradient, solve.call_count

    _, reference, ref_grad, separate_calls = evaluate(False)
    graph, values, gradient, batched_calls = evaluate(True)
    assert separate_calls == 4
    assert batched_calls == 2
    assert any(set(group) == set(fits) for group in graph.execution_groups)
    assert (dependent,) in graph.execution_groups
    for actual, expected, width in zip(values, reference, (1, 2, 3, 1)):
        assert actual.shape == (width, 3)
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(gradient, ref_grad)


@pytest.mark.parametrize("batching", [False, True])
def test_graph_column_contract(batching):
    controller = SimulationController(
        [NettingSet("portfolio", [EuropeanOption(Equity(), 1., strike, OptionType.CALL)
                                  for strike in (90., 100., 110.)])],
        BlackScholesModel(0., 100., .03, .2),
        RiskMetrics([PVMetric(), EPEMetric()], [0., .5, 1.]),
        num_paths_mainsim=7, num_paths_presim=32, num_steps=2,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        enable_regression_batching=batching,
    )
    controller.capture_graph_diagnostics = True
    program, bindings = compile_program(controller)
    context = bindings.new_context(controller)
    with torch.no_grad():
        GraphExecutor().execute(program.graph, context)
    for handle in program.graph.schedule:
        node = program.graph.nodes[handle.index]
        if isinstance(node, ModelRequestNode):
            assert context.values.get(handle).shape == (context.path_count(node.phase), 1)
    for trade in program.trades:
        assert context.values.get(trade.cashflows).shape == (7, 1)
        assert context.values.get(trade.exposures).shape == (3, 7, 1)
        for event in trade.events:
            state, cashflow = context.values.get(event)
            assert state.shape == cashflow.shape == (7, 1)
    netting = program.netting[0]
    pv_handle, epe_handle = program.metric_outputs[0]
    assert pv_handle == netting.cashflows
    assert context.values.get(epe_handle).shape == (3, 7, 1)
    assert not any(isinstance(node, MeanNode) for node in program.graph.nodes)
    assert context.values.get(netting.cashflows).shape == (7, 1)
    assert context.values.get(netting.exposure_profiles).shape == (3, 7, 1)
    assert context.values.get(netting.unsecured_exposures).shape == (3, 7, 1)
    assert any(len(group) > 1 for group in program.graph.execution_groups) == batching


def test_metrics_share_positive_exposure_and_preserve_signed_nearest_rank():
    from graph.metric_graph import MetricGraphBuilder, NettingOutputs
    from metrics.ce_metric import CEMetric
    from metrics.eepe_metric import EEPEMetric
    from metrics.ene_metric import ENEMetric

    profile = torch.tensor([[[-5.], [-3.], [-1.], [1.]], [[-8.], [-4.], [2.], [6.]]], dtype=FLOAT)
    builder = GraphBuilder()
    inputs = GraphInputBuilder(builder)
    requests = ModelRequestBuilder(builder, [0., 1.])
    metrics = MetricGraphBuilder(None, builder, [], inputs, requests)
    handle = inputs.tensor(profile)
    netting = NettingOutputs(handle, handle, handle, handle, False)
    specifications = (EPEMetric(), ENEMetric(), CEMetric(), EEPEMetric(), PFEMetric(.5))
    outputs = [metric.build_graph(metrics, netting) for metric in specifications]
    assert outputs[0] == outputs[3]  # EPE and EEPE consume the same pathwise tensor.
    assert outputs[4] == handle
    graph = builder.compile(outputs)
    assert sum(isinstance(graph.nodes[h.index], MaximumNode) for h in graph.schedule) == 1
    context = SimpleNamespace(values=ValueStore(), parameters=())
    samples = GraphExecutor().execute(graph, context)
    positive = profile.relu()
    negative = profile.clamp(max=0.)
    torch.testing.assert_close(samples[0], positive)
    torch.testing.assert_close(samples[1], negative)
    torch.testing.assert_close(samples[2], positive[:1])
    torch.testing.assert_close(samples[4], profile)

    estimates = [metric.evaluate(sample) for metric, sample in zip(specifications, samples, strict=True)]
    epe = positive.mean(dim=1)
    torch.testing.assert_close(estimates[0], (epe, positive.std(dim=1) / 2))
    torch.testing.assert_close(estimates[1], (negative.mean(dim=1), negative.std(dim=1) / 2))
    torch.testing.assert_close(estimates[2], (epe[:1], positive[:1].std(dim=1) / 2))
    torch.testing.assert_close(estimates[3], (epe.mean(dim=0), epe.std(dim=0) / 2**.5))
    torch.testing.assert_close(estimates[4][0], torch.tensor([[-3.], [-4.]], dtype=FLOAT))
    torch.testing.assert_close(estimates[4][1], torch.tensor([[.125], [.05]], dtype=FLOAT))


@pytest.mark.parametrize("quantile", [.25, .5, 1.])
def test_pfe_zero_error_at_endpoints_and_flat_ranks(quantile):
    samples = torch.tensor([[[7.], [2.], [2.], [2.]]], dtype=FLOAT)
    value, error = PFEMetric(quantile).evaluate(samples)
    assert value.item() == (7. if quantile == 1. else 2.)
    assert error.item() == 0.


def test_controller_evaluates_metric_after_graph_in_autograd_context():
    class SquaredPV(PVMetric):
        def evaluate(self, samples: torch.Tensor, path_dim: int = -2) -> tuple[torch.Tensor, torch.Tensor]:
            assert samples.shape == (32, 1)
            assert torch.is_grad_enabled() and samples.requires_grad
            value, error = super().evaluate(samples, path_dim)
            return value.square(), error

    def run(metric: PVMetric):
        controller = SimulationController(
            [NettingSet("portfolio", [EuropeanOption(Equity(), 1., 100., OptionType.CALL)])],
            BlackScholesModel(0., 100., .03, .2), RiskMetrics([metric]),
            num_paths_mainsim=32, num_paths_presim=16, num_steps=2,
            simulation_scheme=SimulationScheme.ANALYTICAL, differentiate=True,
        )
        with torch.no_grad():
            return controller.run_simulation()

    base, squared = run(PVMetric()), run(SquaredPV())
    pv = base.get_results("portfolio", "pv", evaluation_idx=0)
    assert squared.get_results("portfolio", "pv", evaluation_idx=0) == pytest.approx(pv**2)
    assert squared.get_mc_error("portfolio", "pv", evaluation_idx=0) == pytest.approx(
        base.get_mc_error("portfolio", "pv", evaluation_idx=0)
    )
    gradients = base.get_derivatives("portfolio", "pv", evaluation_idx=0)
    squared_gradients = squared.get_derivatives("portfolio", "pv", evaluation_idx=0)
    for name, grad in gradients.items():
        assert squared_gradients[name] == pytest.approx(2 * pv * grad)
