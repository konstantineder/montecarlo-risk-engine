from context import *

import pytest
import torch

from common.enums import SimulationScheme
from controller.controller import SimulationController
from engine.engine import MonteCarloEngine
from fuzzy_interface import FuzzyConfig, FuzzyInterface, FuzzyMode, FuzzyOperation, FuzzyRequest
from maths.maths import FuzzyLogicSmoothingType, compute_degree_of_truth, fuzzy_max, fuzzy_min
from metrics.epe_metric import EPEMetric
from metrics.metric import Metric
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from products.binary_option import BinaryOption
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.netting_set import NettingSet


GAUSSIAN = FuzzyLogicSmoothingType.GAUSSIAN


def controller(
    products, *, config=FuzzyConfig(), pre=2048, main=4096, metrics=None,
    hessian=True, differentiate=False, model=None,
):
    simulation = SimulationController(
        netting_sets=[NettingSet(str(i), [p]) for i, p in enumerate(products)],
        model=model or BlackScholesModel(0., 100., 0.05, 0.3),
        risk_metrics=metrics or RiskMetrics([PVMetric()]),
        num_paths_mainsim=main,
        num_paths_presim=pre,
        num_steps=1,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        differentiate=differentiate or hessian,
        fuzzy_config=config,
    )
    if hessian:
        simulation.compute_higher_derivatives()
    return simulation


class CappedCall(EuropeanOption):
    def __init__(self):
        super().__init__(Equity(), 2., 100., OptionType.CALL)
        # Keep the cap's quantile away from the point mass at zero payoff.
        self.cap = 15.0
        self.fuzzy_requests[1] = FuzzyRequest(FuzzyOperation.MIN)

    def payoff(self, spots, model, *, fuzzy_interface):
        call = super().payoff(spots, model, fuzzy_interface=fuzzy_interface)
        return fuzzy_interface.min(call, self.cap, handle=self.fuzzy_requests[1].handle)


def record_paths(monkeypatch):
    paths = []
    generate = MonteCarloEngine.generate_paths

    def capture(engine):
        values = generate(engine)
        paths.append(values.detach()[:, -1, 0])
        return values

    monkeypatch.setattr(MonteCarloEngine, "generate_paths", capture)
    return paths


def test_local_distances_on_shared_paths_and_nested_cap(monkeypatch):
    paths = record_paths(monkeypatch)
    vanilla = EuropeanOption(Equity(), 2., 135., OptionType.CALL)
    capped = CappedCall()
    simulation = controller([vanilla, capped], config=FuzzyConfig(report_main_coverage=True))
    capped.smoothing_type = GAUSSIAN  # Resolve the current setting at registration.
    result = simulation.run_simulation()
    pre, main = paths
    a, b, cap = result.fuzzy_diagnostics
    assert [(n.product_id, n.key, n.handle) for n in (a, b, cap)] == [(0, 0, 0), (1, 0, 1), (1, 1, 2)]
    assert a.eps == torch.quantile((pre - 135).abs(), 0.2).item()
    assert b.eps == torch.quantile((pre - 100).abs(), 0.2).item()
    assert a.eps != b.eps
    pre_call = fuzzy_max(pre - 100, eps=b.eps, smoothing_type=GAUSSIAN)
    assert cap.eps == torch.quantile((pre_call - capped.cap).abs(), 0.2).item()
    assert cap.eps != torch.quantile(((pre - 100).relu() - capped.cap).abs(), 0.2).item()
    call = fuzzy_max(main - 100, eps=b.eps, smoothing_type=GAUSSIAN)
    assert cap.main_coverage == ((call - capped.cap).abs() <= cap.width).double().mean().item()
    expected = fuzzy_min(call, capped.cap, eps=cap.eps, smoothing_type=GAUSSIAN)
    assert result.get_results(1, "pv", 0) == pytest.approx((expected * torch.exp(main.new_tensor(-0.1))).mean().item())
    assert all(req.handle is None for p in (vanilla, capped) for req in p.fuzzy_requests.values())

    vanilla.strike.fill_(110.)
    rerun = controller([capped, vanilla]).run_simulation()
    assert rerun.fuzzy_diagnostics[2].eps == torch.quantile((pre - 110).abs(), 0.2).item()
    assert a.eps != rerun.fuzzy_diagnostics[2].eps
    repeated = simulation.run_simulation()
    assert repeated.fuzzy_diagnostics[0].product_id == 0
    assert repeated.fuzzy_diagnostics[0].eps == rerun.fuzzy_diagnostics[2].eps


@pytest.mark.parametrize("differentiate", [False, True])
def test_config_calibrates_only_indicators_without_hessian(monkeypatch, differentiate):
    paths = record_paths(monkeypatch)
    binary = BinaryOption(2., 100., 10., OptionType.CALL)
    vanilla = EuropeanOption(Equity(), 2., 100., OptionType.CALL)
    config = FuzzyConfig(quantile=0.8, report_main_coverage=True)
    result = controller(
        [binary, vanilla], config=config, hessian=False, differentiate=differentiate,
    ).run_simulation()

    pre, main = paths
    indicator, maximum = result.fuzzy_diagnostics
    width = torch.quantile((pre - 100).abs(), config.quantile).item()
    assert indicator.mode is FuzzyMode.QUANTILE
    assert indicator.eps == width
    assert indicator.num_active_paths == len(pre)
    inside = (main - 100).abs() <= width
    assert indicator.main_coverage == inside.double().mean().item()
    assert maximum.mode is FuzzyMode.HARD and maximum.eps is None

    discount = torch.exp(main.new_tensor(-0.1))
    expected = 10 * discount * compute_degree_of_truth(main - 100, eps=width).mean()
    assert result.get_results(0, "pv", 0) == pytest.approx(expected.item())
    assert result.get_results(1, "pv", 0) == pytest.approx((discount * (main - 100).relu().mean()).item())
    if differentiate:
        delta = 10 * discount * (inside * main / 100).mean() / (2 * width)
        actual = result.get_derivatives(0, "pv", evaluation_idx=0)
        assert float(actual["spot"]) == pytest.approx(delta.item())
        assert not result.second_derivatives


def test_first_order_calibration_requires_pre_paths_only_for_adaptive_nodes():
    binary = BinaryOption(2., 100., 10., OptionType.CALL)
    vanilla = EuropeanOption(Equity(), 2., 100., OptionType.CALL)
    with pytest.raises(ValueError, match="num_paths_presim"):
        controller([binary], pre=0, hessian=False, differentiate=True).run_simulation()

    binary.fuzzy_requests[0].fixed_parameter = 0.75
    result = controller([binary, vanilla], pre=0, hessian=False, differentiate=True).run_simulation()
    assert [node.eps for node in result.fuzzy_diagnostics] == [0.75, None]


@pytest.mark.parametrize("digital", [False, True])
def test_frozen_aad_matches_direct_payoff_on_same_paths(digital):
    product = (BinaryOption(2., 100., 10., OptionType.PUT) if digital else
               EuropeanOption(Equity(), 2., 100., OptionType.CALL))
    product.smoothing_type = GAUSSIAN
    model = BlackScholesModel(0., 100., 0.05, 0.3)
    # A previous price-only run must not leave the volatility factor detached for AAD.
    plain = controller([product], model=model, pre=0, hessian=False, config=None).run_simulation()
    assert plain.fuzzy_diagnostics[0].mode is (FuzzyMode.FIXED if digital else FuzzyMode.HARD)
    if digital:
        assert plain.fuzzy_diagnostics[0].smoothing_type is FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    simulation = controller([product], model=model)
    result = simulation.run_simulation()
    node, = result.fuzzy_diagnostics
    assert isinstance(node.eps, float) and node.main_coverage is None
    assert node.num_active_paths == simulation.num_paths_presim
    z = torch.randn(simulation.num_paths_mainsim, dtype=torch.float64, generator=torch.Generator().manual_seed(43))

    def reference(params):
        spot, sigma, rate = params
        terminal = spot * torch.exp(2 * rate - sigma**2 + sigma * 2**0.5 * z)
        if digital:
            weight = compute_degree_of_truth(terminal - 100, eps=node.eps, smoothing_type=GAUSSIAN)
            payoff = 10 * (1 - weight)
        else:
            payoff = fuzzy_max(terminal - 100, eps=node.eps, smoothing_type=GAUSSIAN)
        return payoff.mean() * torch.exp(-2 * rate)

    params = torch.tensor([100., 0.3, 0.05], dtype=torch.float64, requires_grad=True)
    pv = reference(params)
    gradient, = torch.autograd.grad(pv, params)
    hessian = torch.autograd.functional.hessian(reference, params)
    assert result.get_results(0, "pv", 0) == pytest.approx(pv.item())
    first = result.get_derivatives(0, "pv", evaluation_idx=0)
    second = result.get_second_derivatives(0, "pv", evaluation_idx=0)
    for i, row in enumerate(model.get_model_param_names()):
        assert float(first[row]) == pytest.approx(gradient[i].item(), abs=1e-10)
        for j, col in enumerate(model.get_model_param_names()):
            assert float(second[row][col]) == pytest.approx(hessian[i, j].item(), abs=1e-9)


def test_regression_and_calibration_share_a_single_pre_simulation(monkeypatch):
    paths = record_paths(monkeypatch)
    binary = BinaryOption(2., 100., 10., OptionType.CALL)
    binary.smoothing_type = GAUSSIAN
    vanilla = EuropeanOption(Equity(), 2., 110., OptionType.CALL)
    metrics = RiskMetrics([PVMetric(), EPEMetric()], exposure_timeline=[1.])
    results = controller([binary, vanilla], metrics=metrics).run_simulation()
    assert [len(p) for p in paths] == [2048, 4096]
    for node, strike in zip(results.fuzzy_diagnostics, [100., 110.]):
        assert node.eps == torch.quantile((paths[0] - strike).abs(), 0.2).item()


def test_fixed_and_analytic_valuations_skip_calibration(monkeypatch):
    paths = record_paths(monkeypatch)
    product = EuropeanOption(Equity(), 2., 100., OptionType.CALL)
    binary = BinaryOption(2., 100., 10., OptionType.PUT)
    analytic = RiskMetrics([PVMetric(Metric.EvaluationType.ANALYTICAL)])
    simulation = controller([product, binary], pre=0, metrics=analytic)
    results = simulation.run_simulation()
    assert results.fuzzy_diagnostics == ()
    assert results.get_results(1, "pv", 0) == pytest.approx(binary.compute_pv_analytically(simulation.model).item())
    assert results.get_mc_error(1, "pv", 0) == 0.
    product.fuzzy_requests[0].fixed_parameter = 0.7
    fixed = controller([product], pre=0).run_simulation()
    assert fixed.fuzzy_diagnostics[0].eps == 0.7
    assert [len(p) for p in paths] == [4096, 4096]


def test_failure_releases_only_this_runs_requests(monkeypatch):
    paths = record_paths(monkeypatch)
    a, b = CappedCall(), CappedCall()
    other = FuzzyInterface()
    other.collect_and_index_requests([b])
    with pytest.raises(ValueError, match="already bound"):
        controller([a, b]).run_simulation()
    assert [r.handle for r in a.fuzzy_requests.values()] == [None, None]
    assert [r.handle for r in b.fuzzy_requests.values()] == [0, 1]
    other.close()
    with pytest.raises(ValueError, match="num_paths_presim"):
        controller([a], pre=0).run_simulation()
    binary = BinaryOption(2., 100., 10., OptionType.CALL)
    with pytest.raises(ValueError, match="GAUSSIAN"):
        controller([binary]).run_simulation()
    assert not paths
    assert all(req.handle is None for req in a.fuzzy_requests.values())

    def fail_payoff(*args, **kwargs):
        raise RuntimeError("Pricing failed")

    monkeypatch.setattr(a, "payoff", fail_payoff)
    with pytest.raises(RuntimeError, match="Pricing failed"):
        controller([a], config=None).run_simulation()
    assert all(req.handle is None for req in a.fuzzy_requests.values())
