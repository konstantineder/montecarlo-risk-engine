from context import *

from math import exp, pi, sqrt

import pytest
import torch

from common.enums import SimulationScheme
from controller.controller import SimulationController
from maths.maths import FuzzyLogicSmoothingType, compute_degree_of_truth, fuzzy_max
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from products.binary_option import BinaryOption
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.netting_set import NettingSet


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("eps", [0.5, 1.0, 2.0])
def test_gaussian_step_and_primitive_through_fourth_order(dtype, eps):
    edge = torch.tensor(eps, dtype=dtype)
    near = torch.nextafter(edge, torch.zeros_like(edge))
    x = torch.linspace(-1.5 * eps, 1.5 * eps, 301, dtype=dtype)
    x = torch.cat((x, torch.stack((-edge, -near, near, edge)))).requires_grad_()
    kind = FuzzyLogicSmoothingType.GAUSSIAN
    step = compute_degree_of_truth(x, eps, smoothing_type=kind)
    payoff = fuzzy_max(x, eps=eps, smoothing_type=kind)
    outside = x.abs() >= eps
    assert torch.all((step >= 0) & (step <= 1))
    assert torch.all(payoff >= 0)
    assert torch.equal(step[outside], (x[outside] > 0).to(dtype))
    assert torch.equal(payoff[outside], x[outside].relu())
    torch.testing.assert_close(payoff - fuzzy_max(-x, eps=eps, smoothing_type=kind), x)

    # Compare M', ..., M'''' with H, ..., H''' including both band edges.
    for order in range(1, 5):
        payoff = torch.autograd.grad(payoff.sum(), x, create_graph=True)[0]
        assert torch.isfinite(payoff).all()
        torch.testing.assert_close(payoff, step, atol=1e-9, rtol=1e-6)
        if order >= 2:
            assert torch.count_nonzero(payoff[outside]) == 0
        if order < 4:
            step = torch.autograd.grad(step.sum(), x, create_graph=True)[0]


def test_gaussian_payoff_at_strike():
    x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    pv = fuzzy_max(x, eps=1.0, smoothing_type=FuzzyLogicSmoothingType.GAUSSIAN)
    delta = torch.autograd.grad(pv, x, create_graph=True)[0]
    gamma = torch.autograd.grad(delta, x)[0]
    assert pv.item() == pytest.approx(exp(2) * torch.special.ndtr(x - 2).item())
    assert delta.item() == pytest.approx(0.5)
    assert gamma.item() == pytest.approx(sqrt(2 / pi))


@pytest.mark.parametrize("digital", [False, True])
@pytest.mark.parametrize("kind", [OptionType.CALL, OptionType.PUT])
def test_gaussian_hessian_against_black_scholes(digital, kind, monkeypatch):
    model = BlackScholesModel(0., 100., 0.05, 0.2 if digital else 0.3)
    product = (BinaryOption(2., 100., 10., kind) if digital
               else EuropeanOption(Equity("id"), 2., 100., kind))
    product.smoothing_type = FuzzyLogicSmoothingType.GAUSSIAN
    controller = SimulationController(
        netting_sets=[NettingSet(name="option", products=[product])],
        model=model,
        risk_metrics=RiskMetrics(metrics=[PVMetric()]),
        num_paths_mainsim=65_536,
        num_paths_presim=0,
        num_steps=1,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        differentiate=True,
    )
    controller.compute_higher_derivatives()

    # Equal-probability midpoints isolate smoothing bias from the high
    # sampling variance of digital gamma. Leave the GBM dynamics on tape.
    def stratified_normals(n, d, *, dtype, device):
        u = (torch.arange(n, dtype=dtype, device=device) + 0.5) / n
        return torch.special.ndtri(u).reshape(n, d)

    monkeypatch.setattr(torch, "randn", stratified_normals)
    results = controller.run_simulation()
    price = product.compute_pv_analytically(model)
    params = model.get_model_params()
    names = model.get_model_param_names()
    gradient = torch.autograd.grad(price, params, create_graph=True)
    first = results.get_derivatives("option", "pv", evaluation_idx=0)
    second = results.get_second_derivatives("option", "pv", evaluation_idx=0)
    assert results.get_results("option", "pv", evaluation_idx=0) == pytest.approx(price.item(), rel=0.001)
    for name, grad in zip(names, gradient):
        assert float(first[name]) == pytest.approx(grad.item(), rel=0.001)
        row = torch.autograd.grad(grad, params, retain_graph=True)
        for col, expected in zip(names, row):
            assert float(second[name][col]) == pytest.approx(expected.item(), rel=0.01)
