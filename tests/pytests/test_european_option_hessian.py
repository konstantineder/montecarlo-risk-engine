from context import *

import pytest
import torch

from common.enums import SimulationScheme
from controller.controller import SimulationController
from maths.maths import compute_degree_of_truth, fuzzy_max
from products.netting_set import NettingSet
from metrics.metric import Metric
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType


PARAM_ORDER = ("spot", "volatility", "rate")
SECOND_DERIVATIVE_PAIRS = [
    ("spot", "spot"),
    ("spot", "volatility"),
    ("spot", "rate"),
    ("volatility", "volatility"),
    ("volatility", "rate"),
    ("rate", "rate"),
]


def analytical_hessian(
    spot: float,
    rate: float,
    sigma: float,
    maturity: float,
    strike: float,
    option_type: OptionType = OptionType.CALL,
):
    strike_tensor = torch.tensor(strike, dtype=torch.float64)
    maturity_tensor = torch.tensor(maturity, dtype=torch.float64)
    params = torch.tensor([spot, sigma, rate], dtype=torch.float64, requires_grad=True)

    def pv_fn(x: torch.Tensor) -> torch.Tensor:
        spot_x = x[0]
        sigma_x = x[1]
        rate_x = x[2]
        sqrt_t = torch.sqrt(maturity_tensor)
        d1 = (
            torch.log(spot_x / strike_tensor)
            + (rate_x + 0.5 * sigma_x ** 2) * maturity_tensor
        ) / (sigma_x * sqrt_t)
        d2 = d1 - sigma_x * sqrt_t
        norm = torch.distributions.Normal(
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(1.0, dtype=torch.float64),
        )
        discounted_strike = strike_tensor * torch.exp(-rate_x * maturity_tensor)
        if option_type == OptionType.PUT:
            return discounted_strike * norm.cdf(-d2) - spot_x * norm.cdf(-d1)
        return spot_x * norm.cdf(d1) - discounted_strike * norm.cdf(d2)

    hessian = torch.autograd.functional.hessian(pv_fn, params)
    return {
        row_name: {
            col_name: float(hessian[row_idx, col_idx])
            for col_idx, col_name in enumerate(PARAM_ORDER)
        }
        for row_idx, row_name in enumerate(PARAM_ORDER)
    }


def test_controller_analytical_pv_second_derivatives_match_formula():
    model = BlackScholesModel(0.0, 100.0, 0.05, 0.3)
    product = EuropeanOption(Equity("id"), 2.0, 100.0, OptionType.CALL)

    controller = SimulationController(
        netting_sets=[NettingSet(name=product.get_name(), products=[product])],
        model=model,
        risk_metrics=RiskMetrics(metrics=[PVMetric(evaluation_type=Metric.EvaluationType.ANALYTICAL)]),
        num_paths_mainsim=1,
        num_paths_presim=0,
        num_steps=1,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        differentiate=True,
    )
    controller.compute_higher_derivatives()

    results = controller.run_simulation()
    assert results.get_product_names() == ["EuropeanOption"]
    assert results.get_metric_names() == ["pv"]
    assert results.get_model_param_names() == ["spot", "volatility", "rate"]

    controller_hessian = results.get_second_derivatives(
        "EuropeanOption",
        "pv",
        evaluation_idx=0,
    )

    expected_hessian = analytical_hessian(100.0, 0.05, 0.3, 2.0, 100.0)

    for param_1, param_2 in SECOND_DERIVATIVE_PAIRS:
        expected = expected_hessian[param_1][param_2]
        actual = float(controller_hessian[param_1][param_2])
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-9)

    assert float(controller_hessian["spot"]["spot"]) == pytest.approx(
        float(product.compute_dDeltadSpot_analytically(model)),
        rel=1e-9,
        abs=1e-9,
    )
    assert float(controller_hessian["volatility"]["volatility"]) == pytest.approx(
        float(product.compute_dVegadSigma_analytically(model)),
        rel=1e-9,
        abs=1e-9,
    )


@pytest.mark.parametrize("spot, option_type", [
    (100.0, OptionType.CALL),
    (120.0, OptionType.CALL),
    (120.0, OptionType.PUT),
])
def test_numerical_pv_hessian_matches_formula(spot, option_type, monkeypatch):
    model = BlackScholesModel(0.0, spot, 0.05, 0.3)
    product = EuropeanOption(Equity("id"), 2.0, 100.0, option_type)
    controller = SimulationController(
        netting_sets=[NettingSet(name="option", products=[product])],
        model=model,
        risk_metrics=RiskMetrics(metrics=[PVMetric()]),
        num_paths_mainsim=1_000_000,
        num_paths_presim=0,
        num_steps=1,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        differentiate=True,
    )
    controller.compute_higher_derivatives()
    price = product.compute_pv_analytically(model)
    gradient = torch.autograd.grad(price, model.get_model_params())
    expected = analytical_hessian(spot, 0.05, 0.3, 2.0, 100.0, option_type)

    def reject_analytic_price(*args, **kwargs):
        pytest.fail("Numerical PV must use simulated paths")

    monkeypatch.setattr(product, "_compute_black_scholes_price", reject_analytic_price)
    results = controller.run_simulation()
    error = results.get_mc_error("option", "pv", evaluation_idx=0)
    assert error > 0
    assert results.get_results("option", "pv", evaluation_idx=0) == pytest.approx(
        price.item(), abs=5 * error
    )
    first = results.get_derivatives("option", "pv", evaluation_idx=0)
    for param, value in zip(PARAM_ORDER, gradient):
        assert float(first[param]) == pytest.approx(value.item(), rel=0.02)

    # Only paths inside the strike band contribute to the payoff curvature.
    # For the rate Hessian, the curvature term scales as (spot * maturity)^2
    # and can largely cancel the discounting terms.
    abs_tol = {
        ("spot", "volatility"): 0.005,
        ("volatility", "volatility"): 0.6,
        ("rate", "rate"): 0.025 * (spot * 2.0) ** 2 * expected["spot"]["spot"],
    }
    actual = results.get_second_derivatives("option", "pv", evaluation_idx=0)
    for i, j in SECOND_DERIVATIVE_PAIRS:
        assert float(actual[i][j]) == pytest.approx(
            expected[i][j], rel=0.025, abs=abs_tol.get((i, j), 0.0)
        )
        assert float(actual[i][j]) == pytest.approx(float(actual[j][i]), abs=1e-10)


def test_fuzzy_max_integrates_degree_of_truth():
    x = torch.tensor([-3., -2., -1., 0., 1., 2., 3.], dtype=torch.float64, requires_grad=True)
    payoff = fuzzy_max(x, eps=2.0)
    slope = torch.autograd.grad(payoff.sum(), x, create_graph=True)[0]
    curvature = torch.autograd.grad(slope.sum(), x)[0]

    torch.testing.assert_close(payoff, x.new_tensor([0., 0., 0.125, 0.5, 1.125, 2., 3.]))
    torch.testing.assert_close(slope, compute_degree_of_truth(x, eps=2.0))
    # At the two band edges the first derivative is continuous but the second is undefined.
    interior = x.abs() != 2
    torch.testing.assert_close(curvature[interior], x.new_tensor([0., 0.25, 0.25, 0.25, 0.]))


@pytest.mark.parametrize("eps", [0.0, -0.5, float("inf"), float("nan")])
def test_fuzzy_max_rejects_invalid_width(eps):
    with pytest.raises(ValueError, match="finite and positive"):
        fuzzy_max(torch.zeros(1), eps=eps)


def test_product_smoothing_applies_only_to_hessian_runs(monkeypatch):
    # With one Euler step, zero drift and zero noise, every path ends at K.
    model = BlackScholesModel(0.0, 100.0, 0.0, 0.3)
    monkeypatch.setattr(
        model, "generate_correlated_randn",
        lambda n, scheme, dt: model.get_spot().new_zeros((n, 1)),
    )
    product = EuropeanOption(Equity("id"), 1.0, 100.0, OptionType.CALL)

    def run(hessian):
        controller = SimulationController(
            netting_sets=[NettingSet(name="option", products=[product])],
            model=model,
            risk_metrics=RiskMetrics(metrics=[PVMetric()]),
            num_paths_mainsim=4,
            num_paths_presim=0,
            num_steps=1,
            simulation_scheme=SimulationScheme.EULER,
            differentiate=True,
        )
        if hessian:
            controller.compute_higher_derivatives()
        return controller.run_simulation()

    eps = product.smoothing_eps
    results = run(True)
    assert results.get_results("option", "pv", evaluation_idx=0) == pytest.approx(eps / 4)
    gamma = results.get_second_derivatives("option", "pv", "spot", "spot", evaluation_idx=0)
    assert float(gamma) == pytest.approx(1 / (2 * eps))

    # Reusing the product and model must not carry smoothing into first-order AAD.
    assert run(False).get_results("option", "pv", evaluation_idx=0) == 0.0
