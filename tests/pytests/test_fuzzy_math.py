from context import *

from math import log

import pytest
import torch

from maths.maths import FuzzyLogicSmoothingType, compute_degree_of_truth, fuzzy_max, fuzzy_min


@pytest.mark.parametrize("kind", FuzzyLogicSmoothingType)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fuzzy_extrema_integrate_complementary_indicators(kind, dtype):
    x = torch.tensor([[-1000., -1., -0.3], [0., 0.6, 1000.]], dtype=dtype, requires_grad=True)
    eps = 2.5
    step = compute_degree_of_truth(x, eps, smoothing_type=kind)
    upper = fuzzy_max(x, eps, kind)
    lower = fuzzy_min(x, eps, kind)
    torch.testing.assert_close(upper + lower, x)
    assert (upper >= 0).all() and (lower <= 0).all()

    for payoff, expected in [(upper, step), (lower, 1 - step)]:
        slope = torch.autograd.grad(payoff.sum(), x, create_graph=True)[0]
        torch.testing.assert_close(slope, expected)
        curvature = torch.autograd.grad(slope.sum(), x)[0]
        assert torch.isfinite(curvature).all()


def test_softplus_matches_sigmoid_scale_at_zero():
    x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    beta = 5.
    maximum = fuzzy_max(x, beta, FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH)
    slope = torch.autograd.grad(maximum, x, create_graph=True)[0]
    curvature = torch.autograd.grad(slope, x)[0]
    assert maximum.item() == pytest.approx(log(2) / beta)
    assert slope.item() == pytest.approx(0.5)
    assert curvature.item() == pytest.approx(beta / 4)


def test_softplus_preserves_sigmoid_derivatives_in_the_tail():
    beta = 500.
    x = torch.tensor([20., 21., 25., 30.], dtype=torch.float64).div(beta).requires_grad_()
    kind = FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH
    payoff = fuzzy_max(x, beta, kind)
    step = compute_degree_of_truth(x, beta, smoothing_type=kind)
    for order in range(1, 5):
        payoff = torch.autograd.grad(payoff.sum(), x, create_graph=True)[0]
        torch.testing.assert_close(payoff, step, atol=1e-14, rtol=1e-10)
        if order < 4:
            step = torch.autograd.grad(step.sum(), x, create_graph=True)[0]


def test_hard_extrema_and_indicator():
    x = torch.tensor([-1., -0.01, 0., 0.01, 1.], dtype=torch.float64)
    torch.testing.assert_close(fuzzy_max(x), x.clamp_min(0))
    torch.testing.assert_close(fuzzy_min(x), x.clamp_max(0))
    hard = (x > 0).to(x.dtype)
    torch.testing.assert_close(compute_degree_of_truth(x, eps=None), hard)
    torch.testing.assert_close(compute_degree_of_truth(x), x.new_tensor([0., 0.4, 0.5, 0.6, 1.]))


@pytest.mark.parametrize("eps", [False, True])
def test_boolean_is_not_a_smoothing_width(eps):
    with pytest.raises(TypeError, match="eps"):
        compute_degree_of_truth(torch.zeros(1), eps=eps)


@pytest.mark.parametrize("kind", FuzzyLogicSmoothingType)
@pytest.mark.parametrize("eps", [0., -1., float("inf"), float("nan")])
def test_smoothing_parameter_must_be_finite_and_positive(kind, eps):
    for fn in (compute_degree_of_truth, fuzzy_max, fuzzy_min):
        with pytest.raises(ValueError, match="finite and positive"):
            fn(torch.zeros(1), eps, smoothing_type=kind)
