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
    upper = fuzzy_max(x, eps=eps, smoothing_type=kind)
    lower = fuzzy_min(x, eps=eps, smoothing_type=kind)
    torch.testing.assert_close(upper + lower, x)
    assert (upper >= 0).all() and (lower <= 0).all()

    for payoff, expected in [(upper, step), (lower, 1 - step)]:
        slope = torch.autograd.grad(payoff.sum(), x, create_graph=True)[0]
        torch.testing.assert_close(slope, expected)
        curvature = torch.autograd.grad(slope.sum(), x)[0]
        assert torch.isfinite(curvature).all()


@pytest.mark.parametrize("kind", FuzzyLogicSmoothingType)
def test_fuzzy_extrema_broadcast_and_are_symmetric(kind):
    x = torch.tensor([[-2.], [1.], [3.]], dtype=torch.float64)
    y = torch.tensor([0.75, 1., 1.5], dtype=x.dtype)
    for fn in (fuzzy_max, fuzzy_min):
        actual = fn(x, y, eps=1., smoothing_type=kind)
        torch.testing.assert_close(actual, fn(y, x, eps=1., smoothing_type=kind))
        torch.testing.assert_close(actual, y + fn(x - y, eps=1., smoothing_type=kind))
        for scalar in (1., y.new_tensor(1.)):
            torch.testing.assert_close(fn(x, scalar, eps=1., smoothing_type=kind), actual[:, 1:2])
            torch.testing.assert_close(fn(scalar, x, eps=1., smoothing_type=kind), actual[:, 1:2])
    torch.testing.assert_close(fuzzy_max(x, y, 1., kind) + fuzzy_min(x, y, 1., kind), x + y)


@pytest.mark.parametrize("kind", FuzzyLogicSmoothingType)
def test_smoothing_promotes_unsigned_inputs_before_arithmetic(kind):
    x = torch.tensor([1, 4], dtype=torch.uint8)
    y = torch.tensor([2, 4], dtype=torch.uint8)
    for fn in (fuzzy_min, fuzzy_max):
        torch.testing.assert_close(fn(x, y, 1., kind), fn(x.float(), y.float(), 1., kind))


@pytest.mark.parametrize("kind", FuzzyLogicSmoothingType)
@pytest.mark.parametrize("fn", [fuzzy_max, fuzzy_min])
def test_fuzzy_extrema_gradients_and_mixed_derivatives(fn, kind):
    x = torch.tensor([-1., 1., 2., 2.4, 5.], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1., 1.2, 2., 2., 1.], dtype=x.dtype, requires_grad=True)
    step = compute_degree_of_truth(x - y, eps=1., smoothing_type=kind)
    result = fn(x, y, eps=1., smoothing_type=kind)
    dx, dy = torch.autograd.grad(result.sum(), (x, y), create_graph=True)
    expected_dx = step if fn is fuzzy_max else 1 - step
    torch.testing.assert_close(dx, expected_dx)
    torch.testing.assert_close(dy, 1 - expected_dx)
    dxx, dxy = torch.autograd.grad(dx.sum(), (x, y), retain_graph=True)
    dyx, dyy = torch.autograd.grad(dy.sum(), (x, y))
    curvature = torch.autograd.grad(expected_dx.sum(), x)[0]
    torch.testing.assert_close(dxx, curvature)
    torch.testing.assert_close(dyy, curvature)
    torch.testing.assert_close(dxy, -curvature)
    torch.testing.assert_close(dyx, -curvature)


def test_softplus_matches_sigmoid_scale_at_zero():
    x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    beta = 5.
    maximum = fuzzy_max(x, eps=beta, smoothing_type=FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH)
    slope = torch.autograd.grad(maximum, x, create_graph=True)[0]
    curvature = torch.autograd.grad(slope, x)[0]
    assert maximum.item() == pytest.approx(log(2) / beta)
    assert slope.item() == pytest.approx(0.5)
    assert curvature.item() == pytest.approx(beta / 4)


def test_softplus_preserves_sigmoid_derivatives_in_the_tail():
    beta = 500.
    x = torch.tensor([20., 21., 25., 30.], dtype=torch.float64).div(beta).requires_grad_()
    kind = FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH
    payoff = fuzzy_max(x, eps=beta, smoothing_type=kind)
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
    y = x.new_tensor([[0.5], [-0.5]])
    torch.testing.assert_close(fuzzy_max(x, y), torch.maximum(x, y))
    torch.testing.assert_close(fuzzy_min(x, y), torch.minimum(x, y))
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
            fn(torch.zeros(1), eps=eps, smoothing_type=kind)
