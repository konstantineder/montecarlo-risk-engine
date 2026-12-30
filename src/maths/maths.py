from enum import Enum
from math import exp, isfinite, sqrt

import torch


class FuzzyLogicSmoothingType(Enum):
    SYMMETRIC_LINEAR = "Symmetric Linear"
    SYMMETRIC_SMOOTH = "Symmetric Smooth"
    GAUSSIAN = "Gaussian"


def _validate_eps(eps: float) -> None:
    if isinstance(eps, bool):
        raise TypeError("eps must be a number, not a boolean.")
    if not isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive.")


def symmetric_linear_smoothing(x: torch.Tensor, eps: float) -> torch.Tensor:
    _validate_eps(eps)
    return torch.clamp((x + eps) / (2 * eps), min=0.0, max=1.0)


def sigmoid_smoothing(x: torch.Tensor, beta: float = 500) -> torch.Tensor:
    _validate_eps(beta)
    return torch.sigmoid(beta * x)


def _gaussian_terms(
    x: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the terms shared by the compact Gaussian step and its integral."""
    _validate_eps(eps)

    # Evaluate only inside the band. Even an unselected singular branch in
    # torch.where can produce NaNs in the backward pass.
    inside = x.abs() < eps
    # High derivatives of rsqrt can overflow float32 near the endpoints.
    # Only the small subset of paths in the band needs double precision.
    values = x[inside].double()
    z = values / eps
    v = 2 * torch.rsqrt((1 - z) * (1 + z))
    step = 0.5 * torch.erfc(-z * v / sqrt(2))
    return inside, values, v, step


def gaussian_smoothing(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Compact Gaussian step with exact tails outside ±eps."""
    inside, _, _, step = _gaussian_terms(x, eps)
    return (x > 0).to(x.dtype).masked_scatter(inside, step.to(x.dtype))


def compute_degree_of_truth(
    x: torch.Tensor,
    eps: float | None = 0.05,
    *,
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR,
) -> torch.Tensor:
    """Smooth the indicator of x > 0, or use the hard indicator for eps=None.

    eps is the half-width for linear and Gaussian smoothing. For
    SYMMETRIC_SMOOTH it is the sigmoid steepness beta.
    """
    if eps is None:
        return (x > 0).to(x.dtype)

    match smoothing_type:
        case FuzzyLogicSmoothingType.SYMMETRIC_LINEAR:
            return symmetric_linear_smoothing(x, eps)
        case FuzzyLogicSmoothingType.GAUSSIAN:
            return gaussian_smoothing(x, eps)
        case FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH:
            return sigmoid_smoothing(x, beta=eps)
        case _:
            raise NotImplementedError(f"Unknown smoothing type {smoothing_type!r}")


def fuzzy_max(
    x: torch.Tensor,
    eps: float | None = None,
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR,
) -> torch.Tensor:
    """Approximate max(x, 0) by integrating the selected fuzzy indicator.

    Linear and Gaussian smoothing are exact outside ±eps. The sigmoid
    integrates to softplus with beta=eps. Pass None for the hard maximum.
    """
    if eps is None:
        return torch.maximum(x, x.new_zeros(()))

    match smoothing_type:
        case FuzzyLogicSmoothingType.SYMMETRIC_LINEAR:
            w = symmetric_linear_smoothing(x, eps)
            return torch.where(x >= eps, x, eps * w.square())
        case FuzzyLogicSmoothingType.GAUSSIAN:
            inside, values, v, step = _gaussian_terms(x, eps)
            # Since v² - (z*v)² = 4, the derivative of
            # x*Phi(z*v) + eps*exp(2)*Phi(-v) is exactly Phi(z*v).
            payoff = values * step + eps * exp(2) * 0.5 * torch.erfc(v / sqrt(2))
            # Cancellation in the far left tail can leave negative subnormals.
            return torch.relu(x).masked_scatter(inside, payoff.clamp_min(0).to(x.dtype))
        case FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH:
            _validate_eps(eps)
            # Keep curvature until sigmoid(beta*x) rounds to 1 in float64.
            return torch.nn.functional.softplus(x, beta=eps, threshold=37.0)
        case _:
            raise NotImplementedError(f"Unknown smoothing type {smoothing_type!r}")


def fuzzy_min(
    x: torch.Tensor,
    eps: float | None = None,
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR,
) -> torch.Tensor:
    """Approximate min(x, 0) using the reflected maximum."""
    return -fuzzy_max(-x, eps, smoothing_type)


def bisection_search(func, low: float = 1e-10, high: float = 5.0,
                     tolerance: float = 1e-12, iters: int = 100) -> float:
    value_low, value_high = func(low), func(high)
    cnt = 0
    while value_low * value_high > 0.0 and cnt < 20:
        high *= 2.0
        value_high = func(high)
        cnt += 1
    if value_low * value_high > 0.0:
        return None  # Bisection search failed
    for _ in range(iters):
        mid = 0.5 * (low + high)
        value_mid = func(mid)
        if abs(value_mid) < tolerance or (high - low) < 1e-12:
            return mid
        if value_low * value_mid <= 0.0:
            high, value_high = mid, value_mid
        else:
            low, value_low = mid, value_mid
    return 0.5 * (low + high)

