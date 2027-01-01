"""Pure valuation kernels shared by legacy products and graph operations."""
import torch

from common.packages import FLOAT

from maths.maths import compute_degree_of_truth, fuzzy_max
from products.product import OptionType


def vanilla_payoff(spot, strike, option_type, eps, smoothing_type):
    intrinsic = spot - strike if option_type == OptionType.CALL else strike - spot
    return fuzzy_max(intrinsic, eps=eps, smoothing_type=smoothing_type)


def binary_payoff(spot, strike, amount, option_type, eps, smoothing_type):
    in_the_money = compute_degree_of_truth(spot - strike, eps=eps, smoothing_type=smoothing_type)
    if option_type == OptionType.PUT:
        in_the_money = 1 - in_the_money
    return amount * in_the_money


def basket_average(spots, weights, geometric):
    if geometric:
        return torch.exp((torch.log(spots + 1e-10) * weights).sum(dim=1))
    return (spots * weights).sum(dim=1)


def black_scholes_spot_volatility(model, asset_id):
    spot, sigma = model.get_spot(), model.get_volatility()
    if spot.numel() > 1 or sigma.numel() > 1:
        if asset_id not in model.asset_ids:
            raise ValueError(f"Asset id '{asset_id}' not found in model asset ids {model.asset_ids}.")
        index = model.asset_ids.index(asset_id)
        spot, sigma = spot.reshape(-1)[index:index + 1], sigma.reshape(-1)[index:index + 1]
    return spot, sigma


def black_scholes_price(spot, rate, sigma, maturity, strike, option_type):
    d1 = (torch.log(spot / strike) + (rate + 0.5 * sigma ** 2) * maturity) / (sigma * torch.sqrt(maturity))
    d2 = d1 - sigma * torch.sqrt(maturity)
    norm = torch.distributions.Normal(0.0, 1.0)
    if option_type == OptionType.CALL:
        return spot * norm.cdf(d1) - strike * torch.exp(-rate * maturity) * norm.cdf(d2)
    return strike * torch.exp(-rate * maturity) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def binary_black_scholes_price(model, maturity, strike, amount, option_type):
    spot, rate, sigma = model.get_spot(), model.get_rate(), model.get_volatility()
    d2 = (torch.log(spot / strike) + (rate - 0.5 * sigma ** 2) * maturity) / (sigma * torch.sqrt(maturity))
    norm = torch.distributions.Normal(0.0, 1.0)
    return amount * torch.exp(-rate * maturity) * norm.cdf(d2 if option_type == OptionType.CALL else -d2)


def geometric_basket_price(model, maturity, strike, weights, option_type):
    # Preserve the legacy control-variate formula (including its initial mean).
    spot, rate, sigmas = model.get_spot(), model.get_rate(), model.get_volatility()
    forward_mean = torch.exp(torch.log(spot).mean())
    covariance = model._get_covariance_matrix(maturity)
    sigma = torch.sqrt(torch.dot(weights, torch.mv(covariance, weights)))
    forward = forward_mean * torch.exp((rate - 0.5 * torch.sum(sigmas ** 2) / len(spot) + 0.5 * sigma ** 2) * maturity)
    sigma_sqrt_t = sigma * torch.sqrt(maturity)
    d1 = (torch.log(forward / strike) + 0.5 * sigma ** 2 * maturity) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t
    norm = torch.distributions.Normal(0.0, 1.0)
    if option_type == OptionType.CALL:
        return torch.exp(-rate * maturity) * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return torch.exp(-rate * maturity) * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def discrete_exercise_step(spot, strike, option_type, state, numeraire, basis, coefficients,
                           *, compare_exercised_continuation):
    """One LSM exercise decision over (paths, hypothetical states)."""
    sign = 1.0 if option_type == OptionType.CALL else -1.0
    immediate = torch.clamp(sign * (spot.unsqueeze(1) - strike), min=0.0).expand_as(state)
    exercised_state = torch.where(state > 0, state - 1, state)

    def continuation(at_state):
        if coefficients is None:
            return torch.zeros_like(immediate)
        return (basis.unsqueeze(1) * coefficients[at_state.long()]).sum(dim=2)

    not_exercised = continuation(state)
    exercise_value = immediate
    if compare_exercised_continuation:
        exercise_value = exercise_value + continuation(exercised_state)
    should_exercise = (exercise_value > not_exercised) & (state > 0)
    return (torch.where(should_exercise, exercised_state, state),
            immediate * should_exercise.to(dtype=FLOAT) / numeraire.unsqueeze(1))
