"""Immutable one-step storage configuration and pathwise evaluation."""
from dataclasses import dataclass

import torch

from common.packages import FLOAT
from products.storage_helpers import StorageConfig, _RatePoint


@dataclass(frozen=True)
class StorageStep:
    num_states: int
    previous_limits: tuple[float, float]
    next_limits: tuple[float, float]
    period: float
    injection_rates: tuple[_RatePoint, ...]
    withdrawal_rates: tuple[_RatePoint, ...]
    injection_cost: float
    withdrawal_cost: float
    terminal: bool

    def evaluate(self, state, spot, numeraire, continuation_grid):
        previous_min, previous_max = self.previous_limits
        next_min, next_max = self.next_limits
        step = StorageConfig.grid_step(previous_min, previous_max, self.num_states)
        scale = StorageConfig.state_scale(next_min, next_max, self.num_states)
        volume = previous_min + state.to(dtype=FLOAT) * step
        injection = StorageConfig.interpolate_rate_tensor(volume, self.injection_rates)
        withdrawal = StorageConfig.interpolate_rate_tensor(volume, self.withdrawal_rates)
        volumes = (
            torch.clamp(volume + injection * self.period, max=next_max),
            torch.clamp(volume, min=next_min, max=next_max),
            torch.clamp(volume - withdrawal * self.period, min=next_min),
        )
        states = tuple(torch.zeros_like(v) if scale == 0.0 else (v - next_min) * scale for v in volumes)
        inj_delta, no_delta, wd_delta = (v - volume for v in volumes)
        spot = spot.unsqueeze(1).expand_as(state)
        inj_price, wd_price = spot + self.injection_cost, spot - self.withdrawal_cost
        payoffs = (
            -inj_delta * inj_price,
            -no_delta * torch.where(no_delta >= 0.0, inj_price, wd_price),
            -wd_delta * wd_price,
        )

        def continuation(next_state, payoff):
            if self.terminal:
                return torch.zeros_like(payoff)
            return interpolate_state_values(continuation_grid, next_state, self.num_states)

        action_values = torch.stack(
            [payoff + continuation(next_state, payoff) for next_state, payoff in zip(states, payoffs)], dim=2
        )
        best_action = torch.argmax(action_values, dim=2, keepdim=True)
        next_state = torch.gather(torch.stack(states, dim=2), 2, best_action).squeeze(2)
        cashflows = torch.gather(torch.stack(payoffs, dim=2), 2, best_action).squeeze(2)
        return next_state, cashflows / numeraire.unsqueeze(1).expand_as(state)


def interpolate_state_values(values, state, num_states):
    bounded = torch.clamp(state.to(dtype=FLOAT), 0.0, num_states - 1.0)
    lower, upper = torch.floor(bounded).long(), torch.ceil(bounded).long()
    left, right = values.gather(1, lower), values.gather(1, upper)
    return left + (bounded - lower.to(dtype=FLOAT)) * (right - left)
