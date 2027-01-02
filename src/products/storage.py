from __future__ import annotations

from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation


from enum import Enum

from products.product import *
from products.storage_helpers import DATE_TOL, StorageConfig
from products.storage_kernel import StorageStep, interpolate_state_values

class StorageAction(Enum):
    INJECTION = 0
    WITHDRAWAL = 1
    DO_NOTHING = 2

class Storage(Product):

    def __init__(
        self,
        asset_id: str,
        start_date: float,
        end_date: float,
        initial_amount: float,
        storage_config: StorageConfig,
        num_states: int,
        rollout_interval: float = 1.0,
    ):
        super().__init__(asset_ids=[asset_id])

        if num_states < 2:
            raise ValueError("Storage requires at least two discrete states.")
        if rollout_interval <= 0.0:
            raise ValueError("Rollout interval must be positive.")

        self.start_date = float(start_date)
        self.end_date = float(end_date)
        self.initial_amount = float(initial_amount)
        self.storage_config = storage_config
        self.num_states = num_states
        self.rollout_interval = float(rollout_interval)

        self.storage_config.optimize_volume_constraints(
            start_date=self.start_date,
            end_date=self.end_date,
            rollout_interval=self.rollout_interval,
            initial_volume=self.initial_amount,
        )

        action_dates: list[float] = []
        next_dates: list[float] = []
        date = self.start_date
        while date < self.end_date - DATE_TOL:
            next_date = min(date + self.rollout_interval, self.end_date)
            action_dates.append(date)
            next_dates.append(next_date)
            date = next_date

        self.product_timeline = torch.tensor(action_dates, dtype=FLOAT, device=device)
        self.modeling_timeline = self.product_timeline
        self.regression_timeline = self.product_timeline
        self.next_action_dates = torch.tensor(next_dates, dtype=FLOAT, device=device)

    def get_num_states(self):
        return self.num_states

    def get_state_dtype(self):
        return FLOAT

    def get_initial_state(self):
        return 0.0

    def _as_state_tensor(self, state: torch.Tensor | float) -> torch.Tensor:
        if torch.is_tensor(state):
            return state.to(dtype=FLOAT)
        return torch.tensor(state, dtype=FLOAT, device=device)

    def _volume_step(self, vmin: float, vmax: float) -> float:
        return self.storage_config.grid_step(vmin, vmax, self.num_states)

    def _state_scale(self, vmin: float, vmax: float) -> float:
        return self.storage_config.state_scale(vmin, vmax, self.num_states)

    def _volume_from_state(
        self,
        state: torch.Tensor | float,
        *,
        vmin: float,
        vmax: float,
    ) -> torch.Tensor:
        state_tensor = self._as_state_tensor(state)
        return vmin + state_tensor * self._volume_step(vmin, vmax)

    def _state_from_volume(
        self,
        volume: torch.Tensor,
        *,
        vmin: float,
        vmax: float,
    ) -> torch.Tensor:
        scale = self._state_scale(vmin, vmax)
        if scale == 0.0:
            return torch.zeros_like(volume)
        return (volume - vmin) * scale

    def _transition_volume(
        self,
        date: float,
        next_date: float,
        action_type: StorageAction,
        previous_state: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        next_constraint = self.storage_config.get_volume_constraint(next_date)
        previous_constraint = self.storage_config.get_volume_constraint(date)

        previous_volume = self._volume_from_state(
            previous_state,
            vmin=previous_constraint.vmin,
            vmax=previous_constraint.vmax,
        )
        period = max(next_date - date, 0.0)

        if action_type == StorageAction.INJECTION:
            daily_rate = self.storage_config.interpolate_rate_tensor(
                previous_volume,
                self.storage_config.get_injection_flexibility_slice(date),
            )
            next_volume = torch.clamp(
                previous_volume + daily_rate * period,
                max=next_constraint.vmax,
            )
        elif action_type == StorageAction.WITHDRAWAL:
            daily_rate = self.storage_config.interpolate_rate_tensor(
                previous_volume,
                self.storage_config.get_withdrawal_flexibility_slice(date),
            )
            next_volume = torch.clamp(
                previous_volume - daily_rate * period,
                min=next_constraint.vmin,
            )
        else:
            next_volume = torch.clamp(
                previous_volume,
                min=next_constraint.vmin,
                max=next_constraint.vmax,
            )

        return previous_volume, next_volume

    def compute_next_state(
        self,
        date: float,
        next_date: float,
        action_type: StorageAction,
    ):
        next_constraint = self.storage_config.get_volume_constraint(next_date)

        def mapping(previous_state: torch.Tensor | float) -> torch.Tensor:
            _, next_volume = self._transition_volume(
                date=date,
                next_date=next_date,
                action_type=action_type,
                previous_state=previous_state,
            )
            return self._state_from_volume(
                next_volume,
                vmin=next_constraint.vmin,
                vmax=next_constraint.vmax,
            )

        return mapping

    def compute_volume_difference(
        self,
        date: float,
        next_date: float,
        action_type: StorageAction,
    ):
        def mapping(previous_state: torch.Tensor | float) -> torch.Tensor:
            previous_volume, next_volume = self._transition_volume(
                date=date,
                next_date=next_date,
                action_type=action_type,
                previous_state=previous_state,
            )
            return next_volume - previous_volume

        return mapping

    def state_to_volume(
        self,
        date: float,
        state: torch.Tensor | float,
    ) -> torch.Tensor:
        constraint = self.storage_config.get_volume_constraint(float(date))
        return self._volume_from_state(state, vmin=constraint.vmin, vmax=constraint.vmax)

    def build_event_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                          event_index: int, state: NodeHandle, coefficients: NodeHandle | None) -> NodeHandle:
        from graph.nodes import ContinuationNode, RegressionBasisNode, StorageStepNode
        config = self.storage_config
        date = float(self.product_timeline[event_index])
        next_date = float(self.next_action_dates[event_index])
        previous, following = config.get_volume_constraint(date), config.get_volume_constraint(next_date)
        step = StorageStep(
            self.num_states, (previous.vmin, previous.vmax), (following.vmin, following.vmax),
            max(next_date - date, 0.0),
            tuple(config.get_injection_flexibility_slice(date)),
            tuple(config.get_withdrawal_flexibility_slice(date)),
            config.get_variable_injection_cost(date), config.get_variable_withdrawal_cost(date),
            next_date >= self.end_date - DATE_TOL,
        )
        spot = builder.spot(phase, self.get_asset_id(), date)
        numeraire = builder.numeraire(phase, date)
        dependencies = (state, spot, numeraire)
        if not step.terminal:
            basis = builder.register(RegressionBasisNode(phase, (spot,)))
            continuation = builder.register(ContinuationNode(phase, (basis, coefficients)))
            dependencies += (continuation,)
        return builder.register(StorageStepNode(phase, dependencies, step))

    def build_state_lookup_graph(self, builder: ProductGraphBuilder, trade_index: int, phase: Phase,
                                 values: NodeHandle, state: NodeHandle) -> NodeHandle:
        from graph.nodes import InterpolatedStateLookupNode
        return builder.register(InterpolatedStateLookupNode(
            phase, (values, state), self.num_states,
        ))

    def lookup_state_values(
        self,
        values_by_state: torch.Tensor,
        state_matrix: torch.Tensor,
    ) -> torch.Tensor:
        return interpolate_state_values(values_by_state, state_matrix, self.num_states)
