"""Model quantities are ordinary immutable nodes in the valuation graph."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from common.enums import ModelRequestType
from graph.core import GraphBuilder, Node, NodeHandle, Phase

if TYPE_CHECKING:
    from execution.context import RunContext


@dataclass(frozen=True)
class ModelRequestNode(Node):
    time_index: int = 0
    asset_id: str | None = None
    request_type: ModelRequestType = ModelRequestType.SPOT
    time1: float | None = None
    time2: float | None = None
    request_id: int | None = None

    def evaluate(self, inputs: tuple[()], context: "RunContext") -> torch.Tensor:
        state = context.get_paths(self.phase)[:, self.time_index]
        value = context.model.resolve_request(self, self.asset_id, state)
        n_paths = state.shape[0]
        # Deterministic requests may return a scalar rather than one value per
        # path. Give both cases the same column layout, without copying paths.
        if value.numel() == 1:
            return value.reshape(1, 1).expand(n_paths, 1)
        if value.shape not in ((n_paths,), (n_paths, 1)):
            raise ValueError(f"{self.request_type.name} must return one value per path, got {value.shape}")
        return value.reshape(n_paths, 1)


class ModelRequestBuilder:
    """Register model requests in the shared graph, not in a separate registry."""

    def __init__(self, builder: GraphBuilder, simulation_dates: Sequence[float]) -> None:
        self.builder = builder
        self.date_indices = {float(date): index for index, date in enumerate(simulation_dates)}

    def model_request(self, phase: Phase, request_type: ModelRequestType, asset_id: str | None,
                      date: float, *, time1: float | None = None, time2: float | None = None,
                      request_id: int | None = None) -> NodeHandle:
        return self.builder.register(ModelRequestNode(
            phase=phase,
            time_index=self.date_indices[float(date)],
            asset_id=asset_id,
            request_type=request_type,
            time1=None if time1 is None else float(time1),
            time2=None if time2 is None else float(time2),
            request_id=request_id,
        ))

    def spot(self, phase: Phase, asset_id: str | None, date: float) -> NodeHandle:
        return self.model_request(phase, ModelRequestType.SPOT, asset_id, date)

    def numeraire(self, phase: Phase, date: float) -> NodeHandle:
        return self.model_request(phase, ModelRequestType.NUMERAIRE, "numeraire", date, time1=date)
