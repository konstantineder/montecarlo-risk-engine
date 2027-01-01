"""Model quantities are ordinary immutable nodes in the valuation graph."""
from dataclasses import dataclass

from common.enums import ModelRequestType
from graph.core import GraphBuilder, Node, NodeHandle, Phase
from graph.inputs import InputGraph


@dataclass(frozen=True)
class ModelRequestNode(Node):
    time_index: int = 0
    asset_id: str | None = None
    request_type: ModelRequestType = ModelRequestType.SPOT
    time1: float | None = None
    time2: float | None = None
    request_id: int | None = None

    def evaluate(self, inputs, context):
        state = context.get_paths(self.phase)[:, self.time_index]
        return context.model.resolve_request(self, self.asset_id, state)


class ValuationGraphBuilder(GraphBuilder):
    """One registry for model quantities, inputs and all other operations."""

    def __init__(self, simulation_dates, *, deduplicate=True):
        super().__init__(deduplicate=deduplicate)
        self.date_indices = {float(date): index for index, date in enumerate(simulation_dates)}
        self.inputs = InputGraph(self)

    def tensor(self, tensor) -> NodeHandle:
        return self.inputs.tensor(tensor)

    def model_request(self, phase: Phase, request_type: ModelRequestType, asset_id: str | None,
                      date: float, *, time1: float | None = None, time2: float | None = None,
                      request_id: int | None = None) -> NodeHandle:
        return self.register(ModelRequestNode(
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
