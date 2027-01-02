"""Build netting and metric subgraphs using the shared node registry."""
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from common.packages import FLOAT, device
from graph.core import GraphBuilder, Node, NodeHandle, Phase
from graph.inputs import GraphInputBuilder
from graph.model_requests import ModelRequestBuilder
from graph.nodes import (
    AddNode, CollateralNode, MaximumNode, MinimumNode, MultiplicityNode, ZeroNode,
)

if TYPE_CHECKING:
    from controller.controller import SimulationController
    from graph.product_graph import ProductOutputs
    from metrics.metric import Metric
    from products.netting_set import NettingSet


@dataclass(frozen=True)
class NettingOutputs:
    cashflows: NodeHandle
    exposure_profiles: NodeHandle
    unsecured_exposures: NodeHandle
    analytical_pv: NodeHandle | None
    has_pathwise_pv: bool


class MetricGraphBuilder:
    def __init__(
        self, controller: "SimulationController", registry: GraphBuilder,
        netting_sets: Sequence["NettingSet"], inputs: GraphInputBuilder,
        requests: ModelRequestBuilder,
    ) -> None:
        self.controller = controller
        self.registry = registry
        self.netting_sets = netting_sets
        self.inputs = inputs
        self.requests = requests

    def register(self, node: Node) -> NodeHandle:
        return self.registry.register(node)

    def scalar(self, value: float) -> NodeHandle:
        return self.inputs.tensor(torch.tensor(value, dtype=FLOAT, device=device))

    def positive_part(self, values: NodeHandle) -> NodeHandle:
        return self.register(MaximumNode(
            Phase.MAIN, (values, self.scalar(0.0)), prefer_right_on_tie=True,
        ))

    def negative_part(self, values: NodeHandle) -> NodeHandle:
        return self.register(MinimumNode(
            Phase.MAIN, (values, self.scalar(0.0)), prefer_right_on_tie=True,
        ))

    def _sum(self, phase: Phase, initial: ZeroNode, handles: Sequence[NodeHandle]) -> NodeHandle:
        result = self.register(initial)
        # Repeated positions must retain their multiplicity before nonlinear metrics.
        terms = (Counter(handles).items() if self.controller.enable_graph_cse
                 else ((handle, 1) for handle in handles))
        for handle, count in terms:
            if count > 1:
                handle = self.register(MultiplicityNode(phase, (handle,), count=count))
            result = self.register(AddNode(phase, (result, handle)))
        return result

    def build_netting(self, netting_index: int, trades: Sequence["ProductOutputs"]) -> NettingOutputs:
        phase = Phase.MAIN
        n_dates = len(self.controller.execution_plan.exposure_dates)
        pathwise = [trade.cashflows for trade in trades
                    if trade.cashflows is not None and trade.analytical_pv is None]
        cfs = self._sum(phase, ZeroNode(phase, shape=(1,)), pathwise)
        profiles = self._sum(
            phase, ZeroNode(phase, shape=(n_dates, 1), path_axis=1),
            [trade.exposures for trade in trades if trade.exposures is not None]
            if self.controller.risk_metrics.requires_exposure_profiles() else [],
        )
        analytical = [trade.analytical_pv for trade in trades if trade.analytical_pv is not None]
        analytic = None
        if analytical:
            analytic = self._sum(Phase.STATIC, ZeroNode(Phase.STATIC, path_axis=None), analytical)
        unsecured = self.register(CollateralNode(phase, (profiles,), netting_index))
        return NettingOutputs(cfs, profiles, unsecured, analytic, bool(pathwise))

    def build_metric(self, metric: "Metric", netting_index: int, inputs: NettingOutputs) -> NodeHandle:
        if not metric.applies_to(self.netting_sets[netting_index]):
            return self.scalar(0.0)
        return metric.build_graph(self, inputs)
