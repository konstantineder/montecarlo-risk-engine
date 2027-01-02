from graph.core import NodeHandle, Phase
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from graph.nodes import AddNode
from metrics.metric import Metric, MetricType, PathwisePrimitive


class PVMetric(Metric):
    """PV combines deterministic analytical and pathwise MC contributions."""

    def __init__(self) -> None:
        super().__init__(MetricType.PV)

    def get_requirements(self) -> frozenset[PathwisePrimitive]:
        return frozenset({PathwisePrimitive.DISCOUNTED_CASHFLOWS})

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> NodeHandle:
        if inputs.analytical_pv is None:
            return inputs.cashflows
        if not inputs.has_pathwise_pv:
            return inputs.analytical_pv
        # A mixed book adds the same deterministic PV to every simulated path.
        return builder.register(AddNode(Phase.MAIN, (inputs.analytical_pv, inputs.cashflows)))
