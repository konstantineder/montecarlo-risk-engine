from graph.core import Phase
from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
from graph.nodes import AddNode
from metrics.metric import Metric, MetricType, PathwisePrimitive


class PVMetric(Metric):
    """PV combines deterministic analytical and pathwise MC contributions."""

    def __init__(self) -> None:
        super().__init__(MetricType.PV)

    def get_requirements(self) -> frozenset[PathwisePrimitive]:
        return frozenset({PathwisePrimitive.DISCOUNTED_CASHFLOWS})

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> MetricOutputs:
        if not inputs.has_pathwise_pv:
            return MetricOutputs(inputs.analytical_pv, builder.scalar(0.0))
        mc = builder.mean_and_error(inputs.cashflows, dim=0)
        pv = builder.register(AddNode(Phase.MAIN, (inputs.analytical_pv, mc.value)))
        return MetricOutputs(pv, mc.mc_error)
