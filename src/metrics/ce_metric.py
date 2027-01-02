from graph.core import NodeHandle, Phase
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from graph.nodes import SliceNode
from metrics.metric import Metric, MetricType


class CEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.CE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> NodeHandle:
        positive = builder.positive_part(inputs.unsecured_exposures)
        return builder.register(SliceNode(Phase.MAIN, (positive,), dim=0, stop=1))
