from graph.core import Phase
from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
from graph.nodes import SliceNode
from metrics.metric import Metric, MetricType


class CEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.CE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> MetricOutputs:
        positive = builder.positive_part(inputs.unsecured_exposures)
        first = builder.register(SliceNode(Phase.MAIN, (positive,), dim=0, stop=1))
        return builder.mean_and_error(first, dim=1)
