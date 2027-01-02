from graph.core import NodeHandle
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from metrics.metric import Metric, MetricType


class EPEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.EPE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> NodeHandle:
        return builder.positive_part(inputs.unsecured_exposures)
