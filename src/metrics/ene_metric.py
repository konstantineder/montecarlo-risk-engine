from graph.core import NodeHandle
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from metrics.metric import Metric, MetricType


class ENEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.ENE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> NodeHandle:
        return builder.negative_part(inputs.unsecured_exposures)
