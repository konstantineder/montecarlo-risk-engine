from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
from metrics.metric import Metric, MetricType


class ENEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.ENE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> MetricOutputs:
        return builder.mean_and_error(builder.negative_part(inputs.unsecured_exposures), dim=1)
