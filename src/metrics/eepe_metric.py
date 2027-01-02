from graph.core import Phase
from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
from graph.nodes import MeanNode
from metrics.metric import Metric, MetricType


class EEPEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.EEPE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> MetricOutputs:
        # Keep the existing estimator: mean across dates of expected positive
        # exposures, with the historical time-axis error calculation.
        positive = builder.positive_part(inputs.unsecured_exposures)
        epe = builder.register(MeanNode(Phase.MAIN, (positive,), dim=1))
        return builder.mean_and_error(epe, dim=0)
