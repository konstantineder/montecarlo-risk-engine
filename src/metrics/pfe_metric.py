from graph.core import Phase
from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
from graph.nodes import QuantileErrorNode, QuantileNode, SortNode
from metrics.metric import Metric, MetricType


class PFEMetric(Metric):
    def __init__(self, quantile: float = 0.95) -> None:
        super().__init__(MetricType.PFE)
        self.quantile = quantile

    def get_name(self) -> str:
        return f"pfe[{self.quantile:g}]"

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> MetricOutputs:
        # PFE uses the signed exposures and nearest rank, not interpolated quantiles.
        ordered = builder.register(SortNode(Phase.MAIN, (inputs.unsecured_exposures,), dim=1))
        value = builder.register(QuantileNode(Phase.MAIN, (ordered,), self.quantile, dim=1))
        error = builder.register(QuantileErrorNode(Phase.MAIN, (ordered,), self.quantile, dim=1))
        return MetricOutputs(value, error)
