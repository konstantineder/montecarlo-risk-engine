import torch

from graph.core import NodeHandle
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from metrics.metric import Metric, MetricType


class EEPEMetric(Metric):
    def __init__(self) -> None:
        super().__init__(MetricType.EEPE)

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> NodeHandle:
        return builder.positive_part(inputs.unsecured_exposures)

    def evaluate(self, samples: torch.Tensor, path_dim: int = -2) -> tuple[torch.Tensor, torch.Tensor]:
        # Preserve the historical estimator, including the error across reporting dates.
        epe = samples.mean(dim=path_dim)
        return super().evaluate(epe, path_dim=0)
