import torch

from graph.core import NodeHandle
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from metrics.metric import Metric, MetricType


class PFEMetric(Metric):
    def __init__(self, quantile: float = 0.95) -> None:
        super().__init__(MetricType.PFE)
        self.quantile = quantile

    def get_name(self) -> str:
        return f"pfe[{self.quantile:g}]"

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> NodeHandle:
        return inputs.unsecured_exposures

    def evaluate(self, samples: torch.Tensor, path_dim: int = -2) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed nearest-rank PFE and its finite-difference error estimate."""
        ordered = samples.sort(dim=path_dim).values
        count = ordered.size(path_dim)
        # Keep the original floating-point precision of the rank calculation.
        index = int(torch.ceil(torch.tensor(self.quantile * count)).item()) - 1
        value = ordered.select(path_dim, index)
        if index == 0 or index == count - 1:
            return value, torch.zeros_like(value)

        left = ordered.select(path_dim, index - 1)
        right = ordered.select(path_dim, index + 1)
        density = ((right - left) / 2.0).clamp_min(1e-6)
        error = torch.sqrt(self.quantile * (1 - self.quantile) / (count * density.square()))
        flat = (left == value) & (right == value)
        return value, torch.where(flat, torch.zeros_like(error), error)
