from enum import Enum
from math import sqrt
from typing import TYPE_CHECKING

import torch

from graph.core import NodeHandle

if TYPE_CHECKING:
    from graph.metric_graph import MetricGraphBuilder, NettingOutputs
    from products.netting_set import NettingSet


class MetricType(Enum):
    PV = "Present Value"
    CE = "Current Exposure"
    EPE = "Expected Positive Exposure"
    ENE = "Expected Negative Exposure"
    PFE = "Potential Future Exposure"
    EEPE = "Effective Expected Positive Exposure"
    CVA = "Credit Valuation Adjustment"


class PathwisePrimitive(Enum):
    DISCOUNTED_CASHFLOWS = "discounted_cashflows"
    EXPOSURE_PROFILES = "exposure_profiles"


class Metric:
    """Build pathwise samples in the graph and estimate the metric after execution."""

    def __init__(self, metric_type: MetricType) -> None:
        self.metric_type = metric_type

    def get_requirements(self) -> frozenset[PathwisePrimitive]:
        return frozenset({PathwisePrimitive.EXPOSURE_PROFILES})

    def applies_to(self, netting_set: "NettingSet") -> bool:
        return True

    def build_graph(self, builder: "MetricGraphBuilder", inputs: "NettingOutputs") -> NodeHandle:
        raise NotImplementedError("Metric graph not implemented.")

    def evaluate(self, samples: torch.Tensor, path_dim: int = -2) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the estimate and its standard error for each reporting date.

        Paths occupy the penultimate axis in both (N, 1) and (T, N, 1).
        Scalar graph outputs are deterministic, including analytical PVs.
        """
        if samples.ndim == 0:
            return samples, torch.zeros_like(samples)
        value = samples.mean(dim=path_dim)
        error = samples.std(dim=path_dim, unbiased=True) / sqrt(samples.size(path_dim))
        return value, error

    def get_counterparty_ids(self) -> list[str] | None:
        return None

    def get_name(self) -> str:
        return self.metric_type.name.lower()
