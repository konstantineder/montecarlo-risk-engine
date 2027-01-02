from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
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
    """Declare metric requirements and construct a numerical subgraph."""

    def __init__(self, metric_type: MetricType) -> None:
        self.metric_type = metric_type

    def get_requirements(self) -> frozenset[PathwisePrimitive]:
        return frozenset({PathwisePrimitive.EXPOSURE_PROFILES})

    def applies_to(self, netting_set: "NettingSet") -> bool:
        return True

    def build_graph(self, builder: "MetricGraphBuilder", inputs: "NettingOutputs") -> "MetricOutputs":
        raise NotImplementedError("Metric graph not implemented.")

    def get_counterparty_ids(self) -> list[str] | None:
        return None

    def get_name(self) -> str:
        return self.metric_type.name.lower()
