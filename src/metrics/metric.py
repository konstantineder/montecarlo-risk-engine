from enum import Enum
from common.packages import *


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
    """Base class for reductions of explicitly constructed graph inputs."""

    def __init__(self, metric_type):
        self.metric_type = metric_type

    def get_requirements(self) -> frozenset[PathwisePrimitive]:
        return frozenset({PathwisePrimitive.EXPOSURE_PROFILES})

    def applies_to(self, netting_set) -> bool:
        return True

    def build_graph(self, builder, metric_index, netting_set_index, inputs):
        return builder.build_metric(metric_index, netting_set_index, inputs)

    def build_model_inputs(self, builder, reporting_dates):
        """Register additional model quantities and return their ordered node handles."""
        return ()

    def evaluate_graph(self, *, cfs, exposures, analytical_value, has_pathwise_pv,
                       model_inputs, netting_set, model):
        return self.evaluate_numerically(
            cfs=cfs, exposures=list(exposures), model_inputs=model_inputs,
            netting_set=netting_set, model=model,
        )

    def _compute_mc_mean_and_error(self, values: torch.Tensor):
        num_paths = values.shape[0]
        mean = values.mean()
        sigma = values.std(unbiased=True)
        mc_error = sigma / torch.sqrt(torch.tensor(num_paths, dtype=FLOAT, device=device))
        return mean, mc_error

    def get_counterparty_ids(self) -> list[str] | None:
        return None

    def get_name(self) -> str:
        return self.metric_type.name.lower()

    def evaluate_numerically(self, **kwargs):
        raise NotImplementedError("Metric reduction not implemented.")
