from metrics.metric import *

class PVMetric(Metric):
    """Metric to compute present value."""
    def __init__(self):
        super().__init__(metric_type=MetricType.PV)

    def get_requirements(self):
        return frozenset({PathwisePrimitive.DISCOUNTED_CASHFLOWS})

    def evaluate_graph(self, *, cfs, analytical_value, has_pathwise_pv, **kwargs):
        if has_pathwise_pv:
            value, error = self._compute_mc_mean_and_error(cfs)
        else:
            value = error = torch.zeros_like(analytical_value)
        return [(analytical_value + value, error)]


    def evaluate_numerically(self, cfs: torch.Tensor, **kwargs) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [self._compute_mc_mean_and_error(cfs)]
