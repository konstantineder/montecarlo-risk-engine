from metrics.metric import *

class ENEMetric(Metric):
    """Expected Negative Exposure."""
    def __init__(self):
        super().__init__(metric_type=MetricType.ENE)


    def evaluate_numerically(self, exposures: list[torch.Tensor], **kwargs) -> list[tuple[torch.Tensor, torch.Tensor]]:
        expected_exposures=[]
        for e in exposures:
            ne = -torch.relu(-e)
            expected_exposures.append(self._compute_mc_mean_and_error(ne))
        return expected_exposures