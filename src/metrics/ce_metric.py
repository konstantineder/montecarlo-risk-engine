from metrics.metric import *

class CEMetric(Metric):
    """Current Exposure Metric."""
    def __init__(self):
        super().__init__(metric_type=MetricType.CE)


    def evaluate_numerically(self, exposures: list[torch.Tensor], **kwargs) -> list[tuple[torch.Tensor, torch.Tensor]]:
        current_exposures=torch.relu(exposures[0])
        return [self._compute_mc_mean_and_error(current_exposures)]