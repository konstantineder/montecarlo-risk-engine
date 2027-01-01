from common.enums import ModelRequestType
from common.packages import *
from graph.core import Phase
from metrics.metric import Metric, MetricType


class CVAMetric(Metric):
    """Pathwise Credit Valuation Adjustment."""

    def __init__(self, counterparty_id: str, recovery_rate: float):
        super().__init__(MetricType.CVA)
        self.counterparty_id = counterparty_id
        self.recovery_rate = recovery_rate

    def applies_to(self, netting_set):
        return netting_set.counterparty_id is None or netting_set.counterparty_id == self.counterparty_id

    def get_counterparty_ids(self) -> list[str]:
        return [self.counterparty_id]

    def get_name(self) -> str:
        return f"cva[{self.counterparty_id}]"

    def build_model_inputs(self, builder, reporting_dates):
        survival = tuple(
            builder.model_request(Phase.MAIN, ModelRequestType.SURVIVAL_PROBABILITY,
                                  self.counterparty_id, date)
            for date in reporting_dates[:-1]
        )
        conditional = tuple(
            builder.model_request(Phase.MAIN, ModelRequestType.CONDITIONAL_SURVIVAL_PROBABILITY,
                                  self.counterparty_id, date, time1=date, time2=next_date)
            for date, next_date in zip(reporting_dates, reporting_dates[1:])
        )
        return survival + conditional

    def evaluate_numerically(self, exposures: list[torch.Tensor], model_inputs, **kwargs):
        """Reduce signed discounted exposures and ordered survival node values."""
        n_intervals = len(exposures) - 1
        if len(model_inputs) != 2 * n_intervals:
            raise ValueError("CVA requires unconditional and conditional survival probabilities per interval.")
        survival_probs = model_inputs[:n_intervals]
        cond_survival_probs = model_inputs[n_intervals:]
        cva_pathwise = torch.zeros(exposures[0].shape[0], dtype=FLOAT, device=device)
        for exposure, survival, conditional in zip(exposures, survival_probs, cond_survival_probs):
            default_prob = survival * (1 - conditional)
            cva_pathwise += torch.relu(exposure) * default_prob
        cva_pathwise *= (1.0 - self.recovery_rate)
        return [self._compute_mc_mean_and_error(cva_pathwise)]
