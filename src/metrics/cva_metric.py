from typing import TYPE_CHECKING

from common.enums import ModelRequestType
from graph.core import Phase
from graph.metric_graph import MetricGraphBuilder, MetricOutputs, NettingOutputs
from graph.nodes import MultiplyNode, SliceNode, StackNode, SubtractNode, SumNode, ZeroNode
from metrics.metric import Metric, MetricType

if TYPE_CHECKING:
    from products.netting_set import NettingSet


class CVAMetric(Metric):
    """Pathwise CVA with the existing left-endpoint exposure convention."""

    def __init__(self, counterparty_id: str, recovery_rate: float) -> None:
        super().__init__(MetricType.CVA)
        self.counterparty_id = counterparty_id
        self.recovery_rate = recovery_rate

    def applies_to(self, netting_set: "NettingSet") -> bool:
        return netting_set.counterparty_id is None or netting_set.counterparty_id == self.counterparty_id

    def get_counterparty_ids(self) -> list[str]:
        return [self.counterparty_id]

    def get_name(self) -> str:
        return f"cva[{self.counterparty_id}]"

    def build_graph(self, builder: MetricGraphBuilder, inputs: NettingOutputs) -> MetricOutputs:
        phase = Phase.MAIN
        dates = builder.controller.execution_plan.reporting_dates
        if len(dates) < 2:
            zero = builder.register(ZeroNode(phase, shape=(1,)))
            return builder.mean_and_error(zero, dim=0)

        request = builder.requests.model_request
        survival = tuple(
            request(phase, ModelRequestType.SURVIVAL_PROBABILITY, self.counterparty_id, date)
            for date in dates[:-1]
        )
        conditional = tuple(
            request(phase, ModelRequestType.CONDITIONAL_SURVIVAL_PROBABILITY,
                    self.counterparty_id, date, time1=date, time2=next_date)
            for date, next_date in zip(dates, dates[1:])
        )
        survival_profile = builder.register(StackNode(phase, survival))
        conditional_profile = builder.register(StackNode(phase, conditional))
        conditional_default = builder.register(SubtractNode(phase, (builder.scalar(1.0), conditional_profile)))
        default = builder.register(MultiplyNode(phase, (survival_profile, conditional_default)))
        positive = builder.positive_part(inputs.unsecured_exposures)
        left_exposure = builder.register(SliceNode(phase, (positive,), dim=0, stop=-1))
        losses = builder.register(MultiplyNode(phase, (left_exposure, default)))
        total = builder.register(SumNode(phase, (losses,), dim=0))
        loss = builder.register(MultiplyNode(phase, (total, builder.scalar(1.0 - self.recovery_rate))))
        # Reduce after pathwise multiplication to retain wrong-way risk and MC error.
        return builder.mean_and_error(loss, dim=0)
