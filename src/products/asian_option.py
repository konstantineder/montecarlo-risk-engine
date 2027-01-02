from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation

from products.product import *
from typing import Sequence

class AsianAveragingType(Enum):
    ARITHMETIC = 0
    GEOMETRIC = 1

class AsianOption(Product):

    def __init__(
        self,
        startdate: float,
        maturity: float,
        strike: float,
        num_observation_timepoints: int,
        option_type: OptionType,
        averaging_type: AsianAveragingType = AsianAveragingType.ARITHMETIC,
        asset_id: str | None = None,
    ):
        super().__init__(
            asset_ids=[asset_id],
            product_family=ProductFamily.ASIAN_PATH_TERMINAL,
        )
        self.maturity = torch.tensor([maturity], dtype=FLOAT, device=device)
        self.strike = torch.tensor([strike], dtype=FLOAT, device=device)
        self.option_type = option_type
        self.averaging_type = averaging_type

        self.product_timeline = torch.tensor([maturity], dtype=FLOAT, device=device)
        self.modeling_timeline = torch.linspace(
            startdate,
            maturity,
            num_observation_timepoints,
            dtype=FLOAT,
            device=device,
        )
        self.regression_timeline = torch.tensor([], dtype=FLOAT, device=device)

    @staticmethod
    def _average_paths(
        spots: torch.Tensor,
        averaging_type: AsianAveragingType,
    ) -> torch.Tensor:
        if averaging_type == AsianAveragingType.GEOMETRIC:
            return torch.exp(torch.mean(torch.log(spots + 1e-10), dim=1))
        return torch.mean(spots, dim=1)

    @staticmethod
    def _payoff_from_average(
        average: torch.Tensor,
        strike: torch.Tensor,
        option_type: OptionType,
    ) -> torch.Tensor:
        zero = torch.tensor([0.0], dtype=FLOAT, device=average.device)
        if option_type == OptionType.CALL:
            return torch.maximum(average - strike, zero)
        return torch.maximum(strike - average, zero)

    def payoff(self, spots, model):
        average = AsianOption._average_paths(spots, self.averaging_type)
        return AsianOption._payoff_from_average(average, self.strike, self.option_type)

    def build_payoff_graph(self, builder: "ProductGraphBuilder", trade_index: int,
                           phase: Phase, average: NodeHandle) -> NodeHandle:
        from products.graph_helpers import vanilla_payoff_graph
        return vanilla_payoff_graph(
            builder, phase, average, builder.tensor(self.strike), self.option_type,
        )

    def build_event_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                          event_index: int, state: NodeHandle, coefficients: NodeHandle | None) -> NodeHandle:
        spots = tuple(builder.spot(phase, self.get_asset_id(), float(date))
                      for date in self.modeling_timeline)
        # Preserve the established monitoring-grid numeraire convention for numerical parity.
        payment_date = float(self.modeling_timeline[len(self.product_timeline) - 1])
        numeraire = builder.numeraire(phase, payment_date)
        from graph.nodes import AddNode, ConcatNode, ExpNode, LogNode, MeanNode
        from products.graph_helpers import discounted_event
        paths = builder.register(ConcatNode(phase, spots, dim=1))
        if self.averaging_type == AsianAveragingType.GEOMETRIC:
            floor = builder.tensor(torch.tensor(1e-10, dtype=FLOAT, device=device))
            shifted = builder.register(AddNode(phase, (paths, floor)))
            logs = builder.register(LogNode(phase, (shifted,)))
            mean = builder.register(MeanNode(phase, (logs,), dim=1, keepdim=True))
            average = builder.register(ExpNode(phase, (mean,)))
        else:
            average = builder.register(MeanNode(phase, (paths,), dim=1, keepdim=True))
        payoff = self.build_payoff_graph(builder, trade_index, phase, average)
        return discounted_event(builder, phase, state, payoff, numeraire)

    def compute_pv_analytically(self, model: Model) -> torch.Tensor:
        raise NotImplementedError("Analytical Asian pricing is not implemented for this product.")
