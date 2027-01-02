from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation

from products.product import *
from maths.maths import FuzzyLogicSmoothingType
from products.valuation_kernels import binary_payoff, binary_black_scholes_price
from collections import defaultdict
from models.black_scholes import BlackScholesModel

class BinaryOption(Product):
    """
    Binary (digital) option
    """

    def __init__(
        self, 
        maturity      : float, 
        strike        : float, 
        payment_amount: float, 
        option_type   : OptionType,
        asset_id      : str | None = None,
    ):
        
        super().__init__(
            asset_ids=[asset_id],
            product_family=ProductFamily.BINARY_TERMINAL_PAYOFF,
        )
        self.maturity = torch.tensor([maturity], dtype=FLOAT,device=device)
        self.strike = torch.tensor([strike], dtype=FLOAT,device=device)
        self.smoothing_eps = 1.0
        self.option_type = option_type
        self.payment_amount = torch.tensor([payment_amount], dtype=FLOAT,device=device)
        self.product_timeline=torch.tensor([maturity], dtype=FLOAT,device=device)
        self.modeling_timeline=self.product_timeline
        self.regression_timeline=torch.tensor([], dtype=FLOAT,device=device)

    # Operator overloading of the payoff computation method
    # This method computes the payoff of a binary option based on the option type    
    def _payoff_smoothing(self):
        return self.smoothing_type if self.requires_fuzzy_logic else FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    def payoff(self, spots, model):
        return binary_payoff(spots, self.strike, self.payment_amount, self.option_type,
                             self.smoothing_eps, self._payoff_smoothing())

    def build_payoff_graph(self, builder: "ProductGraphBuilder", trade_index: int,
                           phase: Phase, values: NodeHandle) -> NodeHandle:
        from graph.nodes import SubtractNode, WhereNode
        intrinsic = builder.register(SubtractNode(phase, (values, builder.tensor(self.strike))))
        amount = builder.tensor(self.payment_amount)
        zero = builder.tensor(torch.zeros((), dtype=FLOAT, device=device))
        # Swapping branches preserves 1 - degree_of_truth for a put, including ties.
        left, right = (amount, zero) if self.option_type == OptionType.CALL else (zero, amount)
        return builder.register(WhereNode(
            phase, (intrinsic, left, right), self.smoothing_eps, self._payoff_smoothing(),
        ))

    def build_analytical_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                                valuation: "AnalyticalValuation", dependencies: tuple[NodeHandle, ...],
                                date: float | None) -> NodeHandle:
        from graph.valuation import AnalyticalValueNode, BinaryAnalyticalFormula
        return builder.register(AnalyticalValueNode(
            phase, (builder.tensor(self.maturity), builder.tensor(self.strike), builder.tensor(self.payment_amount)),
            BinaryAnalyticalFormula(self.option_type), self.get_asset_id(), date,
        ))

    def supports_analytic_pv(self, model):
        return isinstance(model, BlackScholesModel)

    # Black-Scholes closed-form pricing for European options (see chapter 1)
    def compute_pv_analytically(self, model):
        return binary_black_scholes_price(model, self.maturity, self.strike, self.payment_amount, self.option_type)

    def build_event_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                          event_index: int, state: NodeHandle, coefficients: NodeHandle | None) -> NodeHandle:
        date = float(self.product_timeline[event_index])
        spot = builder.spot(phase, self.get_asset_id(), date)
        numeraire = builder.numeraire(phase, date)
        from products.graph_helpers import discounted_event
        payoff = self.build_payoff_graph(builder, trade_index, phase, spot)
        return discounted_event(builder, phase, state, payoff, numeraire)
