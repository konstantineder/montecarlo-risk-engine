from products.product import *
from maths.maths import FuzzyLogicSmoothingType
from products.valuation_kernels import binary_payoff, binary_black_scholes_price
from request_interface.request_types import AtomicRequestType, AtomicRequest
from collections import defaultdict
from models.black_scholes import BlackScholesModel

class BinaryOption(Product):
    """
    Binary (digital) option
    """
    graph_supported = True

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

        self.numeraire_requests={0: AtomicRequest(AtomicRequestType.NUMERAIRE,maturity)}
        asset_id = self.get_asset_id()
        self.spot_requests={(0, asset_id): AtomicRequest(AtomicRequestType.SPOT)}

    # Operator overloading of the payoff computation method
    # This method computes the payoff of a binary option based on the option type    
    def _payoff_smoothing(self):
        return self.smoothing_type if self.requires_fuzzy_logic else FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    def payoff(self, spots, model):
        return binary_payoff(spots, self.strike, self.payment_amount, self.option_type,
                             self.smoothing_eps, self._payoff_smoothing())

    def build_payoff_graph(self, builder, trade_index, phase, values):
        from graph.nodes import BinaryPayoffNode
        return builder.register(BinaryPayoffNode(
            phase, (values, builder.tensor(self.strike), builder.tensor(self.payment_amount)),
            self.option_type, self.smoothing_eps, self._payoff_smoothing(),
        ))

    def build_analytical_graph(self, builder, trade_index, phase, valuation, dependencies, date):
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

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        return builder.build_terminal_event(
            trade_index, phase, state, [self.spot_requests[(0, self.get_asset_id())]], self.numeraire_requests[0]
        )

    def compute_normalized_cashflows(self, time_idx, model, resolved_requests, regression_RegressionFunction=None,state=None):
        asset_id = self.get_asset_id()
        spots = resolved_requests[0][self.spot_requests[(0, asset_id)].handle]
        numeraire = resolved_requests[0][self.numeraire_requests[0].handle]
        normalized = self.payoff(spots, model) / numeraire
        return state, normalized.unsqueeze(1)
