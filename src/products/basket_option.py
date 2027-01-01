from products.product import *
from request_interface.request_interface import AtomicRequestType, AtomicRequest
from collections import defaultdict
from typing import Tuple
from products.valuation_kernels import basket_average, geometric_basket_price

class BasketOptionType(Enum):
    ARITHMETIC=0
    GEOMETRIC=1
    
class BasketOption(Product):
    """Implementation of Basket Option.
    
    Provides both arithmetic and geometric payoff at maturity
    using constum defined weights for assets in basket
    """
    graph_supported = True

    def __init__(
        self,
        maturity               : float,
        asset_ids              : list[str],
        weights                : Union[Sequence[float], NDArray],
        strike                 : float,
        option_type            : OptionType,
        basket_option_type     : BasketOptionType = BasketOptionType.ARITHMETIC, 
        use_variation_reduction: bool = False
    ):
        
        super().__init__(
            asset_ids=asset_ids,
            product_family=ProductFamily.BASKET_TERMINAL_PAYOFF,
        )
        self.maturity = torch.tensor([maturity], dtype=FLOAT,device=device)
        self.strike = torch.tensor([strike], dtype=FLOAT,device=device)
        self.weights=torch.tensor(weights, dtype=FLOAT,device=device)
        self.option_type = option_type
        self.product_timeline=torch.tensor([maturity], dtype=FLOAT,device=device)
        self.modeling_timeline=self.product_timeline
        self.regression_timeline=torch.tensor([], dtype=FLOAT,device=device)
        self.basket_option_type=basket_option_type
        self.use_variation_reduction=use_variation_reduction

        self.numeraire_requests={
            0: AtomicRequest(AtomicRequestType.NUMERAIRE,maturity)
        }
        self.spot_requests={
            (0, asset_id): AtomicRequest(AtomicRequestType.SPOT)
            for asset_id in asset_ids
        }
    
    def payoff(self, spots, model):
        if self.use_variation_reduction:
            return self.payoff_variation_reduction(spots,model)
        else:
            return self.compute_payoff(spots,self.basket_option_type)

    def compute_payoff(self, spots, basket_option_type):
        basket = basket_average(spots, self.weights, basket_option_type == BasketOptionType.GEOMETRIC)
        zero = torch.tensor(0.0, dtype=FLOAT, device=device)
        return torch.maximum(basket - self.strike if self.option_type == OptionType.CALL else self.strike - basket, zero)

    def payoff_variation_reduction(self, spots, model):
        payoff_classical=self.compute_payoff(spots,self.basket_option_type)
        payoff_reduction=self.compute_payoff(spots,BasketOptionType.GEOMETRIC)

        correction_term=self.compute_pv_analytically(model)

        return payoff_classical-payoff_reduction+correction_term
    
    def _get_spots_for_basket(self, resolved_requests: list[dict[Tuple[int, str], torch.Tensor]], time_idx: int) -> torch.Tensor:
        spots = []
        for asset_id in self.asset_ids:
            spot = self.get_resolved_atomic_request(
                resolved_atomic_requests=resolved_requests[0],
                request_type=AtomicRequestType.SPOT,
                time_idx=time_idx,
                asset_id=asset_id
            )
            spots.append(spot)

        result = torch.stack(spots, dim=1)
        return result

    def build_payoff_graph(self, builder, trade_index, phase, values):
        from graph.core import Phase
        from graph.nodes import AddNode, BasketAverageNode, GeometricBasketValueNode, SubtractNode, VanillaPayoffNode
        weights, strike = builder.tensor(self.weights), builder.tensor(self.strike)

        def payoff(geometric):
            average = builder.register(BasketAverageNode(phase, (values, weights), geometric))
            return builder.register(VanillaPayoffNode(phase, (average, strike), self.option_type))

        classical = payoff(self.basket_option_type == BasketOptionType.GEOMETRIC)
        if not self.use_variation_reduction:
            return classical
        reduction = payoff(True)
        correction = builder.register(GeometricBasketValueNode(
            Phase.STATIC, (builder.tensor(self.maturity), strike, weights), self.option_type,
        ))
        difference = builder.register(SubtractNode(phase, (classical, reduction)))
        return builder.register(AddNode(phase, (difference, correction)))

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        return builder.build_terminal_event(
            trade_index, phase, state, [self.spot_requests[(0, asset)] for asset in self.asset_ids],
            self.numeraire_requests[0], stack=True
        )

    def compute_normalized_cashflows(self, time_idx, model, resolved_requests, regression_RegressionFunction=None, state=None):
        spots = torch.stack(
            [resolved_requests[0][self.spot_requests[(0, asset_id)].handle] for asset_id in self.asset_ids],
            dim=1,
        )
        numeraire = resolved_requests[0][self.numeraire_requests[0].handle]
        normalized = self.payoff(spots, model) / numeraire
        return state, normalized.unsqueeze(1)

    def compute_pv_analytically(self, model):
        return geometric_basket_price(model, self.maturity, self.strike, self.weights, self.option_type)
