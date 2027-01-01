from products.product import *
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
        date = float(self.product_timeline[event_index])
        spots = tuple(builder.spot(phase, asset, date) for asset in self.asset_ids)
        return builder.build_terminal_event(trade_index, phase, state, spots,
                                            builder.numeraire(phase, date), stack=True)

    def compute_pv_analytically(self, model):
        return geometric_basket_price(model, self.maturity, self.strike, self.weights, self.option_type)
