from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation

from products.product import *
import numpy as np
from collections import defaultdict

class BermudanOption(Product):
    """
    Bermudan option implementation
    Payoff depends on specification of the underlying
    Current product classes supported for underlying: Equity, Bond and Swap
    """

    def __init__(
        self, 
        underlying     : Product, 
        exercise_dates : Union[Sequence[float], NDArray], 
        strike         : float, 
        option_type    : OptionType,
        asset_id       : str | None = None,
    ):
        
        super().__init__(
            asset_ids=[asset_id],
            product_family=ProductFamily.BERMUDAN_EXERCISE,
        )
        self.strike = torch.tensor([strike], dtype=FLOAT, device=device)
        self.option_type = option_type
        self.product_timeline = torch.tensor(exercise_dates, dtype=FLOAT, device=device)
        self.modeling_timeline = self.product_timeline
        self.regression_timeline = self.product_timeline
        self.num_exercise_rights = 1

        self.underlying = underlying

    def build_event_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                          event_index: int, state: NodeHandle, coefficients: NodeHandle | None) -> NodeHandle:
        from products.graph_helpers import discrete_exercise_event
        return discrete_exercise_event(
            builder, phase, float(self.product_timeline[event_index]), state, coefficients,
            self.strike, self.option_type, self.underlying, self.get_asset_id(),
        )

    def get_num_states(self):
        return 2
    
    def get_initial_state(self):
        return 1

    def payoff(self, spots, model):
        zero = torch.tensor([0.0], device=device)
        if self.option_type == OptionType.CALL:
            return torch.maximum(spots - self.strike, zero)
        else:
            return torch.maximum(self.strike - spots, zero)

class AmericanOption(BermudanOption):

    def __init__(
        self, 
        underlying, 
        maturity, 
        num_exercise_dates, 
        strike, 
        option_type, 
        asset_id: str | None = None
    ):
        exercise_dates=np.linspace(0.,maturity,num_exercise_dates) if num_exercise_dates>1 else [maturity]
        super().__init__(
            underlying=underlying, 
            exercise_dates=exercise_dates,
            strike=strike,
            option_type=option_type,
            asset_id=asset_id
            )
