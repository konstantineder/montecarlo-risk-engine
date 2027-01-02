from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation

from products.product import *
from products.bond import Bond
from collections import defaultdict
from typing import Union, List, Optional
from models.model import Model

class IRSType(Enum):
    PAYER = 0
    RECEIVER = 1

class InterestRateSwap(Product):
    """
    Plain Vanilla Interest Rate Swap
    """

    def __init__(
        self, 
        startdate   : float, # Startdate of the contract
        enddate     : float, # Maturity of the contract
        notional    : float, # Notional (currently for both fixed and floating leg)
        fixed_rate  : float, # Fixed rate for fixed leg
        tenor_fixed : float, # Tenor for fixed rate coupon payments
        tenor_float : float, # Tenor for floating coupon payments
        irs_type    : IRSType, # Specification of type of payment received (Receiver if fixed payment is received else Payer)
        asset_id    : str | None = None,
    ):
        
        super().__init__(asset_ids=[asset_id])
        self.startdate = startdate
        self.enddate = enddate
        self.notional = notional
        self.fixed_rate = fixed_rate
        self.tenor_fixed = tenor_fixed
        self.tenor_float = tenor_float
        self.irs_type = irs_type

        self.fixed_leg = Bond(
            startdate=startdate,
            maturity=enddate,
            notional=notional,
            tenor=tenor_fixed,
            pays_notional=False,
            fixed_rate=fixed_rate,
            asset_id=asset_id,
        )
        
        self.floating_leg = Bond(
            startdate=startdate,
            maturity=enddate,
            notional=notional,
            pays_notional=False,
            tenor=tenor_float,
            asset_id=asset_id,
        )

        fixed_times = {float(t.item()) for t in self.fixed_leg.modeling_timeline}
        float_times = {float(t.item()) for t in self.floating_leg.modeling_timeline}
        all_times = sorted(fixed_times.union(float_times))
        self.product_timeline = torch.tensor(all_times, dtype=FLOAT)
        self.modeling_timeline = self.product_timeline

        self.regression_timeline = torch.tensor([], dtype=FLOAT, device=device)

    def build_underlying_graph(self, builder: "ProductGraphBuilder", phase: Phase,
                               observation_date: float) -> NodeHandle:
        from graph.nodes import SubtractNode
        fixed = self.fixed_leg.build_underlying_graph(builder, phase, observation_date)
        floating = self.floating_leg.build_underlying_graph(builder, phase, observation_date)
        dependencies = (floating, fixed) if self.irs_type == IRSType.PAYER else (fixed, floating)
        return builder.register(SubtractNode(phase, dependencies))

    def build_event_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                          event_index: int, state: NodeHandle, coefficients: NodeHandle | None) -> NodeHandle:
        from graph.nodes import EventResultNode, SubtractNode, ZeroNode
        time = self.modeling_timeline[event_index]

        def leg_value(leg):
            matches = (leg.modeling_timeline == time).nonzero(as_tuple=True)[0]
            if len(matches):
                return leg.build_cashflow_graph(builder, phase, int(matches[0]))
            return builder.register(ZeroNode(phase, shape=(1,)))

        fixed, floating = leg_value(self.fixed_leg), leg_value(self.floating_leg)
        dependencies = (floating, fixed) if self.irs_type == IRSType.PAYER else (fixed, floating)
        cashflow = builder.register(SubtractNode(phase, dependencies))
        return builder.register(EventResultNode(phase, (state, cashflow)))
