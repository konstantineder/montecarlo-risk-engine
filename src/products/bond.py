from typing import TYPE_CHECKING
from graph.core import NodeHandle, Phase

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder
    from graph.valuation import AnalyticalValuation

from common.enums import ModelRequestType
from products.product import *


class Bond(Product):
    """Fixed or floating coupon bond, optionally paying principal at maturity."""

    def __init__(self, startdate: float, maturity: float, notional: float,
                 tenor: float, pays_notional: Optional[bool] = True,
                 fixed_rate: Optional[float] = None, asset_id: str | None = None):
        super().__init__(asset_ids=[asset_id])
        if tenor <= 0:
            raise ValueError("Bond tenor must be positive.")
        self.startdate = torch.tensor([startdate], dtype=FLOAT, device=device)
        self.maturity = torch.tensor([maturity], dtype=FLOAT, device=device)
        self.notional = torch.tensor([notional], dtype=FLOAT, device=device)
        self.tenor = torch.tensor([tenor], dtype=FLOAT, device=device)
        self.fixed_rate = (None if fixed_rate is None else
                           torch.as_tensor(fixed_rate, dtype=FLOAT, device=device).reshape(1))
        self.pays_notional = pays_notional
        dates, self.reset_dates = self._schedule(startdate, maturity, tenor)
        self.payment_dates = torch.tensor(dates, dtype=FLOAT, device=device)
        self.product_timeline = self.payment_dates
        self.modeling_timeline = self.payment_dates
        self.regression_timeline = torch.tensor([], dtype=FLOAT, device=device)

    @staticmethod
    def _schedule(start, maturity, tenor):
        """Payment and floating reset dates, retaining the existing stub convention."""
        payments, resets = [], []
        date = start + tenor
        while date < maturity:
            payments.append(date)
            resets.append(date - tenor)
            date += tenor
        payments.append(maturity)
        resets.append(date - tenor)
        return payments, resets

    @staticmethod
    def _graph_accrual(builder, phase, index, dates, start):
        from graph.nodes import SubtractNode, TupleItemNode
        timeline = builder.tensor(dates)
        date = builder.register(TupleItemNode(phase, (timeline,), index))
        previous = (builder.tensor(start) if index == 0 else
                    builder.register(TupleItemNode(phase, (timeline,), index - 1)))
        return builder.register(SubtractNode(phase, (date, previous)))

    def build_cashflow_graph(self, builder: "ProductGraphBuilder", phase: Phase, event: int) -> NodeHandle:
        from graph.nodes import AddNode, DivideNode, MultiplyNode
        date = float(self.payment_dates[event])
        numeraire = builder.numeraire(phase, date)
        rate = (builder.tensor(self.fixed_rate) if self.fixed_rate is not None else
                builder.model_request(phase, ModelRequestType.LIBOR_RATE, self.get_asset_id(), date,
                                      time1=self.reset_dates[event], time2=date))
        accrual = self._graph_accrual(builder, phase, event, self.payment_dates, self.startdate)
        cashflow = builder.register(MultiplyNode(phase, (rate, accrual)))
        if self.pays_notional and event == len(self.payment_dates) - 1:
            cashflow = builder.register(AddNode(phase, (cashflow, builder.tensor(self.notional))))
        return builder.register(DivideNode(phase, (cashflow, numeraire)))

    def build_event_graph(self, builder: "ProductGraphBuilder", trade_index: int, phase: Phase,
                          event_index: int, state: NodeHandle, coefficients: NodeHandle | None) -> NodeHandle:
        from graph.nodes import EventResultNode
        cashflow = self.build_cashflow_graph(builder, phase, event_index)
        return builder.register(EventResultNode(phase, (state, cashflow)))

    def build_underlying_graph(self, builder: "ProductGraphBuilder", phase: Phase,
                               observation_date: float) -> NodeHandle:
        from graph.nodes import FixedBondValueNode, FloatingBondValueNode
        # As in the previous underlying implementation, create the remaining
        # schedule from the observation date, rather than the original start.
        dates, resets = self._schedule(observation_date, self.maturity.item(), self.tenor.item())
        notional = builder.tensor(self.notional)

        def discount(maturity):
            return builder.model_request(phase, ModelRequestType.FORWARD_RATE,
                                         self.get_asset_id(), observation_date,
                                         time1=observation_date, time2=maturity)

        if self.fixed_rate is not None:
            timeline = torch.tensor(dates, dtype=FLOAT, device=device)
            start = torch.tensor([observation_date], dtype=FLOAT, device=device)
            payments = []
            for index, date in enumerate(dates):
                payments.extend((self._graph_accrual(builder, phase, index, timeline, start), discount(date)))
            return builder.register(FixedBondValueNode(
                phase, (notional, builder.tensor(self.fixed_rate), *payments), self.pays_notional,
            ))
        discounts = tuple(discount(date) for date in [*resets, dates[-1]])
        return builder.register(FloatingBondValueNode(phase, (notional, *discounts), self.pays_notional))
