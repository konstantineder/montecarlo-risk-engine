from products.product import *
from math import pi
from request_interface.request_types import AtomicRequestType, UnderlyingRequest, AtomicRequest
from collections import defaultdict

class Bond(Product):
    """
    Bond implementation
    Supports both fixed and floating coupon payments
    Depending on product specification supports Zerobonds, Coupon bonds and floating rate notes (FRN)
    """
    graph_supported = True

    def __init__(
        self, 
        startdate    : float, # Startdate of contract
        maturity     : float, # Maturity of contract
        notional     : float, # Principal/Notional
        tenor        : float, # Tenor of coupon payments
        pays_notional: Optional[bool]=True, # Pays notional at maturity (True by default)
        fixed_rate   : Optional[float]=None, # Specifiy fixed interest rate in case of fixed coupon payments (if none floating coupons are payed)
        asset_id     : str | None = None,
    ):
        
        super().__init__(asset_ids=[asset_id])
        self.startdate = torch.tensor([startdate], dtype=FLOAT,device=device)
        self.maturity = torch.tensor([maturity], dtype=FLOAT,device=device)
        self.notional = torch.tensor([notional], dtype=FLOAT, device=device)
        self.tenor = torch.tensor([tenor], dtype=FLOAT, device=device)
        if fixed_rate is not None:
            fixed_rate = torch.tensor([fixed_rate], dtype=FLOAT, device=device)    
        self.fixed_rate = fixed_rate
        self.pays_notional=pays_notional
        self.composite_req_handle=None

        self.payment_dates = []

        # Build the payment schedule and requests
        date = startdate + tenor
        idx = 0
        
        asset_id = self.get_asset_id()
        self.atomic_requests_for_underlying: dict[tuple[int, str | None], AtomicRequest] = {}
        if fixed_rate is not None:
            while date < maturity:
                self.numeraire_requests[idx] = AtomicRequest(AtomicRequestType.NUMERAIRE, date)
                self.atomic_requests_for_underlying[(idx, asset_id)] = AtomicRequest(AtomicRequestType.FORWARD_RATE,startdate,date)
                self.payment_dates.append(date)
                date += tenor
                idx += 1

            # Final payment at maturity
            self.numeraire_requests[idx] = AtomicRequest(AtomicRequestType.NUMERAIRE, maturity)
            self.atomic_requests_for_underlying[(idx, asset_id)] = AtomicRequest(request_type=AtomicRequestType.FORWARD_RATE,time1=startdate,time2=maturity)
            self.payment_dates.append(maturity)
        else:
            while date < maturity:
                self.libor_requests[(idx, asset_id)] = AtomicRequest(AtomicRequestType.LIBOR_RATE, date - tenor, date)
                self.numeraire_requests[idx] = AtomicRequest(AtomicRequestType.NUMERAIRE, date)
                self.atomic_requests_for_underlying[(idx, asset_id)] = AtomicRequest(request_type=AtomicRequestType.FORWARD_RATE,time1=startdate,time2=date-tenor)
                self.payment_dates.append(date)
                date += tenor
                idx += 1

            # Final payment at maturity
            self.libor_requests[(idx, asset_id)] = AtomicRequest(AtomicRequestType.LIBOR_RATE, date - tenor, maturity)
            self.numeraire_requests[idx] = AtomicRequest(AtomicRequestType.NUMERAIRE, maturity)
            self.atomic_requests_for_underlying[(idx, asset_id)] = AtomicRequest(request_type=AtomicRequestType.FORWARD_RATE,time1=startdate,time2=date-tenor)
            self.atomic_requests_for_underlying[(idx + 1, asset_id)] = AtomicRequest(request_type=AtomicRequestType.FORWARD_RATE,time1=startdate,time2=maturity)
            self.payment_dates.append(maturity)

        self.payment_dates = torch.tensor(self.payment_dates, dtype=FLOAT, device=device)
        self.product_timeline = self.payment_dates
        self.modeling_timeline = self.payment_dates
        self.regression_timeline = torch.tensor([], dtype=FLOAT, device=device)

    def __eq__(self, other):
        return (
            isinstance(other, Bond) and
            torch.equal(self.startdate, other.startdate) and
            torch.equal(self.maturity, other.maturity) and
            torch.equal(self.tenor, other.tenor) and
            self.fixed_rate == other.fixed_rate and
            self.pays_notional == other.pays_notional
        )

    def __hash__(self):
        return hash((
            self.startdate.item(),
            self.maturity.item(),
            self.tenor.item(),
            self.fixed_rate,
            self.pays_notional
        ))
    
    def get_atomic_requests_for_underlying(self):
        requests=defaultdict(list)

        for label, req in self.atomic_requests_for_underlying.items():
            requests[label].append(req)

        return requests
    
    def generate_underlying_requests_for_date(self, observation_date):
        bond = Bond(
            observation_date,
            self.maturity.item(),
            self.notional.item(),
            self.tenor.item(),
            self.pays_notional,
            self.fixed_rate,
            asset_id=self.get_asset_id(),
            )
        
        return UnderlyingRequest(bond)
    
    def _graph_accrual(self, builder, phase, index, dates):
        from graph.nodes import SubtractNode, TupleItemNode
        timeline = builder.tensor(dates)
        date = builder.register(TupleItemNode(phase, (timeline,), index))
        previous = (builder.tensor(self.startdate) if index == 0 else
                    builder.register(TupleItemNode(phase, (timeline,), index - 1)))
        return builder.register(SubtractNode(phase, (date, previous)))

    def build_cashflow_graph(self, builder, phase, event):
        from graph.nodes import CouponNode, DiscountNode
        numeraire = builder.requests.atomic(phase, self.numeraire_requests[event].handle)
        rate = (builder.tensor(self.fixed_rate) if self.fixed_rate is not None else
                builder.requests.atomic(phase, self.libor_requests[(event, self.get_asset_id())].handle))
        accrual = self._graph_accrual(builder, phase, event, self.payment_dates)
        dependencies = (rate, accrual)
        if self.pays_notional and event == len(self.modeling_timeline) - 1:
            dependencies += (builder.tensor(self.notional),)
        cashflow = builder.register(CouponNode(phase, dependencies))
        return builder.register(DiscountNode(phase, (cashflow, numeraire), column=True))

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        from graph.nodes import EventResultNode
        cashflow = self.build_cashflow_graph(builder, phase, event_index)
        return builder.register(EventResultNode(phase, (state, cashflow)))

    def build_underlying_graph(self, builder, phase):
        from graph.nodes import FixedBondValueNode, FloatingBondValueNode
        if type(self) is not Bond or any(name in vars(self) for name in ("get_value", "get_value_fixed", "get_value_float")):
            return None
        notional = builder.tensor(self.notional)
        asset = self.get_asset_id()
        def discount(index):
            return builder.atomic(phase, self.atomic_requests_for_underlying[(index, asset)].handle)
        if self.fixed_rate is not None:
            payments = []
            for index in self.numeraire_requests:
                payments.extend((self._graph_accrual(builder, phase, index, self.modeling_timeline), discount(index)))
            return builder.register(FixedBondValueNode(
                phase, (notional, builder.tensor(self.fixed_rate), *payments), self.pays_notional,
            ))
        discounts = tuple(discount(index) for index in range(len(self.numeraire_requests) + 1))
        return builder.register(FloatingBondValueNode(phase, (notional, *discounts), self.pays_notional))

    def get_value(self, resolved_atomic_requests):
        if self.fixed_rate is not None:
            return self.get_value_fixed(resolved_atomic_requests)
        else:
            return self.get_value_float(resolved_atomic_requests)

    def get_value_fixed(self, resolved_atomic_requests):
        first_request = next(iter(self.atomic_requests_for_underlying.values()))
        total_cashflow = torch.zeros_like(
            resolved_atomic_requests[first_request.handle], dtype=FLOAT, device=device
        )

        prev_time=self.startdate
        asset_id = self.get_asset_id()
        for t in self.numeraire_requests.keys():
            discount_req = self.atomic_requests_for_underlying[(t, asset_id)]

            discount = resolved_atomic_requests[discount_req.handle]

            time=self.modeling_timeline[t]
            dt=time - prev_time

            total_cashflow += self.notional * self.fixed_rate * dt * discount

            prev_time=time
        
        if self.pays_notional:
            discount_req = self.atomic_requests_for_underlying[(len(self.modeling_timeline) - 1, asset_id)]
            discount = resolved_atomic_requests[discount_req.handle]
            total_cashflow += self.notional * discount

        return total_cashflow
    
    def get_value_float(self, resolved_atomic_requests: dict[tuple[int, str], list[torch.Tensor]]) -> torch.Tensor:
        first_request = next(iter(self.atomic_requests_for_underlying.values()))
        total_cashflow = torch.zeros_like(
            resolved_atomic_requests[first_request.handle], dtype=FLOAT, device=device
        )

        asset_id = self.get_asset_id()
        for t in self.numeraire_requests.keys():
            discount_req = self.atomic_requests_for_underlying[(t, asset_id)]
            discount_next_req = self.atomic_requests_for_underlying[(t+1, asset_id)]

            discount = resolved_atomic_requests[discount_req.handle]
            discount_next = resolved_atomic_requests[discount_next_req.handle]

            total_cashflow += self.notional * (discount - discount_next)

        if self.pays_notional:
            discount_req = self.atomic_requests_for_underlying[(len(self.modeling_timeline) - 1, asset_id)]
            discount = resolved_atomic_requests[discount_req.handle]
            total_cashflow += self.notional * discount

        return total_cashflow
    
    def compute_normalized_cashflows(self, time_idx, model, resolved_requests,regression_RegressionFunction=None, state=None):
        if self.fixed_rate is not None:
            return self.compute_normalized_cashflows_fixed(time_idx, model, resolved_requests,regression_RegressionFunction, state)
        else:
            return self.compute_normalized_cashflows_float(time_idx, model, resolved_requests,regression_RegressionFunction, state)
    
    def compute_normalized_cashflows_fixed(self, time_idx, model, resolved_requests,regression_RegressionFunction=None, state=None):
        numeraire= resolved_requests[0][self.numeraire_requests[time_idx].handle]

        prev_time=self.startdate
        if time_idx > 0:
            prev_time = self.payment_dates[time_idx - 1]

        dt=self.payment_dates[time_idx] - prev_time

        cashflow = self.fixed_rate * dt

        if self.pays_notional and time_idx == len(self.modeling_timeline) - 1:
            cashflow+=self.notional

        discounted_cashflow = cashflow / numeraire
        return state, discounted_cashflow.unsqueeze(1)
    
    def compute_normalized_cashflows_float(self, time_idx, model, resolved_requests,regression_RegressionFunction=None, state=None):
        libor_rate = self.get_resolved_atomic_request(
            resolved_atomic_requests=resolved_requests[0],
            request_type=AtomicRequestType.LIBOR_RATE,
            time_idx=time_idx,
            asset_id=self.get_asset_id()
        )
        
        numeraire = self.get_resolved_atomic_request(
            resolved_atomic_requests=resolved_requests[0],
            request_type=AtomicRequestType.NUMERAIRE,
            time_idx=time_idx,
        )

        prev_time=self.startdate
        if time_idx > 0:
            prev_time = self.payment_dates[time_idx - 1]

        dt=self.payment_dates[time_idx] - prev_time

        cashflow = libor_rate * dt

        if self.pays_notional and time_idx == len(self.modeling_timeline) - 1:
            cashflow+=self.notional

        discounted_cashflow = cashflow / numeraire
        return state, discounted_cashflow.unsqueeze(1)
