from __future__ import annotations

from common.packages import *
from enum import Enum
from collections import defaultdict
from numpy.typing import NDArray
from typing import Union, List, Optional, Dict, Any, Sequence
from request_interface.request_types import AtomicRequest, AtomicRequestType, UnderlyingRequest
from maths.maths import FuzzyLogicSmoothingType
from maths.regression import RegressionFunction
from models.model import Model

# Enum for option types
class OptionType(Enum):
    CALL = 1
    PUT = 2

class SettlementType(Enum):
    PHYSICAL=0
    CASH=1


class ProductFamily(Enum):
    GENERIC = "generic"
    VANILLA_TERMINAL_OPTION = "vanilla_terminal_option"
    BINARY_TERMINAL_PAYOFF = "binary_terminal_payoff"
    BASKET_TERMINAL_PAYOFF = "basket_terminal_payoff"
    ASIAN_PATH_TERMINAL = "asian_path_terminal"
    BARRIER_PATH_TERMINAL = "barrier_path_terminal"
    BERMUDAN_EXERCISE = "bermudan_exercise"
    FLEXICALL_EXERCISE = "flexicall_exercise"
    

class Product:
    """Abstract (base) class for financial products."""
    # Graph products expose their existing event formula through this interface.
    graph_supported = False
    _LEGACY_COEFFICIENTS = object()

    def supports_graph_execution(self):
        # A subclass may override a legacy payoff/event method. Require it to
        # explicitly opt in rather than silently bypassing its implementation.
        return type(self).__dict__.get("graph_supported", False)

    def build_graph(self, builder, trade_index):
        return builder.build_product(trade_index)

    def build_payoff_graph(self, builder, trade_index, phase, values):
        from graph.nodes import BoundPayoffNode
        return builder.register(BoundPayoffNode(phase, (values,), trade_index))

    def build_state_lookup_graph(self, builder, trade_index, phase, values, state, squeeze):
        from graph.nodes import BoundStateLookupNode, StateLookupNode
        if type(self).lookup_state_values is Product.lookup_state_values and "lookup_state_values" not in vars(self):
            return builder.register(StateLookupNode(phase, (values, state), squeeze))
        return builder.register(BoundStateLookupNode(phase, (values, state), trade_index, squeeze))

    def build_underlying_graph(self, builder, phase):
        """Return the value handle, or None for a legacy custom underlying."""
        return None

    def build_analytical_graph(self, builder, trade_index, phase, valuation, dependencies, date):
        from graph.valuation import BoundAnalyticalValueNode
        return builder.register(BoundAnalyticalValueNode(phase, dependencies, trade_index, valuation, date))

    def get_graph_event_requests(self, event_index):
        """Requests read by one cashflow event; custom products may override."""
        if len(self.modeling_timeline) == len(self.product_timeline):
            return (
                [request.handle for (index, _), group in self.get_atomic_requests().items()
                 if index == event_index for request in group],
                [request.get_handle() for request in self.get_underlying_requests().get(event_index, ())],
            )
        return (
            [request.handle for group in self.get_atomic_requests().values() for request in group],
            [request.get_handle() for group in self.get_underlying_requests().values() for request in group],
        )

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        return builder.build_transition(trade_index, phase, event_index, state, coefficients)

    def evaluate_graph_event(self, time_idx, model, requests, regression_function, state, coefficients):
        return self.compute_normalized_cashflows(time_idx, model, requests, regression_function, state)

    # Payoff smoothing for numerical second derivatives.
    requires_fuzzy_logic = False
    smoothing_type = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    def __init__(
        self,
        asset_ids: list[str] | None = None,
        product_id: int = 0,
        product_family: ProductFamily = ProductFamily.GENERIC,
    ):
        self.asset_ids = asset_ids if asset_ids else [""]
        self.product_id=product_id
        self.name: str | None = None
        self.product_family = product_family

        self.spot_requests: dict[tuple[int, str], AtomicRequest] = {}
        self.numeraire_requests: dict[int, AtomicRequest] = {}
        self.libor_requests: dict[tuple[int, str], AtomicRequest] = {}
        
        self.underlying_requests: dict[int, Product] = {}
        
        self.product_timeline: torch.Tensor | None = None
        self.modeling_timeline: torch.Tensor | None = None
        self.regression_timeline: torch.Tensor | None = None

        self.regression_coeffs: torch.Tensor | None = None

    # Return all atomic requests
    def get_atomic_requests(self) -> dict[tuple[int, str], list[AtomicRequest]]:
        requests: dict[tuple[int, str], list[AtomicRequest]] = defaultdict(list)

        for t, req in self.numeraire_requests.items():
            label = (t, "numeraire")
            requests[label].append(req)

        for label, req in self.spot_requests.items():
            requests[label].append(req)
            
        for label, req in self.libor_requests.items():
            requests[label].append(req)

        return requests
    
    # Return all atomic requests for a particular underlying product
    def get_atomic_requests_for_underlying(self) -> dict[tuple[int, str], list[AtomicRequest]]:
        return defaultdict(list)
    
    # Generate underlying requests at a particular date
    def generate_underlying_requests_for_date(self, observation_date: float) -> UnderlyingRequest:
        return UnderlyingRequest(Product)
    
    # Return all underlying requests of a product
    def get_underlying_requests(self) -> dict[int, list[Product]]:
        requests: dict[int, list[Product]] = defaultdict(list)
        for t, req in self.underlying_requests.items():
            requests[t].append(req)

        return requests

    def get_num_states(self):
        return 1

    def get_state_dtype(self):
        return torch.long
    
    def get_asset_id(self, id: int | None = None):
        return self.asset_ids[id] if id else self.asset_ids[0]

    def get_name(self) -> str:
        if self.name:
            return self.name
        return self.__class__.__name__

    def get_product_family(self) -> ProductFamily:
        return self.product_family
    
    def get_resolved_atomic_request(
        self, 
        resolved_atomic_requests: dict[int, torch.Tensor] | Sequence[torch.Tensor],
        request_type: AtomicRequestType,
        time_idx: int, 
        asset_id: str | None = None,
    ) -> torch.Tensor:
        def lookup(handle: int) -> torch.Tensor:
            if isinstance(resolved_atomic_requests, dict):
                return resolved_atomic_requests.get(handle)
            return resolved_atomic_requests[handle]
        
        if request_type == AtomicRequestType.NUMERAIRE:
            key = time_idx
            handle = self.numeraire_requests.get(key).handle
            return lookup(handle)
        if request_type == AtomicRequestType.SPOT:
            key = (time_idx, asset_id)
            handle = self.spot_requests.get(key).handle
            return lookup(handle)
        if request_type == AtomicRequestType.LIBOR_RATE:
            key = (time_idx, asset_id)
            handle = self.libor_requests.get(key).handle
            return lookup(handle)
        if request_type == AtomicRequestType.FORWARD_RATE:
            key = (time_idx, asset_id)
            handle = self.libor_requests.get(key).handle
            return lookup(handle)
    
    def _allocate_regression_coeffs(self, regression_function: RegressionFunction):
        num_time_points = len(self.regression_timeline) 
        num_states = self.get_num_states()
        degree = regression_function.get_degree()

        self.regression_coeffs = torch.zeros(
            (num_time_points, num_states, degree),
            dtype=FLOAT,
            device=device,
        )

    def get_initial_state(self):
        return 0

    def lookup_state_values(
        self,
        values_by_state: torch.Tensor,
        state_matrix: torch.Tensor,
    ) -> torch.Tensor:
        return values_by_state.gather(dim=1, index=state_matrix.long())

    def evaluate_regression_grid(
        self,
        explanatory: torch.Tensor,
        regression_function: RegressionFunction,
        time_idx: int | None = None,
        coeffs_all_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if coeffs_all_states is None:
            coeffs_all_states = self.regression_coeffs[time_idx]

        A = regression_function.get_regression_matrix(explanatory)
        return A @ coeffs_all_states.transpose(0, 1)

    def compute_continuation_values(
        self,
        explanatory: torch.Tensor,
        regression_function: RegressionFunction,
        state_matrix: torch.Tensor,
        time_idx: int | None = None,
        coeffs_all_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values_by_state = self.evaluate_regression_grid(
            explanatory=explanatory,
            regression_function=regression_function,
            time_idx=time_idx,
            coeffs_all_states=coeffs_all_states,
        )
        return self.lookup_state_values(values_by_state, state_matrix)

    # Abstract method to compute the payoff for the specific product 
    def compute_payoff(self, paths, model):
        raise NotImplementedError
    
    def compute_normalized_cashflows(
        self,
        time_idx: int,
        model: Model,
        resolved_requests: list,
        regression_function: RegressionFunction,
        state_matrix: torch.Tensor | None = None,
    ):
        raise NotImplementedError

    # Abstract method to compute the pv using an analytic formula  
    def compute_pv_analytically(self, model: Model) -> torch.Tensor:
        raise NotImplementedError

    def supports_analytic_pv(self, model: Model) -> bool:
        return False

    def supports_analytic_exposure(self, model: Model) -> bool:
        return False

    def compute_discounted_exposure_analytically(
        self,
        exposure_time: torch.Tensor,
        spot: torch.Tensor,
        numeraire: torch.Tensor,
        model: Model,
    ) -> torch.Tensor:
        raise NotImplementedError










    
