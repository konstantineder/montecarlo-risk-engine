from __future__ import annotations

from common.packages import *
from enum import Enum
from numpy.typing import NDArray
from typing import Union, List, Optional, Dict, Any, Sequence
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

    def build_graph(self, builder, trade_index):
        return builder.build_product(trade_index)

    def build_payoff_graph(self, builder, trade_index, phase, values):
        raise NotImplementedError(f"{type(self).__name__} must implement its payoff graph.")

    def build_state_lookup_graph(self, builder, trade_index, phase, values, state, squeeze):
        from graph.nodes import StateLookupNode
        return builder.register(StateLookupNode(phase, (values, state), squeeze))

    def build_underlying_graph(self, builder, phase, observation_date):
        raise NotImplementedError(f"{type(self).__name__} must implement its underlying graph.")

    def build_analytical_graph(self, builder, trade_index, phase, valuation, dependencies, date):
        raise NotImplementedError(f"{type(self).__name__} must implement its analytical graph.")

    def build_event_graph(self, builder, trade_index, phase, event_index, state, coefficients):
        raise NotImplementedError(f"{type(self).__name__} must implement its event graph.")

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

        self.product_timeline: torch.Tensor | None = None
        self.modeling_timeline: torch.Tensor | None = None
        self.regression_timeline: torch.Tensor | None = None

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

    def get_initial_state(self):
        return 0

    def lookup_state_values(
        self,
        values_by_state: torch.Tensor,
        state_matrix: torch.Tensor,
    ) -> torch.Tensor:
        return values_by_state.gather(dim=1, index=state_matrix.long())

    # Abstract method to compute the payoff for the specific product 
    def compute_payoff(self, paths, model):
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
