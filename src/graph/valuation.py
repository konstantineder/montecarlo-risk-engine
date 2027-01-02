"""Valuation policy is distinct from the numerical path simulation scheme."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, TYPE_CHECKING

import torch

from common.packages import FLOAT, device
from common.enums import ValuationMode
from graph.core import Node, NodeHandle, Phase
from models.model_config import ModelConfig
from models.model import Model
from products.product import OptionType
from products.valuation_kernels import (
    black_scholes_spot_volatility, black_scholes_price, binary_black_scholes_price,
)

if TYPE_CHECKING:
    from execution.context import RunContext
    from graph.product_graph import ProductGraphBuilder
    from products.product import Product

def analytical_model(model: Model, asset_id: str | None) -> Model | None:
    """Resolve the configured model; reject inconsistent discounting roles.

    A formula for a given asset is not necessarily valid under a different
    stochastic numeraire. Until a strategy explicitly supports such cases we
    conservatively require the same configured model for both roles.
    """
    if not isinstance(model, ModelConfig):
        return model
    index = model.id_to_model.get(asset_id)
    if index is None or any(model.id_to_model.get(role) != index for role in ("discount", "numeraire")):
        return None
    return model.models[index]


@dataclass(frozen=True)
class AnalyticalValuation(ABC):
    """Stateless strategy used by the same AnalyticalValueNode for every model."""

    def supports(self, product: "Product", model: Model) -> bool:
        model = analytical_model(model, product.get_asset_id())
        return model is not None and self.supports_model(product, model)

    @abstractmethod
    def supports_model(self, product: "Product", model: Model) -> bool:
        ...

    def build_graph(self, builder: "ProductGraphBuilder", trade: int, phase: Phase,
                    dependencies: tuple[NodeHandle, ...] = (), date: float | None = None) -> NodeHandle:
        product = builder.products[trade]
        return product.build_analytical_graph(builder, trade, phase, self, dependencies, date)


@dataclass(frozen=True)
class AnalyticalPV(AnalyticalValuation):
    def supports_model(self, product: "Product", model: Model) -> bool:
        return product.supports_analytic_pv(model)


@dataclass(frozen=True)
class AnalyticalExposure(AnalyticalValuation):
    def supports_model(self, product: "Product", model: Model) -> bool:
        return product.supports_analytic_exposure(model)

class AnalyticalFormula(Protocol):
    """Stateless analytical operation over explicit model and contract inputs."""

    def evaluate(self, model: Model, asset_id: str | None, inputs: tuple[torch.Tensor, ...],
                 date: float | None) -> torch.Tensor: ...


@dataclass(frozen=True)
class VanillaAnalyticalFormula:
    option_type: OptionType

    def evaluate(self, model: Model, asset_id: str | None, inputs: tuple[torch.Tensor, ...],
                 date: float | None) -> torch.Tensor:
        initial_spot, sigma = black_scholes_spot_volatility(model, asset_id)
        rate = model.get_rate()
        if date is None:
            strike, maturity = inputs
            return black_scholes_price(initial_spot, rate, sigma, maturity, strike, self.option_type).squeeze()

        spot, numeraire, strike, maturity = inputs
        remaining = maturity - torch.tensor(date, dtype=FLOAT, device=device)
        if float(remaining.item()) <= 0.0:
            return torch.zeros_like(spot)
        value = black_scholes_price(spot, rate, sigma, remaining, strike, self.option_type)
        return value / numeraire


@dataclass(frozen=True)
class BinaryAnalyticalFormula:
    option_type: OptionType

    def evaluate(self, model: Model, asset_id: str | None, inputs: tuple[torch.Tensor, ...],
                 date: float | None) -> torch.Tensor:
        maturity, strike, amount = inputs
        return binary_black_scholes_price(model, maturity, strike, amount, self.option_type).squeeze()


@dataclass(frozen=True)
class AnalyticalValueNode(Node):
    formula: AnalyticalFormula | None = None
    asset_id: str | None = None
    date: float | None = None

    def evaluate(self, inputs: tuple[torch.Tensor, ...], context: "RunContext") -> torch.Tensor:
        model = analytical_model(context.model, self.asset_id)
        if model is None or self.formula is None:
            raise ValueError("AnalyticalValueNode requires a supported model and formula.")
        return self.formula.evaluate(model, self.asset_id, inputs, self.date)
