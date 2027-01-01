"""Valuation policy is distinct from the numerical path simulation scheme."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Protocol

import torch

from common.packages import FLOAT, device
from common.enums import ExecutionMode, ValuationMode
from graph.core import Node
from models.model_config import ModelConfig
from products.product import OptionType
from products.valuation_kernels import (
    black_scholes_spot_volatility, black_scholes_price, binary_black_scholes_price,
)


def analytical_model(model, asset_id):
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

    def supports(self, product, model):
        model = analytical_model(model, product.get_asset_id())
        return model is not None and self.supports_model(product, model)

    @abstractmethod
    def supports_model(self, product, model):
        ...

    def build_graph(self, builder, trade, phase, dependencies=(), date=None):
        product = builder.products[trade]
        if any(callable(value) for value in vars(product).values()):
            return builder.register(BoundAnalyticalValueNode(phase, dependencies, trade, self, date))
        return product.build_analytical_graph(builder, trade, phase, self, dependencies, date)

    @abstractmethod
    def evaluate(self, product, model, inputs, date):
        ...


@dataclass(frozen=True)
class AnalyticalPV(AnalyticalValuation):
    def supports_model(self, product, model):
        return product.supports_analytic_pv(model)

    def evaluate(self, product, model, inputs, date):
        return product.compute_pv_analytically(model).squeeze()


@dataclass(frozen=True)
class AnalyticalExposure(AnalyticalValuation):
    def supports_model(self, product, model):
        return product.supports_analytic_exposure(model)

    def evaluate(self, product, model, inputs, date):
        spot, numeraire = inputs
        return product.compute_discounted_exposure_analytically(
            torch.tensor(date, dtype=FLOAT, device=device), spot, numeraire, model
        )


class AnalyticalFormula(Protocol):
    """Stateless analytical operation over explicit model and contract inputs."""

    def evaluate(self, model, asset_id, inputs, date): ...


@dataclass(frozen=True)
class VanillaAnalyticalFormula:
    option_type: OptionType

    def evaluate(self, model, asset_id, inputs, date):
        initial_spot, sigma = black_scholes_spot_volatility(model, asset_id)
        rate = model.get_rate()
        if date is None:
            strike, maturity = inputs
            return black_scholes_price(initial_spot, rate, sigma, maturity, strike, self.option_type).squeeze()

        spot, numeraire, strike, maturity = inputs
        remaining = maturity - torch.tensor(date, dtype=FLOAT, device=device)
        if float(remaining.item()) <= 0.0:
            return torch.zeros_like(spot.reshape(-1))
        value = black_scholes_price(spot.reshape(-1), rate, sigma, remaining, strike, self.option_type)
        return value / numeraire.reshape(-1)


@dataclass(frozen=True)
class BinaryAnalyticalFormula:
    option_type: OptionType

    def evaluate(self, model, asset_id, inputs, date):
        maturity, strike, amount = inputs
        return binary_black_scholes_price(model, maturity, strike, amount, self.option_type).squeeze()


@dataclass(frozen=True)
class AnalyticalValueNode(Node):
    formula: AnalyticalFormula | None = None
    asset_id: str | None = None
    date: float | None = None

    def evaluate(self, inputs, context):
        model = analytical_model(context.model, self.asset_id)
        return self.formula.evaluate(model, self.asset_id, inputs, self.date)


@dataclass(frozen=True)
class BoundAnalyticalValueNode(Node):
    """Legacy analytical callback for custom products without an explicit graph."""
    deduplicate: ClassVar[bool] = False
    trade: int = 0
    valuation: AnalyticalValuation | None = None
    date: float | None = None

    def evaluate(self, inputs, context):
        product = context.products[self.trade]
        model = analytical_model(context.model, product.get_asset_id())
        return self.valuation.evaluate(product, model, inputs, self.date)
