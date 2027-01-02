"""Shared composition rules for product event and payoff subgraphs."""
from typing import TYPE_CHECKING

import torch

from common.packages import FLOAT, device
from graph.core import NodeHandle, Phase
from graph.nodes import (
    DiscreteExerciseNode, DivideNode, EventResultNode, MaximumNode,
    RegressionBasisNode, SubtractNode,
)
from maths.maths import FuzzyLogicSmoothingType
from products.product import OptionType, Product

if TYPE_CHECKING:
    from graph.product_graph import ProductGraphBuilder


def vanilla_payoff_graph(
    builder: "ProductGraphBuilder", phase: Phase, spot: NodeHandle,
    strike: NodeHandle, option_type: OptionType, eps: float | None = None,
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR,
) -> NodeHandle:
    operands = (spot, strike) if option_type == OptionType.CALL else (strike, spot)
    intrinsic = builder.register(SubtractNode(phase, operands))
    zero = builder.tensor(torch.zeros((), dtype=FLOAT, device=device))
    return builder.register(MaximumNode(phase, (intrinsic, zero), eps, smoothing_type))


def discounted_event(
    builder: "ProductGraphBuilder", phase: Phase, state: NodeHandle,
    payoff: NodeHandle, numeraire: NodeHandle,
) -> NodeHandle:
    cashflows = builder.register(DivideNode(phase, (payoff, numeraire)))
    return builder.register(EventResultNode(phase, (state, cashflows)))


def discrete_exercise_event(
    builder: "ProductGraphBuilder", phase: Phase, date: float, state: NodeHandle,
    coefficients: NodeHandle | None, strike: torch.Tensor, option_type: OptionType,
    underlying: Product, regression_asset: str | None,
    *, compare_exercised_continuation: bool = False,
) -> NodeHandle:
    """Shared Bermudan/FlexiCall transition with product-supplied contract inputs."""
    spot = underlying.build_underlying_graph(builder, phase, date)
    numeraire = builder.numeraire(phase, date)
    dependencies = (state, spot, numeraire, builder.tensor(strike))
    if coefficients is not None:
        explanatory = builder.spot(phase, regression_asset, date)
        basis = builder.register(RegressionBasisNode(phase, (explanatory,)))
        dependencies += (basis, coefficients)
    return builder.register(DiscreteExerciseNode(
        phase, dependencies, option_type, compare_exercised_continuation,
    ))
