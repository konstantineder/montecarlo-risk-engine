"""Pathwise and LSM nodes, independent of graph construction."""
from dataclasses import dataclass
from typing import ClassVar

import torch

from common.packages import FLOAT, device
from graph.core import Node
from maths.maths import FuzzyLogicSmoothingType
from products.product import OptionType
from products.storage_kernel import StorageStep, interpolate_state_values
from products.valuation_kernels import (
    vanilla_payoff, binary_payoff, basket_average, geometric_basket_price, discrete_exercise_step,
)


@dataclass(frozen=True)
class ZeroNode(Node):
    shape: tuple[int, ...] = ()
    path_axis: int | None = 0
    pre_legacy_precision: bool = False

    def evaluate(self, inputs, context):
        shape = list(self.shape)
        if self.path_axis is not None:
            shape.insert(self.path_axis, context.path_count(self.phase))
        dtype = torch.get_default_dtype() if self.pre_legacy_precision else FLOAT
        return torch.zeros(shape, dtype=dtype, device=device)


@dataclass(frozen=True)
class InitialStateNode(Node):
    num_states: int = 1
    dtype: torch.dtype = torch.long
    initial_state: int | float = 0
    all_states: bool = False

    def evaluate(self, inputs, context):
        n = context.path_count(self.phase)
        if self.all_states:
            return torch.arange(self.num_states, dtype=self.dtype, device=device).expand(n, -1).clone()
        return torch.full((n, 1), self.initial_state, dtype=self.dtype, device=device)


@dataclass(frozen=True)
class StateTransitionNode(Node):
    """Compatibility boundary for existing product-specific cashflow formulas."""
    deduplicate: ClassVar[bool] = False
    trade: int = 0
    event: int = 0
    atomic_handles: tuple[int, ...] = ()
    composite_handles: tuple[int, ...] = ()
    has_coefficients: bool = False

    def evaluate(self, inputs, context):
        state = inputs[0]
        offset = 1
        coefficients = inputs[offset] if self.has_coefficients else None
        offset += int(self.has_coefficients)
        split = offset + len(self.atomic_handles)
        resolved = [
            dict(zip(self.atomic_handles, inputs[offset:split])),
            dict(zip(self.composite_handles, inputs[split:])),
        ]
        return context.products[self.trade].evaluate_graph_event(
            self.event, context.model, resolved, context.regression_function, state, coefficients
        )


@dataclass(frozen=True)
class VanillaPayoffNode(Node):
    option_type: OptionType = OptionType.CALL
    eps: float | None = None
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    def evaluate(self, inputs, context):
        spot, strike = inputs
        return vanilla_payoff(spot, strike, self.option_type, self.eps, self.smoothing_type)


@dataclass(frozen=True)
class BinaryPayoffNode(Node):
    option_type: OptionType = OptionType.CALL
    eps: float = 1.0
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    def evaluate(self, inputs, context):
        spot, strike, amount = inputs
        return binary_payoff(spot, strike, amount, self.option_type, self.eps, self.smoothing_type)


@dataclass(frozen=True)
class BasketAverageNode(Node):
    geometric: bool = False

    def evaluate(self, inputs, context):
        return basket_average(*inputs, self.geometric)


@dataclass(frozen=True)
class GeometricBasketValueNode(Node):
    option_type: OptionType = OptionType.CALL

    def evaluate(self, inputs, context):
        return geometric_basket_price(context.model, *inputs, self.option_type)


@dataclass(frozen=True)
class BarrierPayoffNode(Node):
    option_type: OptionType = OptionType.CALL
    barrier_type1: object = None
    barrier_type2: object = None

    def evaluate(self, inputs, context):
        from products.barrier_option import BarrierOption

        paths, strike, barrier1, *second = inputs
        return BarrierOption._compute_payoff_without_brownian_bridge_from_payload(
            paths, strike, self.option_type, barrier1, self.barrier_type1,
            second[0] if second else None, self.barrier_type2,
        )


@dataclass(frozen=True)
class BrownianBridgePayoffNode(Node):
    """Consumes its stream: registering the same operation twice is not CSE."""
    deduplicate: ClassVar[bool] = False
    option_type: OptionType = OptionType.CALL
    barrier_type1: object = None
    barrier_type2: object = None

    def evaluate(self, inputs, context):
        from products.barrier_option import BarrierOption

        paths, maturity, strike, barrier1, rng, *second = inputs
        return BarrierOption._compute_payoff_with_brownian_bridge_from_payload(
            paths, context.model, maturity, strike, self.option_type, barrier1,
            self.barrier_type1, rng, second[0] if second else None, self.barrier_type2,
        )


@dataclass(frozen=True)
class BoundPayoffNode(Node):
    """Compatibility for user-defined payoff implementations."""
    deduplicate: ClassVar[bool] = False
    trade: int = 0

    def evaluate(self, inputs, context):
        return context.products[self.trade].payoff(inputs[0], context.model)


@dataclass(frozen=True)
class DiscreteExerciseNode(Node):
    option_type: OptionType = OptionType.CALL
    compare_exercised_continuation: bool = False

    def evaluate(self, inputs, context):
        state, spot, numeraire, strike, *regression = inputs
        basis, coefficients = regression if regression else (None, None)
        return discrete_exercise_step(
            spot, strike, self.option_type, state, numeraire, basis, coefficients,
            compare_exercised_continuation=self.compare_exercised_continuation,
        )


@dataclass(frozen=True)
class StorageStepNode(Node):
    config: StorageStep | None = None

    def evaluate(self, inputs, context):
        state, spot, numeraire, *continuation = inputs
        return self.config.evaluate(state, spot, numeraire, continuation[0] if continuation else None)


@dataclass(frozen=True)
class SubtractNode(Node):
    def evaluate(self, inputs, context):
        left, right = inputs
        return left - right


@dataclass(frozen=True)
class CouponNode(Node):
    def evaluate(self, inputs, context):
        rate, accrual, *notional = inputs
        cashflow = rate * accrual
        return cashflow + notional[0] if notional else cashflow


@dataclass(frozen=True)
class FixedBondValueNode(Node):
    pays_notional: bool = True

    def evaluate(self, inputs, context):
        notional, rate, *payments = inputs
        total = torch.zeros_like(payments[1], dtype=FLOAT, device=device)
        for accrual, discount in zip(payments[::2], payments[1::2]):
            total += notional * rate * accrual * discount
        if self.pays_notional:
            total += notional * payments[-1]
        return total


@dataclass(frozen=True)
class FloatingBondValueNode(Node):
    pays_notional: bool = True

    def evaluate(self, inputs, context):
        notional, *discounts = inputs
        total = torch.zeros_like(discounts[0], dtype=FLOAT, device=device)
        for left, right in zip(discounts, discounts[1:]):
            total += notional * (left - right)
        if self.pays_notional:
            # Preserve the legacy floating-bond valuation convention.
            total += notional * discounts[-2]
        return total


@dataclass(frozen=True)
class PathMatrixNode(Node):
    def evaluate(self, inputs, context):
        return torch.stack(inputs, dim=1)


@dataclass(frozen=True)
class PathAverageNode(Node):
    geometric: bool = False

    def evaluate(self, inputs, context):
        paths = inputs[0]
        if self.geometric:
            return torch.exp(torch.mean(torch.log(paths + 1e-10), dim=1))
        return torch.mean(paths, dim=1)


@dataclass(frozen=True)
class DiscountNode(Node):
    column: bool = False

    def evaluate(self, inputs, context):
        value, numeraire = inputs
        result = value / numeraire
        return result.unsqueeze(1) if self.column else result


@dataclass(frozen=True)
class EventResultNode(Node):
    def evaluate(self, inputs, context):
        return inputs


@dataclass(frozen=True)
class TupleItemNode(Node):
    index: int = 0

    def evaluate(self, inputs, context):
        return inputs[0][self.index]


@dataclass(frozen=True)
class CashflowColumnNode(Node):
    def evaluate(self, inputs, context):
        return inputs[0][:, 0]


@dataclass(frozen=True)
class AddNode(Node):
    preserve_left_dtype: bool = False

    def evaluate(self, inputs, context):
        left, right = inputs
        if self.preserve_left_dtype:
            # The frozen legacy LSM benchmark accumulates PRE cashflows in
            # default precision, even when the path tensors are float64.
            result = left.clone()
            result += right
            return result
        return left + right


@dataclass(frozen=True)
class MultiplicityNode(Node):
    """Multiple positions referencing the same valued pathwise primitive."""
    count: int = 1

    def evaluate(self, inputs, context):
        return inputs[0] * self.count


@dataclass(frozen=True)
class StackNode(Node):
    def evaluate(self, inputs, context):
        return torch.stack(inputs, dim=0)


@dataclass(frozen=True)
class RegressionBasisNode(Node):
    def evaluate(self, inputs, context):
        return context.regression_function.get_regression_matrix(inputs[0])


@dataclass(frozen=True)
class RegressionTargetNode(Node):
    def evaluate(self, inputs, context):
        cashflows, numeraire = inputs
        return numeraire.unsqueeze(1) * cashflows


@dataclass(frozen=True)
class RegressionNode(Node):
    def evaluate(self, inputs, context):
        basis, target = inputs
        return torch.linalg.lstsq(basis, target).solution.transpose(0, 1).contiguous().to(FLOAT)


@dataclass(frozen=True)
class ContinuationNode(Node):
    def evaluate(self, inputs, context):
        basis, coefficients = inputs
        return basis @ coefficients.transpose(0, 1)


@dataclass(frozen=True)
class StateLookupNode(Node):
    squeeze: bool = False

    def evaluate(self, inputs, context):
        values, state = inputs
        result = values.gather(dim=1, index=state.long())
        return result.squeeze(1) if self.squeeze else result


@dataclass(frozen=True)
class InterpolatedStateLookupNode(Node):
    num_states: int = 1
    squeeze: bool = False

    def evaluate(self, inputs, context):
        values, state = inputs
        result = interpolate_state_values(values, state, self.num_states)
        return result.squeeze(1) if self.squeeze else result


@dataclass(frozen=True)
class BoundStateLookupNode(Node):
    deduplicate: ClassVar[bool] = False
    trade: int = 0
    squeeze: bool = False

    def evaluate(self, inputs, context):
        result = context.products[self.trade].lookup_state_values(*inputs)
        return result.squeeze(1) if self.squeeze else result


@dataclass(frozen=True)
class CollateralNode(Node):
    netting_set: int = 0

    def evaluate(self, inputs, context):
        plan = context.controller.execution_plan
        return context.netting_sets[self.netting_set].compute_unsecured_exposure_profiles(
            inputs[0],
            torch.tensor(plan.exposure_dates, dtype=FLOAT, device=device),
            torch.tensor(plan.reporting_indices, dtype=torch.long, device=device),
            torch.tensor(plan.delayed_indices[self.netting_set], dtype=torch.long, device=device),
        )
