"""Pathwise and LSM nodes, independent of graph construction."""
from dataclasses import dataclass
from typing import ClassVar, TYPE_CHECKING

import numpy as np

import torch

from common.packages import FLOAT, device
from graph.core import Node, NodeHandle
from maths.maths import FuzzyLogicSmoothingType, fuzzy_max, fuzzy_min, compute_degree_of_truth
from products.product import OptionType
from products.storage_kernel import StorageStep, interpolate_state_values
from products.valuation_kernels import (
    geometric_basket_price, discrete_exercise_step,
)


if TYPE_CHECKING:
    from execution.context import RunContext
    from products.barrier_option import BarrierOptionType

TensorInputs = tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class ZeroNode(Node):
    shape: tuple[int, ...] = ()
    path_axis: int | None = 0
    use_default_dtype: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        shape = list(self.shape)
        if self.path_axis is not None:
            shape.insert(self.path_axis, context.path_count(self.phase))
        dtype = torch.get_default_dtype() if self.use_default_dtype else FLOAT
        return torch.zeros(shape, dtype=dtype, device=device)


@dataclass(frozen=True)
class InitialStateNode(Node):
    num_states: int = 1
    dtype: torch.dtype = torch.long
    initial_state: int | float = 0
    all_states: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        n = context.path_count(self.phase)
        if self.all_states:
            return torch.arange(self.num_states, dtype=self.dtype, device=device).expand(n, -1).clone()
        return torch.full((n, 1), self.initial_state, dtype=self.dtype, device=device)


@dataclass(frozen=True)
class MaximumNode(Node):
    eps: float | None = None
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR
    prefer_right_on_tie: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        left, right = inputs
        if self.eps is not None:
            return right + fuzzy_max(left - right, self.eps, self.smoothing_type)
        if self.prefer_right_on_tie:
            # Positive exposure historically has the ReLU derivative at zero.
            return torch.where(left > right, left, right)
        return torch.maximum(left, right)


@dataclass(frozen=True)
class MinimumNode(Node):
    eps: float | None = None
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR
    prefer_right_on_tie: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        left, right = inputs
        if self.eps is not None:
            return right + fuzzy_min(left - right, self.eps, self.smoothing_type)
        if self.prefer_right_on_tie:
            return torch.where(left < right, left, right)
        return torch.minimum(left, right)


@dataclass(frozen=True)
class WhereNode(Node):
    """Select on a boolean condition or on the sign of a numeric score."""
    eps: float | None = None
    smoothing_type: FuzzyLogicSmoothingType = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        score, left, right = inputs
        if self.eps is None:
            condition = score if score.dtype == torch.bool else score > 0
            return torch.where(condition, left, right)
        if not score.is_floating_point():
            raise ValueError("A smoothed WhereNode requires a floating-point score.")
        weight = compute_degree_of_truth(score, self.eps, smoothing_type=self.smoothing_type)
        return weight * left + (1 - weight) * right


@dataclass(frozen=True)
class GreaterThanNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        left, right = inputs
        return left > right


@dataclass(frozen=True)
class GeometricBasketValueNode(Node):
    option_type: OptionType = OptionType.CALL

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return geometric_basket_price(context.model, *inputs, self.option_type)


@dataclass(frozen=True)
class BarrierPayoffNode(Node):
    option_type: OptionType = OptionType.CALL
    barrier_type1: "BarrierOptionType | None" = None
    barrier_type2: "BarrierOptionType | None" = None

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        from products.barrier_option import BarrierOption

        paths, strike, barrier1, *second = inputs
        return BarrierOption._compute_payoff_without_brownian_bridge_from_payload(
            paths, strike, self.option_type, barrier1, self.barrier_type1,
            second[0] if second else None, self.barrier_type2,
        ).reshape(-1, 1)


@dataclass(frozen=True)
class BrownianBridgePayoffNode(Node):
    """Consumes its stream: registering the same operation twice is not CSE."""
    deduplicate: ClassVar[bool] = False
    option_type: OptionType = OptionType.CALL
    barrier_type1: "BarrierOptionType | None" = None
    barrier_type2: "BarrierOptionType | None" = None

    def evaluate(self, inputs: tuple[torch.Tensor | np.random.Generator, ...], context: "RunContext") -> torch.Tensor:
        from products.barrier_option import BarrierOption

        paths, maturity, strike, barrier1, rng, *second = inputs
        return BarrierOption._compute_payoff_with_brownian_bridge_from_payload(
            paths, context.model, maturity, strike, self.option_type, barrier1,
            self.barrier_type1, rng, second[0] if second else None, self.barrier_type2,
        ).reshape(-1, 1)


@dataclass(frozen=True)
class DiscreteExerciseNode(Node):
    option_type: OptionType = OptionType.CALL
    compare_exercised_continuation: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> tuple[torch.Tensor, torch.Tensor]:
        state, spot, numeraire, strike, *regression = inputs
        basis, coefficients = regression if regression else (None, None)
        return discrete_exercise_step(
            spot, strike, self.option_type, state, numeraire, basis, coefficients,
            compare_exercised_continuation=self.compare_exercised_continuation,
        )


@dataclass(frozen=True)
class StorageStepNode(Node):
    config: StorageStep | None = None

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> tuple[torch.Tensor, torch.Tensor]:
        state, spot, numeraire, *continuation = inputs
        if self.config is None:
            raise ValueError("StorageStepNode requires a storage configuration.")
        return self.config.evaluate(state, spot, numeraire, continuation[0] if continuation else None)


@dataclass(frozen=True)
class SubtractNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        left, right = inputs
        return left - right


@dataclass(frozen=True)
class MultiplyNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        left, right = inputs
        return left * right


@dataclass(frozen=True)
class DivideNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        left, right = inputs
        return left / right


@dataclass(frozen=True)
class ExpNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.exp(inputs[0])


@dataclass(frozen=True)
class LogNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.log(inputs[0])


@dataclass(frozen=True)
class AbsNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.abs(inputs[0])


@dataclass(frozen=True)
class SqrtNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.sqrt(inputs[0])


@dataclass(frozen=True)
class SumNode(Node):
    dim: int = 0
    keepdim: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return inputs[0].sum(dim=self.dim, keepdim=self.keepdim)


@dataclass(frozen=True)
class MeanNode(Node):
    dim: int = 0
    keepdim: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return inputs[0].mean(dim=self.dim, keepdim=self.keepdim)


@dataclass(frozen=True)
class StdNode(Node):
    dim: int = 0
    keepdim: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return inputs[0].std(dim=self.dim, unbiased=True, keepdim=self.keepdim)


@dataclass(frozen=True)
class AxisSizeNode(Node):
    dim: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.tensor(inputs[0].shape[self.dim], dtype=FLOAT, device=inputs[0].device)


@dataclass(frozen=True)
class SortNode(Node):
    dim: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return inputs[0].sort(dim=self.dim).values


def nearest_rank_index(quantile: float, count: int) -> int:
    # Preserve the existing nearest-rank estimator, including the default
    # floating-point precision of the index calculation.
    return int(torch.ceil(torch.tensor(quantile * count)).item()) - 1


@dataclass(frozen=True)
class QuantileNode(Node):
    """Nearest-rank quantile from already sorted inputs (no interpolation)."""
    quantile: float = 0.95
    dim: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        ordered = inputs[0]
        index = nearest_rank_index(self.quantile, ordered.shape[self.dim])
        return ordered.select(self.dim, index)


@dataclass(frozen=True)
class QuantileErrorNode(Node):
    """Historical finite-difference density estimate for nearest-rank quantiles."""
    quantile: float = 0.95
    dim: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        ordered = inputs[0]
        count = ordered.shape[self.dim]
        index = nearest_rank_index(self.quantile, count)
        center = ordered.select(self.dim, index)
        if index == 0 or index == count - 1:
            return torch.zeros_like(center)
        left = ordered.select(self.dim, index - 1)
        right = ordered.select(self.dim, index + 1)
        density = ((right - left) / 2.0).clamp_min(1e-6)
        error = torch.sqrt(self.quantile * (1 - self.quantile) / (count * density.square()))
        return torch.where((left == center) & (right == center), torch.zeros_like(center), error)


@dataclass(frozen=True)
class SliceNode(Node):
    dim: int = 0
    start: int | None = None
    stop: int | None = None

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        value = inputs[0]
        indices = [slice(None)] * value.ndim
        indices[self.dim] = slice(self.start, self.stop)
        return value[tuple(indices)]


@dataclass(frozen=True)
class ReshapeNode(Node):
    shape: tuple[int, ...] = ()

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return inputs[0].reshape(self.shape)


@dataclass(frozen=True)
class ConcatNode(Node):
    dim: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.cat(inputs, dim=self.dim)


@dataclass(frozen=True)
class FixedBondValueNode(Node):
    pays_notional: bool = True

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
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

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        notional, *discounts = inputs
        total = torch.zeros_like(discounts[0], dtype=FLOAT, device=device)
        for left, right in zip(discounts, discounts[1:]):
            total += notional * (left - right)
        if self.pays_notional:
            # Preserve the legacy floating-bond valuation convention.
            total += notional * discounts[-2]
        return total


@dataclass(frozen=True)
class EventResultNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> TensorInputs:
        return inputs


@dataclass(frozen=True)
class TupleItemNode(Node):
    index: int = 0

    def evaluate(self, inputs: tuple[torch.Tensor | TensorInputs, ...], context: "RunContext") -> torch.Tensor:
        return inputs[0][self.index]


@dataclass(frozen=True)
class AddNode(Node):
    preserve_left_dtype: bool = False

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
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

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return inputs[0] * self.count


@dataclass(frozen=True)
class StackNode(Node):
    dim: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        return torch.stack(inputs, dim=self.dim)


@dataclass(frozen=True)
class RegressionBasisNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        # The regression basis API takes one explanatory variable per path.
        return context.regression_function.get_regression_matrix(inputs[0][:, 0])


@dataclass(frozen=True)
class RegressionNode(Node):
    MAX_BATCH_COLUMNS: ClassVar[int] = 256

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        basis, target = inputs
        return self._fit(basis, target)

    def batch_key(self) -> tuple[type, NodeHandle]:
        return type(self), self.dependencies[0]

    @staticmethod
    def _fit(basis: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.linalg.lstsq(basis, target).solution.transpose(0, 1).contiguous().to(FLOAT)

    def evaluate_batch(self, inputs: tuple[TensorInputs, ...], context: "RunContext") -> tuple[torch.Tensor, ...]:
        """Concatenate independent right-hand sides, keeping the state layout."""
        basis = inputs[0][0]
        results: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        widths: list[int] = []
        # Bound temporary target matrices; very large state grids are solved alone.
        def flush() -> None:
            if not targets:
                return
            fit = self._fit(basis, torch.cat(targets, dim=1) if len(targets) > 1 else targets[0])
            results.extend(part.contiguous() for part in fit.split(widths, dim=0))
            targets.clear()
            widths.clear()

        for other_basis, target in inputs:
            if other_basis is not basis or target.dtype != basis.dtype or target.device != basis.device:
                flush()
                results.append(self._fit(other_basis, target))
                continue
            width = target.shape[1]
            if widths and sum(widths) + width > self.MAX_BATCH_COLUMNS:
                flush()
            targets.append(target)
            widths.append(width)
        flush()
        return tuple(results)


@dataclass(frozen=True)
class ContinuationNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        basis, coefficients = inputs
        return basis @ coefficients.transpose(0, 1)


@dataclass(frozen=True)
class StateLookupNode(Node):
    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        values, state = inputs
        return values.gather(dim=1, index=state.long())


@dataclass(frozen=True)
class InterpolatedStateLookupNode(Node):
    num_states: int = 1

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        values, state = inputs
        return interpolate_state_values(values, state, self.num_states)


@dataclass(frozen=True)
class CollateralNode(Node):
    netting_set: int = 0

    def evaluate(self, inputs: TensorInputs, context: "RunContext") -> torch.Tensor:
        plan = context.controller.execution_plan
        return context.netting_sets[self.netting_set].compute_unsecured_exposure_profiles(
            inputs[0],
            torch.tensor(plan.exposure_dates, dtype=FLOAT, device=device),
            torch.tensor(plan.reporting_indices, dtype=torch.long, device=device),
            torch.tensor(plan.delayed_indices[self.netting_set], dtype=torch.long, device=device),
        )
