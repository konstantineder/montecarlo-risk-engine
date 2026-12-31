from dataclasses import dataclass, field
from enum import Enum, auto
from math import isfinite
from numbers import Real

from maths.maths import FuzzyLogicSmoothingType


class FuzzyOperation(Enum):
    MAX = auto()
    MIN = auto()
    INDICATOR = auto()


class FuzzyMode(Enum):
    HARD = auto()
    FIXED = auto()
    QUANTILE = auto()


class FuzzyPhase(Enum):
    REGISTERING = auto()
    CALIBRATING = auto()
    FROZEN = auto()
    CLOSED = auto()


def _validate_positive(name: str, value: float) -> None:
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


def _validate_parameters(quantile: float, max_width: float | None, fallback_width: float | None):
    if not isinstance(quantile, Real) or not 0 < quantile < 1:
        raise ValueError("quantile must be strictly between 0 and 1.")
    for name, value in (("max_width", max_width), ("fallback_width", fallback_width)):
        if value is not None:
            _validate_positive(name, value)


@dataclass(frozen=True, slots=True)
class FuzzyConfig:
    """Calibrate indicators at every derivative order and extrema in Hessian runs."""

    quantile: float = 0.20
    max_width: float | None = None
    fallback_width: float | None = None
    report_main_coverage: bool = False

    def __post_init__(self):
        _validate_parameters(self.quantile, self.max_width, self.fallback_width)


@dataclass(eq=False, slots=True)
class FuzzyRequest:
    """One local payoff decision. Only the handle is assigned by the engine."""

    operation: FuzzyOperation
    smoothing_type: FuzzyLogicSmoothingType | None = None
    mode: FuzzyMode | None = None
    fixed_parameter: float | None = None
    quantile: float | None = None
    max_width: float | None = None
    time_idx: int = 0
    handle: int | None = field(default=None, init=False)

    def set_handle(self, idx: int | None) -> None:
        self.handle = idx


@dataclass(frozen=True, slots=True)
class FuzzyDiagnostic:
    """Per-run node settings and scalar measurements, in handle order."""

    handle: int
    product_id: int
    key: int | tuple[int, ...]
    time_idx: int
    operation: FuzzyOperation
    smoothing_type: FuzzyLogicSmoothingType
    mode: FuzzyMode
    eps: float | None
    quantile: float | None = None
    max_width: float | None = None
    num_active_paths: int = 0
    raw_width: float | None = None
    width: float | None = None
    used_fallback: bool = False
    clipped: bool = False
    coverage: float | None = None
    main_coverage: float | None = None

    @property
    def label(self) -> str:
        return f"product {self.product_id}, key {self.key}, {self.operation.name}"
