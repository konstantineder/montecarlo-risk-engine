from __future__ import annotations

from dataclasses import replace
from math import isfinite, log
from typing import TYPE_CHECKING, Iterable

import torch

from maths.maths import FuzzyLogicSmoothingType, compute_degree_of_truth, fuzzy_max, fuzzy_min
from .fuzzy_types import (
    FuzzyConfig, FuzzyDiagnostic, FuzzyMode, FuzzyOperation, FuzzyPhase, FuzzyRequest,
    _validate_parameters, _validate_positive,
)

if TYPE_CHECKING:
    from products.product import Product


UNSET = object()  # None already means an exact, hard operation in maths.py.


class FuzzyInterface:
    """Bind payoff requests for one run and freeze their parameters before AAD."""

    def __init__(self, config: FuzzyConfig | None = None, higher_derivatives: bool = False):
        self.config = config
        self.higher_derivatives = higher_derivatives
        self.phase = FuzzyPhase.REGISTERING
        self.requests: list[FuzzyRequest] = []
        self._settings: list[FuzzyDiagnostic] = []
        self.epsilons = []

    @property
    def diagnostics(self) -> tuple[FuzzyDiagnostic, ...]:
        return tuple(self._settings)

    @property
    def needs_calibration(self) -> bool:
        return UNSET in self.epsilons

    def needs_calibration_for(self, product: Product) -> bool:
        return any(
            req.handle is not None and self.epsilons[req.handle] is UNSET
            for req in product.fuzzy_requests.values()
        )

    def collect_and_index_requests(self, products: Iterable[Product]) -> None:
        if self.phase is not FuzzyPhase.REGISTERING:
            raise RuntimeError("Registration is closed.")
        for product in products:
            for key, request in product.fuzzy_requests.items():
                if request.handle is not None:
                    raise ValueError(f"Fuzzy request already bound: product {product.product_id}, key {key}")
                node = self._settings_for(product, key, request)
                self.requests.append(request)
                self._settings.append(node)
                self.epsilons.append(UNSET if node.mode is FuzzyMode.QUANTILE else node.eps)
                request.set_handle(node.handle)

    def _settings_for(self, product: Product, key, request: FuzzyRequest) -> FuzzyDiagnostic:
        kind = product.smoothing_type if request.smoothing_type is None else request.smoothing_type
        mode = request.mode
        indicator = request.operation is FuzzyOperation.INDICATOR
        # Indicators already need smoothing for first-order AAD. Extrema need it for curvature.
        needs_smoothing = indicator or self.higher_derivatives
        if mode is None:
            if request.fixed_parameter is not None:
                mode = FuzzyMode.FIXED
            elif request.quantile is not None or (needs_smoothing and self.config is not None):
                mode = FuzzyMode.QUANTILE
            elif not needs_smoothing or product.smoothing_eps is None:
                mode = FuzzyMode.HARD
            else:
                mode = FuzzyMode.FIXED
                # Preserve the binary option's linear indicator outside Hessian runs.
                if not self.higher_derivatives:
                    kind = FuzzyLogicSmoothingType.SYMMETRIC_LINEAR

        if not isinstance(request.operation, FuzzyOperation) or not isinstance(kind, FuzzyLogicSmoothingType):
            raise ValueError("Invalid fuzzy operation or smoothing type.")
        if not isinstance(mode, FuzzyMode):
            raise ValueError("Invalid fuzzy mode.")
        if request.fixed_parameter is not None and mode is not FuzzyMode.FIXED:
            raise ValueError("fixed_parameter requires FIXED mode.")
        if request.quantile is not None and mode is not FuzzyMode.QUANTILE:
            raise ValueError("quantile requires QUANTILE mode.")
        if indicator and self.higher_derivatives and mode is FuzzyMode.HARD:
            raise ValueError("A hard indicator cannot provide pathwise Hessians.")

        eps = quantile = max_width = width = None
        if mode is FuzzyMode.FIXED:
            eps = request.fixed_parameter if request.fixed_parameter is not None else product.smoothing_eps
            _validate_positive("Fixed smoothing parameter", eps)
            eps = float(eps)
            width = log(99.0) / eps if kind is FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH else eps
        elif mode is FuzzyMode.QUANTILE:
            config = self.config or FuzzyConfig()
            quantile = request.quantile if request.quantile is not None else config.quantile
            max_width = request.max_width if request.max_width is not None else config.max_width
            _validate_parameters(quantile, max_width, config.fallback_width)
            if indicator and self.higher_derivatives and kind is FuzzyLogicSmoothingType.SYMMETRIC_LINEAR:
                raise ValueError("Adaptive indicator Hessians require GAUSSIAN or SYMMETRIC_SMOOTH.")

        return FuzzyDiagnostic(
            handle=len(self.requests), product_id=product.product_id, key=key, time_idx=request.time_idx,
            operation=request.operation, smoothing_type=kind, mode=mode, eps=eps,
            quantile=quantile, max_width=max_width, width=width,
        )

    def start_calibration(self) -> None:
        if self.phase is not FuzzyPhase.REGISTERING:
            raise RuntimeError("Calibration must follow registration.")
        self.phase = FuzzyPhase.CALIBRATING

    def freeze(self) -> None:
        if self.phase is not FuzzyPhase.CALIBRATING:
            raise RuntimeError("Only calibration can be frozen.")
        for node, value in zip(self._settings, self.epsilons):
            if value is UNSET:
                raise RuntimeError(f"Uncalibrated fuzzy node: {node.label}")
        self.epsilons = tuple(self.epsilons)
        self.phase = FuzzyPhase.FROZEN

    def close(self) -> None:
        if self.phase is FuzzyPhase.CLOSED:
            return
        for request in self.requests:
            request.set_handle(None)
        self.phase = FuzzyPhase.CLOSED

    def max(self, x, y=0.0, *, handle: int, active=None) -> torch.Tensor:
        eps, kind = self._parameters(handle, FuzzyOperation.MAX, x, y, active)
        return fuzzy_max(x, y, eps=eps, smoothing_type=kind)

    def min(self, x, y=0.0, *, handle: int, active=None) -> torch.Tensor:
        eps, kind = self._parameters(handle, FuzzyOperation.MIN, x, y, active)
        return fuzzy_min(x, y, eps=eps, smoothing_type=kind)

    def indicator(self, z: torch.Tensor, *, handle: int, active=None) -> torch.Tensor:
        eps, kind = self._parameters(handle, FuzzyOperation.INDICATOR, z, 0.0, active)
        return compute_degree_of_truth(z, eps=eps, smoothing_type=kind)

    def _parameters(self, handle, operation, x, y, active):
        if self.phase not in (FuzzyPhase.CALIBRATING, FuzzyPhase.FROZEN):
            raise RuntimeError(f"Cannot evaluate fuzzy operations in phase {self.phase.name}.")
        if type(handle) is not int or not 0 <= handle < len(self.requests):
            raise ValueError(f"Invalid fuzzy handle: {handle!r}")
        node = self._settings[handle]
        if node.operation is not operation:
            raise ValueError(f"Expected {operation.name}, got {node.label}.")
        if self.epsilons[handle] is UNSET:
            self._calibrate(node, x, y, active)
        elif (
            self.phase is FuzzyPhase.FROZEN and self.config and self.config.report_main_coverage
            and node.width is not None and node.main_coverage is None
        ):
            sample = self._sample(x, y, active, node)
            self._settings[handle] = replace(node, main_coverage=self._coverage(sample, node.width))
        return self.epsilons[handle], node.smoothing_type

    @staticmethod
    @torch.no_grad()
    def _sample(x, y, active, node) -> torch.Tensor:
        """One absolute distance per active path. Keep dates and states separate."""
        device = x.device if isinstance(x, torch.Tensor) else getattr(y, "device", None)
        # Check the broadcast views before a (paths, 1) vs (paths,) subtraction
        # can materialize a quadratic matrix.
        left, right = torch.broadcast_tensors(
            torch.as_tensor(x, device=device, dtype=torch.float64),
            torch.as_tensor(y, device=device, dtype=torch.float64),
        )
        if left.ndim == 2 and left.shape[1] == 1:
            left, right = left[:, 0], right[:, 0]
        if left.ndim != 1:
            raise ValueError(f"Expected one value per path for {node.label}.")
        d = left - right
        if active is not None:
            if not isinstance(active, torch.Tensor) or active.dtype != torch.bool or active.shape != d.shape:
                raise ValueError(f"Expected a boolean mask per path for {node.label}.")
            d = d[active]
        if not torch.isfinite(d).all():
            raise ValueError(f"Non-finite calibration input for {node.label}.")
        return d.abs()

    @staticmethod
    def _coverage(sample: torch.Tensor, width: float) -> float | None:
        return (sample <= width).double().mean().item() if sample.numel() else None

    @torch.no_grad()
    def _calibrate(self, node: FuzzyDiagnostic, x, y, active) -> None:
        sample = self._sample(x, y, active, node)
        raw = torch.quantile(sample, node.quantile).item() if sample.numel() else None
        fallback = raw is None or raw <= 0
        width = raw
        if fallback:
            width = self.config.fallback_width if self.config else None
            if width is None:
                raise ValueError(f"Cannot infer a positive smoothing width for {node.label}.")
        clipped = node.max_width is not None and width > node.max_width
        if clipped:
            width = node.max_width
        # For sigmoid smoothing the effective band spans probabilities 0.01 to 0.99.
        eps = log(99.0) / width if node.smoothing_type is FuzzyLogicSmoothingType.SYMMETRIC_SMOOTH else width
        if not isfinite(eps) or eps <= 0:
            raise ValueError(f"Invalid smoothing parameter for {node.label}.")
        self.epsilons[node.handle] = eps
        self._settings[node.handle] = replace(
            node, eps=eps, num_active_paths=sample.numel(), raw_width=raw, width=width,
            used_fallback=fallback, clipped=clipped, coverage=self._coverage(sample, width),
        )
