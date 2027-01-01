"""Execute benchmark scenarios through the existing public valuation API."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from common.enums import SimulationScheme
from common.packages import FLOAT, device
from controller.controller import SimulationController
from graph.valuation import ExecutionMode
from maths.maths import FuzzyLogicSmoothingType
from maths.regression import PolyomialRegression
from metrics.ce_metric import CEMetric
from metrics.cva_metric import CVAMetric
from metrics.eepe_metric import EEPEMetric
from metrics.ene_metric import ENEMetric
from metrics.epe_metric import EPEMetric
from metrics.metric import Metric
from metrics.pfe_metric import PFEMetric
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from models.black_scholes_multi import BlackScholesMulti
from models.cirpp import CIRPPModel
from models.heston import HestonModel
from models.model_config import ModelConfig
from models.vasicek import VasicekModel
from models.schwartz_two_factor import SchwartzTwoFactorModel
from products.asian_option import AsianAveragingType, AsianOption
from products.barrier_option import BarrierOption, BarrierOptionType
from products.basket_option import BasketOption, BasketOptionType
from products.bermudan_option import AmericanOption, BermudanOption
from products.binary_option import BinaryOption
from products.bond import Bond
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.flexicall import FlexiCall
from products.netting_set import NettingSet
from products.storage import Storage
from products.storage_helpers import StorageConfig
from products.swap import IRSType, InterestRateSwap

_CLASSES = {cls.__name__: cls for cls in (
    BlackScholesModel, BlackScholesMulti, CIRPPModel, HestonModel, ModelConfig, VasicekModel,
    SchwartzTwoFactorModel,
    AsianOption, BarrierOption, BasketOption, AmericanOption, BermudanOption, BinaryOption, Bond,
    Equity, EuropeanOption, FlexiCall, NettingSet, Storage, InterestRateSwap,
    CEMetric, CVAMetric, EEPEMetric, ENEMetric, EPEMetric, PFEMetric, PVMetric,
)}
_ENUMS = {cls.__name__: cls for cls in (
    AsianAveragingType, BarrierOptionType, BasketOptionType, OptionType, IRSType,
    Metric.EvaluationType,
)}


def instantiate(value):
    """Build fresh engine objects from a trusted declarative scenario."""
    if isinstance(value, list):
        return [instantiate(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "enum" in value:
        return _ENUMS[value["enum"]][value["value"]]
    if "type" not in value:
        return {key: instantiate(item) for key, item in value.items()}
    kind = value["type"]
    if kind == "StorageConfig":
        config = StorageConfig()
        allowed = {"add_volume_constraint", "add_injection_flexibility", "add_withdrawal_flexibility",
                   "add_variable_injection_cost", "add_variable_withdrawal_cost"}
        for method, args in value["calls"]:
            if method not in allowed:
                raise ValueError(f"Unsupported storage configuration method: {method}")
            getattr(config, method)(*args)
        return config
    kwargs = instantiate(value["kwargs"])
    if "hazard_rates" in kwargs:
        kwargs["hazard_rates"] = {float(k): v for k, v in kwargs["hazard_rates"].items()}
    if "correlation_matrix" in kwargs:
        kwargs["correlation_matrix"] = np.asarray(kwargs["correlation_matrix"], dtype=float)
    if "inter_asset_correlation_matrix" in kwargs:
        kwargs["inter_asset_correlation_matrix"] = [
            np.asarray(matrix, dtype=float) for matrix in kwargs["inter_asset_correlation_matrix"]
        ]
    return _CLASSES[kind](**kwargs)


def as_array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise TypeError(f"Unsupported reference value type {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Reference values must be finite")
    return arr.copy()


@contextmanager
def reference_environment(threads=1):
    if device.type != "cpu" or FLOAT != torch.float64:
        raise RuntimeError("Reference benchmarks require CPU and torch.float64")
    original_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        # The legacy engine seeds PyTorch globally; isolate that side effect.
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(original_threads)


class DiagnosticController(SimulationController):
    """Test-only pathwise observation of both execution architectures."""

    capture_graph_diagnostics = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diagnostic_arrays = {}

    def _observe_graph_result(self, program, context):
        for index, trade in enumerate(program.trades):
            if trade.cashflows is None:
                continue
            prefix = f"diagnostics/trade_{index}"
            for event_index, handle in enumerate(trade.events):
                state, cashflows = context.values.get(handle)
                self.diagnostic_arrays[f"{prefix}/event_{event_index}/cashflows"] = as_array(cashflows)
                if state is not None:
                    self.diagnostic_arrays[f"{prefix}/event_{event_index}/state"] = as_array(state)
            self.diagnostic_arrays[f"{prefix}/discounted_cashflows"] = as_array(context.values.get(trade.cashflows))
            self.diagnostic_arrays[f"{prefix}/exposure_profiles"] = as_array(context.values.get(trade.exposures))
        for index, netting in enumerate(program.netting):
            prefix = f"diagnostics/netting_set_{index}"
            if self.risk_metrics.requires_discounted_cashflows():
                self.diagnostic_arrays[f"{prefix}/netted_discounted_cashflows"] = as_array(context.values.get(netting.cashflows))
            if self.risk_metrics.requires_exposure_profiles():
                self.diagnostic_arrays[f"{prefix}/netted_exposure_profiles"] = as_array(context.values.get(netting.exposure_profiles))
                self.diagnostic_arrays[f"{prefix}/unsecured_exposures"] = as_array(context.values.get(netting.unsecured_exposures))

    def _evaluate_product(self, product, resolved_requests):
        prefix = f"diagnostics/trade_{product.product_id}"
        original = product.compute_normalized_cashflows
        event = 0

        def observe(*args, **kwargs):
            nonlocal event
            state, cashflows = original(*args, **kwargs)
            self.diagnostic_arrays[f"{prefix}/event_{event}/cashflows"] = as_array(cashflows)
            if state is not None:
                self.diagnostic_arrays[f"{prefix}/event_{event}/state"] = as_array(state)
            event += 1
            return state, cashflows

        # This wrapper is active only in MAIN, not during LSM backward induction.
        with patch.object(product, "compute_normalized_cashflows", observe):
            outputs = super()._evaluate_product(product, resolved_requests)
        for key, value in outputs.items():
            self.diagnostic_arrays[f"{prefix}/{key}"] = as_array(value)
        return outputs

    def _evaluate_netting_set_from_accumulator(self, netting_set_idx, netting_set,
                                               netting_set_accumulator, *args, **kwargs):
        prefix = f"diagnostics/netting_set_{netting_set_idx}"
        for key, value in netting_set_accumulator.items():
            self.diagnostic_arrays[f"{prefix}/netted_{key}"] = as_array(value)
        original = netting_set.compute_unsecured_exposure_profiles

        def observe(*a, **kw):
            unsecured = original(*a, **kw)
            self.diagnostic_arrays[f"{prefix}/unsecured_exposures"] = as_array(unsecured)
            return unsecured

        with patch.object(netting_set, "compute_unsecured_exposure_profiles", observe):
            return super()._evaluate_netting_set_from_accumulator(
                netting_set_idx, netting_set, netting_set_accumulator, *args, **kwargs
            )


def build_controller(point, *, diagnostics=None, execution_mode=ExecutionMode.LEGACY):
    config = point["simulation"]
    model = instantiate(point["model"])
    netting_sets = instantiate(point["netting_sets"])
    if config["smoothing"] is not None:
        for netting_set in netting_sets:
            for product in netting_set.products:
                product.smoothing_type = FuzzyLogicSmoothingType[config["smoothing"]]
    metrics = RiskMetrics(metrics=instantiate(point["metrics"]),
                          exposure_timeline=np.asarray(point["exposure_timeline"], dtype=float))
    cls = DiagnosticController if (point["diagnostics"] if diagnostics is None else diagnostics) else SimulationController
    controller = cls(
        netting_sets=netting_sets, model=model, risk_metrics=metrics,
        execution_mode=execution_mode,
        num_paths_mainsim=config["num_paths_mainsim"],
        num_paths_presim=config["num_paths_presim"], num_steps=config["num_steps"],
        simulation_scheme=SimulationScheme[config["scheme"]],
        differentiate=config["derivative_order"] > 0,
        regression_function=PolyomialRegression(degree=config["regression_degree"]),
    )
    if config["derivative_order"] == 2:
        controller.compute_higher_derivatives()
    # Do not silently label a legacy analytical exposure as a regression valuation.
    return controller


def _derivative_arrays(arrays, prefix, values):
    """Keep availability separate: an unused adjoint is not a numerical zero."""
    for name, value in values.items():
        key = f"{prefix}/{name}"
        arrays[f"{key}/available"] = np.asarray(value is not None)
        if value is not None:
            arrays[f"{key}/value"] = as_array(value)


def extract_results(controller, results, point):
    arrays = {}
    labels = {
        "netting_sets": results.get_netting_set_names(),
        "metrics": results.get_metric_names(),
        "model_parameters": results.get_model_param_names(),
        "uses_pre_simulation": bool(controller.requires_regression),
        "analytical_exposure_by_trade": [
            bool(controller._can_use_analytic_exposure_for_product(p))
            for p in controller.products
        ],
        "analytical_pv_only_by_trade": [
            bool(controller._can_skip_monte_carlo_for_product(p))
            for p in controller.products
        ],
    }
    for i, netting_set in enumerate(labels["netting_sets"]):
        for j, metric in enumerate(labels["metrics"]):
            prefix = f"results/{i}/{j}"
            values = arrays[f"{prefix}/value"] = as_array(results.get_results(netting_set, metric))
            arrays[f"{prefix}/mc_error"] = as_array(results.get_mc_error(netting_set, metric))
            for k in range(len(values)):
                if point["simulation"]["derivative_order"] >= 1:
                    _derivative_arrays(arrays, f"{prefix}/gradient/{k}",
                                       results.get_derivatives(netting_set, metric, evaluation_idx=k))
                if point["simulation"]["derivative_order"] == 2:
                    hessian = results.get_second_derivatives(netting_set, metric, evaluation_idx=k)
                    for name, row in hessian.items():
                        _derivative_arrays(arrays, f"{prefix}/hessian/{k}/{name}", row)
    if isinstance(controller, DiagnosticController):
        arrays.update(controller.diagnostic_arrays)
        arrays["diagnostics/simulation_timeline"] = as_array(controller.simulation_timeline)
        arrays["diagnostics/internal_exposure_timeline"] = as_array(controller.exposure_timeline)
        arrays["diagnostics/reporting_exposure_timeline"] = as_array(controller.metric_exposure_timeline)
    return arrays, labels


def run_point(point, *, tape=None, diagnostics=None, manage_environment=True, execution_mode=ExecutionMode.LEGACY):
    env = reference_environment(point["simulation"]["threads"]) if manage_environment else nullcontext()
    tape_context = tape.active() if tape is not None else nullcontext()
    with env, tape_context:
        start = perf_counter()
        controller = build_controller(point, diagnostics=diagnostics, execution_mode=execution_mode)
        before_run = perf_counter()
        results = controller.run_simulation()
        end = perf_counter()
        arrays, labels = extract_results(controller, results, point)
    return arrays, labels, {"construction_seconds": before_run-start,
                            "valuation_seconds": end-before_run, "total_seconds": end-start}
