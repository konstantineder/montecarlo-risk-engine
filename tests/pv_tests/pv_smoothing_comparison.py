"""Compare linear and Gaussian smoothing on paired Black-Scholes paths."""

from context import *

from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from common.enums import SimulationScheme
from controller.controller import SimulationController
from maths.maths import FuzzyLogicSmoothingType
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from products.binary_option import BinaryOption
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.netting_set import NettingSet


def run_case(digital, smoothing_type: FuzzyLogicSmoothingType, seed, num_paths):
    model = BlackScholesModel(0., 100., 0.05, 0.2 if digital else 0.3)
    if digital:
        product = BinaryOption(2., 100., 10., OptionType.CALL)
    else:
        product = EuropeanOption(Equity("id"), 2., 100., OptionType.CALL)
    product.smoothing_type = smoothing_type
    controller = SimulationController(
        netting_sets=[NettingSet(name="option", products=[product])],
        model=model,
        risk_metrics=RiskMetrics(metrics=[PVMetric()]),
        num_paths_mainsim=num_paths,
        num_paths_presim=0,
        num_steps=1,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        differentiate=True,
    )
    controller.compute_higher_derivatives()

    # The engine resets the main simulation to seed 43 on each call.
    # Vary that seed only for this benchmark, keeping both payoffs paired.
    manual_seed = torch.manual_seed
    with patch.object(torch, "manual_seed", lambda _: manual_seed(seed)):
        start = perf_counter()
        results = controller.run_simulation()
        elapsed_ms = 1000 * (perf_counter() - start)

    pv = results.get_results("option", "pv", evaluation_idx=0)
    g = results.get_derivatives("option", "pv", evaluation_idx=0)
    h = results.get_second_derivatives("option", "pv", evaluation_idx=0)
    params = model.get_model_params()
    price = product.compute_pv_analytically(model)
    delta, vega, rho = torch.autograd.grad(price, params, create_graph=True)
    gamma, vanna, sr = torch.autograd.grad(delta, params, retain_graph=True)
    _, vomma, vr = torch.autograd.grad(vega, params, retain_graph=True)
    _, _, rr = torch.autograd.grad(rho, params)
    measurements = [
        ("PV", pv, price), ("Delta", g["spot"], delta),
        ("Vega", g["volatility"], vega), ("Rho", g["rate"], rho),
        ("Gamma", h["spot"]["spot"], gamma),
        ("Vanna", h["spot"]["volatility"], vanna),
        ("Vomma", h["volatility"]["volatility"], vomma),
        ("Spot-rate", h["spot"]["rate"], sr),
        ("Volatility-rate", h["volatility"]["rate"], vr),
        ("Rate-rate", h["rate"]["rate"], rr),
    ]
    label = "Linear" if smoothing_type is FuzzyLogicSmoothingType.SYMMETRIC_LINEAR else smoothing_type.value
    return [
        ("Digital" if digital else "Vanilla", label,
         seed, name, float(value) if value is not None else np.nan, reference.item(), elapsed_ms)
        for name, value, reference in measurements
    ]


def compare(num_paths=1_000_000, seeds=range(43, 107)):
    kinds = (FuzzyLogicSmoothingType.SYMMETRIC_LINEAR, FuzzyLogicSmoothingType.GAUSSIAN)
    rows = []
    for digital in (False, True):
        for kind in kinds:
            run_case(digital, kind, 42, num_paths)  # Warm up both implementations.
        for seed in seeds:
            for kind in (kinds if seed % 2 else reversed(kinds)):
                rows.extend(run_case(digital, kind, seed, num_paths))

    runs = pd.DataFrame(rows, columns=[
        "Product", "Indicator", "Seed", "Greek", "Value", "Formula", "Elapsed_ms",
    ])
    runs["Error"] = runs.Value - runs.Formula
    summary = runs.groupby(["Product", "Indicator", "Greek"]).agg(
        Reference=("Formula", "first"), Mean=("Value", "mean"), Std=("Value", "std"),
        MeanError=("Error", "mean"), RMSE=("Error", lambda x: np.sqrt((x**2).mean())),
        Median_ms=("Elapsed_ms", "median"), Available=("Value", "count"),
    )
    return runs, summary


if __name__ == "__main__":
    runs, summary = compare()
    print(summary.to_string())
    output = Path(__file__).resolve().parents[1] / "plots" / "pv_tests"
    output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "gaussian_smoothing_runs.csv", index=False)
    summary.to_csv(output / "gaussian_smoothing_summary.csv")
