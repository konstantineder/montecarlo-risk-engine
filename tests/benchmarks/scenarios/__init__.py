"""Versioned, JSON-serializable benchmark scenarios.

Each point contains the full model, product, metric and simulation configuration.
Adding or changing a point is explicit; validation never regenerates references.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any


@dataclass(frozen=True)
class Scenario:
    name: str
    suite: str
    category: str
    points: tuple[dict[str, Any], ...]
    axes: dict[str, list[Any]]

    def definition(self) -> dict:
        return {
            "name": self.name, "suite": self.suite, "category": self.category,
            "axes": self.axes, "points": list(self.points),
        }


def spec(type_name: str, **kwargs: Any) -> dict:
    return {"type": type_name, "kwargs": kwargs}


def enum(type_name: str, value: str) -> dict:
    return {"enum": type_name, "value": value}


def point(model, products, metrics=None, *, name="book", netting_sets=None,
          timeline=(), paths=512, pre_paths=0, steps=1, scheme="ANALYTICAL",
          order=0, diagnostics=False, regression_degree=2, smoothing=None):
    if netting_sets is None:
        netting_sets = [spec("NettingSet", name=name, products=products)]
    return {
        "model": model,
        "netting_sets": netting_sets,
        "metrics": metrics if metrics is not None else [spec("PVMetric")],
        "exposure_timeline": list(timeline),
        "simulation": {
            "num_paths_mainsim": paths, "num_paths_presim": pre_paths,
            "num_steps": steps, "scheme": scheme,
            "pre_seed": 42, "main_seed": 43,
            "derivative_order": order, "regression_degree": regression_degree,
            "smoothing": smoothing, "device": "cpu", "dtype": "float64",
            "threads": 1,
        },
        "diagnostics": diagnostics,
    }


def single(name, category, config, suite="compact"):
    return Scenario(name, suite, category, ({"coordinates": {}, **config},), {})


def grid(name, category, axes, build_point, suite="compact"):
    # Preserve the axis order; the Cartesian product order is part of the baseline.
    axes = {key: list(values) for key, values in axes.items()}
    points = []
    for values in product(*axes.values()):
        coordinates = dict(zip(axes, values))
        points.append({"coordinates": coordinates, **build_point(**coordinates)})
    return Scenario(name, suite, category, tuple(points), axes)


def bs(spot=100.0, sigma=0.2, rate=0.03, asset="asset"):
    return spec("BlackScholesModel", calibration_date=0.0, spot=spot, rate=rate,
                sigma=sigma, asset_id=asset)


def european(maturity=1.0, strike=100.0, option="CALL", asset="asset"):
    return spec("EuropeanOption", underlying=spec("Equity", asset_id=asset),
                exercise_date=maturity, strike=strike,
                option_type=enum("OptionType", option), asset_id=asset)


def exposure_metrics(*, pv=True, all_metrics=True):
    metrics = [spec("PVMetric")] if pv else []
    metrics += [spec("EPEMetric"), spec("PFEMetric", quantile=0.9)]
    if all_metrics:
        metrics += [spec("ENEMetric"), spec("EEPEMetric"), spec("CEMetric")]
    return metrics


def european_point(spot, maturity, *, analytical=False, order=1, paths=512, sigma=0.2):
    metric = spec("PVMetric", evaluation_type=enum("EvaluationType",
                                                  "ANALYTICAL" if analytical else "NUMERICAL"))
    return point(bs(spot=spot, sigma=sigma), [european(maturity)], [metric], paths=paths, order=order,
                 smoothing="GAUSSIAN" if order == 2 else None)


def heston_point(spot, maturity, scheme, *, paths=512, order=1):
    return point(
        spec("HestonModel", calibration_date=0.0, spot=spot, rate=0.03,
             sigma=0.3, rho=-0.65, kappa=1.5, theta=0.04, v0=0.04, asset_id="asset"),
        [european(maturity)], paths=paths, steps=8, scheme=scheme, order=order,
    )


def bermudan_point(spot, strike, *, paths=512, pre_paths=768, diagnostics=False):
    return point(bs(spot=spot), [
        spec("BermudanOption", underlying=spec("Equity", asset_id="asset"),
             exercise_dates=[0.35, 0.7, 1.0], strike=strike,
             option_type=enum("OptionType", "PUT"), asset_id="asset"),
    ], exposure_metrics(all_metrics=False), timeline=[0.0, 0.2, 0.35, 0.55, 0.7, 1.0, 1.2],
        paths=paths, pre_paths=pre_paths, order=1, diagnostics=diagnostics)


def storage_point():
    config = {
        "type": "StorageConfig",
        "calls": [
            ["add_volume_constraint", [0.0, 2.0, 0.0, 6.0, 0.0]],
            ["add_injection_flexibility", [0.0, 2.0, 0.0, 2.0]],
            ["add_withdrawal_flexibility", [0.0, 2.0, 0.0, 2.0]],
            ["add_variable_injection_cost", [0.0, 0.1]],
            ["add_variable_withdrawal_cost", [0.0, 0.1]],
        ],
    }
    return point(bs(asset="gas"), [
        spec("Storage", asset_id="gas", start_date=0.0, end_date=2.0, initial_amount=1.0,
             storage_config=config, num_states=4),
    ], exposure_metrics(all_metrics=False), timeline=[0.0, 0.5, 1.0, 1.5, 2.0],
        paths=128, pre_paths=256, order=1, diagnostics=True)


def storage_s2f_point():
    config = storage_point()
    config["model"] = spec("SchwartzTwoFactorModel", calibration_date=0.0,
                           curve_times=[0.0, 0.5, 1.0, 2.0], curve_values=[95.0, 105.0, 100.0, 110.0],
                           rate=0.01, short_term_mean_reversion=0.8, short_term_vol=0.1,
                           long_term_drift=0.01, long_term_vol=0.08, rho=0.2, asset_id="gas")
    return config


def mixed_book_point(book, *, paths=256, pre_paths=384):
    strikes = [100.0, 100.0, 110.0] if book == "redundant" else [95.0, 100.0, 110.0]
    products = [european(strike=strike) for strike in strikes]
    products += [
        spec("BinaryOption", maturity=1.0, strike=100.0, payment_amount=10.0,
             option_type=enum("OptionType", "CALL"), asset_id="asset"),
        spec("AsianOption", startdate=0.0, maturity=1.0, strike=100.0, num_observation_timepoints=6,
             option_type=enum("OptionType", "CALL"), averaging_type=enum("AsianAveragingType", "ARITHMETIC"),
             asset_id="asset"),
        spec("BermudanOption", underlying=spec("Equity", asset_id="asset"), exercise_dates=[0.35, 0.7, 1.0],
             strike=100.0, option_type=enum("OptionType", "PUT"), asset_id="asset"),
    ]
    return point(bs(), products, exposure_metrics(), timeline=[0.0, 0.2, 0.35, 0.7, 0.9, 1.0],
                 paths=paths, pre_paths=pre_paths, diagnostics=True)


def rate_model():
    return spec("VasicekModel", calibration_date=0.0, rate=0.03, mean=0.04,
                mean_reversion_speed=1.2, volatility=0.02, asset_id="rate")


def bond(notional=1.0, maturity=1.0, rate=0.025):
    return spec("Bond", startdate=0.0, maturity=maturity, notional=notional, tenor=0.5,
                pays_notional=True, fixed_rate=rate, asset_id="rate")


def swap(direction="PAYER", fixed_rate=0.025):
    return spec("InterestRateSwap", startdate=0.0, enddate=1.0, notional=1.0,
                fixed_rate=fixed_rate, tenor_fixed=0.5, tenor_float=0.5,
                irs_type=enum("IRSType", direction), asset_id="rate")


def cva_point(correlation, *, paths=512, pre_paths=768, diagnostics=False, order=1):
    # Synthetic frozen credit inputs; no external data access.
    credit = spec("CIRPPModel", calibration_date=0.0, asset_id="credit", y0=0.005,
                  kappa=0.5, theta=0.02, volatility=0.08,
                  hazard_rates={"0.5": 0.015, "1.0": 0.02, "2.0": 0.025})
    model = spec("ModelConfig", models=[rate_model(), credit],
                 inter_asset_correlation_matrix=[[[correlation]]])
    netting_sets = [
        spec("NettingSet", name="collateralized", products=[bond(), swap()],
             threshold=0.003, margin_period_of_risk=0.1, counterparty_id="credit"),
        spec("NettingSet", name="uncollateralized", products=[swap("RECEIVER", 0.035)],
             counterparty_id="credit"),
    ]
    return point(model, [], [spec("PVMetric"), spec("CVAMetric", counterparty_id="credit",
                                                    recovery_rate=0.4)],
                 netting_sets=netting_sets, timeline=[0.0, 0.15, 0.35, 0.5, 0.75, 1.0],
                 scheme="EULER", steps=2, paths=paths, pre_paths=pre_paths, order=order,
                 diagnostics=diagnostics)


def product_cases():
    option = enum("OptionType", "CALL")
    for kind, kwargs in [
        ("BinaryOption", dict(maturity=1.0, strike=100.0, payment_amount=10.0, option_type=option)),
        ("AsianOption", dict(startdate=0.0, maturity=1.0, strike=100.0, num_observation_timepoints=6,
                             option_type=option, averaging_type=enum("AsianAveragingType", "ARITHMETIC"))),
        ("BarrierOption", dict(startdate=0.0, maturity=1.0, strike=100.0, num_observation_timepoints=6,
                               option_type=option, barrier1=130.0,
                               barrier_option_type1=enum("BarrierOptionType", "UPANDOUT"))),
        ("AmericanOption", dict(underlying=spec("Equity", asset_id="asset"), maturity=1.0,
                                num_exercise_dates=5, strike=100.0, option_type=enum("OptionType", "PUT"))),
        ("FlexiCall", dict(underlyings=[european(0.5, 95.0), european(1.0), european(1.5, 105.0)],
                           num_exercise_rights=2)),
    ]:
        stateful = kind in {"AmericanOption", "FlexiCall"}
        yield single(kind.lower() + "_pv", "pv", point(
            bs(), [spec(kind, asset_id="asset", **kwargs)], paths=256,
            pre_paths=384 if stateful else 0, order=1, diagnostics=stateful,
        ))
    yield single("basket_pv", "pv", point(
        spec("BlackScholesMulti", calibration_date=0.0, rate=0.03,
             asset_ids=["a", "b"], spots=[100.0, 105.0], volatilities=[0.2, 0.24],
             correlation_matrix=[[1.0, 0.35], [0.35, 1.0]]),
        [spec("BasketOption", maturity=1.0, asset_ids=["a", "b"], weights=[0.55, 0.45],
              strike=100.0, option_type=option, basket_option_type=enum("BasketOptionType", "ARITHMETIC"))],
        paths=512, order=1,
    ))
    yield single("bond_pv", "pv", point(rate_model(), [bond()], paths=512, order=1))
    yield single("swap_exposure", "exposure", point(
        rate_model(), [swap()], exposure_metrics(), timeline=[0.0, 0.25, 0.5, 0.8, 1.0],
        paths=256, pre_paths=384, diagnostics=True,
    ))


def all_scenarios() -> tuple[Scenario, ...]:
    return (
        grid("european_pv", "pv", {"spot": [80.0, 100.0, 120.0], "maturity": [0.5, 1.5]},
             lambda **p: european_point(**p)),
        grid("european_analytical", "aad", {"spot": [80.0, 100.0, 120.0], "maturity": [0.5, 1.5]},
             lambda **p: european_point(**p, analytical=True, order=2)),
        grid("european_hessian", "aad", {"spot": [80.0, 100.0, 120.0], "maturity": [1.0]},
             lambda **p: european_point(**p, order=2, paths=2048)),
        single("european_pv_no_aad", "pv", european_point(100.0, 1.0, order=0)),
        grid("heston_pv", "pv", {"spot": [90.0, 115.0], "maturity": [0.5, 1.0],
                                 "scheme": ["EULER", "QE"]}, lambda **p: heston_point(**p)),
        single("european_analytical_exposure", "exposure", point(
            bs(), [european()], exposure_metrics(all_metrics=False),
            timeline=[0.0, 0.2, 0.5, 0.9, 1.0, 1.2], paths=256, diagnostics=True)),
        single("european_regression_exposure", "exposure", point(
            bs(), [european()], exposure_metrics(), timeline=[0.0, 0.2, 0.5, 0.9, 1.0, 1.2],
            paths=256, pre_paths=384, diagnostics=True)),
        single("bermudan_exposure", "exposure", bermudan_point(100.0, 100.0, diagnostics=True)),
        single("storage_exposure", "exposure", storage_point()),
        single("storage_schwartz_exposure", "exposure", storage_s2f_point()),
        grid("mixed_book", "exposure", {"book": ["redundant", "distinct"]}, mixed_book_point),
        *product_cases(),
        grid("cva_wwr", "cva", {"correlation": [0.0, 0.4]}, lambda correlation:
             cva_point(correlation, diagnostics=True)),
        # Extended grids deliberately remain tractable and independently selectable.
        grid("european_surface", "pv", {"spot": [70.0+i*5 for i in range(13)],
             "maturity": [0.25+i*0.25 for i in range(8)]}, lambda **p: european_point(**p, paths=4096),
             suite="extended"),
        grid("european_hessian_surface", "aad", {"spot": [75.0, 85.0, 95.0, 100.0, 105.0, 115.0, 125.0],
             "sigma": [0.15, 0.25, 0.4, 0.6, 0.8]}, lambda **p: european_point(**p, maturity=1.0, order=2,
             paths=4096), suite="extended"),
        grid("heston_surface", "pv", {"spot": [80.0, 95.0, 100.0, 115.0, 130.0],
             "maturity": [0.25, 0.5, 1.0, 1.5]}, lambda **p: heston_point(**p, scheme="QE", paths=2048),
             suite="extended"),
        grid("bermudan_surface", "exposure", {"spot": [85.0, 95.0, 105.0, 115.0],
             "strike": [90.0, 100.0, 110.0]}, lambda **p: bermudan_point(**p, paths=1024, pre_paths=2048),
             suite="extended"),
        grid("cva_surface", "cva", {"correlation": [-0.3, 0.0, 0.3, 0.6]},
             lambda **p: cva_point(**p, paths=2048, pre_paths=3072), suite="extended"),
    )


def select_scenarios(suite="compact", names=()):
    scenarios = all_scenarios()
    if names:
        unknown = set(names) - {s.name for s in scenarios}
        if unknown:
            raise ValueError(f"Unknown scenarios: {sorted(unknown)}")
        return tuple(s for s in scenarios if s.name in names)
    if suite not in {"all", "compact", "extended"}:
        raise ValueError(f"Unknown suite: {suite}")
    return tuple(s for s in scenarios if suite == "all" or s.suite == suite)
