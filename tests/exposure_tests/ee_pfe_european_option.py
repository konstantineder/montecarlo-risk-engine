from context import *

from common.packages import *
from common.enums import SimulationScheme, ValuationMode
import numpy as np
import matplotlib.pyplot as plt
import os
from controller.controller import SimulationController
from products.netting_set import NettingSet
from models.black_scholes import BlackScholesModel
from metrics.pfe_metric import PFEMetric
from metrics.epe_metric import EPEMetric
from metrics.risk_metrics import RiskMetrics
from products.european_option import EuropeanOption, OptionType
from products.equity import Equity


if __name__ == "__main__":
    # # --- CPU/GPU device setup ---
    print(f"Using device: {device}")

    # Setup model and product
    model = BlackScholesModel(calibration_date=0.0, spot=100, rate=0.05, sigma=0.2)
    exercise_dates = [3.0]
    maturity = 3.0
    strike = 100.0

    underlying=Equity()
    
    products=[]
    for _ in range(1000):
        product = EuropeanOption(underlying=underlying,exercise_date=2.0,strike=100,option_type=OptionType.CALL)
        products.append(product)
    netting_set = NettingSet(name="european_option_book", products=products)


    # Metric timeline for EE
    exposure_timeline = np.linspace(0, 3.,100)
    ee_metric = EPEMetric()
    pfe_metric = PFEMetric(0.9)

    metrics=[ee_metric, pfe_metric]
    risk_metrics=RiskMetrics(metrics=metrics, exposure_timeline=exposure_timeline)

    num_paths_mainsim=10000
    num_paths_presim=100000
    num_steps=1
    sc=SimulationController(
        netting_sets=[netting_set],
        model=model,
        risk_metrics=risk_metrics,
        num_paths_mainsim=num_paths_mainsim,
        num_paths_presim=num_paths_presim,
        num_steps=num_steps,
        simulation_scheme=SimulationScheme.ANALYTICAL,
        exposure_valuation_mode=ValuationMode.ANALYTICAL_IF_AVAILABLE,
        differentiate=False,
    )

    sim_results=sc.run_simulation()

    ees=sim_results.get_results(netting_set.get_name(), ee_metric.get_name())
    pfes=sim_results.get_results(netting_set.get_name(), pfe_metric.get_name())

    plt.figure(figsize=(10, 6))
    plt.plot(exposure_timeline, ees, label='Expected Exposure (EE)', color='red')
    plt.plot(exposure_timeline, pfes, label='Potential Future Exposure (PFE)', color='blue', linestyle='--')

    # Labels and title
    plt.xlabel('Time')
    plt.ylabel('Exposure')
    plt.title('Exposure vs. Time')

    # Grid and legend
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()

    out_dir = os.path.join("tests", "plots", "exposure_tests")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, "exposure_european_equity_option.png")
    plt.savefig(out_path)
    print(f"Plot saved to {out_path}")
