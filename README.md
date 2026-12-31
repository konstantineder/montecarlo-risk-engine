# Monte Carlo Simulation Engine

> A flexible, extensible Monte Carlo simulation engine for pricing and risk analytics of financial derivatives.  
> Copyright (c) 2025 Dr. Konstantin K. C. Eder

---

## Overview

This project provides a modular, high-performance Monte Carlo framework for **derivative pricing**, **exposure calculation**, and **xVA risk analytics**, built on top of **PyTorch** for CPU acceleration and adjoint algorithmic differentiation (AAD).

The engine supports equity, interest-rate, credit, and hybrid models, along with a wide range of financial products and risk metrics.

---

## Key Features

### Risk Metrics

- **PV** – Present Value  
- **CE** – Current Exposure  
- **EE / EPE** – (Effective) Expected Exposure  
- **ENE** – Expected Negative Exposure  
- **EEPE** – Effective Expected Positive Exposure  
- **PFE** – Potential Future Exposure  
- **xVA** – currently **CVA**, with extension points for DVA / FVA / MVA / KVA  

Metrics are available at the **product** and **netting-set** level, including collateralized exposure profiles with margin period of risk (MPoR) handling. Where closed-form evaluation is available for a given product/model pair, the engine can also use **analytical metric evaluation** instead of Monte Carlo.

### Sensitivities & AAD

- Efficient, scalable **adjoint algorithmic differentiation (AAD)** via [PyTorch](https://pytorch.org/)  
- **First- and second-order sensitivities** for supported products, including Hessian-style outputs from `SimulationResults`
- Payoff smoothing using fuzzy-logic techniques to enable AAD for discontinuous payoffs
  (binary options, barrier options, early-exercise structures)
- CPU-ready design for large-scale simulations

### Supported Products

- European equity & bond options  
- Bermudan equity & bond options  
- Bermudan swaptions  
- American options  
- FlexiCalls  
- Asian options  
- Binary options  
- Barrier options  
- Basket / multi-asset options  
- Interest rate swaps  
- Bonds: zero-coupon bonds, coupon bonds, floating-rate notes (FRNs)

### Stochastic Models

- **Equity**
  - Black–Scholes (single-asset)
  - Black–Scholes multi-asset
  - Heston Model
- **Interest Rates**
  - Vasicek
  - Hull–White
- **Commodity models**
  - Schwartz-Two-Factor
- **Credit**
  - Shifted Cox–Ingersoll–Ross (**CIR++**) with bootstrapped hazard curves from CDS spreads
- **Hybrid ModelConfig**
  - Configure multiple models jointly with a correlation structure to simulate hybrid risk factors  
    (e.g. Vasicek interest rates + CIR++ default intensities with wrong-way risk).

---

## Architecture

- **SimulationController**  
  Orchestrates Monte Carlo simulations, time stepping, and path generation.

- **ModelConfig**  
  Combines one or more stochastic models and an inter-asset correlation matrix.

- **Metrics API**  
  Pluggable interface for defining numerical and analytical metrics (PV, EE, PFE, CVA, …).

- **Exposure & Regression Engine**  
  Supports Longstaff–Schwartz regression for continuation values and exposure estimation.

- **Netting Sets & Collateralization**  
  Aggregates products into netting sets, supports collateralized and uncollateralized exposure calculations,
  and evaluates delayed collateral posting via MPoR-aware timelines.

- **Request/Response Interface**  
  Models expose quantities (discount factors, survival probabilities, forward rates, etc.) via
  a lightweight request abstraction, allowing flexible model coupling.

- **[FuzzyInterface](src/fuzzy_interface/fuzzy_interface.py)**
  assigns one handle per payoff decision, calibrates smoothing on preliminary paths
  and freezes the parameters for the main simulation. Separate runs can reuse a product
  sequentially. Concurrent runs need independent product and request instances.

The design makes it easy to:

- add new models  
- add new products  
- define new metrics  
- extend to further xVA measures

---

## Example Results

### PV and Sensitivities for a European Option

Present value and corresponding sensitivities for various spots and maturities:

![PV and Sensis for European Option](docs/img/pv_european_option.png)

---

### Second-Order Greeks for a European Call

On each Black–Scholes path, the call payoff is piecewise linear in the initial spot. Differentiating twice gives zero Gamma almost everywhere, missing the change in slope as paths cross the strike. In this [benchmark](tests/pv_tests/pv_second_derivatives.py), [`fuzzy_max`](src/maths/maths.py) integrates a smooth Gaussian exercise indicator within one unit of the strike (ε = 1). The payoff stays exact outside that band.

With `differentiate=True`, `controller.compute_higher_derivatives()` enables a second AAD pass to compute **Gamma**, **Vanna** and **Vomma** from the simulated price. Each scenario uses one million paths for a two-year call with strike 100 and a 5% rate.

![At 30% volatility, Monte Carlo AAD estimates of Gamma, Vanna and Vomma follow the Black–Scholes curves as spot varies from 10 to 300.](docs/img/european_call_greeks_spot.png)

Across 30 spot prices and 30 volatilities, normalized RMSE ranges from **1.87% for Vanna** to **4.22% for Vomma**. We normalize each Greek’s root mean square error by the root mean square of its Black–Scholes values.

![Monte Carlo AAD versus Black–Scholes across 900 scenarios, with normalized errors of 3.10% for Gamma, 1.87% for Vanna and 4.22% for Vomma.](docs/img/european_call_greeks_grid.png)

#### Optional smoothing calibration

The benchmark above uses a fixed width. Pass a `FuzzyConfig` and a positive `num_paths_presim` to calibrate each active smoothing operation separately. Binary options calibrate their indicator for numerical pricing, first-order AAD and Hessians. European options keep the exact payoff for pricing and first-order AAD. Their `max` or `min` operations use calibration when you call `compute_higher_derivatives()`.

This European call example assumes `src` is on the Python path.

```python
from common.enums import SimulationScheme
from controller.controller import SimulationController
from fuzzy_interface import FuzzyConfig
from maths.maths import FuzzyLogicSmoothingType
from metrics.pv_metric import PVMetric
from metrics.risk_metrics import RiskMetrics
from models.black_scholes import BlackScholesModel
from products.equity import Equity
from products.european_option import EuropeanOption, OptionType
from products.netting_set import NettingSet

product = EuropeanOption(Equity(), 2.0, 100.0, OptionType.CALL)
product.smoothing_type = FuzzyLogicSmoothingType.GAUSSIAN
controller = SimulationController(
    netting_sets=[NettingSet("option", [product])],
    model=BlackScholesModel(0.0, 100.0, 0.05, 0.3),
    risk_metrics=RiskMetrics([PVMetric()]),
    num_paths_presim=40_000,
    num_paths_mainsim=200_000,
    num_steps=1,
    simulation_scheme=SimulationScheme.ANALYTICAL,
    differentiate=True,
    fuzzy_config=FuzzyConfig(quantile=0.20, report_main_coverage=True),
)
controller.compute_higher_derivatives()
results = controller.run_simulation()
for node in results.fuzzy_diagnostics:
    print(node.label, node.width, node.eps, node.coverage, node.main_coverage)
```

The half-width is the specified quantile of `abs(x - y)` for extrema or `abs(z)` for an indicator. A cap on a call uses the already smoothed call as its input. Regression and calibration share the preliminary paths. Only the width calculation runs without gradients. The target fraction counts both sides of the boundary together. Ties and width limits can change the observed coverage. Check the price and Greeks across several quantiles before choosing one.

- Without `fuzzy_config`, the existing product settings apply. Binary options default to a fixed linear indicator outside Hessian runs.
- For adaptive binary Hessians, choose `GAUSSIAN` or `SYMMETRIC_SMOOTH`. The latter uses sigmoid steepness `eps = log(99) / width` for a 1%–99% transition.
- Set `product.fuzzy_requests[0].quantile` to override the target locally, or `.fixed_parameter` to supply a fixed value. `FuzzyConfig` accepts `max_width` and an optional `fallback_width` for empty samples or zero quantiles. The [capped call test](tests/pytests/test_fuzzy_controller.py) shows how to declare two requests in one product.

---

### Exposure Profiles

Expected and potential future exposure for a bermudan swaption:

![Exposure profiles](docs/img/exposure_bermudan_swaption.png)

---

### CVA vs Correlation – Payer Interest Rate Swap (WWR)

CVA of a payer interest rate swap as a function of the correlation ρ between the short rate (Vasicek)
and the default intensity (CIR++). Positive correlation between rates and intensity induces **wrong-way risk**, so CVA
**increases** with ρ. Negative correlation generates **right-way risk**. Error bars show Monte Carlo
standard errors.

![CVA vs Correlation – Payer Swap](docs/img/cva_payer_swap.png)

---

### Heston Model – Calibration, Pricing, and Sensitivities

The Heston stochastic volatility model is calibrated to equity option data and used for pricing, risk, and convergence analysis.
- Pricing uses the Quadratic–Exponential (QE) scheme of Andersen (2007)
- Fuzzy-logic smoothing is applied at the QE branching threshold to ensure numerical stability and full compatibility with pathwise AAD
- Greeks (Delta, Vega) computed via AAD are validated against analytic finite differences
- Convergence of Euler vs QE is analyzed with Monte Carlo error bars

![QE scheme analytcs (incl. greeks)](docs/img/heston_model_test.png)

The QE scheme with fuzzy branching delivers accurate prices, stable sensitivities, and significantly faster convergence than Euler discretization, while remaining fully differentiable.


## Notebooks

Interactive **Jupyter Notebooks** are provided to demonstrate and explain key components of the Monte Carlo Engine.  
These notebooks serve both as **tutorials** and as **technical deep dives**, and are currently under development.

### Available Notebooks

#### **1. American & Bermudan Option Valuation**
- Illustration of regression-based continuation value estimation (Longstaff–Schwartz)
- Early-exercise regions visualized
- Comparison of:
  - Standard Monte Carlo
  - Least-Squares Monte Carlo (LSM)
  - Machine-learning–based approaches (e.g. Reinforcement Learning)
- Sensitivity analysis with adjoint differentiation

#### **2. Credit Derivatives & Basket CDS Pricing**
- Bootstrapping hazard rates from market CDS spreads
- Pricing of:
  - Single-name CDS
  - First-to-default and k-th-to-default basket CDS
- Copula-based dependency modeling:
  - Gaussian copula
  - t-copula
- Monte Carlo estimation of portfolio loss distribution
- CVA-style exposure profiles for credit instruments

### Additional Notebooks (Planned)
- Libor Market Model (LMM) simulation examples  
- Wrong-way risk analysis for swaps and structured credit  
- Exposure, EE/EPE/PFE profiles for various asset classes  
- Full xVA stack demonstration (CVA/DVA/FVA/MVA/KVA)

---

## Roadmap

- [x] Add credit derivatives (e.g. CDS, basket CDS)  
- [x] Add `ModelConfig` to configure and simulate several models simultaneously  
- [ ] Extend the request interface to support composite requests  
- [ ] Add **Libor Market Model (LMM)**  
- [ ] Add **Merton** jump-diffusion model  
- [x] Introduce netting sets and collateralization (CSA, margining)  
- [ ] Extend xVA stack (DVA, FVA, MVA, KVA)

---

## Installation & Quick Start

You can run **montecarlo-risk-engine** either:

- directly on your machine using Python, or  
- inside a **Docker container** (recommended for zero-configuration setup)

---

### 🔧 Option 1 — Local Installation (Python)

```bash
git clone https://github.com/konstantineder/montecarlo-risk-engine.git
cd montecarlo-risk-engine
python3.12 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# or:
.\.venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 🔧 Option 2 — Run with Docker (works out of the box)

```bash
docker build -t mcengine .
docker run -it mcengine python tests/pv_tests/pv_european_option.py
```
