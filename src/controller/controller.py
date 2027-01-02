from common.packages import *
from common.enums import SimulationScheme, ValuationMode
from typing import Sequence
from metrics.risk_metrics import RiskMetrics
from models.model import Model
from models.model_config import ModelConfig
from controller.simulation_results import SimulationResults
from products.netting_set import NettingSet
from products.product import Product
from collections import defaultdict
from execution.plan import ExecutionPlan
from graph.core import GraphExecutor
from graph.program import compile_program
from maths.regression import RegressionFunction, PolyomialRegression


class SimulationController:
    """
    Simulation Controller to perform Monte Carlo simulation
    and compute metric outputs for each netting set.
    """
    def __init__(
        self, 
        netting_sets        : Sequence[NettingSet],    # Netting sets containing all products to be evaluated
        model               : Model,                  # Model used to simulate paths
        risk_metrics        : RiskMetrics,            # Collection of metrics used to compute outputs
        num_paths_mainsim   : int,                    # Number of Monte Carlo paths used for main simulation
        num_paths_presim    : int,                    # Number of Monte Carlo paths used for pre simulation
        num_steps           : int,                    # Number of time steps used for path simulation
        simulation_scheme   : SimulationScheme,       # Set Simulation Scheme: Schemes currently provided: Analytical, Euler, Milstein
        differentiate       : bool = False,           # Turn differentiation on or off
        regression_function : RegressionFunction = PolyomialRegression(degree=2),
        valuation_mode: ValuationMode = ValuationMode.MONTE_CARLO,
        *,
        exposure_valuation_mode: ValuationMode | None = None,
        enable_graph_cse: bool = True,
        enable_regression_batching: bool = True,
    ):  
        self.enable_graph_cse = enable_graph_cse
        self.enable_regression_batching = enable_regression_batching
        self.valuation_mode = ValuationMode(valuation_mode)
        self._exposure_valuation_mode = (None if exposure_valuation_mode is None
                                         else ValuationMode(exposure_valuation_mode))
        if self._exposure_valuation_mode == ValuationMode.ANALYTICAL_ONLY:
            raise ValueError("Pathwise exposures require Monte Carlo paths.")
        self.risk_metrics = risk_metrics
        netting_sets = list(netting_sets)
        if len(netting_sets) == 0:
            raise ValueError("Provide at least one netting set.")

        seen_products: set[int] = set()
        for netting_set in netting_sets:
            for product in netting_set.products:
                product_id = id(product)
                if product_id in seen_products:
                    raise ValueError("A product instance cannot belong to more than one netting set.")
                seen_products.add(product_id)
                if any(timeline is None for timeline in (
                    product.product_timeline, product.modeling_timeline, product.regression_timeline
                )):
                    raise ValueError(f"{product.get_name()} has no trade timeline; it may only be used as an underlying.")

        products = [product for netting_set in netting_sets for product in netting_set.products]
        self.netting_sets = netting_sets

        self.metric_exposure_timeline = self.risk_metrics.exposure_timeline.clone()
        self.exposure_timeline = self._build_internal_exposure_timeline()
        self._exposure_time_to_idx = {
            float(t.item()): idx for idx, t in enumerate(self.exposure_timeline)
        }
        if len(self.metric_exposure_timeline) > 0:
            self.metric_exposure_indices = torch.tensor(
                [self._exposure_time_to_idx[float(t.item())] for t in self.metric_exposure_timeline],
                dtype=torch.long,
                device=device,
            )
        else:
            self.metric_exposure_indices = torch.zeros(0, dtype=torch.long, device=device)
        self.netting_set_delayed_exposure_indices = self._build_netting_set_delayed_exposure_indices()
        
        if risk_metrics.any_xva:
            if not isinstance(model, ModelConfig):
                raise Exception("ModelConfig needs to be provided for xVA valuation.")

            counterparty_ids = risk_metrics.counterparty_ids
            if not all(
                counterparty in model.id_to_model for counterparty in counterparty_ids
            ):
                raise Exception("Not all models set for xVA valuation.")

        self.products = products
        self.model = model
        self.num_paths_presim = num_paths_presim
        self.num_paths_mainsim = num_paths_mainsim
        self.num_steps = num_steps
        self.simulation_scheme = simulation_scheme
        self.differentiate = differentiate
        self.regression_function=regression_function
        self.requires_higher_order_derivatives=False

        # Set differentiation mode
        # If enabled, differentiation of metric outputs is performed via AAD
        if differentiate:
            self.model.requires_grad()

        # Collect timelines of each product and unify with exposure timeline
        # Remove duplicates and sort timeline
        # Store as common simulation timellne
        prod_times = {float(t.item()) for prod in self.products for t in prod.modeling_timeline}
        exposure_times = {t.item() for t in self.exposure_timeline}
        all_times = sorted(prod_times.union(exposure_times))
        self.simulation_timeline = torch.tensor(all_times, dtype=FLOAT, device=device)

        self.execution_plan = ExecutionPlan.from_controller(self)

    @property
    def exposure_valuation_mode(self) -> ValuationMode:
        """Follow the controller mode unless conditional valuation was explicitly overridden."""
        return self.valuation_mode if self._exposure_valuation_mode is None else self._exposure_valuation_mode

    @property
    def requires_regression(self) -> bool:
        return any(self._product_requires_regression(product) for product in self.products)

    def _build_internal_exposure_timeline(self) -> torch.Tensor:
        if not self.risk_metrics.requires_exposure_profiles():
            return self.risk_metrics.exposure_timeline.clone()

        exposure_times = {float(t.item()) for t in self.risk_metrics.exposure_timeline}
        for netting_set in self.netting_sets:
            if netting_set.is_collateralized():
                delayed_times = netting_set.get_collateral_query_times(self.risk_metrics.exposure_timeline)
                exposure_times.update(float(t.item()) for t in delayed_times)
        return torch.tensor(sorted(exposure_times), dtype=FLOAT, device=device)

    def _build_netting_set_delayed_exposure_indices(self) -> list[torch.Tensor]:
        delayed_indices_per_netting_set: list[torch.Tensor] = []
        num_metric_dates = len(self.metric_exposure_timeline)
        for netting_set in self.netting_sets:
            delayed_indices = torch.full(
                (num_metric_dates,),
                -1,
                dtype=torch.long,
                device=device,
            )
            if netting_set.is_collateralized():
                delayed_times = self.metric_exposure_timeline - netting_set.margin_period_of_risk
                valid = delayed_times >= 0.0
                if torch.any(valid):
                    delayed_indices[valid] = torch.tensor(
                        [
                            self._exposure_time_to_idx[float(t.item())]
                            for t in delayed_times[valid]
                        ],
                        dtype=torch.long,
                        device=device,
                    )
            delayed_indices_per_netting_set.append(delayed_indices)
        return delayed_indices_per_netting_set

    @staticmethod
    def _make_unique_names(base_names: list[str]) -> list[str]:
        counts: dict[str, int] = defaultdict(int)
        unique_names: list[str] = []

        for base_name in base_names:
            counts[base_name] += 1
            occurrence = counts[base_name]
            if occurrence == 1:
                unique_names.append(base_name)
            else:
                unique_names.append(f"{base_name}#{occurrence}")

        return unique_names

    def _product_requires_regression(self, product: Product) -> bool:
        return bool(len(product.regression_timeline)) or (
            self.risk_metrics.requires_exposure_profiles() and not self.uses_analytical_exposure(product)
        )

    def uses_analytical_pv(self, product: Product) -> bool:
        from graph.valuation import AnalyticalPV
        return self.valuation_mode != ValuationMode.MONTE_CARLO and AnalyticalPV().supports(product, self.model)

    def uses_analytical_exposure(self, product: Product) -> bool:
        from graph.valuation import AnalyticalExposure
        return (self.exposure_valuation_mode != ValuationMode.MONTE_CARLO
                and AnalyticalExposure().supports(product, self.model))

    def compute_higher_derivatives(self):
        """Enable computation of second order derivatives."""
        if not self.differentiate:
            raise RuntimeError(
                "Differentiation needs to be activated if higher order "
                "sensitivities should be calculated."
            )
        self.requires_higher_order_derivatives=True

    def _build_simulation_results(self, results):
        # If differentiation is enabled, compute and store first order derivatives
        # via algorithmic adjoint differentiation (AAD) using PyTorch 'autograd' method
        # for each metric output for each product
        grads = []
        higher_grads = []
        if self.differentiate:
            model_params = self.model.get_model_params()
            for prod in results:
                grads_per_metric = []
                for metric in prod:
                    grads_per_eval = []
                    for eval,_ in metric:
                        if eval.requires_grad:
                            _grads = torch.autograd.grad(
                                eval, model_params, retain_graph=True,
                                create_graph=self.requires_higher_order_derivatives,
                                allow_unused=True,
                            )
                        else:
                            _grads = (None,) * len(model_params)
                        grads_per_eval.append(_grads)
                    grads_per_metric.append(grads_per_eval)
                grads.append(grads_per_metric)

            # If higher order derivatives are enabled, the second order derivatives
            # are computed and stored
            if self.requires_higher_order_derivatives:
                for prod_grads in grads:
                    higher_grads_per_metric = []
                    for metric_grads in prod_grads:
                        evaluation_grads = []
                        for eval_grads in metric_grads:
                            higher_grads_per_eval = []
                            for grad in eval_grads:
                                if grad is not None and grad.requires_grad:
                                    _higher_grads = torch.autograd.grad(
                                        grad, model_params, retain_graph=True, allow_unused=True,
                                    )
                                else:
                                    _higher_grads = (None,) * len(model_params)
                                higher_grads_per_eval.append(_higher_grads)
                            evaluation_grads.append(higher_grads_per_eval)
                        higher_grads_per_metric.append(evaluation_grads)
                    higher_grads.append(higher_grads_per_metric)

        netting_set_names = self._make_unique_names([netting_set.get_name() for netting_set in self.netting_sets])
        metric_names = self._make_unique_names([metric.get_name() for metric in self.risk_metrics.metrics])
        model_param_names = self.model.get_model_param_names()

        return SimulationResults(
            results,
            grads,
            higher_grads,
            netting_set_names=netting_set_names,
            metric_names=metric_names,
            model_param_names=model_param_names,
        )

    capture_graph_diagnostics = False

    def _observe_graph_result(self, program, context):
        """Optional diagnostics hook; by default no run values are retained."""

    def run_simulation(self) -> SimulationResults:
        """Compile and execute the valuation graph."""
        program, bindings = compile_program(self)
        context = bindings.new_context(self)

        # Isolate the simulation engine's RNG seeding while retaining the
        # established per-phase random sequences and differentiation settings.
        with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(self.differentiate):
            GraphExecutor().execute(program.graph, context)

            # Reduce samples inside the same autograd context as the pathwise graph.
            results = []
            for group in program.metric_outputs:
                netting_results = []
                for metric, handle in zip(context.metrics, group, strict=True):
                    samples = context.values.get(handle)
                    values, errors = metric.evaluate(samples)
                    # SimulationResults expects one scalar pair per reporting date.
                    pairs = zip(values.reshape(-1), errors.reshape(-1), strict=True)
                    netting_results.append(list(pairs))
                results.append(netting_results)

        self._observe_graph_result(program, context)
        return self._build_simulation_results(results)
