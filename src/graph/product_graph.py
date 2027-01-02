"""Build the backward PRE and chronological MAIN DAG for a product."""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import torch

from graph.core import GraphBuilder, Node, NodeHandle, Phase
from graph.inputs import GraphInputBuilder
from graph.model_requests import ModelRequestBuilder
from graph.nodes import (
    AddNode, ContinuationNode, DivideNode, InitialStateNode, MultiplyNode,
    RegressionBasisNode, RegressionNode, StackNode, TupleItemNode, ZeroNode,
)
from graph.valuation import AnalyticalPV, AnalyticalExposure, ValuationMode
from common.enums import ModelRequestType

if TYPE_CHECKING:
    from controller.controller import SimulationController
    from products.product import Product

@dataclass(frozen=True)
class ProductOutputs:
    cashflows: NodeHandle | None
    exposures: NodeHandle | None
    analytical_pv: NodeHandle | None
    events: tuple[NodeHandle, ...]

class ProductGraphBuilder:
    def __init__(self, controller: "SimulationController", products: Sequence["Product"],
                 registry: GraphBuilder, inputs: GraphInputBuilder, requests: ModelRequestBuilder) -> None:
        self.controller = controller
        self.products = products
        self.registry = registry
        self.plan = controller.execution_plan
        self.regression_degree = controller.regression_function.get_degree()
        self.inputs = inputs
        self.requests = requests

    def model_request(self, phase: Phase, request_type: ModelRequestType, asset_id: str | None,
                      date: float, *, time1: float | None = None, time2: float | None = None,
                      request_id: int | None = None) -> NodeHandle:
        return self.requests.model_request(phase, request_type, asset_id, date,
                                           time1=time1, time2=time2, request_id=request_id)

    def spot(self, phase: Phase, asset_id: str | None, date: float) -> NodeHandle:
        return self.requests.spot(phase, asset_id, date)

    def numeraire(self, phase: Phase, date: float) -> NodeHandle:
        return self.requests.numeraire(phase, date)

    def tensor(self, tensor: torch.Tensor) -> NodeHandle:
        return self.inputs.tensor(tensor)

    def _initial_state(self, trade: int, phase: Phase, all_states: bool = False) -> NodeHandle:
        product = self.products[trade]
        return self.register(InitialStateNode(
            phase, num_states=product.get_num_states(), dtype=product.get_state_dtype(),
            initial_state=0 if all_states else product.get_initial_state(), all_states=all_states,
        ))

    def _lookup_state(self, trade: int, phase: Phase, values: NodeHandle, state: NodeHandle) -> NodeHandle:
        return self.products[trade].build_state_lookup_graph(
            self, trade, phase, values, state
        )

    def register(self, node: Node) -> NodeHandle:
        return self.registry.register(node)

    def _event(self, trade: int, phase: Phase, event: int, state: NodeHandle,
               coefficients: NodeHandle | None) -> tuple[NodeHandle, NodeHandle, NodeHandle]:
        transition = self.products[trade].build_event_graph(
            self, trade, phase, event, state, coefficients
        )
        next_state = self.register(TupleItemNode(phase, (transition,), 0))
        cashflows = self.register(TupleItemNode(phase, (transition,), 1))
        return transition, next_state, cashflows

    def _market_inputs(self, trade: int, phase: Phase, date: float) -> tuple[NodeHandle, NodeHandle]:
        asset = self.products[trade].get_asset_id()
        return self.spot(phase, asset, date), self.numeraire(phase, date)

    def _fit_coefficients(self, trade: int) -> tuple[dict[float, NodeHandle], dict[float, NodeHandle]]:
        """Stitch together cached future cashflows using hypothetical states.

        Each backward window consumes already-fitted future exercise coefficients;
        no coefficient is written back into a product.
        """
        product = self.products[trade]
        n_states = product.get_num_states()
        phase = Phase.PRE
        exercise_fits: dict[float, NodeHandle] = {}
        exposure_fits: dict[float, NodeHandle] = {}
        last_event = len(product.product_timeline)
        zero = self.register(ZeroNode(phase, shape=(n_states,), use_default_dtype=True))
        tails: dict[int, NodeHandle] = {last_event: zero}
        exercise_dates = set(product.regression_timeline.tolist())
        events = self.plan.trades[trade].event_dates

        for step in self.plan.trades[trade].regression_steps:
            if step.next_event < last_event:
                state = self._initial_state(trade, phase, all_states=True)
                step_cashflows = zero
                for index in range(step.next_event, last_event):
                    coefficients = exercise_fits.get(events[index])
                    _, state, cashflows = self._event(trade, phase, index, state, coefficients)
                    step_cashflows = self.register(AddNode(phase, (step_cashflows, cashflows), preserve_left_dtype=True))
                tail = self._lookup_state(trade, phase, tails[last_event], state)
                tails[step.next_event] = self.register(AddNode(phase, (step_cashflows, tail)))
                last_event = step.next_event

            spot, numeraire = self._market_inputs(trade, Phase.PRE, step.date)
            basis = self.register(RegressionBasisNode(phase, (spot,)))
            target = self.register(MultiplyNode(phase, (numeraire, tails[step.next_event])))
            fit = self.register(RegressionNode(phase, (basis, target)))
            if step.date in exercise_dates:
                exercise_fits[step.date] = fit
            if step.exposure_index is not None:
                exposure_fits[step.date] = fit
        return exercise_fits, exposure_fits

    def _valuation_policy(self, trade: int) -> tuple[bool, bool]:
        product = self.products[trade]
        controller = self.controller
        analytic_pv = controller.uses_analytical_pv(product)
        analytic_exposure = controller.uses_analytical_exposure(product)
        if controller.valuation_mode == ValuationMode.ANALYTICAL_ONLY:
            if controller.risk_metrics.requires_exposure_profiles():
                raise ValueError("Analytical-only valuation cannot evaluate pathwise exposure metrics.")
            if not analytic_pv:
                raise ValueError(f"No analytical PV available for {product.get_name()}.")
        return analytic_pv, analytic_exposure

    def build_product(self, trade: int) -> ProductOutputs:
        """Construct each position independently; the registry interns its operations."""
        product = self.products[trade]
        has_pv = self.controller.risk_metrics.requires_discounted_cashflows()
        has_exposure = self.controller.risk_metrics.requires_exposure_profiles()
        analytic_pv, analytic_exposure = self._valuation_policy(trade)
        pv = None
        if has_pv and analytic_pv:
            pv = AnalyticalPV().build_graph(self, trade, Phase.STATIC)
        if pv is not None and not has_exposure:
            return ProductOutputs(None, None, pv, ())

        exercise_fits: dict[float, NodeHandle] = {}
        exposure_fits: dict[float, NodeHandle] = {}
        if len(product.regression_timeline) or (has_exposure and not analytic_exposure):
            exercise_fits, exposure_fits = self._fit_coefficients(trade)

        phase = Phase.MAIN
        state = self._initial_state(trade, phase)
        cashflows = self.register(ZeroNode(phase, shape=(1,)))
        events = self.plan.trades[trade].event_dates
        event_handles = []
        next_event = 0

        def advance(end_index: int) -> None:
            nonlocal state, cashflows, next_event
            while next_event < end_index:
                transition, state, event_cashflows = self._event(
                    trade, phase, next_event, state, exercise_fits.get(events[next_event])
                )
                event_handles.append(transition)
                cashflows = self.register(AddNode(phase, (cashflows, event_cashflows)))
                next_event += 1

        exposures = []
        if has_exposure:
            for date, event_end in zip(self.plan.exposure_dates, self.plan.trades[trade].exposure_event_ends):
                advance(event_end)
                spot, numeraire = self._market_inputs(trade, phase, date)
                if analytic_exposure:
                    value = AnalyticalExposure().build_graph(
                        self, trade, phase, (spot, numeraire), date
                    )
                else:
                    fit = exposure_fits.get(date)
                    if fit is None:
                        fit = self.register(ZeroNode(
                            phase, shape=(product.get_num_states(), self.regression_degree), path_axis=None
                        ))
                    basis = self.register(RegressionBasisNode(phase, (spot,)))
                    continuation = self.register(ContinuationNode(phase, (basis, fit)))
                    realized = self._lookup_state(trade, phase, continuation, state)
                    value = self.register(DivideNode(phase, (realized, numeraire)))
                exposures.append(value)
        if has_pv and pv is None:
            advance(len(events))
        profile = (
            self.register(StackNode(phase, tuple(exposures))) if exposures
            else self.register(ZeroNode(phase, shape=(0, 1), path_axis=1))
        )
        return ProductOutputs(cashflows, profile, pv, tuple(event_handles))
