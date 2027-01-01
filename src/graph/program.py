"""Compile a valuation DAG and execute it in a fresh run context."""
from dataclasses import dataclass
from copy import deepcopy

import torch

from execution.context import RunContext, clone_contracts
from graph.core import CompiledGraph, GraphBuilder, GraphExecutor
from graph.inputs import InputGraph
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from graph.product_graph import ProductGraphBuilder, ProductOutputs
from graph.requests import ModelRequestNode, RequestGraph, RequestPlan, RequestPlanner
from graph.valuation import ValuationMode


@dataclass(frozen=True)
class GraphProgram:
    graph: CompiledGraph
    requests: RequestPlan
    trades: tuple[ProductOutputs, ...]
    netting: tuple[NettingOutputs, ...]
    metric_outputs: tuple[tuple, ...]
    @property
    def product_cse_hits(self):
        return len(self.trades) - len(set(self.trades))


@dataclass(frozen=True)
class GraphBindings:
    """Private, pre-bound contract templates, never evaluated directly."""

    netting_sets: tuple
    metrics: tuple
    composites: tuple
    parameters: tuple = ()
    random_streams: tuple = ()

    def new_context(self, controller):
        netting_sets, metrics, composites = clone_contracts(
            (self.netting_sets, self.metrics, self.composites),
            snapshot_constants=True,
        )
        products = [product for netting_set in netting_sets for product in netting_set.products]
        return RunContext(
            controller, products, list(netting_sets), list(metrics),
            controller.regression_function, list(composites), self.parameters, deepcopy(self.random_streams),
        )


def compile_program(controller):
    """Bind run-local copies of the contracts, then construct the graph.

    A program contains structural metadata only. Bindings keep private contract
    templates so the same compiled program can create independent run contexts.
    """
    netting, metrics, spot_requests, numeraire_requests = clone_contracts((
        controller.netting_sets, controller.risk_metrics.metrics,
        controller.spot_requests, controller.numeraire_requests,
    ), snapshot_constants=True)
    products = [product for netting_set in netting for product in netting_set.products]
    for product in products:
        product.regression_coeffs = None
        product.requires_fuzzy_logic = controller.requires_higher_order_derivatives

    planner = RequestPlanner(controller.execution_plan.simulation_dates)
    for product in products:
        planner.bind_product(product)
    for (date, asset), request in spot_requests.items():
        planner.register_atomic(date, asset, request)
    for (date, asset), request in numeraire_requests.items():
        planner.register_atomic(date, asset, request)
    metric_requests = [
        planner.bind_reporting(metric.get_requests(), controller.execution_plan.reporting_dates)
        for metric in metrics
    ]

    request_plan = planner.freeze()
    builder = GraphBuilder(deduplicate=controller.enable_graph_cse)
    input_graph = InputGraph(builder)
    requests = RequestGraph(builder, request_plan, planner.composite_templates, input_graph)
    product_builder = ProductGraphBuilder(
        controller, products, builder, requests, spot_requests, numeraire_requests, input_graph
    )
    trades = tuple(product.build_graph(product_builder, index) for index, product in enumerate(products))

    metrics_builder = MetricGraphBuilder(controller, builder, requests, metrics, netting, metric_requests)
    netting_outputs = []
    metric_outputs = []
    offset = 0
    for index, netting_set in enumerate(netting):
        count = len(netting_set.products)
        inputs = metrics_builder.build_netting(index, trades[offset:offset + count])
        netting_outputs.append(inputs)
        metric_outputs.append(tuple(
            metric.build_graph(metrics_builder, metric_idx, index, inputs)
            for metric_idx, metric in enumerate(metrics)
        ))
        offset += count

    roots = [handle for group in metric_outputs for handle in group]
    # Diagnostic outputs are not production dependencies. Explicitly retain
    # them when observing frozen pathwise benchmarks.
    if controller.capture_graph_diagnostics:
        for trade in trades:
            roots.extend(handle for handle in (trade.cashflows, trade.exposures) if handle is not None)
            roots.extend(trade.events)
        for output in netting_outputs:
            if controller.risk_metrics.requires_discounted_cashflows():
                roots.append(output.cashflows)
            if controller.risk_metrics.requires_exposure_profiles():
                roots.extend((output.exposure_profiles, output.unsecured_exposures))

    graph = builder.compile(roots)
    if controller.valuation_mode == ValuationMode.ANALYTICAL_ONLY and any(
        isinstance(graph.nodes[handle.index], ModelRequestNode) for handle in graph.schedule
    ):
        raise ValueError("Analytical-only valuation requires a graph without model path requests.")
    program = GraphProgram(
        graph, request_plan, trades, tuple(netting_outputs), tuple(metric_outputs),
    )
    bindings = GraphBindings(
        tuple(netting), tuple(metrics), tuple(planner.composite_templates),
        parameters=tuple(input_graph.parameters),
        random_streams=tuple(input_graph.random_streams),
    )
    return program, bindings


def run_graph(controller):
    program, bindings = compile_program(controller)
    context = bindings.new_context(controller)
    # The existing simulation engine seeds PyTorch globally. Isolate that
    # side effect without changing the historical per-phase random sequences.
    with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(controller.differentiate):
        GraphExecutor().execute(program.graph, context)
    controller._observe_graph_result(program, context)
    results = [[context.values.get(handle) for handle in group] for group in program.metric_outputs]
    return controller._build_simulation_results(results)
