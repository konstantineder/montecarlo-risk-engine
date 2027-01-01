"""Compile a valuation DAG and execute it in a fresh run context."""
from dataclasses import dataclass
from copy import deepcopy

from execution.context import RunContext, clone_contracts
from graph.core import CompiledGraph
from graph.metric_graph import MetricGraphBuilder, NettingOutputs
from graph.product_graph import ProductGraphBuilder, ProductOutputs
from graph.model_requests import ModelRequestNode, ValuationGraphBuilder
from graph.valuation import ValuationMode


@dataclass(frozen=True)
class GraphProgram:
    graph: CompiledGraph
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
    parameters: tuple = ()
    random_streams: tuple = ()

    def new_context(self, controller):
        netting_sets, metrics = clone_contracts(
            (self.netting_sets, self.metrics), snapshot_constants=True,
        )
        return RunContext(
            controller=controller, netting_sets=list(netting_sets), metrics=list(metrics),
            regression_function=controller.regression_function,
            parameters=self.parameters, random_streams=deepcopy(self.random_streams),
        )


def compile_program(controller):
    """Bind run-local copies of the contracts, then construct the graph.

    A program contains structural metadata only. Bindings keep private contract
    templates so the same compiled program can create independent run contexts.
    """
    netting, metrics = clone_contracts((
        controller.netting_sets, controller.risk_metrics.metrics,
    ), snapshot_constants=True)
    products = [product for netting_set in netting for product in netting_set.products]
    for product in products:
        product.requires_fuzzy_logic = controller.requires_higher_order_derivatives

    builder = ValuationGraphBuilder(
        controller.execution_plan.simulation_dates, deduplicate=controller.enable_graph_cse,
    )
    product_builder = ProductGraphBuilder(controller, products, builder)
    trades = tuple(product.build_graph(product_builder, index) for index, product in enumerate(products))

    metrics_builder = MetricGraphBuilder(controller, builder, metrics, netting)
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
        graph, trades, tuple(netting_outputs), tuple(metric_outputs),
    )
    bindings = GraphBindings(
        tuple(netting), tuple(metrics),
        parameters=tuple(builder.inputs.parameters),
        random_streams=tuple(builder.inputs.random_streams),
    )
    return program, bindings
