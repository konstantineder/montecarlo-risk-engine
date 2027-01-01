"""Metric and netting graph: aggregate signed paths before applying metrics."""
from collections import Counter
from dataclasses import dataclass

import torch

from common.packages import FLOAT, device
from graph.core import Node, NodeHandle, Phase
from graph.nodes import AddNode, CollateralNode, MultiplicityNode, ZeroNode
from metrics.metric import PathwisePrimitive


@dataclass(frozen=True)
class NettingOutputs:
    cashflows: NodeHandle
    exposure_profiles: NodeHandle
    unsecured_exposures: NodeHandle
    analytical_pv: NodeHandle
    has_pathwise_pv: bool


@dataclass(frozen=True)
class MetricNode(Node):
    metric: int = 0
    netting_set: int = 0
    request_handles: tuple[int, ...] = ()
    needs_pv: bool = False
    needs_exposure: bool = False
    has_pathwise_pv: bool = False

    def evaluate(self, inputs, context):
        metric = context.metrics[self.metric]
        netting_set = context.netting_sets[self.netting_set]
        if not metric.applies_to(netting_set):
            zero = torch.zeros((), dtype=FLOAT, device=device)
            return [(zero, zero)]

        values = iter(inputs)
        analytical_value = next(values) if self.needs_pv else None
        cfs = next(values) if self.has_pathwise_pv else None
        exposures = next(values) if self.needs_exposure else []
        return metric.evaluate_graph(
            cfs=cfs, exposures=exposures, analytical_value=analytical_value,
            has_pathwise_pv=self.has_pathwise_pv,
            resolved_requests=[dict(zip(self.request_handles, values)), {}],
            netting_set=netting_set, model=context.model,
        )


class MetricGraphBuilder:
    def __init__(self, controller, registry, requests, metrics, netting_sets, metric_requests):
        self.controller = controller
        self.registry = registry
        self.requests = requests
        self.metrics = metrics
        self.netting_sets = netting_sets
        self.metric_requests = metric_requests

    def _sum(self, phase, initial, handles):
        result = self.registry.register(initial)
        # Group only identical graph handles within this netting set and
        # primitive. Do not lose their position multiplicities or net exposures
        # after applying a nonlinear risk metric.
        terms = (
            Counter(handles).items() if self.controller.enable_graph_cse
            else ((handle, 1) for handle in handles)
        )
        for handle, count in terms:
            if count > 1:
                handle = self.registry.register(MultiplicityNode(phase, (handle,), count=count))
            result = self.registry.register(AddNode(phase, (result, handle)))
        return result

    def build_netting(self, netting_index, trades):
        phase = Phase.MAIN
        n_dates = len(self.controller.execution_plan.exposure_dates)
        pathwise = [trade.cashflows for trade in trades
                    if trade.cashflows is not None and trade.analytical_pv is None]
        cfs = self._sum(phase, ZeroNode(phase), pathwise)
        profiles = self._sum(
            phase, ZeroNode(phase, shape=(n_dates,), path_axis=1),
            [trade.exposures for trade in trades if trade.exposures is not None]
            if self.controller.risk_metrics.requires_exposure_profiles() else [],
        )
        analytic = self._sum(
            Phase.STATIC, ZeroNode(Phase.STATIC, path_axis=None),
            [trade.analytical_pv for trade in trades if trade.analytical_pv is not None],
        )
        unsecured = self.registry.register(CollateralNode(phase, (profiles,), netting_index))
        return NettingOutputs(cfs, profiles, unsecured, analytic, bool(pathwise))

    def build_metric(self, metric_index, netting_index, inputs):
        metric = self.metrics[metric_index]
        if not metric.applies_to(self.netting_sets[netting_index]):
            return self.registry.register(MetricNode(Phase.STATIC, metric=metric_index, netting_set=netting_index))
        requirements = metric.get_requirements()
        needs_pv = PathwisePrimitive.DISCOUNTED_CASHFLOWS in requirements
        needs_exposure = PathwisePrimitive.EXPOSURE_PROFILES in requirements
        has_pathwise_pv = needs_pv and inputs.has_pathwise_pv
        handles = self.metric_requests[metric_index]
        dependencies = []
        if needs_pv:
            dependencies.append(inputs.analytical_pv)
        if has_pathwise_pv:
            dependencies.append(inputs.cashflows)
        if needs_exposure:
            dependencies.append(inputs.unsecured_exposures)
        dependencies.extend(self.requests.atomic(Phase.MAIN, handle) for handle in handles)
        phase = Phase.MAIN if has_pathwise_pv or needs_exposure or handles else Phase.STATIC
        return self.registry.register(MetricNode(
            phase, tuple(dependencies),
            metric=metric_index,
            netting_set=netting_index,
            request_handles=handles,
            needs_pv=needs_pv,
            needs_exposure=needs_exposure,
            has_pathwise_pv=has_pathwise_pv,
        ))
