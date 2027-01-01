"""Typed immutable request identities and phase-local request graph nodes.

The integer handles on copied contracts are a compatibility adapter for existing
product formulas. Registration never changes the caller's product requests.
"""
from dataclasses import dataclass
from enum import Enum
from numbers import Integral
from typing import ClassVar

from graph.core import Node, Phase
from request_interface.request_types import AtomicRequest, AtomicRequestType


class RequestNamespace(Enum):
    ATOMIC = "atomic"
    COMPOSITE = "composite"


@dataclass(frozen=True)
class RequestHandle:
    namespace: RequestNamespace
    index: int


@dataclass(frozen=True)
class AtomicRequestKey:
    time_index: int
    asset_id: str | None
    request_type: AtomicRequestType
    request_id: int | None
    time1: float | None
    time2: float | None

    def make_request(self):
        return AtomicRequest(self.request_type, self.time1, self.time2, self.request_id)


@dataclass(frozen=True)
class CompositeRequest:
    index: int
    atomic_handles: tuple[int, ...]


@dataclass(frozen=True)
class RequestPlan:
    atomic: tuple[AtomicRequestKey, ...]
    composite: tuple[CompositeRequest, ...]


@dataclass(frozen=True)
class ModelRequestNode(Node):
    request: AtomicRequestKey | None = None

    def evaluate(self, inputs, context):
        key = self.request
        return context.model.resolve_request(
            key.make_request(), key.asset_id, context.get_paths(self.phase)[:, key.time_index]
        )


@dataclass(frozen=True)
class CompositeRequestNode(Node):
    deduplicate: ClassVar[bool] = False
    composite: CompositeRequest | None = None

    def evaluate(self, inputs, context):
        requests = dict(zip(self.composite.atomic_handles, inputs))
        return context.composites[self.composite.index].get_value(requests)


class RequestPlanner:
    def __init__(self, dates):
        self.date_indices = {date: idx for idx, date in enumerate(dates)}
        self.atomic = []
        self.composite = []
        self.composite_templates = []
        self._indices = {}

    def register_atomic(self, date, asset, request):
        key = AtomicRequestKey(
            self.date_indices[float(date)], asset, request.request_type, request.id,
            None if request.time1 is None else float(request.time1),
            None if request.time2 is None else float(request.time2),
        )
        if key not in self._indices:
            self._indices[key] = len(self.atomic)
            self.atomic.append(key)
        index = self._indices[key]
        request.set_handle(index)
        return RequestHandle(RequestNamespace.ATOMIC, index)

    def register_composite(self, date, request):
        # Do not rely on legacy underlying equality: it omits contract terms
        # for some bond and swap variants.
        handles = []
        for (_, asset), requests in request.get_atomic_requests().items():
            for child in requests:
                handles.append(self.register_atomic(date, asset, child).index)
        children = tuple(dict.fromkeys(handles))
        index = len(self.composite)
        self.composite.append(CompositeRequest(index, children))
        self.composite_templates.append(request)
        request.set_handle(index)
        return RequestHandle(RequestNamespace.COMPOSITE, index)

    def bind_product(self, product):
        for index, requests in product.get_underlying_requests().items():
            for request in requests:
                self.register_composite(product.modeling_timeline[index], request)
        for (index, asset), requests in product.get_atomic_requests().items():
            for request in requests:
                self.register_atomic(product.modeling_timeline[index], asset, request)

    def bind_reporting(self, requests, reporting_dates):
        handles = []
        for (date, asset), group in requests.items():
            date = reporting_dates[date] if isinstance(date, Integral) else date
            for request in group:
                handles.append(self.register_atomic(date, asset, request).index)
        return tuple(dict.fromkeys(handles))

    def freeze(self):
        return RequestPlan(tuple(self.atomic), tuple(self.composite))


class RequestGraph:
    def __init__(self, registry, plan, templates, inputs):
        self.registry = registry
        self.plan = plan
        self.templates = templates
        self.inputs = inputs
        self._atomic = {}
        self._composite = {}

    def register(self, node):
        return self.registry.register(node)

    def tensor(self, tensor):
        return self.inputs.tensor(tensor)

    def atomic(self, phase, index):
        key = phase, index
        if key not in self._atomic:
            self._atomic[key] = self.register(ModelRequestNode(phase, request=self.plan.atomic[index]))
        return self._atomic[key]

    def composite(self, phase, index):
        key = phase, index
        if key not in self._composite:
            underlying = self.templates[index].underlying_asset
            handle = underlying.build_underlying_graph(self, phase)
            if handle is None:
                request = self.plan.composite[index]
                dependencies = tuple(self.atomic(phase, child) for child in request.atomic_handles)
                handle = self.register(CompositeRequestNode(phase, dependencies, request))
            self._composite[key] = handle
        return self._composite[key]
