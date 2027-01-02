"""Small, deterministic DAG infrastructure. Nodes never own run values."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar, Hashable, Iterable, Sequence
from collections import Counter, defaultdict
import heapq


class Phase(IntEnum):
    STATIC = 0
    PRE = 1
    MAIN = 2


@dataclass(frozen=True, order=True)
class NodeHandle:
    index: int


@dataclass(frozen=True)
class Node:
    phase: Phase
    dependencies: tuple[NodeHandle, ...] = ()
    deduplicate: ClassVar[bool] = True

    def evaluate(self, inputs: tuple[Any, ...], context: Any) -> Any:
        raise NotImplementedError

    def batch_key(self) -> Hashable | None:
        """Only operations declaring compatibility may be batched."""
        return None

    def evaluate_batch(self, inputs: tuple[tuple[Any, ...], ...], context: Any) -> tuple[Any, ...]:
        return tuple(self.evaluate(values, context) for values in inputs)


class NodeRegistry:
    def __init__(self, deduplicate: bool = True) -> None:
        self.deduplicate = deduplicate
        self.nodes: list[Node] = []
        self._handles: dict[Node, NodeHandle] = {}

    def register(self, node: Node) -> NodeHandle:
        key = node if self.deduplicate and node.deduplicate else None
        if key is not None:
            existing = self._handles.get(key)
            if existing is not None:
                return existing
        handle = NodeHandle(len(self.nodes))
        self.nodes.append(node)
        if key is not None:
            self._handles[key] = handle
        return handle


@dataclass(frozen=True)
class CompiledGraph:
    nodes: tuple[Node, ...]
    schedule: tuple[NodeHandle, ...]
    outputs: tuple[NodeHandle, ...]
    execution_groups: tuple[tuple[NodeHandle, ...], ...] = ()


class GraphCompiler:
    @staticmethod
    def compile(nodes: Sequence[Node], outputs: Iterable[NodeHandle], *,
                batch_regressions: bool = False) -> CompiledGraph:
        nodes = tuple(nodes)
        outputs = tuple(outputs)
        visited: set[NodeHandle] = set()
        visiting: set[NodeHandle] = set()
        ordered: list[NodeHandle] = []

        def visit(root: NodeHandle) -> None:
            # Iterative DFS also supports long, sequential product timelines.
            stack = [(root, False)]
            while stack:
                handle, expanded = stack.pop()
                if not 0 <= handle.index < len(nodes):
                    raise ValueError(f"Unknown graph handle: {handle}")
                if handle in visited:
                    continue
                if expanded:
                    visiting.remove(handle)
                    visited.add(handle)
                    ordered.append(handle)
                    continue
                if handle in visiting:
                    raise ValueError("Cycle in execution graph")
                visiting.add(handle)
                node = nodes[handle.index]
                stack.append((handle, True))
                for dependency in reversed(node.dependencies):
                    if not 0 <= dependency.index < len(nodes):
                        raise ValueError(f"Unknown graph dependency: {dependency}")
                    if nodes[dependency.index].phase > node.phase:
                        raise ValueError("Node depends on a later execution phase")
                    stack.append((dependency, False))

        for output in outputs:
            visit(output)
        # Stable phase sort preserves the topological order within each phase.
        ordered.sort(key=lambda handle: nodes[handle.index].phase)
        if batch_regressions:
            groups = GraphCompiler._execution_groups(nodes, ordered)
            if any(len(group) > 1 for group in groups):
                return CompiledGraph(nodes, tuple(h for group in groups for h in group), outputs, groups)
        return CompiledGraph(nodes, tuple(ordered), outputs)

    @staticmethod
    def _execution_groups(nodes: Sequence[Node], ordered: Sequence[NodeHandle]) -> tuple[tuple[NodeHandle, ...], ...]:
        """Schedule ready fits together, preserving barriers and stream order.

        Independent ordinary nodes are evaluated first to expose compatible
        targets. A fit dependent on a later exercise/fit cannot enter the
        same ready frontier. Non-deduplicable nodes retain their relative order.
        """
        keys = {handle: nodes[handle.index].batch_key() for handle in ordered}
        counts = Counter((nodes[h.index].phase, key) for h, key in keys.items() if key is not None)
        if not any(count > 1 for count in counts.values()):
            return ()

        groups: list[tuple[NodeHandle, ...]] = []
        order = {handle: index for index, handle in enumerate(ordered)}
        for phase in Phase:
            handles = [h for h in ordered if nodes[h.index].phase == phase]
            dependencies = {
                h: {d for d in nodes[h.index].dependencies if nodes[d.index].phase == phase}
                for h in handles
            }
            previous_effect = None
            for handle in handles:
                if not nodes[handle.index].deduplicate:
                    if previous_effect is not None:
                        dependencies[handle].add(previous_effect)
                    previous_effect = handle

            successors: dict[NodeHandle, list[NodeHandle]] = defaultdict(list)
            for handle, deps in dependencies.items():
                for dependency in deps:
                    successors[dependency].append(handle)
            outstanding = {h: len(deps) for h, deps in dependencies.items()}
            ordinary: list[tuple[int, NodeHandle]] = []
            ready_batches: dict[Hashable, list[NodeHandle]] = defaultdict(list)

            def enqueue(handle: NodeHandle) -> None:
                key = keys[handle]
                if key is not None and counts[(phase, key)] > 1:
                    ready_batches[key].append(handle)
                else:
                    heapq.heappush(ordinary, (order[handle], handle))

            def complete(handle: NodeHandle) -> None:
                for successor in successors[handle]:
                    outstanding[successor] -= 1
                    if outstanding[successor] == 0:
                        enqueue(successor)

            for h in handles:
                if outstanding[h] == 0:
                    enqueue(h)
            while ordinary or ready_batches:
                while ordinary:
                    _, handle = heapq.heappop(ordinary)
                    groups.append((handle,))
                    complete(handle)
                if ready_batches:
                    # Only nodes ready at this frontier enter a group. Newly
                    # ready fits wait for the next frontier.
                    batches = sorted(ready_batches.values(), key=lambda hs: min(order[h] for h in hs))
                    ready_batches.clear()
                    for batch in batches:
                        group = tuple(sorted(batch, key=order.__getitem__))
                        groups.append(group)
                        for handle in group:
                            complete(handle)
        if sum(map(len, groups)) != len(ordered):
            raise ValueError("Incomplete graph schedule")
        return tuple(groups)


class GraphBuilder:
    """Construction facade shared by request, product and metric builders."""

    def __init__(self, deduplicate: bool = True) -> None:
        self.registry = NodeRegistry(deduplicate)

    def register(self, node: Node) -> NodeHandle:
        return self.registry.register(node)

    def compile(self, outputs: Iterable[NodeHandle], *, batch_regressions: bool = False) -> CompiledGraph:
        return GraphCompiler.compile(self.registry.nodes, outputs, batch_regressions=batch_regressions)


class ValueStore:
    def __init__(self) -> None:
        self._values: dict[NodeHandle, Any] = {}

    def put(self, handle: NodeHandle, value: Any) -> None:
        self._values[handle] = value

    def get(self, handle: NodeHandle) -> Any:
        return self._values[handle]


class GraphExecutor:
    def execute(self, graph: CompiledGraph, context: Any) -> tuple[Any, ...]:
        if not graph.execution_groups:
            for handle in graph.schedule:
                node = graph.nodes[handle.index]
                inputs = tuple(context.values.get(dep) for dep in node.dependencies)
                context.values.put(handle, node.evaluate(inputs, context))
        else:
            for group in graph.execution_groups:
                node = graph.nodes[group[0].index]
                if len(group) == 1:
                    inputs = tuple(context.values.get(dep) for dep in node.dependencies)
                    context.values.put(group[0], node.evaluate(inputs, context))
                    continue
                batch_inputs = tuple(
                    tuple(context.values.get(dep) for dep in graph.nodes[h.index].dependencies)
                    for h in group
                )
                results = node.evaluate_batch(batch_inputs, context)
                for handle, value in zip(group, results, strict=True):
                    context.values.put(handle, value)
        return tuple(context.values.get(handle) for handle in graph.outputs)
