"""Small, deterministic DAG infrastructure. Nodes never own run values."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar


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

    def evaluate(self, inputs: tuple[Any, ...], context):
        raise NotImplementedError


class NodeRegistry:
    def __init__(self, deduplicate=True):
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


class GraphCompiler:
    @staticmethod
    def compile(nodes, outputs):
        nodes = tuple(nodes)
        outputs = tuple(outputs)
        visited = set()
        visiting = set()
        ordered = []

        def visit(root):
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
        return CompiledGraph(nodes, tuple(ordered), outputs)


class GraphBuilder:
    """Construction facade shared by request, product and metric builders."""

    def __init__(self, deduplicate=True):
        self.registry = NodeRegistry(deduplicate)

    def register(self, node: Node) -> NodeHandle:
        return self.registry.register(node)

    def compile(self, outputs) -> CompiledGraph:
        return GraphCompiler.compile(self.registry.nodes, outputs)


class ValueStore:
    def __init__(self):
        self._values: dict[NodeHandle, Any] = {}

    def put(self, handle, value):
        self._values[handle] = value

    def get(self, handle):
        return self._values[handle]


class GraphExecutor:
    def execute(self, graph: CompiledGraph, context):
        for handle in graph.schedule:
            node = graph.nodes[handle.index]
            inputs = tuple(context.values.get(dep) for dep in node.dependencies)
            context.values.put(handle, node.evaluate(inputs, context))
        return tuple(context.values.get(handle) for handle in graph.outputs)
