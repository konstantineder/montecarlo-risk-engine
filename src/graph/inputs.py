"""Explicit leaf nodes for contract constants and independently bound tensors."""
from dataclasses import dataclass, field
from copy import deepcopy
from typing import TYPE_CHECKING, Hashable

import numpy as np

import torch

from graph.core import GraphBuilder, Node, NodeHandle, Phase
from graph.structural_keys import constant_key

if TYPE_CHECKING:
    from execution.context import RunContext


@dataclass(frozen=True)
class TensorLiteral:
    """Immutable identity and private snapshot of a non-differentiable tensor."""
    identity: tuple[Hashable, ...]
    value: torch.Tensor = field(compare=False, hash=False, repr=False)


@dataclass(frozen=True)
class ConstantNode(Node):
    literal: TensorLiteral | None = None

    def evaluate(self, inputs: tuple[()], context: "RunContext") -> torch.Tensor:
        # Never expose the compiled snapshot to a run's value store.
        if self.literal is None:
            raise ValueError("ConstantNode needs a tensor literal.")
        return self.literal.value.clone()


@dataclass(frozen=True)
class ParameterNode(Node):
    index: int = 0

    def evaluate(self, inputs: tuple[()], context: "RunContext") -> torch.Tensor:
        return context.parameters[self.index]


@dataclass(frozen=True)
class RandomStreamNode(Node):
    index: int = 0

    def evaluate(self, inputs: tuple[()], context: "RunContext") -> np.random.Generator:
        return context.random_streams[self.index]


class GraphInputBuilder:
    """Bind tensors once; only equal constants or the same parameter may share."""

    def __init__(self, registry: GraphBuilder) -> None:
        self.registry = registry
        self.parameters: list[torch.Tensor] = []
        self._by_identity: dict[int, tuple[torch.Tensor, NodeHandle]] = {}
        self.random_streams: list[np.random.Generator] = []
        self._stream_handles: dict[int, NodeHandle] = {}

    def tensor(self, tensor: torch.Tensor) -> NodeHandle:
        existing = self._by_identity.get(id(tensor))
        if existing is not None:
            return existing[1]
        key = constant_key(tensor)
        node: Node
        if key is not None:
            node = ConstantNode(Phase.STATIC, literal=TensorLiteral(key, tensor.detach().clone()))
        else:
            node = ParameterNode(Phase.STATIC, index=len(self.parameters))
            self.parameters.append(tensor)
        handle = self.registry.register(node)
        # Keep the object alive, also for temporary scalar tensor views.
        self._by_identity[id(tensor)] = (tensor, handle)
        return handle

    def random_stream(self, rng: np.random.Generator) -> NodeHandle:
        key = id(rng)
        if key not in self._stream_handles:
            handle = self.registry.register(RandomStreamNode(Phase.STATIC, index=len(self.random_streams)))
            self.random_streams.append(deepcopy(rng))
            self._stream_handles[key] = handle
        return self._stream_handles[key]
