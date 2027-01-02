"""A fresh context owns all path, regression and graph values for one run."""
from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING, TypeVar

import numpy as np
import torch

from engine.engine import MonteCarloEngine
from graph.core import Phase, ValueStore

if TYPE_CHECKING:
    from controller.controller import SimulationController
    from maths.regression import RegressionFunction
    from metrics.metric import Metric
    from models.model import Model
    from products.netting_set import NettingSet

T = TypeVar("T")


def clone_contracts(value: T, *, snapshot_constants: bool = False) -> T:
    """Clone contracts while preserving differentiable inputs.

    CSE keys describe a frozen contract configuration. Snapshot constant
    tensors at compilation so later mutations cannot invalidate shared nodes.
    """
    memo: dict[int, Any] = {}
    seen: set[int] = set()

    def collect(obj: Any) -> None:
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            memo[id(obj)] = obj.detach().clone() if snapshot_constants and not obj.requires_grad else obj
        elif isinstance(obj, dict):
            for key, item in obj.items():
                collect(key)
                collect(item)
        elif isinstance(obj, (tuple, list, set)):
            for item in obj:
                collect(item)
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            for item in vars(obj).values():
                collect(item)

    collect(value)
    return deepcopy(value, memo)


def run_model(model: "Model") -> "Model":
    """Share calibrated tensors, not the Cholesky/autograd cache."""
    instance = copy(model)
    instance._cholesky = {}
    if hasattr(model, "models"):
        instance.models = [run_model(child) for child in model.models]
    return instance


@dataclass
class RunContext:
    controller: "SimulationController"
    netting_sets: list["NettingSet"]
    metrics: list["Metric"]
    regression_function: "RegressionFunction"
    parameters: tuple[torch.Tensor, ...] = ()
    random_streams: tuple[np.random.Generator, ...] = ()
    values: ValueStore = field(default_factory=ValueStore)
    paths: dict[Phase, torch.Tensor] = field(default_factory=dict)
    model: "Model" = field(init=False)

    def __post_init__(self) -> None:
        self.model = run_model(self.controller.model)

    def path_count(self, phase: Phase) -> int:
        if phase == Phase.PRE:
            return self.controller.num_paths_presim
        return self.controller.num_paths_mainsim

    def get_paths(self, phase: Phase) -> torch.Tensor:
        if phase not in self.paths:
            self.paths[phase] = MonteCarloEngine(
                simulation_timeline=self.controller.simulation_timeline,
                simulation_type=self.controller.simulation_scheme,
                model=self.model,
                num_paths=self.path_count(phase),
                num_steps=self.controller.num_steps,
                is_pre_simulation=phase == Phase.PRE,
            ).generate_paths()
        return self.paths[phase]
