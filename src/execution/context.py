"""A fresh context owns all path, regression and graph values for one run."""
from copy import copy, deepcopy
from dataclasses import dataclass, field
import torch

from engine.engine import MonteCarloEngine
from graph.core import Phase, ValueStore


def clone_contracts(value, *, snapshot_constants=False):
    """Clone request-bearing contracts while preserving differentiable inputs.

    CSE keys describe a frozen contract configuration. Snapshot constant
    tensors at compilation so later mutations cannot invalidate shared nodes.
    """
    memo = {}
    seen = set()

    def collect(obj):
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


def run_model(model):
    """Share calibrated tensors, not the Cholesky/autograd cache."""
    instance = copy(model)
    instance._cholesky = {}
    if hasattr(model, "models"):
        instance.models = [run_model(child) for child in model.models]
    return instance


@dataclass
class RunContext:
    controller: object
    products: list
    netting_sets: list
    metrics: list
    regression_function: object
    composites: list
    parameters: tuple = ()
    random_streams: tuple = ()
    values: ValueStore = field(default_factory=ValueStore)
    paths: dict = field(default_factory=dict)

    def __post_init__(self):
        self.model = run_model(self.controller.model)

    def path_count(self, phase):
        if phase == Phase.PRE:
            return self.controller.num_paths_presim
        return self.controller.num_paths_mainsim

    def get_paths(self, phase):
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
