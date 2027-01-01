from __future__ import annotations
from enum import Enum

class SimulationScheme(Enum):
    """Enum for simulation schemes."""
    EULER = 0
    MILSTEIN = 1
    ANALYTICAL = 2
    QE = 3


class ExecutionMode(Enum):
    """Select the execution architecture, independently of valuation method."""
    LEGACY = "legacy"
    GRAPH = "graph"
    AUTO = "auto"


class ValuationMode(Enum):
    """Select how instruments and conditional exposures are valued."""
    MONTE_CARLO = "monte_carlo"
    ANALYTICAL_IF_AVAILABLE = "analytical_if_available"
    ANALYTICAL_ONLY = "analytical_only"
