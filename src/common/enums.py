from __future__ import annotations
from enum import Enum

class SimulationScheme(Enum):
    """Enum for simulation schemes."""
    EULER = 0
    MILSTEIN = 1
    ANALYTICAL = 2
    QE = 3


class ModelRequestType(Enum):
    SPOT = 1
    DISCOUNT_FACTOR = 2
    NUMERAIRE = 3
    FORWARD_RATE = 4
    LIBOR_RATE = 5
    SURVIVAL_PROBABILITY = 6
    CONDITIONAL_SURVIVAL_PROBABILITY = 7


class ValuationMode(Enum):
    """Select how instruments and conditional exposures are valued."""
    MONTE_CARLO = "monte_carlo"
    ANALYTICAL_IF_AVAILABLE = "analytical_if_available"
    ANALYTICAL_ONLY = "analytical_only"
