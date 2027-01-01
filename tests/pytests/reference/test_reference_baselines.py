"""Frozen numerical parity checks, independent of analytical correctness tests."""
import pytest

from tests.benchmarks.baseline import validate
from tests.benchmarks.scenarios import all_scenarios
from common.enums import ExecutionMode


@pytest.mark.reference
@pytest.mark.parametrize("execution_mode", [ExecutionMode.LEGACY, ExecutionMode.GRAPH], ids=["legacy", "graph"])
@pytest.mark.parametrize("scenario", [
    pytest.param(s, id=s.name, marks=pytest.mark.slow if s.suite == "extended" else ())
    for s in all_scenarios()
])
def test_reference_baseline(scenario, execution_mode):
    validate(scenario, execution_mode=execution_mode)
