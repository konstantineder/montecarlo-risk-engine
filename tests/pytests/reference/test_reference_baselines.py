"""Frozen numerical parity checks, independent of analytical correctness tests."""
import pytest

from tests.benchmarks.baseline import validate
from tests.benchmarks.scenarios import all_scenarios


@pytest.mark.reference
@pytest.mark.parametrize("enable_graph_cse", [False, True], ids=["without-cse", "with-cse"])
@pytest.mark.parametrize("scenario", [
    pytest.param(s, id=s.name, marks=pytest.mark.slow if s.suite == "extended" else ())
    for s in all_scenarios()
])
def test_reference_baseline(scenario, enable_graph_cse):
    validate(scenario, enable_graph_cse=enable_graph_cse)
