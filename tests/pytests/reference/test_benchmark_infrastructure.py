"""The reference harness itself must fail on numerical or configuration changes."""
from dataclasses import replace
from copy import deepcopy

import numpy as np
import pytest
import torch

from tests.benchmarks.baseline import compare_arrays, generate, load, validate
from tests.benchmarks.random_tape import RandomTape
from tests.benchmarks.scenarios import select_scenarios


def test_comparator_rejects_changed_value_shape_dtype_or_missing_key():
    expected = {"result": np.array([3.0, 4.0])}
    compare_arrays({"result": np.array([3.0, 4.0 + 1e-10])}, expected, label="example")
    for actual in [
        {"result": np.array([3.0, 4.001])},
        {"result": np.array([[3.0, 4.0]])},
        {"result": np.array([3.0, 4.0], dtype=np.float32)},
        {"result": np.array([3.0, np.nan])},
        {},
    ]:
        with pytest.raises(AssertionError):
            compare_arrays(actual, expected, label="example")


def test_discrete_state_and_gradient_availability_are_exact():
    expected = {"state": np.array([1, 0]), "available": np.array([True, False])}
    with pytest.raises(AssertionError):
        compare_arrays({**expected, "available": np.array([True, True])}, expected, label="state")
    with pytest.raises(AssertionError):
        compare_arrays({**expected, "state": np.array([1, 1])}, expected, label="state")


def test_random_tape_replays_raw_draws_and_rejects_wrong_sequence():
    tape = RandomTape()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        with tape.active():
            first = torch.randn(4, 2, dtype=torch.float64)
            second = torch.rand_like(first)
        torch.manual_seed(100)
        with RandomTape(tape.arrays, tape.sequence).active():
            torch.testing.assert_close(torch.randn(4, 2, dtype=torch.float64), first, rtol=0, atol=0)
            torch.testing.assert_close(torch.rand_like(first), second, rtol=0, atol=0)
        with pytest.raises(AssertionError, match="Random draw"):
            with RandomTape(tape.arrays, tape.sequence).active():
                torch.randn(5, 2, dtype=torch.float64)
        with pytest.raises(AssertionError, match="Consumed"):
            with RandomTape(tape.arrays, tape.sequence).active():
                torch.randn(4, 2, dtype=torch.float64)


def test_reference_generation_is_explicit_and_versioned(tmp_path):
    scenario = select_scenarios(names=["european_pv_no_aad"])[0]
    with pytest.raises(FileNotFoundError):
        validate(scenario, tmp_path)
    assert not list(tmp_path.iterdir())
    metadata_path, array_path = generate(scenario, tmp_path)
    original_metadata = metadata_path.read_bytes()
    original_arrays = array_path.read_bytes()
    validate(scenario, tmp_path)
    assert metadata_path.read_bytes() == original_metadata
    assert array_path.read_bytes() == original_arrays
    with pytest.raises(FileExistsError):
        generate(scenario, tmp_path)
    with pytest.raises(ValueError, match="reason"):
        generate(scenario, tmp_path, overwrite=True)
    modified_points = deepcopy(scenario.points)
    modified_points[0]["simulation"]["num_paths_mainsim"] += 1
    with pytest.raises(AssertionError, match="changed"):
        load(replace(scenario, points=modified_points), tmp_path)
    array_path.write_bytes(original_arrays + b"corruption")
    with pytest.raises(AssertionError, match="checksum"):
        load(scenario, tmp_path)


def test_metric_grid_preserves_axis_order_and_evaluation_dimension():
    from tests.benchmarks.baseline import metric_grid

    scenario = select_scenarios(names=["european_pv"])[0]
    axes, values = metric_grid(scenario, "book", "pv")
    assert list(axes) == ["spot", "maturity"]
    assert values.shape == (3, 2, 1)
    assert np.isfinite(values).all()
