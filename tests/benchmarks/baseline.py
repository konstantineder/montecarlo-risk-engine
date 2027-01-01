"""Storage and strict comparison for frozen numerical references."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .random_tape import RandomTape
from .runner import run_point

ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = Path(__file__).parent / "baselines" / "v1"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Tolerance:
    rtol: float
    atol: float


VALUE_TOLERANCE = Tolerance(rtol=1e-9, atol=1e-8)
DERIVATIVE_TOLERANCE = Tolerance(rtol=1e-7, atol=1e-7)


def tolerance_for(key):
    return DERIVATIVE_TOLERANCE if "/gradient/" in key or "/hessian/" in key else VALUE_TOLERANCE


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_metadata():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        modified = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src"], cwd=ROOT, text=True
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit, modified = None, None
    source_hash = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        source_hash.update(str(path.relative_to(ROOT)).encode())
        source_hash.update(path.read_bytes())
    return {
        "commit": commit, "source_changes": modified,
        "source_sha256": source_hash.hexdigest(), "python": sys.version.split()[0],
        "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "architecture": platform.machine(),
        "device": "cpu", "dtype": "float64", "threads": 1,
    }


def baseline_paths(name, directory=BASELINE_DIR):
    directory = Path(directory)
    return directory / f"{name}.json", directory / f"{name}.npz"


def generate(scenario, directory=BASELINE_DIR, *, overwrite=False, reason=None):
    metadata_path, array_path = baseline_paths(scenario.name, directory)
    if (metadata_path.exists() or array_path.exists()) and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {scenario.name}; use --overwrite with --reason")
    if overwrite and not reason:
        raise ValueError("Overwriting a baseline requires a reason")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    draws = {}
    arrays = {}
    point_metadata = []
    for index, point in enumerate(scenario.points):
        tape = RandomTape(arrays=draws)
        try:
            values, labels, timings = run_point(point, tape=tape)
        except Exception as exc:
            raise RuntimeError(f"Unable to generate {scenario.name} point {index}: {point['coordinates']}") from exc
        arrays.update({f"points/{index}/{key}": value for key, value in values.items()})
        point_metadata.append({
            "labels": labels, "random_sequence": tape.sequence,
            "array_keys": sorted(values), "generation_timing": timings,
        })
    arrays.update({f"draws/{key}": value for key, value in draws.items()})
    metadata = {
        "schema_version": SCHEMA_VERSION, "scenario": scenario.definition(),
        "axis_order": list(scenario.axes), "environment": environment_metadata(),
        "tolerances": {
            "value": vars(VALUE_TOLERANCE), "derivative": vars(DERIVATIVE_TOLERANCE),
        },
        "points": point_metadata, "update_reason": reason,
    }
    # Write both files using temporary files; the archive hash detects partial writes.
    with tempfile.TemporaryDirectory(dir=metadata_path.parent) as temp:
        temp = Path(temp)
        archive = temp / "data.npz"
        np.savez_compressed(archive, **arrays)
        metadata["archive_sha256"] = sha256(archive)
        info = temp / "metadata.json"
        info.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        archive.replace(array_path)
        info.replace(metadata_path)
    return metadata_path, array_path


def load(scenario, directory=BASELINE_DIR):
    metadata_path, array_path = baseline_paths(scenario.name, directory)
    if not metadata_path.exists() or not array_path.exists():
        raise FileNotFoundError(f"Missing frozen reference for {scenario.name}. Generate explicitly.")
    metadata = json.loads(metadata_path.read_text())
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported baseline schema: {metadata['schema_version']}")
    if metadata["scenario"] != scenario.definition() or metadata["axis_order"] != list(scenario.axes):
        raise AssertionError(f"Scenario {scenario.name} changed; review and version its baseline explicitly")
    if metadata["archive_sha256"] != sha256(array_path):
        raise AssertionError(f"Reference archive checksum mismatch: {array_path}")
    with np.load(array_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return metadata, arrays


def compare_arrays(actual, expected, *, label, tolerances=None):
    if actual.keys() != expected.keys():
        raise AssertionError(f"{label}: missing {sorted(expected.keys()-actual.keys())}; "
                             f"unexpected {sorted(actual.keys()-expected.keys())}")
    for key in sorted(expected):
        left, right = actual[key], expected[key]
        context = f"{label}: {key}"
        if left.shape != right.shape:
            raise AssertionError(f"{context}: shapes {left.shape} != {right.shape}")
        if left.dtype != right.dtype:
            raise AssertionError(f"{context}: dtype {left.dtype} != {right.dtype}")
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise AssertionError(f"{context}: non-finite result")
        if right.dtype.kind in "biu":
            np.testing.assert_array_equal(left, right, err_msg=context)
        else:
            if tolerances is None:
                tol = tolerance_for(key)
            else:
                tol = Tolerance(**tolerances["derivative" if "/gradient/" in key or "/hessian/" in key
                                             else "value"])
            np.testing.assert_allclose(left, right, rtol=tol.rtol, atol=tol.atol,
                                       equal_nan=False, err_msg=context)


def validate(scenario, directory=BASELINE_DIR, **run_options):
    metadata, arrays = load(scenario, directory)
    draws = {key.removeprefix("draws/"): value for key, value in arrays.items() if key.startswith("draws/")}
    for index, point in enumerate(scenario.points):
        reference = metadata["points"][index]
        prefix = f"points/{index}/"
        expected = {key.removeprefix(prefix): value for key, value in arrays.items()
                    if key.startswith(prefix)}
        if sorted(expected) != reference["array_keys"]:
            raise AssertionError(f"{scenario.name}: invalid reference array manifest for point {index}")
        # Legacy analytical-PV-only runs still generate irrelevant paths.
        # Those paths have no bearing on the result; later graph pruning may skip them.
        analytic_only = (all(reference["labels"]["analytical_pv_only_by_trade"])
                         and not reference["labels"]["uses_pre_simulation"])
        tape = None if analytic_only else RandomTape(arrays=draws, sequence=reference["random_sequence"])
        label = f"{scenario.name} point {index} {point['coordinates']}"
        try:
            actual, labels, _ = run_point(point, tape=tape, **run_options)
        except Exception as exc:
            raise AssertionError(f"{label}: reference execution failed") from exc
        if labels != reference["labels"]:
            raise AssertionError(f"{label}: result labels or valuation path differ: {labels} != {reference['labels']}")
        compare_arrays(actual, expected, label=label, tolerances=metadata["tolerances"])


def metric_grid(scenario, netting_set, metric, field="value", directory=BASELINE_DIR):
    """Read a frozen result as an axis-ordered grid, without running the engine.

    The trailing dimensions are the metric evaluation dimensions (e.g. dates).
    For a scalar metric the existing results API returns one evaluation.
    """
    if field not in {"value", "mc_error"}:
        raise ValueError(f"Unknown metric field: {field}")
    metadata, arrays = load(scenario, directory)
    values = []
    for index, point in enumerate(metadata["points"]):
        labels = point["labels"]
        i = labels["netting_sets"].index(netting_set)
        j = labels["metrics"].index(metric)
        values.append(arrays[f"points/{index}/results/{i}/{j}/{field}"])
    stacked = np.stack(values)
    shape = tuple(len(scenario.axes[key]) for key in metadata["axis_order"])
    return scenario.axes, stacked.reshape((*shape, *stacked.shape[1:]))
