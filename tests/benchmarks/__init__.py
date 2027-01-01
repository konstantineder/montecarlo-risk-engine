"""Numerical reference benchmarks, separate from illustrative plotting scripts."""

from pathlib import Path
import sys

# The engine uses top-level imports from src (as do the existing test contexts).
_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
