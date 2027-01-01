"""Explicit baseline generation; never invoked by pytest."""
from __future__ import annotations

import argparse

from .baseline import BASELINE_DIR, baseline_paths, generate
from .scenarios import select_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["compact", "extended", "all"], default="compact")
    parser.add_argument("--scenario", action="append", default=[], help="Select by name; repeatable")
    parser.add_argument("--directory", type=str, default=str(BASELINE_DIR))
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing baseline")
    parser.add_argument("--reason", help="Required when replacing a baseline")
    parser.add_argument("--list", action="store_true", help="List selected scenarios without generating")
    args = parser.parse_args()
    scenarios = select_scenarios(args.suite, args.scenario)
    if args.list:
        for scenario in scenarios:
            print(f"{scenario.suite:8} {scenario.name:36} {len(scenario.points)} points")
        return
    if args.overwrite and not args.reason:
        parser.error("--overwrite requires --reason")
    if not args.overwrite:
        existing = [scenario.name for scenario in scenarios
                    if any(path.exists() for path in baseline_paths(scenario.name, args.directory))]
        if existing:
            parser.error(f"Baseline(s) already exist: {', '.join(existing)}. Refusing to overwrite.")
    for scenario in scenarios:
        print(f"Generating {scenario.name} ({len(scenario.points)} points)", flush=True)
        files = generate(scenario, args.directory, overwrite=args.overwrite, reason=args.reason)
        print(f"  {files[0].name} + {files[1].name} ({files[1].stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
