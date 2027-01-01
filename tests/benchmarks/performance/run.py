"""Time scenario construction and valuation separately, without plotting."""
import argparse
import json
import resource
import statistics
import sys

from ..baseline import environment_metadata
from ..runner import run_point
from ..scenarios import select_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", action="append", required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for scenario in select_scenarios(names=args.scenario):
        for point in scenario.points:
            run_point(point, diagnostics=False)  # warm-up
        timings = []
        for _ in range(args.repeat):
            rows = [run_point(point, diagnostics=False)[2] for point in scenario.points]
            timings.append({key: sum(row[key] for row in rows) for key in rows[0]})
        report = {key: {"median": statistics.median(row[key] for row in timings),
                        "min": min(row[key] for row in timings),
                        "max": max(row[key] for row in timings)} for key in timings[0]}
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps({"scenario": scenario.name, "points": len(scenario.points),
                          "repetitions": args.repeat, "timings_seconds": report,
                          "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss*1024,
                          "environment": environment_metadata()}))


if __name__ == "__main__":
    main()
