"""Table 1. Count cases, events, activities and variants from the input logs."""

import argparse
from collections import Counter
from pathlib import Path

from core.experiment_cli import DATASETS, RESULTS_DIR, datasets, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=RESULTS_DIR / "table1_log_statistics" / "table1.csv"
    )
    args = parser.parse_args()
    rows = []
    for key, filename in datasets("all"):
        with Path(filename).open(encoding="utf-8", errors="ignore") as stream:
            traces = Counter(
                tuple(token for token in line.split() if token != "[EOC]") for line in stream
            )
        traces.pop((), None)
        name = "Domestic Declarations" if key == "domestic" else DATASETS[key][0]
        rows.append(
            {
                "dataset": name,
                "cases": sum(traces.values()),
                "events": sum(len(trace) * count for trace, count in traces.items()),
                "activities": len({activity for trace in traces for activity in trace}),
                "variants": len(traces),
            }
        )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    print(f"Saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
