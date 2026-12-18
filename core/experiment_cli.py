"""Shared dataset paths and default output setup for the experiments."""

import argparse
import csv
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

from core.stopping import PATIENCE, TOLERANCE

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DATASETS = {
    "sepsis": ("Sepsis Cases", "Sepsis Cases-Event Log2.txt"),
    "domestic": ("Domestic Declarations", "DomesticDeclarations.txt"),
    "bpi2012": ("BPI 2012", "BPIC_Challenge_2012.extract.complete.txt"),
    "road": ("Road Traffic", "Road_Traffic_Fine_Management_Process.txt"),
    "bpi2013": ("BPI 2013", "BPI_Challenge_2013_incidents.extract.txt"),
    "bpi2019": ("BPI 2019", "BPI_Challenge_2019.txt"),
}


def experiment_parser(description, default_dataset, default_output=None):
    parser = argparse.ArgumentParser(description=description)
    default_dir = RESULTS_DIR / (default_output or Path(sys.argv[0]).stem)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default=default_dataset)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_dir,
        help="Directory for runtime output (defaults to results/<script>).",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def prepare(args):
    if args.epochs < 1 or getattr(args, "repeats", 1) < 1:
        raise ValueError("epochs and repeats must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    config = {
        **vars(args),
        "output": str(output),
        "python": sys.version,
        "device": "cpu",
        "packages": {p: version(p) for p in ("torch", "pandas", "numpy", "pm4py", "matplotlib")},
        "patience": PATIENCE,
        "residual_threshold": TOLERANCE,
        "thread_env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    (output / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Output: {output}", flush=True)
    return output


def datasets(selection):
    for key in DATASETS if selection == "all" else (selection,):
        _, filename = DATASETS[key]
        yield key, str(ROOT / "data" / filename)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
