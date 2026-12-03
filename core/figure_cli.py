"""Render one manuscript figure with the final supplied plotting code."""

import argparse
import os
from pathlib import Path

from core.experiment_cli import RESULTS_DIR


def render(function_name):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    from core import paper_figures

    paper_figures.OUTPUT_DIR = output
    getattr(paper_figures, function_name)()
    print(f"结果已保存至: {output}", flush=True)
