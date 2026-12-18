"""Shared ablation summaries for Tables 3 and 4."""

import json
from math import isfinite
from statistics import mean, stdev

from core.experiment_cli import (
    DATASETS,
    datasets,
    experiment_parser,
    prepare,
    read_csv,
    write_csv,
)
from core.paired_results import summarize_pairs

METRICS = (
    "fitness",
    "precision",
    "gei",
    "f1",
    "edges",
    "rounds",
    "total_time_sec",
    "training_time_sec",
)
VARIANTS = ("Full", "NoGAT", "FirstPrice", "EdgeParam", "NoGame", "NoPrior")
LOG_ORDER = ("sepsis", "bpi2019", "bpi2012", "domestic", "bpi2013", "road")


def summarize(rows, dataset, methods):
    for method in methods:
        recorded = [r for r in rows if r["method"] == method]
        valid = [r for r in recorded if r["fitness"] and not r["evaluation_error"]]
        output = {
            "dataset": dataset,
            "method": method,
            "n_requested": len(recorded),
            "n_scored": len(valid),
            "n_sound": sum(r["sound"] == "True" for r in valid),
            "trainable_params": recorded[0]["trainable_params"],
        }
        for metric in METRICS:
            numbers = [float(r[metric]) for r in valid if r[metric]]
            output[metric + "_mean"] = mean(numbers) if numbers else ""
            output[metric + "_sd"] = stdev(numbers) if len(numbers) > 1 else ""
        yield output


def format_metric(row, metric, digits=4):
    avg = row[metric + "_mean"]
    sd = row[metric + "_sd"]
    if avg == "" or not isfinite(avg):
        return "—"
    if metric == "total_time_sec" or row["n_scored"] == 1:
        return f"{avg:.{digits}f}"
    if sd == "" or not isfinite(sd):
        return "—"
    return f"{avg:.{digits}f} ± {sd:.{digits}f}"


def export_summary(output, table, name_tag):
    rows = []
    for row in sorted(
        table, key=lambda r: (LOG_ORDER.index(r["dataset"]), VARIANTS.index(r["method"]))
    ):
        key = row["dataset"]
        name = "Domestic Declarations" if key == "domestic" else DATASETS[key][0]
        if row["n_scored"] != row["n_requested"]:
            raise ValueError(f"Incomplete evaluation for {name} / {row['method']}")
        rows.append(
            {
                "Dataset": name,
                "Variant": row["method"],
                "Fitness": format_metric(row, "fitness"),
                "Precision": format_metric(row, "precision"),
                "GEI": format_metric(row, "gei"),
                "F1": format_metric(row, "f1"),
                "Time (s)": format_metric(row, "total_time_sec"),
                "Edges": format_metric(row, "edges", digits=1),
            }
        )
    write_csv(output / f"{name_tag}_summary.csv", rows)


def run_ablation(name_tag, description, default_dataset, threshold):
    parser = experiment_parser(description, default_dataset, default_output=name_tag)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=threshold)
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Rebuild the table from the saved runs in --output.",
    )
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must lie in (0, 1)")
    if args.export_only:
        output = args.output.resolve()
        config = json.loads((output / "run_config.json").read_text(encoding="utf-8-sig"))
        args.dataset, args.seed, args.repeats = config["dataset"], config["seed"], config["repeats"]
        args.threshold = config["threshold"]
    else:
        output = prepare(args)
        from core import ablation

    comparisons = []
    table = []
    for dataset, path in datasets(args.dataset):
        target = output / dataset
        if not args.export_only:
            ablation.run_full_experiment(
                path,
                args.epochs,
                target,
                device="cpu",
                seed=args.seed,
                repeats=args.repeats,
                graph_threshold=args.threshold,
            )
        rows = read_csv(target / "evaluation_results_alignment_repeats.csv")
        expected = {(m, args.seed + i) for m in VARIANTS for i in range(args.repeats)}
        if len(rows) != len(expected) or {(r["method"], int(r["seed"])) for r in rows} != expected:
            raise ValueError(f"Incomplete or duplicate runs for {dataset}")
        table.extend(summarize(rows, dataset, VARIANTS))
        write_csv(output / f"{name_tag.split('_')[0]}.csv", table)
        if name_tag.startswith("table4"):
            comparisons.append(summarize_pairs(dataset, str(args.threshold), rows, "NoPrior"))
            write_csv(output / "paired_summary.csv", comparisons)
    export_summary(output, table, name_tag.split("_")[0])
