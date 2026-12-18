"""Table 2. One run at seed 42 per method, with all ten methods enabled."""

from core.experiment_cli import (
    DATASETS,
    RESULTS_DIR,
    datasets,
    experiment_parser,
    prepare,
    read_csv,
    write_csv,
)


def main():
    parser = experiment_parser(__doc__, "all", default_output="table2_benchmark")
    parser.add_argument(
        "--methods", nargs="+", help="Optional subset of the exact Table 2 method names."
    )
    parser.add_argument(
        "--baseline-timeout",
        type=float,
        help="Optional wall-clock budget in seconds per baseline worker.",
    )
    parser.set_defaults(output=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = RESULTS_DIR / (
            "table2_subset" if args.dataset != "all" or args.methods else "table2_benchmark"
        )
    output = prepare(args)
    from core import benchmark

    methods = tuple(args.methods) if args.methods else benchmark.TABLE2_METHODS
    table = []
    for dataset, path in datasets(args.dataset):
        target = output / dataset
        benchmark.run_full_experiment(
            path,
            args.epochs,
            target,
            device="cpu",
            seed=args.seed,
            repeats=1,
            methods=methods,
            timeout_sec=args.baseline_timeout,
        )
        rows = {
            row["method"]: row
            for row in read_csv(target / "evaluation_results_alignment_repeats.csv")
        }
        if set(rows) != set(methods):
            raise RuntimeError(f"Incomplete result for {dataset}")
        for method in methods:
            row = rows[method]
            metrics = {k: row[k] or "—" for k in benchmark.FINAL_METRICS}
            if row["status"] == "timeout":
                metrics["total_time_sec"] = ">" + row["wall_timeout_sec"]
            table.append(
                {
                    "dataset": DATASETS[dataset][0],
                    "method": method,
                    "seed": args.seed,
                    **metrics,
                    "status": row["status"],
                }
            )
        write_csv(output / "table2.csv", table)


if __name__ == "__main__":
    main()
