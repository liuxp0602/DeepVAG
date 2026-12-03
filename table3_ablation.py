"""Table 3. The six ablation settings at five seeds (42–46)."""

from statistics import mean, stdev

from core.experiment_cli import datasets, experiment_parser, prepare, read_csv, write_csv


METRICS = ("fitness", "precision", "gei", "f1", "edges", "total_time_sec", "training_time_sec")


def summarize(rows, dataset, methods):
    for method in methods:
        recorded = [r for r in rows if r["method"] == method]
        valid = [r for r in recorded if r["fitness"] and not r["evaluation_error"]]
        output = {
            "dataset": dataset, "method": method,
            "n_requested": len(recorded), "n_scored": len(valid),
            "n_sound": sum(r["sound"] == "True" for r in valid),
            "trainable_params": recorded[0]["trainable_params"],
        }
        for metric in METRICS:
            numbers = [float(r[metric]) for r in valid if r[metric]]
            output[metric + "_mean"] = mean(numbers) if numbers else ""
            output[metric + "_sd"] = stdev(numbers) if len(numbers) > 1 else ""
        yield output


def main():
    parser = experiment_parser(__doc__, "all")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    output = prepare(args)
    from core import ablation

    table = []
    for dataset, path in datasets(args.dataset):
        target = output / dataset
        ablation.run_full_experiment(path, args.epochs, target, device="cpu", seed=args.seed,
                                    repeats=args.repeats, export_plots=False)
        rows = read_csv(target / "evaluation_results_alignment_repeats.csv")
        table.extend(summarize(rows, dataset, ablation.ABLATION_METHODS))
        write_csv(output / "table3.csv", table)


if __name__ == "__main__":
    main()
