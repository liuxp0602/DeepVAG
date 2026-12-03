"""Sepsis Cases: compare Full and NoPrior at the same graph threshold."""

from core.experiment_cli import datasets, experiment_parser, prepare, read_csv, write_csv
from core.paired_results import summarize_pairs


def main():
    parser = experiment_parser(__doc__, "sepsis")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--thresholds", nargs="+", type=float, default=(0.45, 0.50, 0.55))
    args = parser.parse_args()
    if any(not 0 < t < 1 for t in args.thresholds):
        parser.error("thresholds must be between 0 and 1")
    if len(set(args.thresholds)) != len(args.thresholds):
        parser.error("each threshold must be distinct")
    output = prepare(args)
    from core import ablation

    comparisons = []
    for dataset, path in datasets(args.dataset):
        for threshold in args.thresholds:
            target = output / dataset / f"threshold_{threshold}"
            ablation.run_full_experiment(
                path, epochs=args.epochs, output_dir=target,
                device="cpu", seed=args.seed, repeats=args.repeats,
                methods=("Full", "NoPrior"), graph_threshold=threshold, export_plots=False,
            )
            rows = read_csv(target / "evaluation_results_alignment_repeats.csv")
            comparisons.append(summarize_pairs(dataset, str(threshold), rows, "NoPrior"))
            write_csv(output / "paired_summary.csv", comparisons)


if __name__ == "__main__":
    main()
