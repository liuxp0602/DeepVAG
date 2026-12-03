"""BPI 2013: pair Full and NoGAT while changing one neighborhood setting."""

from core.experiment_cli import datasets, experiment_parser, prepare, read_csv, write_csv
from core.paired_results import summarize_pairs


def main():
    parser = experiment_parser(__doc__, "bpi2013")
    parser.add_argument("--repeats", type=int, default=5)
    conditions = {
        "original": (2, 2), "gat_1layer": (1, 2),
        "edge_1hop": (2, 1), "both_1hop": (1, 1),
    }
    parser.add_argument("--settings", nargs="+", choices=tuple(conditions), default=tuple(conditions))
    args = parser.parse_args()
    output = prepare(args)
    from core import ablation

    comparisons = []
    for dataset, path in datasets(args.dataset):
        for setting in args.settings:
            layers, edge_hops = conditions[setting]
            target = output / dataset / setting
            ablation.run_full_experiment(
                path, epochs=args.epochs, output_dir=target,
                device="cpu", seed=args.seed, repeats=args.repeats,
                methods=("Full", "NoGAT"), num_layers=layers, edge_hops=edge_hops,
                export_plots=False,
            )
            rows = read_csv(target / "evaluation_results_alignment_repeats.csv")
            comparisons.append(summarize_pairs(dataset, setting, rows, "NoGAT"))
            write_csv(output / "paired_summary.csv", comparisons)


if __name__ == "__main__":
    main()
