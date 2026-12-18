"""Pair completed runs by seed and summarize their GEI differences."""

from statistics import mean, stdev

from core.experiment_cli import DATASETS


def summarize_pairs(dataset, setting, dataset_rows, comparison):
    groups = {
        method: {row["seed"]: row for row in dataset_rows if row["method"] == method}
        for method in ("Full", comparison)
    }
    paired = []
    seeds = sorted(set(groups["Full"]) & set(groups[comparison]))
    for seed in seeds:
        full = groups["Full"][seed]
        other = groups[comparison][seed]
        if all(r["gei"] and not r["evaluation_error"] for r in (full, other)):
            paired.append((float(full["gei"]), float(other["gei"])))
    differences = [full - other for full, other in paired]
    return {
        "dataset": DATASETS[dataset][0],
        "setting": setting,
        "comparison": comparison,
        "n_attempted_pairs": len(seeds),
        "n_scored_pairs": len(paired),
        "full_mean_gei": mean(full for full, _ in paired) if paired else "",
        "comparison_mean_gei": mean(other for _, other in paired) if paired else "",
        "mean_gei_difference": mean(differences) if differences else "",
        "sd_gei_difference": stdev(differences) if len(differences) > 1 else "",
        "full_gei_higher": sum(diff > 0 for diff in differences),
        "gei_ties": sum(diff == 0 for diff in differences),
        "comparison_gei_higher": sum(diff < 0 for diff in differences),
    }
