"""Evaluate stopping, the final round and late selection on the same trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core import benchmark as m
from core.diagnostic_trainer import StudyTrainer
from core.experiment_cli import DATASETS
from core.experiment_cli import RESULTS_DIR as OUTPUT
from core.study_utils import config, environment, score, write


def run_one(ds, seed, folder, args):
    m.set_seed(seed)
    e = environment(ds)
    m.set_seed(seed)
    tr = StudyTrainer(
        e, m.CEVAConfig(epochs=args.epochs, graph_threshold=m.GRAPH_THRESHOLD), device="cpu"
    )
    m.set_seed(seed + m.TRAINING_SEED_OFFSET)
    tr.study(args.patience, args.tol, args.early_only)
    history = pd.DataFrame(tr.history)
    if history.stop.sum() != 1:
        raise RuntimeError("Invalid stop count")
    history.insert(0, "seed", seed)
    history.insert(0, "dataset", ds)
    write(history, folder / "history.csv")
    np.savez_compressed(folder / "graphs.npz", **tr.exports, stop_weights=tr.stop_weights)
    activities = [e.id_to_activity[i] for i in range(e.num_event_types)]
    (folder / "activities.json").write_text(
        json.dumps(activities, ensure_ascii=False), encoding="utf8"
    )
    rows = []
    for policy, g in tr.exports.items():
        if not g.any() or not e._has_start_end_path(g):
            raise RuntimeError(f"{policy} has no complete path. Check {folder}/graphs.npz")
        model = m._graph_to_model(g, e, "DeepVAG", 0.0)
        metrics = score(e, model)
        row = dict(
            dataset=ds,
            seed=seed,
            policy=policy,
            rounds=tr.cut if policy == "stable" else args.epochs,
            reason=tr.reason if policy == "stable" else "fixed",
            edges=int(g.sum()),
            prefix_s=history.iloc[tr.cut - 1 if policy == "stable" else -1].elapsed_s,
            variants=e.train_variant_count,
            **metrics,
        )
        rows.append(row)
    write(rows, folder / "metrics.csv")
    print(f"{ds} seed={seed}: round {tr.cut} ({tr.reason})", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset", nargs="+", choices=tuple(DATASETS) + ("all",), default=list(DATASETS)
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 47)))
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--tol", type=float, default=0.01)
    p.add_argument(
        "--early-only",
        action="store_true",
        help="End training at the first stop instead of recording the full trajectory.",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if args.epochs < 1 or args.patience < 1 or not 0 < args.tol <= 1:
        p.error("invalid T, K or delta")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate seeds")
    datasets = tuple(DATASETS) if "all" in args.dataset else tuple(dict.fromkeys(args.dataset))
    root = (
        args.output or (OUTPUT / ("supp1_early" if args.early_only else "supp1_convergence"))
    ).resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    print(f"Output: {root}", flush=True)
    (root / "run_config.json").write_text(
        json.dumps({**vars(args), "output": str(root)}, indent=2), encoding="utf8"
    )
    parts = []
    curves = []
    for ds in datasets:
        info = config(ds, args)
        for seed in args.seeds:
            folder = root / ds / str(seed)
            done = folder / "done.json"
            folder.mkdir(parents=True, exist_ok=True)
            spec = dict(info, seed=seed)
            spec.pop("seeds")
            if done.exists():
                if json.loads(done.read_text(encoding="utf8")) != spec:
                    raise ValueError(
                        f"Run settings changed. Choose another --output directory: {folder}"
                    )
                print("Reusing", folder)
            else:
                run_one(ds, seed, folder, args)
                done.write_text(json.dumps(spec, indent=2), encoding="utf8")
            parts.append(pd.read_csv(folder / "metrics.csv"))
            curves.append(pd.read_csv(folder / "history.csv"))
    frame = pd.concat(parts, ignore_index=True)
    history = pd.concat(curves, ignore_index=True)
    write(frame, root / "metrics.csv")
    write(history, root / "curves.csv")
    stats = frame.groupby(["dataset", "policy"], sort=False)[
        ["rounds", "fitness", "precision", "gei", "f1", "edges", "prefix_s"]
    ].agg(["mean", "std"])
    stats.columns = ["_".join(x) for x in stats.columns]
    write(stats.reset_index(), root / "summary.csv")
    if not args.early_only:
        paired = []
        for (ds, seed), df in frame.groupby(["dataset", "seed"], sort=False):
            r = df.set_index("policy")
            a = r.loc["stable"]
            for control in ("last", "original"):
                b = r.loc[control]
                paired.append(
                    dict(
                        dataset=ds,
                        seed=seed,
                        control=control,
                        rounds_saved=int(b["rounds"] - a["rounds"]),
                        **{
                            "diff_" + k: a[k] - b[k]
                            for k in ("fitness", "precision", "gei", "f1", "edges")
                        },
                    )
                )
        write(paired, root / "paired.csv")
        summarize_history(history, root, datasets, args.tol)
    report(history, frame, root, args.tol, args.epochs)
    return root


def report(history, frame, root, tol, epochs):
    """Compute per-log stopping diagnostics directly from the recorded trajectories."""
    stats = []
    for ds, group in history.groupby("dataset", sort=False):
        runs = frame[(frame.dataset == ds) & (frame.policy == "stable")]
        low = group.residual < tol
        stats.append(
            dict(
                dataset=ds,
                runs=len(runs),
                stable=int((runs.reason == "stable").sum()),
                limit=int((runs.reason == "limit").sum()),
                median_stop=runs.rounds.median(),
                rounds_used=int(runs.rounds.sum()),
                rounds_saved=int(epochs * len(runs) - runs.rounds.sum()),
                below_threshold=int(low.sum()),
                below_with_changes=int((low & (group.flips > 0)).sum()),
                mean_first=group[group.epoch == 1].residual.mean(),
                mean_at_limit=group[group.epoch == epochs].residual.mean()
                if (group.epoch == epochs).sum() == len(runs)
                else None,
                mean_stop_gei=runs.gei.mean(),
            )
        )
    write(stats, root / "stopping_summary.csv")


def summarize_history(history, root, datasets, tol):

    # Keep both quantities in the exported statistics for numerical checks.
    agg = []
    for ds in datasets:
        sub = history[history.dataset == ds]
        for field in ("proxy_GEI", "residual"):
            data = sub.groupby("epoch")[field].agg(["mean", "std", "count"]).reset_index()
            agg.append(data.assign(dataset=ds, quantity=field))
    write(pd.concat(agg), root / "curve_stats.csv")


if __name__ == "__main__":
    main()
