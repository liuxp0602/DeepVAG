"""Paths, monitoring and full-log evaluation. This module does not start training."""

import hashlib
import math
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from core import benchmark as m
from core.experiment_cli import DATASETS, ROOT

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def environment(ds):
    path = ROOT / "data" / DATASETS[ds][1]
    env = m.ProcessMiningEnv.from_path(path, graph_threshold=m.GRAPH_THRESHOLD)
    env.set_candidate_mode(m.CANDIDATE_MODE)
    env.precision_context_order = m.PRECISION_CONTEXT_ORDER
    env._build_precision_state_cache(env.precision_context_order)
    return env


def write(rows, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")


@dataclass
class Stability:
    k: int = 5
    tol: float = 0.01
    streak: int = 0

    def __post_init__(self):
        if self.k < 1 or not 0 < self.tol <= 1:
            raise ValueError("K>=1 and 0<delta<=1 required")

    def step(self, residual, flips):
        if not math.isfinite(residual) or residual < 0:
            raise ValueError("Invalid topology residual")
        self.streak = self.streak + 1 if residual < self.tol and flips == 0 else 0
        return self.streak >= self.k


def edge_set(env, w):
    graph = m._as_hard_graph(w, env.graph_threshold) * env.candidate_edge_mask
    return env.prune_unreachable_dfg_edges(graph)


def score(env, model):
    result = m.evaluate_model_final(model, env)
    if result.get("evaluation_error") or not all(
        math.isfinite(result[k]) for k in ("fitness", "precision", "gei", "f1")
    ):
        raise RuntimeError(f"Full-log evaluation failed for {model.method_name}: {result}")
    return {k: result[k] for k in ("fitness", "precision", "gei", "f1", "sound")}


def config(ds, args):
    return dict(
        dataset=ds,
        seeds=args.seeds,
        T=args.epochs,
        K=args.patience,
        delta=args.tol,
        mode="early" if args.early_only else "diagnostic",
        gate=m.GRAPH_THRESHOLD,
        core=sha(Path(m.__file__)),
        trainer=sha(HERE / "diagnostic_trainer.py"),
        monitor=sha(HERE / "study_utils.py"),
        data=sha(ROOT / "data" / DATASETS[ds][1]),
        python=platform.python_version(),
        versions={k: version(k) for k in ("pm4py", "torch", "numpy", "pandas", "matplotlib")},
    )
