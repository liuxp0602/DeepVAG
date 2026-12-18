"""Compare admissible paths in three Petri nets on Domestic Declarations."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from pm4py.objects.petri_net import semantics
from pm4py.objects.petri_net.exporter import exporter

from core import benchmark as m
from core.experiment_cli import DATASETS, ROOT
from core.experiment_cli import RESULTS_DIR as OUTPUT
from core.study_utils import environment, score, sha, write

NAMES = dict(
    S="DeclarationSUBMITTEDbyEMPLOYEE",
    R="DeclarationREJECTEDbyADMINISTRATION",
    E="DeclarationREJECTEDbyEMPLOYEE",
    A="DeclarationAPPROVEDbyADMINISTRATION",
)
KEYS = ("SR", "RE", "ES")
PATTERNS = ("SA", "SS", "SR", "RE", "ES", "SRES", "SRESA", "SE", "RS", "SRS", "SES")
MODELS = ("IM", "DFG", "DeepVAG")


def count_log(e, idx, word):
    seq = tuple(idx[ch] for ch in word)
    counts = [
        sum(tuple(t[i : i + len(seq)]) == seq for i in range(len(t) - len(seq) + 1))
        for t in e.event_log
    ]
    return {"cases": sum(c > 0 for c in counts), "occurrences": sum(counts)}


def accepted_segments(model, patterns):
    """Check visible segments between reachable and co-reachable markings."""
    start = model.initial_marking
    todo = deque([start])
    seen = {start}
    moves = defaultdict(list)
    rev = defaultdict(set)
    while todo:
        x = todo.popleft()
        for t in sorted(
            semantics.enabled_transitions(model.net, x), key=lambda t: (str(t.label), str(t.name))
        ):
            y = semantics.execute(t, model.net, x)
            moves[x].append((t, y))
            rev[y].add(x)
            if y not in seen:
                if len(seen) >= 50000:
                    raise RuntimeError("Reachability limit exceeded; no negative verdict recorded.")
                todo.append(y)
                seen.add(y)
    if model.final_marking not in seen:
        raise RuntimeError("Final marking is unreachable")
    good = {model.final_marking}
    todo = deque(good)
    while todo:
        for x in rev[todo.popleft()]:
            if x not in good:
                good.add(x)
                todo.append(x)

    def find(word):
        q = deque((x, 0, ()) for x in moves if x in good)
        done = set()
        while q:
            x, i, path = q.popleft()
            if i == len(word):
                return path
            if (x, i) in done:
                continue
            done.add((x, i))
            for t, y in moves[x]:
                if y not in good:
                    continue
                if t.label is None:
                    if i:
                        q.append((y, i, path + (t,)))
                elif t.label == NAMES[word[i]]:
                    q.append((y, i + 1, path + (t,)))
        return ()

    return {word: find(word) for word in patterns}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Optional root of a compatible convergence run.")
    p.add_argument("--output", type=Path, default=OUTPUT / "supp2_case_study")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--edge-deletion", action="store_true", help="Also score single-edge and joint deletions."
    )
    args = p.parse_args(argv)
    out = args.output.resolve()
    if args.input is None:
        from core.convergence import main as study

        root = study(
            [
                "--dataset",
                "domestic",
                "--seeds",
                str(args.seed),
                "--early-only",
                "--output",
                str(out / "training"),
            ]
        )
    else:
        root = args.input.resolve()
    run = root / "domestic" / str(args.seed)
    if not (run / "done.json").exists():
        raise FileNotFoundError(f"Missing run in {run}")
    cfg = json.loads((run / "done.json").read_text(encoding="utf8"))
    if cfg["data"] != sha(ROOT / "data" / DATASETS["domestic"][1]) or cfg["core"] != sha(
        Path(m.__file__)
    ):
        raise ValueError(
            "The data or training implementation differs from the selected run. Run without --input."
        )
    out.mkdir(exist_ok=True, parents=True)
    (out / "run_config.json").write_text(
        json.dumps(dict(cfg, policy="stable", edge_deletion=args.edge_deletion), indent=2),
        encoding="utf8",
    )
    m.set_seed(args.seed)
    e = environment("domestic")
    idx = {v: i for i, v in e.id_to_activity.items()}
    if json.loads((run / "activities.json").read_text(encoding="utf8")) != [
        e.id_to_activity[i] for i in range(len(idx))
    ]:
        raise ValueError("Activity encoding does not match the model.")
    ids = {k: idx[v] for k, v in NAMES.items()}
    with np.load(run / "graphs.npz") as graphs:
        g = graphs["stable"].copy()

    def convert(x, name):
        model = m._graph_to_model(x, e, name, 0.0)
        if model.net is None:
            raise ValueError(f"{name}: no complete process model")
        return model

    freq = m.FrequencyDFGBaseline().fit(e)
    models = {
        "IM": m.InductiveMinerBaseline().fit(e),
        "DFG": convert(freq, "DFG"),
        "DeepVAG": convert(g, "DeepVAG"),
    }
    table = []
    witnesses = {}
    support = {s: dict(pattern=s, **count_log(e, ids, s)) for s in PATTERNS}
    for name, model in models.items():
        if model.net is None:
            raise RuntimeError(f"{name}: {model.discovery_error}")
        table.append(
            dict(model=name, policy="stable" if name == "DeepVAG" else "", **score(e, model))
        )
        paths = accepted_segments(model, PATTERNS)
        witnesses[name] = paths
        for word in support:
            support[word][name] = bool(paths[word])
        exporter.apply(
            model.net,
            model.initial_marking,
            str(out / (name + ".pnml")),
            final_marking=model.final_marking,
        )
    write(table, out / "models.csv")
    write(list(support.values()), out / "paths.csv")
    traces = {
        name: {word: [str(t.name) for t in seq] for word, seq in paths.items()}
        for name, paths in witnesses.items()
    }
    (out / "witnesses.json").write_text(
        json.dumps(traces, indent=2, ensure_ascii=False), encoding="utf8"
    )
    if not args.edge_deletion:
        print("Case files:", out)
        return out
    pairs = {s: (ids[s[0]], ids[s[1]]) for s in KEYS}
    # Preselect the least frequent other retained edge independently of removal scores.
    rest = [tuple(x) for x in np.argwhere(g > 0) if tuple(x) not in pairs.values()]
    if rest:
        pairs["control"] = min(rest, key=lambda ij: (e.transition_count_matrix[ij], *ij))
    checks = {s: [ij] for s, ij in pairs.items()}
    checks["all_three"] = [pairs[s] for s in KEYS]
    rows = []
    for label, edges in checks.items():
        h = g.copy()
        desc = " | ".join(e.id_to_activity[i] + " -> " + e.id_to_activity[j] for i, j in edges)
        row = dict(removal=label, connections=desc, base_gei=table[-1]["gei"], status="ok")
        if len(edges) == 1:
            i, j = edges[0]
            row.update(
                occurrences=int(e.transition_count_matrix[i, j]),
                cases=sum((i, j) in zip(t, t[1:]) for t in e.event_log),
            )
        if not all(g[ij] > 0 for ij in edges):
            rows.append(dict(row, status="absent_in_base"))
            continue
        for ij in edges:
            h[ij] = 0
        # No retraining, no new reachability pruning. Report any loss of feasibility.
        row["edges"] = int(h.sum())
        if not h.any() or not e._has_start_end_path(h):
            rows.append(dict(row, status="no_complete_path", sound=False))
            continue
        model = convert(h, label)
        row.update(score(e, model))
        row["delta_gei"] = row["gei"] - row["base_gei"]
        row["SRESA"] = bool(accepted_segments(model, ["SRESA"])["SRESA"])
        rows.append(row)
    write(rows, out / "edge_deletion.csv")
    print("Case files:", out)
    return out


if __name__ == "__main__":
    main()
