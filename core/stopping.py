"""Topology-based stopping shared by DeepVAG and the ablations."""

import numpy as np

PATIENCE = 5
TOLERANCE = 0.01


class TopologyStop:
    def __init__(self, trainer, discretize):
        env = trainer.env
        self.mask = env.candidate_edge_mask > 0
        if not self.mask.any():
            raise ValueError("Empty candidate edge set")
        initial = discretize(
            trainer.current_adj.detach().cpu().numpy(), trainer.config.graph_threshold
        )
        self.previous = env.prune_unreachable_dfg_edges(initial * env.candidate_edge_mask)
        self.streak = 0

    def check(self, before, blended, graph):
        diff = blended.detach().cpu().numpy() - before.detach().cpu().numpy()
        residual = float(np.abs(diff[self.mask]).mean())
        if not np.isfinite(residual):
            raise FloatingPointError("Nonfinite topology residual")
        flips = int(np.count_nonzero(graph != self.previous))
        self.previous = graph.copy()
        self.streak = self.streak + 1 if residual < TOLERANCE and not flips else 0
        return dict(residual=residual, flips=flips, streak=self.streak)


def stop_record(trainer):
    last = trainer.history[-1]
    return dict(
        rounds=int(last["epoch"]),
        reason="stable" if last["streak"] >= PATIENCE else "limit",
        **{key: last[key] for key in ("residual", "flips", "streak")},
    )
