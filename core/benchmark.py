"""DeepVAG benchmark experiments."""


# =========================================================================
# Module 1: Runtime Configuration and Common Utilities

# =========================================================================

import copy
import datetime
import heapq
import itertools
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

SCRIPT_DIR = Path(__file__).resolve().parent


if __package__:
    from .stopping import PATIENCE, TopologyStop, stop_record
else:
    from stopping import PATIENCE, TopologyStop, stop_record

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

try:
    import pm4py
    from pm4py.objects.conversion.dfg import (
        converter as dfg_converter,
    )
    from pm4py.objects.process_tree.obj import Operator, ProcessTree
except ImportError:
    pm4py = None
    dfg_converter = None
    Operator = None
    ProcessTree = Any
    print("WARNING: PM4Py is not installed. Built-in REACH alignment evaluation remains available.")
    print("Install PM4Py when needed: pip install pm4py")


Trace = List[int]
EventLog = List[Trace]
BID_NORMALIZATION_MODE = "separate"
GEI_BETA = 0.5
USE_GEI_MODULATED_VALUATION = True
CANDIDATE_MODE = "observed"
PRECISION_CONTEXT_ORDER = 2
GRAPH_THRESHOLD = 0.5
ALLOW_SELF_LOOPS = True
EXPERIMENT_REPEATS = 1
USE_PRIOR_WARM_START = True
PRIOR_CONSENSUS_PROB = 0.85
PRIOR_CONFLICT_PROB = 0.50
PRIOR_NOISE_PROB = 0.05
SAMPLE_CONFLICT_EDGES_PER_EPOCH = 16
SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH = 4
SAMPLE_NOISE_EDGES_PER_EPOCH = 0
PRIOR_CONSENSUS_BLEND = 0.35
TRAINING_SEED_OFFSET = 100000
TRAINING_VARIANT_COVERAGE = 1.0


REACH_MAX_MODEL_STATES: Optional[int] = None
FINAL_ALIGNMENT_TIMEOUT_SEC = 3600.0


TABLE2_METHODS = (
    "DeepVAG (Ours)",
    "Frequency DFG",
    "Genetic Miner",
    "Inductive Miner",
    "Heuristics Miner",
    "ILP Miner",
    "Inductive Miner (IMd)",
    "Alpha Miner",
    "IMopt",
    "Split Miner",
)

ILP_ALPHA = 1.0
GENETIC_POPULATION_SIZE = 30
GENETIC_MAX_GENERATIONS = 50
GENETIC_PATIENCE = 15
GENETIC_CROSSOVER_RATE = 0.8
GENETIC_MUTATION_RATE = 0.1
GENETIC_ELITISM_RATE = 0.1
METHOD_HEARTBEAT_SEC = 15


def resolve_log_path(
    log_path: Union[str, os.PathLike],
) -> Path:
    """Resolve and validate the event log path."""
    path = Path(log_path).expanduser()

    if not path.is_absolute():
        path = SCRIPT_DIR / path

    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Event log not found: {path}\nRelative path resolved from: {SCRIPT_DIR}"
        )

    return path


_DET_RNG = np.random.RandomState(42)


def set_seed(seed: int = 42) -> None:

    global _DET_RNG
    random.seed(seed)
    np.random.seed(seed)
    _DET_RNG = np.random.RandomState(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def f1_score(
    fitness: float,
    precision: float,
) -> float:

    denominator = fitness + precision

    if denominator == 0:
        return 0.0

    return 2.0 * fitness * precision / denominator


def gei_score(
    fitness: float,
    precision: float,
    beta: float = GEI_BETA,
) -> float:
    """Compute the equilibrium index from fitness and precision."""

    if fitness <= 0.0 and precision <= 0.0:
        return 0.0
    mean_term = 0.5 * (float(fitness) + float(precision))
    penalty_term = 0.5 * float(beta) * ((float(fitness) - float(precision)) ** 2)
    return float(np.clip(mean_term - penalty_term, 0.0, 1.0))


def _as_hard_graph(
    adj_matrix: Union[np.ndarray, torch.Tensor],
    threshold: Optional[float] = None,
    allow_self_loops: Optional[bool] = None,
) -> np.ndarray:
    """Discretize the weighted adjacency matrix at the supplied threshold."""
    if isinstance(adj_matrix, torch.Tensor):
        adj_matrix = adj_matrix.detach().cpu().numpy()

    matrix = np.asarray(adj_matrix)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"adj_matrix must be square,  shape: {matrix.shape}")

    threshold = GRAPH_THRESHOLD if threshold is None else float(threshold)

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must lie in [0,1], got {threshold}")

    graph = (matrix >= threshold).astype(np.float32)

    keep_self_loops = ALLOW_SELF_LOOPS if allow_self_loops is None else allow_self_loops

    if not keep_self_loops:
        np.fill_diagonal(graph, 0.0)

    return graph


# =========================================================================
# Module 1.5: REACH Alignment Engine (REACH alignment and precision)

# =========================================================================

REACH_COST_SYNC: int = 1
REACH_COST_SILENT: int = 1
REACH_COST_ASYNC: int = 10_000_000_000

MOVE_SYNC: int = 1
MOVE_LOG: int = 2
MOVE_MODEL: int = 3
MOVE_SILENT: int = 4


def _blend_prior_probabilities(
    probability: torch.Tensor,
    prior_adj: torch.Tensor,
    consensus_mask: torch.Tensor,
) -> torch.Tensor:

    if not USE_PRIOR_WARM_START:
        return probability
    alpha = float(PRIOR_CONSENSUS_BLEND)
    noise_mask = (prior_adj <= (PRIOR_NOISE_PROB + 1e-4)).to(probability.dtype) * (
        1.0 - consensus_mask
    )
    blend_weight = alpha * consensus_mask + 0.55 * noise_mask
    return blend_weight * prior_adj + (1.0 - blend_weight) * probability


@dataclass
class WorkflowPetriNet:
    num_places: int
    num_transitions: int
    initial_marking: Tuple[int, ...]
    final_marking: Tuple[int, ...]
    final_places: Set[int]
    trans_inputs: List[Tuple[int, ...]]
    trans_outputs: List[Tuple[int, ...]]
    trans_labels: List[int]
    place_out_transitions: List[Tuple[int, ...]]
    activity_to_transitions: Dict[int, Tuple[int, ...]]

    dfg_graph: Optional[np.ndarray] = None


def build_workflow_net_from_dfg(
    graph: np.ndarray,
    num_activities: int,
    start_activities: Set[int],
    end_activities: Set[int],
    singleton_activities: Optional[Set[int]] = None,
) -> WorkflowPetriNet:

    n = int(num_activities)
    p_start = n
    p_end = n + 1
    num_places = n + 2

    active_nodes = set(
        int(idx) for idx in (np.where((graph.sum(axis=0) + graph.sum(axis=1)) > 0)[0].tolist())
    ) | set(singleton_activities or ())

    eff_starts = (set(start_activities) & active_nodes) or set(start_activities)
    eff_ends = (set(end_activities) & active_nodes) or set(end_activities)
    if not eff_starts and n > 0:
        eff_starts = {0}
    if not eff_ends and n > 0:
        eff_ends = {n - 1}

    trans_inputs: List[Tuple[int, ...]] = []
    trans_outputs: List[Tuple[int, ...]] = []
    trans_labels: List[int] = []
    place_out_lists: List[List[int]] = [[] for _ in range(num_places)]
    act_to_trans: Dict[int, List[int]] = {a: [] for a in range(n)}

    def add_transition(in_place: int, out_place: int, label: int) -> None:
        t_id = len(trans_labels)
        trans_inputs.append((in_place,))
        trans_outputs.append((out_place,))
        trans_labels.append(label)
        place_out_lists[in_place].append(t_id)
        if label >= 0:
            act_to_trans[label].append(t_id)

    for a in sorted(eff_starts):
        add_transition(p_start, a, a)

    rows, cols = np.nonzero(graph > 0)
    for u, v in zip(rows.tolist(), cols.tolist()):
        add_transition(int(u), int(v), int(v))

    for a in sorted(eff_ends):
        add_transition(a, p_end, -1)

    return WorkflowPetriNet(
        num_places=num_places,
        num_transitions=len(trans_labels),
        initial_marking=(p_start,),
        final_marking=(p_end,),
        final_places={p_end},
        trans_inputs=trans_inputs,
        trans_outputs=trans_outputs,
        trans_labels=trans_labels,
        place_out_transitions=[tuple(lst) for lst in place_out_lists],
        activity_to_transitions={k: tuple(v) for k, v in act_to_trans.items()},
        dfg_graph=graph,
    )


class REACHAligner:
    def __init__(
        self,
        wnet: WorkflowPetriNet,
        num_activities: int,
        use_srmodel: bool = True,
        use_srlog: bool = True,
        use_greedy_bound: bool = True,
        deadline: Optional[float] = None,
    ) -> None:
        self.wnet = wnet
        self.num_activities = num_activities
        self.is_dfg = wnet.dfg_graph is not None
        self.deadline = deadline
        # if self.deadline is None and not self.is_dfg:
        #   self.deadline = time.monotonic() + FINAL_ALIGNMENT_TIMEOUT_SEC
        self.use_srmodel = bool(use_srmodel and self.is_dfg)
        self.use_srlog = bool(use_srlog and self.is_dfg)
        self.use_greedy_bound = bool(use_greedy_bound and self.is_dfg)
        self._input_counts = [Counter(places) for places in wnet.trans_inputs]
        self._source_transitions = tuple(
            t for t, needed in enumerate(self._input_counts) if not needed
        )
        self._weak_enabled_cache: Dict[Tuple[int, ...], Set[int]] = {}

        self.p_enabled: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self.p_exec: Dict[Tuple[Tuple[int, ...], int], Tuple[int, ...]] = {}
        self.enabled_activities_cache: Dict[Tuple[int, ...], Set[int]] = {}
        self.required_activities_cache: Dict[Tuple[int, ...], Set[int]] = {}

        self.alive_activities: Dict[Tuple[int, ...], Set[int]] = {}
        self.min_model_cost_to_end: Dict[Tuple[int, ...], int] = {}
        self.next_trans_to_end: Dict[Tuple[int, ...], int] = {}

        if not self.is_dfg:
            self._prepare_native_bounds()
            self.has_complete_path = True
            self.least_cost_raw, _ = self.align_trace((), [set()], use_greedy=False)
            self.least_cost_async = self.least_cost_raw // REACH_COST_ASYNC
            return

        self._less_states_model_init()

        self.has_complete_path = wnet.initial_marking in self.min_model_cost_to_end
        self.least_cost_raw: int = (
            self._compute_shortest_path_cost() if self.has_complete_path else 0
        )
        self.least_cost_async: int = self.least_cost_raw // REACH_COST_ASYNC

    def enabled_transitions(
        self,
        marking: Tuple[int, ...],
    ) -> Tuple[int, ...]:

        cached = self.p_enabled.get(marking)
        if cached is not None:
            return cached

        tokens = Counter(marking)
        candidates: List[int] = []
        seen: Set[int] = set()
        for place in marking:
            for t_id in self.wnet.place_out_transitions[place]:
                if t_id not in seen:
                    seen.add(t_id)
                    if all(tokens[p] >= count for p, count in self._input_counts[t_id].items()):
                        candidates.append(t_id)

        candidates.extend(self._source_transitions)

        result = tuple(candidates)
        self.p_enabled[marking] = result
        return result

    def execute_transition(
        self,
        marking: Tuple[int, ...],
        transition: int,
    ) -> Tuple[int, ...]:

        key = (marking, transition)
        cached = self.p_exec.get(key)
        if cached is not None:
            return cached

        if transition not in self.enabled_transitions(marking):
            raise ValueError("Transition is not enabled")
        if len(marking) == 1 and len(self.wnet.trans_inputs[transition]) == 1:
            new_marking = self.wnet.trans_outputs[transition]
        else:
            tokens = list(marking)
            for p in self.wnet.trans_inputs[transition]:
                tokens.remove(p)
            tokens.extend(self.wnet.trans_outputs[transition])
            new_marking = tuple(sorted(tokens))

        self.p_exec[key] = new_marking
        return new_marking

    def is_final(self, marking: Tuple[int, ...]) -> bool:

        return marking == self.wnet.final_marking

    def required_transitions_activities(
        self,
        marking: Tuple[int, ...],
    ) -> Set[int]:

        cached = self.required_activities_cache.get(marking)
        if cached is not None:
            return cached

        required_acts: Set[int] = set()
        places_queue = deque(marking)
        places_visited: Set[int] = set()

        while places_queue:
            place = places_queue.popleft()
            if place in places_visited:
                continue
            places_visited.add(place)

            if place in self.wnet.final_places:
                continue

            transitions = self.wnet.place_out_transitions[place]
            if len(transitions) != 1:
                continue

            tr = transitions[0]
            lbl = self.wnet.trans_labels[tr]
            if lbl >= 0:
                required_acts.add(lbl)

            for out_p in self.wnet.trans_outputs[tr]:
                if out_p not in places_visited:
                    places_queue.append(out_p)

        self.required_activities_cache[marking] = required_acts
        return required_acts

    def heuristic(
        self,
        marking: Tuple[int, ...],
        trace_len: int,
        trace_idx: int,
        remaining_unique: Set[int],
    ) -> int:

        if not self.is_dfg:
            k = trace_len - trace_idx
            tokens = Counter(marking)
            minimum_visible = self._visible_cover_lower_bound(marking)
            for p, count in tokens.items():
                excess = count - self._final_counts[p]
                if excess <= 0 or self._silent_can_drain[p]:
                    continue
                drain = self._max_visible_drain[p]
                if drain <= 0:
                    return float("inf")
                minimum_visible = max(minimum_visible, (excess + drain - 1) // drain)
            return k * REACH_COST_SYNC + max(0, minimum_visible - k) * REACH_COST_ASYNC
        required = self.required_transitions_activities(marking)
        trace_left = trace_len - trace_idx
        if not required:
            if trace_left == 0 and not self.is_final(marking):
                return self.min_model_cost_to_end.get(marking, REACH_COST_SILENT)
            return trace_left * REACH_COST_SYNC

        matched_count = len(required & remaining_unique)
        missing_count = len(required) - matched_count
        h = missing_count * REACH_COST_ASYNC + max(0, trace_left - matched_count) * REACH_COST_SYNC
        if h == 0 and not self.is_final(marking):
            h = REACH_COST_SILENT
        return h

    def _less_states_model_init(self) -> None:

        init_m = self.wnet.initial_marking
        final_m = self.wnet.final_marking
        explored_alive: Dict[Tuple[int, ...], Set[int]] = {init_m: set()}
        explored_pred: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {init_m: set()}
        pred_edges: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], int]]] = {init_m: []}
        states_stack: List[Tuple[int, ...]] = [init_m]
        discovery_parent = {init_m: None}
        visited_phase1: Set[Tuple[int, ...]] = set()
        final_states: List[Tuple[int, ...]] = []

        while states_stack:
            self._check_deadline()
            m = states_stack.pop()
            is_new_state = m not in visited_phase1
            visited_phase1.add(m)

            curr_alive = explored_alive.setdefault(m, set())
            etrs = self.enabled_transitions(m)
            for etr in etrs:
                m_c = self.execute_transition(m, etr)
                lbl = self.wnet.trans_labels[etr]
                if lbl >= 0:
                    curr_alive.add(lbl)

                already_known = m_c in explored_alive
                explored_alive.setdefault(m_c, set())
                explored_pred.setdefault(m_c, set()).add(m)
                pred_edges.setdefault(m_c, []).append((m, etr))
                if not already_known:
                    if (
                        REACH_MAX_MODEL_STATES is not None
                        and len(discovery_parent) >= REACH_MAX_MODEL_STATES
                    ):
                        raise RuntimeError(
                            "REACH marking budget exceeded. No approximation returned"
                        )
                    discovery_parent[m_c] = m
                    states_stack.append(m_c)

            if is_new_state and self.is_final(m):
                final_states.append(m)

        dist_to_end: Dict[Tuple[int, ...], int] = {}
        next_tr_map: Dict[Tuple[int, ...], int] = {}
        if final_m in visited_phase1:
            dist_to_end[final_m] = 0
            pq: List[Tuple[int, Tuple[int, ...]]] = [(0, final_m)]
            while pq:
                d, curr_m = heapq.heappop(pq)
                if d > dist_to_end.get(curr_m, 10**18):
                    continue
                for parent_m, tr in pred_edges.get(curr_m, ()):
                    lbl = self.wnet.trans_labels[tr]
                    step_cost = REACH_COST_SILENT if lbl < 0 else REACH_COST_ASYNC
                    new_d = d + step_cost
                    if new_d < dist_to_end.get(parent_m, 10**18):
                        dist_to_end[parent_m] = new_d
                        next_tr_map[parent_m] = tr
                        heapq.heappush(pq, (new_d, parent_m))

        self.reachable_markings = set(visited_phase1)
        self.min_model_cost_to_end = dist_to_end
        self.next_trans_to_end = next_tr_map

        if self.use_srlog:
            phase2_stack: List[Tuple[int, ...]] = list(
                final_states if final_states else visited_phase1
            )
            visited_phase2: Set[Tuple[int, ...]] = set()

            while phase2_stack:
                m = phase2_stack.pop()
                first_visit = m not in visited_phase2
                visited_phase2.add(m)
                m_alive = explored_alive.get(m, set())

                for pred_m in explored_pred.get(m, ()):
                    pred_alive = explored_alive[pred_m]
                    prev_size = len(pred_alive)
                    pred_alive |= m_alive
                    if first_visit or len(pred_alive) != prev_size:
                        phase2_stack.append(pred_m)

            self.alive_activities = explored_alive

    def less_states_log_srmodel(
        self,
        marking: Tuple[int, ...],
        remaining_unique: Set[int],
    ) -> bool:

        if not self.use_srmodel or self.is_final(marking):
            return False

        etrs = self.enabled_transitions(marking)
        if not etrs:
            return False

        for tr in etrs:
            lbl = self.wnet.trans_labels[tr]
            if lbl < 0:
                return False
            if lbl in remaining_unique:
                return False

        return True

    def less_states_model_srlog(
        self,
        marking: Tuple[int, ...],
        trace_idx: int,
        trace_len: int,
        next_activity: int,
        srmodel_applied: bool,
    ) -> bool:

        if not self.use_srlog or srmodel_applied or trace_idx >= trace_len:
            return False

        alive = self.alive_activities.get(marking)
        if alive is None:
            return False

        return next_activity not in alive

    def _generate_neighbors(
        self,
        trace: Tuple[int, ...],
        suffix_sets: List[Set[int]],
        marking: Tuple[int, ...],
        trace_idx: int,
        cost: int,
        max_cost: int,
        apply_state_reduction: bool = True,
    ) -> List[Tuple[int, int, Tuple[int, ...], int, Tuple[int, int, int, int]]]:

        trace_len = len(trace)
        etrs = self.enabled_transitions(marking)
        etrs_set = set(etrs)
        neighbors: List[Tuple[int, int, Tuple[int, ...], int, Tuple[int, int, int, int]]] = []

        srmodel_skip_log = False
        if trace_idx < trace_len:
            activity = trace[trace_idx]
            trs = self.wnet.activity_to_transitions.get(activity, ())

            for tr in trs:
                if tr in etrs_set:
                    new_m = self.execute_transition(marking, tr)
                    new_i = trace_idx + 1
                    new_c = cost + REACH_COST_SYNC
                    new_h = self.heuristic(new_m, trace_len, new_i, suffix_sets[new_i])
                    if new_h != float("inf") and new_c + new_h <= max_cost:
                        neighbors.append(
                            (
                                new_c + new_h,
                                new_c,
                                new_m,
                                new_i,
                                (MOVE_SYNC, activity, activity, tr),
                            )
                        )

            if apply_state_reduction:
                srmodel_skip_log = self.less_states_log_srmodel(marking, suffix_sets[trace_idx])
            if not srmodel_skip_log:
                new_m = marking
                new_i = trace_idx + 1
                new_c = cost + REACH_COST_ASYNC
                new_h = self.heuristic(new_m, trace_len, new_i, suffix_sets[new_i])
                if new_h != float("inf") and new_c + new_h <= max_cost:
                    neighbors.append(
                        (new_c + new_h, new_c, new_m, new_i, (MOVE_LOG, activity, -1, -1))
                    )

        srlog_skip_model = False
        if apply_state_reduction and trace_idx < trace_len:
            srlog_skip_model = self.less_states_model_srlog(
                marking,
                trace_idx,
                trace_len,
                trace[trace_idx],
                srmodel_skip_log,
            )

        if not srlog_skip_model:
            rem_set = suffix_sets[trace_idx]
            for tr in etrs:
                new_m = self.execute_transition(marking, tr)
                new_i = trace_idx
                lbl = self.wnet.trans_labels[tr]
                if lbl < 0:
                    new_c = cost + REACH_COST_SILENT
                    mv_type = MOVE_SILENT
                else:
                    new_c = cost + REACH_COST_ASYNC
                    mv_type = MOVE_MODEL
                new_h = self.heuristic(new_m, trace_len, new_i, rem_set)
                if new_h != float("inf") and new_c + new_h <= max_cost:
                    neighbors.append((new_c + new_h, new_c, new_m, new_i, (mv_type, -1, lbl, tr)))

        return neighbors

    def align_greedy(
        self,
        trace: Tuple[int, ...],
        suffix_sets: List[Set[int]],
    ) -> int:

        trace_len = len(trace)
        curr_m = self.wnet.initial_marking
        curr_i = 0
        curr_c = 0
        visited: Set[Tuple[Tuple[int, ...], int]] = set()
        max_inf = 10**18

        while True:
            visited.add((curr_m, curr_i))
            if self.is_final(curr_m) and curr_i == trace_len:
                return curr_c

            neighbors = self._generate_neighbors(
                trace,
                suffix_sets,
                curr_m,
                curr_i,
                curr_c,
                max_inf,
                apply_state_reduction=True,
            )
            if not neighbors:
                return max_inf

            neighbors.sort(key=lambda item: (item[0], item[1]))
            chosen = None
            for cand in neighbors:
                if (cand[2], cand[3]) not in visited:
                    chosen = cand
                    break

            if chosen is None:
                return max_inf

            _, curr_c, curr_m, curr_i, _ = chosen

    def _compute_shortest_path_cost(self) -> int:

        if self.wnet.initial_marking in self.min_model_cost_to_end:
            return self.min_model_cost_to_end[self.wnet.initial_marking]
        empty_trace: Tuple[int, ...] = ()
        suffix_sets: List[Set[int]] = [set()]
        cost, _ = self.align_trace(empty_trace, suffix_sets, use_greedy=False)
        return cost

    def align_trace(
        self,
        trace: Tuple[int, ...],
        suffix_sets: List[Set[int]],
        use_greedy: Optional[bool] = None,
        max_states: Optional[int] = None,
    ) -> Tuple[int, List[Tuple[int, int, int, int]]]:

        trace_len = len(trace)
        init_m = self.wnet.initial_marking

        if not self.has_complete_path:
            raise ValueError("Unreachable final marking prevents a complete alignment")

        if self.is_dfg and trace_len > 0:
            fast_m = init_m
            fast_moves: List[Tuple[int, int, int, int]] = []
            possible = True
            for act in trace:
                trs = self.wnet.activity_to_transitions.get(act, ())
                etrs = self.enabled_transitions(fast_m)
                matched_tr = next((tr for tr in trs if tr in etrs), None)
                if matched_tr is None:
                    possible = False
                    break
                fast_m = self.execute_transition(fast_m, matched_tr)
                fast_moves.append((MOVE_SYNC, act, act, matched_tr))
            if possible:
                if self.is_final(fast_m):
                    return len(fast_moves) * REACH_COST_SYNC, fast_moves
                for tr in self.enabled_transitions(fast_m):
                    if self.wnet.trans_labels[tr] < 0:
                        nxt_m = self.execute_transition(fast_m, tr)
                        if self.is_final(nxt_m):
                            fast_moves.append((MOVE_SILENT, -1, -1, tr))
                            return (
                                (len(fast_moves) - 1) * REACH_COST_SYNC + REACH_COST_SILENT,
                                fast_moves,
                            )

        enable_greedy = self.use_greedy_bound if use_greedy is None else use_greedy
        max_cost = (
            self.align_greedy(trace, suffix_sets) if enable_greedy and trace_len > 0 else 10**18
        )

        init_h = self.heuristic(init_m, trace_len, 0, suffix_sets[0])
        open_pq: List[
            Tuple[
                int,
                int,
                int,
                Tuple[int, ...],
                int,
                int,
                Optional[Tuple[int, int, int, int]],
            ]
        ] = [(init_h, 0, 0, init_m, 0, -1, None)]

        best_cost_map: Dict[Tuple[Tuple[int, ...], int], int] = {(init_m, 0): 0}

        parent_links: List[Tuple[int, Optional[Tuple[int, int, int, int]]]] = []
        tie_counter = 0
        explored_count = 0

        def reconstruct_moves(node_id: int) -> List[Tuple[int, int, int, int]]:
            seq: List[Tuple[int, int, int, int]] = []
            cursor = node_id
            while cursor >= 0:
                p_id, mv = parent_links[cursor]
                if mv is not None:
                    seq.append(mv)
                cursor = p_id
            seq.reverse()
            return seq

        while open_pq:
            self._check_deadline()
            _, curr_c, _, curr_m, curr_i, parent_id, move_taken = heapq.heappop(open_pq)

            if curr_c > best_cost_map.get((curr_m, curr_i), 10**18):
                continue

            my_node_id = len(parent_links)
            parent_links.append((parent_id, move_taken))

            if self.is_final(curr_m) and curr_i == trace_len:
                return curr_c, reconstruct_moves(my_node_id)

            explored_count += 1
            if max_states is not None and explored_count >= max_states:
                raise RuntimeError(
                    "REACH alignment state limit reached; refusing to return an "
                    "approximate alignment as an optimal result."
                )

            neighbors = self._generate_neighbors(
                trace,
                suffix_sets,
                curr_m,
                curr_i,
                curr_c,
                max_cost,
                apply_state_reduction=True,
            )

            for nxt_f, nxt_c, nxt_m, nxt_i, nxt_mv in neighbors:
                state_key = (nxt_m, nxt_i)
                if nxt_c < best_cost_map.get(state_key, 10**18):
                    best_cost_map[state_key] = nxt_c
                    tie_counter += 1
                    heapq.heappush(
                        open_pq,
                        (nxt_f, nxt_c, tie_counter, nxt_m, nxt_i, my_node_id, nxt_mv),
                    )

        raise RuntimeError(
            "REACH alignment search exhausted without reaching the final marking. "
            "Check workflow-net reachability and state-reduction assumptions."
        )

    def _check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Alignment or precision timed out. No approximation returned")

    def _prepare_native_bounds(self):
        self._final_counts = Counter(self.wnet.final_marking)
        self._output_counts = [Counter(x) for x in self.wnet.trans_outputs]
        self._silent_transitions = [
            t for t, label in enumerate(self.wnet.trans_labels) if label < 0
        ]
        self._silent_can_drain = [False] * self.wnet.num_places
        self._max_visible_drain = [0] * self.wnet.num_places
        for t, inputs in enumerate(self._input_counts):
            for p, count in inputs.items():
                drain = count - self._output_counts[t][p]
                if self.wnet.trans_labels[t] < 0:
                    self._silent_can_drain[p] |= drain > 0
                else:
                    self._max_visible_drain[p] = max(self._max_visible_drain[p], drain)
        n = self.wnet.num_places
        self._silent_vectors = [
            (
                tuple(self._input_counts[t][p] for p in range(n)),
                tuple(self._output_counts[t][p] for p in range(n)),
            )
            for t in self._silent_transitions
        ]

        self._visible_vectors = [
            (
                tuple(self._input_counts[t][p] for p in range(n)),
                tuple(self._output_counts[t][p] for p in range(n)),
            )
            for t, label in enumerate(self.wnet.trans_labels)
            if label >= 0
        ]
        target = tuple(self._final_counts[p] for p in range(n))
        basis = self._tau_predecessor_basis({target})
        self._cover_layers = [basis]
        initial = Counter(self.wnet.initial_marking)
        vector = tuple(initial[p] for p in range(n))
        while not any(self._covers(vector, b) for b in basis):
            self._check_deadline()
            expanded = set(basis)
            for target in basis:
                for inputs, outputs in self._visible_vectors:
                    self._check_deadline()
                    predecessor = tuple(
                        i + max(0, b - o) for i, b, o in zip(inputs, target, outputs)
                    )
                    self._insert_minimal_basis(expanded, predecessor)
            expanded = self._tau_predecessor_basis(expanded)
            if expanded == basis:
                raise ValueError("Final marking is not coverable. No complete alignment")
            basis = expanded
            self._cover_layers.append(basis)

    @staticmethod
    def _covers(a, b):
        return all(x >= y for x, y in zip(a, b))

    def _insert_minimal_basis(self, basis, predecessor):
        if any(self._covers(predecessor, b) for b in basis):
            return False
        basis.difference_update(b for b in tuple(basis) if self._covers(b, predecessor))
        basis.add(predecessor)
        return True

    def _tau_predecessor_basis(self, targets):
        basis = set()
        for target in targets:
            self._insert_minimal_basis(basis, target)
        pending = list(basis)
        while pending:
            self._check_deadline()
            target = pending.pop()
            if target not in basis:
                continue
            for inputs, outputs in self._silent_vectors:
                predecessor = tuple(i + max(0, b - o) for i, b, o in zip(inputs, target, outputs))
                if self._insert_minimal_basis(basis, predecessor):
                    pending.append(predecessor)
        return basis

    def _visible_cover_lower_bound(self, marking):
        tokens = Counter(marking)
        vector = tuple(tokens[p] for p in range(self.wnet.num_places))
        for k, basis in enumerate(self._cover_layers):
            if any(self._covers(vector, b) for b in basis):
                return k
        return len(self._cover_layers)

    def _silent_enables(self, marking, transition):

        counts = Counter(marking)
        n = self.wnet.num_places
        current = tuple(counts[p] for p in range(n))
        target = tuple(self._input_counts[transition][p] for p in range(n))

        def covers(a, b):
            return all(x >= y for x, y in zip(a, b))

        if covers(current, target):
            return True
        basis, pending = {target}, [target]
        while pending:
            self._check_deadline()
            target = pending.pop()
            if target not in basis:
                continue
            for inputs, outputs in self._silent_vectors:
                predecessor = tuple(i + max(0, b - o) for i, b, o in zip(inputs, target, outputs))
                if covers(current, predecessor):
                    return True
                if any(covers(predecessor, b) for b in basis):
                    continue
                basis = {b for b in basis if not covers(b, predecessor)}
                basis.add(predecessor)
                pending.append(predecessor)
        return False

    def available_visible_labels(self, marking):

        self._check_deadline()
        if not self.is_dfg:
            if marking not in self._weak_enabled_cache:
                labels = set()
                for transition, label in enumerate(self.wnet.trans_labels):
                    self._check_deadline()
                    if (
                        label >= 0
                        and label not in labels
                        and self._silent_enables(marking, transition)
                    ):
                        labels.add(label)
                self._weak_enabled_cache[marking] = labels
            return set(self._weak_enabled_cache[marking])
        if marking not in self._weak_enabled_cache:
            queue, visited, labels = [marking], {marking}, set()
            while queue:
                current = queue.pop()
                for transition in self.enabled_transitions(current):
                    label = self.wnet.trans_labels[transition]
                    if label >= 0:
                        labels.add(label)
                    else:
                        target = self.execute_transition(current, transition)
                        if target not in visited:
                            visited.add(target)
                            queue.append(target)
            self._weak_enabled_cache[marking] = labels
        return set(self._weak_enabled_cache[marking])


# =========================================================================
# Module 2: Event Log Environment, Prior Warm-Start & REACH Metrics

# =========================================================================


class ProcessMiningEnv:
    def __init__(
        self,
        event_log: EventLog,
        activity_to_id: Optional[Dict[str, int]] = None,
        id_to_activity: Optional[Dict[int, str]] = None,
        precision_context_order: int = 2,
        graph_threshold: Optional[float] = None,
    ) -> None:
        self.event_log = [list(trace) for trace in event_log if len(trace) >= 1]
        if not self.event_log:
            raise ValueError("event_log must contain at least one non-empty trace")

        self.activity_to_id = activity_to_id or self._build_default_activity_map(self.event_log)
        self.id_to_activity = id_to_activity or {
            idx: name for name, idx in self.activity_to_id.items()
        }
        self.num_event_types = len(self.activity_to_id)

        self.graph_threshold = (
            GRAPH_THRESHOLD if graph_threshold is None else float(graph_threshold)
        )
        if not 0.0 <= self.graph_threshold <= 1.0:
            raise ValueError(f"graph_threshold must be in [0, 1], but got {self.graph_threshold}")

        self._graph_eval_cache: Dict[Tuple[bytes, int, int], Dict[str, Any]] = {}

        self._build_simplified_log_cache()

        self.real_edge_counter = self._count_real_edges()
        self.transition_count_matrix = self._build_transition_count_matrix()
        self.real_edges = set(self.real_edge_counter)
        self.real_edge_mask = self.transition_count_matrix > 0
        self.start_activity_ids: Set[int] = {trace[0] for trace in self.event_log if trace}
        self.end_activity_ids: Set[int] = {trace[-1] for trace in self.event_log if trace}
        self.singleton_activity_ids: Set[int] = {
            trace[0] for trace in self.event_log if len(trace) == 1
        }

        self.set_candidate_mode("observed")

        self.precision_context_order = max(1, int(precision_context_order))
        self._build_precision_state_cache(self.precision_context_order)

        self.total_transitions = float(self.transition_count_matrix.sum())
        self.node_features_np = self._build_node_features()

        self._build_prior_and_edge_partitions()

        self.pm4py_log = None

    def _build_simplified_log_cache(self) -> None:

        variant_counter = Counter(tuple(trace) for trace in self.event_log if trace)
        sorted_variants = sorted(
            variant_counter.items(),
            key=lambda item: (-item[1], len(item[0])),
        )

        self.unique_traces: List[Tuple[int, ...]] = [item[0] for item in sorted_variants]
        self.unique_weights: np.ndarray = np.asarray(
            [item[1] for item in sorted_variants],
            dtype=np.float64,
        )
        self.total_trace_weight: float = float(self.unique_weights.sum())

        self.unique_suffix_sets: List[List[Set[int]]] = []
        self.activity_to_variant_indices: Dict[int, Set[int]] = {
            a: set() for a in range(self.num_event_types)
        }

        for var_idx, trace in enumerate(self.unique_traces):
            L = len(trace)
            suffixes: List[Set[int]] = [set() for _ in range(L + 1)]
            running_set: Set[int] = set()
            for pos in range(L - 1, -1, -1):
                running_set = running_set | {trace[pos]}
                suffixes[pos] = running_set
            self.unique_suffix_sets.append(suffixes)

            for act in suffixes[0]:
                self.activity_to_variant_indices[act].add(var_idx)

        if TRAINING_VARIANT_COVERAGE >= 0.9999 or len(self.unique_traces) <= 64:
            self.train_variant_count = min(len(self.unique_traces), 300)
        else:
            cum_weights = np.cumsum(self.unique_weights) / max(self.total_trace_weight, 1.0)
            cutoff = int(np.searchsorted(cum_weights, TRAINING_VARIANT_COVERAGE)) + 1
            self.train_variant_count = min(len(self.unique_traces), max(64, cutoff))

    def _build_prior_and_edge_partitions(self) -> None:

        n = self.num_event_types
        counts = self.transition_count_matrix.astype(np.float32)
        cand_mask = self.candidate_edge_mask.astype(bool)
        num_traces = float(len(self.event_log))

        dep_matrix = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if not cand_mask[i, j]:
                    continue
                if i == j:
                    dep_matrix[i, i] = counts[i, i] / (counts[i, i] + 1.0)
                else:
                    dep_matrix[i, j] = (counts[i, j] - counts[j, i]) / (
                        counts[i, j] + counts[j, i] + 1.0
                    )

        out_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
        in_sums = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
        out_ratio = counts / out_sums
        in_ratio = counts / in_sums
        rel_matrix = np.maximum(out_ratio, in_ratio) * cand_mask.astype(np.float32)
        min_dir_ratio = np.minimum(out_ratio, in_ratio) * cand_mask.astype(np.float32)

        if num_traces >= 200.0:
            min_cons_cnt = max(5.0, 0.01 * num_traces)
            high_support_cnt = max(10.0, 0.02 * num_traces)
            min_noise_cnt = 2.0
            min_ratio_gate = 0.02
        else:
            min_cons_cnt = 1.0
            high_support_cnt = float("inf")
            min_noise_cnt = 0.0
            min_ratio_gate = 0.0

        backbone_mask = np.zeros((n, n), dtype=bool)
        for i in range(n):
            row_counts = counts[i].copy()
            row_counts[i] = 0.0
            row_counts[~cand_mask[i]] = 0.0
            if row_counts.max() >= min_cons_cnt:
                j_best = int(np.argmax(row_counts))
                if min_dir_ratio[i, j_best] >= min_ratio_gate:
                    backbone_mask[i, j_best] = True

            col_counts = counts[:, i].copy()
            col_counts[i] = 0.0
            col_counts[~cand_mask[:, i]] = 0.0
            if col_counts.max() >= min_cons_cnt:
                u_best = int(np.argmax(col_counts))
                if min_dir_ratio[u_best, i] >= min_ratio_gate:
                    backbone_mask[u_best, i] = True

        consensus_mask = cand_mask & (
            backbone_mask
            | (
                (dep_matrix >= 0.70)
                & (min_dir_ratio >= min_ratio_gate)
                & (counts >= min_cons_cnt)
                & ((rel_matrix >= 0.30) | (counts >= high_support_cnt))
            )
        )

        off_diag = ~np.eye(n, dtype=bool)
        noise_mask = (
            cand_mask
            & (~consensus_mask)
            & ((counts < min_noise_cnt) | (rel_matrix < 0.005) | (off_diag & (dep_matrix <= -0.15)))
        )

        conflict_mask = cand_mask & (~consensus_mask) & (~noise_mask)

        if not np.any(conflict_mask):
            conflict_mask = cand_mask & (~backbone_mask)
            consensus_mask = cand_mask & backbone_mask
            noise_mask = np.zeros((n, n), dtype=bool)

        self.dependency_matrix = dep_matrix
        self.relative_freq_matrix = rel_matrix
        self.min_dir_ratio_matrix = min_dir_ratio
        self.consensus_edge_mask = consensus_mask.astype(np.float32)
        self.conflict_edge_mask = conflict_mask.astype(np.float32)
        self.noise_edge_mask = noise_mask.astype(np.float32)

        prior_adj = np.zeros((n, n), dtype=np.float32)
        prior_adj[consensus_mask] = PRIOR_CONSENSUS_PROB
        prior_adj[conflict_mask] = PRIOR_CONFLICT_PROB
        prior_adj[noise_mask] = PRIOR_NOISE_PROB
        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(prior_adj, 0.0)
        self.prior_adj_np = prior_adj

        self.edge_static_features_np = np.stack(
            [
                rel_matrix,
                np.clip((dep_matrix + 1.0) * 0.5, 0.0, 1.0) * cand_mask.astype(np.float32),
                min_dir_ratio,
            ],
            axis=-1,
        ).astype(np.float32)

    def prune_unreachable_dfg_edges(
        self,
        graph: np.ndarray,
    ) -> np.ndarray:

        g = (np.asarray(graph, dtype=np.float32) >= self.graph_threshold).astype(np.float32)
        g *= self.candidate_edge_mask
        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(g, 0.0)
        if np.count_nonzero(g) == 0:
            return g

        start_ids = set(self.start_activity_ids)
        end_ids = set(self.end_activity_ids)
        if not start_ids or not end_ids:
            return g

        changed = True
        while changed:
            changed = False
            fwd = set(start_ids)
            q = deque(start_ids)
            while q:
                u = q.popleft()
                for v in np.where(g[u] > 0)[0]:
                    v_int = int(v)
                    if v_int not in fwd:
                        fwd.add(v_int)
                        q.append(v_int)

            bwd = set(end_ids)
            q = deque(end_ids)
            while q:
                v = q.popleft()
                for u in np.where(g[:, v] > 0)[0]:
                    u_int = int(u)
                    if u_int not in bwd:
                        bwd.add(u_int)
                        q.append(u_int)

            valid_nodes = fwd & bwd
            for u, v in np.argwhere(g > 0):
                if int(u) not in valid_nodes or int(v) not in valid_nodes:
                    g[int(u), int(v)] = 0.0
                    changed = True

        if np.count_nonzero(g) == 0:
            return np.zeros_like(g, dtype=np.float32)
        return g

    def _build_pm4py_log(self):

        if pm4py is None:
            raise ImportError("requires PM4Py. Run: pip install pm4py")

        rows = []
        base_time = datetime.datetime(2000, 1, 1)

        for case_id, trace in enumerate(self.event_log):
            for event_index, activity_id in enumerate(trace):
                rows.append(
                    {
                        "case:concept:name": str(case_id),
                        "concept:name": self.id_to_activity.get(
                            activity_id,
                            str(activity_id),
                        ),
                        "time:timestamp": (base_time + datetime.timedelta(minutes=event_index)),
                    }
                )

        dataframe = pd.DataFrame(rows)

        return pm4py.format_dataframe(
            dataframe,
            case_id="case:concept:name",
            activity_key="concept:name",
            timestamp_key="time:timestamp",
        )

    def _get_pm4py_log(self):

        if self.pm4py_log is None:
            self.pm4py_log = self._build_pm4py_log()
        return self.pm4py_log

    @staticmethod
    def _build_default_activity_map(
        event_log: EventLog,
    ) -> Dict[str, int]:
        activities = sorted({event for trace in event_log for event in trace})
        return {str(activity): index for index, activity in enumerate(activities)}

    @classmethod
    def from_path(
        cls,
        path: Union[str, os.PathLike],
        case_col: Optional[str] = None,
        activity_col: Optional[str] = None,
        timestamp_col: Optional[str] = None,
        lifecycle_col: Optional[str] = None,
        graph_threshold: Optional[float] = None,
    ) -> "ProcessMiningEnv":

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        suffix = path.suffix.lower()
        is_tabular = suffix in {".csv", ".tsv"}

        if suffix == ".txt":
            with path.open(
                "r",
                encoding="utf-8",
                errors="ignore",
            ) as file:
                first_line = file.readline()
            is_tabular = "," in first_line or "\t" in first_line

        if suffix == ".xes":
            traces = cls._load_xes(path)
        elif is_tabular:
            traces = cls._load_tabular(
                path,
                case_col,
                activity_col,
                timestamp_col,
                lifecycle_col,
            )
        else:
            traces = cls._load_sequence(path)

        activity_names = sorted({activity for trace in traces for activity in trace})

        activity_to_id = {name: index for index, name in enumerate(activity_names)}
        id_to_activity = {index: name for name, index in activity_to_id.items()}

        event_log = [
            [activity_to_id[activity] for activity in trace] for trace in traces if len(trace) >= 1
        ]

        return cls(
            event_log=event_log,
            activity_to_id=activity_to_id,
            id_to_activity=id_to_activity,
            graph_threshold=graph_threshold,
        )

    @staticmethod
    def _load_xes(path: Path) -> List[List[str]]:

        if pm4py is None:
            raise ImportError("Reading XES requires PM4Py. Run: pip install pm4py")

        log = pm4py.read_xes(str(path))
        traces: List[List[str]] = []
        missing_activity_events = 0

        for trace in log:
            activity_names = []

            for event in trace:
                activity = event.get("concept:name")

                if activity is None or not str(activity).strip():
                    missing_activity_events += 1
                    continue

                activity_names.append(str(activity).strip())

            if activity_names:
                traces.append(activity_names)

        singleton_count = sum(len(trace) == 1 for trace in traces)

        print(
            f"Log statistics: traces={len(traces)}, "
            f"singleton_traces={singleton_count}, "
            f"missing_activity_events={missing_activity_events}"
        )

        return traces

    @staticmethod
    def _guess_col(
        columns: Sequence[str],
        candidates: Sequence[str],
        exclude: Optional[Sequence[str]] = None,
    ) -> Optional[str]:

        excluded = set(exclude or [])

        available = [
            (str(column).lower().strip(), column) for column in columns if column not in excluded
        ]

        for token in candidates:
            normalized_token = token.lower().strip()

            for normalized_column, original_column in available:
                if normalized_column == normalized_token:
                    return original_column

        for token in candidates:
            normalized_token = token.lower().strip()

            matches = [
                (len(normalized_column), original_column)
                for normalized_column, original_column in available
                if normalized_token in normalized_column
            ]

            if matches:
                return min(
                    matches,
                    key=lambda item: item[0],
                )[1]

        return None

    @classmethod
    def _load_tabular(
        cls,
        path: Path,
        case_col: Optional[str],
        activity_col: Optional[str],
        timestamp_col: Optional[str],
        lifecycle_col: Optional[str],
    ) -> List[List[str]]:

        suffix = path.suffix.lower()

        if suffix == ".tsv":
            separator = "\t"
        elif suffix == ".csv":
            separator = ","
        else:
            separator = None

        bad_line_count = 0

        def skip_bad_line(_: List[str]) -> None:
            nonlocal bad_line_count
            bad_line_count += 1
            return None

        dataframe = pd.read_csv(
            path,
            sep=separator,
            engine="python",
            on_bad_lines=skip_bad_line,
        )

        parsed_rows = len(dataframe)
        dataframe["_source_order"] = np.arange(parsed_rows)

        case_col = case_col or cls._guess_col(
            dataframe.columns,
            [
                "case:concept:name",
                "case_id",
                "case id",
                "caseid",
                "case",
            ],
        )

        activity_col = activity_col or cls._guess_col(
            dataframe.columns,
            [
                "concept:name",
                "activity",
                "activity_name",
                "task",
                "event",
            ],
            exclude=([case_col] if case_col is not None else None),
        )

        timestamp_col = timestamp_col or cls._guess_col(
            dataframe.columns,
            [
                "time:timestamp",
                "timestamp",
                "event_time",
                "time",
            ],
            exclude=[column for column in [case_col, activity_col] if column is not None],
        )

        lifecycle_col = lifecycle_col or cls._guess_col(
            dataframe.columns,
            [
                "lifecycle:transition",
                "lifecycle",
                "transition",
            ],
            exclude=[
                column
                for column in [
                    case_col,
                    activity_col,
                    timestamp_col,
                ]
                if column is not None
            ],
        )

        if case_col is None or activity_col is None:
            raise ValueError(
                f"Could not infer case or activity column. Columns: {list(dataframe.columns)}"
            )

        selected_columns = [
            column
            for column in [
                case_col,
                activity_col,
                timestamp_col,
                lifecycle_col,
            ]
            if column is not None
        ]

        missing_columns = [column for column in selected_columns if column not in dataframe.columns]

        if missing_columns:
            raise ValueError(f"Missing columns: {missing_columns}")

        if case_col == activity_col:
            raise ValueError(f"Case and activity columns must differ, both are: {case_col!r}")

        missing_case_mask = dataframe[case_col].isna() | (
            dataframe[case_col].astype(str).str.strip().eq("")
        )

        missing_activity_mask = dataframe[activity_col].isna() | (
            dataframe[activity_col].astype(str).str.strip().eq("")
        )

        missing_case_count = int(missing_case_mask.sum())
        missing_activity_count = int(missing_activity_mask.sum())

        valid_mask = ~(missing_case_mask | missing_activity_mask)
        dataframe = dataframe.loc[valid_mask].copy()

        dataframe[case_col] = dataframe[case_col].astype(str).str.strip()
        dataframe[activity_col] = dataframe[activity_col].astype(str).str.strip()

        lifecycle_filtered_count = 0

        if lifecycle_col is not None:
            complete_mask = (
                dataframe[lifecycle_col]
                .astype(str)
                .str.upper()
                .str.strip()
                .isin({"COMPLETE", "COMPLETED"})
            )

            lifecycle_filtered_count = int((~complete_mask).sum())
            dataframe = dataframe.loc[complete_mask].copy()

        timestamp_failure_count = 0

        if timestamp_col is not None:
            raw_timestamp = dataframe[timestamp_col]

            parsed_timestamp = pd.to_datetime(
                raw_timestamp,
                errors="coerce",
            )

            nonempty_timestamp = raw_timestamp.notna() & (
                raw_timestamp.astype(str).str.strip().ne("")
            )

            timestamp_failure_count = int((nonempty_timestamp & parsed_timestamp.isna()).sum())

            dataframe[timestamp_col] = parsed_timestamp

            dataframe = dataframe.sort_values(
                [
                    case_col,
                    timestamp_col,
                    "_source_order",
                ],
                kind="mergesort",
            )

        traces = [
            group[activity_col].tolist()
            for _, group in dataframe.groupby(
                case_col,
                sort=False,
            )
            if len(group) >= 1
        ]

        singleton_count = sum(len(trace) == 1 for trace in traces)

        print(
            f"Log statistics: parsed_rows={parsed_rows}, "
            f"bad_lines_skipped={bad_line_count}, "
            f"missing_case_rows={missing_case_count}, "
            f"missing_activity_rows={missing_activity_count}, "
            f"lifecycle_filtered_rows={lifecycle_filtered_count}, "
            f"timestamp_parse_failures={timestamp_failure_count}, "
            f"valid_events={len(dataframe)}, "
            f"traces={len(traces)}, "
            f"singleton_traces={singleton_count}"
        )

        return traces

    @staticmethod
    def _load_sequence(path: Path) -> List[List[str]]:

        traces: List[List[str]] = []
        total_lines = 0
        empty_lines = 0

        with path.open(
            "r",
            encoding="utf-8",
            errors="ignore",
        ) as file:
            for line in file:
                total_lines += 1

                tokens = [token for token in line.strip().split() if token and token != "[EOC]"]

                if tokens:
                    traces.append(tokens)
                else:
                    empty_lines += 1

        if not traces:
            raise ValueError(f"No valid traces in: {path}")

        singleton_count = sum(len(trace) == 1 for trace in traces)

        print(
            f"Log statistics: total_lines={total_lines}, "
            f"empty_lines={empty_lines}, "
            f"traces={len(traces)}, "
            f"singleton_traces={singleton_count}"
        )

        return traces

    def _count_real_edges(self) -> Counter:

        edge_counter: Counter = Counter()

        for trace in self.event_log:
            for source, target in zip(trace[:-1], trace[1:]):
                edge_counter[(source, target)] += 1

        return edge_counter

    def _build_transition_count_matrix(self) -> np.ndarray:

        counts = np.zeros(
            (
                self.num_event_types,
                self.num_event_types,
            ),
            dtype=np.float32,
        )

        for trace in self.event_log:
            for source, target in zip(trace[:-1], trace[1:]):
                counts[source, target] += 1.0

        return counts

    def _build_precision_state_cache(
        self,
        context_order: int = 2,
    ) -> None:

        state_to_index: Dict[Tuple[int, ...], int] = {}

        state_current: List[int] = []
        state_visit_weights: List[float] = []
        state_observed_sets: List[set] = []

        for trace in self.event_log:
            for index in range(len(trace) - 1):
                start = max(0, index - context_order + 1)

                state = tuple(trace[start : index + 1])
                next_activity = trace[index + 1]

                state_index = state_to_index.get(state)

                if state_index is None:
                    state_index = len(state_current)
                    state_to_index[state] = state_index
                    state_current.append(trace[index])
                    state_visit_weights.append(0.0)
                    state_observed_sets.append(set())

                state_visit_weights[state_index] += 1.0
                state_observed_sets[state_index].add(next_activity)

        number_of_states = len(state_current)

        observed_mask = np.zeros(
            (
                number_of_states,
                self.num_event_types,
            ),
            dtype=bool,
        )

        for state_index, observed_set in enumerate(state_observed_sets):
            for next_activity in observed_set:
                observed_mask[state_index, next_activity] = True

        self.precision_state_current = np.asarray(
            state_current,
            dtype=np.int64,
        )

        self.precision_state_visit_weights = np.asarray(
            state_visit_weights,
            dtype=np.float32,
        )

        self.precision_state_observed_mask = observed_mask

        weight_by_current = np.zeros(
            self.num_event_types,
            dtype=np.float32,
        )

        observed_weight_by_edge = np.zeros(
            (
                self.num_event_types,
                self.num_event_types,
            ),
            dtype=np.float32,
        )

        for state_index, current_activity in enumerate(self.precision_state_current):
            state_weight = self.precision_state_visit_weights[state_index]

            weight_by_current[current_activity] += state_weight

            observed_weight_by_edge[current_activity] += (
                observed_mask[state_index].astype(np.float32) * state_weight
            )

        self.precision_state_weight_by_current = weight_by_current
        self.precision_observed_weight_by_edge = observed_weight_by_edge

    def set_candidate_mode(
        self,
        mode: str = "observed",
    ) -> None:

        observed = self.real_edge_mask.astype(bool)

        if mode == "observed":
            candidate = observed.copy()

        elif mode == "expanded":
            two_hop = (observed.astype(np.int32) @ observed.astype(np.int32)) > 0
            candidate = observed | two_hop

        elif mode == "all":
            candidate = np.ones_like(observed, dtype=bool)

        else:
            raise ValueError(f"Unsupported candidate mode: {mode}")

        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(candidate, False)

        self.candidate_mode = mode
        self.candidate_edge_mask = candidate.astype(np.float32)
        if hasattr(self, "total_transitions"):
            self._build_prior_and_edge_partitions()

    def _build_node_features(self) -> np.ndarray:

        number_of_activities = self.num_event_types

        in_counts = np.zeros(number_of_activities, dtype=np.float32)
        out_counts = np.zeros(number_of_activities, dtype=np.float32)
        activity_counts = np.zeros(number_of_activities, dtype=np.float32)
        start_counts = np.zeros(number_of_activities, dtype=np.float32)
        end_counts = np.zeros(number_of_activities, dtype=np.float32)

        for trace in self.event_log:
            start_counts[trace[0]] += 1
            end_counts[trace[-1]] += 1

            for activity in trace:
                activity_counts[activity] += 1

            for source, target in zip(trace[:-1], trace[1:]):
                out_counts[source] += 1
                in_counts[target] += 1

        features = np.stack(
            [
                in_counts,
                out_counts,
                activity_counts,
                start_counts,
                end_counts,
            ],
            axis=1,
        )

        denominator = np.maximum(
            features.max(axis=0, keepdims=True),
            1.0,
        )

        return features / denominator

    def node_features(
        self,
        device: Union[torch.device, str] = "cpu",
    ) -> torch.Tensor:

        return torch.tensor(
            self.node_features_np,
            dtype=torch.float32,
            device=device,
        )

    def edge_static_features(
        self,
        device: Union[torch.device, str] = "cpu",
    ) -> torch.Tensor:

        return torch.tensor(
            self.edge_static_features_np,
            dtype=torch.float32,
            device=device,
        )

    def prior_adj_tensor(
        self,
        device: Union[torch.device, str] = "cpu",
    ) -> torch.Tensor:

        return torch.tensor(
            self.prior_adj_np,
            dtype=torch.float32,
            device=device,
        )

    def _has_start_end_path(self, graph: np.ndarray) -> bool:

        starts = set(self.start_activity_ids)
        ends = set(self.end_activity_ids)
        if not starts or not ends:
            return False
        if starts & ends:
            return True

        visited = set(starts)
        queue = deque(starts)
        while queue:
            u = queue.popleft()
            for v in np.flatnonzero(graph[u] > 0):
                v = int(v)
                if v in ends:
                    return True
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        return False

    # -----------------------------------------------------------------------
    # REACH Alignment Evaluation (Training & Testing Unified + Cached)
    # -----------------------------------------------------------------------
    def evaluate_reach_alignment(
        self,
        adj_matrix: Union[np.ndarray, torch.Tensor, WorkflowPetriNet],
        max_variants: Optional[int] = None,
        return_details: bool = False,
        base_cache_entry: Optional[Dict[str, Any]] = None,
        changed_edge: Optional[Tuple[int, int, str]] = None,
    ) -> Union[
        Tuple[float, float],
        Tuple[float, float, Dict[str, Any]],
    ]:

        if isinstance(adj_matrix, WorkflowPetriNet):
            wnet = adj_matrix
            graph = None
            model_key = (
                "petri",
                wnet.initial_marking,
                wnet.final_marking,
                tuple(wnet.trans_inputs),
                tuple(wnet.trans_outputs),
                tuple(wnet.trans_labels),
            )
        else:
            graph = _as_hard_graph(adj_matrix, threshold=self.graph_threshold)
            wnet = None
            model_key = graph.tobytes()

        num_vars = (
            len(self.unique_traces)
            if max_variants is None
            else min(len(self.unique_traces), int(max_variants))
        )
        ctx_order = self.precision_context_order

        cache_key = (model_key, num_vars, ctx_order)
        cached_entry = self._graph_eval_cache.get(cache_key)
        if cached_entry is not None:
            if return_details:
                return (
                    cached_entry["fitness"],
                    cached_entry["precision"],
                    cached_entry,
                )
            return cached_entry["fitness"], cached_entry["precision"]

        aligner = None
        if graph is None or self._has_start_end_path(graph):
            if wnet is None:
                wnet = build_workflow_net_from_dfg(
                    graph,
                    self.num_event_types,
                    self.start_activity_ids,
                    self.end_activity_ids,
                    self.singleton_activity_ids,
                )
            aligner = REACHAligner(wnet, self.num_event_types)
        if aligner is None or not aligner.has_complete_path:
            details = {
                "fitness": 0.0,
                "precision": 0.0,
                "trace_raw_costs": np.zeros(num_vars, dtype=np.int64),
                "trace_async_costs": np.full(num_vars, np.inf, dtype=np.float64),
                "trace_moves_list": [[] for _ in range(num_vars)],
                "edges_used_by_variant": [set() for _ in range(num_vars)],
                "least_cost": None,
                "num_vars": num_vars,
                "approximate_alignment": False,
                "no_start_end_path": True,
            }
            if len(self._graph_eval_cache) < 4096:
                self._graph_eval_cache[cache_key] = details
            if return_details:
                return 0.0, 0.0, details
            return 0.0, 0.0

        trace_raw_costs = np.zeros(num_vars, dtype=np.int64)
        trace_async_costs = np.zeros(num_vars, dtype=np.float64)
        trace_moves_list: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(num_vars)]
        edges_used_by_variant: List[Set[Tuple[int, int]]] = [set() for _ in range(num_vars)]

        total_cost_sum = 0.0
        total_worst_sum = 0.0
        least_model_cost = max(1, aligner.least_cost_async)

        state_weights: Dict[Tuple[int, ...], float] = {}
        state_executed_acts: Dict[Tuple[int, ...], Set[int]] = {}
        state_available_acts: Dict[Tuple[int, ...], Set[int]] = {}

        can_incremental = (
            graph is not None
            and base_cache_entry is not None
            and changed_edge is not None
            and base_cache_entry.get("num_vars") == num_vars
            and len(base_cache_entry.get("trace_moves_list", ())) == num_vars
            and base_cache_entry.get("least_cost") == least_model_cost
        )

        if can_incremental:
            u_edge, v_edge, op_type = changed_edge
            base_raw = base_cache_entry["trace_raw_costs"]
            base_async = base_cache_entry["trace_async_costs"]
            base_moves = base_cache_entry["trace_moves_list"]
            base_used = base_cache_entry["edges_used_by_variant"]

            for idx in range(num_vars):
                reuse = False
                if op_type == "remove" and (u_edge, v_edge) not in base_used[idx]:
                    reuse = True
                elif op_type == "add" and base_async[idx] == 0:
                    reuse = True

                if reuse:
                    trace_raw_costs[idx] = base_raw[idx]

                    marking = wnet.initial_marking
                    remapped = []
                    for kind, log_act, model_act, old_transition in base_moves[idx]:
                        if kind == MOVE_LOG:
                            transition = -1
                        else:
                            transition = next(
                                (
                                    t
                                    for t in aligner.enabled_transitions(marking)
                                    if wnet.trans_labels[t] == model_act
                                ),
                                None,
                            )
                            if transition is None:
                                break
                            marking = aligner.execute_transition(marking, transition)
                        remapped.append((kind, log_act, model_act, transition))
                    if len(remapped) == len(base_moves[idx]) and aligner.is_final(marking):
                        trace_moves_list[idx] = remapped
                    else:
                        trace_raw_costs[idx], trace_moves_list[idx] = aligner.align_trace(
                            self.unique_traces[idx],
                            self.unique_suffix_sets[idx],
                        )
                else:
                    raw_c, mvs = aligner.align_trace(
                        self.unique_traces[idx],
                        self.unique_suffix_sets[idx],
                    )
                    trace_raw_costs[idx] = raw_c
                    trace_moves_list[idx] = mvs
        else:
            for idx in range(num_vars):
                raw_c, mvs = aligner.align_trace(
                    self.unique_traces[idx],
                    self.unique_suffix_sets[idx],
                )
                trace_raw_costs[idx] = raw_c
                trace_moves_list[idx] = mvs

        for idx in range(num_vars):
            trace = self.unique_traces[idx]
            weight = float(self.unique_weights[idx])
            raw_cost = int(trace_raw_costs[idx])
            moves = trace_moves_list[idx]

            async_cost = float(raw_cost // REACH_COST_ASYNC)
            trace_async_costs[idx] = async_cost

            worst_cost = float(len(trace) + least_model_cost)
            total_cost_sum += weight * async_cost
            total_worst_sum += weight * worst_cost

            model_prefix: List[int] = []
            prev_act: Optional[int] = None
            marking = wnet.initial_marking
            anchor = marking
            for mv_type, _, model_act, transition in moves:
                if mv_type in (MOVE_SYNC, MOVE_MODEL) and model_act >= 0:
                    state_key = tuple(model_prefix[-ctx_order:])
                    state_weights[state_key] = state_weights.get(state_key, 0.0) + weight

                    exec_set = state_executed_acts.get(state_key)
                    if exec_set is None:
                        exec_set = set()
                        state_executed_acts[state_key] = exec_set
                    exec_set.add(model_act)

                    state_available_acts.setdefault(state_key, set()).update(
                        aligner.available_visible_labels(anchor)
                        | {model_act}
                        | (set(self.start_activity_ids) if not model_prefix else set())
                    )

                    if prev_act is not None:
                        edges_used_by_variant[idx].add((prev_act, model_act))
                    prev_act = model_act
                    model_prefix.append(model_act)
                if transition >= 0:
                    marking = aligner.execute_transition(marking, transition)
                if mv_type in (MOVE_SYNC, MOVE_MODEL):
                    anchor = marking
            if marking != wnet.final_marking:
                raise AssertionError("Alignment did not reach the final marking")

        fitness = 1.0 - (total_cost_sum / total_worst_sum) if total_worst_sum > 0 else 0.0

        prec_num = 0.0
        prec_den = 0.0
        for state_key, w_v in state_weights.items():
            oe_count = len(state_executed_acts.get(state_key, ()))
            ae_count = len(state_available_acts.get(state_key, ()))
            prec_num += w_v * oe_count
            prec_den += w_v * max(ae_count, oe_count)

        precision = (prec_num / prec_den) if prec_den > 0 else 0.0
        fitness = float(np.clip(fitness, 0.0, 1.0))
        precision = float(np.clip(precision, 0.0, 1.0))

        details = {
            "fitness": fitness,
            "precision": precision,
            "trace_raw_costs": trace_raw_costs,
            "trace_async_costs": trace_async_costs,
            "trace_moves_list": trace_moves_list,
            "edges_used_by_variant": edges_used_by_variant,
            "least_cost": least_model_cost,
            "num_vars": num_vars,
            "approximate_alignment": False,
            "no_start_end_path": False,
        }

        if len(self._graph_eval_cache) < 4096:
            self._graph_eval_cache[cache_key] = details

        if return_details:
            return fitness, precision, details

        return fitness, precision

    def evaluate_training_proxy(
        self,
        adj_matrix: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[float, float]:

        return self.evaluate_reach_alignment(
            adj_matrix,
            max_variants=self.train_variant_count,
            return_details=False,
        )

    def evaluate_optimal_replay(
        self,
        adj_matrix: Union[np.ndarray, torch.Tensor, WorkflowPetriNet, "DiscoveredModel"],
    ) -> Tuple[float, float]:

        if isinstance(adj_matrix, DiscoveredModel):
            if adj_matrix.graph is not None:
                adj_matrix = adj_matrix.graph
            elif adj_matrix.net is not None:
                adj_matrix = workflow_net_from_native(adj_matrix, self)
            else:
                raise ValueError("Discovered model is empty")
        return self.evaluate_reach_alignment(
            adj_matrix,
            max_variants=None,
            return_details=False,
        )

    def compute_sampled_alignment_marginals(
        self,
        current_graph: Union[np.ndarray, torch.Tensor],
        sampled_edges: List[Tuple[int, int]],
        use_gei_modulation: Optional[bool] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        base_graph = _as_hard_graph(current_graph, threshold=self.graph_threshold)
        base_graph *= self.candidate_edge_mask

        if np.count_nonzero(base_graph) == 0 and len(self.singleton_activity_ids) == 0:
            base_graph = _as_hard_graph(self.prior_adj_np, threshold=self.graph_threshold)

        n = self.num_event_types
        marginal_f = np.zeros((n, n), dtype=np.float32)
        marginal_p = np.zeros((n, n), dtype=np.float32)
        evaluated_mask = np.zeros((n, n), dtype=np.float32)

        base_f, base_p, base_entry = self.evaluate_reach_alignment(
            base_graph,
            max_variants=self.train_variant_count,
            return_details=True,
        )

        apply_gei_modulation = (
            USE_GEI_MODULATED_VALUATION if use_gei_modulation is None else bool(use_gei_modulation)
        )
        if apply_gei_modulation:
            delta_fp = float(base_f - base_p)
            omega_f = max(0.05, 1.0 - 2.0 * float(GEI_BETA) * delta_fp)
            omega_p = max(0.05, 1.0 + 2.0 * float(GEI_BETA) * delta_fp)
        else:
            omega_f = 1.0
            omega_p = 1.0

        for u, v in sampled_edges:
            if self.candidate_edge_mask[u, v] <= 0:
                continue
            if not ALLOW_SELF_LOOPS and u == v:
                continue

            is_currently_in = base_graph[u, v] > 0.5
            perturbed = base_graph.copy()

            if is_currently_in:
                perturbed[u, v] = 0.0
                f_without, p_without = self.evaluate_reach_alignment(
                    perturbed,
                    max_variants=self.train_variant_count,
                    return_details=False,
                    base_cache_entry=base_entry,
                    changed_edge=(int(u), int(v), "remove"),
                )
                f_with, p_with = base_f, base_p
            else:
                perturbed[u, v] = 1.0
                f_with, p_with = self.evaluate_reach_alignment(
                    perturbed,
                    max_variants=self.train_variant_count,
                    return_details=False,
                    base_cache_entry=base_entry,
                    changed_edge=(int(u), int(v), "add"),
                )
                f_without, p_without = base_f, base_p

            v_f = max(0.0, float(f_with - f_without)) * omega_f
            v_p = max(0.0, float(p_without - p_with)) * omega_p

            marginal_f[u, v] = v_f
            marginal_p[u, v] = v_p
            evaluated_mask[u, v] = 1.0

        return marginal_f, marginal_p, evaluated_mask

    def compute_marginal_values(
        self,
        current_graph: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[np.ndarray, np.ndarray]:

        base_graph = _as_hard_graph(current_graph, threshold=self.graph_threshold)
        edge_mask = self.candidate_edge_mask.astype(np.float32)

        marginal_fitness = (self.transition_count_matrix / max(self.total_transitions, 1.0)).astype(
            np.float32
        ) * edge_mask

        allowed_branch_count = base_graph.sum(axis=1)
        base_denominator = float(
            np.dot(
                self.precision_state_weight_by_current,
                allowed_branch_count,
            )
        )
        base_numerator = float(np.sum(base_graph * self.precision_observed_weight_by_edge))

        state_weights = self.precision_state_weight_by_current.reshape(-1, 1)
        observed_weights = self.precision_observed_weight_by_edge

        add_delta = (1.0 - base_graph) * edge_mask
        remove_delta = base_graph * edge_mask

        add_denominator = base_denominator + state_weights * add_delta
        add_numerator = base_numerator + observed_weights * add_delta

        remove_denominator = base_denominator - state_weights * remove_delta
        remove_numerator = base_numerator - observed_weights * remove_delta

        precision_after_add = np.divide(
            add_numerator,
            add_denominator,
            out=np.zeros_like(add_numerator, dtype=np.float32),
            where=add_denominator > 0,
        )
        precision_after_remove = np.divide(
            remove_numerator,
            remove_denominator,
            out=np.zeros_like(remove_numerator, dtype=np.float32),
            where=remove_denominator > 0,
        )

        marginal_precision = (precision_after_remove - precision_after_add).astype(
            np.float32
        ) * edge_mask

        return marginal_fitness, marginal_precision

    def get_bid_reference_scale(
        self,
        raw_fitness: np.ndarray,
        raw_precision: np.ndarray,
        valid_mask: np.ndarray,
    ) -> Union[float, Tuple[float, float]]:

        edge_mask = self.candidate_edge_mask.astype(np.float32)
        mask_bool = (valid_mask > 0) & (edge_mask > 0)
        fitness_nonneg = np.maximum(raw_fitness, 0.0).astype(np.float32) * edge_mask
        precision_nonneg = np.maximum(raw_precision, 0.0).astype(np.float32) * edge_mask

        if not mask_bool.any():
            return 1.0 if BID_NORMALIZATION_MODE == "common" else (1.0, 1.0)

        conflict_obs = mask_bool & (self.conflict_edge_mask > 0)
        ref_mask = conflict_obs if conflict_obs.any() else mask_bool
        f_pos = fitness_nonneg[ref_mask]
        p_pos = precision_nonneg[ref_mask]
        f_pos = f_pos[f_pos > 1e-9]
        p_pos = p_pos[p_pos > 1e-9]

        if BID_NORMALIZATION_MODE == "common":
            joint = np.concatenate([f_pos, p_pos])
            return max(float(np.median(joint)), 1e-6) if joint.size else 1.0

        scale_f = max(float(np.median(f_pos)), 1e-6) if f_pos.size else 1.0
        scale_p = max(float(np.median(p_pos)), 1e-6) if p_pos.size else 1.0
        return scale_f, scale_p

    def scale_bid_values(
        self,
        raw_fitness: np.ndarray,
        raw_precision: np.ndarray,
        valid_mask: np.ndarray,
        reference_scale: Optional[Union[float, Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:

        edge_mask = self.candidate_edge_mask.astype(np.float32)
        mask_bool = (valid_mask > 0) & (edge_mask > 0)

        fitness_nonneg = np.maximum(raw_fitness, 0.0).astype(np.float32) * edge_mask
        precision_nonneg = np.maximum(raw_precision, 0.0).astype(np.float32) * edge_mask

        target_fitness = np.zeros_like(fitness_nonneg, dtype=np.float32)
        target_precision = np.zeros_like(precision_nonneg, dtype=np.float32)

        if mask_bool.any():
            scales = (
                self.get_bid_reference_scale(raw_fitness, raw_precision, valid_mask)
                if reference_scale is None
                else reference_scale
            )
            if isinstance(scales, (tuple, list, np.ndarray)):
                if len(scales) != 2:
                    raise ValueError("Separate normalization requires two reference scales")
                s0_f = max(float(scales[0]), 1e-6)
                s0_p = max(float(scales[1]), 1e-6)
            else:
                s0_f = s0_p = max(float(scales), 1e-6)

            f_obs = fitness_nonneg[mask_bool]
            p_obs = precision_nonneg[mask_bool]
            target_fitness[mask_bool] = np.where(f_obs > 0.0, f_obs / (f_obs + s0_f), 0.0)
            target_precision[mask_bool] = np.where(p_obs > 0.0, p_obs / (p_obs + s0_p), 0.0)

        return target_fitness, target_precision

    def compute_bid_targets(
        self,
        current_graph: Union[np.ndarray, torch.Tensor],
        device: Union[torch.device, str] = "cpu",
        reference_scale: Optional[Union[float, Tuple[float, float]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        raw_f, raw_p = self.compute_marginal_values(current_graph)
        target_f, target_p = self.scale_bid_values(
            raw_f,
            raw_p,
            self.candidate_edge_mask,
            reference_scale=reference_scale,
        )
        return (
            torch.tensor(target_f, dtype=torch.float32, device=device),
            torch.tensor(target_p, dtype=torch.float32, device=device),
        )


# =========================================================================
# Module 3: Graph Attention Bidding Networks

# =========================================================================


class GraphAttentionLayer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.node_projection = nn.Linear(
            in_dim,
            out_dim,
            bias=False,
        )

        self.attention = nn.Linear(
            2 * out_dim,
            1,
            bias=False,
        )

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.LeakyReLU(0.2)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:

        number_of_nodes = x.size(0)

        projected = self.node_projection(x)

        source_features = projected.unsqueeze(1).expand(
            number_of_nodes,
            number_of_nodes,
            -1,
        )

        target_features = projected.unsqueeze(0).expand(
            number_of_nodes,
            number_of_nodes,
            -1,
        )

        pair_features = torch.cat(
            [
                source_features,
                target_features,
            ],
            dim=-1,
        )

        attention_logits = self.activation(self.attention(pair_features)).squeeze(-1)

        adj_sym = torch.maximum(adj, adj.t())
        eye_mask = torch.eye(
            number_of_nodes,
            dtype=torch.bool,
            device=adj.device,
        )
        support = (adj_sym >= 0.35) | eye_mask
        edge_weight_prior = torch.where(
            eye_mask,
            torch.ones_like(adj_sym),
            adj_sym,
        ).clamp_min(1e-3)

        attention_logits = attention_logits + torch.log(edge_weight_prior)
        attention_logits = attention_logits.masked_fill(
            ~support,
            -1e9,
        )

        attention_weights = F.softmax(
            attention_logits,
            dim=-1,
        )

        attention_weights = self.dropout(attention_weights)

        return attention_weights @ projected


class BiddingNetwork(nn.Module):
    def __init__(
        self,
        num_event_types: int,
        feature_dim: int = 5,
        edge_static_dim: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.num_event_types = num_event_types
        self.edge_static_dim = edge_static_dim

        self.node_embedding = nn.Embedding(
            num_event_types,
            hidden_dim,
        )

        self.feature_projection = nn.Linear(
            feature_dim,
            hidden_dim,
        )

        self.layers = nn.ModuleList(
            [
                GraphAttentionLayer(
                    hidden_dim,
                    hidden_dim,
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

        self.edge_head = nn.Sequential(
            nn.Linear(
                2 * hidden_dim + 1 + edge_static_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),
            nn.ReLU(),
            nn.Linear(
                hidden_dim // 2,
                1,
            ),
        )
        self._reset_deterministic_parameters()

    def _reset_deterministic_parameters(self) -> None:

        with torch.no_grad():
            emb_w = _DET_RNG.normal(0.0, 1.0, size=tuple(self.node_embedding.weight.shape)).astype(
                np.float32
            )
            self.node_embedding.weight.copy_(
                torch.tensor(emb_w, dtype=torch.float32, device=self.node_embedding.weight.device)
            )
            for m in [
                self.feature_projection,
                *self.layers,
                getattr(self.edge_head, "0"),
                getattr(self.edge_head, "3"),
                getattr(self.edge_head, "5"),
            ]:
                lin_list = (
                    [m]
                    if hasattr(m, "weight")
                    else [
                        sub
                        for sub in [
                            getattr(m, "node_projection", None),
                            getattr(m, "attention", None),
                        ]
                        if sub is not None
                    ]
                )
                for lin in lin_list:
                    in_f = lin.weight.shape[1]
                    bound = 1.0 / np.sqrt(max(in_f, 1))
                    w = _DET_RNG.uniform(-bound, bound, size=tuple(lin.weight.shape)).astype(
                        np.float32
                    )
                    lin.weight.copy_(torch.tensor(w, dtype=torch.float32, device=lin.weight.device))
                    if getattr(lin, "bias", None) is not None:
                        b = _DET_RNG.uniform(-bound, bound, size=tuple(lin.bias.shape)).astype(
                            np.float32
                        )
                        lin.bias.copy_(torch.tensor(b, dtype=torch.float32, device=lin.bias.device))

    def forward(
        self,
        current_adj: torch.Tensor,
        node_features: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        edge_static_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        number_of_nodes = node_features.size(0)

        node_ids = torch.arange(
            number_of_nodes,
            device=node_features.device,
        )

        node_state = self.node_embedding(node_ids) + self.feature_projection(node_features)

        for layer, norm in zip(
            self.layers,
            self.norms,
        ):
            residual = node_state

            node_state = F.relu(
                layer(
                    node_state,
                    current_adj,
                )
            )

            node_state = norm(node_state + residual)

        source_state = node_state.unsqueeze(1).expand(
            number_of_nodes,
            number_of_nodes,
            -1,
        )

        target_state = node_state.unsqueeze(0).expand(
            number_of_nodes,
            number_of_nodes,
            -1,
        )

        adj_clean = current_adj * candidate_mask
        out_sum = adj_clean.sum(dim=1, keepdim=True).clamp_min(1e-6)
        in_sum = adj_clean.sum(dim=0, keepdim=True).clamp_min(1e-6)
        two_hop = (adj_clean / out_sum) @ (adj_clean / in_sum)
        edge_state = two_hop.unsqueeze(-1)

        if edge_static_features is None:
            edge_static_features = torch.zeros(
                (number_of_nodes, number_of_nodes, self.edge_static_dim),
                dtype=current_adj.dtype,
                device=current_adj.device,
            )

        edge_features = torch.cat(
            [
                source_state,
                target_state,
                edge_state,
                edge_static_features,
            ],
            dim=-1,
        )

        raw_output = self.edge_head(edge_features).squeeze(-1)
        outputs = F.softplus(raw_output)

        if candidate_mask is not None:
            if candidate_mask.shape != outputs.shape:
                raise ValueError(
                    "candidate_mask shape must match outputs, "
                    f" got {candidate_mask.shape} and {outputs.shape}"
                )

            outputs = outputs * candidate_mask.to(
                device=outputs.device,
                dtype=outputs.dtype,
            )

        if not ALLOW_SELF_LOOPS:
            outputs = outputs * (
                1.0
                - torch.eye(
                    number_of_nodes,
                    device=outputs.device,
                )
            )

        return outputs


# =========================================================================
# Module 4: Differentiable Vickrey Auction Layer (Continuous Relaxation)

# =========================================================================


class TemperatureScheduler:
    def __init__(
        self,
        initial: float,
        final: float,
        gamma: float,
    ) -> None:
        self.initial = initial
        self.final = final
        self.gamma = gamma
        self.step_index = 0

    @property
    def tau(self) -> float:

        return max(
            self.final,
            self.initial * (self.gamma**self.step_index),
        )

    def step(self) -> float:

        self.step_index += 1
        return self.tau


class DifferentiableVickreyAuction(nn.Module):
    def __init__(
        self,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.eps = eps

    def sample_gumbel(
        self,
        shape: torch.Size,
        device: torch.device,
    ) -> torch.Tensor:

        u_np = _DET_RNG.uniform(self.eps, 1.0 - self.eps, size=tuple(shape)).astype(np.float32)
        uniform = torch.tensor(u_np, dtype=torch.float32, device=device)

        return -torch.log(-torch.log(uniform))

    def forward(
        self,
        bid_f: torch.Tensor,
        bid_p: torch.Tensor,
        tau: float,
        candidate_mask: Optional[torch.Tensor] = None,
        noise_f: Optional[torch.Tensor] = None,
        noise_p: Optional[torch.Tensor] = None,
        training: bool = True,
    ) -> torch.Tensor:

        if bid_f.shape != bid_p.shape:
            raise ValueError(
                f"bid_f and bid_p shapes must match, got {bid_f.shape} and {bid_p.shape}"
            )

        if bid_f.ndim != 2 or bid_f.shape[0] != bid_f.shape[1]:
            raise ValueError(f"Bid matrices must be square,  shape: {bid_f.shape}")

        if tau <= 0:
            raise ValueError(f"tau must be positive, got {tau}")

        if candidate_mask is not None and candidate_mask.shape != bid_f.shape:
            raise ValueError(
                "candidate_mask shape must match the bids, "
                f" got {candidate_mask.shape} and {bid_f.shape}"
            )

        if (noise_f is None) != (noise_p is None):
            raise ValueError("noise_f and noise_p must both be supplied")

        if noise_f is not None:
            if noise_f.shape != bid_f.shape or noise_p.shape != bid_p.shape:
                raise ValueError("Gumbel noise shape must match the bids")

        if training:
            gumbel_f = (
                self.sample_gumbel(bid_f.shape, bid_f.device)
                if noise_f is None
                else noise_f.to(bid_f)
            )
            gumbel_p = (
                self.sample_gumbel(bid_p.shape, bid_p.device)
                if noise_p is None
                else noise_p.to(bid_p)
            )
        else:
            gumbel_f = torch.zeros_like(bid_f)
            gumbel_p = torch.zeros_like(bid_p)

        allocation = torch.sigmoid((bid_f - bid_p + gumbel_f - gumbel_p) / tau)

        if candidate_mask is not None:
            allocation = allocation * candidate_mask.to(
                device=allocation.device,
                dtype=allocation.dtype,
            )

        if not ALLOW_SELF_LOOPS:
            diagonal_mask = 1.0 - torch.eye(
                allocation.size(0),
                device=allocation.device,
            )
            allocation = allocation * diagonal_mask

        return allocation


# =========================================================================
# Module 5: Dual-Agent DeepVAG Trainer

# =========================================================================


class CEVAConfig:
    def __init__(
        self,
        epochs: int = 120,
        hidden_dim: int = 64,
        num_layers: int = 2,
        lr: float = 3e-3,
        lambda_utility: float = 0.15,
        lambda_prior: float = 1.0,
        tau_initial: float = 0.5,
        tau_final: float = 0.05,
        tau_gamma: float = 0.95,
        graph_threshold: Optional[float] = None,
    ) -> None:
        self.epochs = epochs
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lr = lr
        self.lambda_utility = float(lambda_utility)
        self.lambda_prior = float(lambda_prior)
        self.tau_initial = tau_initial
        self.tau_final = tau_final
        self.tau_gamma = tau_gamma
        self.graph_threshold = (
            GRAPH_THRESHOLD if graph_threshold is None else float(graph_threshold)
        )

        if self.lambda_utility < 0 or self.lambda_prior < 0:
            raise ValueError("lambda_utility and lambda_prior must be nonnegative")
        if self.tau_initial <= 0 or self.tau_final <= 0 or self.tau_gamma <= 0:
            raise ValueError("tau_initial, tau_final and tau_gamma must be positive")

        if not 0.0 <= self.graph_threshold <= 1.0:
            raise ValueError(f"graph_threshold must lie in [0, 1], got {self.graph_threshold}")


class DeepCEVATrainer:
    """Train fitness and precision agents with separate optimizers and a shared graph."""

    def __init__(
        self,
        env: ProcessMiningEnv,
        config: CEVAConfig,
        device: Union[torch.device, str] = "cpu",
    ) -> None:
        self.env = env
        self.config = config
        self.device = torch.device(device)

        if not np.isclose(
            env.graph_threshold,
            config.graph_threshold,
        ):
            raise ValueError(
                "Environment and trainer thresholds must match, "
                f" got {env.graph_threshold} and {config.graph_threshold}"
            )

        n = env.num_event_types

        self.fitness_agent = BiddingNetwork(
            n,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
        ).to(self.device)

        self.precision_agent = BiddingNetwork(
            n,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
        ).to(self.device)

        self.precision_agent.load_state_dict(self.fitness_agent.state_dict())

        self.auction = DifferentiableVickreyAuction().to(self.device)

        self.scheduler = TemperatureScheduler(
            config.tau_initial,
            config.tau_final,
            config.tau_gamma,
        )

        self.optimizer_f = optim.AdamW(
            self.fitness_agent.parameters(),
            lr=config.lr,
            weight_decay=1e-5,
        )

        self.optimizer_p = optim.AdamW(
            self.precision_agent.parameters(),
            lr=config.lr,
            weight_decay=1e-5,
        )

        self.node_features = env.node_features(self.device)
        self.edge_static_features = env.edge_static_features(self.device)

        self.candidate_mask = torch.tensor(
            env.candidate_edge_mask,
            dtype=torch.float32,
            device=self.device,
        )

        prior_raw_f, prior_raw_p = env.compute_marginal_values(env.prior_adj_np)
        self.bid_reference_scale = env.get_bid_reference_scale(
            prior_raw_f,
            prior_raw_p,
            env.candidate_edge_mask,
        )
        self.prior_vf, self.prior_vp = env.compute_bid_targets(
            env.prior_adj_np,
            device=self.device,
            reference_scale=self.bid_reference_scale,
        )
        self.prior_vf = self.prior_vf.detach()
        self.prior_vp = self.prior_vp.detach()

        if USE_PRIOR_WARM_START:
            prior_base = env.prior_adj_tensor(self.device)
            conflict_t = torch.tensor(
                env.conflict_edge_mask,
                dtype=torch.float32,
                device=self.device,
            )
            jitter_np = (_DET_RNG.uniform(0.0, 1.0, size=(n, n)).astype(np.float32) - 0.5) * 0.04
            jitter = torch.tensor(jitter_np, dtype=torch.float32, device=self.device)
            self.current_adj = torch.clamp(
                (prior_base + jitter * conflict_t) * self.candidate_mask,
                0.0,
                1.0,
            )
        else:
            self.current_adj = (
                torch.rand((n, n), dtype=torch.float32, device=self.device)
                * 0.2
                * self.candidate_mask
            )

        self.raw_vf_buffer = np.maximum(prior_raw_f, 0.0).astype(np.float32).copy()

        self.raw_vp_buffer = np.maximum(prior_raw_p, 0.0).astype(np.float32).copy()

        self.observed_align_mask_np = np.zeros((n, n), dtype=np.float32)

        self.v_f_buffer: Optional[torch.Tensor] = None
        self.v_p_buffer: Optional[torch.Tensor] = None

        self.ema_alpha = 0.35
        self.adj_momentum = 0.75

        self.history: List[Dict[str, float]] = []

    def _sample_conflict_and_anchor_edges(self) -> List[Tuple[int, int]]:

        adj_np = self.current_adj.detach().cpu().numpy()
        cand_mask = self.env.candidate_edge_mask > 0
        conflict_mask = self.env.conflict_edge_mask > 0
        consensus_mask = self.env.consensus_edge_mask > 0

        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(cand_mask, False)
            np.fill_diagonal(conflict_mask, False)
            np.fill_diagonal(consensus_mask, False)

        uncertainty = 1.0 - np.abs(adj_np - self.config.graph_threshold)
        unobserved_bonus = (1.0 - self.observed_align_mask_np) * 0.5

        conflict_coords = np.argwhere(conflict_mask)
        selected: List[Tuple[int, int]] = []

        if len(conflict_coords) > 0:
            scores = np.array(
                [
                    uncertainty[u, v] + unobserved_bonus[u, v] + random.uniform(0, 0.15)
                    for u, v in conflict_coords
                ]
            )
            top_k = min(
                len(conflict_coords),
                max(1, int(SAMPLE_CONFLICT_EDGES_PER_EPOCH)),
            )
            chosen_idx = np.argsort(-scores)[:top_k]
            for idx in chosen_idx:
                u, v = conflict_coords[idx]
                selected.append((int(u), int(v)))

        consensus_coords = [(int(u), int(v)) for u, v in np.argwhere(consensus_mask)]
        if consensus_coords and SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH > 0:
            k_anchor = min(len(consensus_coords), int(SAMPLE_CONSENSUS_ANCHORS_PER_EPOCH))
            selected.extend(random.sample(consensus_coords, k_anchor))

        noise_mask = (self.env.noise_edge_mask > 0) & (self.env.transition_count_matrix > 0)
        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(noise_mask, False)
        noise_coords = [(int(u), int(v)) for u, v in np.argwhere(noise_mask)]
        if noise_coords and SAMPLE_NOISE_EDGES_PER_EPOCH > 0:
            k_noise = min(len(noise_coords), int(SAMPLE_NOISE_EDGES_PER_EPOCH))
            selected.extend(random.sample(noise_coords, k_noise))

        return selected

    def _update_alignment_value_buffers(
        self,
        sampled_edges: List[Tuple[int, int]],
    ) -> torch.Tensor:

        sampled_f, sampled_p, eval_mask = self.env.compute_sampled_alignment_marginals(
            self.current_adj,
            sampled_edges,
        )

        new_obs = eval_mask > 0
        first_time = new_obs & (self.observed_align_mask_np <= 0)
        repeat_obs = new_obs & (self.observed_align_mask_np > 0)

        self.raw_vf_buffer[first_time] = sampled_f[first_time]
        self.raw_vp_buffer[first_time] = sampled_p[first_time]

        self.raw_vf_buffer[repeat_obs] = (1.0 - self.ema_alpha) * self.raw_vf_buffer[
            repeat_obs
        ] + self.ema_alpha * sampled_f[repeat_obs]
        self.raw_vp_buffer[repeat_obs] = (1.0 - self.ema_alpha) * self.raw_vp_buffer[
            repeat_obs
        ] + self.ema_alpha * sampled_p[repeat_obs]

        self.observed_align_mask_np = np.maximum(self.observed_align_mask_np, eval_mask)

        obs_bool = self.observed_align_mask_np > 0
        scale_mask = obs_bool if np.count_nonzero(obs_bool) >= 4 else self.env.candidate_edge_mask
        align_ref_scale = self.env.get_bid_reference_scale(
            self.raw_vf_buffer,
            self.raw_vp_buffer,
            scale_mask,
        )
        scaled_f, scaled_p = self.env.scale_bid_values(
            self.raw_vf_buffer,
            self.raw_vp_buffer,
            self.env.candidate_edge_mask,
            reference_scale=align_ref_scale,
        )

        self.v_f_buffer = torch.tensor(scaled_f, dtype=torch.float32, device=self.device)
        self.v_p_buffer = torch.tensor(scaled_p, dtype=torch.float32, device=self.device)

        return torch.tensor(
            self.observed_align_mask_np,
            dtype=torch.float32,
            device=self.device,
        )

    def compute_decoupled_losses(
        self,
        bid_f: torch.Tensor,
        bid_p: torch.Tensor,
        value_f: torch.Tensor,
        value_p: torch.Tensor,
        observed_mask: torch.Tensor,
        tau: float,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:

        mask = self.candidate_mask.clone()
        if not ALLOW_SELF_LOOPS:
            mask = mask * (1.0 - torch.eye(bid_f.size(0), device=bid_f.device))

        obs_mask = (observed_mask > 0).to(bid_f.dtype) * mask
        unobs_mask = (1.0 - (observed_mask > 0).to(bid_f.dtype)) * mask
        obs_normalizer = obs_mask.sum().clamp_min(1.0)
        unobs_normalizer = unobs_mask.sum().clamp_min(1.0)
        cand_normalizer = mask.sum().clamp_min(1.0)

        value_f = value_f.detach()
        value_p = value_p.detach()

        mc_samples = 4
        noise_scale = 0.15
        x_f_accum = torch.zeros_like(bid_f)
        x_p_accum = torch.zeros_like(bid_p)
        bid_p_detached = bid_p.detach()
        bid_f_detached = bid_f.detach()

        for _ in range(mc_samples):
            shared_noise_f = self.auction.sample_gumbel(bid_f.shape, bid_f.device) * noise_scale
            shared_noise_p = self.auction.sample_gumbel(bid_p.shape, bid_p.device) * noise_scale
            x_f_accum = x_f_accum + self.auction(
                bid_f,
                bid_p_detached,
                tau=tau,
                candidate_mask=mask,
                noise_f=shared_noise_f,
                noise_p=shared_noise_p,
                training=True,
            )
            x_p_accum = x_p_accum + self.auction(
                bid_f_detached,
                bid_p,
                tau=tau,
                candidate_mask=mask,
                noise_f=shared_noise_f,
                noise_p=shared_noise_p,
                training=True,
            )

        x_f = x_f_accum / float(mc_samples)
        x_p = x_p_accum / float(mc_samples)

        var_cov = float(self.env.train_variant_count) / max(float(len(self.env.unique_traces)), 1.0)
        if var_cov < 0.05:
            obs_vf = torch.maximum(self.prior_vf, value_f)
            obs_vp = 0.85 * self.prior_vp + 0.15 * value_p
        else:
            obs_vf = 0.25 * self.prior_vf + 0.75 * value_f
            obs_vp = 0.25 * self.prior_vp + 0.75 * value_p
        target_vf = (obs_mask * obs_vf + unobs_mask * self.prior_vf).detach()

        target_vp = (obs_mask * obs_vp + unobs_mask * self.prior_vp).detach()

        prior_loss_f = (((bid_f - target_vf) ** 2) * mask).sum() / cand_normalizer
        prior_loss_p = (((bid_p - target_vp) ** 2) * mask).sum() / cand_normalizer

        utility_f = x_f * (target_vf - bid_p_detached) * obs_mask
        loss_f = (
            self.config.lambda_prior * prior_loss_f
            - self.config.lambda_utility * utility_f.sum() / obs_normalizer
        )

        utility_p = (1.0 - x_p) * (target_vp - bid_f_detached) * obs_mask

        loss_p = (
            self.config.lambda_prior * prior_loss_p
            - self.config.lambda_utility * utility_p.sum() / obs_normalizer
        )

        mean_utility_f = utility_f.sum() / obs_normalizer
        mean_utility_p = utility_p.sum() / obs_normalizer

        return loss_f, loss_p, mean_utility_f, mean_utility_p

    def train(self) -> np.ndarray:
        """Return the pruned graph at stability or the round limit."""
        monitor = TopologyStop(self, _as_hard_graph)
        self.fitness_agent.train()
        self.precision_agent.train()

        consensus_mask_t = torch.tensor(
            self.env.consensus_edge_mask,
            dtype=torch.float32,
            device=self.device,
        )
        prior_adj_t = self.env.prior_adj_tensor(self.device)

        for epoch in range(1, self.config.epochs + 1):
            tau = self.scheduler.tau

            sampled_edges = self._sample_conflict_and_anchor_edges()
            observed_mask_t = self._update_alignment_value_buffers(sampled_edges)

            bid_f = self.fitness_agent(
                self.current_adj,
                self.node_features,
                self.candidate_mask,
                self.edge_static_features,
            )

            bid_p = self.precision_agent(
                self.current_adj,
                self.node_features,
                self.candidate_mask,
                self.edge_static_features,
            )

            loss_f, loss_p, _, _ = self.compute_decoupled_losses(
                bid_f,
                bid_p,
                self.v_f_buffer,
                self.v_p_buffer,
                observed_mask_t,
                tau,
            )

            self.optimizer_f.zero_grad(set_to_none=True)
            loss_f.backward()
            torch.nn.utils.clip_grad_norm_(self.fitness_agent.parameters(), 0.5)
            self.optimizer_f.step()

            self.optimizer_p.zero_grad(set_to_none=True)
            loss_p.backward()
            torch.nn.utils.clip_grad_norm_(self.precision_agent.parameters(), 0.5)
            self.optimizer_p.step()

            with torch.no_grad():
                updated_bid_f = self.fitness_agent(
                    self.current_adj,
                    self.node_features,
                    self.candidate_mask,
                    self.edge_static_features,
                )

                updated_bid_p = self.precision_agent(
                    self.current_adj,
                    self.node_features,
                    self.candidate_mask,
                    self.edge_static_features,
                )

                x_actual = self.auction(
                    updated_bid_f,
                    updated_bid_p,
                    tau=tau,
                    candidate_mask=self.candidate_mask,
                    training=False,
                )

                x_blended = _blend_prior_probabilities(
                    x_actual,
                    prior_adj_t,
                    consensus_mask_t,
                )

                previous_weights = self.current_adj
                self.current_adj = (
                    self.adj_momentum * self.current_adj + (1.0 - self.adj_momentum) * x_blended
                ) * self.candidate_mask

            raw_hard_graph = _as_hard_graph(
                self.current_adj.detach().cpu().numpy(),
                self.config.graph_threshold,
            )
            raw_hard_graph *= self.env.candidate_edge_mask
            current_graph = self.env.prune_unreachable_dfg_edges(raw_hard_graph)

            fitness, precision = self.env.evaluate_training_proxy(current_graph)
            curr_gei = gei_score(fitness, precision)
            curr_f1 = f1_score(fitness, precision)

            state = monitor.check(previous_weights, x_blended, current_graph)

            self.history.append(
                {
                    "epoch": float(epoch),
                    "fitness": fitness,
                    "precision": precision,
                    "gei": curr_gei,
                    "f1": curr_f1,
                }
            )

            self.scheduler.step()

            if epoch == 1 or epoch % max(1, self.config.epochs // 10) == 0:
                print(
                    f"[DeepVAG] epoch={epoch:04d} "
                    f"Fitness={fitness:.4f} "
                    f"Precision={precision:.4f} "
                    f"GEI={curr_gei:.4f} "
                    f"F1={curr_f1:.4f} "
                    f"tau={tau:.4f}"
                )

            self.history[-1].update(state)
            if state["streak"] >= PATIENCE or epoch == self.config.epochs:
                print(
                    f"Stop at round {epoch}, D={state['residual']:.6f}, streak={state['streak']}",
                    flush=True,
                )
                return current_graph.astype(np.float32)
        raise ValueError("At least one training round is required")

    def final_graph(self) -> np.ndarray:
        """Discretize the current weights without re-bidding or candidate selection."""
        hard = _as_hard_graph(self.current_adj.detach().cpu().numpy(), self.config.graph_threshold)
        return self.env.prune_unreachable_dfg_edges(hard * self.env.candidate_edge_mask).astype(
            np.float32
        )


@dataclass
class DiscoveredModel:
    """Petri net, markings, graph and timing for a discovery result."""

    method_name: str
    net: Any
    initial_marking: Any
    final_marking: Any
    discovery_time_sec: float
    graph: Optional[np.ndarray] = None
    discovery_error: str = ""


def _require_pm4py() -> None:

    if pm4py is None or dfg_converter is None:
        raise ImportError("requires PM4Py. Run: pip install pm4py")


def _pm4py_function(
    namespace: str,
    name: str,
) -> Callable:

    _require_pm4py()

    module = getattr(pm4py, namespace, None)
    function = getattr(module, name, None) if module is not None else None
    function = function or getattr(pm4py, name, None)

    if function is None:
        raise AttributeError(f"Missing PM4Py API: {namespace}.{name}")

    return function


def _start_end_activities(
    env: ProcessMiningEnv,
    hard_graph: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, int], Dict[str, int]]:

    raw_starts = Counter(env.id_to_activity[trace[0]] for trace in env.event_log if trace)
    raw_ends = Counter(env.id_to_activity[trace[-1]] for trace in env.event_log if trace)

    if hard_graph is None or np.count_nonzero(hard_graph) == 0:
        return dict(sorted(raw_starts.items())), dict(sorted(raw_ends.items()))

    active_nodes = {
        int(i) for i in np.where((hard_graph.sum(axis=0) + hard_graph.sum(axis=1)) > 0)[0].tolist()
    }
    valid_start_ids = {
        i for i in env.start_activity_ids if i in active_nodes and hard_graph[i].sum() > 0
    } or (set(env.start_activity_ids) & active_nodes)
    valid_end_ids = {
        i for i in env.end_activity_ids if i in active_nodes and hard_graph[:, i].sum() > 0
    } or (set(env.end_activity_ids) & active_nodes)

    starts = {
        env.id_to_activity[i]: raw_starts.get(env.id_to_activity[i], 1)
        for i in sorted(valid_start_ids)
    }
    ends = {
        env.id_to_activity[i]: raw_ends.get(env.id_to_activity[i], 1) for i in sorted(valid_end_ids)
    }
    if not starts:
        starts = dict(sorted(raw_starts.items()))
    if not ends:
        ends = dict(sorted(raw_ends.items()))
    return starts, ends


def _graph_to_model(
    graph: np.ndarray,
    env: ProcessMiningEnv,
    method_name: str,
    discovery_time_sec: float,
) -> DiscoveredModel:

    hard_graph = _as_hard_graph(
        graph,
        threshold=env.graph_threshold,
    )

    if (
        np.count_nonzero(hard_graph) == 0
        or not env._has_start_end_path(hard_graph)
        or pm4py is None
        or dfg_converter is None
    ):
        return DiscoveredModel(
            method_name=method_name,
            net=None,
            initial_marking=None,
            final_marking=None,
            discovery_time_sec=discovery_time_sec,
            graph=hard_graph,
        )

    coords = sorted(
        [(int(i), int(j)) for i, j in np.argwhere(hard_graph > 0)],
        key=lambda item: (env.id_to_activity[item[0]], env.id_to_activity[item[1]]),
    )
    dfg = {
        (
            env.id_to_activity[i],
            env.id_to_activity[j],
        ): 1
        for i, j in coords
    }

    starts, ends = _start_end_activities(env, hard_graph)

    net, initial_marking, final_marking = dfg_converter.apply(
        dfg,
        parameters={
            "start_activities": starts,
            "end_activities": ends,
        },
    )

    return DiscoveredModel(
        method_name=method_name,
        net=net,
        initial_marking=initial_marking,
        final_marking=final_marking,
        discovery_time_sec=discovery_time_sec,
        graph=hard_graph,
    )


def _failed_model(
    method_name: str,
    elapsed: float,
    exc: Exception,
) -> DiscoveredModel:

    message = f"{type(exc).__name__}: {exc}"

    return DiscoveredModel(
        method_name=method_name,
        net=None,
        initial_marking=None,
        final_marking=None,
        discovery_time_sec=elapsed,
        discovery_error=message,
    )


def _safe_metric(
    label: str,
    operation: Callable[[], float],
    errors: List[str],
) -> float:

    try:
        return float(operation())
    except Exception as exc:
        errors.append(f"{label}: {type(exc).__name__}: {exc}")
        return float("nan")


def _check_soundness(
    model: DiscoveredModel,
    env: ProcessMiningEnv,
) -> bool:

    if model.graph is not None and not env._has_start_end_path(model.graph):
        return False
    if model.net is not None and pm4py is not None:
        try:
            function = _pm4py_function("analysis", "check_soundness")
            result = function(
                model.net,
                model.initial_marking,
                model.final_marking,
            )
            if isinstance(result, tuple):
                return bool(result[0])
            return bool(result)
        except Exception:
            pass

    if model.graph is not None:
        if not env._has_start_end_path(model.graph):
            return False
        wnet = build_workflow_net_from_dfg(
            model.graph,
            env.num_event_types,
            env.start_activity_ids,
            env.end_activity_ids,
            env.singleton_activity_ids,
        )
        aligner = REACHAligner(wnet, env.num_event_types)
        reachable_markings = set(aligner.alive_activities)
        if wnet.initial_marking not in aligner.min_model_cost_to_end:
            return False
        if not reachable_markings.issubset(set(aligner.min_model_cost_to_end)):
            return False
        reachable_transitions = {
            transition for enabled in aligner.p_enabled.values() for transition in enabled
        }
        return reachable_transitions.issuperset(set(range(wnet.num_transitions)))
    return False


def discover_graph_model(
    method_name: str,
    env: ProcessMiningEnv,
    discover_graph: Callable[[], np.ndarray],
) -> DiscoveredModel:

    start = time.perf_counter()

    try:
        graph = discover_graph()

        model = _graph_to_model(
            graph,
            env,
            method_name,
            discovery_time_sec=0.0,
        )

        model.discovery_time_sec = time.perf_counter() - start

        return model

    except Exception as exc:
        return _failed_model(
            method_name,
            time.perf_counter() - start,
            exc,
        )


def workflow_net_from_native(model, env):

    net = model.net
    places = sorted(net.places, key=lambda p: str(p.name))
    transitions = sorted(net.transitions, key=lambda t: (str(t.name), str(t.label)))
    ids = {p: i for i, p in enumerate(places)}
    labels = dict(env.activity_to_id)

    extras = sorted({str(t.label) for t in transitions if t.label is not None} - set(labels))
    for label in extras:
        labels[label] = len(labels)
    inputs, outputs, activity_labels = [], [], []
    outgoing = [[] for _ in places]
    act_to_trans = {}
    for i, transition in enumerate(transitions):
        ins, outs = [], []
        for arc in transition.in_arcs | transition.out_arcs:
            if getattr(arc, "properties", {}).get("arctype") not in (None, "normal"):
                raise ValueError("REACH requires ordinary P/T nets without inhibitor or reset arcs")
            weight = int(arc.weight)
            if weight <= 0 or weight != arc.weight:
                raise ValueError("Arc weights must be positive integers")
            if arc.target is transition:
                ins.extend([ids[arc.source]] * weight)
            else:
                outs.extend([ids[arc.target]] * weight)
        inputs.append(tuple(sorted(ins)))
        outputs.append(tuple(sorted(outs)))
        for p in set(ins):
            outgoing[p].append(i)
        label = -1 if transition.label is None else labels[str(transition.label)]
        activity_labels.append(label)
        if label >= 0:
            act_to_trans.setdefault(label, []).append(i)

    def marking_tuple(marking):
        values = []
        for p, tokens in marking.items():
            count = int(tokens)
            if count < 0 or count != tokens:
                raise ValueError("Marking token counts must be nonnegative integers")
            values.extend([ids[p]] * count)
        return tuple(sorted(values))

    return WorkflowPetriNet(
        num_places=len(places),
        num_transitions=len(transitions),
        initial_marking=marking_tuple(model.initial_marking),
        final_marking=marking_tuple(model.final_marking),
        final_places={ids[p] for p, count in model.final_marking.items() if count > 0},
        trans_inputs=inputs,
        trans_outputs=outputs,
        trans_labels=activity_labels,
        place_out_transitions=[tuple(x) for x in outgoing],
        activity_to_transitions={k: tuple(v) for k, v in act_to_trans.items()},
    )


FINAL_METRICS = ["fitness", "precision", "gei", "f1", "total_time_sec", "sound"]


def evaluate_model_final(model: DiscoveredModel, env: ProcessMiningEnv) -> Dict[str, Any]:
    """Evaluate a model on the full log."""
    print(f"  [{model.method_name}] Final evaluation with env.evaluate_optimal_replay", flush=True)
    errors = [model.discovery_error] if model.discovery_error else []
    row = dict.fromkeys(FINAL_METRICS, np.nan)
    row.update(sound=False, total_time_sec=model.discovery_time_sec)
    if model.net is None and model.graph is None:
        row["evaluation_error"] = " | ".join(errors)
        return row
    started = time.perf_counter()
    try:
        row["fitness"], row["precision"] = env.evaluate_optimal_replay(model)
    except Exception as exc:
        errors.append(f"reach_alignment: {type(exc).__name__}: {exc}")

    sound = _safe_metric("soundness", lambda: float(_check_soundness(model, env)), errors)
    row["sound"] = bool(sound) if np.isfinite(sound) else False
    if np.isfinite(row["fitness"]) and np.isfinite(row["precision"]):
        row["gei"] = gei_score(row["fitness"], row["precision"], beta=GEI_BETA)
        row["f1"] = f1_score(row["fitness"], row["precision"])
    row["total_time_sec"] += time.perf_counter() - started
    row["evaluation_error"] = " | ".join(errors)
    return row


class AlphaMinerBaseline:
    def fit(
        self,
        env: ProcessMiningEnv,
    ) -> DiscoveredModel:
        start = time.perf_counter()

        try:
            function = _pm4py_function(
                "discovery",
                "discover_petri_net_alpha",
            )

            net, initial_marking, final_marking = function(env._get_pm4py_log())

            return DiscoveredModel(
                method_name="Alpha Miner",
                net=net,
                initial_marking=initial_marking,
                final_marking=final_marking,
                discovery_time_sec=(time.perf_counter() - start),
            )

        except Exception as exc:
            return _failed_model(
                "Alpha Miner",
                time.perf_counter() - start,
                exc,
            )


class HeuristicsMinerBaseline:
    def __init__(
        self,
        dependency_threshold: float = 0.5,
        and_threshold: float = 0.65,
        loop_two_threshold: float = 0.5,
    ) -> None:
        self.dependency_threshold = dependency_threshold
        self.and_threshold = and_threshold
        self.loop_two_threshold = loop_two_threshold

    def fit(
        self,
        env: ProcessMiningEnv,
    ) -> DiscoveredModel:
        start = time.perf_counter()

        try:
            function = _pm4py_function(
                "discovery",
                "discover_petri_net_heuristics",
            )

            net, initial_marking, final_marking = function(
                env._get_pm4py_log(),
                dependency_threshold=(self.dependency_threshold),
                and_threshold=(self.and_threshold),
                loop_two_threshold=(self.loop_two_threshold),
            )

            return DiscoveredModel(
                method_name="Heuristics Miner",
                net=net,
                initial_marking=initial_marking,
                final_marking=final_marking,
                discovery_time_sec=(time.perf_counter() - start),
            )

        except Exception as exc:
            return _failed_model(
                "Heuristics Miner",
                time.perf_counter() - start,
                exc,
            )


class InductiveMinerBaseline:
    def __init__(
        self,
        noise_threshold: float = 0.2,
    ) -> None:
        self.noise_threshold = noise_threshold

    def fit(
        self,
        env: ProcessMiningEnv,
    ) -> DiscoveredModel:
        start = time.perf_counter()

        try:
            function = _pm4py_function(
                "discovery",
                "discover_petri_net_inductive",
            )

            net, initial_marking, final_marking = function(
                env._get_pm4py_log(),
                noise_threshold=(self.noise_threshold),
            )

            return DiscoveredModel(
                method_name="Inductive Miner",
                net=net,
                initial_marking=initial_marking,
                final_marking=final_marking,
                discovery_time_sec=(time.perf_counter() - start),
            )

        except Exception as exc:
            return _failed_model(
                "Inductive Miner",
                time.perf_counter() - start,
                exc,
            )


class IMoptBaseline:
    """Refine imprecise process subtrees with local rediscovery and F1 selection."""

    def __init__(
        self,
        initial_threshold: float = 0.2,
        opt_thresholds: Tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6),
    ) -> None:
        self.initial_threshold = float(initial_threshold)
        self.opt_thresholds = tuple(float(t) for t in opt_thresholds)

    @staticmethod
    def _has_tau_child(node: ProcessTree) -> bool:

        return any(child.operator is None and child.label is None for child in node.children)

    @classmethod
    def _is_imprecise_structure(cls, node: ProcessTree) -> bool:

        if node.operator != Operator.PARALLEL:
            return False
        for child in node.children:
            if child.operator in (Operator.XOR, Operator.LOOP) and cls._has_tau_child(child):
                return True
        return False

    @classmethod
    def _find_imprecise_paths(
        cls,
        root: ProcessTree,
    ) -> List[Tuple[int, ...]]:

        paths: List[Tuple[int, ...]] = []

        def dfs(node: ProcessTree, current_path: Tuple[int, ...]) -> None:
            if cls._is_imprecise_structure(node):
                paths.append(current_path)

                return
            for idx, child in enumerate(node.children):
                dfs(child, current_path + (idx,))

        dfs(root, ())
        return paths

    @staticmethod
    def _collect_leaf_activities(node: ProcessTree) -> Set[str]:

        activities: Set[str] = set()
        if node.operator is None:
            if node.label is not None:
                activities.add(str(node.label))
            return activities
        for child in node.children:
            activities.update(IMoptBaseline._collect_leaf_activities(child))
        return activities

    @staticmethod
    def _extract_sub_dataframe(
        df_log: pd.DataFrame,
        activities: Set[str],
    ) -> pd.DataFrame:

        sub_df = df_log[df_log["concept:name"].isin(activities)].copy()
        return sub_df

    @staticmethod
    def _replace_at_path(
        root: ProcessTree,
        path: Tuple[int, ...],
        new_subtree: ProcessTree,
    ) -> ProcessTree:

        new_root = copy.deepcopy(root)
        new_sub = copy.deepcopy(new_subtree)
        if not path:
            new_sub.parent = None
            return new_sub
        curr = new_root
        for idx in path[:-1]:
            curr = curr.children[idx]
        last_idx = path[-1]
        new_sub.parent = curr
        curr.children[last_idx] = new_sub
        return new_root

    def fit(self, env: ProcessMiningEnv) -> DiscoveredModel:
        start = time.perf_counter()
        try:
            discover_tree = _pm4py_function("discovery", "discover_process_tree_inductive")
            convert_to_petri = _pm4py_function("convert", "convert_to_petri_net")
            df_log = env._get_pm4py_log()

            initial_tree = discover_tree(df_log, noise_threshold=self.initial_threshold)
            imprecise_paths = self._find_imprecise_paths(initial_tree)

            if not imprecise_paths:
                net, im, fm = convert_to_petri(initial_tree)
                return DiscoveredModel(
                    method_name="IMopt",
                    net=net,
                    initial_marking=im,
                    final_marking=fm,
                    discovery_time_sec=time.perf_counter() - start,
                )

            candidate_subtrees_per_path: List[List[ProcessTree]] = []
            for path in imprecise_paths:
                curr = initial_tree
                for idx in path:
                    curr = curr.children[idx]
                sub_acts = self._collect_leaf_activities(curr)
                sub_df = self._extract_sub_dataframe(df_log, sub_acts)

                unique_subtrees: Dict[str, ProcessTree] = {}
                if not sub_df.empty:
                    for t in self.opt_thresholds:
                        opt_sub = discover_tree(sub_df, noise_threshold=t)
                        unique_subtrees[repr(opt_sub)] = opt_sub
                if not unique_subtrees:
                    unique_subtrees[repr(curr)] = copy.deepcopy(curr)
                candidate_subtrees_per_path.append(list(unique_subtrees.values()))

            unique_candidates: Dict[str, ProcessTree] = {repr(initial_tree): initial_tree}
            for combo in itertools.product(*candidate_subtrees_per_path):
                modified_tree = copy.deepcopy(initial_tree)
                for path, sub_tree in zip(imprecise_paths, combo):
                    modified_tree = self._replace_at_path(modified_tree, path, sub_tree)
                unique_candidates[repr(modified_tree)] = modified_tree
            candidate_trees: List[ProcessTree] = list(unique_candidates.values())

            best_model: Optional[DiscoveredModel] = None
            best_f1 = -1.0

            for cand_tree in candidate_trees:
                net, im, fm = convert_to_petri(cand_tree)
                cand_model = DiscoveredModel(
                    method_name="IMopt",
                    net=net,
                    initial_marking=im,
                    final_marking=fm,
                    discovery_time_sec=0.0,
                )
                fit_val, prec_val = env.evaluate_optimal_replay(cand_model)
                cand_f1 = f1_score(fit_val, prec_val)
                if cand_f1 > best_f1:
                    best_f1 = cand_f1
                    best_model = cand_model

            assert best_model is not None
            best_model.discovery_time_sec = time.perf_counter() - start
            return best_model

        except Exception as exc:
            return _failed_model("IMopt", time.perf_counter() - start, exc)


class SplitMinerBaseline:
    def fit(self, env: ProcessMiningEnv) -> DiscoveredModel:
        start = time.perf_counter()
        try:
            try:
                discover_bpmn = _pm4py_function("discovery", "discover_bpmn_split_miner")
            except (AttributeError, ImportError) as exc:
                raise RuntimeError(
                    "Split Miner  requires PM4Py with discover_bpmn_split_miner."
                    'Tested version: python -m pip install "pm4py==2.7.23"'
                ) from exc

            bpmn = discover_bpmn(
                env._get_pm4py_log(),
                epsilon=0.1,
                eta=0.4,
                variant="classic",
            )
            convert_to_petri = _pm4py_function("convert", "convert_to_petri_net")
            net, initial_marking, final_marking = convert_to_petri(bpmn)
            return DiscoveredModel(
                method_name="Split Miner",
                net=net,
                initial_marking=initial_marking,
                final_marking=final_marking,
                discovery_time_sec=time.perf_counter() - start,
            )
        except Exception as exc:
            return _failed_model("Split Miner", time.perf_counter() - start, exc)


class ILPMinerBaseline:
    def __init__(self, alpha=ILP_ALPHA):
        self.alpha = float(alpha)

    def fit(self, env):
        start = time.perf_counter()
        try:
            function = _pm4py_function("discovery", "discover_petri_net_ilp")
            net, im, fm = function(env._get_pm4py_log(), alpha=self.alpha)
            return DiscoveredModel("ILP Miner", net, im, fm, time.perf_counter() - start)
        except Exception as exc:
            return _failed_model("ILP Miner", time.perf_counter() - start, exc)


class InductiveDFGBaseline:
    def fit(self, env):
        start = time.perf_counter()
        try:
            from pm4py.algo.discovery.inductive import algorithm
            from pm4py.objects.conversion.process_tree import converter

            tree = algorithm.apply(env._get_pm4py_log(), variant=algorithm.Variants.IMd)
            net, im, fm = converter.apply(tree)
            return DiscoveredModel(
                "Inductive Miner (IMd)", net, im, fm, time.perf_counter() - start
            )
        except Exception as exc:
            return _failed_model("Inductive Miner (IMd)", time.perf_counter() - start, exc)


class FrequencyDFGBaseline:
    def fit(
        self,
        env: ProcessMiningEnv,
    ) -> np.ndarray:
        graph = (env.transition_count_matrix > 0).astype(np.float32)

        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(
                graph,
                0.0,
            )

        return graph


def _stream_process(
    command, child_env, cwd=None, log_stream=None, label="worker", heartbeat=15, timeout_sec=None
):

    from collections import deque

    tail = deque(maxlen=100)
    errors = []
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=(os.name != "nt" and log_stream is not None),
    )

    start = time.perf_counter()

    def forward():
        try:
            for line in process.stdout:
                tail.append(line)
                print(line, end="", flush=True)
                if log_stream is not None:
                    log_stream.write(line)
                    log_stream.flush()
        except Exception as exc:
            errors.append(exc)

    reader = threading.Thread(target=forward, daemon=True)
    reader.start()
    try:
        while process.poll() is None:
            remaining = None if timeout_sec is None else timeout_sec - (time.perf_counter() - start)
            if remaining is not None and remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout_sec)
            try:
                process.wait(timeout=heartbeat if remaining is None else min(heartbeat, remaining))
            except subprocess.TimeoutExpired:
                message = f"[{label}] running for {time.perf_counter() - start:.0f}s"
                print(message, flush=True)
                if log_stream is not None:
                    log_stream.write(message + "\n")
                    log_stream.flush()
        reader.join()
        if errors:
            raise RuntimeError(f"Log forwarding failed: {errors[0]}")
    except BaseException:
        if process.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif log_stream is not None:
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            process.wait()
        reader.join()
        raise
    finally:
        process.stdout.close()
    process.output_tail = "".join(tail)
    return process


@dataclass(frozen=True)
class _GMCausalMatrix:
    inputs: tuple
    outputs: tuple


class GeneticMinerBaseline:
    def __init__(
        self,
        population_size=GENETIC_POPULATION_SIZE,
        max_generations=GENETIC_MAX_GENERATIONS,
        patience=GENETIC_PATIENCE,
        crossover_rate=GENETIC_CROSSOVER_RATE,
        mutation_rate=GENETIC_MUTATION_RATE,
        elitism_rate=GENETIC_ELITISM_RATE,
        seed=42,
    ):
        self.population_size, self.max_generations = int(population_size), int(max_generations)
        self.patience = int(patience)
        self.crossover_rate, self.mutation_rate = float(crossover_rate), float(mutation_rate)
        self.elitism_rate = float(elitism_rate)
        if self.population_size < 4 or self.max_generations < 1 or self.patience < 1:
            raise ValueError("Genetic Miner needs population >= 4, generations and patience >= 1")
        if not all(
            0 <= v <= 1 for v in (self.crossover_rate, self.mutation_rate, self.elitism_rate)
        ):
            raise ValueError("Genetic probabilities must lie in [0,1]")
        self.rng = random.Random(seed)
        self.cache = {}
        self.history = []
        self.failures = []

    @staticmethod
    def _normal(groups):
        return tuple(sorted({tuple(sorted(set(group))) for group in groups if group}))

    def _group(self, neighbors, mode=None):
        neighbors = sorted(neighbors)
        if not neighbors:
            return ()
        mode = self.rng.randrange(3) if mode is None else mode
        if mode == 0:
            return (tuple(neighbors),)  # XOR
        if mode == 1:
            return tuple((v,) for v in neighbors)  # AND
        count = self.rng.randint(1, len(neighbors))
        groups = [set() for _ in range(count)]
        for v in neighbors:
            groups[self.rng.randrange(count)].add(v)
        return self._normal(groups)

    def _repair(self, ins, outs):

        n = len(ins)
        allowed = lambda a, b: (
            b != self.start_node and a != self.end_node and (a != b or self.allow_self_loops)
        )
        ins = [[set(g) for g in groups] for groups in ins]
        outs = [[set(g) for g in groups] for groups in outs]
        for b in range(n):
            ins[b] = [set(a for a in g if allowed(a, b)) for g in ins[b]]
        for a in range(n):
            outs[a] = [set(b for b in g if allowed(a, b)) for g in outs[a]]
        edges = {(a, b) for a in range(n) for g in outs[a] for b in g}
        edges |= {(a, b) for b in range(n) for g in ins[b] for a in g}
        for a, b in sorted(edges):
            if not any(b in g for g in outs[a]):
                if outs[a]:
                    outs[a][0].add(b)
                else:
                    outs[a].append({b})
            if not any(a in g for g in ins[b]):
                if ins[b]:
                    ins[b][0].add(a)
                else:
                    ins[b].append({a})
        return _GMCausalMatrix(
            tuple(self._normal(g) for g in ins), tuple(self._normal(g) for g in outs)
        )

    def _initial(self, deterministic=False):
        n = len(self.labels)
        edges = set()
        for a in range(n):
            for b in range(n):
                if (
                    a == self.end_node
                    or b == self.start_node
                    or (a == b and not self.allow_self_loops)
                ):
                    continue
                forward, backward = self.counts[a, b], self.counts[b, a]
                dependency = (
                    forward / (forward + 1)
                    if a == b
                    else (forward - backward) / (forward + backward + 1)
                )
                probability = max(0.02, min(0.98, dependency))
                if (deterministic and forward > 0) or (
                    not deterministic and self.rng.random() < probability
                ):
                    edges.add((a, b))

        edges |= self.boundary_edges
        ins = [
            self._group({a for a, b in edges if b == node}, 0 if deterministic else None)
            for node in range(n)
        ]
        outs = [
            self._group({b for a, b in edges if a == node}, 0 if deterministic else None)
            for node in range(n)
        ]
        return self._repair(ins, outs)

    def _edit(self, matrix, node, side, groups):
        ins = [[set(g) for g in gs] for gs in matrix.inputs]
        outs = [[set(g) for g in gs] for gs in matrix.outputs]
        target, reverse = (ins, outs) if side == 0 else (outs, ins)
        previous = {v for g in target[node] for v in g}
        current = {v for g in groups for v in g}
        target[node] = [set(g) for g in groups]

        for other in previous - current:
            reverse[other] = [g - {node} for g in reverse[other]]
        return self._repair(ins, outs)

    def _mutate(self, matrix):
        n = len(self.labels)
        for node in range(n):
            for side in (0, 1):
                if self.rng.random() >= self.mutation_rate:
                    continue
                if (side == 0 and node == self.start_node) or (side == 1 and node == self.end_node):
                    continue
                groups = [set(g) for g in (matrix.inputs if side == 0 else matrix.outputs)[node]]
                action = self.rng.randrange(3)
                if action == 0 or not groups:
                    allowed = [
                        v
                        for v in range(n)
                        if (v != self.end_node if side == 0 else v != self.start_node)
                        and (v != node or self.allow_self_loops)
                    ]
                    if not allowed:
                        continue
                    v = self.rng.choice(allowed)
                    if groups:
                        self.rng.choice(groups).add(v)
                    else:
                        groups = [{v}]
                elif action == 1:
                    group = self.rng.choice(groups)
                    group.remove(self.rng.choice(sorted(group)))
                else:
                    groups = self._group({v for g in groups for v in g})
                matrix = self._edit(matrix, node, side, groups)
        return matrix

    def _crossover(self, left, right):
        if self.rng.random() >= self.crossover_rate:
            return left, right
        node = self.rng.randrange(len(self.labels))
        for side in (0, 1):
            a = list((left.inputs if side == 0 else left.outputs)[node])
            b = list((right.inputs if side == 0 else right.outputs)[node])
            i, j = self.rng.randrange(len(a) + 1), self.rng.randrange(len(b) + 1)
            left = self._edit(left, node, side, a[:i] + b[j:])
            right = self._edit(right, node, side, b[:j] + a[i:])
        return left, right

    def _to_model(self, matrix):
        from pm4py.objects.petri_net.obj import Marking, PetriNet
        from pm4py.objects.petri_net.utils.petri_utils import add_arc_from_to

        net = PetriNet("genetic_causal_matrix")
        source, sink = PetriNet.Place("source"), PetriNet.Place("sink")
        net.places.update((source, sink))
        ins, outs, transitions = {}, {}, {}
        for a, label in enumerate(self.labels):
            t = PetriNet.Transition(f"activity_{a}", label)
            net.transitions.add(t)
            transitions[a] = t
            for index, group in enumerate(matrix.inputs[a]):
                p = PetriNet.Place(f"in_{a}_{index}")
                net.places.add(p)
                ins[a, index] = p
                add_arc_from_to(p, t, net)
            for index, group in enumerate(matrix.outputs[a]):
                p = PetriNet.Place(f"out_{a}_{index}")
                net.places.add(p)
                outs[a, index] = p
                add_arc_from_to(t, p, net)

            if not matrix.inputs[a]:
                add_arc_from_to(source, t, net)
            if not matrix.outputs[a]:
                add_arc_from_to(t, sink, net)
        edges = sorted(
            {(a, b) for a, groups in enumerate(matrix.outputs) for group in groups for b in group}
        )
        for a, b in edges:
            t = PetriNet.Transition(f"route_{a}_{b}", None)
            net.transitions.add(t)
            for index, group in enumerate(matrix.outputs[a]):
                if b in group:
                    add_arc_from_to(outs[a, index], t, net)
            for index, group in enumerate(matrix.inputs[b]):
                if a in group:
                    add_arc_from_to(t, ins[b, index], net)
        return DiscoveredModel(
            "Genetic Miner (Python)", net, Marking({source: 1}), Marking({sink: 1}), 0.0
        )

    def _score(self, matrix):
        if matrix in self.cache:
            return self.cache[matrix]
        from pm4py.algo.evaluation.replay_fitness import algorithm

        try:
            model = self._to_model(matrix)
            result = algorithm.apply(
                self.log,
                model.net,
                model.initial_marking,
                model.final_marking,
                variant=algorithm.Variants.TOKEN_BASED,
                parameters={"show_progress_bar": False},
            )
            score = float(result["log_fitness"])
            if not np.isfinite(score):
                raise ValueError("Nonfinite genetic replay score")
        except Exception as exc:
            self.failures.append(repr(exc))
            score = float("-inf")
        self.cache[matrix] = score
        return score

    def discover(self, env):
        start = time.perf_counter()
        try:
            self.cache.clear()
            self.failures.clear()
            self.history.clear()
            self.allow_self_loops = ALLOW_SELF_LOOPS

            ids = sorted({event for trace in env.event_log for event in trace})
            mapping = {event: i for i, event in enumerate(ids)}
            self.labels = [env.id_to_activity[event] for event in ids] + [None, None]
            self.start_node, self.end_node = len(ids), len(ids) + 1
            self.counts = Counter()
            self.boundary_edges = set()
            for trace in env.event_log:
                seq = [self.start_node] + [mapping[event] for event in trace] + [self.end_node]
                self.counts.update(zip(seq, seq[1:]))
                self.boundary_edges.update(((seq[0], seq[1]), (seq[-2], seq[-1])))
            self.log = env._get_pm4py_log()
            population = [self._initial(True)] + [
                self._initial() for _ in range(self.population_size - 1)
            ]
            best = None
            best_score = float("-inf")
            stale = 0
            print(
                "[Genetic] Python causal matrix variant, token replay for search and alignments for evaluation",
                flush=True,
            )
            for generation in range(1, self.max_generations + 1):
                for index, individual in enumerate(population, 1):
                    self._score(individual)
                    if index == 1 or index % 5 == 0 or index == len(population):
                        print(
                            f"[Genetic] generation {generation}/{self.max_generations} candidate {index}/{len(population)} elapsed {time.perf_counter() - start:.1f}s",
                            flush=True,
                        )
                population.sort(key=self._score, reverse=True)
                score = self._score(population[0])
                if score > best_score + 1e-12:
                    best, best_score, stale = population[0], score, 0
                else:
                    stale += 1
                self.history.append({"generation": generation, "best_internal_fitness": best_score})
                print(
                    f"[Genetic] generation {generation} done, best internal fitness={best_score:.6f} stale={stale}/{self.patience} cache={len(self.cache)}",
                    flush=True,
                )
                if generation == self.max_generations or stale >= self.patience:
                    break
                elite = max(1, min(len(population) - 1, int(self.elitism_rate * len(population))))
                new = population[:elite]

                def select():
                    return max(self.rng.sample(population, 2), key=self._score)

                while len(new) < self.population_size:
                    a, b = self._crossover(select(), select())
                    new.extend((self._mutate(a), self._mutate(b)))
                population = new[: self.population_size]
            if best is None:
                raise RuntimeError(
                    "All genetic candidates failed: " + " | ".join(self.failures[:3])
                )
            model = self._to_model(best)
            model.discovery_time_sec = time.perf_counter() - start
            return model
        except Exception as exc:
            return _failed_model("Genetic Miner (Python)", time.perf_counter() - start, exc)


def _baseline_worker(input_path, result_path):

    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    name = payload["method"]
    start = time.perf_counter()
    try:
        global ALLOW_SELF_LOOPS, REACH_MAX_MODEL_STATES, GEI_BETA
        ALLOW_SELF_LOOPS = payload["allow_self_loops"]
        REACH_MAX_MODEL_STATES = payload["reach_max_model_states"]
        GEI_BETA = payload["gei_beta"]
        env = ProcessMiningEnv(
            payload["event_log"],
            activity_to_id=payload["activity_to_id"],
            precision_context_order=payload["context_order"],
            graph_threshold=payload["graph_threshold"],
        )
        env.set_candidate_mode(payload["candidate_mode"])
        env._get_pm4py_log()
        set_seed(payload["seed"])
        print(f"[{name}] Starting discovery", flush=True)
        if payload.get("pnml"):
            from pm4py.objects.petri_net.importer import importer

            net, im, fm = importer.apply(payload["pnml"])
            model = DiscoveredModel(name, net, im, fm, 0.0)
        elif name == "Alpha Miner":
            model = AlphaMinerBaseline().fit(env)
        elif name == "Inductive Miner":
            model = InductiveMinerBaseline(noise_threshold=0.2).fit(env)
        elif name == "IMopt":
            model = IMoptBaseline(initial_threshold=0.2).fit(env)
        elif name == "Split Miner":
            model = SplitMinerBaseline().fit(env)
        elif name == "Inductive Miner (IMd)":
            model = InductiveDFGBaseline().fit(env)
        elif name == "Heuristics Miner":
            model = HeuristicsMinerBaseline(dependency_threshold=0.5).fit(env)
        elif name == "ILP Miner":
            model = ILPMinerBaseline(alpha=payload["ilp_alpha"]).fit(env)
        elif name == "Frequency DFG":
            model = discover_graph_model(name, env, lambda: FrequencyDFGBaseline().fit(env))
        elif name == "Genetic Miner":
            model = GeneticMinerBaseline(seed=payload["seed"], **payload["genetic"]).discover(env)
        else:
            raise ValueError(f"Unknown baseline: {name}")
        print(f"[{name}] Discovery complete, starting evaluation", flush=True)
        row = evaluate_model_final(model, env)
    except Exception as exc:
        row = {
            "fitness": np.nan,
            "precision": np.nan,
            "gei": np.nan,
            "f1": np.nan,
            "sound": False,
            "total_time_sec": time.perf_counter() - start,
            "evaluation_error": f"{type(exc).__name__}: {exc}",
        }

    clean = {
        key: (None if isinstance(value, float) and not np.isfinite(value) else value)
        for key, value in row.items()
    }
    Path(result_path).write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")


def _run_method_bounded(name, env, seed, output_dir, model=None, timeout_sec=None):

    if model is not None:
        return evaluate_model_final(model, env)
    output_dir = Path(output_dir)
    log_dir = output_dir / "method_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() else "_" for c in name)
    log_path = log_dir / f"{safe_name}_seed{seed}.log"
    start = time.perf_counter()
    extra = model.discovery_time_sec if model is not None else 0.0
    limit = "no timeout" if timeout_sec is None else f"timeout {timeout_sec:g} s"
    print(f"\n[{name}] Running ({limit}), log: {log_path}", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="process_baseline_") as temp:
            temp = Path(temp)
            payload = {
                "method": name,
                "seed": int(seed),
                "genetic": {
                    "population_size": GENETIC_POPULATION_SIZE,
                    "max_generations": GENETIC_MAX_GENERATIONS,
                    "patience": GENETIC_PATIENCE,
                    "crossover_rate": GENETIC_CROSSOVER_RATE,
                    "mutation_rate": GENETIC_MUTATION_RATE,
                    "elitism_rate": GENETIC_ELITISM_RATE,
                },
                "event_log": [[int(event) for event in trace] for trace in env.event_log],
                "activity_to_id": env.activity_to_id,
                "context_order": env.precision_context_order,
                "graph_threshold": env.graph_threshold,
                "allow_self_loops": ALLOW_SELF_LOOPS,
                "ilp_alpha": ILP_ALPHA,
                "reach_max_model_states": REACH_MAX_MODEL_STATES,
                "gei_beta": GEI_BETA,
                "candidate_mode": env.candidate_mode,
            }
            input_path, result_path = temp / "input.json", temp / "result.json"
            input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            child_env = dict(os.environ)
            child_env["PYTHONHASHSEED"] = str(seed)
            child_env["PYTHONIOENCODING"] = "utf-8"
            command = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--baseline-worker",
                str(input_path),
                str(result_path),
            ]
            with log_path.open("w", encoding="utf-8") as log_stream:
                process = _stream_process(
                    command,
                    child_env,
                    log_stream=log_stream,
                    label=name,
                    heartbeat=METHOD_HEARTBEAT_SEC,
                    timeout_sec=timeout_sec,
                )
            if process.returncode or not result_path.is_file():
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"{name} worker failed, log: {log_path}\n{tail}")
            row = json.loads(result_path.read_text(encoding="utf-8"))
            row = {key: (np.nan if value is None else value) for key, value in row.items()}
    except subprocess.TimeoutExpired:
        row = {
            "fitness": np.nan,
            "precision": np.nan,
            "gei": np.nan,
            "f1": np.nan,
            "sound": None,
            "total_time_sec": np.nan,
            "status": "timeout",
            "wall_timeout_sec": timeout_sec,
            "evaluation_error": f"baseline worker exceeded {timeout_sec:g} s",
        }
    except Exception as exc:
        row = {
            "fitness": np.nan,
            "precision": np.nan,
            "gei": np.nan,
            "f1": np.nan,
            "sound": False,
            "evaluation_error": f"{type(exc).__name__}: {exc}",
        }
    row.setdefault("total_time_sec", extra + time.perf_counter() - start)
    print(
        f"[{name}] done: F={row['fitness']:.4f}, P={row['precision']:.4f}, "
        f"F1={row['f1']:.4f}, sound={row['sound']}",
        flush=True,
    )
    if row.get("evaluation_error"):
        print(f"[{name}] {row['evaluation_error']}", flush=True)
    return row


def _aggregate_repeat_results(results: pd.DataFrame) -> pd.DataFrame:

    rows = []
    for method, group in results.groupby("method", sort=False):
        row = {"method": method}
        for metric in FINAL_METRICS:
            if metric == "sound":
                observed = group[metric].dropna()
                row[metric] = bool(observed.all()) if len(observed) == len(group) else None
            else:
                row[metric] = pd.to_numeric(group[metric], errors="coerce").mean()
        rows.append(row)
    return (
        pd.DataFrame(rows, columns=["method", *FINAL_METRICS])
        .sort_values(["gei", "f1"], ascending=False, na_position="last")
        .reset_index(drop=True)
    )


def _save_partial_results(rows, output_dir):

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame[
        [
            "repeat",
            "seed",
            "method",
            *FINAL_METRICS,
            "status",
            "wall_timeout_sec",
            "evaluation_error",
            *[k for k in ("rounds", "reason", "residual", "flips", "streak") if k in frame],
        ]
    ].to_csv(output / "evaluation_results_alignment_repeats.csv", index=False)
    _aggregate_repeat_results(frame).to_csv(
        output / "evaluation_results_alignment.csv", index=False
    )
    diagnostics = [
        {
            "repeat": r["repeat"],
            "seed": r["seed"],
            "method": r["method"],
            "evaluation_error": r.get("evaluation_error", ""),
        }
        for r in rows
        if r.get("evaluation_error")
    ]
    (output / "diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _synchronize_cuda(
    device: Union[
        str,
        torch.device,
    ],
) -> None:

    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_full_experiment(
    log_path: str,
    epochs: int,
    output_dir: str,
    device: Optional[str] = None,
    seed: int = 42,
    repeats: int = 1,
    candidate_mode: str = "observed",
    precision_context_order: int = 2,
    graph_threshold: Optional[float] = None,
    methods: Sequence[str] = TABLE2_METHODS,
    timeout_sec: Optional[float] = None,
) -> pd.DataFrame:
    """Run selected methods on one log and store repeat-level evaluations."""

    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")

    graph_threshold = GRAPH_THRESHOLD if graph_threshold is None else float(graph_threshold)

    if not (0.0 <= graph_threshold <= 1.0):
        raise ValueError(f"graph_threshold must lie in [0,1], got {graph_threshold}")

    resolved_log_path = resolve_log_path(log_path)
    print(f"Loading event log: {resolved_log_path}")
    env = ProcessMiningEnv.from_path(
        resolved_log_path,
        graph_threshold=graph_threshold,
    )

    env.set_candidate_mode(candidate_mode)

    env.precision_context_order = max(
        1,
        int(precision_context_order),
    )

    env._build_precision_state_cache(env.precision_context_order)

    print("=" * 80)
    print("DeepVAG Experiment: Full training / unified REACH final evaluation")
    print(f"Traces Loaded = {len(env.event_log)}")
    print(f"Unique Event Types = {env.num_event_types}")
    print(f"Total Log Transitions = {env.total_transitions}")
    print(f"Candidate Edge Mode = {env.candidate_mode}")
    print(f"Candidate Edges = {int(np.count_nonzero(env.candidate_edge_mask))}")
    print(f"Precision Context Order = {env.precision_context_order}")
    print(f"Final Graph Threshold = {graph_threshold}")
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(TABLE2_METHODS):
        raise ValueError("methods must be unique methods listed in Table 2")
    if timeout_sec is not None and (not np.isfinite(timeout_sec) or timeout_sec <= 0):
        raise ValueError("timeout_sec must be finite and positive")
    enable_deepvag = "DeepVAG (Ours)" in methods
    effective_repeats = repeats if enable_deepvag else 1
    print(
        f"Experiment Repeats: DeepVAG = {repeats if enable_deepvag else 0}; each selected baseline = 1"
    )
    print("=" * 80)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env._get_pm4py_log()

    repeat_rows: List[Dict[str, Any]] = []

    for repeat_index in range(effective_repeats):
        repeat_seed = seed + repeat_index
        set_seed(repeat_seed)

        print(f"\n--- Repeat {repeat_index + 1}/{effective_repeats}, seed={repeat_seed} ---")

        stopping = {}

        def run_and_record(method_name, discovered_model=None):
            result = _run_method_bounded(
                method_name,
                env,
                repeat_seed,
                output_dir,
                model=discovered_model,
                timeout_sec=timeout_sec,
            )
            if method_name == "DeepVAG (Ours)":
                result.update(stopping)
            result.setdefault("evaluation_error", "")
            has_scores = all(
                np.isfinite(result[field]) for field in ("fitness", "precision", "gei", "f1")
            )
            result.setdefault("status", "completed" if has_scores else "unavailable")
            result.setdefault("wall_timeout_sec", None)
            row = {
                "repeat": repeat_index + 1,
                "seed": repeat_seed,
                "method": method_name,
                **result,
            }
            repeat_rows.append(row)
            _save_partial_results(repeat_rows, output_dir)

        if enable_deepvag:
            _synchronize_cuda(device)
            deep_start = time.perf_counter()

            try:
                config = CEVAConfig(
                    epochs=epochs,
                    graph_threshold=graph_threshold,
                )

                trainer = DeepCEVATrainer(
                    env,
                    config,
                    device=device,
                )

                print("Training DeepVAG ...")

                set_seed(repeat_seed + TRAINING_SEED_OFFSET)
                ceva_graph = trainer.train()
                stopping = stop_record(trainer)

                _synchronize_cuda(device)

                deep_model = _graph_to_model(
                    ceva_graph,
                    env,
                    "DeepVAG",
                    discovery_time_sec=0.0,
                )

                deep_model.discovery_time_sec = time.perf_counter() - deep_start

            except Exception as exc:
                _synchronize_cuda(device)

                deep_model = _failed_model(
                    "DeepVAG",
                    time.perf_counter() - deep_start,
                    exc,
                )

            run_and_record("DeepVAG (Ours)", deep_model)

        if repeat_index == 0:
            for method_name in methods:
                if method_name != "DeepVAG (Ours)":
                    run_and_record(method_name)

    _save_partial_results(repeat_rows, output_dir)
    repeat_results = pd.DataFrame(repeat_rows)[["repeat", "seed", "method", *FINAL_METRICS]]

    results_df = _aggregate_repeat_results(repeat_results)

    output = Path(output_dir)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        output / ("evaluation_results_alignment.csv"),
        index=False,
    )

    print("\n" + "=" * 50)
    print("Final Evaluation Results (Alignment-Based)")
    print("=" * 50)

    print(results_df.round(4).to_string(index=False))

    return results_df


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--baseline-worker":
    _baseline_worker(sys.argv[2], sys.argv[3])
