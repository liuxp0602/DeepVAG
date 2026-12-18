"""Derived from original DeepCEVATrainer.train. The forward and optimizer steps are unchanged."""

import time

import numpy as np
import torch

from core import benchmark as m
from core.benchmark import (
    ALLOW_SELF_LOOPS,
    USE_PRIOR_WARM_START,
    _as_hard_graph,
    _blend_prior_probabilities,
    f1_score,
    gei_score,
)
from core.study_utils import Stability, edge_set


class StudyTrainer(m.DeepCEVATrainer):
    def study(self, patience=5, tol=0.01, early_only=False):
        self.best_gei, self.best_f1, self.best_hard_graph = -1.0, -1.0, None
        monitor = Stability(patience, tol)
        mask = self.env.candidate_edge_mask > 0
        if not mask.any():
            raise ValueError("No candidate edges")
        prev = edge_set(self.env, self.current_adj.detach().cpu().numpy())
        self.exports = {}
        self.cut = None
        self.reason = None
        self.start_time = time.perf_counter()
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

            # Late selection is a diagnostic control only.
            warmup_epochs = max(1, int(self.config.epochs * 0.8))
            if (
                not early_only
                and epoch >= warmup_epochs
                and curr_gei >= self.best_gei
                and np.count_nonzero(current_graph) > 0
            ):
                self.best_gei = curr_gei
                self.best_f1 = curr_f1
                self.best_hard_graph = current_graph.copy()

            before = previous_weights.detach().cpu().numpy()
            blended = x_blended.detach().cpu().numpy()
            after = self.current_adj.detach().cpu().numpy()
            res = float(np.abs(blended - before)[mask].mean())
            step = float(np.abs(after - before)[mask].mean())
            if not np.isclose(step, (1 - self.adj_momentum) * res, atol=2e-6):
                raise RuntimeError("Momentum identity failed")
            flips = int(np.count_nonzero(current_graph != prev))
            stable = monitor.step(res, flips)
            elapsed = time.perf_counter() - self.start_time
            at_cap = epoch == self.config.epochs
            if self.cut is None and (stable or at_cap):
                self.cut = epoch
                self.reason = "stable" if stable else "limit"
                self.exports["stable"] = current_graph.copy()
                self.stop_weights = after.copy()
            self.history.append(
                dict(
                    epoch=epoch,
                    proxy_F=fitness,
                    proxy_P=precision,
                    proxy_GEI=curr_gei,
                    loss_F=float(loss_f.detach()),
                    loss_P=float(loss_p.detach()),
                    residual=res,
                    delta_W=step,
                    flips=flips,
                    edges=int(np.count_nonzero(current_graph)),
                    streak=monitor.streak,
                    stop=int(epoch == self.cut),
                    elapsed_s=elapsed,
                    tau=float(tau),
                )
            )
            prev = current_graph.copy()
            if epoch % 10 == 0 or epoch == self.cut:
                print(
                    f"  round {epoch}: D={res:.5f}, flips={flips}, GEI={curr_gei:.4f}", flush=True
                )
            self.scheduler.step()
            if early_only and self.cut is not None:
                return
        # Continuing the *same* run after the cut allows paired comparisons without
        # padding the learning curves or choosing a cutoff after seeing future values.
        self.exports["last"] = current_graph.copy()
        self.exports["original"] = self._late_selection()

    @torch.no_grad()
    def _late_selection(self) -> np.ndarray:
        """Legacy evaluation only. Does not affect the stable or last graph."""
        self.fitness_agent.eval()
        self.precision_agent.eval()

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

        probs = self.auction(
            bid_f,
            bid_p,
            tau=self.config.tau_final,
            candidate_mask=self.candidate_mask,
            training=False,
        )

        if USE_PRIOR_WARM_START:
            consensus_mask_t = torch.tensor(
                self.env.consensus_edge_mask,
                dtype=torch.float32,
                device=self.device,
            )
            prior_adj_t = self.env.prior_adj_tensor(self.device)
            probs = _blend_prior_probabilities(
                probs,
                prior_adj_t,
                consensus_mask_t,
            )

        final_res = _as_hard_graph(
            probs,
            self.config.graph_threshold,
        )
        final_res *= self.env.candidate_edge_mask

        if not ALLOW_SELF_LOOPS:
            np.fill_diagonal(final_res, 0.0)

        final_res = self.env.prune_unreachable_dfg_edges(final_res)

        final_f, final_p = self.env.evaluate_training_proxy(final_res)
        if self.best_hard_graph is not None and gei_score(final_f, final_p) < self.best_gei:
            return self.best_hard_graph.astype(np.float32)

        return final_res.astype(np.float32)
