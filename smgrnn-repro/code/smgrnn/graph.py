"""SMGrNN graph-state network with the Structural Plasticity Module (SPM).

Implements Sec. III-B (synchronous message passing), III-C1 (relay insertion),
III-C2 (random exploratory growth), III-C3 (pruning + orphan removal),
III-C4 (schedule), and III-D (rolling update statistics).

Design notes
------------
* The adjacency is stored as a dense (max_nodes, max_nodes) weight matrix with
  W[j, i] the weight of edge i -> j.  A boolean mask marks live edges.  This
  keeps parameters stable while topology changes, so a single Adam state can
  be carried for the whole run (the paper uses a "standard gradient-based
  optimizer" throughout).
* Node layout: [inputs | outputs | hidden...].  Inputs are clamped, outputs
  produce action scores, hidden nodes use tanh.
* The SPM is invoked once per episode by default (see config.spm_unit).
"""

from __future__ import annotations

import numpy as np
import torch

from .config import SPMConfig


class SMGrNN:
    def __init__(self, n_in: int, n_out: int, cfg: SPMConfig, seed: int = 0,
                 device: str = "cpu"):
        self.cfg = cfg
        self.n_in = n_in
        self.n_out = n_out
        self.N = cfg.max_nodes
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        assert self.N > n_in + n_out + 4

        self.in_idx = torch.arange(0, n_in, device=self.device)
        self.out_idx = torch.arange(n_in, n_in + n_out, device=self.device)

        # Cached masks keep forward() out-of-place so autograd works.
        self.in_bool = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.in_bool[:n_in] = True
        self.out_bool = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.out_bool[n_in:n_in + n_out] = True
        self.zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)

        self.active = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.active[: n_in + n_out] = True

        self.mask = torch.zeros(self.N, self.N, dtype=torch.bool, device=self.device)
        self.age = torch.zeros(self.N, self.N, dtype=torch.int32, device=self.device)
        # Edges that already carry a relay node.  Without this flag the same
        # edge stays in the candidate set forever and every insertion lands on
        # it, producing hundreds of parallel relays instead of spreading the
        # new capacity over the unstable edges.
        self.relayed = torch.zeros(self.N, self.N, dtype=torch.bool,
                                   device=self.device)

        # rolling buffer of per-step weight deltas + running windowed sum
        self.hist = torch.zeros(cfg.T, self.N, self.N, dtype=torch.float32,
                                device=self.device)
        self.hist_ptr = 0
        self.dsum = torch.zeros(self.N, self.N, dtype=torch.float64,
                                device=self.device)
        self.dsq = torch.zeros(self.N, self.N, dtype=torch.float64,
                               device=self.device)

        self.W = torch.nn.Parameter(
            torch.zeros(self.N, self.N, dtype=torch.float32, device=self.device)
        )
        self.adam_m = torch.zeros_like(self.W)
        self.adam_v = torch.zeros_like(self.W)
        self.adam_t = 0

        self.spm_t = 0
        self.ops = {"criterion_inserts": 0, "random_edges": 0,
                    "pruned_edges": 0, "orphans": 0,
                    "orphan_edges": 0, "prune_immature_skips": 0,
                    "criterion_ticks": 0}

        # Provenance for every relay insertion: where the criterion fired, on
        # what evidence, how long the node lived, and whether its edges ever
        # grew above the pruning threshold.  Used by the quality diagnostic.
        self.insert_log = []
        # Only records whose relay node is still alive; keeps the per-step
        # bookkeeping O(alive) instead of O(total insertions).
        self.live_inserts = []

        self._init_edges()
        self.initial_edges = self.n_edges()
        self.initial_hidden = self.n_hidden()
        # Samples currently held in the T-window.  The window is filled
        # once per optimizer step (record_dw), so T counts weight updates,
        # not SPM invocations.
        self.buf_filled = 0
        self.step_t = 0
        self.episode = 0
        # Median sigma/|mu| over mature edges on grow ticks, for reporting
        # whether the criterion ever ran in its active regime.
        self.ratio_samples = []
        # Fraction of eligible edges flagged unstable on each grow tick.
        # Tick-level insert counts saturate at max_inserts_per_step, so
        # only this fraction can reveal what theta_var is doing.
        self.cand_frac_samples = []
        self.zc_frac_samples = []
        self.final_median_ratio = float("nan")

    # ------------------------------------------------------------------ init
    def _init_edges(self):
        """Direct input->output edges at the paper's target density."""
        for i in range(self.n_in):
            for j in range(self.n_in, self.n_in + self.n_out):
                if self.rng.random() < self.cfg.init_density:
                    w = float(self.rng.normal(0.0, self.cfg.init_w_std))
                    self.add_edge(i, j, w)

    # --------------------------------------------------------------- helpers
    def n_hidden(self) -> int:
        return int(self.active[self.n_in + self.n_out:].sum())

    def n_edges(self) -> int:
        return int(self.mask.sum())

    def _allowed_pairs(self) -> torch.Tensor:
        """Allowed (dest j, src i) slots: inputs/hidden -> hidden/outputs."""
        src = self.active.clone()
        src[self.out_idx] = False          # outputs have no outgoing edges
        dst = self.active.clone()
        dst[self.in_idx] = False           # inputs receive no edges
        allowed = dst[:, None] & src[None, :]
        allowed &= ~self.mask
        allowed.fill_diagonal_(False)
        return allowed

    def add_edge(self, i: int, j: int, w: float):
        self.W.data[j, i] = w
        self.mask[j, i] = True
        self.age[j, i] = 0
        self.relayed[j, i] = False
        self.dsum[j, i] = 0.0
        self.dsq[j, i] = 0.0
        self.hist[:, j, i] = 0.0
        self.adam_m[j, i] = 0.0
        self.adam_v[j, i] = 0.0

    def remove_edge(self, i: int, j: int):
        self.W.data[j, i] = 0.0
        self.mask[j, i] = False
        self.age[j, i] = 0
        self.relayed[j, i] = False
        self.dsum[j, i] = 0.0
        self.dsq[j, i] = 0.0
        self.hist[:, j, i] = 0.0
        self.adam_m[j, i] = 0.0
        self.adam_v[j, i] = 0.0

    def _new_hidden(self) -> int | None:
        start = self.n_in + self.n_out
        free = (~self.active[start:]).nonzero(as_tuple=False)
        if free.numel() == 0:
            return None
        h = int(free[0, 0]) + start
        self.active[h] = True
        return h

    # ------------------------------------------------------------- inference
    def forward(self, obs: torch.Tensor, state: torch.Tensor):
        """One synchronous message-passing iteration (K=1).

        obs: (n_in,) float tensor.  state: (N,) carried node state (detached).
        Returns (logits, next_state_detached).
        """
        x = state.clone()
        x[: self.n_in] = obs

        m = self.W @ x
        h = torch.tanh(m)

        # Out-of-place state assembly (in-place writes break autograd).
        new = torch.where(self.out_bool, m, h)          # identity output activation
        new = torch.where(self.active, new, self.zero_scalar)
        x_obs = torch.cat([obs, self.zero_scalar.expand(self.N - self.n_in)])
        new = torch.where(self.in_bool, x_obs, new)      # inputs stay clamped

        return new[self.out_idx], new.detach()

    def zero_state(self) -> torch.Tensor:
        return torch.zeros(self.N, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------ Adam
    def adam_update(self, grad: torch.Tensor, lr: float | None = None):
        """Manual Adam so that per-edge state can be reset on topology edits."""
        cfg = self.cfg
        lr = cfg.lr if lr is None else lr
        self.adam_t += 1
        g = grad * self.mask  # no gradient on dead slots
        self.adam_m.mul_(cfg.beta1).add_(g, alpha=1 - cfg.beta1)
        self.adam_v.mul_(cfg.beta2).addcmul_(g, g, value=1 - cfg.beta2)
        mhat = self.adam_m / (1 - cfg.beta1 ** self.adam_t)
        vhat = self.adam_v / (1 - cfg.beta2 ** self.adam_t)
        self.W.data.addcdiv_(mhat, vhat.sqrt().add_(cfg.adam_eps), value=-lr)
        self.W.data[~self.mask] = 0.0

    # ------------------------------------------------------------------- SPM
    def record_dw(self, dw: torch.Tensor):
        """Push one per-optimizer-step weight delta into the T-window.

        This is deliberately separate from spm_step(): the paper defines T as
        a window of *steps* (weight updates), while the topology edit can be
        scheduled on a different cadence.  Age is also counted in steps, so
        the maturity gate means "this edge has seen T weight updates".
        """
        cfg = self.cfg
        self.step_t += 1
        old = self.hist[self.hist_ptr]
        self.dsum -= old.to(self.dsum.dtype)
        self.dsum += dw.to(self.dsum.dtype)
        self.dsq -= (old * old).to(self.dsq.dtype)
        self.dsq += (dw * dw).to(self.dsq.dtype)
        self.hist[self.hist_ptr] = dw
        self.hist_ptr = (self.hist_ptr + 1) % cfg.T
        if self.buf_filled < cfg.T:
            self.buf_filled += 1
        self.age[self.mask] = torch.clamp(self.age[self.mask] + 1, max=cfg.T)

    def spm_step(self, delta: torch.Tensor | None = None) -> str:
        """Run one scheduled topology edit (optionally also record a delta)."""
        cfg = self.cfg
        self.spm_t += 1
        if delta is not None:
            self.record_dw(delta)

        if self.spm_t % cfg.s == 0:
            op = "prune"
            self._prune()
        else:
            op = "grow"
            self._grow()

        self._track_insertions()
        return op

    def _stats(self):
        cfg = self.cfg
        n = max(1, self.buf_filled)
        mean = (self.dsum / float(n)).to(torch.float32)       # (N, N)
        var = (self.dsq / float(n)).to(torch.float32) - mean * mean
        sigma = torch.sqrt(torch.clamp(var, min=0.0))
        return mean, sigma

    def _crit_scale(self, mean: torch.Tensor) -> torch.Tensor:
        """Local scale used to normalise sigma in Eq.(3)."""
        if self.cfg.crit_norm == "w":
            return self.W.detach().abs()
        return mean.abs()

    def final_criterion_median(self) -> float:
        """Median normalised fluctuation over live mature edges at the end."""
        mean, sigma = self._stats()
        scale = self._crit_scale(mean)
        ratio = sigma / (scale + self.cfg.eps)
        active = self.mask & (sigma > 0)
        live = active & (self.age >= self.cfg.T)
        if not bool(live.any()):
            live = active if bool(active.any()) else self.mask
        return (float(ratio[live].median()) if bool(live.any())
                else float("nan"))

    def _grow(self):
        cfg = self.cfg
        mean, sigma = self._stats()
        abs_mu = mean.abs()
        with torch.no_grad():
            age_ok = (self.age >= cfg.T) if cfg.maturity_gate else self.mask
            # Eq.(4) with the printed normaliser |mu|+eps is degenerate:
            # 0 in I implies sigma/(|mu|+eps) >= 1/lam = 2, so its square is
            # >= 4 and no theta_var < 4 can ever bind.  The published sweep
            # is monotone, so normalise by the local edge scale |w|+eps and
            # keep the zero-crossing test as telemetry (crit_norm="mu"
            # restores Eq.(3) verbatim).
            scale = self._crit_scale(mean)
            norm_var = (sigma / (scale + cfg.eps)) ** 2
            unstable = (
                self.mask
                & ~self.relayed
                & age_ok
                & (norm_var > cfg.theta_var)
            )
            zero_cross = (
                self.mask & ~self.relayed & age_ok
                & (abs_mu <= cfg.lam * sigma)
            )
            if self.buf_filled >= cfg.T:
                ratio = sigma / (scale + cfg.eps)
                # Report the criterion on the population the rule actually
                # evaluates.  Edges whose update history is identically zero
                # (no gradient reaches them) are inactive slots, not evidence
                # about the criterion, and used to drag the median to 0.0.
                active = self.mask & (sigma > 0)
                sample = active & (self.age >= cfg.T)
                if not bool(sample.any()):
                    sample = active if bool(active.any()) else self.mask
                if bool(sample.any()):
                    self.ratio_samples.append(float(ratio[sample].median()))
                pool = self.mask & age_ok & (sigma > 0)
                n_pool = int(pool.sum())
                if n_pool > 0:
                    self.cand_frac_samples.append(
                        int(unstable.sum()) / float(n_pool))
                    self.zc_frac_samples.append(
                        int(zero_cross.sum()) / float(n_pool))
            cand = unstable.nonzero(as_tuple=False)
            inserted = 0
            if cand.numel() > 0:
                # Pick randomly among the unstable edges: a lexicographic
                # "first candidate" rule always resolves to the same edge,
                # which used to absorb every insertion of the whole run.
                k = min(max(1, cfg.max_inserts_per_step), cand.shape[0])
                pick = self.rng.choice(cand.shape[0], size=k, replace=False)
                for p in pick:
                    j, i = int(cand[p, 0]), int(cand[p, 1])
                    if self._relay_insert(i, j, float(mean[j, i]),
                                          float(sigma[j, i]),
                                          float(scale[j, i])):
                        inserted += 1

            # Sec. III-C2: B_t ~ Bernoulli(p_rand), forced to 1 when no
            # criterion-driven candidates exist.
            force = inserted == 0
            if force or self.rng.random() < cfg.p_rand:
                self._random_grow()
            if inserted > 0:
                self.ops["criterion_ticks"] += 1
            self.ops["criterion_inserts"] += inserted

    def _relay_insert(self, i: int, j: int, mu: float = 0.0,
                      sigma: float = 0.0,
                      scale: float | None = None) -> bool:
        h = self._new_hidden()
        if h is None:
            return False
        w = self.cfg.w_init
        edge_age = int(self.age[j, i])
        w_orig = abs(float(self.W[j, i]))
        # small-magnitude two-step pathway, original edge retained
        self.add_edge(i, h, float(w))
        self.add_edge(h, j, float(w))
        self.relayed[j, i] = True
        rec = {
            "born": self.spm_t,
            "born_step": self.step_t,
            "born_ep": int(self.episode),
            "src": int(i),
            "dst": int(j),
            "node": int(h),
            "edge_age": edge_age,
            "w_orig": w_orig,
            "mu": float(mu),
            "sigma": float(sigma),
            "crit_ratio": float(sigma / ((abs(mu) if scale is None
                                          else abs(scale)) + self.cfg.eps)),
            "peak_w": abs(float(w)),
            "died": None,
            "died_step": None,
            "mature": None,
        }
        self.insert_log.append(rec)
        self.live_inserts.append(rec)
        return True

    def _random_grow(self):
        cfg = self.cfg
        allowed = self._allowed_pairs()
        idx = allowed.nonzero(as_tuple=False)
        if idx.numel() == 0:
            return
        n_nodes = int(self.active.sum())
        m = max(int(np.floor(cfg.rho_rand * n_nodes)), 1)
        m = min(m, idx.shape[0])
        pick = self.rng.choice(idx.shape[0], size=m, replace=False)
        for p in pick:
            j, i = int(idx[p, 0]), int(idx[p, 1])
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            self.add_edge(i, j, sign * float(cfg.w_init))
        self.ops["random_edges"] += m

    def _prune(self):
        cfg = self.cfg
        with torch.no_grad():
            mature = (self.age >= cfg.T) if cfg.maturity_gate else self.mask
            mu = self.dsum / float(max(1, self.buf_filled))
            weak = (self.mask & (self.W.abs() <= cfg.tau_w)
                    & (mu.abs() <= cfg.tau_delta))
            if cfg.maturity_gate:
                self.ops["prune_immature_skips"] += int(
                    (weak & ~mature).sum())
            cand = weak & mature
            idx = cand.nonzero(as_tuple=False)
            if idx.numel() > 0:
                k = int(len(idx) * cfg.eta_prune)
                if k > 0:
                    pick = self.rng.choice(len(idx), size=k, replace=False)
                    for p in pick:
                        j, i = int(idx[p, 0]), int(idx[p, 1])
                        self.remove_edge(i, j)
                    self.ops["pruned_edges"] += k

            # orphan removal: hidden nodes with zero in- or out-degree.
            # Degrees are computed for the whole matrix once per pass; the
            # previous per-node loop made a prune tick O(hidden * N^2).
            removed = 0
            while True:
                hidden = self.active.clone()
                hidden[: self.n_in + self.n_out] = False
                if not bool(hidden.any()):
                    break
                indeg = self.mask.sum(dim=0)
                outdeg = self.mask.sum(dim=1)
                orphan = hidden & ((indeg == 0) | (outdeg == 0))
                if not bool(orphan.any()):
                    break
                for h in orphan.nonzero(as_tuple=False).flatten().tolist():
                    ins = self.mask[:, h].nonzero(as_tuple=False).flatten()
                    outs = self.mask[h, :].nonzero(as_tuple=False).flatten()
                    for i in ins.tolist():
                        self.remove_edge(i, h)
                        self.ops["orphan_edges"] += 1
                    for j in outs.tolist():
                        self.remove_edge(h, j)
                        self.ops["orphan_edges"] += 1
                    self.active[h] = False
                    removed += 1
                    for rec in self.live_inserts:
                        if rec["node"] == h and rec["died"] is None:
                            rec["died"] = self.spm_t
                            rec["died_step"] = self.step_t
                            # the parent edge may be relayed again
                            self.relayed[rec["dst"], rec["src"]] = False
            self.ops["orphans"] += removed

    # ---------------------------------------------------- insertion quality
    def _track_insertions(self):
        cfg = self.cfg
        alive = []
        for rec in self.live_inserts:
            if rec["died"] is not None:
                continue
            h = rec["node"]
            if not bool(self.active[h]):
                rec["died"] = self.spm_t
                rec["died_step"] = self.step_t
                continue
            if self.mask[rec["dst"], h] and self.mask[h, rec["src"]]:
                wd = self.W.detach()
                peak = max(abs(float(wd[rec["dst"], h])),
                           abs(float(wd[h, rec["src"]])))
                rec["peak_w"] = max(rec["peak_w"], peak)
            if rec["mature"] is None and (self.spm_t - rec["born"]) >= cfg.T:
                rec["mature"] = self.spm_t
            alive.append(rec)
        self.live_inserts = alive

    def insertion_stats(self) -> dict:
        """Aggregate health of the relay-insertion rule."""
        cfg = self.cfg
        log = self.insert_log
        n = len(log)
        grow_ticks = max(1, self.spm_t - self.spm_t // cfg.s)
        eligible = [r for r in log if self.spm_t - r["born"] >= cfg.T]
        matured = [r for r in eligible if r["mature"] is not None]
        alive = [r for r in log if r["died"] is None]
        used = [r for r in matured if r["peak_w"] > cfg.tau_w]
        life = [(r["died"] if r["died"] is not None else self.spm_t) - r["born"]
                for r in log]
        pairs = {(r["src"], r["dst"]) for r in log}
        added = 2 * self.ops["criterion_inserts"] + self.ops["random_edges"]
        removed = self.ops["pruned_edges"] + self.ops["orphan_edges"]
        net_hidden = self.n_hidden() - self.initial_hidden
        # Paper's churn ratio divides by the final net size (1290 ops / 31
        # nodes = 41.6), not by the net change.  Keep both for clarity.
        final_nodes = int(self.active.sum())
        churn = (added + removed) / float(max(1, final_nodes))
        churn_net = (added + removed) / float(max(1, abs(net_hidden)))
        ratios = self.ratio_samples
        cf = self.cand_frac_samples
        zf = self.zc_frac_samples
        crit = [r["crit_ratio"] for r in log]

        def pct(vals, q):
            return float(np.percentile(vals, q)) if vals else None
        # Survival on the paper's time base: did the relay live for at least
        # T weight updates?  Only insertions old enough to be judged count.
        eps = [r["born_ep"] for r in log]
        judged = [r for r in log
                  if self.step_t - r["born_step"] >= cfg.T]
        survived = [r for r in judged
                    if r["died_step"] is None
                    or r["died_step"] - r["born_step"] >= cfg.T]
        return {
            "insertions": n,
            "first_insert_ep": (min(eps) if eps else 0),
            "distinct_pairs": len(pairs),
            "dispersion": (len(pairs) / n) if n else 0.0,
            "grow_ticks": grow_ticks,
            "insert_rate": (n / grow_ticks) if grow_ticks else 0.0,
            "criterion_trigger_rate": ((self.ops["criterion_ticks"]
                                        / grow_ticks)
                                       if grow_ticks else 0.0),
            "window_filled": self.buf_filled,
            "window_T": cfg.T,
            "median_sigma_over_mu_run": (float(np.median(ratios))
                                         if ratios else None),
            "median_sigma_over_mu_end": self.final_median_ratio,
            "crit_norm": cfg.crit_norm,
            "crit_ratio_p10": pct(crit, 10),
            "crit_ratio_p50": pct(crit, 50),
            "crit_ratio_p90": pct(crit, 90),
            "cand_frac_p10": pct(cf, 10),
            "cand_frac_p50": pct(cf, 50),
            "cand_frac_p90": pct(cf, 90),
            "cand_frac_mean": (float(np.mean(cf)) if cf else None),
            "cand_frac_ticks": len(cf),
            "zc_frac_mean": (float(np.mean(zf)) if zf else None),
            "added_edges": added,
            "removed_edges": removed,
            "net_hidden_change": net_hidden,
            "churn_ratio": churn,
            "churn_ratio_net": churn_net,
            "initial_edges": self.initial_edges,
            "final_edges": self.n_edges(),
            "eligible_T": len(eligible),
            "matured": len(matured),
            "survive_to_T": (len(matured) / len(eligible)) if eligible else 0.0,
            "alive_at_end": len(alive),
            "alive_frac": (len(alive) / n) if n else 0.0,
            "judged_T_steps": len(judged),
            "survive_T_steps": ((len(survived) / len(judged))
                                if judged else 0.0),
            "used_frac": (len(used) / len(matured)) if matured else 0.0,
            "median_lifetime": float(np.median(life)) if life else 0.0,
            "median_edge_age_at_insert": (float(np.median(
                [r["edge_age"] for r in log])) if n else 0.0),
            "median_crit_ratio": (float(np.median(
                [r["crit_ratio"] for r in log])) if n else 0.0),
        }

    # --------------------------------------------------------------- metrics
    def snapshot(self):
        return {
            "hidden_nodes": self.n_hidden(),
            "edges": self.n_edges(),
            "total_nodes": int(self.active.sum()),
            "spm_step": self.spm_t,
            "criterion_inserts": self.ops["criterion_inserts"],
            "random_edges": self.ops["random_edges"],
            "pruned_edges": self.ops["pruned_edges"],
            "orphans": self.ops["orphans"],
            "prune_immature_skips": self.ops["prune_immature_skips"],
        }
