"""Mechanics test for the SPM: relay insertion on unstable edges + pruning.

This does not test the paper's behaviour; it only proves the rule
implementation fires when the paper's equations say it should.
"""

import torch

from smgrnn.config import SPMConfig
from smgrnn.graph import SMGrNN


def test_relay_insert_on_unstable_edge():
    cfg = SPMConfig(T=10, s=1000, p_rand=0.0, theta_var=0.1, lam=0.5,
                    max_nodes=32, init_density=1.0)
    net = SMGrNN(2, 2, cfg, seed=0)
    assert net.n_hidden() == 0

    # pick a live edge and feed a zero-mean alternating update for T steps
    j, i = net.mask.nonzero(as_tuple=False)[0].tolist()
    for t in range(cfg.T):
        d = torch.zeros_like(net.W)
        d[j, i] = 0.01 if t % 2 == 0 else -0.01
        net.spm_step(d)

    assert net.n_hidden() >= 1, "relay insertion did not fire on an unstable edge"
    # original edge is retained
    assert bool(net.mask[j, i])
    print("relay-insert OK: hidden =", net.n_hidden())


def test_prune_and_orphan_removal():
    cfg = SPMConfig(T=5, s=1, p_rand=0.0, eta_prune=1.0, tau_w=0.1,
                    tau_delta=1.0, max_nodes=32, init_density=1.0)
    net = SMGrNN(2, 2, cfg, seed=0)
    h = net._new_hidden()
    net.add_edge(0, h, 0.001)
    net.add_edge(h, 2, 0.001)
    before = net.n_edges()
    for _ in range(cfg.T):  # edges must accumulate a full window first
        net.spm_step(torch.zeros_like(net.W))
    assert net.n_hidden() == 0, "orphan hidden node was not removed"
    assert net.n_edges() < before, "weak edges were not pruned"
    print("prune/orphan OK: hidden =", net.n_hidden(), "edges =", net.n_edges())


def test_immature_edge_not_pruned():
    cfg = SPMConfig(T=10, s=1, p_rand=0.0, eta_prune=1.0, tau_w=100.0,
                    tau_delta=1e9, max_nodes=32, init_density=0.0)
    net = SMGrNN(2, 2, cfg, seed=0)
    h = net._new_hidden()
    net.add_edge(0, h, 0.001)
    net.add_edge(h, 2, 0.001)
    for _ in range(cfg.T - 1):
        net.spm_step(torch.zeros_like(net.W))
    assert net.n_hidden() == 1, "immature edge was pruned before T steps"
    assert net.n_edges() == 2, "immature edge was pruned before T steps"
    assert net.ops["prune_immature_skips"] > 0
    print("maturity gate OK: immature edges skipped at prune ticks")


def test_forward_shapes():
    cfg = SPMConfig(max_nodes=32)
    net = SMGrNN(4, 2, cfg, seed=0)
    s = net.zero_state()
    logits, s2 = net.forward(torch.zeros(4), s)
    assert logits.shape == (2,)
    assert s2.shape == (32,)
    assert not s2.requires_grad
    print("forward OK:", logits.detach().numpy())


if __name__ == "__main__":
    test_forward_shapes()
    test_relay_insert_on_unstable_edge()
    test_prune_and_orphan_removal()
    test_immature_edge_not_pruned()
    print("all SPM mechanics tests passed")
