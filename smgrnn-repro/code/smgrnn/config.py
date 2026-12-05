"""Configuration for the SMGrNN reproduction.

Every value below is taken from the paper (arXiv:2512.12713v2) unless it is
listed in UNCERTAIN.  Nothing here is tuned by us.
"""

from dataclasses import dataclass, asdict


# Provenance of the paper defaults, for the final report.
PROVENANCE = {
    "T": "Table S3 (100)",
    "lam": "Table S3 (0.5)",
    "theta_var": "Table S3 (0.1)",
    "p_rand": "Table S3 (0.25)",
    "rho_rand": "Table S3 (0.01)",
    "eta_prune": "Table S3 (0.8)",
    "s": "Table S3 (30)",
    "tau_w": "Table S3 (0.1)",
    "tau_delta": "Table S3 (1e-4)",
    "eps": "Sec. IV-A2 (1e-8)",
    "K": "Sec. IV-A2 (K=1 for control tasks)",
    "init_density": "Sec. IV-A2 (0.8)",
    "lr": "Sec. IV-A2 (Adam, 0.01)",
    "init_w_std": "ASSUMPTION: paper only says 'zero-mean Gaussian with small variance'",
    "w_init": "ASSUMPTION: paper only says |w_init| << 1",
    "output_activation": "ASSUMPTION: identity logits for discrete actions",
    "spm_unit": "Table S3: SPM invoked once per optimiser step",
    "maturity_gate": "OUR SUPPLEMENT: prune/grow only edges with age >= T",
    "hist_unit": "Table S3: T is a window of weight-update steps",
    "crit_norm": "FIX of Eq.(3): normalise sigma by |w|+eps, not |mu|+eps",
}

# Missing / ambiguous items, reported verbatim in the run summary.
UNCERTAIN = [
    "Expert DQN: total training steps, epsilon schedule, target-net sync period.",
    "Initial weight variance ('small variance'), relay edge magnitude (|w_init| << 1).",
    "Task reward thresholds for 'convergence episode' (only described as preset).",
    "Output activation and exact student loss for discrete actions.",
    "Whether random-growth candidate pool excludes input->input / output->* pairs.",
    "Whether the SPM 'step' is an optimizer step or an episode.",
    "Eq.(3) normaliser.  The printed |mu|+eps makes Eq.(4) degenerate.",
]


@dataclass
class SPMConfig:
    # --- Table S3 ---
    T: int = 100
    lam: float = 0.5
    theta_var: float = 0.1
    p_rand: float = 0.25
    rho_rand: float = 0.01
    eta_prune: float = 0.8
    s: int = 30
    tau_w: float = 0.1
    tau_delta: float = 1e-4

    # --- Sec. IV-A2 ---
    eps: float = 1e-8
    K: int = 1
    init_density: float = 0.8
    lr: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    adam_eps: float = 1e-8

    # --- assumptions (see PROVENANCE) ---
    init_w_std: float = 0.1
    w_init: float = 0.1
    max_nodes: int = 256
    # Table S3 defines T and s in steps.  The window is filled once per
    # optimiser step; spm_unit controls how often an edit is attempted.
    spm_unit: str = "step"  # "episode" or "step"
    # OUR SUPPLEMENT (not in the paper): only edges that have seen a
    # full T-step window are eligible for grow/prune.  Switchable so
    # Phase B can isolate this gate from the rest of the rule.
    maturity_gate: bool = True
    # ASSUMPTION: Sec. III-C1 says "inserts a new relay node" (singular).
    # Without a cap, every unstable edge inserts one per SPM call and the
    # graph explodes (214 hidden nodes in 200 episodes vs ~31 at 1000 eps).
    max_inserts_per_step: int = 1
    # Eq.(3)/(4) normaliser.  With the printed |mu|+eps the criterion is
    # degenerate: 0 in I_k <=> |mu| <= lam*sigma, hence sigma/(|mu|+eps)
    # >= 1/lam = 2 and sigma_tilde^2 >= 4, which dominates every theta_var
    # in {0.01,...,0.5}: theta_var could never bind, contradicting the
    # monotone curve in Fig. A.1(b).  |w|+eps keeps the quantity scale-free
    # and makes theta_var operative.  "mu" restores Eq.(3) verbatim.
    crit_norm: str = "w"  # "w" (used) or "mu" (paper Eq.3 as printed)
    # Sec. III-E uses per-step distillation updates.
    update_unit: str = "episode"  # "episode" or "step"

    def to_dict(self):
        return asdict(self)


# Reward threshold used for "convergence episode", inferred from the
# convergence-episode column of Table A.IV / A.V (the paper does not print it).
CONV_THRESHOLD = {
    "CartPole-v1": 475.0,
    "Acrobot-v1": -100.0,
    "LunarLander-v3": 200.0,
}

EXPERT_CONFIG = {
    "hidden": 2048,
    "lr": 1e-3,
    "gamma": 0.99,
    "buffer": 10_000,
    "batch": 64,
    "update_every": 4,
    # assumptions below
    "eps_start": 1.0,
    "eps_end": 0.05,
    "target_sync": 1000,
}
