r"""Minimal end-to-end pcx reproduction on a synthetic regression task.

Trains a 20 -> 16 -> 1 predictive-coding network with pcx and checks, with
hard assertions, that the library works end to end in this repository:

1. the inference phase reduces the PC energy on a fixed batch, and
2. the pure-forward test R^2 improves over the untrained network.

The data protocol mirrors pc/reg_pc_sweep.py: z ~ N(0, 1)^10,
x = [z + s n1, z + s n2], y = f_true(z), s = 0.2. The training loop follows
the three-phase pattern of pcx/examples/0_two_moons.ipynb:

    init (STATUS.INIT) -> T inference steps on Vode values -> one weight step

Run from the repository root:

    .\.venv\Scripts\python.exe pcx_mre\mre_regression.py

Exit code 0 means all checks passed; results are written to
pcx_mre/results/mre_s<seed>.json and .log.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

import pcx as px
import pcx.functional as pxf
import pcx.nn as pxnn
import pcx.predictive_coding as pxc
import pcx.utils as pxu

SIGMA = 0.2
Z_DIM = 10
X_DIM = 2 * Z_DIM
N_TRAIN = 8_000
N_TEST = 2_000


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "w", encoding="utf-8")

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._fh.write(str(msg) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def f_true(z: np.ndarray) -> np.ndarray:
    z0, z1, z2, z3, z4 = (z[:, i] for i in range(5))
    return np.sin(z0 * z1) + z2**2 - np.log1p(np.abs(z3)) + np.tanh(z4) * z0


def make_data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, Z_DIM))
    x = np.empty((n, X_DIM), dtype=np.float64)
    x[:, :Z_DIM] = z + SIGMA * rng.standard_normal((n, Z_DIM))
    x[:, Z_DIM:] = z + SIGMA * rng.standard_normal((n, Z_DIM))
    return x, f_true(z)


def standardize(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mu = train.mean(axis=0, keepdims=True)
    sd = train.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (train - mu) / sd, (test - mu) / sd


def r2_score(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    ss_res = float(((pred - target) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


class Model(pxc.EnergyModule):
    def __init__(self, dims: list[int], act):
        super().__init__()
        self.act = px.static(act)
        self.layers = [pxnn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:])]
        self.vodes = [pxc.Vode() for _ in self.layers]
        self.vodes[-1].h.frozen = True

    def __call__(self, x, y=None):
        for layer, vode in zip(self.layers[:-1], self.vodes[:-1]):
            x = vode(self.act(layer(x)))
        x = self.vodes[-1](self.layers[-1](x))
        if y is not None:
            self.vodes[-1].set("h", y)
        return self.vodes[-1].get("u")


vode_mask = pxu.M(pxc.VodeParam | pxc.VodeParam.Cache).to((None, 0))


@pxf.vmap(vode_mask, in_axes=(0, 0), out_axes=0)
def forward(x, y, *, model):
    return model(x, y)


@pxf.vmap(vode_mask, in_axes=(0,), out_axes=(None, 0), axis_name="batch")
def energy(x, *, model):
    y_ = model(x, None)
    return jax.lax.psum(model.energy().sum(), "batch"), y_


@pxf.jit()
def init_step(x, y, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(x, y, model=model)


@pxf.jit()
def inference_step(x, *, model, optim_h):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M_hasnot(pxc.VodeParam, frozen=True).to([False, True]),
            has_aux=True,
        )(energy)(x, model=model)
    optim_h.step(model, g["model"])
    return e


@pxf.jit()
def weight_step(x, y, *, model, optim_w):
    with pxu.step(model, clear_params=pxc.VodeParam.Cache):
        (e, _), g = pxf.value_and_grad(
            pxu.M(pxnn.LayerParam).to([False, True]), has_aux=True
        )(energy)(x, model=model)
    optim_w.step(model, g["model"], scale_by=1.0 / x.shape[0])
    return e


@pxf.jit()
def eval_forward(x, *, model):
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        y_ = forward(x, None, model=model)
    return y_


def eval_step(x, *, model):
    # The Vode batch shape differs between training and evaluation, so start
    # from a clean state and clear it again afterwards.
    model.clear_params(pxc.VodeParam)
    y_ = eval_forward(x, model=model)
    model.clear_params(pxc.VodeParam)
    return y_


def settle_energies(model, optim_h, x, y, T: int) -> list[float]:
    """Reset to the forward initialisation and run T inference steps."""
    optim_h.clear()
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(x, y, model=model)
    optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))

    energies = []
    for _ in range(T):
        energies.append(float(inference_step(x, model=model, optim_h=optim_h)))

    optim_h.clear()
    model.clear_params(pxc.VodeParam)
    return energies


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--T", type=int, default=50, help="inference steps per batch")
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--lr-w", type=float, default=1e-2)
    p.add_argument(
        "--lr-h",
        type=float,
        default=0.04,
        help="inference learning rate (energy is summed over the batch, so this "
        "is a per-sample rate; the torch reference uses 2*ILR = 0.04)",
    )
    p.add_argument("--min-r2", type=float, default=0.20)
    p.add_argument("--min-gain", type=float, default=0.10)
    p.add_argument("--log-every", type=int, default=25)
    return p.parse_args(argv)


def run(args: argparse.Namespace, log: Logger) -> dict:
    log.log(f"pcx MRE | {platform.platform()} | python {platform.python_version()}")
    log.log(f"jax {jax.__version__} | devices: {[str(d) for d in jax.devices()]}")
    log.log(
        "versions: "
        + ", ".join(
            f"{name} {version(name)}"
            for name in ("pcx", "jaxlib", "optax", "equinox")
        )
    )
    log.log(f"config: {vars(args)}")

    xtr_raw, ytr_raw = make_data(N_TRAIN, args.seed)
    xte_raw, yte_raw = make_data(N_TEST, args.seed + 1)
    xtr, xte = standardize(xtr_raw, xte_raw)
    ytr, yte = standardize(ytr_raw[:, None], yte_raw[:, None])
    log.log(
        f"data: train {xtr.shape}, test {xte.shape}, "
        f"y train mean/std {ytr.mean():+.3f}/{ytr.std():.3f}"
    )

    px.RKG.seed(args.seed)
    model = Model([X_DIM, args.hidden, 1], jax.nn.tanh)
    optim_w = pxu.Optim(lambda: optax.adamw(args.lr_w), pxu.M(pxnn.LayerParam)(model))
    optim_h = pxu.Optim(lambda: optax.sgd(args.lr_h))

    # Warm up the Vode shapes and JIT caches with one batch.
    warm_idx = np.arange(args.batch_size)
    with pxu.step(model, pxc.STATUS.INIT, clear_params=pxc.VodeParam.Cache):
        forward(jnp.asarray(xtr[warm_idx]), jnp.asarray(ytr[warm_idx]), model=model)
    model.clear_params(pxc.VodeParam)

    xte_j, yte_j = jnp.asarray(xte), jnp.asarray(yte)

    def test_r2() -> float:
        pred = eval_step(xte_j, model=model)
        return r2_score(np.asarray(pred), yte)

    probe_x = jnp.asarray(xte[: args.batch_size])
    probe_y = jnp.asarray(yte[: args.batch_size])

    t0 = time.perf_counter()
    probe_initial = settle_energies(
        model, optim_h, probe_x, probe_y, args.T
    )
    r2_initial = test_r2()
    log.log(
        f"before training: test R^2 {r2_initial:+.4f} | probe energy "
        f"{probe_initial[0]:.4f} -> {probe_initial[-1]:.4f} over {args.T} steps"
    )

    rng = np.random.default_rng(args.seed + 1000)
    checkpoints = {max(1, args.steps // 3), max(1, 2 * args.steps // 3), args.steps}
    history: list[float] = []
    r2_curve = {"0": r2_initial}

    log.log(
        f"training: {args.steps} steps, batch {args.batch_size}, T {args.T}, "
        f"hidden {args.hidden}, lr_w {args.lr_w}, lr_h {args.lr_h}"
    )
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, N_TRAIN, size=args.batch_size)
        xb = jnp.asarray(xtr[idx])
        yb = jnp.asarray(ytr[idx])

        init_step(xb, yb, model=model)
        optim_h.init(pxu.M_hasnot(pxc.VodeParam, frozen=True)(model))
        for _ in range(args.T):
            inference_step(xb, model=model, optim_h=optim_h)
        optim_h.clear()

        history.append(float(weight_step(xb, yb, model=model, optim_w=optim_w)))

        if step % args.log_every == 0 or step == 1:
            recent = float(np.mean(history[-args.log_every :]))
            log.log(
                f"step {step:4d} | weight-step energy {recent:.4f} | "
                f"{time.perf_counter() - t0:.1f}s"
            )

        if step in checkpoints:
            r2_curve[str(step)] = test_r2()
            log.log(f"step {step:4d} | test R^2 {r2_curve[str(step)]:+.4f}")

    r2_final = r2_curve[str(args.steps)]
    probe_final = settle_energies(model, optim_h, probe_x, probe_y, args.T)
    elapsed = time.perf_counter() - t0

    checks = {
        # PC inference must drive the energy down on the trained model.
        "energy_decreased": bool(probe_final[-1] < 0.5 * probe_final[0]),
        # Training must make the same probe settle to a much lower energy.
        "energy_improved": bool(probe_final[-1] < 0.5 * probe_initial[-1]),
        "r2_threshold": bool(r2_final >= args.min_r2),
        "r2_gain": bool(r2_final >= r2_initial + args.min_gain),
    }
    log.log(
        f"after training: test R^2 {r2_final:+.4f} (gain {r2_final - r2_initial:+.4f}) "
        f"| probe energy {probe_final[0]:.4f} -> {probe_final[-1]:.4f}"
    )
    log.log(f"checks: {checks}")
    log.log(f"elapsed: {elapsed:.2f}s")

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in ("pcx", "jax", "jaxlib", "optax", "equinox")
        },
        "config": vars(args),
        "data": {
            "sigma": SIGMA,
            "z_dim": Z_DIM,
            "n_train": N_TRAIN,
            "n_test": N_TEST,
        },
        "energy": {
            "probe_initial": probe_initial,
            "probe_final": probe_final,
        },
        "r2": {
            "initial": r2_initial,
            "final": r2_final,
            "gain": r2_final - r2_initial,
            "curve": r2_curve,
        },
        "weight_step_energy": history,
        "checks": checks,
        "passed": all(checks.values()),
        "elapsed_s": elapsed,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(__file__).resolve().parent / "results"
    stem = f"mre_s{args.seed}"
    log = Logger(out_dir / f"{stem}.log")
    try:
        result = run(args, log)
        with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        if result["passed"]:
            log.log("PASSED: pcx works end to end on this data.")
            return 0
        log.log("FAILED: see checks above.")
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
