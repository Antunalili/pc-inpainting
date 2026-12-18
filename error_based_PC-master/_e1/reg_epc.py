"""Dense ePC regression baseline on the feature-selection synthetic dataset.

Core invariant: the repo's ``PCE`` class is used *unmodified*.  The script only
builds a 20 -> 16 -> 16 -> 1 architecture (tanh hidden, linear output) and a
Lightning data module that feeds batches of the shape expected by
``PCE.training_step`` (``{"img": x, "y": y}``).

The official MSE recipe is copied field by field from the ePC repo's
``_e1/run_matrix.py`` ("epc_mnist_mlp_mse") and ``pc_e.py``:
    algo=EO(ePC), ce=0(MSE), iters=4, e_lr=0.05, w_lr=1e-4, epochs=25,
    batch_size=64, optimizer=torch.optim.Adam(lr=w_lr), weight_decay=0.
The calibration sweep changes ONLY e_lr (grid given by the task brief).

Training-curve logging and a pooled test R^2 are implemented via a Lightning
Callback, so no PCE method (forward / minimize_error_energy / E_local /
training_step / configure_optimizers) is edited or overridden.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import lightning  # noqa: E402
from lightning import LightningDataModule, Trainer  # noqa: E402

from get_arch import MyLinear  # noqa: E402
from pc_e import PCE  # noqa: E402

OUT = os.path.join(HERE, "results_reg")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 64

# Official MSE recipe, copied verbatim from _e1/run_matrix.py +
# _e1/run_epc.py + pc_e.py.  Do not alter these.
OFFICIAL = {
    "algo": "EO",
    "ce": 0,
    "iters": 4,
    "e_lr": 0.05,
    "w_lr": 1e-4,
    "epochs": 25,
    "batch_size": 64,
    "optimizer": "torch.optim.Adam(pc.layers.parameters(), lr=w_lr)",
    "weight_decay": 0.0,
}
CALIB_GRID = [0.0005, 0.001, 0.002, 0.005]


# ---------------------------------------------------------------------------
# data module
# ---------------------------------------------------------------------------
class _DictLoader:
    """Thin wrapper that emits the {"img": x, "y": y} batch format PCE expects."""

    def __init__(self, base, wrap):
        self.base = base
        self.wrap = wrap

    def __iter__(self):
        for batch in self.base:
            yield self.wrap(batch)

    def __len__(self):
        return len(self.base)


class RegressionDataModule(LightningDataModule):
    def __init__(self, batch_size: int = 64, seed: int = 0):
        super().__init__()
        self.batch_size = batch_size
        self.seed = seed
        self.train_set = None
        self.val_set = None
        self.test_set = None

    def setup(self, stage: str | None = None) -> None:
        d = np.load(os.path.join(OUT, "data.npz"))
        self.train_set = TensorDataset(
            torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"])
        )
        self.val_set = TensorDataset(
            torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"])
        )
        self.test_set = TensorDataset(
            torch.from_numpy(d["x_test"]), torch.from_numpy(d["y_test"])
        )

    def _wrap(self, batch):
        x, y = batch
        return {"img": x, "y": y.reshape(-1, 1)}

    def train_dataloader(self):
        base = DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        return _DictLoader(base, self._wrap)

    def val_dataloader(self):
        base = DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True,
        )
        return _DictLoader(base, self._wrap)

    def test_dataloader(self):
        base = DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=True,
        )
        return _DictLoader(base, self._wrap)

    def metrics(self, node_dict, batch, prefix: str = ""):
        # PCE.test_step logs whatever this returns; pooled R^2 is computed
        # exactly after training by pooling all test batches in RegCallback.
        y = batch["y"]
        y_pred = node_dict["y"]
        mse = float(torch.mean((y_pred - y) ** 2))
        return {f"{prefix}mse": mse}


# ---------------------------------------------------------------------------
# logging callback (PCE itself is not touched)
# ---------------------------------------------------------------------------
class RegCallback(lightning.Callback):
    def __init__(self):
        self.epoch_log: list[dict] = []
        self._batch_losses: list[float] = []
        self._batch_e: list[float] = []
        self._batch_e_err: list[float] = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        if loss is not None:
            self._batch_losses.append(float(loss.detach()))
        m = trainer.callback_metrics
        if "E_local" in m:
            self._batch_e.append(float(m["E_local"]))
        if "E_errors" in m:
            self._batch_e_err.append(float(m["E_errors"]))

    def on_train_epoch_end(self, trainer, pl_module):
        n = len(self._batch_losses)
        self.epoch_log.append(
            {
                "epoch": len(self.epoch_log) + 1,
                "train_loss_epoch": float(np.mean(self._batch_losses)) if n else None,
                "E_local_epoch": float(np.mean(self._batch_e)) if self._batch_e else None,
                "E_errors_epoch": float(np.mean(self._batch_e_err)) if self._batch_e_err else None,
            }
        )
        self._batch_losses.clear()
        self._batch_e.clear()
        self._batch_e_err.clear()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def build_arch() -> list[nn.Sequential]:
    return [
        nn.Sequential(MyLinear(20, 16), nn.Tanh()),
        nn.Sequential(MyLinear(16, 16), nn.Tanh()),
        nn.Sequential(MyLinear(16, 1)),  # linear output
    ]


def make_trainer(
    epochs: int,
    cb: RegCallback,
    limit_train: float = 1.0,
    log_every_n_steps: int = 50,
) -> Trainer:
    return Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        callbacks=[cb],
        max_epochs=epochs,
        max_steps=-1,
        inference_mode=False,
        limit_train_batches=limit_train,
        limit_val_batches=0,
        limit_test_batches=1.0,
        precision="32-true",
        log_every_n_steps=log_every_n_steps,
        enable_progress_bar=False,
        enable_model_summary=False,
    )


@torch.no_grad()
def pooled_eval(pc: PCE, x: torch.Tensor, y: torch.Tensor) -> dict:
    pc.eval()
    dev = next(pc.parameters()).device
    x = x.to(dev)
    y = y.to(dev).reshape(-1)
    preds = []
    for i in range(0, x.shape[0], 4096):
        xb = x[i : i + 4096]
        pc.forward(x=xb)
        preds.append(pc.y_pred(x=xb).reshape(-1).cpu())
    y_pred = torch.cat(preds)
    y_true = y.cpu()
    sst = float(((y_true - y_true.mean()) ** 2).sum())
    sse = float(((y_true - y_pred) ** 2).sum())
    return {
        "mse": sse / y_true.numel(),
        "r2_pooled": 1.0 - sse / sst,
        "n": int(y_true.numel()),
        "y_pred_mean": float(y_pred.mean()),
        "y_pred_std": float(y_pred.std()),
    }


def run_one(
    seed: int,
    e_lr: float,
    epochs: int = OFFICIAL["epochs"],
    limit_train: float = 1.0,
    tag: str | None = None,
    log_every_n_steps: int = 50,
) -> dict:
    os.makedirs(OUT, exist_ok=True)
    lightning.seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dm = RegressionDataModule(batch_size=OFFICIAL["batch_size"], seed=seed)
    pc = PCE(
        build_arch(),
        iters=OFFICIAL["iters"],
        e_lr=e_lr,
        w_lr=OFFICIAL["w_lr"],
    )
    n_params = sum(p.numel() for p in pc.layers.parameters())
    cb = RegCallback()
    trainer = make_trainer(epochs, cb, limit_train, log_every_n_steps)

    t0 = time.time()
    trainer.fit(pc, datamodule=dm)
    fit_s = time.time() - t0

    d = np.load(os.path.join(OUT, "data.npz"))
    test = pooled_eval(
        pc, torch.from_numpy(d["x_test"]), torch.from_numpy(d["y_test"])
    )
    val = pooled_eval(pc, torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"]))
    train = pooled_eval(
        pc, torch.from_numpy(d["x_train"]), torch.from_numpy(d["y_train"])
    )

    # final full-set E_local / E_errors on the last training batch are in the
    # callback metrics; also compute a deterministic full-train E_local proxy
    # on a fixed large subset (no gradient) to report divergence status.
    record = {
        "seed": seed,
        "tag": tag or ("official_eLR%.4g" % e_lr),
        "recipe": {**OFFICIAL, "e_lr": e_lr, "epochs": epochs,
                   "limit_train": limit_train},
        "n_params": n_params,
        "architecture": "20-16-16-1 (tanh hidden, linear output)",
        "init": "MyLinear orthogonal(gain=relu) + zero bias (official repo class)",
        "loss": "MSE (0.5 * sum, as in pc_e.PCE.class_loss)",
        "metric": "pooled R2 on test (20000 samples)",
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "fit_seconds": round(fit_s, 2),
        "epoch_losses": cb.epoch_log,
        "test": test,
        "val": val,
        "train": train,
        "test_r2_over_r2max": test["r2_pooled"] / 0.85,
        "diverged": bool(
            not np.isfinite(test["r2_pooled"])
            or test["r2_pooled"] < -1.0
            or np.isnan(test["mse"])
        ),
    }
    path = os.path.join(OUT, "%s_seed%d.json" % (tag or ("official_eLR%.4g" % e_lr), seed))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    print(
        "RESULT %s seed=%d e_lr=%.4g test_r2=%.5f r2/r2max=%.4f fit=%.1fs -> %s"
        % (record["tag"], seed, e_lr, test["r2_pooled"],
           record["test_r2_over_r2max"], fit_s, path),
        flush=True,
    )
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["official", "calib", "single"], default="single")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--e-lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=OFFICIAL["epochs"])
    ap.add_argument("--limit-train", type=float, default=1.0)
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if args.mode == "official":
        for s in args.seeds:
            run_one(s, OFFICIAL["e_lr"], epochs=args.epochs,
                    limit_train=args.limit_train, tag="official")
    elif args.mode == "calib":
        for e_lr in CALIB_GRID:
            for s in args.seeds:
                run_one(s, e_lr, epochs=args.epochs,
                        limit_train=args.limit_train,
                        tag="calib_eLR%.4g" % e_lr)
    else:
        e_lr = args.e_lr if args.e_lr is not None else OFFICIAL["e_lr"]
        for s in args.seeds:
            run_one(s, e_lr, epochs=args.epochs,
                    limit_train=args.limit_train,
                    tag="single_eLR%.4g" % e_lr)


if __name__ == "__main__":
    main()
