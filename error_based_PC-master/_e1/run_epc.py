"""Drive the unmodified ePC repo from outside.

Nothing in the cloned repo is imported-and-patched: we only *call*
    get_datamodule / get_architecture / get_pc_variant
exactly as sweep.py does, but replace the wandb sweep with an explicit
single-run config and a plain text log.

The only deviation from sweep.py is that logging goes to stdout + JSON
instead of wandb, and the GPU/cuda info is recorded.

Usage:
    python _e1/run_epc.py --dataset MNIST --deep 1 --algo EO --iters 20 --epochs 1
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

# Repo modules live one level up from _e1/
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import lightning  # noqa: E402
import torch  # noqa: E402
from lightning import Trainer  # noqa: E402

from datamodules import get_datamodule  # noqa: E402
from get_arch import get_architecture  # noqa: E402
from pc_variants import get_pc_variant  # noqa: E402


class AccCollector(lightning.Callback):
    """Record test accuracy, keeping the last value Lightning logged."""

    def __init__(self):
        self.test_acc = None

    def on_test_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        for k, v in m.items():
            if k.endswith("test_acc"):
                self.test_acc = float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="MNIST",
                    help="MNIST|FashionMNIST (MNIST is EMNIST split=mnist)")
    ap.add_argument("--deep", type=int, default=0,
                    help="1 => 20-layer MLP (USE_DEEP_MLP), 0 => 4-layer")
    ap.add_argument("--algo", default="EO", choices=["EO", "SO", "BP"])
    ap.add_argument("--ce", type=int, default=0,
                    help="1 => CrossEntropy loss (no Sigmoid output), 0 => MSE")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--e-lr", type=float, default=0.1)
    ap.add_argument("--w-lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=float, default=1.0)
    ap.add_argument("--limit-val", type=float, default=1.0)
    ap.add_argument("--limit-test", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--precision", default="32-true")
    ap.add_argument("--final-run", type=int, default=1,
                    help="1 => FINAL_TRAINING_RUN: full train set, no val split, "
                         "fixed epochs (this is what the paper's test numbers use)")
    args = ap.parse_args()

    # ---- resolve dataset + architecture exactly like sweep.py ----
    # sweep.py maps "MNIST" -> datamodule EMNIST(split=mnist)? No: it uses
    # run_config["dataset"] directly, and datamodules only has EMNIST/
    # FashionMNIST/CIFAR*. MNIST images are the EMNIST "mnist" split.
    if args.dataset == "MNIST":
        dm_name, arch_dataset = "EMNIST", "EMNIST"
    else:
        dm_name, arch_dataset = args.dataset, args.dataset
    if args.deep:
        arch_dataset = arch_dataset + "-deep"

    lightning.seed_everything(args.seed, workers=True)

    batch_size = 64
    datamodule = get_datamodule(dm_name, bool(args.final_run))(batch_size)
    use_ce = bool(args.ce)
    architecture = get_architecture(dataset=arch_dataset, use_CELoss=use_ce)
    PC_type = get_pc_variant(args.algo, use_ce)

    n_params = sum(p.numel() for layer in architecture
                   for p in layer.parameters())
    dims = []
    for layer in architecture:
        lin = [m for m in layer.modules() if isinstance(m, torch.nn.Linear)]
        dims.append("%d->%d" % (lin[0].in_features, lin[0].out_features)
                    if lin else "?")

    collector = AccCollector()
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        callbacks=[collector],
        max_epochs=args.epochs,
        max_steps=-1,
        inference_mode=False,       # REQUIRED: state backward pass
        limit_predict_batches=1,
        limit_train_batches=args.limit_train,
        limit_val_batches=0 if args.final_run else args.limit_val,
        limit_test_batches=args.limit_test,
        precision=args.precision,
        log_every_n_steps=50,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    pc = PC_type(architecture, iters=args.iters, e_lr=args.e_lr, w_lr=args.w_lr)

    print("=" * 70)
    print("dataset      :", dm_name, "(split=mnist)" if dm_name == "EMNIST" else "")
    print("architecture :", arch_dataset, "| layers:", len(architecture))
    print("layer dims   :", " ".join(dims))
    print("params       :", n_params)
    print("algo         :", args.algo, "| iters:", args.iters,
          "| e_lr:", args.e_lr, "| w_lr:", args.w_lr)
    print("loss         :", "CrossEntropy" if use_ce else "MSE")
    print("epochs       :", args.epochs)
    print("final_run    :", bool(args.final_run))
    print("torch        :", torch.__version__, "| cuda:", torch.version.cuda,
          "| avail:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu          :", torch.cuda.get_device_name(0),
              "| %.2f GB" % (torch.cuda.get_device_properties(0).total_memory / 1024**3))
    print("=" * 70, flush=True)

    t0 = time.time()
    trainer.fit(pc, datamodule=datamodule)
    t_fit = time.time() - t0

    t1 = time.time()
    trainer.test(pc, datamodule=datamodule)
    t_test = time.time() - t1

    # EMNIST replaces self.dataset with a functools.partial in setup(), which
    # has no __name__, so datamodule.dataset_name raises. Use our own label.
    dataset_label = dm_name + (" (split=mnist)" if dm_name == "EMNIST" else "")
    record = {
        "dataset": dataset_label,
        "arch": arch_dataset,
        "n_layers": len(architecture),
        "dims": dims,
        "n_params": n_params,
        "algo": args.algo,
            "loss": "CE" if use_ce else "MSE",
        "iters": args.iters,
        "e_lr": args.e_lr,
        "w_lr": args.w_lr,
        "epochs": args.epochs,
        "final_run": bool(args.final_run),
        "seed": args.seed,
        "limit_train": args.limit_train,
        "limit_test": args.limit_test,
        "batch_size": batch_size,
        "test_acc": collector.test_acc,
        "fit_seconds": round(t_fit, 2),
        "test_seconds": round(t_test, 2),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    print("\nRESULT " + json.dumps(record), flush=True)

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
