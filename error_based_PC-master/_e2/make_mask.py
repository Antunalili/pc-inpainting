"""Generate the one fixed sparse mask used by every experiment.

Run this exactly once. The resulting .pt file is loaded read-only by all runs,
so A/B/C and all seeds share bit-identical connectivity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import torch

DIMS = [784, 16, 16, 16, 10]
MASK_SEED = 20251215
TARGETS = [1568, 32, 32, 10]


def sample_layer(n_src, n_dst, target, gen, min_out=1, min_in=1, cycle=False):
    """Sample a boolean (out, in) mask with guaranteed minimum degrees."""
    mask = torch.zeros(n_dst, n_src, dtype=torch.bool)

    if cycle:
        assert n_src == n_dst
        perm = torch.randperm(n_src, generator=gen)
        for s in range(n_src):
            mask[perm[s].item(), s] = True
    elif min_out:
        for s in range(n_src):
            d = int(torch.randint(0, n_dst, (1,), generator=gen).item())
            mask[d, s] = True

    if min_in:
        for d in range(n_dst):
            if not bool(mask[d].any()):
                s = int(torch.randint(0, n_src, (1,), generator=gen).item())
                mask[d, s] = True

    need = target - int(mask.sum())
    if need < 0:
        raise ValueError(f"target {target} below minimum-degree construction {int(mask.sum())}")
    if need > 0:
        missing = (~mask).nonzero(as_tuple=False)
        if need > missing.shape[0]:
            raise ValueError("target exceeds number of possible edges")
        pick = torch.randperm(missing.shape[0], generator=gen)[:need]
        sel = missing[pick]
        mask[sel[:, 0], sel[:, 1]] = True

    return mask


def build_masks():
    gen = torch.Generator(device="cpu").manual_seed(MASK_SEED)
    w1 = sample_layer(784, 16, 1568, gen, min_out=1, min_in=1)
    w2 = sample_layer(16, 16, 32, gen, min_out=1, min_in=1, cycle=True)
    w3 = sample_layer(16, 16, 32, gen, min_out=1, min_in=1, cycle=True)
    w4 = sample_layer(16, 10, 10, gen, min_out=0, min_in=1)
    return [w1, w2, w3, w4]


def describe(masks):
    report = {"layers": [], "total_edges": int(sum(int(m.sum()) for m in masks))}
    for l, m in enumerate(masks):
        out_dim, in_dim = m.shape
        indeg = m.sum(dim=1)
        outdeg = m.sum(dim=0)
        report["layers"].append(
            {
                "layer": l + 1,
                "shape": [out_dim, in_dim],
                "edges": int(m.sum()),
                "indeg_min": int(indeg.min()),
                "indeg_max": int(indeg.max()),
                "indeg_mean": float(indeg.float().mean()),
                "outdeg_min": int(outdeg.min()),
                "outdeg_max": int(outdeg.max()),
                "outdeg_mean": float(outdeg.float().mean()),
                "units_without_out": int((outdeg == 0).sum()),
            }
        )
    possible = sum(o * i for o, i in [(16, 784), (16, 16), (16, 16), (10, 16)])
    report["possible_edges"] = possible
    report["density"] = report["total_edges"] / possible
    report["active_params_with_bias"] = report["total_edges"] + 16 + 16 + 16 + 10
    return report


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "mask.pt"))
    args = ap.parse_args()

    masks = build_masks()
    report = describe(masks)
    assert report["total_edges"] == 1642, report
    assert report["layers"][0]["edges"] == 1568
    assert report["layers"][1]["edges"] == 32
    assert report["layers"][2]["edges"] == 32
    assert report["layers"][3]["edges"] == 10
    for l in (0, 1, 2):
        assert report["layers"][l]["indeg_min"] >= 1
        assert report["layers"][l]["outdeg_min"] >= 1
    assert report["layers"][3]["indeg_min"] >= 1

    payload = {
        "dims": DIMS,
        "mask_seed": MASK_SEED,
        "targets": TARGETS,
        "masks": [m.bool() for m in masks],
        "report": report,
    }
    torch.save(payload, args.out)
    digest = sha256(args.out)
    report["file"] = os.path.abspath(args.out)
    report["sha256"] = digest
    with open(os.path.splitext(args.out)[0] + "_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print("sha256", digest)


if __name__ == "__main__":
    main()
