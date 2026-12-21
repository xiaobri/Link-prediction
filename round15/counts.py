"""Matched-count and augmented-count controls, without changing the primary fit."""
import argparse
import json

import numpy as np
import torch
from torch import Tensor

from round8.run import SEEDS
from round11.evaluate import save, sequence_reciprocal
from round15.correction import CONTROL, EPS, NAMES, Panel, features, fixed_mixture, rr, solve
from round15.experiment import arrays, batch, save_json
from round15.flow import GRAPHS, OUT

EXTRA = ("degree_in", "degree_out", "support")
EXTRA += tuple(k + "_x_direction" for k in EXTRA)
ARMS = {"counts": CONTROL + EXTRA, "flow_counts": NAMES + EXTRA}


def prepare(name: str, split: str) -> None:
    """Read the existing logged degree fields and number of path records."""
    dest = OUT / name
    base = OUT.parent / "round8" / name if split == "test" else dest
    path = OUT.parent / "round10" / name if split == "test" else dest
    x = np.load(base / f"{split}_x.npy", mmap_mode="r")
    raw = np.load(path / f"{split}_paths.npy", mmap_mode="r")
    if x.shape != (len(x), 101, 128) or raw.shape != (len(x), 101, 8, 16):
        raise ValueError("Unexpected candidate dimensions")
    counts = np.empty((*x.shape[:2], 3), np.float32)
    for i in range(0, len(x), 4096):
        sl = slice(i, i+4096)
        counts[sl, :, :2] = x[sl, :, 17:19]
        counts[sl, :, 2] = (raw[sl, :, :, 0] != 0).sum(-1) / 8
    if not np.isfinite(counts).all() or counts.min() < 0:
        raise ValueError("Invalid counts")
    save(dest / f"{split}_counts.npy", counts)


def augment(data: Panel, counts: Tensor) -> tuple[Tensor, Tensor]:
    x = features(data)
    delta = x[..., CONTROL.index("direction"):CONTROL.index("direction")+1]
    extra = torch.cat((counts.double(), counts * delta), dim=-1)
    return torch.cat((x[..., :len(CONTROL)], extra), -1), torch.cat((x, extra), -1)


@torch.inference_mode()
def run(name: str, seed: int, device: str) -> None:
    dest = OUT / name
    original = json.loads((dest / f"fit_{seed}.json").read_text())
    weight = original["fixed"]
    val = batch(arrays(dest, "val", seed), slice(None), device)
    fields = torch.from_numpy(np.load(dest / "val_counts.npy")).to(device)
    offset = (fixed_mixture(val, weight) + EPS).log()
    models = {key: solve(x, offset, ARMS[key])
              for key, x in zip(ARMS, augment(val, fields), strict=True)}
    save_json(dest / f"counts_fit_{seed}.json", models)
    w = {k: offset.new_tensor([v["coef"][item] for item in ARMS[k]]) for k, v in models.items()}
    tensors = arrays(dest, "test", seed)
    counts = np.load(dest / "test_counts.npy", mmap_mode="c")
    n = len(counts)
    results = np.empty((len(ARMS), n), np.float64)
    for i in range(0, n, 8192):
        sl = slice(i, min(i+8192, n))
        data = batch(tensors, sl, device)
        offset = (fixed_mixture(data, weight) + EPS).log()
        x = augment(data, torch.from_numpy(counts[sl]).to(device))
        for j, k in enumerate(ARMS):
            z = offset + x[j] @ w[k]
            ranks = rr(z).cpu().numpy()
            reference = sequence_reciprocal(z.cpu().numpy(), np.ones(len(z), np.int32))
            np.testing.assert_array_equal(ranks, reference)
            results[j, sl] = ranks
    save(dest / f"counts_rr_{seed}.npy", results)
    print(name, seed, dict(zip(ARMS, results.mean(1).tolist(), strict=True)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=GRAPHS)
    parser.add_argument("--phase", choices=("prepare", "fit", "both"), default="both")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.phase != "fit":
        for part in ("val", "test"):
            prepare(args.graph, part)
    if args.phase != "prepare":
        for s in args.seeds:
            run(args.graph, s, args.device)
