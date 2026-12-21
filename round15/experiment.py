"""Select and fit on validation only, then evaluate every frozen test list."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from round8.run import SEEDS
from round11.evaluate import save, sequence_reciprocal
from round13.evaluate import ranks_file
from round15.correction import ARMS, Panel, fit_validation, panel, rr, score
from round15.flow import GRAPHS, OUT


def arrays(root: Path, split: str, seed: int) -> tuple[np.ndarray, ...]:
    fields = ("flow", f"logits_{seed}", "age")
    tensors = tuple(np.load(root / f"{split}_{key}.npy", mmap_mode="c") for key in fields)
    n = len(tensors[0])
    width = tensors[0].shape[1]
    expected = ((n, width, 3), (n, width), (n, width))
    if tuple(a.shape for a in tensors) != expected or n == 0:
        raise ValueError("Wrong panel size")
    return tensors


def batch(tensors: tuple[np.ndarray, ...], section: slice, device: str) -> Panel:
    flow, logits, age = (torch.from_numpy(x[section]).to(device) for x in tensors)
    if (not torch.isfinite(logits).all() or not torch.isfinite(age).all()
            or not torch.isfinite(flow).all() or age.min() < 0 or age.max() > 1):
        raise ValueError("Invalid inputs")
    return panel(flow, logits, age)


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def train(name: str, seed: int, device: str) -> None:
    root = OUT / name
    start = time.monotonic()
    data = batch(arrays(root, "val", seed), slice(None), device)
    if data.raw.shape != (16384, 101):
        raise ValueError("Calibration requires the designated validation sample")
    fit = fit_validation(data)
    fit["name"], fit["seed"] = name, seed
    fit["validation_mrr"] = {k: rr(z).mean().item() for k, z in score(data, fit).items()}
    fit["seconds"] = time.monotonic() - start
    save_json(root / f"fit_{seed}.json", fit)
    print(name, seed, "validation", fit["fixed"], fit["age"], fit["validation_mrr"],
          fit["seconds"], flush=True)


@torch.inference_mode()
def test(name: str, seed: int, device: str) -> None:
    root = OUT / name
    fit = json.loads((root / f"fit_{seed}.json").read_text())
    if fit["seed"] != seed or fit["name"] != name:
        raise ValueError("Wrong calibration")
    tensors = arrays(root, "test", seed)
    n = len(tensors[0])
    certified = np.empty(n, dtype=bool)
    results = np.empty((len(ARMS), n), dtype=np.float64)
    start = time.monotonic()
    for i in range(0, n, 8192):
        sl = slice(i, min(i+8192, n))
        data = batch(tensors, sl, device)
        certified[sl] = (data.protected.amax(1) > 0).cpu().numpy()
        scores = score(data, fit)
        if tuple(scores) != ARMS:
            raise ValueError("Invalid arm order")
        block = torch.stack(list(scores.values()))
        ranks = rr(block).cpu().numpy()
        w = np.ones(len(data.raw), dtype=np.int32)
        for j, z in enumerate(block.cpu().numpy()):
            np.testing.assert_array_equal(ranks[j], sequence_reciprocal(z, w))
        results[:, sl] = ranks
        del scores, block, data
    previous = OUT.parent / "round13"
    for arm, path in (("sum8", ranks_file(name, "sum8", seed)),
                      ("ppr", previous / "ppr" / name / "test_rr.npy"),
                      ("equal", previous / name / f"mix_sum8_{seed}_test.npy")):
        np.testing.assert_array_equal(results[ARMS.index(arm)], np.load(path))
    if seed == 0:
        save(root / "certified.npy", certified)
    elif (root / "certified.npy").exists():
        np.testing.assert_array_equal(np.load(root / "certified.npy"), certified)
    save(root / f"test_rr_{seed}.npy", results)
    print(name, seed, "test", dict(zip(ARMS, results.mean(1).tolist(), strict=True)),
          "certified", certified.mean(), "seconds", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=GRAPHS)
    parser.add_argument("phase", choices=("train", "test", "both"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    for mode in ("train", "test"):
        if args.phase in ("both", mode):
            for s in args.seeds:
                (train if mode == "train" else test)(args.graph, s, args.device)
