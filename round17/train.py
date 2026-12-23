"""Fit the same single-graph Sum8 on the proper training prefix for each seed."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from round7.data import SIZES
from round8.run import SEEDS, statistics
from round10.run import init_device
from round11.train import BATCHES, optimize, schedule
from round13.model import pack
from round13.train import model_for
from round15.extra_inputs import count_fields
from round15.small_fit import predict
from round15.validation import save
from round16.protocol import PUBLISHED
from round17 import OUT
from round17.panels import check_files


def metadata(name: str, seed: int, split: dict, smoke: bool = False) -> dict:
    if name not in PUBLISHED or seed not in SEEDS:
        raise ValueError("Unknown graph or training seed")
    meta = schedule("single", name, "sum8", seed, smoke, (name,))
    return dict(meta, version=17, packed=True, split=split)


def checked_split(root: Path) -> dict:
    info = json.loads((root / "split.json").read_text())
    check_files(root, info)
    if not 0 < info["cut"] < info["fit_end"] < info["train_end"]:
        raise ValueError("Invalid training cutoffs")
    for prefix, lo, hi in (("train", info["cut"], info["fit_end"]),
                           ("cal", info["fit_end"], info["train_end"])):
        rows = np.load(root / f"{prefix}_rows.npy")
        if (rows.ndim != 1 or not len(rows) or rows.min() < lo or rows.max() >= hi
                or np.any(np.diff(rows) < (1 if prefix == "cal" else 0))):
            raise ValueError(f"Rows outside {prefix} interval")
    return info


def checkpoint(name: str, seed: int, smoke: bool = False) -> Path:
    return OUT / name / (("smoke_" if smoke else "") + f"single_sum8_{seed}.pt")


def restore(meta: dict, device: str = "cuda") -> tuple[nn.Module, Tensor, Tensor]:
    path = checkpoint(meta["target"], meta["seed"], meta["smoke"])
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt["meta"] != meta or ckpt["steps"] != (meta["decay_after"], meta["updates"]):
        raise ValueError(f"Incompatible checkpoint: {path}")
    net = model_for("sum8").to(device)
    net.load_state_dict(ckpt["model"])
    return net.eval(), ckpt["mean"], ckpt["scale"]


def inputs(root: Path, part: str, smoke: bool) -> tuple[Tensor, Tensor]:
    x, raw = (np.load(root / f"{part}_{key}.npy", "c") for key in ("x", "paths"))
    shape = np.load(root / f"{part}_ids.npy", "r").shape
    if (x.shape != (*shape, 128) or x.dtype != np.float16
            or raw.shape != (*shape, 8, 16) or raw.dtype != np.uint8):
        raise ValueError("Invalid model inputs")
    if part == "train":
        k = SIZES.get(root.name, 100)
        if shape != (BATCHES * (512 if k == 100 else 1024), k + 1):
            raise ValueError("Training budget mismatch")
    elif shape[1] != 101:
        raise ValueError("Invalid calibration width")
    if smoke:
        x, raw = x[:1024], raw[:1024]
    elif part == "cal":
        save(root / "cal_counts.npy", count_fields(x, raw))
    paths = torch.cat([pack(chunk.cuda()) for chunk in torch.from_numpy(raw).split(8192)])
    return torch.from_numpy(x).cuda(), paths


def train(name: str, smoke: bool = False) -> None:
    start = time.monotonic()
    root = OUT / name
    split = checked_split(root)
    x, paths = inputs(root, "train", smoke)
    mean, scale = statistics([x])
    a, b = inputs(root, "cal", smoke)
    for seed in (range(1) if smoke else SEEDS):
        meta = metadata(name, seed, split, smoke)
        path = checkpoint(name, seed, smoke)
        if not path.exists():
            model, steps = optimize(meta, [x], [paths], mean, scale, factory=model_for)
            tmp = path.with_suffix(".tmp.pt")
            torch.save(dict(model=model.state_dict(), mean=mean, scale=scale,
                            meta=meta, steps=steps), tmp)
            tmp.replace(path)
        net, mu, sc = restore(meta)
        torch.testing.assert_close(mu, mean, rtol=0, atol=0)
        torch.testing.assert_close(sc, scale, rtol=0, atol=0)
        scores = predict(net, a, b, mu, sc)
        if not smoke:
            save(root / f"cal_logits_{seed}.npy", scores)
        print(name, path.name, "updates", meta["updates"], "cal", scores.shape,
              round(time.monotonic()-start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    init_device()
    for graph in args.graphs:
        train(graph, args.smoke)
        torch.cuda.empty_cache()
