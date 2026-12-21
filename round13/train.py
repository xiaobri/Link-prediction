"""Individual jobs for independent TGB-Seq fits and the original transfer folds."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor, nn

from round5.data import ROOT
from round7.data import SIZES
from round8.prepare import folder as features
from round8.run import SEEDS, statistics
from round10.prepare import folder as records
from round10.run import init_device
from round11 import train as previous
from round13.model import CompressedRanker, pack

EXTRA = ("GoogleLocal", "Yelp", "Taobao", "WikiLink")
SEQ = previous.NEW + EXTRA
GRAPHS = SEQ + tuple(SIZES)
OLD = ("base", "pooled", "paths", "fixed", "rerank")
COMPRESSED = ("sum8", "mean8")
OUT = ROOT / "runs/round13"


def methods(name: str, local: bool = False) -> tuple[str, ...]:
    if name not in GRAPHS:
        raise ValueError(name)
    if local:
        if name not in SIZES:
            raise ValueError("Local controls are only for the transfer targets")
        return ("fixed",) + COMPRESSED
    return OLD + COMPRESSED if name in EXTRA else COMPRESSED


def model_for(method: str) -> nn.Module:
    if method in COMPRESSED:
        return CompressedRanker(method)
    return previous.model_for(method)


def metadata(name: str, method: str, seed: int, smoke: bool, local: bool = False) -> dict:
    if method not in methods(name, local) or seed not in SEEDS:
        raise ValueError("Unsupported method or seed")
    protocol = "transfer" if name in SIZES and not local else "single"
    sources = previous.design(protocol, name) if protocol == "transfer" else (name,)
    meta = previous.schedule(protocol, name, method, seed, smoke, sources)
    return dict(meta, method=method, version=13, packed=method in COMPRESSED)


def checkpoint(meta: dict) -> Path:
    return OUT / meta["target"] / previous.checkpoint(meta).name


def panel(name: str, split: str, smoke: bool) -> tuple[Tensor, Tensor]:
    if name not in GRAPHS or split not in ("train", "test"):
        raise ValueError("Invalid panel")
    if name in EXTRA and not (OUT / name / f"data_{split}.json").exists():
        raise ValueError(f"Missing audit for {name} {split}")
    x = np.load(features(name) / f"{split}_x.npy", mmap_mode="c")
    p = np.load(records(name) / f"{split}_paths.npy", mmap_mode="c")
    width = SIZES.get(name, 100)
    if (x.dtype != np.float16 or x.shape[1:] != (width + 1, 128)
            or not len(x) or p.dtype != np.uint8 or p.shape != (*x.shape[:2], 8, 16)
            or split == "train" and len(x) != previous.BATCHES * (512 if width == 100 else 1024)):
        raise ValueError(f"Invalid {name} {split} shape")
    limit = 1024 if smoke else None
    return torch.from_numpy(x[:limit]), torch.from_numpy(p[:limit])


def load(meta: dict, device: str = "cpu") -> tuple[nn.Module, Tensor, Tensor]:
    saved = torch.load(checkpoint(meta), weights_only=True, map_location=device)
    if saved["meta"] != meta or saved["steps"] != (meta["decay_after"], meta["updates"]):
        raise ValueError("Incorrect training schedule or metadata")
    net = model_for(meta["method"]).to(device)
    net.load_state_dict(saved["model"])
    return net.eval(), saved["mean"], saved["scale"]


def fit(name: str, method: str, seeds: list[int], smoke: bool, local: bool = False) -> None:
    start = time.monotonic()
    pending = []
    for seed in seeds:
        meta = metadata(name, method, seed, smoke, local)
        if checkpoint(meta).exists():
            load(meta)
        else:
            pending.append(meta)
    if not pending:
        return
    panels = [panel(g, "train", smoke) for g in pending[0]["sources"]]
    graphs = [x.cuda() for x, _ in panels]
    mean, scale = statistics(graphs)
    if method in COMPRESSED:
        paths = [torch.cat([pack(chunk.cuda()) for chunk in p.split(8192)]) for _, p in panels]
    else:
        paths = [p.cuda() for _, p in panels]
    for meta in pending:
        net, steps = previous.optimize(meta, graphs, paths, mean, scale, factory=model_for)
        dst = checkpoint(meta)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.pt")
        torch.save(dict(model=net.state_dict(), meta=meta, steps=steps, mean=mean, scale=scale), tmp)
        tmp.replace(dst)
        print(dst.name, steps, round(time.monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=GRAPHS)
    parser.add_argument("method", choices=OLD + COMPRESSED)
    parser.add_argument("seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    init_device()
    fit(args.name, args.method, args.seeds, args.smoke, args.local)
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
