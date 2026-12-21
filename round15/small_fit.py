"""Fit the round 13 single-graph Sum8 branch on the small recurrent graphs."""
import argparse
from functools import lru_cache
import importlib.util
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import time
from types import ModuleType

import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round7.prepare import MODE
from round8.run import SEEDS, statistics
from round10.run import init_device
from round11.train import BATCHES, optimize, schedule
from round13.model import pack
from round13.train import model_for
from round15.small import EXPECTED, OUT, bounds
from round15.validation import save


def clock(events: np.ndarray, milliseconds: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return second-valued features and exact timestamp groups for ordering."""
    if not milliseconds:
        return events, events
    # The original kernels use nonnegative signed int32 seconds. Add one
    # column for the exact group so that within-second history stays visible.
    grouped = np.empty((len(events), 4), dtype=np.int32)
    grouped[:, :2] = events[:, :2]
    grouped[:, 2] = events[:, 2] // 1000
    grouped[:, 3] = np.unique(events[:, 2], return_inverse=True)[1].ravel()
    return grouped, np.ascontiguousarray(grouped[:, [0, 1, 3]])


@lru_cache(maxsize=3)
def exact_replay(path: str) -> ModuleType:
    """Reuse each original CPU replay loop with a separate group column for Reddit."""
    src = Path(__file__).resolve().parent.parent / path
    head, body = src.read_text().split("void replay(")
    # Keep all feature formulae intact. Only comparisons controlling admission
    # and grouping change. The original second clock is still nondecreasing.
    cursor = "next" if src.stem == "paths" else "prev"
    for old, new in (("e.shape(1)!=3", "e.shape(1)!=4"),
                     (f"e({cursor},2)<t", f"e({cursor},3)<e(r(i),3)"),
                     ("e(r(end),2)==t", "e(r(end),3)==e(r(i),3)")):
        if body.count(old) != 1:
            raise ValueError("Unexpected replay kernel version")
        body = body.replace(old, new)
    code = head + "void replay(" + body
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / (src.stem + ".so")
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-fopenmp",
                        "-fPIC", "-shared", "-fvisibility=hidden",
                        "-I" + sysconfig.get_paths()["include"],
                        "-I" + str(Path(torch.__file__).parent / "include"),
                        "-x", "c++", "-", "-o", str(so)], input=code, text=True, check=True)
        spec = importlib.util.spec_from_file_location(src.stem, so)
        impl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(impl)
        return impl


def training(events: np.ndarray, size: int = BATCHES * 512) -> tuple[int, np.ndarray, np.ndarray]:
    """Use only the training stream, and sample with replacement if necessary."""
    from round7 import sparse

    cut = int(np.searchsorted(events[:, 2], events[int(.6*len(events)), 2], side="right"))
    if cut == len(events):
        raise ValueError("Empty training suffix")
    rows = np.random.default_rng(1207).choice(len(events)-cut, size,
                                              replace=len(events)-cut < size)
    rows = np.sort(rows).astype(np.int64) + cut
    ids = np.empty((size, 101), np.int32)
    dst = events[:, 1]
    sparse.sample(events, rows, cut, int(events[:, :2].max())+1,
                  int(dst.min()), int(dst.max()), ids)
    if (np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
            or np.any(events[rows, 1] != ids[:, 0])):
        raise ValueError("Invalid training candidates")
    return cut, rows, ids


def replay(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
           cut: int) -> tuple[np.ndarray, np.ndarray]:
    from round7 import sparse
    from round8 import memory
    from round9 import paths

    if events.shape[1] == 4:
        sparse = exact_replay("round7/sparse.cpp")
        memory = exact_replay("round8/memory.cpp")
        paths = exact_replay("round9/paths.cpp")
    if (ids.shape != (len(rows), 101) or np.any(np.diff(rows) < 0)
            or not np.array_equal(ids[:, 0], events[rows, 1])):
        raise ValueError("Misaligned query panel")
    weights = np.ones(len(events), np.float32)
    n = int(max(events[:, :2].max(), ids.max()))+1
    base = np.empty((*ids.shape, 64), np.float16)
    x = np.empty((*ids.shape, 128), np.float16)
    sparse.replay(events, weights, rows, cut, n, MODE["coin"], ids, base.view(np.uint16))
    memory.replay(events, weights, rows, n, ids, base.view(np.uint16), x.view(np.uint16))
    for i in range(0, len(rows), 8192):
        sl = slice(i, i+8192)
        if not np.array_equal(x[sl, :, :32], base[sl, :, :32]) or not np.isfinite(x[sl]).all():
            raise ValueError("Invalid history features")
    del base
    raw = np.empty((*ids.shape, 8, 16), np.uint8)
    paths.replay(events, rows, n, ids, raw, limit=8)
    return x, raw


def panel(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
          cut: int, output: Path | None = None) -> tuple[Tensor, Tensor]:
    x, raw = replay(events, rows, ids, cut)
    if output is not None:
        counts = np.empty((*ids.shape, 3), np.float32)
        counts[:, :, :2] = x[:, :, 17:19]
        counts[:, :, 2] = (raw[:, :, :, 0] != 0).sum(-1) / 8
        if not np.isfinite(counts).all() or counts.min() < 0:
            raise ValueError("Invalid counts")
        save(output, counts)
    paths = torch.cat([pack(chunk.cuda()) for chunk in torch.from_numpy(raw).split(8192)])
    return torch.from_numpy(x).cuda(), paths


@torch.inference_mode()
def predict(model: torch.nn.Module, x: Tensor, p: Tensor, mean: Tensor,
            scale: Tensor) -> np.ndarray:
    model.eval()
    result = torch.cat([model(normalize(a, mean, scale), b)
                        for a, b in zip(x.split(2048), p.split(2048), strict=True)])
    if not torch.isfinite(result).all() or result.shape != x.shape[:2]:
        raise ValueError("Invalid predictions")
    return result.float().cpu().numpy()


def fit(name: str) -> None:
    t0 = time.monotonic()
    dest = OUT / name
    events = np.load(dest / "events.npy")
    end, _ = bounds(events)
    features, groups = clock(events, name == "Reddit")
    cut, rows, ids = training(groups[:end])
    save(dest / "train_rows.npy", rows)
    save(dest / "train_ids.npy", ids)
    print(name, "train prefix", cut, "available", end-cut,
          "unique sampled", len(np.unique(rows)), flush=True)
    x, p = panel(features[:end], rows, ids, cut)
    mean, scale = statistics([x])
    held = {}
    for split in ("val", "test"):
        rows, ids = (np.load(dest / f"{split}_{field}.npy") for field in ("rows", "ids"))
        held[split] = panel(features, rows, ids, end, dest / f"{split}_counts.npy")
    print(name, "features seconds", round(time.monotonic()-t0, 1), flush=True)
    for seed in SEEDS:
        meta = schedule("single", name, "sum8", seed, False, (name,))
        meta.update(version=15, packed=True, train_end=end, cut=cut, replace=end-cut < len(x))
        net, steps = optimize(meta, [x], [p], mean, scale, factory=model_for)
        path = dest / f"single_sum8_{seed}.pt"
        tmp = path.with_suffix(".tmp.pt")
        torch.save(dict(model=net.state_dict(), mean=mean, scale=scale, meta=meta, steps=steps), tmp)
        tmp.replace(path)
        for split, (a, b) in held.items():
            save(dest / f"{split}_logits_{seed}.npy", predict(net, a, b, mean, scale))
        print(name, "seed", seed, steps, "seconds", round(time.monotonic()-t0, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=tuple(EXPECTED))
    args = parser.parse_args()
    init_device()
    fit(args.graph)
