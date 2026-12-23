"""Rank four fixed arms and compare a deterministic sample with the PyTorch scorer."""

import argparse
import json
import time

import numpy as np
import torch

from round8.run import SEEDS
from round15 import correction, counts
from round15.experiment import save_json
from round16 import rank as native
from round16.protocol import PUBLISHED, load
from round17 import METHODS, OUT, PREVIOUS
from round17.calibrate import FIELDS
from round17.predict import counts_file
from round17.train import checked_split

COLUMNS = [native.KEYS.index(key) for key in METHODS]


def parameters(fit: dict) -> tuple[np.ndarray, np.ndarray]:
    """Populate only the two fitted arms needed from the frozen round 16 engine."""
    if fit["fixed"] not in correction.GRID or fit["ridge"] != correction.RIDGE:
        raise ValueError("Calibration protocol changed")
    values = fit["flow_counts"]["coef"]
    if set(values) != set(FIELDS) or len(FIELDS) != 25:
        raise ValueError("Invalid full-model coefficients")
    weights = np.array([fit["fixed"], 0.0], dtype=np.float64)
    coef = np.zeros((25, 5), np.float64)
    coef[:, native.KEYS.index("flow_counts") - 8] = [values[key] for key in FIELDS]
    if not np.isfinite(coef).all():
        raise ValueError("Nonfinite coefficients")
    return weights, coef


@torch.inference_mode()
def verify(flow: np.ndarray, age: np.ndarray, history: np.ndarray, logits: np.ndarray,
           fit: dict, ranks: np.ndarray) -> None:
    data = correction.panel(*map(torch.from_numpy, (flow, logits, age)))
    fixed = correction.fixed_mixture(data, fit["fixed"])
    _, features = counts.augment(data, torch.from_numpy(history))
    coeff = features.new_tensor([fit["flow_counts"]["coef"][field] for field in FIELDS])
    full = (fixed + correction.EPS).log() + features @ coeff
    scores = (data.raw, data.logits, fixed, full)
    rr = torch.stack([correction.rr(score) for score in scores], dim=1)
    np.testing.assert_array_equal(rr.numpy(), 2. / ranks)


def select(array: np.ndarray, mode: str, width: int) -> np.ndarray:
    if mode == "original":
        return np.ascontiguousarray(array[:, :width])
    if mode != "uniform":
        raise ValueError("Unknown panel")
    return np.concatenate((array[:, :1], array[:, width:]), axis=1)


def run(name: str, mode: str, threads: int) -> None:
    start = time.monotonic()
    root = OUT / name
    source = PREVIOUS / name
    split = checked_split(root)
    fits = [json.loads((root / f"fit_{s}.json").read_text()) for s in SEEDS]
    if any(f["name"] != name or f["seed"] != s or f["split"] != split for s, f in enumerate(fits)):
        raise ValueError("Incompatible training or calibration split")
    params = [parameters(fit) for fit in fits]
    _, rows, old, _ = load(name)
    width = old.shape[1]
    history = np.load(counts_file(name, mode), "r")
    logits = [np.load(root / f"{mode}_logits_{s}.npy", "r") for s in SEEDS]
    flow = np.load(source / "test_flow.npy", "r")
    age = np.load(source / "age.npy", "r")
    shape = len(rows), (width if mode == "original" else 101)
    if (age.shape != (len(rows), width + 100) or flow.shape != (*age.shape, 3)
            or history.shape != (*shape, 3) or any(z.shape != shape for z in logits)):
        raise ValueError("Incompatible score arrays")
    path = root / f"{mode}_rank2.npy"
    tmp = path.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                   shape=(len(rows), len(SEEDS), len(METHODS)))
    for i in range(0, len(rows), 32768):
        sl = slice(i, i + 32768)
        f, a = select(flow[sl], mode, width), select(age[sl], mode, width)
        if not all(np.isfinite(x).all() for x in (f, a, history[sl])):
            raise ValueError("Nonfinite test features")
        for s, z in enumerate(logits):
            if not np.isfinite(z[sl]).all():
                raise ValueError("Nonfinite temporal predictions")
            out[sl, s] = native.rank(f, a, history[sl], z[sl], *params[s], threads)[:, COLUMNS]
    reference = np.load(source / path.name, "r")
    np.testing.assert_array_equal(out[:, :, 0], reference[:, :, 0])
    ix = np.linspace(0, len(rows)-1, min(len(rows), 256), dtype=int)
    for s in SEEDS:
        verify(select(flow[ix], mode, width), select(age[ix], mode, width),
               history[ix], logits[s][ix], fits[s], out[ix, s])
    out.flush()
    del out
    save_json(root / f"{mode}_audit.json",
              dict(graph=name, panel=mode, ppr_lists=len(rows), pytorch_lists=len(ix),
                   ranks_checked=len(ix) * len(SEEDS) * len(METHODS), methods=METHODS))
    tmp.replace(path)
    print(name, mode, "verified", len(rows), round(time.monotonic()-start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--mode", choices=(*native.MODES, "both"), default="both")
    args = parser.parse_args()
    for graph in args.graphs:
        for panel in native.MODES if args.mode == "both" else (args.mode,):
            run(graph, panel, args.threads)
