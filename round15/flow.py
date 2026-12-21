"""Decompose finite-step PPR by the distinct neighbor delivering the last hop."""
import argparse
import ctypes as ct
from dataclasses import asdict
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from round13.ppr import CONFIGS, Config, reciprocal

GRAPHS = ("Flickr", "YouTube", "GoogleLocal")
OUT = Path(os.environ.get("LP_ROOT", ".")) / "runs/round15"


@lru_cache(maxsize=2)
def engine(wide: bool = False) -> ct.CDLL:
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "flow.so"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-O3", "-fopenmp",
                        "-ffp-contract=off", *(["-DWIDE_EXPONENT"] if wide else []),
                        "-fPIC", "-shared", str(Path(__file__).with_suffix(".cpp")),
                        "-o", str(lib)], check=True)
        impl = ct.CDLL(str(lib))
    impl.flow_run.restype = ct.c_int
    impl.flow_run.argtypes = ([ct.c_void_p]*3 + [ct.c_int]*4 +
                              [ct.c_double, ct.c_double, ct.c_bool, ct.c_int, ct.c_void_p])
    return impl


def predict(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, cfg: Config,
            threads: int = 1) -> np.ndarray:
    if (events.ndim != 2 or events.shape[1] != 3 or not events.size or rows.ndim != 1
            or ids.ndim != 2 or not ids.size or ids.shape[0] != rows.size
            or max(ids.shape) >= 2**31 or len(events) >= 2**30 or events.dtype != np.int32
            or rows.dtype != np.int64 or ids.dtype != np.int32):
        raise ValueError("Invalid panel shape or dtype")
    if (events[:, :2].min() < 0 or ids.min() < 0 or rows[0] < 0 or rows[-1] >= len(events)
            or np.any(np.diff(rows) <= 0) or np.any(events[1:, 2] < events[:-1, 2])):
        raise ValueError("Invalid node, timestamp or row order")
    half = np.inf if cfg.half_life_days is None else cfg.half_life_days * 86400.
    wide = half <= 86400.
    limit = np.finfo(np.longdouble if wide else np.float64).maxexp - 64
    if (cfg.aggregate not in ("last", "sum") or not 0 <= cfg.restart < 1
            or not 1 <= cfg.steps < 2**31 or not 1 <= threads <= 110 or not half > 0
            or (int(events[rows[-1], 2]) - int(events[0, 2])) / half > limit):
        raise ValueError("Invalid or numerically unsafe configuration")
    nodes = 1 + int(max(events[:, :2].max(), ids.max()))
    if nodes >= 2**31:
        raise ValueError("Node id out of range")
    events, rows, ids = map(np.ascontiguousarray, (events, rows, ids))
    result = np.empty((*ids.shape, 3), np.float64)
    status = engine(wide).flow_run(events.ctypes.data, rows.ctypes.data, ids.ctypes.data,
                               nodes, *ids.shape, cfg.steps, cfg.restart, half,
                               cfg.aggregate == "sum", threads, result.ctypes.data)
    if status or not np.isfinite(result).all() or result.min() < 0 or result.max() > 1 + 1e-10:
        raise RuntimeError("Failed to compute valid PPR masses")
    return result


def run(name: str, split: str, threads: int) -> None:
    from tgb_seq.LinkPred.evaluator import Evaluator

    old = OUT.parent / "round7" / name
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    inputs = old if split == "test" else dest
    events = np.load(old / "events.npy", mmap_mode="r")
    rows, ids = [np.load(inputs / f"{split}_{a}.npy", mmap_mode="r") for a in ("rows", "ids")]
    if ids.shape != (len(rows), 101) or not np.array_equal(ids[:, 0], events[rows, 1]):
        raise ValueError("Invalid panel")
    start = time.monotonic()
    values = predict(events, rows, ids, CONFIGS[name], threads)
    elapsed = time.monotonic() - start
    scores = np.ascontiguousarray(values[..., 0])
    rr = reciprocal(scores)
    np.testing.assert_array_equal(rr.astype(np.float32), Evaluator().eval(scores[:, 0], scores[:, 1:]))
    if split == "test":
        ref = OUT.parent / "round13/ppr" / name
        original = np.load(ref / "test_scores.npy", mmap_mode="r")
        # Flickr was originally scored by a direct push. Reordering additions
        # in the matched final pull is allowed to affect only roundoff.
        if name == "Flickr":
            for i in range(0, len(rows), 8192):
                sl = slice(i, i+8192)
                np.testing.assert_allclose(scores[sl], original[sl], rtol=1e-13, atol=0.)
        else:
            np.testing.assert_array_equal(scores, original)
        np.testing.assert_array_equal(rr, np.load(ref / "test_rr.npy"))
    info = dict(name=name, split=split, n=len(rows), mrr=rr.mean(), config=asdict(CONFIGS[name]),
                threads=threads, seconds=elapsed)
    tmp = dest / f"{split}_flow.tmp.npy"
    np.save(tmp, values)
    tmp.replace(dest / f"{split}_flow.npy")
    (dest / f"{split}_flow.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=GRAPHS)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    run(args.graph, args.split, args.threads)
