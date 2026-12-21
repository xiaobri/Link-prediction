"""Finite-step time-decay PPR on the unmodified TGB-Seq candidate panels."""
import argparse
import ctypes as ct
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


@dataclass(frozen=True)
class Config:
    half_life_days: float | None
    restart: float
    steps: int
    aggregate: str


# Fei et al., arXiv:2610.38385, Table 5. None = full history without decay.
CONFIGS = {
    "Flickr": Config(7, .10, 3, "last"),
    "YouTube": Config(14, .05, 5, "last"),
    "GoogleLocal": Config(None, .10, 9, "sum"),
    "Yelp": Config(180, .05, 7, "last"),
    "Taobao": Config(1, .10, 5, "last"),
    "WikiLink": Config(None, .20, 5, "sum"),
}
NATIVE = Path(__file__).with_suffix(".cpp")
SAMPLE_SIZE = 4096
SAMPLE_SEED = 1307


def sample_positions(n: int) -> np.ndarray:
    rng = np.random.default_rng(SAMPLE_SEED)
    return np.sort(rng.choice(n, SAMPLE_SIZE, replace=False)).astype(np.int64)


def google_batches(events: np.ndarray, first: int) -> np.ndarray:
    """Group only the test suffix. Valid for GoogleLocal's infinite half-life."""
    if (not 0 < first < len(events) or events[first-1, 2] >= events[first, 2]
            or np.any(events[1:, 2] < events[:-1, 2])):
        raise ValueError("Expected a complete test timestamp")
    result = events.copy()
    times = events[:, 2]
    while first < len(events):
        final = min(first + 255, len(events) - 1)
        stop = int(np.searchsorted(times, times[final], side="right"))
        result[first:stop, 2] = times[first]
        first = stop
    return result


@lru_cache(maxsize=1)
def _engine() -> ct.CDLL:
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "ppr.so"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-O3", "-fopenmp",
                        "-ffp-contract=off", "-fPIC", "-shared", str(NATIVE), "-o", str(so)],
                       check=True)
        lib = ct.CDLL(str(so))
    lib.ppr_run.restype = ct.c_int
    lib.ppr_run.argtypes = ([ct.c_void_p] * 3 + [ct.c_int] * 4
                            + [ct.c_double, ct.c_double, ct.c_bool, ct.c_int, ct.c_bool,
                               ct.c_void_p, ct.POINTER(ct.c_double)])
    return lib


def predict(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, cfg: Config,
            threads: int = 1, verbose: bool = False, timing: dict | None = None) -> np.ndarray:
    if (events.ndim != 2 or events.shape[1] != 3 or not events.size
            or rows.ndim != 1 or not rows.size or ids.ndim != 2 or ids.shape[0] != rows.size
            or not ids.size or max(ids.shape) >= 2**31 or len(events) >= 2**30
            or events.dtype != np.int32
            or rows.dtype != np.int64 or ids.dtype != np.int32):
        raise ValueError("Invalid panel shape or dtype")
    if (events.min() < 0 or ids.min() < 0 or rows[0] < 0 or rows[-1] >= len(events)
            or np.any(np.diff(rows) <= 0) or np.any(np.diff(events[:, 2]) < 0)):
        raise ValueError("Invalid node, timestamp or row order")
    if (cfg.aggregate not in ("last", "sum") or not 0 <= cfg.restart < 1
            or not 1 <= cfg.steps < 2**31 or not 1 <= threads <= 110):
        raise ValueError("Invalid PPR configuration")
    half = np.inf if cfg.half_life_days is None else cfg.half_life_days * 86400.
    precision = np.longdouble if half <= 86400. else np.float64
    limit = np.finfo(precision).maxexp - 64
    if not half > 0 or (events[rows[-1], 2] - events[0, 2]) / half > limit:
        raise ValueError("Invalid or numerically unsafe half-life")
    nodes = 1 + int(max(events[:, :2].max(), ids.max()))
    if nodes >= 2**31:
        raise ValueError("Node id out of range")
    events, rows, ids = map(np.ascontiguousarray, (events, rows, ids))
    scores = np.empty(ids.shape, np.float64)
    elapsed = ct.c_double()
    status = _engine().ppr_run(events.ctypes.data, rows.ctypes.data, ids.ctypes.data,
                               nodes, *ids.shape, cfg.steps, cfg.restart, half,
                               cfg.aggregate == "sum", threads, verbose, scores.ctypes.data,
                               ct.byref(elapsed))
    if status or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1 + 1e-10:
        raise RuntimeError("PPR scoring failed")
    if timing is not None:
        timing["propagation_seconds"] = elapsed.value
    return scores


def reciprocal(scores: np.ndarray) -> np.ndarray:
    positive, negative = scores[:, :1], scores[:, 1:]
    return 1 / (1 + (negative > positive).sum(1) + .5 * (negative == positive).sum(1))


def run(root: Path, name: str, threads: int, sample: bool = False,
        batch_check: bool = False) -> None:
    from tgb_seq.LinkPred.evaluator import Evaluator

    dest = root / "runs/round13/ppr" / name
    dest.mkdir(parents=True, exist_ok=True)
    prefix = "batch256_test" if batch_check else "sample_test" if sample else "test"
    metadata = dest / f"{prefix}.json"
    if metadata.exists():
        raise FileExistsError(f"Completed PPR run at {dest}")
    old = root / "runs/round7" / name
    if name not in ("Flickr", "YouTube") and not (dest.parent.parent / name / "data_test.json").is_file():
        raise FileNotFoundError(f"Missing round13 test audit for {name}")
    events, rows, ids, mult = [np.load(old / f"{key}.npy", mmap_mode="r")
                                for key in ("events", "test_rows", "test_ids", "test_mult")]
    if (ids.shape != (len(rows), 101) or mult.shape != rows.shape or np.any(mult != 1)
            or not np.array_equal(rows, np.arange(len(events) - len(rows), len(events)))
            or not np.array_equal(events[rows, 1], ids[:, 0])):
        raise ValueError("Expected the entire TGB-Seq test suffix in order")
    official = np.load(root / f"data/seq/{name}_test_ns.npy", mmap_mode="r")
    np.testing.assert_array_equal(ids[:, 1:], official)
    total = len(rows)
    arrays = {}
    if sample:
        if name not in ("Yelp", "Taobao", "WikiLink"):
            raise ValueError("Sample protocol reserved for Yelp, Taobao and WikiLink")
        positions = sample_positions(total)
        rows, ids = rows[positions], ids[positions]
        arrays["positions"] = positions
    cfg = CONFIGS[name]
    if batch_check:
        if name != "GoogleLocal" or cfg.half_life_days is not None or sample:
            raise ValueError("Batch check is limited to the complete GoogleLocal panel")
        events = google_batches(events, int(rows[0]))
    print(name, cfg, "queries", len(rows), "threads", threads, flush=True)
    timing = {}
    start = time.monotonic()
    scores = predict(events, rows, ids, cfg, threads, verbose=True, timing=timing)
    elapsed = time.monotonic() - start
    if sample:
        est = total * timing["propagation_seconds"] / len(rows)
        timing.update(estimated_full_seconds=est, sample_seed=SAMPLE_SEED)
        print(name, "estimated full seconds", est, flush=True)
    ranks = reciprocal(scores)
    np.testing.assert_array_equal(ranks.astype(np.float32), Evaluator().eval(scores[:, 0], scores[:, 1:]))
    arrays.update(scores=scores, rr=ranks)
    info = dict(name=name, config=asdict(cfg), queries=len(rows), mrr=float(ranks.mean()),
                seconds=elapsed, threads=threads,
                protocol="TGB-Seq batch256 diagnostic" if batch_check else "TGB-Seq strict timestamp",
                population=total, panel=prefix, **timing,
                hashes={key: hashlib.sha256(memoryview(x)).hexdigest() for key, x in
                        dict(events=events, rows=rows, ids=ids, **arrays).items()})
    for key, x in arrays.items():
        temp = dest / f"{prefix}_{key}.tmp.npy"
        np.save(temp, x)
        temp.replace(dest / f"{prefix}_{key}.npy")
    temp = metadata.with_suffix(".tmp.json")
    temp.write_text(json.dumps(info, indent=2) + "\n")
    temp.replace(metadata)
    print(name, prefix, info["mrr"], "seconds", elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=CONFIGS)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--batch-check", action="store_true")
    args = parser.parse_args()
    for graph in args.names:
        run(Path(os.environ["LP_ROOT"]), graph, args.threads, args.sample, args.batch_check)
