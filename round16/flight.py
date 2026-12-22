"""One-step time-decay PPR on all tgbl-flight lists, including both candidate sets."""
import argparse
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from round13.ppr import reciprocal
from round15.extension import EXTRA, SETTINGS
from round15.extra_audit import flight_one_hop
from round16.protocol import OUT, load

CONFIG = SETTINGS["flight"]


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "flight.so"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-O3", "-fopenmp",
                        "-ffp-contract=off", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(path)], check=True)
        lib = ct.CDLL(str(path))
    lib.flight_run.argtypes = ([ct.c_void_p] * 3 + [ct.c_int] * 3 +
                               [ct.c_double, ct.c_double, ct.c_int, ct.c_void_p])
    lib.flight_run.restype = ct.c_int
    return lib


def predict(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, threads: int = 1,
            out: np.ndarray | None = None) -> np.ndarray:
    """Score lists in timestamp order. File row numbers can be unsorted within a tie."""
    if (events.dtype != np.int32 or events.ndim != 2 or events.shape[1] != 3
            or not 0 < len(events) < 2**30 or events.min() < 0
            or rows.dtype != np.int64 or rows.ndim != 1 or not rows.size
            or rows.min() < 0 or rows.max() >= len(events)
            or ids.dtype != np.int32 or ids.ndim != 2 or not ids.size
            or ids.shape[0] != len(rows) or max(ids.shape) >= 2**31 or ids.min() < 0
            or np.any(np.diff(events[:, 2]) < 0) or np.any(np.diff(events[rows, 2]) < 0)
            or not 1 <= threads <= 110 or CONFIG.steps != 1 or CONFIG.aggregate != "sum"):
        raise ValueError("Invalid tgbl-flight inputs or configuration")
    nodes = 1 + int(max(ids.max(), events[:, :2].max()))
    if nodes >= 2**31:
        raise ValueError("Node id out of range")
    events, rows, ids = map(np.ascontiguousarray, (events, rows, ids))
    if out is None:
        out = np.empty((*ids.shape, 3), np.float64)
    if (out.shape != (*ids.shape, 3) or out.dtype != np.float64
            or not out.flags.writeable or not out.flags.c_contiguous
            or any(np.shares_memory(out, a) for a in (events, rows, ids))):
        raise ValueError("Expected an independent writable float64 flow array")
    code = engine().flight_run(events.ctypes.data, rows.ctypes.data, ids.ctypes.data,
                               nodes, *ids.shape, CONFIG.restart, CONFIG.half_life_days*86400.,
                               threads, out.ctypes.data)
    if code:
        raise RuntimeError("Failed to score tgbl-flight")
    return out


def audit(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
          mult: np.ndarray, flow: np.ndarray) -> None:
    """Check all old sampled ties exactly, plus full-list moments and independent snapshots."""
    old = EXTRA / "flight"
    idx = np.load(old / "test_indices.npy")
    sampled = np.load(old / "test_rows.npy")
    ref = np.load(old / "test_flow.npy")
    if (idx.shape != (4096,) or idx.min() < 0 or idx.max() >= len(rows)
            or flow.shape != (len(rows), 121, 3) or flow.dtype != np.float64):
        raise ValueError("Unexpected sample indices or full flow array")
    np.testing.assert_array_equal(events[rows[idx]], events[sampled])
    np.testing.assert_array_equal(ids[idx, :21], np.load(old / "test_ids.npy"))
    actual = flow[idx, :21]
    np.testing.assert_array_equal(actual, ref)
    np.testing.assert_array_equal(reciprocal(actual[..., 0]), reciprocal(ref[..., 0]))
    print("Exact round 15 matches", len(idx), "sampled events,", len(np.unique(idx)),
          "unique triples", flush=True)
    for pos in (0, len(rows)//2, len(rows)-1):
        expected = flight_one_hop(events, int(rows[pos]), ids[pos])
        np.testing.assert_allclose(flow[pos], expected, rtol=1e-10, atol=1e-24)
        print("Direct one-step snapshot", pos, "max errors",
              np.abs(flow[pos]-expected).max(axis=0).tolist(), flush=True)
    totals = np.zeros(2)
    for i in range(0, len(rows), 16384):
        sl = slice(i, i+16384)
        score, peak, squares = np.moveaxis(flow[sl], 2, 0)
        self_mask = ids[sl] == events[rows[sl], :1]
        if (not np.isfinite(score).all() or score.min() < 0 or score.max() > 1 + 1e-10
                or np.any(score[self_mask] != CONFIG.restart) or np.any(peak[self_mask] != 0)
                or np.any(score != peak + self_mask * CONFIG.restart)
                or np.any(squares != peak * peak)):
            raise ValueError("Unexpected one-step flow moments")
        for k, panel in enumerate((score[:, :21], np.column_stack((score[:, :1], score[:, 21:])))):
            totals[k] += np.sum(reciprocal(panel) * mult[sl])
    print("Events", mult.sum(), "MRR (official, uniform)", totals / mult.sum(), flush=True)


def run(threads: int) -> None:
    dest = OUT / "flight"
    path = dest / "test_flow.npy"
    events, rows, old, mult = load("flight")
    new = np.load(dest / "uniform_ids.npy", mmap_mode="r")
    if new.shape != (len(rows), 101) or new.dtype != np.int32:
        raise ValueError("Incorrect uniform panel")
    np.testing.assert_array_equal(old[:, 0], new[:, 0])
    ids = np.column_stack((old, new[:, 1:]))
    if path.exists():
        audit(events, rows, ids, mult, np.load(path, mmap_mode="r"))
        return
    tmp = path.with_suffix(".tmp.npy")
    flow = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float64, shape=(*ids.shape, 3))
    start = time.monotonic()
    predict(events, rows, ids, threads, out=flow)
    print("tgbl-flight", flow.shape, "scoring seconds", time.monotonic()-start, flush=True)
    flow.flush()
    audit(events, rows, ids, mult, flow)
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=16)
    run(parser.parse_args().threads)
