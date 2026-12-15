"""Expanding target moments. The inputs are timestamps and unlabeled candidate features."""
import argparse
from pathlib import Path

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as queries
from round8.prepare import folder as features

OUT = ROOT / "runs/round12"


def moments(x: np.ndarray) -> np.ndarray:
    """Sufficient statistics of an unordered list per row, in double precision."""
    if x.ndim != 3 or min(x.shape) == 0:
        raise ValueError("Expected nonempty candidate lists")
    values = x.astype(np.float64)
    total = values.sum(axis=1)
    np.square(values, out=values)
    out = np.stack([total, values.sum(axis=1)], axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite features")
    return out


def ordered(times: np.ndarray) -> bool:
    return (times.ndim == 1 and len(times) > 0 and times.dtype.kind in "iu"
            and np.all(times[1:] >= times[:-1]))


def expanding(history: np.ndarray, history_t: np.ndarray, stream: np.ndarray,
              times: np.ndarray, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Return a single (mean, inverse SD) for each timestamp, before its first row.

    Batches may split a timestamp. The timestamp's first offset is the exclusive
    prefix length for every query at that time, even across batch boundaries.
    """
    if (not ordered(history_t) or not ordered(times) or history_t[-1] >= times[0]
            or len(history) != len(history_t) or len(stream) != len(times)
            or stream.ndim != 3 or history.shape[1:] != stream.shape[1:]
            or len(history) * stream.shape[1] < 2 or batch < 1):
        raise ValueError("Invalid stream or overlapping warmup timestamps")
    starts = np.r_[0, np.flatnonzero(times[1:] != times[:-1]) + 1]
    acc = np.zeros((2, stream.shape[-1]), np.float64)
    for i in range(0, len(history), batch):
        acc += moments(history[i:i+batch]).sum(0)
    stats = np.empty((len(starts), *acc.shape), dtype=np.float32)
    for i in range(0, len(stream), batch):
        part = moments(stream[i:i+batch])
        prefix = np.concatenate([acc[None], part]).cumsum(0)
        lo, hi = np.searchsorted(starts, [i, i+len(part)])
        if hi > lo:
            prior = starts[lo:hi]
            totals, squares = prefix[prior-i].transpose(1, 0, 2)
            n = (len(history)+prior[:, None]) * stream.shape[1]
            mean = totals / n
            var = (squares - totals * mean) / (n - 1)
            stats[lo:hi, 0] = mean
            stats[lo:hi, 1] = 1 / np.sqrt(var.clip(min=.04**2))
        acc = prefix[-1].copy()
    return starts, stats


def timestamps(name: str, split: str) -> np.ndarray:
    root = queries(name)
    time = np.load(root / "events.npy", mmap_mode="r")[:, 2]
    rows = np.load(root / f"{split}_rows.npy")
    return time[rows]


def path(name: str) -> Path:
    return OUT / name / "online.npz"


def prepare(name: str) -> None:
    history, stream = [np.load(features(name) / f"{split}_x.npy", mmap_mode="r")
                       for split in ("val", "test")]
    past, times = [timestamps(name, split) for split in ("val", "test")]
    if stream.dtype != history.dtype or stream.dtype != np.float16 or (
            stream.shape[1:] != (SIZES[name]+1, 128)):
        raise ValueError("Invalid feature panel")
    starts, stats = expanding(history, past, stream, times)
    dst = path(name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, starts=starts, times=times[starts], stats=stats, warmup=len(history))
    tmp.replace(dst)
    print(name, "warmup lists", len(history), "test timestamps", len(starts),
          "first/last field 33 mean, inverse SD", stats[[0, -1], :, 33])


def load_scaler(name: str) -> tuple[np.ndarray, np.ndarray]:
    times = timestamps(name, "test")
    with np.load(path(name)) as f:
        starts, stats = f["starts"], f["stats"]
        np.testing.assert_array_equal(starts, np.r_[0, np.flatnonzero(np.diff(times)) + 1])
        np.testing.assert_array_equal(f["times"], times[starts])
        if (stats.shape != (len(starts), 2, 128) or not np.isfinite(stats).all()
                or not np.all((stats[:, 1] > 0) & (stats[:, 1] <= 25))):
            raise ValueError("Invalid scaler")
    return starts, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=SIZES)
    for graph in parser.parse_args().targets:
        prepare(graph)
