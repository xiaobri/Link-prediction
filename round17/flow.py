"""Strict-history PPR and age for a calibration panel inside the training stream."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from round13.ppr import CONFIGS
from round15 import age, flow, long
from round15.audit import check_moments
from round15.extension import for_diffusion
from round15.validation import save
from round16 import flight
from round16.protocol import PUBLISHED, digest, uniform
from round17 import OUT, panels


def compute(
    name: str, events: np.ndarray, rows: np.ndarray, ids: np.ndarray, threads: int
) -> tuple[np.ndarray, np.ndarray]:
    """Use the supplied training prefix only, with the original node numbering.

    Queries must be chronological and refer to distinct event rows. The two
    long walks use CUDA device 0 in the visible set. No fitted parameters or
    validation/test files are read.
    """
    if (
        name not in PUBLISHED
        or events.ndim != 2
        or events.shape[1] != 3
        or events.dtype not in (np.int32, np.int64)
        or rows.ndim != 1
        or rows.dtype != np.int64
        or not len(rows)
        or rows[0] < 0
        or rows[-1] >= len(events)
        or np.any(rows[1:] <= rows[:-1])
        or ids.dtype != np.int32
        or ids.ndim != 2
        or ids.shape[0] != len(rows)
        or ids.shape[1] < 2
        or not np.array_equal(ids[:, 0], events[rows, 1])
        or not 1 <= threads <= 110
    ):
        raise ValueError("Invalid or misaligned calibration panel")

    if name in flow.GRAPHS:
        history, cfg = events, CONFIGS[name]
    else:
        # Keep Reddit's millisecond groups intact in the signed int32 engine.
        history, cfg = for_diffusion(name, events)
    if name in long.CONFIGS:
        values = long.predict(history, rows, ids, cfg)
    elif name == "flight":
        values = flight.predict(history, rows, ids, threads)
    else:
        values = flow.predict(history, rows, ids, cfg, threads)
    check_moments(values, cfg.restart * (ids == events[rows, :1]))
    ages = age.weights(events, rows, ids)
    if not np.isfinite(ages).all() or ages.min() < 0 or ages.max() >= 1:
        raise ValueError("Invalid calibration ages")
    return values, ages


def run(name: str, threads: int) -> None:
    """Allow calibration propagation to run concurrently with feature replay."""
    start = time.monotonic()
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    events = panels.training_stream(name)
    # Calibration sampling has its own RNG, independent of the fit budget.
    _, end, _, sample = panels.split_rows(
        events[:, 2], 1, 16384 if name in flow.GRAPHS else 4096
    )
    split = dest / "split.json"
    row_path, id_path = dest / "cal_rows.npy", dest / "cal_ids.npy"
    if split.exists() or (row_path.exists() and id_path.exists()):
        rows, ids = np.load(row_path), np.load(id_path)
        np.testing.assert_array_equal(rows, sample)
    else:
        rows = sample
        ids = uniform(events, rows, seed=panels.NEGATIVE_SEED)
    if ids.shape != (len(rows), 101) or ids.dtype != np.int32 or rows.dtype != np.int64:
        raise ValueError("Invalid calibration panel layout")
    info = dict(name=name, version=17, train_end=len(events), fit_end=end, cal_rows=len(rows),
                cal_negatives=100, cal_negative_seed=panels.NEGATIVE_SEED,
                stream_sha256=digest(events), cal_rows_sha256=digest(rows),
                cal_ids_sha256=digest(ids))

    def verify(path: Path) -> None:
        meta = json.loads(path.read_text())
        if any(meta.get(key) != value for key, value in info.items()):
            raise ValueError(f"Calibration inputs differ from {path}")

    if split.exists():
        verify(split)
    flow_path, age_path = dest / "cal_flow.npy", dest / "cal_age.npy"
    manifest = dest / "cal_flow.json"
    if flow_path.exists():
        verify(manifest)
        values, ages = np.load(flow_path, "r"), np.load(age_path, "r")
        if (values.shape != (*ids.shape, 3) or values.dtype != np.float64
                or ages.shape != ids.shape or ages.dtype != np.float32):
            raise ValueError("Incomplete calibration outputs")
        return
    print(name, "calibration", ids.shape, "threads", threads, flush=True)
    values, ages = compute(name, events, rows, ids, threads)
    if split.exists():
        verify(split)
    save(age_path, ages)
    tmp = manifest.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    tmp.replace(manifest)
    save(flow_path, values)
    print(name, "calibration seconds", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    for graph in args.graphs:
        run(graph, args.threads)
