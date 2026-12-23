"""Build disjoint Sum8 and calibration panels inside the original training period."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from round5.data import boundaries
from round7.data import SIZES, folder
from round15.flow import GRAPHS
from round15.small import bounds
from round15.validation import save
from round16.protocol import EXTRA, PUBLISHED, SMALL, TGB, digest, uniform
from round17 import OUT, PREVIOUS

ROW_SEED = 1701
NEGATIVE_SEED = 1702


def training_stream(name: str) -> np.ndarray:
    """Read only the training prefix for model inputs, using the original split."""
    if name not in PUBLISHED:
        raise ValueError("Unknown graph")
    root = EXTRA / name if name in SMALL else folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    if name in SMALL:
        end = bounds(events)[0]
    elif name in TGB:
        end = boundaries(events[:, 2])[0]
    elif name in ("Flickr", "YouTube"):
        import pandas as pd

        path = PREVIOUS.parents[1] / f"data/seq/{name}.csv"
        labels = pd.read_csv(path, usecols=["split"])["split"].to_numpy()
        if (len(labels) != len(events) or np.any(labels[1:] < labels[:-1])
                or not np.array_equal(np.unique(labels), [0, 1, 2])):
            raise ValueError("Unexpected TGB-Seq split")
        end = int(np.searchsorted(labels, 1))
    else:
        path = PREVIOUS.parent / f"round13/{name}/data_train.json"
        end = json.loads(path.read_text())["train"]
    if not 0 < end < len(events) or events[end - 1, 2] >= events[end, 2]:
        raise ValueError("Invalid training boundary")
    return events[:end]


def split_rows(
    times: np.ndarray, budget: int, sample: int
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Reserve the entire timestamp at floor(0.9 * n) and everything later."""
    if (times.ndim != 1 or not len(times) or np.any(times[1:] < times[:-1])
            or budget < 1 or sample < 1):
        raise ValueError("Expected a sorted training stream and positive sample sizes")
    end = int(np.searchsorted(times, times[9 * len(times) // 10]))
    cut = int(np.searchsorted(times[:end], times[int(.6 * end)], side="right"))
    if not 0 < cut < end < len(times):
        raise ValueError("Insufficient timestamps for fit and calibration")
    fit = np.random.default_rng(1207).choice(end - cut, budget, replace=end - cut < budget)
    size = len(times) - end
    cal = np.random.default_rng(ROW_SEED).choice(size, min(size, sample), replace=False)
    return cut, end, np.sort(fit).astype(np.int64) + cut, np.sort(cal).astype(np.int64) + end


def train_ids(events: np.ndarray, cut: int, rows: np.ndarray, negatives: int) -> np.ndarray:
    """Use only the Sum8 prefix to define training pools and destination range."""
    from round7 import sparse

    ids = np.empty((len(rows), negatives + 1), np.int32)
    dst = events[:, 1]
    sparse.sample(events, rows, cut, int(events[:, :2].max()) + 1,
                  int(dst.min()), int(dst.max()), ids)
    if (not np.array_equal(ids[:, 0], events[rows, 1])
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError("Invalid training candidates")
    return ids


def replay(events: np.ndarray, weights: np.ndarray, cut: int, rows: np.ndarray,
           ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep all 128 original fields and the eight uncompressed path records."""
    from round7 import sparse
    from round7.prepare import MODE
    from round8 import memory
    from round9 import paths

    if (events.dtype != np.int32 or weights.dtype != np.float32
            or weights.shape != (len(events),) or not np.isfinite(weights).all()
            or rows.min() < cut or rows.max() >= len(events)
            or not np.array_equal(ids[:, 0], events[rows, 1])):
        raise ValueError("Inconsistent replay inputs")
    if events.shape[1] == 4:
        # The existing Reddit implementation keeps exact millisecond groups.
        from round15.small_fit import replay as exact_replay

        if not np.all(weights == 1):
            raise ValueError("Reddit replay expects unit weights")
        return exact_replay(events, rows, ids, cut)
    nodes = int(max(events[:, :2].max(), ids.max())) + 1
    base = np.empty((*ids.shape, 64), np.float16)
    x = np.empty((*ids.shape, 128), np.float16)
    # Only task-independent columns 0..31 survive the memory encoder.
    sparse.replay(events, weights, rows, cut, nodes, MODE["coin"], ids, base.view(np.uint16))
    memory.replay(events, weights, rows, nodes, ids, base.view(np.uint16), x.view(np.uint16))
    for i in range(0, len(rows), 4096):
        sl = slice(i, i + 4096)
        if not np.array_equal(base[sl, :, :32], x[sl, :, :32]) or not np.isfinite(x[sl]).all():
            raise ValueError("Invalid history features")
    del base
    raw = np.empty((*ids.shape, 8, 16), np.uint8)
    paths.replay(events, rows, nodes, ids, raw, limit=8)
    return x, raw


def check_files(dest: Path, meta: dict) -> None:
    for split in ("train", "cal"):
        shape = meta[f"{split}_rows"], meta[f"{split}_negatives"] + 1
        for key, dtype, expected in (
            ("rows", np.int64, shape[:1]), ("ids", np.int32, shape),
            ("x", np.float16, (*shape, 128)), ("paths", np.uint8, (*shape, 8, 16)),
        ):
            field = f"{split}_{key}"
            values = np.load(dest / f"{field}.npy", mmap_mode="r")
            if (values.dtype != dtype or values.shape != expected
                    or key in ("rows", "ids") and digest(values) != meta[f"{field}_sha256"]):
                raise ValueError(f"Inconsistent {field}")


def prepare(name: str, threads: int) -> None:
    if threads < 1:
        raise ValueError("Expected at least one thread")
    # The native replay kernels request up to twelve OpenMP workers.
    os.environ["OMP_THREAD_LIMIT"] = str(threads)
    from round7.prepare import BUDGET

    start = time.monotonic()
    dest = OUT / name
    events = training_stream(name)
    budget = BUDGET.get(name, BUDGET["review"])
    cut, end, fit, cal = split_rows(events[:, 2], budget, 16384 if name in GRAPHS else 4096)
    meta = dict(name=name, version=17, train_end=len(events), fit_end=end, cut=cut,
                replace=budget > end - cut, train_rows=len(fit), cal_rows=len(cal),
                train_negatives=SIZES.get(name, 100), cal_negatives=100,
                fit_last_time=int(events[end - 1, 2]), cal_first_time=int(events[end, 2]),
                train_last_time=int(events[-1, 2]), train_row_seed=1207, train_negative_seed=914,
                cal_row_seed=ROW_SEED, cal_negative_seed=NEGATIVE_SEED,
                train_rows_sha256=digest(fit), cal_rows_sha256=digest(cal),
                stream_sha256=digest(events))
    weights = (np.ones(len(events), np.float32) if name in SMALL
               else np.load(folder(name) / "weights.npy", mmap_mode="r")[:len(events)])
    meta["weights_sha256"] = digest(weights)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "split.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(k) != v for k, v in meta.items()):
            raise ValueError("Training input changed")
        check_files(dest, existing)
        return
    if name == "Reddit":
        from round15.small_fit import clock

        features, groups = clock(events, True)
    else:
        features = groups = events
    ids = train_ids(groups[:end], cut, fit, meta["train_negatives"])
    sampled = uniform(events, cal, seed=NEGATIVE_SEED)
    print(name, "cut/fit_end/train_end", cut, end, len(events), flush=True)
    for split, rows, candidates, prefix, stop in (
        ("train", fit, ids, cut, end), ("cal", cal, sampled, end, len(events)),
    ):
        save(dest / f"{split}_rows.npy", rows)
        save(dest / f"{split}_ids.npy", candidates)
        meta[f"{split}_ids_sha256"] = digest(candidates)
        x, raw = replay(features[:stop], weights[:stop], prefix, rows, candidates)
        save(dest / f"{split}_x.npy", x)
        save(dest / f"{split}_paths.npy", raw)
        del x, raw
        print(name, split, candidates.shape, round(time.monotonic() - start, 1), "s", flush=True)
    check_files(dest, meta)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(meta, indent=2) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    for graph in args.graphs:
        prepare(graph, args.threads)
