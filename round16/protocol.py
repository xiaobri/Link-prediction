"""Fixed evaluation lists and prediction cutoffs, independent of all model scores."""

import argparse
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from round15.extension import EXTRA, SMALL, TGB
from round15.flow import OUT as OLD
from round15.paper_results import PUBLISHED

OUT = OLD.parent / "round16"
SEED = 1601


def load(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = OLD.parent / "round7" / name
    history = EXTRA / name if name in SMALL else root
    panel = OUT / name if name in SMALL else root
    events = np.load(history / "events.npy", mmap_mode="r")
    rows, ids = [np.load(panel / f"test_{k}.npy", mmap_mode="r") for k in ("rows", "ids")]
    mult = (
        np.load(root / "test_mult.npy", mmap_mode="r")
        if name not in SMALL
        else np.ones(len(rows), dtype=np.int32)
    )
    start = len(events) - int(mult.sum())
    if (
        start <= 0
        or events[start - 1, 2] >= events[start, 2]
        or rows.min() != start
        or rows.max() >= len(events)
        or ids.shape != (len(rows), 21 if name in ("coin", "flight") else 101)
        or ids.dtype != np.int32
        or rows.dtype != np.int64
        or mult.shape != rows.shape
        or np.any(mult < 1)
        or np.any(np.diff(events[rows, 2]) < 0)
        or not np.array_equal(events[rows, 1], ids[:, 0])
    ):
        raise ValueError(f"Incomplete or misaligned test panel for {name}")
    if name not in TGB and not np.array_equal(rows, np.arange(start, len(events))):
        raise ValueError("Expected every event in the test suffix")
    return events, rows, ids, mult


@lru_cache(maxsize=1)
def sampler() -> ct.CDLL:
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "sample.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("sampling.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        dll = ct.CDLL(str(lib))
    dll.sample_history.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_uint64,
        ct.c_void_p,
    ]
    dll.sample_history.restype = ct.c_int
    return dll


def uniform(events: np.ndarray, rows: np.ndarray, count: int = 100, seed: int = SEED) -> np.ndarray:
    if (
        events.ndim != 2
        or events.shape[1] != 3
        or events.dtype not in (np.int32, np.int64)
        or rows.ndim != 1
        or not len(rows)
        or rows.dtype != np.int64
        or rows.min() < 0
        or rows.max() >= len(events)
        or count < 1
        or events.min() < 0
        or max(len(events), len(rows), count, int(events[:, :2].max()) + 1) >= 2**31 - 1
        or np.any(np.diff(events[:, 2]) < 0)
        or np.any(np.diff(events[rows, 2]) < 0)
    ):
        raise ValueError("Invalid event history or query order")
    events = np.ascontiguousarray(events, dtype=np.int64)
    rows = np.ascontiguousarray(rows)
    ids = np.empty((len(rows), count + 1), np.int32)
    error = sampler().sample_history(
        events.ctypes.data,
        len(events),
        rows.ctypes.data,
        len(rows),
        int(events[:, :2].max()) + 1,
        count + 1,
        seed,
        ids.ctypes.data,
    )
    if error:
        raise ValueError(f"Insufficient distinct historical negatives at query {error - 1}")
    return ids


def cutoffs(times: np.ndarray, start: int, size: int) -> np.ndarray:
    """Target event count, extended to the end of the final timestamp."""
    if (
        not 0 < start < len(times)
        or size <= 0
        or times[start - 1] >= times[start]
        or np.any(times[1:] < times[:-1])
    ):
        raise ValueError("Invalid time block boundary")
    result = np.empty(len(times) - start, dtype=times.dtype)
    i = start
    while i < len(times):
        last = min(i + size, len(times)) - 1
        stop = int(np.searchsorted(times, times[last], side="right"))
        result[i - start : stop - start] = times[i]
        i = stop
    return result


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(array)).hexdigest()


def prepare(name: str) -> None:
    events, rows, old, mult = load(name)
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "uniform_ids.npy"
    meta = dest / "uniform.json"
    if meta.exists():
        previous = json.loads(meta.read_text())
        if (
            previous["seed"] != SEED
            or previous["rows"] != digest(rows)
            or previous["ids"] != digest(np.load(path, "r"))
            or previous["history"] != digest(events)
            or previous["original"] != digest(old)
            or previous["negatives"] != 100
            or previous["queries"] != len(rows)
            or previous["events"] != int(mult.sum())
        ):
            raise ValueError("Candidate fingerprint mismatch")
        return
    ids = uniform(events, rows)
    info = dict(
        name=name,
        seed=SEED,
        negatives=100,
        events=int(mult.sum()),
        queries=len(rows),
        history=digest(events),
        rows=digest(rows),
        original=digest(old),
        ids=digest(ids),
    )
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, ids)
    tmp.replace(path)
    meta.write_text(json.dumps(info, indent=2) + "\n")
    print(name, len(ids), info["events"], info["ids"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    for graph in parser.parse_args().graphs:
        prepare(graph)
