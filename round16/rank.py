"""Apply the unchanged validation fits to both full test distributions."""

import argparse
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from round15.flow import GRAPHS
from round16.age import original_positions
from round16.protocol import EXTRA, OLD, OUT, PUBLISHED, load

MODES = ("original", "uniform")
KEYS = (
    "ppr",
    "sum8",
    "equal",
    "fixed",
    "age",
    "tuned_age",
    "half_switch",
    "protected_switch",
    "calibration",
    "margin",
    "flow",
    "counts",
    "flow_counts",
)
SEEDS = range(5)


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "rank.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-march=native",
                "-ffp-contract=off",
                "-Wall",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        dll = ct.CDLL(str(lib))
    dll.evaluate.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 7 + [ct.c_int]
    dll.evaluate.restype = None
    return dll


def parameters(fit: dict, controls: dict) -> tuple[np.ndarray, np.ndarray]:
    from round15 import counts, correction

    if tuple(correction.ARMS) + tuple(counts.ARMS) != KEYS or correction.EPS != 1e-8:
        raise ValueError("Unexpected scorer")
    weights = np.array([fit["fixed"], fit["age"]], dtype=np.float64)
    coef = np.zeros((25, 5), dtype=np.float64)
    features = counts.ARMS["flow_counts"]
    for k, model in enumerate(KEYS[8:]):
        part = (fit["models"] if k < 3 else controls)[model]["coef"]
        expected = counts.ARMS[model] if k >= 3 else correction.NAMES[: correction.SIZES[model]]
        if set(part) != set(expected):
            raise ValueError("Missing or extra coefficients")
        for field in part:
            coef[features.index(field), k] = part[field]
    if not np.isfinite(coef).all() or not np.all((weights >= 0) & (weights <= 1)):
        raise ValueError("Invalid fitted parameters")
    return weights, coef


def rank(
    flow: np.ndarray,
    age: np.ndarray,
    counts: np.ndarray,
    logits: np.ndarray,
    weights: np.ndarray,
    coef: np.ndarray,
    threads: int,
) -> np.ndarray:
    if (
        logits.ndim != 2
        or not 2 <= logits.shape[1] <= 101
        or flow.shape != (*logits.shape, 3)
        or counts.shape != flow.shape
        or age.shape != logits.shape
        or threads < 1
        or weights.shape != (2,)
        or coef.shape != (25, 5)
    ):
        raise ValueError("Wrong rank input shape")
    arrays = (flow, age, counts, logits, weights, coef)
    for a, t in zip(
        arrays, (np.float64, np.float32, np.float32, np.float32, np.float64, np.float64)
    ):
        if a.dtype != t or not a.flags.c_contiguous:
            raise ValueError("Invalid type or stride")
    out = np.empty((len(flow), len(KEYS)), np.uint8)
    engine().evaluate(*logits.shape, *(x.ctypes.data for x in (*arrays, out)), threads)
    return out


def run(name: str, mode: str, threads: int) -> None:
    dest = OUT / name
    path = dest / f"{mode}_rank2.npy"
    if path.exists():
        return
    start = time.monotonic()
    _, rows, ids, _ = load(name)
    base = (OLD if name in GRAPHS else EXTRA) / name
    reuse = mode == "original" and name in GRAPHS
    fields = base if reuse else dest
    prefix = "test" if reuse else mode
    fitted = []
    for seed in SEEDS:
        fit = json.loads((base / f"fit_{seed}.json").read_text())
        controls = json.loads((base / f"counts_fit_{seed}.json").read_text())
        if fit["name"] != name or fit["seed"] != seed:
            raise ValueError("Unexpected model")
        fitted.append(parameters(fit, controls))
    counts = np.load(fields / f"{prefix}_counts.npy", "r")
    logits = [np.load(fields / f"{prefix}_logits_{s}.npy", "r") for s in SEEDS]
    flow, age = [np.load(dest / f"{k}.npy", "r") for k in ("test_flow", "age")]
    old_width = ids.shape[1]
    if (
        age.shape != (len(rows), old_width + 100)
        or flow.shape != (*age.shape, 3)
        or counts.shape != (len(rows), old_width if mode == "original" else 101, 3)
        or any(z.shape != counts.shape[:2] for z in logits)
    ):
        raise ValueError("Wrong panel layout")
    tmp = path.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(rows), 5, len(KEYS)))
    for i in range(0, len(rows), 32768):
        sl = slice(i, i + 32768)

        def select(data: np.ndarray) -> np.ndarray:
            if mode == "original":
                return np.ascontiguousarray(data[sl, :old_width])
            return np.concatenate((data[sl, :1], data[sl, old_width:]), axis=1)

        f, a = select(flow), select(age)
        if not (np.isfinite(f).all() and np.isfinite(a).all() and np.isfinite(counts[sl]).all()):
            raise ValueError("Nonfinite test data")
        for s, z in enumerate(logits):
            if not np.isfinite(z[sl]).all():
                raise ValueError("Nonfinite logits")
            out[sl, s] = rank(f, a, counts[sl], z[sl], *fitted[s], threads)
        if i % 524288 == 0:
            print(name, mode, i, len(rows), time.monotonic() - start, flush=True)
    if mode == "original":
        pos = original_positions(name, rows)
        for s in SEEDS:
            previous = np.concatenate(
                [np.load(base / f"{k}_rr_{s}.npy") for k in ("test", "counts")]
            ).T
            np.testing.assert_array_equal(2.0 / out[pos, s], previous)
    out.flush()
    del out
    tmp.replace(path)
    print(name, mode, "verified", len(rows), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    for graph in args.graphs:
        for kind in MODES if args.mode == "both" else (args.mode,):
            run(graph, kind, args.threads)
