"""Regenerate frozen Sum8 test inputs on the common historical candidate lists."""

import argparse
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from round16.protocol import OUT, PUBLISHED, SMALL, TGB, load


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    source = Path(__file__).parent
    bodies = []
    for namespace, path, point in (
        ("base", "round7/sparse.cpp", "enum Task"),
        ("history", "round8/memory.cpp", "constexpr int LEN"),
        ("records", "round9/paths.cpp", "constexpr int HISTORY"),
    ):
        text = (source.parent / path).read_text()
        text = text[text.index(point) : text.index("void replay(")]
        if namespace == "base":
            # No graph uses the old task-specific columns 32-63. All fields
            # through 31 are task independent, including the prefix counters.
            text = (
                text[: text.index("// Fixed earlier prefix")] + text[text.index("struct Clock") :]
            )
            last = "f[31]=b.recent[0]==u;"
            text = text[: text.index(last) + len(last)] + "\n    }\n};\n"
        bodies.append("namespace " + namespace + " {\nusing namespace std;\n" + text + "}\n")
    headers = (
        "algorithm",
        "array",
        "cmath",
        "cstdint",
        "cstdio",
        "deque",
        "immintrin.h",
        "omp.h",
        "unordered_map",
        "vector",
    )
    code = "".join(f"#include <{h}>\n" for h in headers) + "".join(bodies)
    code += (source / "replay.cpp").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "replay.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-march=native",
                "-ffp-contract=fast",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                "-",
                "-o",
                str(path),
            ],
            check=True,
            input=code,
            text=True,
        )
        lib = ct.CDLL(str(path))
    lib.fill.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
    ]
    lib.fill.restype = ct.c_int
    return lib


def replay(
    events: np.ndarray,
    weights: np.ndarray,
    cut: int,
    rows: np.ndarray,
    ids: np.ndarray,
    output: np.ndarray,
    threads: int,
) -> None:
    if (
        events.dtype != np.int32
        or events.ndim != 2
        or events.shape[1] != 3
        or events.min() < 0
        or np.any(np.diff(events[:, 2]) < 0)
        or weights.shape != (len(events),)
        or weights.dtype != np.float32
        or not 0 < cut < len(events)
        or rows.dtype != np.int64
        or rows.ndim != 1
        or rows.min() < cut
        or rows.max() >= len(events)
        or np.any(np.diff(events[rows, 2]) < 0)
        or ids.dtype != np.int32
        or ids.ndim != 2
        or len(ids) != len(rows)
        or ids.min() < 0
        or not np.array_equal(ids[:, 0], events[rows, 1])
        or threads < 1
        or output.shape != (*ids.shape, 144)
        or output.dtype != np.float16
        or not output.flags.writeable
        or not all(x.flags.c_contiguous for x in (events, weights, rows, ids, output))
    ):
        raise ValueError("Invalid replay input")
    nodes = int(max(events[:, :2].max(), ids.max())) + 1
    seen = engine().fill(
        events.ctypes.data,
        len(events),
        weights.ctypes.data,
        nodes,
        cut,
        rows.ctypes.data,
        ids.ctypes.data,
        *ids.shape,
        output.ctypes.data,
        threads,
    )
    if seen != np.searchsorted(events[:, 2], events[rows[-1], 2]):
        raise ValueError("Wrong history cutoff")


def train_end(name: str, events: np.ndarray) -> int:
    if name in TGB:
        from round5.data import boundaries

        return boundaries(events[:, 2])[0]
    if name in ("Flickr", "YouTube"):
        import pandas as pd
        from round11.prepare import split_bounds

        labels = pd.read_csv(OUT.parents[1] / f"data/seq/{name}.csv", usecols=["split"])
        return split_bounds(events, labels["split"].to_numpy())[0]
    return json.loads((OUT.parent / f"round13/{name}/data_test.json").read_text())["cut"]


def build(name: str, threads: int, part: int, parts: int) -> None:
    dest = OUT / name
    start = time.monotonic()
    events, rows, _, _ = load(name)
    lo, hi = len(rows) * part // parts, len(rows) * (part + 1) // parts
    final = dest / f"uniform_x_{lo}_{hi}.npy"
    if final.exists():
        return
    weights = np.load(OUT.parent / f"round7/{name}/weights.npy", mmap_mode="r")
    ids = np.load(dest / "uniform_ids.npy", mmap_mode="r")[lo:hi]
    cut = train_end(name, events)
    temp = final.with_suffix(".tmp.npy")
    output = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(*ids.shape, 144))
    print(name, "test rows", lo, hi, "training cutoff", cut, flush=True)
    replay(events, weights, cut, rows[lo:hi], ids, output, threads)
    ref = np.load(OUT.parent / f"round8/{name}/test_x.npy", mmap_mode="r")
    raw = np.load(OUT.parent / f"round10/{name}/test_paths.npy", mmap_mode="r")
    index = np.linspace(0, len(output) - 1, min(4096, len(output)), dtype=int)
    np.testing.assert_array_equal(output[index, 0, :128], ref[index + lo, 0])
    np.testing.assert_array_equal(output[index, 0, 128:], raw[index + lo, 0].sum(axis=-2))
    output.flush()
    del output
    temp.replace(final)
    print(name, "verified", lo, hi, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=[g for g in PUBLISHED if g not in SMALL])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("Invalid part index")
    for graph in args.graphs:
        build(graph, args.threads, args.part, args.parts)
