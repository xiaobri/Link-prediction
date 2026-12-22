"""Score both sets of endpoints with the frozen round-15 trailing-time definition."""

import argparse
import time

import numpy as np

from round15.age import weights
from round15.extension import EXTRA
from round15.flow import GRAPHS
from round16.protocol import OLD, OUT, PUBLISHED, SMALL, load


def original_positions(name: str, rows: np.ndarray) -> np.ndarray:
    if name in GRAPHS:
        return np.arange(len(rows))
    root = EXTRA / name
    if name in SMALL:
        return np.load(root / "test_rows.npy") - rows[0]
    return np.load(root / "test_indices.npy")


def generate(name: str) -> None:
    start = time.monotonic()
    dest = OUT / name
    target = dest / "age.npy"
    if target.exists():
        return
    events, rows, ids, _ = load(name)
    uniform = np.load(dest / "uniform_ids.npy", mmap_mode="r")
    joint = np.column_stack((ids, uniform[:, 1:]))
    ages = weights(events, rows, joint)
    if not np.isfinite(ages).all() or ages.min() < 0 or ages.max() >= 1:
        raise ValueError("Invalid endpoint ages")
    old = (OLD if name in GRAPHS else EXTRA) / name
    pos = original_positions(name, rows)
    np.testing.assert_allclose(
        ages[pos, : ids.shape[1]], np.load(old / "test_age.npy", "r"), rtol=2e-6, atol=1e-7
    )
    temp = target.with_suffix(".tmp.npy")
    np.save(temp, ages)
    temp.replace(target)
    print(name, ages.shape, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    for graph in parser.parse_args().graphs:
        generate(graph)
