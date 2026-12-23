"""Audit both round 16 panels and label directed pairs using strict history."""

import argparse
import json

import numpy as np

from round7.audit import pair_keys
from round15.validation import save
from round16.protocol import PUBLISHED, SEED, digest, load
from round17 import OUT, PREVIOUS


def repeated(events: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """An earlier occurrence at the same timestamp never makes a pair repeated."""
    if (events.ndim != 2 or events.shape[1] != 3 or rows.ndim != 1 or not len(rows)
            or rows.min() < 0 or rows.max() >= len(events)
            or np.any(events[1:, 2] < events[:-1, 2])):
        raise ValueError("Invalid query positions or nonchronological event stream")
    keys = pair_keys(events[:, 0], events[:, 1])
    pairs, first = np.unique(keys, return_index=True)
    earliest = first[np.searchsorted(pairs, keys[rows])]
    return events[earliest, 2] < events[rows, 2]


def run(name: str) -> None:
    events, rows, original, mult = load(name)
    previous = PREVIOUS / name
    uniform = np.load(previous / "uniform_ids.npy", "r")
    meta = json.loads((previous / "uniform.json").read_text())
    if (uniform.shape != (len(rows), 101) or uniform.dtype != np.int32
            or not np.array_equal(uniform[:, 0], original[:, 0])
            or meta != dict(name=name, seed=SEED, negatives=100, events=int(mult.sum()),
                            queries=len(rows), history=digest(events), rows=digest(rows),
                            original=digest(original), ids=digest(uniform))):
        raise ValueError(f"Round 16 input fingerprint mismatch on {name}")
    mask = repeated(events, rows)
    dest = OUT / name
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "repeat.npy", mask)
    print(name, "first", int(mult[~mask].sum()), "repeat", int(mult[mask].sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    for graph in parser.parse_args().graphs:
        run(graph)
