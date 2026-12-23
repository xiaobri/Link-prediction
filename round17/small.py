"""Rebuild missing test features for the five small graphs with exact timestamps."""

import argparse

import numpy as np

from round15.small import bounds
from round15.small_fit import clock, replay
from round15.validation import save
from round16.protocol import SMALL, load
from round16.rank import MODES
from round17 import OUT, PREVIOUS


def prepare(name: str) -> None:
    events, rows, original, _ = load(name)
    cut, start = bounds(events)
    if start != rows[0]:
        raise ValueError("Mismatched test boundary")
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    stream, _ = clock(events, name == "Reddit")
    for mode in MODES:
        x_path, p_path = (dest / f"{mode}_{k}.npy" for k in ("x", "paths"))
        if x_path.exists() and p_path.exists():
            continue
        ids = original if mode == "original" else np.load(PREVIOUS / name / "uniform_ids.npy", "r")
        x, raw = replay(stream, rows, ids, cut)
        save(x_path, x)
        save(p_path, raw)
        del x, raw
        print(name, mode, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=SMALL)
    for graph in parser.parse_args().graphs:
        prepare(graph)
