"""Check column 33 at real timestamp boundaries independently of the prefix algorithm."""
import argparse

import numpy as np

from round7.data import SIZES
from round8.prepare import folder
from round12.online import FIELD
from round12.scaler import load_scaler, timestamps


def audit(name: str) -> None:
    starts, stats = load_scaler(name)
    history, stream = [np.load(folder(name) / f"{s}_x.npy", mmap_mode="r")[:, :, FIELD]
                       for s in ("val", "test")]
    past, times = (timestamps(name, s) for s in ("val", "test"))
    if past.max() >= times.min():
        raise ValueError("Overlapping validation and test periods")
    # Direct two-pass reference for the originally distorted feature. No labels.
    x = np.concatenate([history, stream]).astype(np.float64)
    for idx in (0, len(starts)//2, len(starts)-1):
        count = len(history) + np.count_nonzero(times < times[starts[idx]])
        previous = x[:count]
        expected = [previous.mean(), 1/max(.04, previous.std(ddof=1))]
        np.testing.assert_allclose(stats[idx, :, FIELD], expected, rtol=1e-6, atol=1e-7)
        print(name, idx, count, "earlier lists, field 33 mean, inverse SD", *expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=SIZES)
    for graph in parser.parse_args().targets:
        audit(graph)
