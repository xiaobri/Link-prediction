"""Load TGL's one-based edge table against JODIE and keep exact timestamp groups."""
from round4.config import DATA

import numpy as np
import pandas as pd

PATH = DATA / "jodie"


def table() -> np.ndarray:
    frame = pd.read_csv(PATH / "tgl_reddit.csv")
    np.testing.assert_array_equal(frame.iloc[:, 0].to_numpy(), np.arange(672447))
    data = frame[["src", "dst", "time"]].to_numpy(copy=True)
    data[:, 2] *= 1000.
    np.testing.assert_allclose(data, data.round(), rtol=0, atol=1.e-5)
    a = data.round().astype(np.int64)
    assert np.all(np.diff(a[:, 2]) >= 0)
    return a


def to_events(a: np.ndarray) -> np.ndarray:
    # The full time range in milliseconds exceeds int32. Use 2 ms units, resolving
    # collisions monotonically to preserve the original strict history and ties.
    ts, inv = np.unique(a[:, 2], return_inverse=True)
    steps = np.arange(len(ts))
    encoded = np.maximum.accumulate(ts // 2 - steps) + steps
    assert encoded[-1] < np.iinfo(np.int32).max and (np.diff(encoded) > 0).all()
    out = np.ones((len(a), 4), np.int32)
    out[:, :2] = a[:, :2]
    out[:, 2] = encoded[inv]
    return out
