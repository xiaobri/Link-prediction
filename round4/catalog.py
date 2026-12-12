"""Every eligible past destination, with padding masked before ranking."""
from pathlib import Path

import numpy as np

from round4.stream import Replay
from round4.sample import recent_start


def catalog(path: Path, e: np.ndarray, rows: np.ndarray, unit: float) -> None:
    width = int(e[:, :2].max()) + 1
    assert e[:, 0].max() < e[:, 1].min()
    t = e[rows, 2]
    u = e[rows, 0]
    end = np.searchsorted(e[:, 2], t)
    after = np.searchsorted(e[:, 2], t, side="right")
    docs = np.zeros((2, 384), np.int8)
    state = Replay(width, docs, len(e), unit)
    counts = np.zeros(width, np.int64)
    recent = np.zeros_like(counts)
    n = len(np.unique(e[:, 1]))
    target = np.zeros((len(rows), n), np.int32)
    x = np.zeros((len(rows), n, 54), np.float32)
    last = first = 0
    for i, (h, right, r) in enumerate(zip(end, after, recent_start(end))):
        state.update(e[last:h])
        np.add.at(counts, e[last:h, 1], 1)
        np.add.at(recent, e[last:h, 1], 1)
        np.add.at(recent, e[first:r, 1], -1)
        first, last = r, h
        positive = e[h:right, 1][e[h:right, 0] == u[i]]
        all_v = np.flatnonzero(counts)
        v = np.r_[e[rows[i], 1], np.setdiff1d(all_v, positive)].astype(np.int32)
        assert counts[v[0]] > 0 and len(np.unique(v)) == len(v)
        assert len(v) == 1 + len(all_v) - len(np.intersect1d(all_v, positive))
        target[i, :len(v)] = v
        buf = np.empty((1, len(v), 54), np.float32)
        state.score(u[i:i+1], v[None], int(t[i]), buf)
        x[i, :len(v)] = buf
        x[i, :len(v), 34] = np.log(counts[v] * (len(all_v) / h))
        x[i, :len(v), 35] = np.log(.1 + .9 * recent[v] * (len(all_v) / (h - r)))
    np.save(path / "catalog.npy", x)
    np.savez(path / "catalog.npz", rows=rows, u=u, t=t, v=target)
