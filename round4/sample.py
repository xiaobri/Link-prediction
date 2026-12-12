"""Chronological negative sampling. No test metadata is used to compute historical densities."""
import numpy as np

from round4.config import PURE


class CandidatePool:
    def __init__(self, e: np.ndarray):
        self.e = e
        dest, first_row = np.unique(e[:,1], return_index=True)
        order = np.argsort(first_row)
        self.dest = dest[order]
        self.arrival = e[first_row[order],2]
        self.first = np.full(e[:,1].max()+1, np.iinfo(np.int32).max, np.int32)
        self.first[self.dest] = self.arrival
        self.width = int(e[:,:2].max())+1
        self.ordered = np.lexsort((e[:,0],e[:,2]))
        self.tu = e[self.ordered,2].astype(np.int64)*self.width + e[self.ordered,0]


def recent_start(end: np.ndarray) -> np.ndarray:
    return end - np.maximum(end // 20, 1)


class Pool(CandidatePool):
    def __init__(self, events: np.ndarray):
        super().__init__(events)
        self.by_source = np.argsort(events[:, 0], kind="stable")
        self.src_offsets = np.r_[0, np.cumsum(np.bincount(events[:, 0], minlength=self.width))]

    def queries(self, low: float, high: float, n: int, seed: int, skip: int | None = None) -> np.ndarray:
        e = self.e
        mask = (e[:, 2] > low) & (e[:, 2] <= high) & (e[:, 0] != e[:, 1])
        rows = np.flatnonzero(mask & (self.first[e[:, 1]] < e[:, 2]))
        if int(e[:, 2].max() + 1) * self.width**2 >= 2**63:
            raise ValueError("triplet identifier overflow")
        key = (e[rows, 2].astype(np.int64) * self.width + e[rows, 0]) * self.width + e[rows, 1]
        rows = rows[np.unique(key, return_index=True)[1]]
        if skip is not None:
            previous = np.random.default_rng(skip).choice(rows, n, replace=False)
            rows = rows[~np.isin(rows, previous)]
        return np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))

    def sample_lists(self, rows: np.ndarray, n: int, seed: int, mode: str) -> tuple:
        """Positive first for the training loss. At test all scoring uses shuffled columns."""
        e = self.e
        rng = np.random.default_rng(seed)
        cand = np.empty((len(rows), n), np.int32)
        cand[:, 0] = e[rows, 1]
        keys = e[rows, 2].astype(np.int64) * self.width + e[rows, 0]
        left, right = np.searchsorted(self.tu, keys), np.searchsorted(self.tu, keys + 1)
        end = np.searchsorted(e[:, 2], e[rows, 2])
        start = recent_start(end)
        support = np.searchsorted(self.arrival, e[rows, 2])
        if mode in PURE:
            weights = np.tile(np.eye(3)[PURE.index(mode)], (len(rows), 1))
        elif mode == "hidden":
            weights = rng.dirichlet(np.ones(3), size=len(rows))
        elif mode == "balanced":
            weights = np.eye(3)[rng.permutation(len(rows)) % 3]
        elif mode in ("sqrt", "neighbors"):
            weights = np.zeros((len(rows), 3))
        else:
            raise ValueError(mode)
        degree = np.zeros(self.width, np.int64)
        cursor = 0
        for i, row in enumerate(rows):
            m, h, r = support[i], end[i], start[i]
            u = e[row, 0]
            blocked = set(e[self.ordered[left[i]:right[i]], 1])
            blocked.add(u)
            assert cand[i, 0] in blocked
            if m - len(blocked) < n and len(set(self.dest[:m]) - blocked) < n - 1:
                raise ValueError(f"Insufficient targets at {row}, {m=}")
            pos = 1
            if mode == "neighbors":
                ids = self.by_source[self.src_offsets[u]:self.src_offsets[u + 1]]
                pool = np.unique(e[ids[:np.searchsorted(ids, h)], 1])
                for v in rng.permutation(pool):
                    if v not in blocked:
                        blocked.add(v)
                        cand[i, pos] = v
                        pos += 1
                        if pos == n or pos > (n - 1) // 2:
                            break
            if mode == "sqrt":
                np.add.at(degree, e[cursor:h, 1], 1)
                cursor = h
            for _ in range(1000):
                if pos == n:
                    break
                size = max(32, (n - pos) * 2)
                if mode == "sqrt":
                    # Propose proportional to d and accept with 1/sqrt(d).
                    size *= 5
                    draw = e[rng.integers(h, size=size), 1]
                    draw = draw[rng.random(size) < 1. / np.sqrt(degree[draw])]
                elif mode == "neighbors":
                    draw = self.dest[rng.integers(m, size=size)]
                else:
                    a, b, c = weights[i]
                    which = rng.random(size)
                    draw = self.dest[rng.integers(m, size=size)]
                    long = (which >= a + .1 * c) & (which < a + b + .1 * c)
                    short = which >= a + b + .1 * c
                    if long.any():
                        draw[long] = e[rng.integers(h, size=long.sum()), 1]
                    if short.any():
                        draw[short] = e[rng.integers(r, h, size=short.sum()), 1]
                for v in draw:
                    if v not in blocked:
                        blocked.add(v)
                        cand[i, pos] = v
                        pos += 1
                        if pos == n:
                            break
            if pos != n:
                raise ValueError("Candidate sampling failed")
        assert (self.first[cand] < e[rows, 2, None]).all()
        return cand, weights.astype(np.float32)
