"""Independent, vectorized reconstruction of transitions on the three external graphs."""
import numpy as np

from round4.config import EXTERNAL, ROOT


def prefix_count(keys: np.ndarray, row: np.ndarray, bank: np.ndarray, stride: int) -> np.ndarray:
    left = keys * stride
    return np.searchsorted(bank, left + row[:, None]) - np.searchsorted(bank, left)


def verify(name: str) -> None:
    folder = ROOT / name
    e = np.load(folder / "events.npy")
    x = np.load(folder / "hidden.npy", mmap_mode="r")
    with np.load(folder / "hidden.npz") as panel:
        rows, ts, candidates = panel["rows"], panel["t"], panel["v"]
    n = len(e)
    stride = n + 1
    width = int(e[:, 1].max()) + 1
    # Within a user, find the last row in each previous distinct time bucket.
    order = np.argsort(e[:, 0], kind="stable")
    diff = (np.diff(e[order, 0]) != 0) | (np.diff(e[order, 2]) != 0)
    starts = np.r_[0, np.flatnonzero(diff) + 1]
    group = np.empty(n, np.int64)
    group[order] = np.cumsum(np.r_[True, diff]) - 1
    bucket = np.searchsorted(e[:, 2], ts)
    all_keys = []
    prev = []
    for depth in range(4):
        index = starts[(group - depth).clip(min=0)] - 1
        ix = order[index]
        keep = (index >= 0) & (e[ix, 0] == e[:, 0])
        assert (e[ix[keep], 2] < e[keep, 2]).all()
        old = np.where(keep, e[ix, 1], 0).astype(np.int64)
        prev.append(old[rows])
        key = (old * width + e[:, 1]) * stride + np.arange(n)
        all_keys.append(key[keep])
    first = np.sort(all_keys[0])
    near = np.sort(np.concatenate(all_keys))
    v = candidates.astype(np.int64)
    direct = prefix_count(prev[0][:, None] * width + v, bucket, first, stride)
    np.testing.assert_allclose(np.log1p(direct), x[..., 47], atol=2.e-6)
    fwd = np.zeros_like(v)
    back = np.zeros_like(v)
    for last in prev:
        fwd += prefix_count(last[:, None] * width + v, bucket, near, stride)
        back += prefix_count(v * width + last[:, None], bucket, near, stride)
    np.testing.assert_allclose(np.log1p(fwd), x[..., 51], atol=2.e-6)
    np.testing.assert_allclose(np.log1p(back), x[..., 52], atol=2.e-6)
    print(name, "independent transition counts verified for", v.size, "candidates")


if __name__ == "__main__":
    for dataset in EXTERNAL:
        verify(dataset)
