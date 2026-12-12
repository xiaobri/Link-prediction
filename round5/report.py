"""Five independent runs. Paired block intervals compare only local variants."""
import argparse

import numpy as np

from round5.data import OUT, boundaries

VARIANTS = ("basic", "full", "reply")


def interval(delta: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Resample six-hour blocks of paired, seed-averaged differences."""
    blocks = (times - times[0]) // 21600
    count = np.bincount(blocks)
    sums = np.bincount(blocks, weights=delta)
    select = np.random.default_rng(1729).integers(len(count), size=(10000, len(count)))
    weights = count[select].sum(1)
    return np.quantile(sums[select].sum(1)[weights > 0] / weights[weights > 0], [.025, .975])


def summarize(split: str) -> None:
    e = np.load(OUT / "events.npy")
    a, b = boundaries(e[:, 2])
    times = e[a:b, 2] if split == "val" else e[b:, 2]
    rr = {}
    for v in VARIANTS:
        scores = np.stack([np.load(OUT / f"{v}_{seed}_20_{split}.npy") for seed in range(5)])
        if scores.shape != (5, len(times)) or not np.all((scores > 0) & (scores <= 1)):
            raise ValueError("Expected five complete runs")
        means = scores.mean(1)
        print(split, v, "seeds", means, "mean", means.mean(), "sd", means.std(ddof=1),
              "hits@1,3,10", [float((scores >= 1/k).mean()) for k in (1, 3, 10)])
        rr[v] = scores.mean(0)
    for left, right in (("full", "basic"), ("reply", "full"), ("reply", "basic")):
        delta = rr[left] - rr[right]
        print(left, "minus", right, delta.mean(), "block interval", interval(delta, times))
    x = np.load(OUT / f"{split}.npy", mmap_mode="r")
    seen = x[:, 0, 26].astype(bool)
    same = x[:, 0, 27].astype(bool)
    for group, mask in (("repeat last", same), ("return", seen & ~same), ("new", ~seen)):
        print(group, mask.sum(), {v: float(r[mask].mean()) for v, r in rr.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=["val", "test"])
    for panel in parser.parse_args().splits:
        summarize(panel)
