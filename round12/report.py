"""Compute the extended matrix and paired diagnostics from saved reciprocal ranks."""
import argparse

import numpy as np

from round7.data import SIZES
from round8.run import SEEDS
from round9.report import subsets
from round10.report import calendar
from round11.report import display, estimates, read
from round11.train import NEW, OUT as FITS, WIDE, WIDTHS
from round12.neighbors import GRAPH
from round12.online import controls
from round12.scaler import OUT

MODELS = ("base", "pooled", "paths", "fixed", "rerank")
PAIRS = ((1, 0), (2, 0), (2, 1), (3, 2), (4, 3), (4, 2))
TARGETS = {"single": NEW, "transfer": tuple(SIZES), "online": tuple(SIZES), "mixer": (GRAPH,)}


def design(action: str, name: str) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...]]:
    if name not in TARGETS[action]:
        raise ValueError("Wrong target for comparison")
    if action == "mixer":
        return ("plain", "pooled", "paths"), PAIRS[:3]
    if action == "online":
        names = ("recency", "rerank", "seen_first", "online", "online_seen")
        pairs = ((1, 0), (2, 1), (3, 1), (3, 0), (4, 3), (4, 0), (4, 2))
        for mode in controls(name)[1:]:
            i = len(names)
            names += (mode, mode+"_seen")
            pairs += ((i, 1), (i, 0), (i+1, i), (i+1, 0))
        return names, pairs
    if action == "transfer":
        return MODELS + ("recency",), PAIRS + tuple((i, 5) for i in range(5))
    return MODELS, PAIRS


def load_ranks(action: str, name: str, method: str, n: int) -> np.ndarray:
    width = WIDTHS[name]
    if method == "recency":
        baseline = read(WIDE / name / "recency_test.npy", n, width)
        return np.broadcast_to(baseline, (len(SEEDS), n))
    root, prefix = FITS, f"{action}_{method}"
    if action == "mixer":
        root = OUT
    if action == "online":
        if method == "rerank":
            prefix = "transfer_rerank"
        elif method == "seen_first":
            prefix = method
        else:
            root, prefix = OUT, method
    return np.stack([read(root / name / f"{prefix}_{s}_test.npy", n, width) for s in SEEDS])


def report(action: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    names, pairs = design(action, name)
    blocks, mult = calendar(name, "test")
    data = {key: load_ranks(action, name, key, len(mult)) for key in names}
    masks = {"all": np.ones(len(mult), bool)}
    if name in SIZES:
        groups = subsets(name, "test")
        masks.update(first=groups["first"], repeat=groups["repeat"])
    if action == "online":
        for key in ("source", *controls(name)):
            rates = np.load(OUT / name / f"{key}_clipping.npy")
            print(name, key, "clipping mean/any/32/33", rates[:-1].mean(), rates[-1], *rates[32:34])
        for model, seen in (("rerank", "seen_first"), *((m, m+"_seen") for m in controls(name))):
            delta = data[seen] - data[model]
            if np.any(delta[:, masks["first"]] > 0) or np.any(delta[:, masks["repeat"]] < 0):
                raise ValueError("Seen changed ranks in the wrong direction")

    parts = {}
    for group, mask in masks.items():
        print(action, name, group, "events", int(mult[mask].sum()))
        values = np.stack([rr[:, mask] for rr in data.values()])
        means, samples = estimates(values, mult[mask], blocks[mask], tuple(WIDTHS).index(name), pairs)
        del values
        display(names, means, samples, pairs)
        parts[group] = means * (mult[mask].sum() / mult.sum())
        if group == "all":
            overall = means, samples
    if name in SIZES:
        np.testing.assert_allclose(parts["first"]+parts["repeat"], parts["all"], rtol=0, atol=1e-12)
    return overall


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=TARGETS)
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()
    results = {g: report(args.action, g) for g in args.targets or TARGETS[args.action]}
    if args.action == "transfer" and set(results) == set(SIZES):
        print("transfer macro")
        labels, contrasts = design("transfer", "review")
        mean, draws = [np.mean(x, axis=0) for x in zip(*results.values(), strict=True)]
        display(labels, mean, draws, contrasts)
