"""Optional sensitivity analysis when Round 4 query indices are available locally."""
import argparse

import numpy as np

from round5.data import OUT, ROOT, boundaries
from round6.data import DIGESTS, folder


def report(name: str) -> None:
    legacy = {"wiki": "wikipedia", "subreddit": "reddit", "lastfm": "lastfm"}[name]
    old = ROOT / "runs" / "round4" / legacy
    root = OUT if name == "wiki" else folder(name)
    events = np.load(root / "events.npy")
    prior = np.load(old / "events.npy")
    np.testing.assert_array_equal(prior[:, :2]-1, events[:, :2])
    np.testing.assert_array_equal(prior[:, 2] // (500 if name == "subreddit" else 1), events[:, 2])
    panels = ["catalog", "hidden", "neighbors", "uniform", "sqrt"]
    excluded = np.unique(np.concatenate([np.load(old / f"{p}.npz")["rows"] for p in panels]))
    start = boundaries(events[:, 2])[1]
    keep = ~np.isin(np.arange(start, len(events)), excluded)
    print(name, "excluded rows", int((~keep).sum()), "remaining", int(keep.sum()))
    for variant in (["full"] if name == "wiki" else ["transfer", "base", "patterns"]):
        suffix = "_20_test.npy" if name == "wiki" else "_test.npy"
        rr = np.stack([np.load(root / f"{variant}_{i}{suffix}") for i in range(5)])
        mrr = rr[:, keep].mean(1)
        print(variant, mrr.mean(), mrr.std(ddof=1), "minus all", mrr.mean()-rr.mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["wiki", *DIGESTS])
    report(p.parse_args().name)
