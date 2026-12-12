"""Report validation only after retraining without the two sets of path features."""
import numpy as np

from round7.data import SIZES, folder as prior
from round7.report import interval
from round8.flight import novelty
from round8.prepare import folder
from round8.run import SEEDS


def report(name: str) -> None:
    root, old = folder(name), prior(name)
    mult = np.load(old / "val_mult.npy").astype(np.float64)
    rows = np.load(old / "val_rows.npy")
    events = np.load(old / "events.npy", mmap_mode="r")
    times = events[rows, 2].astype(np.int64)
    blocks = ((times - times[0]) // 21600 if name == "coin"
              else (times - times[0] + 43200) // 86400)
    masks = {"all": np.ones(len(mult), dtype=bool)}
    if name == "flight":
        first, reverse, _ = novelty(events, rows)
        masks.update(first=first, repeat=~first, both_new=first & ~reverse)
    ranks = {}
    for variant in ("without_paths", "adaptive"):
        r = np.stack([np.load(root / f"{variant}_{seed}_val.npy") for seed in SEEDS])
        if r.shape != (len(SEEDS), len(mult)) or not np.all((r > 0) & (r <= 1)):
            raise ValueError(f"Invalid ranks for {name} {variant}")
        ranks[variant] = r
    for label, mask in masks.items():
        w = mult[mask]
        print(name, label, int(w.sum()), "events")
        for variant, r in ranks.items():
            s = np.average(r[:, mask], axis=1, weights=w)
            print(variant, "MRR", s.mean(), "sd", s.std(ddof=1))
        d = (ranks["adaptive"][:, mask] - ranks["without_paths"][:, mask]).mean(0)
        print("gain", np.average(d, weights=w), "interval", interval(d, blocks[mask], w))


if __name__ == "__main__":
    for graph in SIZES:
        report(graph)
