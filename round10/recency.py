"""Evaluate the latest directed interaction time with no fitting or calibration."""
import numpy as np

from round5.data import ROOT, boundaries
from round7.data import SIZES, folder
from round7.run import metrics
from round10._recency import latest


def evaluate(name: str) -> float:
    root = folder(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / "test_rows.npy", mmap_mode="r")
    ids = np.load(root / "test_ids.npy", mmap_mode="r")
    mult = np.load(root / "test_mult.npy", mmap_mode="r")
    _, start = boundaries(events[:, 2])
    if (rows.ndim != 1 or not len(rows) or rows.min() < start or rows.max() >= len(events)
            or mult.shape != rows.shape or mult.dtype.kind not in "iu" or mult.min() < 1
            or mult.sum() != len(events) - start or ids.shape != (len(rows), SIZES[name] + 1)):
        raise ValueError(f"Invalid test panel for {name}")
    np.testing.assert_array_equal(events[rows, 1], ids[:, 0])
    # Keep timestamps as int32. Adjacent Unix seconds can coincide in float32.
    scores = latest(events, rows, ids)
    rr = np.empty(len(rows), np.float64)
    for i in range(0, len(rows), 8192):
        sl = slice(i, i + 8192)
        rr[sl] = metrics(name, scores[sl], mult[sl])
    seen = scores[:, 0] >= 0
    result = float(np.average(rr, weights=mult))
    print(name, f"queries={len(rows)} events={mult.sum()} MRR={result:.9f}")
    for label, mask in (("first", ~seen), ("repeat", seen)):
        if mask.any():
            print(name, label, f"events={mult[mask].sum()}",
                  f"MRR={np.average(rr[mask], weights=mult[mask]):.9f}")
    out = ROOT / "runs/round10" / name
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "recency_test.tmp.npy"
    np.save(tmp, rr)
    tmp.replace(out / "recency_test.npy")
    return result


if __name__ == "__main__":
    results = [evaluate(name) for name in SIZES]
    print("recency test macro", f"MRR={np.mean(results):.9f}")
