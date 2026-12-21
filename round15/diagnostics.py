"""Post hoc checks of certificate roundoff, source restarts and time concentration."""
import numpy as np

from round15.experiment import save_json
from round15.extension import load_panel
from round15.flow import GRAPHS, OUT
from round15.report import ALL, KEYS, SEEDS, blocks, destination


def diagnostic(name: str) -> dict:
    root = destination(name)
    flow = np.load(root / "test_flow.npy", mmap_mode="r")
    protected = np.load(root / "certified.npy")
    if name in GRAPHS:
        original = OUT.parent / "round7" / name
        ids = np.load(original / "test_ids.npy", mmap_mode="r")
        events = np.load(original / "events.npy", mmap_mode="r")
        rows = np.load(original / "test_rows.npy", mmap_mode="r")
    else:
        events, rows, ids = load_panel(name, "test")
    src = events[rows, 0]
    contains = (ids == src[:, None]).any(axis=1)
    leader = np.empty_like(src)
    robust = np.empty_like(protected)
    for i in range(0, len(rows), 8192):
        sl = slice(i, i + 8192)
        score, maximum = flow[sl, :, 0], flow[sl, :, 1]
        r = np.arange(len(score))
        idx = score.argmax(1)
        leader[sl] = ids[sl][r, idx]
        second = np.partition(score, -2, axis=1)[:, -2]
        remaining = (score[r, idx] - maximum[r, idx]) - second
        np.testing.assert_array_equal(remaining > 0, protected[sl])
        robust[sl] = remaining > 1e-12 * score[r, idx]

    ranks = np.stack([np.load(root / f"test_rr_{s}.npy") for s in SEEDS]).mean(0)
    base, equal, switch, flow_rr, cal = (ranks[KEYS.index(k)] for k in
                                        ("ppr", "equal", "protected_switch", "flow", "calibration"))
    counts = np.unique(blocks(name), return_counts=True)[1]
    info = dict(n=len(rows), max_block=int(counts.max()), n_blocks=len(counts),
                near_zero=int((protected != robust).sum()),
                switch_change=float((np.where(robust, base, equal) - switch).mean()),
                positive_self=int((ids[:, 0] == src).sum()), certified_count=int(protected.sum()),
                certified_source=int(((leader == src) & protected).sum()))
    for key, take in (("contains_source", contains), ("no_source", ~contains),
                      ("certified", protected), ("uncertified", ~protected)):
        if take.any():
            info[key] = dict(n=int(take.sum()), ppr=float(base[take].mean()),
                             equal=float(equal[take].mean()), flow=float(flow_rr[take].mean()),
                             effect=float((flow_rr[take] - cal[take]).mean()))
    return info


if __name__ == "__main__":
    result = {name: diagnostic(name) for name in ALL}
    save_json(OUT / "diagnostics.json", result)
    for name, row in result.items():
        print(name, row["n_blocks"], row["max_block"], row["near_zero"], row["switch_change"])
