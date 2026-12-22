"""Compare full-panel walks with independent SciPy snapshots and TGB-Seq ranks."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from round13.ppr import CONFIGS, reciprocal
from round15.audit import check_moments, reference
from round16.medium import NAMES
from round16.protocol import EXTRA, OUT, cutoffs, load


def snapshots(name: str, paper: bool, prepare: bool = False) -> None:
    if name not in NAMES or (paper and name != "Yelp"):
        raise ValueError("Unknown medium graph or invalid protocol")
    events, rows, original, mult = load(name)
    if not np.all(mult == 1):
        raise ValueError("Expected unit event weights")
    dest = OUT / name
    key = "paper" if paper else "test"
    config = CONFIGS[name]
    width = original.shape[1]
    indices = np.array([0, len(rows)//2, len(rows)-1])
    times = events[rows[indices], 2]
    ids = original[indices]
    uniform = None
    if paper:
        times = cutoffs(np.ascontiguousarray(events[:, 2]), int(rows[0]), 2048)[indices]
    else:
        uniform = np.load(dest / "uniform_ids.npy", "r")
        np.testing.assert_array_equal(original[:, 0], uniform[:, 0])
        ids = np.column_stack((ids, uniform[indices, 1:]))
    # References are independent of the CUDA implementation and can be computed
    # before the full run finishes. Bind the cache to the inputs and audit code.
    digest = hashlib.sha256(repr(config).encode())
    for x in (events, rows, ids, times):
        digest.update(x)
    for code in (Path(__file__), Path(__file__).parents[1] / "round15/audit.py"):
        digest.update(code.read_bytes())
    path = dest / f"{key}_reference_{digest.hexdigest()}.npy"
    if not path.exists():
        expected = []
        for i, t, candidates in zip(indices, times, ids, strict=True):
            stop = int(np.searchsorted(events[:, 2], t))
            query = events[rows[i]].copy()
            query[2] = t
            panel = np.vstack((events[:stop], query))
            expected.append(reference(panel, stop, candidates, config))
            print(name, key, "prepared reference", i, stop, flush=True)
        temporary = path.with_suffix(".tmp.npy")
        np.save(temporary, np.stack(expected))
        temporary.replace(path)
    if prepare:
        return

    from tgb_seq.LinkPred.evaluator import Evaluator
    flow = np.load(dest / f"{key}_flow.npy", "r")
    if flow.shape != (len(rows), ids.shape[1], 3) or flow.dtype != np.float64:
        raise ValueError("Incomplete flow array")
    expected = np.load(path)
    np.testing.assert_allclose(flow[indices], expected, rtol=1e-10, atol=1e-50)
    print(name, key, "reference differences", np.abs(flow[indices]-expected).max(axis=(0, 1)),
          flush=True)
    if not paper:
        old = EXTRA / name
        idx = np.load(old / "test_indices.npy")
        if idx.shape != (4096,):
            raise ValueError("Incomplete previous sample")
        np.testing.assert_array_equal(rows[idx], np.load(old / "test_rows.npy"))
        np.testing.assert_array_equal(original[idx], np.load(old / "test_ids.npy"))
        previous = np.load(old / "test_flow.npy")
        actual = flow[idx, :width]
        np.testing.assert_allclose(actual, previous, rtol=1e-10, atol=1e-50)
        np.testing.assert_array_equal(reciprocal(actual[..., 0]), reciprocal(previous[..., 0]))
        print(name, key, "verified prior ranks", len(idx), flush=True)

    totals = np.zeros(1 if paper else 2)
    evaluator = Evaluator()
    for i in range(0, len(rows), 8192):
        sl = slice(i, i+8192)
        source = events[rows[sl], :1]
        panels = [(flow[sl, :width, 0], original[sl])]
        if uniform is not None:
            combined = np.column_stack((original[sl], uniform[sl, 1:]))
            panels.append((np.column_stack((flow[sl, :1, 0], flow[sl, width:, 0])), uniform[sl]))
        else:
            combined = original[sl]
        check_moments(flow[sl], config.restart * (source == combined))
        for k, (scores, candidates) in enumerate(panels):
            if not np.array_equal(candidates[:, 0], events[rows[sl], 1]):
                raise ValueError("Mismatched positive candidates")
            rr = reciprocal(scores)
            official = evaluator.eval(scores[:, 0], scores[:, 1:])
            np.testing.assert_array_equal(rr.astype(np.float32), official)
            totals[k] += rr.sum()
    print(name, key, len(rows), "MRR", (totals/len(rows)).tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    snapshots(args.name, args.paper, args.prepare)
