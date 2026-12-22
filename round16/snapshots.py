"""Independent SciPy checks of complete CPU panels at fixed test positions."""

import argparse
import json
import time

import numpy as np

from round13.ppr import CONFIGS
from round15.audit import reference
from round15.extension import SMALL, for_diffusion
from round15.flow import GRAPHS
from round16.protocol import OUT, cutoffs, load


def snapshots(name: str, wait: bool = False) -> None:
    events, rows, ids, _ = load(name)
    root = OUT / name
    novel = np.load(root / "uniform_ids.npy", "r")
    data, cfg = (events, CONFIGS[name]) if name in GRAPHS else for_diffusion(name, events)
    batches = cutoffs(data[:, 2], int(rows[0]), 2048) if name == "Taobao" else None
    checked = []
    for i in (0, len(rows) // 2, len(rows) - 1):
        pos = rows[i]
        joint = np.r_[ids[i], novel[i, 1:]]
        stamp = int(data[pos, 2])
        strict = reference(data, pos, joint, cfg)
        batch = None
        if batches is not None:
            cutoff = batches[i]
            if cutoff == stamp:
                batch = strict[: len(ids[i])]
            else:
                # Insert a virtual query at the batch start without changing any edge time.
                k = int(np.searchsorted(data[:, 2], cutoff))
                query = data[pos].copy()
                query[2] = cutoff
                batch = reference(np.vstack((data[:k], query)), k, ids[i], cfg)
        checked.append((i, strict, batch))
        print(name, "prepared", i, flush=True)
    if wait:
        while not (root / "test_flow.npy").exists() or (
            batches is not None and not (root / "paper_flow.npy").exists()
        ):
            time.sleep(15)
    f = np.load(root / "test_flow.npy", "r")
    report = []
    for i, strict, batch in checked:
        np.testing.assert_allclose(f[i], strict, rtol=1e-9, atol=1e-30)
        record = dict(index=i, strict_error=float(np.abs(f[i] - strict).max()))
        if batch is not None:
            result = np.load(root / "paper_flow.npy", "r")[i]
            np.testing.assert_allclose(result, batch, rtol=1e-9, atol=1e-30)
            record["batch_error"] = float(np.abs(result - batch).max())
        report.append(record)
    print(name, report, flush=True)
    (root / "snapshots.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=(*GRAPHS, *SMALL, "Taobao"))
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    for graph in args.graphs:
        snapshots(graph, args.wait)
