"""CPU scoring for CRAFT graphs and the three previously complete graphs."""

import argparse
import time

import numpy as np

from round13.ppr import CONFIGS
from round15.extension import SMALL, for_diffusion
from round15.flow import GRAPHS, predict
from round16.protocol import OLD, OUT, load


def run(name: str, threads: int) -> None:
    dest = OUT / name
    path = dest / "test_flow.npy"
    if path.exists():
        return
    events, rows, ids, _ = load(name)
    new = np.load(dest / "uniform_ids.npy", mmap_mode="r")
    np.testing.assert_array_equal(new[:, 0], ids[:, 0])
    start = time.monotonic()
    if name in SMALL:
        history, cfg = for_diffusion(name, events)
        result = predict(history, rows, np.column_stack((ids, new[:, 1:])), cfg, threads)
    else:
        original = np.load(OLD / name / "test_flow.npy", mmap_mode="r")
        second = predict(events, rows, new, CONFIGS[name], threads)
        np.testing.assert_array_equal(second[:, 0], original[:, 0])
        result = np.concatenate((original, second[:, 1:]), axis=1)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, result)
    tmp.replace(path)
    print(name, result.shape, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=SMALL + GRAPHS)
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    for graph in args.graphs:
        run(graph, args.threads)
