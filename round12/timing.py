"""Measure wall-clock throughput for normalized scoring on real GPU-resident panels."""
import argparse
import time

import numpy as np
import torch

from round5.run import normalize
from round10.run import init_device
from round11.train import NEW, load, metadata, panel
from round12.scaler import OUT

METHODS = ("pooled", "paths")
BATCH = 512
ROWS = 8192
WARMUP = 5
REPEATS = 30


@torch.inference_mode()
def benchmark(name: str) -> None:
    nets = [load(metadata("single", name, m, 0, False), "cuda") for m in METHODS]
    for a, b in zip(nets[0][1:], nets[1][1:], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    raw, hints = panel(name, "test", "single", False)
    rows = torch.linspace(0, len(raw)-1, ROWS, dtype=torch.float64).round().long()
    x, p = raw[rows].cuda(), hints[rows].cuda()

    def measure(k: int) -> float:
        net, mean, scale = nets[k]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for offset in range(0, ROWS, BATCH):
            sl = slice(offset, offset+BATCH)
            scores = net(normalize(x[sl], mean, scale), p[sl])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        return elapsed

    elapsed = np.empty((REPEATS, len(nets)))
    for j in range(-WARMUP, REPEATS):
        for k in ((0, 1) if j % 2 == 0 else (1, 0)):
            seconds = measure(k)
            if j >= 0:
                elapsed[j, k] = seconds
    dst = OUT / name
    dst.mkdir(exist_ok=True, parents=True)
    np.save(dst / "timing_seconds.npy", elapsed)
    print(name, "torch", torch.__version__, "GPU", torch.cuda.get_device_name(),
          "batch/queries/candidates/warmup/runs", BATCH, ROWS, x.shape[1], WARMUP, REPEATS)
    for k, method in enumerate(METHODS):
        print(name, method, "ms/query Q1/median/Q3", np.quantile(
            elapsed[:, k]*1000/ROWS, [.25, .5, .75]), "queries/s", ROWS/np.median(elapsed[:, k]))
    print(name, "paired speedup Q1/median/Q3",
          np.quantile(elapsed[:, 1]/elapsed[:, 0], [.25, .5, .75]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=NEW)
    init_device()
    for graph in parser.parse_args().targets:
        benchmark(graph)
