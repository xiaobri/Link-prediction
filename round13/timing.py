"""Time the packed cache separately from online aggregation on identical GPU lists."""
import argparse
import time

import numpy as np
import torch

from round5.run import normalize
from round10.run import init_device
from round12.timing import BATCH, ROWS
from round13.evaluate import fitted
from round13.model import pack
from round13.train import OUT, SEQ, panel

MODES = ("fixed", "sum8", "mean8", "pack_mean8")


@torch.inference_mode()
def benchmark(name: str) -> None:
    nets = {key: fitted(name, key, 0) for key in MODES[:3]}
    _, mean, scale = nets["fixed"]
    for _, mu, sc in nets.values():
        torch.testing.assert_close(mu, mean, rtol=0, atol=0)
        torch.testing.assert_close(sc, scale, rtol=0, atol=0)
    features, records = panel(name, "test", False)
    idx = torch.linspace(0, len(features)-1, ROWS, dtype=torch.float64).round().long()
    x, raw = features[idx].cuda(), records[idx].cuda()
    packed = pack(raw)
    torch.testing.assert_close(packed.float(), raw.float().sum(-2), atol=0, rtol=0)
    print(name, torch.cuda.get_device_name(), torch.__version__, "batch", BATCH,
          "bytes per candidate", raw[0, 0].nbytes, packed[0, 0].nbytes)

    def measure(mode: str) -> float:
        online = mode == "pack_mean8"
        model = nets["mean8" if online else mode][0]
        data = raw if mode == "fixed" or online else packed
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0, ROWS, BATCH):
            sl = slice(i, i+BATCH)
            result = model(normalize(x[sl], mean, scale), pack(data[sl]) if online else data[sl])
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not result.isfinite().all():
            raise ValueError("Nonfinite scores")
        return seconds

    elapsed = np.empty((32, len(MODES)))
    for rep in range(-8, len(elapsed)):
        for idx in np.roll(np.arange(len(MODES)), rep):
            duration = measure(MODES[idx])
            if rep >= 0:
                elapsed[rep, idx] = duration
    np.save(OUT / name / "timing_seconds.npy", elapsed)
    for col, key in enumerate(MODES):
        t = elapsed[:, col]
        print(key, "queries/s", round(ROWS / np.median(t)),
              "paired ratios", np.quantile(elapsed[:, 0]/t, [.25, .5, .75]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=SEQ)
    init_device()
    for graph in parser.parse_args().graphs:
        benchmark(graph)
