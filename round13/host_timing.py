"""Time host input, scoring and host return with or without prepacking."""
import argparse
import time

import numpy as np
import torch

from round5.run import normalize
from round10.run import init_device
from round11.train import NEW
from round12.timing import BATCH, ROWS
from round13.evaluate import fitted
from round13.model import pack
from round13.train import OUT, panel

MODES = ("fixed", "inline_sum8", "sum8")


@torch.inference_mode()
def benchmark(name: str) -> None:
    wide, mean, scale = fitted(name, "fixed", 0)
    summed, mu, sc = fitted(name, "sum8", 0)
    torch.testing.assert_close(mean, mu, rtol=0, atol=0)
    torch.testing.assert_close(scale, sc, rtol=0, atol=0)
    features, records = panel(name, "test", False)
    idx = torch.linspace(0, len(features)-1, ROWS, dtype=torch.float64).round().long()
    x, raw = features[idx].pin_memory(), records[idx].pin_memory()
    packed = pack(raw).pin_memory()
    outputs = {k: torch.empty(x.shape[:2], pin_memory=True) for k in MODES}

    def measure(mode: str) -> float:
        net = wide if mode == "fixed" else summed
        data = packed if mode == "sum8" else raw
        out = outputs[mode]
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0, ROWS, BATCH):
            sl = slice(i, i+BATCH)
            batch = x[sl].cuda(non_blocking=True)
            p = data[sl].cuda(non_blocking=True)
            z = net(normalize(batch, mean, scale), pack(p) if mode == "inline_sum8" else p)
            out[sl].copy_(z, non_blocking=True)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    elapsed = np.empty((30, len(MODES)))
    for rep in range(-6, len(elapsed)):
        for col in np.roll(np.arange(len(MODES)), rep):
            duration = measure(MODES[col])
            if rep >= 0:
                elapsed[rep, col] = duration
    torch.testing.assert_close(outputs["sum8"], outputs["inline_sum8"], rtol=0, atol=0)
    for values in outputs.values():
        if not values.isfinite().all():
            raise ValueError("Nonfinite scores")
    np.save(OUT / name / "host_seconds.npy", elapsed)
    print(name, torch.cuda.get_device_name(), torch.__version__, "batch", BATCH)
    for col, key in enumerate(MODES):
        t = elapsed[:, col]
        print(key, "queries/s", round(ROWS / np.median(t)),
              "paired ratios", np.quantile(elapsed[:, 0]/t, [.25, .5, .75]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=NEW)
    init_device()
    for graph in parser.parse_args().graphs:
        benchmark(graph)
