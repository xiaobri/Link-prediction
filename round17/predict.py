"""Score both original and uniform panels with the newly trained Sum8 weights."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from round5.run import normalize
from round8.run import SEEDS
from round10.run import init_device
from round13.model import pack
from round15.flow import GRAPHS
from round16.neural import batches
from round16.protocol import OLD, PUBLISHED, SMALL, load
from round16.rank import MODES
from round17 import OUT, PREVIOUS
from round17.train import checked_split, metadata, restore


def counts_file(name: str, mode: str) -> Path:
    if name in GRAPHS and mode == "original":
        return OLD / name / "test_counts.npy"
    return PREVIOUS / name / f"{mode}_counts.npy"


def test_inputs(name: str, mode: str, total: int):
    if name not in SMALL:
        for sl, x, sums in batches(name, mode, total):
            yield sl, x, sums
        return
    root = OUT / name
    features, paths = (np.load(root / f"{mode}_{k}.npy", "c") for k in ("x", "paths"))
    if features.shape != (total, 101, 128) or paths.shape != (total, 101, 8, 16):
        raise ValueError("Invalid replay panel")
    for i in range(0, total, 2048):
        end = min(i + 2048, total)
        # As in round 16, preserve the GEMM shape even for the final partial batch.
        window = slice(max(0, end - 2048), end)
        yield (slice(i, end), torch.from_numpy(features[window]).cuda(),
               pack(torch.from_numpy(paths[window]).cuda()))


@torch.inference_mode()
def run(name: str, mode: str) -> None:
    start = time.monotonic()
    root = OUT / name
    split = checked_split(root)
    nets = [restore(metadata(name, s, split)) for s in SEEDS]
    _, mean, scale = nets[0]
    for _, mu, sc in nets[1:]:
        torch.testing.assert_close(mu, mean, rtol=0, atol=0)
        torch.testing.assert_close(sc, scale, rtol=0, atol=0)
    _, rows, original, _ = load(name)
    shape = len(rows), (original.shape[1] if mode == "original" else 101)
    repeat = np.load(root / "repeat.npy", "r")
    counts = np.load(counts_file(name, mode), "r")
    if counts.shape != (*shape, 3) or repeat.shape != (len(rows),):
        raise ValueError("Wrong panel size")
    paths = [root / f"{mode}_logits_{s}.npy" for s in SEEDS]
    tmp = [path.with_suffix(".tmp.npy") for path in paths]
    scores = [np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=shape) for p in tmp]
    seen = 0
    for sl, x, sums in test_inputs(name, mode, len(rows)):
        if sl.start != seen or sl.stop <= sl.start:
            raise ValueError("Noncontiguous inference")
        n = sl.stop - sl.start
        # Verify the independent grouping and cached count inputs during replay.
        valid = (sums[-n:, :, :1].float() / 255.).round() / 8.
        history = torch.cat((x[-n:, :, 17:19].float(), valid), dim=-1)
        features = normalize(x, mean, scale)
        z = torch.stack([net(features, sums)[-n:] for net, _, _ in nets]).cpu().numpy()
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite Sum8 scores")
        np.testing.assert_array_equal(history.cpu().numpy(), counts[sl])
        np.testing.assert_array_equal(x[-n:, 0, 21].cpu().numpy(), repeat[sl])
        for output, values in zip(scores, z, strict=True):
            output[sl] = values
        seen = sl.stop
        if sl.start // 500000 < seen // 500000:
            print(name, mode, seen, len(rows), round(time.monotonic()-start, 1), flush=True)
    if seen != len(rows):
        raise ValueError("Incomplete inference")
    for a, temp, path in zip(scores, tmp, paths, strict=True):
        a.flush()
        temp.replace(path)
    print(name, mode, "complete", seen, round(time.monotonic()-start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    args = parser.parse_args()
    init_device()
    for graph in args.graphs:
        for panel in MODES if args.mode == "both" else (args.mode,):
            run(graph, panel)
