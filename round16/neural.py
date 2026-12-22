"""Full-list inference, using the original five checkpoints and their normalization."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from round5.run import normalize
from round8.run import SEEDS
from round10.run import init_device
from round13.evaluate import fitted, ranks_file
from round13.model import pack
from round13.ppr import reciprocal
from round15.flow import GRAPHS
from round16.age import original_positions
from round16.protocol import EXTRA, OUT, PUBLISHED, SMALL, TGB, load


def shards(dest: Path, total: int) -> list[tuple[int, int, Path]]:
    found = sorted(
        (int(p.stem.split("_")[2]), int(p.stem.split("_")[3]), p)
        for p in dest.glob("uniform_x_*_*.npy")
        if ".tmp." not in p.name
    )
    cursor = 0
    for lo, hi, _ in found:
        if lo != cursor or hi <= lo:
            raise ValueError("Overlapping or noncontiguous uniform shards")
        cursor = hi
    if cursor != total:
        raise FileNotFoundError(f"Missing replay data for {dest.name} at {cursor}/{total}")
    return found


def batches(name: str, mode: str, total: int):
    if mode == "original":
        features = np.load(OUT.parent / f"round8/{name}/test_x.npy", "c")
        records = np.load(OUT.parent / f"round10/{name}/test_paths.npy", "c")
        width = features.shape[1]
        block = 2048 if width == 101 else 8192
        if features.shape != (total, width, 128) or records.shape != (total, width, 8, 16):
            raise ValueError("Invalid existing model inputs")
        for i in range(0, total, block):
            sl = slice(i, min(i + block, total))
            yield (
                sl,
                torch.from_numpy(features[sl]).cuda(),
                pack(torch.from_numpy(records[sl]).cuda()),
            )
    else:
        for lo, hi, path in shards(OUT / name, total):
            features = np.load(path, "c")
            if features.shape != (hi - lo, 101, 144) or features.dtype != np.float16:
                raise ValueError("Incomplete uniform inputs")
            for j in range(0, hi - lo, 2048):
                sl = slice(j + lo, min(j + lo + 2048, hi))
                x = torch.from_numpy(features[j : j + 2048]).cuda()
                yield sl, x[..., :128], x[..., 128:]


@torch.inference_mode()
def run(name: str, mode: str) -> None:
    if mode == "original" and name in GRAPHS:
        return
    start = time.monotonic()
    dest = OUT / name
    paths = [dest / f"{mode}_{k}.npy" for k in ("counts", *(f"logits_{s}" for s in SEEDS))]
    if all(p.is_file() for p in paths):
        return
    _, rows, ids, _ = load(name)
    shape = (len(ids), ids.shape[1] if mode == "original" else 101)
    nets = [fitted(name, "sum8", s, local=name in TGB) for s in SEEDS]
    _, mu, scale = nets[0]
    for _, m, sc in nets:
        torch.testing.assert_close(m, mu, rtol=0, atol=0)
        torch.testing.assert_close(sc, scale, rtol=0, atol=0)
    tmp = [p.with_suffix(".tmp.npy") for p in paths]
    counts, *logits = [
        np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=shape if k else (*shape, 3))
        for k, p in enumerate(tmp)
    ]
    ref = [np.load(ranks_file(name, "sum8", s, local=name in TGB), "r") for s in SEEDS]
    seen = 0
    for sl, x, sums in batches(name, mode, len(ids)):
        fields = torch.cat(
            (x[..., 17:19].float(), (sums[..., :1].float() / 255.0).round() / 8.0), dim=-1
        )
        counts[sl] = fields.cpu().numpy()
        inputs = normalize(x, mu, scale)
        scores = torch.stack([net(inputs, sums) for net, _, _ in nets]).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ArithmeticError("Nonfinite neural scores")
        for k, z in enumerate(scores):
            logits[k][sl] = z
            if mode == "original":
                np.testing.assert_array_equal(reciprocal(z), ref[k][sl])
        if sl.start != seen:
            raise ValueError("Noncontiguous inference")
        seen = sl.stop
        if sl.start // 250000 != seen // 250000:
            print(name, mode, seen, time.monotonic() - start, flush=True)
    if seen != len(rows):
        raise ValueError("Incomplete prediction")
    if mode == "original":
        pos = original_positions(name, rows)
        np.testing.assert_array_equal(counts[pos], np.load(EXTRA / name / "test_counts.npy"))
        for s, z in enumerate(logits):
            np.testing.assert_array_equal(z[pos], np.load(EXTRA / name / f"test_logits_{s}.npy"))
    for file, temp, path in zip([counts, *logits], tmp, paths, strict=True):
        file.flush()
        temp.replace(path)
    print(name, mode, "verified", seen, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=[g for g in PUBLISHED if g not in SMALL])
    parser.add_argument("--mode", choices=("original", "uniform", "both"), default="both")
    args = parser.parse_args()
    init_device()
    for graph in args.graphs:
        for mode in ("original", "uniform") if args.mode == "both" else (args.mode,):
            run(graph, mode)
