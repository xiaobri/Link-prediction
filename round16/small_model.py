"""Replay both complete test panels with the five frozen round 15 Sum8 models."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor, nn

from round5.run import normalize
from round8.run import SEEDS
from round11.train import BATCHES, schedule
from round13.model import pack
from round13.train import model_for
from round15.extra_inputs import count_fields
from round15.small import bounds
from round15.small_fit import clock, replay
from round15.validation import save
from round16.protocol import EXTRA, OUT, SMALL, load

BATCH = 2048


def frozen(name: str, events: np.ndarray, end: int,
           device: str) -> tuple[list[nn.Module], Tensor, Tensor]:
    """Verify training schedule, graph, seed, time boundary and normalization."""
    train_times = events[:end, 2]
    cut = int(np.searchsorted(train_times, train_times[int(.6 * end)], side="right"))
    nets = []
    for seed in SEEDS:
        path = EXTRA / name / f"single_sum8_{seed}.pt"
        saved = torch.load(path, map_location=device, weights_only=True)
        meta = schedule("single", name, "sum8", seed, False, (name,))
        meta.update(version=15, packed=True, train_end=end, cut=cut,
                    replace=end-cut < 512 * BATCHES)
        if saved["meta"] != meta or saved["steps"] != (meta["decay_after"], meta["updates"]):
            raise ValueError(f"Incorrect checkpoint for {name}, seed {seed}")
        if not nets:
            mean, scale = saved["mean"], saved["scale"]
        else:
            torch.testing.assert_close(mean, saved["mean"], rtol=0, atol=0)
            torch.testing.assert_close(scale, saved["scale"], rtol=0, atol=0)
        net = model_for("sum8").to(device)
        net.load_state_dict(saved["model"])
        nets.append(net.eval())
    return nets, mean, scale


@torch.inference_mode()
def score(x: np.ndarray, raw: np.ndarray, nets: list[nn.Module], mean: Tensor, scale: Tensor,
          batch: int = BATCH) -> tuple[np.ndarray, np.ndarray]:
    """Keep the original TF32 matrix dimensions, including at the end of the panel."""
    if (batch < 1 or x.dtype != np.float16 or x.shape[1:] != (101, 128) or not len(x)
            or raw.dtype != np.uint8 or raw.shape != (*x.shape[:2], 8, 16)):
        raise ValueError("Invalid replay features or records")
    scores = np.empty((len(nets), *x.shape[:2]), np.float32)
    counts = np.empty((*x.shape[:2], 3), np.float32)
    for i in range(0, len(x), batch):
        end = min(i + batch, len(x))
        # Overlap the previous batch rather than changing the final GEMM shape.
        sl = slice(max(0, end - batch), end)
        features = normalize(torch.from_numpy(x[sl]).to(mean.device), mean, scale)
        paths = pack(torch.from_numpy(raw[sl]).to(mean.device))
        values = torch.stack([net(features, paths) for net in nets])
        scores[:, i:end] = values[:, -(end-i):].cpu().numpy()
        counts[i:end] = count_fields(x[i:end], raw[i:end])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite logits")
    return counts, scores


def audit(name: str, panel: str, rows: np.ndarray, ids: np.ndarray,
          counts: np.ndarray, logits: np.ndarray) -> None:
    """Require exact agreement on old samples and on all shared candidates."""
    if panel == "original":
        root = EXTRA / name
        sampled = np.load(root / "test_rows.npy")
        take = sampled - rows[0]
        if sampled.shape != (4096,) or take.min() < 0 or take.max() >= len(rows):
            raise ValueError("Invalid round 15 sample")
        np.testing.assert_array_equal(rows[take], sampled)
        np.testing.assert_array_equal(ids[take], np.load(root / "test_ids.npy"))
        np.testing.assert_array_equal(counts[take], np.load(root / "test_counts.npy"))
        for seed, z in zip(SEEDS, logits, strict=True):
            np.testing.assert_array_equal(z[take], np.load(root / f"test_logits_{seed}.npy"))
    elif panel == "uniform":
        root = OUT / name
        old = np.load(root / "test_ids.npy", mmap_mode="r")
        base = np.load(root / "original_counts.npy", mmap_mode="r")
        scores = [np.load(root / f"original_logits_{s}.npy", mmap_mode="r") for s in SEEDS]
        np.testing.assert_array_equal(old[:, 0], ids[:, 0])
        for i in range(0, len(rows), BATCH):
            sl = slice(i, i+BATCH)
            r, a, b = shared(old[sl], ids[sl])
            np.testing.assert_array_equal(counts[i+r, b], base[i+r, a])
            for z, ref in zip(logits, scores, strict=True):
                np.testing.assert_array_equal(z[i+r, b], ref[i+r, a])
    else:
        raise ValueError("Unknown candidate panel")


def shared(original: np.ndarray, uniform: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return row and column indices of equal destinations, ordered by row and ID."""
    ids = np.column_stack((original, uniform))
    order = np.argsort(ids, axis=1, kind="stable")
    sorted_ids = np.take_along_axis(ids, order, axis=1)
    r, c = np.nonzero(sorted_ids[:, 1:] == sorted_ids[:, :-1])
    a = order[r, c]
    b = order[r, c+1] - original.shape[1]
    if np.any(a >= original.shape[1]) or np.any(b < 0):
        raise ValueError("Expected distinct candidates within each small-graph panel")
    return r, a, b


def export(root: Path, panel: str, counts: np.ndarray, scores: np.ndarray) -> None:
    outputs = {"counts": counts}
    outputs.update({f"logits_{s}": z for s, z in zip(SEEDS, scores, strict=True)})
    for key, data in outputs.items():
        path = root / f"{panel}_{key}.npy"
        if path.exists():
            np.testing.assert_array_equal(np.load(path, mmap_mode="r"), data)
        else:
            save(path, data)


def run(name: str) -> None:
    start = time.monotonic()
    events, rows, ids, _ = load(name)
    root = OUT / name
    uniform = np.load(root / "uniform_ids.npy", mmap_mode="r")
    if uniform.shape != ids.shape or uniform.dtype != ids.dtype:
        raise ValueError("Unexpected uniform panel")
    np.testing.assert_array_equal(ids[:, 0], uniform[:, 0])
    end, test = bounds(events)
    if rows[0] != test:
        raise ValueError("Mismatched chronological split")
    nets, mean, scale = frozen(name, events, end, "cuda")
    features, _ = clock(events, name == "Reddit")
    for panel, candidates in (("original", ids), ("uniform", uniform)):
        print(name, panel, "replaying", len(rows), flush=True)
        x, raw = replay(features, rows, candidates, end)
        print(name, panel, "scoring", round(time.monotonic()-start, 1), flush=True)
        counts, logits = score(x, raw, nets, mean, scale)
        del x, raw
        audit(name, panel, rows, candidates, counts, logits)
        export(root, panel, counts, logits)
        del counts, logits
        print(name, panel, "verified", round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=SMALL)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose one CUDA device")
    torch.cuda.set_per_process_memory_fraction(2 * 1024**3 / torch.cuda.mem_get_info()[1])
    torch.backends.cuda.matmul.allow_tf32 = True
    for graph in args.graphs:
        run(graph)
        torch.cuda.empty_cache()
    print("Peak CUDA MiB", round(torch.cuda.max_memory_allocated() / 2**20))
