"""Rebuild TGB-Seq validation panels and export frozen Sum8 predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from round5.data import ROOT
from round7.data import folder as queries
from round11.prepare import checked as social_file, split_bounds
from round13.data import checked as extra_file

GRAPHS = ("Flickr", "YouTube", "GoogleLocal")
OUT = ROOT / "runs/round15"
SAMPLE = 16_384
ROW_SEED = 1501
NEGATIVE_SEED = 0


def stream(name: str) -> tuple[np.ndarray, int]:
    """Return only the pre-test stream and the official end of training."""
    check = extra_file if name == "GoogleLocal" else social_file
    labels = pd.read_csv(check(f"{name}.csv"), usecols=["split"])["split"].to_numpy()
    events = np.load(queries(name) / "events.npy", mmap_mode="r")
    start, stop = split_bounds(events, labels)
    return events[:stop], start


def candidates(name: str, events: np.ndarray, start: int,
               size: int = SAMPLE) -> tuple[np.ndarray, np.ndarray]:
    """Use the original preprocessing sampler on all validation rows before taking a subset."""
    from tgb_seq.LinkPred.negsampler import NegativeSampler

    if not 0 < start < len(events) or not 0 < size <= len(events) - start:
        raise ValueError("Invalid validation partition or sample size")
    if events[start-1, 2] >= events[start, 2]:
        raise ValueError("Timestamp crosses the training boundary")
    destinations = events[:start, 1]
    low, high = int(destinations.min()), int(destinations.max())
    if high - low < 2:
        raise ValueError("Need at least two possible negative destinations")
    validation = events[start:]
    offsets = np.sort(np.random.default_rng(ROW_SEED).choice(
        len(validation), size, replace=False)).astype(np.int64)
    # NegativeSampler seeds NumPy's global RNG. Keep it local to this call.
    state = np.random.get_state()
    try:
        sampler = NegativeSampler(name, low, high, num_neg_e=100, rnd_seed=NEGATIVE_SEED)
        negatives = sampler.sample_neg(validation[:, 0], validation[:, 1], collision_check=True)
    finally:
        np.random.set_state(state)
    ids = np.empty((size, 101), dtype=np.int32)
    ids[:, 0] = validation[offsets, 1]
    ids[:, 1:] = negatives[offsets]
    if (np.any(ids[:, 1:] == ids[:, :1]) or ids[:, 1:].min() < low
            or ids[:, 1:].max() >= high):
        raise ValueError("Invalid validation negatives")
    return offsets + start, ids


def save(path: Path, values: np.ndarray) -> None:
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, values)
    temp.replace(path)


def prepare(name: str) -> None:
    events, start = stream(name)
    rows, ids = candidates(name, events, start)
    root = OUT / name
    root.mkdir(parents=True, exist_ok=True)
    save(root / "val_rows.npy", rows)
    save(root / "val_ids.npy", ids)
    print(name, "validation", start, len(events), "sampled", len(rows), flush=True)


def replay(events: np.ndarray, start: int, rows: np.ndarray,
           ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Replay all earlier events. The row sample restricts scoring, never history."""
    from round7 import sparse
    from round7.prepare import MODE
    from round8 import memory
    from round9 import paths

    if (events.dtype != np.int32 or events.shape[1:] != (3,)
            or rows.dtype != np.int64 or rows.ndim != 1 or not len(rows)
            or rows[0] < start or rows[-1] >= len(events) or np.any(np.diff(rows) <= 0)
            or ids.dtype != np.int32 or ids.shape != (len(rows), 101)
            or np.any(events[rows, 1] != ids[:, 0]) or np.any(ids[:, :1] == ids[:, 1:])):
        raise ValueError("Invalid validation panel")
    weights = np.ones(len(events), dtype=np.float32)
    nodes = int(events[:, :2].max()) + 1
    old = np.empty((*ids.shape, 64), dtype=np.float16)
    x = np.empty((*ids.shape, 128), dtype=np.float16)
    sparse.replay(events, weights, rows, start, nodes, MODE["coin"], ids, old.view(np.uint16))
    memory.replay(events, weights, rows, nodes, ids, old.view(np.uint16), x.view(np.uint16))
    if not np.isfinite(x).all() or not np.array_equal(old[..., :32], x[..., :32]):
        raise ValueError("Invalid history features")
    del old
    records = np.empty((*ids.shape, 8, 16), dtype=np.uint8)
    paths.replay(events, rows, nodes, ids, records, limit=8)
    valid = records[..., 0]
    if np.any(valid[..., 1:] > valid[..., :-1]) or not np.all((valid == 0) | (valid == 255)):
        raise ValueError("Invalid record layout")
    return x, records


def features(name: str) -> None:
    events, start = stream(name)
    root = OUT / name
    rows, ids = (np.load(root / f"val_{field}.npy") for field in ("rows", "ids"))
    x, records = replay(events, start, rows, ids)
    save(root / "val_x.npy", x)
    save(root / "val_paths.npy", records)
    print(name, "validation history", x.shape, records.shape, flush=True)


def verify(scores: np.ndarray, expected: np.ndarray) -> None:
    """Check every positive's midrank reciprocal, including duplicate negative positions."""
    from round11.evaluate import sequence_reciprocal

    if scores.dtype != np.float32 or scores.shape != (len(expected), 101):
        raise ValueError("Wrong logits or test size")
    for i in range(0, len(scores), 8192):
        block = scores[i:i+8192]
        values = sequence_reciprocal(block, np.ones(len(block), dtype=np.int32))
        np.testing.assert_array_equal(values, expected[i:i+len(block)])


def predict(name: str, split: str) -> None:
    import torch

    from round5.run import normalize
    from round8.run import SEEDS
    from round13.evaluate import fitted, ranks_file
    from round13.model import pack
    from round13.train import panel

    root = OUT / name
    root.mkdir(parents=True, exist_ok=True)
    if split == "test":
        x, paths = panel(name, "test", False)
    elif split == "val":
        x, paths = (torch.from_numpy(np.load(root / f"val_{field}.npy", mmap_mode="c"))
                    for field in ("x", "paths"))
        if x.shape != (SAMPLE, 101, 128) or paths.shape != (SAMPLE, 101, 8, 16):
            raise ValueError("Wrong validation inputs")
    else:
        raise ValueError("Expected val or test")

    models = [fitted(name, "sum8", seed) for seed in SEEDS]
    _, mean, scale = models[0]
    for _, mu, sc in models[1:]:
        torch.testing.assert_close(mu, mean, rtol=0, atol=0)
        torch.testing.assert_close(sc, scale, rtol=0, atol=0)
    scores = np.empty((len(models), len(x), 101), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(x), 2048):
            sl = slice(i, i+2048)
            batch = normalize(x[sl].cuda(), mean, scale)
            packed = pack(paths[sl].cuda())
            scores[:, sl] = torch.stack([net(batch, packed) for net, _, _ in models]).cpu().numpy()
    for seed, logits in zip(SEEDS, scores, strict=True):
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        if split == "test":
            verify(logits, np.load(ranks_file(name, "sum8", seed)))
        save(root / f"{split}_logits_{seed}.npy", logits)
        print(name, split, "sum8", seed, logits.shape,
              "ranks verified" if split == "test" else "saved", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=GRAPHS)
    parser.add_argument("steps", nargs="*", metavar="STEP",
                        help="candidates features val test (default all)")
    args = parser.parse_args()
    steps = ("candidates", "features", "val", "test")
    if not set(args.steps).issubset(steps):
        parser.error(f"Expected steps from {steps}")
    if not args.steps or set(args.steps) & {"val", "test"}:
        from round10.run import init_device
        init_device()
    for step in args.steps or steps:
        if step == "candidates":
            prepare(args.name)
        elif step == "features":
            features(args.name)
        else:
            predict(args.name, step)


if __name__ == "__main__":
    main()
