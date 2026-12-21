"""Fixed event samples and frozen Sum8 inputs for six additional graphs."""
import argparse
import json

import numpy as np

from round5.data import ROOT
from round7.data import SIZES, folder as queries
from round15.validation import ROW_SEED, candidates, save

SEQ = ("Yelp", "Taobao", "WikiLink")
GRAPHS = SEQ + tuple(SIZES)
SAMPLE = 4096
SEEDS_BY_SPLIT = {"val": ROW_SEED, "test": 1307}
OUT = ROOT / "runs/round15-extra"
R13 = ROOT / "runs/round13"


def sample(start: int, stop: int, split: str, size: int = SAMPLE) -> np.ndarray:
    rng = np.random.default_rng(SEEDS_BY_SPLIT[split])
    return np.sort(rng.choice(stop-start, size, replace=False)).astype(np.int64) + start


def panel_indices(events: np.ndarray, unique: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Round 7 orders the unique triples lexicographically by time, source and target."""
    key = np.dtype({"names": ("time", "src", "dst"), "formats": (np.int32,)*3,
                    "offsets": (8, 0, 4), "itemsize": 12})
    if events.dtype != np.int32 or events.shape[1:] != (3,):
        raise ValueError("Expected int32 triples")
    reference = events[unique].view(key).ravel()
    wanted = events[rows].view(key).ravel()
    index = np.searchsorted(reference, wanted)
    if np.any(index >= len(unique)) or not np.array_equal(reference[index], wanted):
        raise ValueError("Missing TGB triple")
    return index.astype(np.int64)


def seq_bounds(name: str) -> tuple[int, int]:
    info = json.loads((R13 / name / "data_train.json").read_text())
    if info["name"] != name or info["split"] != "train":
        raise ValueError("Unexpected split audit")
    return info["train"], info["train"] + info["val"]


def prepare(name: str, split: str) -> None:
    old, root = queries(name), OUT / name
    root.mkdir(parents=True, exist_ok=True)
    events = np.load(old / "events.npy", mmap_mode="r")
    if name in SEQ and split == "val":
        start, stop = seq_bounds(name)
        rows, ids = candidates(name, events[:stop], start, size=SAMPLE)
    else:
        original = np.load(old / f"{split}_rows.npy", mmap_mode="r")
        if name in SEQ:
            indices = sample(0, len(original), split)
            ref = R13 / "ppr" / name / "sample_test_positions.npy"
            np.testing.assert_array_equal(indices, np.load(ref))
            rows = original[indices]
        else:
            test_start = len(events) - int(np.load(old / "test_mult.npy").sum())
            stop = len(events) if split == "test" else test_start
            start = stop - int(np.load(old / f"{split}_mult.npy").sum())
            rows = sample(start, stop, split)
            indices = panel_indices(events, original, rows)
        ids = np.load(old / f"{split}_ids.npy", mmap_mode="r")[indices]
        save(root / f"{split}_indices.npy", indices)
    if (rows.dtype != np.int64 or rows.shape != (SAMPLE,) or np.any(np.diff(rows) <= 0)
            or ids.dtype != np.int32 or ids.shape != (SAMPLE, 1 + SIZES.get(name, 100))
            or np.any(ids[:, :1] == ids[:, 1:])):
        raise ValueError("Invalid candidate panel")
    np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
    save(root / f"{split}_rows.npy", rows)
    save(root / f"{split}_ids.npy", ids)
    print(name, split, ids.shape, "unique triples", len(np.unique(events[rows], axis=0)), flush=True)


def parallel_replay(events: np.ndarray, start: int, rows: np.ndarray,
                    ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use the three independent native replay calls of round13.data."""
    from concurrent.futures import ThreadPoolExecutor

    from round7 import sparse
    from round7.prepare import MODE
    from round8 import memory
    from round9 import paths
    from round13.data import copy_columns

    weights = np.ones(len(events), dtype=np.float32)
    if (rows[0] < start or rows[-1] >= len(events) or np.any(np.diff(rows) <= 0)
            or not np.array_equal(events[rows, 1], ids[:, 0])):
        raise ValueError("Invalid validation rows")
    nodes = int(events[:, :2].max()) + 1
    old = np.empty((*ids.shape, 64), dtype=np.float16)
    x = np.empty((*ids.shape, 128), dtype=np.float16)
    records = np.empty((*ids.shape, 8, 16), dtype=np.uint8)
    # memory.replay copies the first 32 columns verbatim. Join them after both calls.
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(sparse.replay, events, weights, rows, start, nodes, MODE["coin"],
                        ids, old.view(np.uint16)),
            pool.submit(memory.replay, events, weights, rows, nodes, ids,
                        np.zeros_like(old, dtype=np.uint16), x.view(np.uint16)),
            pool.submit(paths.replay, events, rows, nodes, ids, records, limit=8),
        ]
        for job in jobs:
            job.result()
    copy_columns(old, x)
    if not np.isfinite(x).all():
        raise ValueError("Invalid Base features")
    return x, records


def build_features(name: str) -> None:
    start, stop = seq_bounds(name)
    root = OUT / name
    events = np.load(queries(name) / "events.npy", mmap_mode="r")[:stop]
    rows = np.load(root / "val_rows.npy")
    ids = np.load(root / "val_ids.npy")
    x, records = parallel_replay(events, start, rows, ids)
    save(root / "val_x.npy", x)
    save(root / "val_paths.npy", records)
    print(name, "validation history", x.shape, records.shape, flush=True)


def count_fields(x: np.ndarray, raw: np.ndarray) -> np.ndarray:
    if x.shape[-1] != 128 or raw.shape != (*x.shape[:2], 8, 16):
        raise ValueError("Incompatible Base fields and records")
    counts = np.empty((*x.shape[:2], 3), dtype=np.float32)
    counts[..., :2] = x[..., 17:19]
    counts[..., 2] = (raw[..., 0] != 0).sum(axis=-1) / 8
    if not np.isfinite(counts).all() or counts.min() < 0:
        raise ValueError("Invalid count fields")
    return counts


def batches(indices: np.ndarray, total: int, block: int) -> list[tuple[np.ndarray, int]]:
    """Keep the matrix dimensions of the full and last partial round 13 batches."""
    if indices.min() < 0 or indices.max() >= total:
        raise ValueError("Panel index out of range")
    tail = total % block
    full = indices < total-tail
    result = []
    for select, size in ((full, block), (~full, tail)):
        if size:
            pos = np.flatnonzero(select)
            result.extend((pos[i:i+size], size) for i in range(0, len(pos), size))
    return result


def predict(name: str, split: str) -> None:
    import torch

    from round5.run import normalize
    from round7.run import metrics
    from round8.prepare import folder as base
    from round8.run import SEEDS
    from round10.prepare import folder as wide
    from round11.evaluate import sequence_reciprocal
    from round13.evaluate import fitted, ranks_file
    from round13.model import pack

    root = OUT / name
    local = name in SIZES
    if not local and split == "val":
        x = np.load(root / "val_x.npy")
        records = np.load(root / "val_paths.npy")
        indices = np.arange(len(x))
        total = len(x)
    else:
        indices = np.load(root / f"{split}_indices.npy")
        source = np.load(base(name) / f"{split}_x.npy", mmap_mode="r")
        total = len(source)
        x = source[indices]
        records = np.load(wide(name) / f"{split}_paths.npy", mmap_mode="r")[indices]
        original = np.load(queries(name) / f"{split}_ids.npy", mmap_mode="r")
        np.testing.assert_array_equal(original[indices], np.load(root / f"{split}_ids.npy"))
    width = SIZES.get(name, 100) + 1
    if (x.shape != (SAMPLE, width, 128) or x.dtype != np.float16
            or records.dtype != np.uint8 or not np.isfinite(x).all()):
        raise ValueError("Unexpected frozen model inputs")
    save(root / f"{split}_counts.npy", count_fields(x, records))
    nets = [fitted(name, "sum8", seed, local=local) for seed in SEEDS]
    _, mean, scale = nets[0]
    for _, mu, sc in nets[1:]:
        torch.testing.assert_close(mu, mean, rtol=0, atol=0)
        torch.testing.assert_close(sc, scale, rtol=0, atol=0)
    scores = np.empty((len(nets), SAMPLE, width), dtype=np.float32)
    with torch.inference_mode():
        for pos, size in batches(indices, total, 2048 if width == 101 else 8192):
            # Sum8 scores each candidate separately. Discard all padding outputs.
            take = np.resize(pos, size)
            features = normalize(torch.from_numpy(x[take]).cuda(), mean, scale)
            packed = pack(torch.from_numpy(records[take]).cuda())
            for k, (net, _, _) in enumerate(nets):
                scores[k, pos] = net(features, packed)[:len(pos)].cpu().numpy()
    mult = np.ones(SAMPLE, dtype=np.int32)
    for seed, z in zip(SEEDS, scores, strict=True):
        if not np.isfinite(z).all():
            raise ValueError("Nonfinite predictions")
        if split == "test":
            old = np.load(ranks_file(name, "sum8", seed, local=local), mmap_mode="r")[indices]
            ranks = metrics(name, z, mult) if local else sequence_reciprocal(z, mult)
            np.testing.assert_array_equal(ranks, old)
        save(root / f"{split}_logits_{seed}.npy", z)
        print(name, split, seed, z.shape, "ranks verified" if split == "test" else "saved",
              flush=True)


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
            for split in ("test", "val"):
                prepare(args.name, split)
        elif step == "features":
            if args.name in SEQ:
                build_features(args.name)
        else:
            predict(args.name, step)


if __name__ == "__main__":
    main()
