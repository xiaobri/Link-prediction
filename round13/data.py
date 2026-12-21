"""Build and audit four TGB-Seq streams using the round 11 fitting protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pandas as pd

from round5.data import ROOT
from round7 import sparse
from round7.audit import check_panel as check_history, pair_keys
from round7.data import folder
from round7.prepare import BUDGET, MODE
from round8 import prepare as features
from round9 import prepare as narrow
from round10 import prepare as wide
from round10.audit import check_panel as check_records, check_prefix
from round11.prepare import official_candidates, split_bounds

GRAPHS = ("GoogleLocal", "Yelp", "Taobao", "WikiLink")
# SHA-256 from the Hugging Face LFS manifests, only CSVs and official test lists.
HASHES = {
    "GoogleLocal.csv": "594ea9450290693d09329dc341c6bbc78f7c51475019f51c754a6d45a6eb1402",
    "GoogleLocal_test_ns.npy": "4d492e0821074adbc6ea17d243f75c8f935c482fe61e5ebb0fdbf66a37ed08b7",
    "Yelp.csv": "47fd660a22eb1bc179b8334ad304943c93ee47cb76b4defa690c3d226f7cfd34",
    "Yelp_test_ns.npy": "9b56a33a76fc6ce5a2e8dd3ddfd405f68a2a1f4ba3e4ea58fce3dbd55fad8609",
    "Taobao.csv": "14d9f4edbabb3acb67de471c36d55246ec23d243f1b456204eb61290fa4abf90",
    "Taobao_test_ns.npy": "d98857ccb40be23ebd03e3c4e9ad020ef7ce2ba96d82b5ec8f548186157f52d1",
    "WikiLink.csv": "79d40d49ead2c2121aee944daba0e6f713257d85f4874477644f00787516da94",
    "WikiLink_test_ns.npy": "bc6d10b1df3775058994424ee85e189b26314ed403a7a468a25d30af278350f7",
}


def checked(filename: str) -> Path:
    path = ROOT / "data/seq" / filename
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    if digest.hexdigest() != HASHES[filename]:
        raise ValueError(f"Unexpected SHA-256 for {filename}")
    return path


def read_stream(name: str) -> tuple[np.ndarray, int, int]:
    frame = pd.read_csv(checked(f"{name}.csv"))
    raw = frame[["src", "dst", "time"]].to_numpy()
    events = np.ascontiguousarray(raw, dtype=np.int32)
    if not np.array_equal(events, raw):
        raise ValueError("Events are not exact nonnegative int32 triples")
    a, b = split_bounds(events, frame["split"].to_numpy())
    return events, a, b


def domain(events: np.ndarray, a: int, bipartite: bool) -> dict:
    src, dst = events[:, 0], events[:, 1]
    lo, hi = int(dst[:a].min()), int(dst[:a].max())
    n = max(int(src.max()), int(dst.max())) + 1
    if dst.min() != 1 or src.min() < 1:
        raise ValueError("Expected official one-based IDs")
    if bipartite and src.min() <= dst.max():
        raise ValueError("Overlapping source and destination IDs on a bipartite graph")
    seen = np.zeros(n, bool)
    seen[events[:a, :2]] = True
    if not seen[1:].all():
        raise ValueError("Non-contiguous or unseen node IDs")
    train_dst = np.bincount(dst[:a], minlength=n) > 0
    if bipartite and not train_dst[1:int(dst.max())+1].all():
        raise ValueError("Unknown bipartite training destinations")
    return dict(bipartite=bipartite, nodes=n-1, src_range=[int(src.min()), int(src.max())],
                dst_range=[int(dst.min()), int(dst.max())], train_dst_range=[lo, hi],
                train_dst_gaps=int((~train_dst[lo:hi+1]).sum()))


def training_rows(events: np.ndarray, a: int, size: int = BUDGET["review"]
                  ) -> tuple[int, np.ndarray]:
    times = events[:a, 2]
    cut = int(np.searchsorted(times, times[int(.6*a)], side="right"))
    take = np.random.default_rng(1207).choice(a-cut, size, replace=False)
    return cut, np.sort(take).astype(np.int64) + cut


def simultaneous(events: np.ndarray, rows: np.ndarray, ids: np.ndarray) -> int:
    """Count lists including another positive for the same source and timestamp."""
    # Limit sorting to the queried time range, including complete end buckets.
    lo = np.searchsorted(events[:, 2], events[rows[0], 2])
    hi = np.searchsorted(events[:, 2], events[rows[-1], 2], side="right")
    part = events[lo:hi]
    key = pair_keys(part[:, 0], part[:, 2])
    order = np.argsort(key, kind="stable")
    grouped = key[order]
    q = key[rows-lo]
    left = np.searchsorted(grouped, q)
    right = np.searchsorted(grouped, q, side="right")
    multi = np.flatnonzero(right-left > 1)
    if not len(multi):
        return 0
    # Encode a group by its first sorted offset. Search only groups with ties.
    starts = np.r_[True, grouped[1:] != grouped[:-1]]
    ties = (~starts) | np.r_[~starts[1:], False]
    offsets = np.maximum.accumulate(np.where(starts, np.arange(len(starts)), 0))
    positives = np.sort(pair_keys(offsets[ties], part[order[ties], 1]))
    collisions = 0
    for i in range(0, len(multi), 8192):
        batch = multi[i:i+8192]
        candidates = pair_keys(left[batch, None], ids[batch, 1:])
        idx = np.searchsorted(positives, candidates).clip(max=len(positives)-1)
        collisions += int(np.any(positives[idx] == candidates, axis=1).sum())
    return collisions


def audit_candidates(events: np.ndarray, rows: np.ndarray, ids: np.ndarray,
                     a: int, b: int, neg: np.ndarray | None = None) -> dict:
    if ids.shape != (len(rows), 101) or ids.dtype != np.int32 or rows.dtype != np.int64:
        raise ValueError("Invalid candidate panel")
    if neg is None:
        cut, expected = training_rows(events, a, len(rows))
        np.testing.assert_array_equal(expected, rows)
        lo, hi = events[:a, 1].min(), events[:a, 1].max()
        if ids.min() < lo or ids.max() > hi:
            raise ValueError("Training candidate outside the training destination range")
    else:
        cut = a
        np.testing.assert_array_equal(rows, np.arange(b, len(events)))
        if (neg.shape != (len(rows), 100) or neg.dtype.kind not in "iu"
                or neg.min() < events[:, 1].min() or neg.max() > events[:, 1].max()):
            raise ValueError("Invalid official negative list")
    repeated = 0
    for i in range(0, len(rows), 8192):
        sl = slice(i, i+8192)
        block = ids[sl]
        if not np.array_equal(block[:, 0], events[rows[sl], 1]):
            raise ValueError("Positive at wrong index")
        if neg is not None and not np.array_equal(block[:, 1:], neg[sl]):
            raise ValueError("Modified official negative list")
        if np.any(block[:, :1] == block[:, 1:]):
            raise ValueError("Positive appears as its own negative")
        repeated += int((np.diff(np.sort(block[:, 1:]), axis=1) == 0).any(1).sum())
    collisions = simultaneous(events, rows, ids)
    if neg is None and (collisions or repeated):
        raise ValueError("Duplicate training candidate or current simultaneous positive")
    return dict(cut=cut, repeated_lists=repeated, simultaneous_lists=collisions)


def check_mixture(events: np.ndarray, rows: np.ndarray, ids: np.ndarray, cut: int) -> int:
    """Verify the fixed prefix pool and its complement on distributed training rows."""
    sample = np.linspace(0, len(rows)-1, min(len(rows), 2048), dtype=np.int64)
    src, _, times = events[rows[sample]].T
    watched = np.zeros(int(events[:, 0].max())+1, dtype=bool)
    watched[src] = True
    pool = {u: set() for u in src.tolist()}
    current = {(u, t): set() for u, t in zip(src.tolist(), times.tolist())}
    # A same-time positive can occur after the final sampled row.
    end = np.searchsorted(events[:, 2], events[rows[-1], 2], side="right")
    selected = np.flatnonzero(watched[events[:end, 0]])
    edge = np.searchsorted(selected, cut)
    for u, v in events[selected[:edge], :2].tolist():
        pool[u].add(v)
    for u, v, t in events[selected[edge:]].tolist():
        if (u, t) in current:
            current[u, t].add(v)
    for row, u, t in zip(sample, src.tolist(), times.tolist()):
        eligible = pool[u] - current[u, t]
        k = min(len(eligible), 50)
        neg = ids[row, 1:].tolist()
        if not eligible.issuperset(neg[:k]) or not pool[u].isdisjoint(neg[k:]):
            raise ValueError("Training draws disagree with the prefix neighbor pool")
    return len(sample)


def history_flags(events: np.ndarray, rows: np.ndarray, x: np.ndarray) -> int:
    """Reconstruct both directed first-occurrence times for every positive."""
    keys, first = np.unique(pair_keys(*events[:, :2].T), return_index=True)
    u, v, t = events[rows].T
    flags = np.empty((len(rows), 2), x.dtype)
    for i in range(0, len(rows), 32768):
        sl = slice(i, i+32768)
        flags[sl] = x[sl, 0, 21:23]
        if isinstance(x, np.memmap) and hasattr(mmap, "MADV_DONTNEED"):
            x._mmap.madvise(mmap.MADV_DONTNEED)
    for k, pairs in enumerate((pair_keys(u, v), pair_keys(v, u))):
        j = np.searchsorted(keys, pairs).clip(max=len(keys)-1)
        expected = (keys[j] == pairs) & (events[first[j], 2] < t)
        np.testing.assert_array_equal(flags[:, k], expected)
    return int(np.count_nonzero(flags[:, 0]))


def audit(name: str, split: str) -> None:
    root = folder(name)
    e, a, b = read_stream(name)
    info = domain(e, a, name != "WikiLink")
    if not np.array_equal(e, np.load(root / "events.npy", mmap_mode="r")):
        raise ValueError("Event stream changed")
    weights = np.load(root / "weights.npy", mmap_mode="r")
    if weights.shape != (len(e),) or weights.dtype != np.float32 or not (weights == 1).all():
        raise ValueError("Incorrect event weights")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy", mmap_mode="r")
    neg = None
    if split == "test":
        neg = np.load(checked(f"{name}_test_ns.npy"), mmap_mode="r")
        np.testing.assert_array_equal(np.load(root / "test_mult.npy"), np.ones(len(rows)))
    elif len(rows) != BUDGET["review"]:
        raise ValueError("Incorrect training budget")
    info.update(audit_candidates(e, rows, ids, a, b, neg))
    if split == "train":
        info["mixture_checks"] = check_mixture(e, rows, ids, info["cut"])
    old = np.load(root / f"{split}_x.npy", mmap_mode="r")
    x = np.load(features.folder(name) / f"{split}_x.npy", mmap_mode="r")
    p = np.load(narrow.folder(name) / f"{split}_paths.npy", mmap_mode="r")
    w = np.load(wide.folder(name) / f"{split}_paths.npy", mmap_mode="r")
    if x.dtype != np.float16 or x.shape != (*ids.shape, 128):
        raise ValueError("Incorrect Base features")
    history = check_history(e, rows, ids, old)
    sample = np.linspace(0, len(rows)-1, history, dtype=np.int64)
    np.testing.assert_array_equal(x[sample, :, :32], old[sample, :, :32])
    repeats = history_flags(e, rows, x)
    del old, x
    for i in range(0, len(w), 32768):
        sl = slice(i, i+32768)
        check_prefix(w[sl], p[sl])
        if split == "test" and hasattr(mmap, "MADV_DONTNEED"):
            w._mmap.madvise(mmap.MADV_DONTNEED)
            p._mmap.madvise(mmap.MADV_DONTNEED)
    count, valid, extra = check_records(e, rows, ids, w)
    info.update(name=name, split=split, train=a, val=b-a, test=len(e)-b,
                queries=len(rows), negatives=100, repeats=repeats, first=len(rows)-repeats,
                history_checks=history, path_checks=count, sampled_paths=int(valid),
                sampled_extra_paths=int(extra), prefix_bytes=p.nbytes, csv=HASHES[f"{name}.csv"],
                test_ns=HASHES[f"{name}_test_ns.npy"] if split == "test" else None)
    dst = ROOT / "runs/round13" / name / f"data_{split}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    tmp.replace(dst)
    print(name, split, info, flush=True)


def candidates(name: str, split: str) -> None:
    """Keep one-based global IDs as released. Use no validation target labels."""
    e, a, b = read_stream(name)
    print(name, a, b-a, len(e)-b, domain(e, a, name != "WikiLink"), flush=True)
    root = folder(name)
    root.mkdir(parents=True, exist_ok=True)
    for key, array in (("events", e), ("weights", np.ones(len(e), np.float32))):
        dst = root / f"{key}.npy"
        if dst.exists():
            np.testing.assert_array_equal(array, np.load(dst, mmap_mode="r"))
        else:
            temp = dst.with_suffix(f".{split}.tmp.npy")
            np.save(temp, array)
            temp.replace(dst)
    if split == "train":
        cut, rows = training_rows(e, a)
        ids = np.empty((len(rows), 101), np.int32)
        dst = e[:a, 1]
        sparse.sample(e, rows, cut, int(e[:, :2].max())+1, int(dst.min()), int(dst.max()), ids)
    else:
        rows = np.arange(b, len(e), dtype=np.int64)
        neg = np.load(checked(f"{name}_test_ns.npy"), mmap_mode="r")
        ids = official_candidates(e, b, neg)
        np.save(root / "test_mult.npy", np.ones(len(rows), np.int32))
    np.save(root / f"{split}_rows.npy", rows)
    np.save(root / f"{split}_ids.npy", ids)
    print(name, split, "candidates ready", ids.shape, flush=True)


def base(name: str, split: str) -> None:
    root = folder(name)
    e, a, _ = read_stream(name)
    cut = training_rows(e, a)[0] if split == "train" else a
    rows = np.load(root / f"{split}_rows.npy", mmap_mode="r")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    weights = np.load(root / "weights.npy", mmap_mode="r")
    dst = root / f"{split}_x.npy"
    tmp = dst.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(*ids.shape, 64))
    # Same graph-independent first 32 columns as round 11, with all event weights one.
    sparse.replay(e, weights, rows, cut, int(e[:, :2].max()) + 1, MODE["coin"],
                  ids, x.view(np.uint16))
    x.flush()
    del x
    tmp.replace(dst)
    print(name, split, "round 7 complete", flush=True)
    features.prepare(name, split)


def copy_columns(old: np.ndarray, x: np.ndarray) -> None:
    """Round 8 copies the first 32 original fields verbatim after native scoring."""
    if old.shape != (*x.shape[:2], 64) or x.shape[2:] != (128,):
        raise ValueError("Incorrect panel dimensions")
    for i in range(0, len(old), 4096):
        sl = slice(i, i+4096)
        x[sl, :, :32] = old[sl, :, :32]
        if not np.array_equal(x[sl, :, :32], old[sl, :, :32]):
            raise ValueError("Modified round 7 fields")


def drop_resident(stop: Event, panels: list[np.memmap]) -> None:
    """Limit RSS of large Linux file-backed maps, preserving the shared files."""
    while not stop.wait(5):
        for panel in panels:
            panel._mmap.madvise(mmap.MADV_DONTNEED)


def parallel_test(name: str) -> None:
    """Run all four original native replays independently, then join the two Base parts."""
    root = folder(name)
    e, a, _ = read_stream(name)
    n = int(e[:, :2].max())+1
    rows = np.load(root / "test_rows.npy", mmap_mode="r")
    ids = np.load(root / "test_ids.npy", mmap_mode="r")
    weights = np.load(root / "weights.npy", mmap_mode="r")
    targets = [root / "test_x.npy", features.folder(name) / "test_x.npy",
               narrow.folder(name) / "test_paths.npy", wide.folder(name) / "test_paths.npy"]
    panels = []
    for path, dims, dtype in zip(targets, [(64,), (128,), (4, 16), (8, 16)],
                                 [np.float16, np.float16, np.uint8, np.uint8], strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        panels.append(np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+",
                                                 shape=(*ids.shape, *dims), dtype=dtype))
    old, x, p, w = panels
    # Anonymous zero pages supply only the copied columns. No other computation
    # in round8/memory.cpp reads the placeholder. No concurrent read of old.
    placeholder = np.zeros(old.shape, dtype=np.uint16)
    stop = Event()
    reclaim = Thread(target=drop_resident, args=(stop, panels), daemon=True)
    reclaim.start()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [
                pool.submit(sparse.replay, e, weights, rows, a, n, MODE["coin"],
                            ids, old.view(np.uint16)),
                pool.submit(features.replay, e, weights, rows, n, ids,
                            placeholder, x.view(np.uint16)),
                pool.submit(narrow.replay, e, rows, n, ids, p),
                pool.submit(wide.replay, e, rows, n, ids, w, limit=wide.LIMIT),
            ]
            for job in tasks:
                job.result()
        copy_columns(old, x)
        for path, panel in zip(targets, panels, strict=True):
            panel.flush()
            path.with_suffix(".tmp.npy").replace(path)
    finally:
        stop.set()
        reclaim.join()


def prepare(name: str, split: str, workers: int = 1, audit_only: bool = False) -> None:
    dst = ROOT / "runs/round13" / name / f"data_{split}.json"
    if not audit_only:
        if workers == 4 and split != "test":
            raise ValueError("Use at most three workers for the training panel")
        if dst.exists():
            raise FileExistsError(f"Use --audit-only or a new LP_ROOT for {dst}")
        candidates(name, split)
        if workers == 4:
            parallel_test(name)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                jobs = [executor.submit(fn, name, split)
                        for fn in (base, narrow.prepare, wide.prepare)]
                for job in jobs:
                    job.result()
    audit(name, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=GRAPHS)
    parser.add_argument("splits", nargs="+", choices=("train", "test"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    for label in args.splits:
        prepare(args.name, label, args.workers, args.audit_only)
