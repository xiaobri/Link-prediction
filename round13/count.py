"""Independent CPU reimplementation of Smoothed-Count on TGB-Seq panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from round13 import count_native

ROOT = Path(os.environ.get("LP_ROOT", "."))
FEATURES = {"Flickr": True, "YouTube": True, "GoogleLocal": False,
            "Yelp": True, "Taobao": False, "WikiLink": True}
SEEDS = range(5)
BACKOFFS = ("marginal", "continuation")
VALID_LIMIT = 32_768


def save_json(path: Path, summary: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_events(name: str) -> tuple[np.ndarray, int, int]:
    raw = ROOT / "data/seq" / f"{name}.csv"
    events = np.load(ROOT / "runs/round7" / name / "events.npy", mmap_mode="r")
    if events.dtype != np.int32 or events.shape != (len(events), 3):
        raise ValueError("Invalid event stream")
    offsets = np.zeros(3, dtype=np.int64)
    previous = 0
    for part in pd.read_csv(raw, usecols=["src", "dst", "time", "split"], chunksize=500_000):
        s = part["split"].to_numpy()
        if s[0] < previous or s[-1] > 2 or np.any(s[1:] < s[:-1]):
            raise ValueError("Invalid official split")
        previous = s[-1]
        start = offsets.sum()
        offsets += np.bincount(s, minlength=3)
        np.testing.assert_array_equal(part[["src", "dst", "time"]].to_numpy(),
                                      events[start:offsets.sum()])
    a, b, total = map(int, np.cumsum(offsets))
    if (np.any(offsets <= 0) or len(events) != total or np.any(events < 0)
            or any(events[i-1, 2] >= events[i, 2] for i in (a, b))):
        raise ValueError("Split sizes or boundaries do not match")
    return events, a, b


def fit_both(history: count_native.CountHistory, train: np.ndarray, valid: np.ndarray,
             lo: int, hi: int) -> tuple[list[dict], int]:
    rows = np.arange(len(train), dtype=np.int64)
    ids = count_native.draws(train, rows, lo, hi, len(SEEDS), 0)
    print("replaying train", len(rows), flush=True)
    x = history.replay(train, rows, ids, -1, True)
    del ids, rows
    rows = np.sort(np.random.default_rng(13013).choice(
        len(valid), min(len(valid), VALID_LIMIT), replace=False)).astype(np.int64)
    ids = count_native.draws(valid, rows, lo, hi, 100, 31000)
    print("replaying val", len(rows), flush=True)
    val = history.replay(valid, rows, ids, -1, False)
    print("fitting both backoffs", flush=True)

    def fit(key: tuple[int, int]) -> dict:
        mode, seed = key
        w, epoch, curve = count_native.fit(x[mode, seed], val[mode], seed)
        if not np.isfinite(w).all() or not np.isfinite(curve).all():
            raise ValueError("Non-finite fit")
        print(BACKOFFS[mode], seed, epoch, curve[epoch-1], flush=True)
        return {"seed": seed, "weights": w.tolist(), "best_epoch": epoch,
                "validation_mrr": curve.tolist()}

    workers = min(10, int(os.environ.get("OMP_THREAD_LIMIT", "10")))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fits = list(pool.map(fit, [(m, seed) for m in range(2) for seed in SEEDS]))
    results = []
    for m, name in enumerate(BACKOFFS):
        group = fits[m*len(SEEDS):(m+1)*len(SEEDS)]
        mean = np.mean([max(f["validation_mrr"]) for f in group])
        results.append({"backoff": name, "mean_validation": float(mean), "fits": group})
    return results, int(np.argmax([r["mean_validation"] for r in results]))


def check_test(name: str, events: np.ndarray, b: int) -> np.ndarray:
    panels = ROOT / "runs/round7" / name
    rows = np.load(panels / "test_rows.npy", mmap_mode="r")
    ids = np.load(panels / "test_ids.npy", mmap_mode="r")
    negatives = np.load(ROOT / "data/seq" / f"{name}_test_ns.npy", mmap_mode="r")
    np.testing.assert_array_equal(rows, np.arange(b, len(events)))
    np.testing.assert_array_equal(np.load(panels / "test_mult.npy"), np.ones(len(rows)))
    if (ids.shape != (len(rows), 101) or ids.dtype != np.int32
            or negatives.shape != (len(rows), 100)):
        raise ValueError("Expected full TGB-Seq lists")
    np.testing.assert_array_equal(ids[:, 0], events[b:, 1])
    for i in range(0, len(ids), 8192):
        np.testing.assert_array_equal(ids[i:i+8192, 1:], negatives[i:i+8192])
    return ids


def ranks(scores: np.ndarray) -> np.ndarray:
    from tgb_seq.LinkPred.evaluator import Evaluator

    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    pos, neg = scores[:, :1], scores[:, 1:]
    rr = 1 / (1 + (neg > pos).sum(1) + .5 * (neg == pos).sum(1))
    official = Evaluator().eval(pos[:, 0], neg)
    np.testing.assert_array_equal(rr.astype(np.float32), official)
    return rr


def vocabulary(events: np.ndarray, a: int, b: int) -> tuple[int, list[int]]:
    """Allow training sources to appear as destinations during validation."""
    n = int(events[:a, :2].max()) + 1
    vocab = [int(events[:b, 1].min()), int(events[:b, 1].max())]
    available = np.zeros(n, bool)
    available[events[:a, :2]] = True
    if vocab[1] >= n or not available[vocab[0]:vocab[1]+1].all():
        raise ValueError("Smoothing vocabulary outside known training nodes")
    return n, vocab


def run(name: str, wait_for_audit: bool = False) -> None:
    start = time.monotonic()
    out = ROOT / "runs/round13/count" / name
    out.mkdir(exist_ok=True, parents=True)
    events, a, b = load_events(name)
    lo, hi = map(int, (events[:a, 1].min(), events[:a, 1].max()))
    n, vocab = vocabulary(events, a, b)
    tau = int(events[b-1, 2]) - int(events[a, 2])
    recency = .01 * (int(events[a-1, 2]) - int(events[0, 2]))
    print(name, a, b, n, lo, hi, tau, recency, flush=True)
    history = count_native.CountHistory(n, vocab[1]-vocab[0]+1, tau, recency, FEATURES[name])
    results, mode = fit_both(history, events[:a], events[a:b], lo, hi)
    report = {"graph": name, "training_rows": a, "validation_rows": min(b-a, VALID_LIMIT),
              "training_vocab": [lo, hi], "tau": tau, "recency": recency, "extended": FEATURES[name],
              "smoothing_vocab": vocab, "strict": True, "models": results, "selected": BACKOFFS[mode]}
    save_json(out / "selection.json", report)
    print(name, "frozen", BACKOFFS[mode], round(time.monotonic() - start, 2), flush=True)
    weights = np.array([fit["weights"] for fit in results[mode]["fits"]])
    if wait_for_audit and name not in {"Flickr", "YouTube"}:
        marker = ROOT / "runs/round13" / name / "data_test.json"
        deadline = time.monotonic() + 3600
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing test panel audit {marker}")
            time.sleep(5)
    ids = check_test(name, events, b)
    test = events[b:]
    if ids.min() < vocab[0] or ids.max() > vocab[1]:
        raise ValueError("Unexpected new destination outside TGB-Seq range")
    all_rr = np.empty((len(SEEDS), len(ids)), dtype=np.float64)
    left = 0
    while left < len(test):
        end = min(len(test), left + 16_384)
        while end < len(test) and test[end-1, 2] == test[end, 2]:
            end += 1
        block = slice(left, end)
        rows = np.arange(end-left, dtype=np.int64)
        x = history.replay(test[block], rows, ids[block], mode, False)[0]
        for seed in SEEDS:
            s = np.einsum("ncd,d->nc", x, weights[seed], dtype=np.float64)
            all_rr[seed, block] = ranks(s)
        del x
        left = end
    mrr = all_rr.mean(1)
    for seed in SEEDS:
        path = out / f"single_count_{seed}_test.npy"
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, all_rr[seed])
        tmp.replace(path)
    report.update(test_rows=len(ids), test_mrr=mrr.tolist(), mean_mrr=float(mrr.mean()),
                  sd_mrr=float(mrr.std(ddof=1)), seconds=round(time.monotonic() - start, 2))
    save_json(out / "summary.json", report)
    print(name, report["selected"], mrr, report["mean_mrr"], report["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=FEATURES)
    parser.add_argument("--wait-for-audit", action="store_true",
                        help="Allow fitting during round13.data preparation. Wait for test audit.")
    args = parser.parse_args()
    for graph in args.graphs:
        run(graph, args.wait_for_audit)
