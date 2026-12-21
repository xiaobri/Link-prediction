"""Score the extension panels using the initial protocol and fixed PPR parameters."""
import argparse
from dataclasses import asdict
import json
import time

import numpy as np

from round13.ppr import CONFIGS, Config, reciprocal
from round15.age import weights
from round15.flow import OUT, predict

EXTRA = OUT.parent / "round15-extra"
OTHER_SEQ = ("Yelp", "Taobao", "WikiLink")
TGB = ("review", "coin", "flight")
SMALL = ("Wikipedia", "Reddit", "LastFM", "UCI", "Flights")
NAMES = OTHER_SEQ + TGB + SMALL
# Table 5, Time-decay PPR. 'Flights' and 'flight' are separate benchmarks.
SETTINGS = {**{n: CONFIGS[n] for n in OTHER_SEQ},
            "Wikipedia": Config(7, .9, 5, "last"),
            "Reddit": Config(7, .6, 3, "sum"),
            "LastFM": Config(7, .4, 4, "sum"),
            "UCI": Config(1, 0., 3, "last"),
            "Flights": Config(30, .8, 3, "sum"),
            "review": Config(90, 0., 31, "sum"),
            "coin": Config(1, .9, 9, "sum"),
            "flight": Config(30, .2, 1, "sum")}


def load_panel(name: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dest = EXTRA / name
    history = dest if name in SMALL else OUT.parent / "round7" / name
    events = np.load(history / "events.npy", mmap_mode="r")
    rows, ids = [np.load(dest / f"{split}_{k}.npy", mmap_mode="r") for k in ("rows", "ids")]
    if (not 0 < len(rows) <= 4096 or ids.shape[0] != len(rows)
            or not np.array_equal(events[rows, 1], ids[:, 0]) or np.any(np.diff(rows) <= 0)):
        raise ValueError("Misaligned extension panel")
    return events, rows, ids


def for_diffusion(name: str, events: np.ndarray) -> tuple[np.ndarray, Config]:
    """Recenter Reddit timestamps to retain milliseconds in signed 32 bits."""
    cfg = SETTINGS[name]
    if name == "Reddit":
        midpoint = (int(events[0, 2]) + int(events[-1, 2]) + 1) // 2
        shifted = events.astype(np.int64)
        shifted[:, 2] -= midpoint
        cfg = Config(cfg.half_life_days * 1000, cfg.restart, cfg.steps, cfg.aggregate)
    else:
        shifted = events
    result = shifted.astype(np.int32, copy=False)
    if not np.array_equal(shifted, result):
        raise ValueError("Events outside the range supported by the sparse engine")
    return result, cfg


def run(name: str, split: str, job: str, threads: int) -> None:
    dest = EXTRA / name
    events, rows, ids = load_panel(name, split)
    started = time.monotonic()
    if job == "age":
        result = weights(events, rows, ids)
        if result.min() < 0 or result.max() >= 1 or not np.isfinite(result).all():
            raise ValueError("Invalid ages")
    else:
        history, cfg = for_diffusion(name, events)
        result = predict(history, rows, ids, cfg, threads)
        rr = reciprocal(result[..., 0])
        if name in OTHER_SEQ and split == "test":
            previous = OUT.parent / "round13/ppr" / name
            original = np.load(previous / "sample_test_scores.npy")
            np.testing.assert_allclose(result[..., 0], original, rtol=1e-13, atol=0.)
            np.testing.assert_array_equal(rr, np.load(previous / "sample_test_rr.npy"))
        info = dict(name=name, split=split, config=asdict(SETTINGS[name]), mrr=rr.mean(),
                    n=len(rows), threads=threads, seconds=time.monotonic()-started)
        (dest / f"{split}_flow.json").write_text(json.dumps(info, indent=2) + "\n")
    tmp = dest / f"{split}_{job}.tmp.npy"
    np.save(tmp, result)
    tmp.replace(dest / f"{split}_{job}.npy")
    print(name, split, job, result.shape, time.monotonic()-started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=NAMES)
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    parser.add_argument("--job", choices=("age", "flow", "both"), default="both")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    for graph in args.graphs:
        for section in (("val", "test") if args.split == "both" else (args.split,)):
            for part in (("age", "flow") if args.job == "both" else (args.job,)):
                run(graph, section, part, args.threads)
