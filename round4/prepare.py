"""Fresh temporal splits, query-aligned candidate panels, and replay of past events only."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from round4.config import DATA, ROOT, EXTERNAL, NAMES, PURE, TEST
from round4.stream import Replay
from round4.sample import Pool, recent_start
from round4.cache import cache


def events_for(name: str) -> np.ndarray:
    frame = pd.read_csv(DATA/name/"edge_list.csv", usecols=["u","i","ts","r"], dtype=np.int32)
    e = np.ascontiguousarray(frame[["u","i","ts","r"]].to_numpy())
    if name == "GDELT":
        e[:, 2] //= 15
    assert np.all(np.diff(e[:,2]) >= 0) and np.min(e[:,[0,1,3]]) > 0
    return e


def read_events(name: str) -> np.ndarray:
    if name == "reddit":
        from round4.reddit import table, to_events
        return to_events(table())
    if name not in EXTERNAL:
        return events_for(name)
    file = DATA / "jodie" / (name + ".csv")
    # Extra columns have no individual CSV header. Only read the first three fields.
    with file.open("rb") as f:
        next(f)
        rows = [line.split(b",", 3)[:3] for line in f if line.strip()]
    raw = np.array(rows, dtype=np.float64)
    assert np.isfinite(raw).all() and np.all(raw >= 0)
    assert np.all(raw == np.floor(raw)) and raw.max() < 2**31 - 1
    out = np.ones((len(raw), 4), np.int32)
    out[:, :3] = raw
    out[:, 0] += 1
    out[:, 1] += out[:, 0].max() + 1
    assert np.all(np.diff(out[:, 2]) >= 0)
    return out


def make_panels(pool: Pool, cuts: np.ndarray) -> dict:
    early = np.quantile(pool.e[:, 2], .18)
    train = pool.queries(early, cuts[0], 12288, 2701)
    val = pool.queries(cuts[0], cuts[1], 3000, 2702)
    rows = np.concatenate([pool.queries(a, b, 1000, 4200 + i, skip=2703 + i)
                           for i, (a, b) in enumerate(zip(cuts[1:-1], cuts[2:]))])
    # Match round 3 exactly, including its assignment of pure training samplers.
    kinds = np.random.default_rng(3344).permutation(len(train)) % 3
    train_v = np.empty((len(train), 48), np.int32)
    for i, mode in enumerate(PURE):
        cand, _ = pool.sample_lists(train, 48, 1100 + i, mode)
        train_v[kinds == i] = cand[kinds == i]
    panels = {"train": (train, train_v, np.eye(3, dtype=np.float32)[kinds])}
    for i, mode in enumerate(("hidden", "neighbors")):
        panels["cal_" + mode] = val, *pool.sample_lists(val, 101, 4300 + i, mode)
    for i, mode in enumerate(TEST):
        panels[mode] = rows, *pool.sample_lists(rows, 101, 4400 + i, mode)
    return panels


def replay(folder: Path, events: np.ndarray, docs: np.ndarray, cuts: np.ndarray,
           panels: dict, unit: float) -> None:
    width = int(events[:, :2].max()) + 1
    state = Replay(width, docs, len(events), unit)
    counts = np.zeros(width, dtype=np.int64)
    recent = np.zeros_like(counts)
    arrays, tasks = {}, {}
    for panel, (rows, cand, w) in panels.items():
        assert np.all(np.diff(rows) > 0)
        ts, src = events[rows, 2], events[rows, 0]
        assert np.array_equal(cand[:, 0], events[rows, 1])
        split = np.r_[0, np.flatnonzero(np.diff(ts)) + 1, len(ts)]
        for i, j in zip(split[:-1], split[1:]):
            tasks.setdefault(int(ts[i]), []).append((panel, i, j))
        def allocate(suffix: str, shape: tuple, dtype: type) -> np.ndarray:
            return np.lib.format.open_memmap(folder / (panel + suffix + ".npy"), "w+",
                                            dtype=dtype, shape=shape)
        arrays[panel] = (allocate("", (*cand.shape, 54), np.float32),
                         allocate("_support", (len(rows),), np.int32))
        np.savez(folder / (panel + ".npz"), rows=rows, u=src, t=ts, v=cand, weights=w,
                 period=np.searchsorted(cuts[2:4], ts, side="left"))
    times = sorted(tasks)
    ends = np.searchsorted(events[:, 2], times)
    last = first = m = 0
    for t, h, r in zip(times, ends, recent_start(ends)):
        if last != h:
            block = events[last:h]
            state.update(block)
            ids = np.unique(block[:, 1]) if h - last > 1 else block[:, 1]
            m += int((counts[ids] == 0).sum())
            np.add.at(counts, block[:, 1], 1)
            np.add.at(recent, block[:, 1], 1)
            np.add.at(recent, events[first:r, 1], -1)
            last, first = h, r
        for panel, i, j in tasks[t]:
            rows, cand, _ = panels[panel]
            x, support = arrays[panel]
            v = cand[i:j]
            buf = np.empty((*v.shape, 54), np.float32)
            state.score(events[rows[i:j], 0], v, t, buf)
            x[i:j] = buf
            x[i:j, :, 34] = np.log(counts[v] * (m / h))
            x[i:j, :, 35] = np.log(.1 + .9 * recent[v] * (m / (h - r)))
            support[i:j] = m
    for x, support in arrays.values():
        assert np.isfinite(x).all() and (support >= x.shape[1]).all()
        x.flush()
        support.flush()


def prepare(name: str) -> None:
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "replay.json"
    if marker.is_file():
        return
    begin = time.monotonic()
    e = read_events(name)
    low, mid, high = (.7, .85, 1.) if name in EXTERNAL else (.55, .60, .70)
    cuts = np.quantile(e[:, 2], np.r_[low, np.linspace(mid, high, 4)], method="lower")
    assert np.all(np.diff(cuts) > 0)
    e = e[:np.searchsorted(e[:, 2], cuts[-1], side="right")]
    unit = max(1., (cuts[0] - e[0, 2]) / 120.)
    if name in EXTERNAL:
        docs = np.zeros((2, 384), dtype=np.int8)
        np.save(folder / "events.npy", e)
    else:
        cache(name)
        docs = np.load(folder / "lex.npy", mmap_mode="r")
    print(name, len(e), cuts, len(np.unique(e[:, 1])), "destinations")
    pool = Pool(e)
    panels = make_panels(pool, cuts)
    if name in EXTERNAL:
        from round4.catalog import catalog
        catalog(folder, e, panels["hidden"][0], unit)
    del pool
    print(name, "panels ready", round(time.monotonic() - begin, 1))
    replay(folder, e, docs, cuts, panels, unit)
    meta = dict(name=name, events=len(e), cuts=cuts.tolist(), unit=unit,
                seconds=round(time.monotonic() - begin, 1))
    marker.write_text(json.dumps(meta, indent=2))
    print(name, "replay complete", meta["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=NAMES)
    for dataset in parser.parse_args().names:
        prepare(dataset)
