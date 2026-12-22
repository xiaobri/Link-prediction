"""Separate the effects of refresh, sampling at matched width, and list length."""

import csv
from pathlib import Path

import numpy as np

from round10.stability import DRAWS, crossed
from round15.extension import NAMES
from round15.flow import GRAPHS
from round16.protocol import OUT, PUBLISHED

GROUPS = {
    "all14": tuple(PUBLISHED),
    "previous11": NAMES,
    "previous3": GRAPHS,
    "previous11_without_taobao": tuple(g for g in NAMES if g != "Taobao"),
}
# Columns are original replay, original strict, uniform matched, uniform 100.
STEPS = {"refresh": (0, 1), "sampling": (1, 2), "width": (2, 3), "joint": (0, 3)}


def blocks(name: str, times: np.ndarray) -> np.ndarray:
    tick = 1000 if name == "Reddit" else 1
    offset = times.astype(np.int64) - int(times[0])
    return offset // 21600 if name == "coin" else (offset + 43200 * tick) // (86400 * tick)


def summarize(name: str, rr: np.ndarray, times: np.ndarray, mult: np.ndarray) -> dict:
    """Resample whole blocks, preserving multiplicity and matching all conditions."""
    if (
        rr.shape != (4, len(mult))
        or times.shape != mult.shape
        or not np.all((rr > 0) & (rr <= 1))
        or np.any(rr[3] > rr[2])
        or np.any(mult < 1)
        or np.any(np.diff(times) < 0)
    ):
        raise ValueError("Invalid paired PPR inputs or non-nested candidate lists")
    ids = blocks(name, times)
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    counts = np.add.reduceat(mult.astype(np.float64), starts)
    values = np.add.reduceat(rr * mult, starts, axis=1)
    mass = np.stack([values[j] - values[i] for i, j in STEPS.values()])
    draws = crossed(
        mass[:, None, :],
        counts,
        np.zeros((DRAWS, 1), dtype=int),
        np.random.default_rng(717 + (*GRAPHS, *NAMES).index(name)),
    )
    up = [mult[rr[j] > rr[i]].sum() for i, j in STEPS.values()]
    down = [mult[rr[j] < rr[i]].sum() for i, j in STEPS.values()]
    return dict(
        events=mult.sum(), means=values.sum(1) / counts.sum(), draws=draws, up=up, down=down
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export_effects(comparison: list[dict]) -> None:
    summaries = {}
    groups = {}
    for name, c in zip(PUBLISHED, comparison, strict=True):
        with np.load(OUT / name / "effects.npz") as data:
            summary = summaries[name] = dict(data)
        keys = ("replay_mrr", "original_strict", "uniform_at_original_width", "uniform_strict")
        np.testing.assert_allclose(summary["means"], [c[k] for k in keys], atol=1e-10, rtol=0)
        if (
            summary["events"] != c["events"]
            or summary["up"][0] + summary["down"][0] != c["changed_by_refresh"]
        ):
            raise ValueError("Unmatched event totals or refresh counts")
        groups[c["graph"]] = (name,)
    rows = []
    for title, names in {**groups, **GROUPS}.items():
        entries = [summaries[g] for g in names]
        events = sum(int(s["events"]) for s in entries)
        means = np.mean([s["means"] for s in entries], axis=0)
        intervals = np.quantile(
            np.mean([s["draws"] for s in entries], axis=0), [0.025, 0.975], axis=1
        )
        for k, (effect, (i, j)) in enumerate(STEPS.items()):
            up, down = [sum(int(s[field][k]) for s in entries) for field in ("up", "down")]
            rows.append(
                dict(
                    graph=title,
                    graphs=len(names),
                    events=events,
                    effect=effect,
                    before=means[i],
                    after=means[j],
                    delta=means[j] - means[i],
                    low=intervals[0, k],
                    high=intervals[1, k],
                    events_up=up,
                    events_same=events - up - down,
                    events_down=down,
                )
            )
    write_csv(OUT / "ppr-effects.csv", rows)
