"""Event-weighted MRR, paired seed/time intervals and equal-graph summaries."""

import argparse
import json
import time

import numpy as np

from round10.stability import DRAWS, crossed
from round15.extension import NAMES
from round15.flow import GRAPHS
from round16.effects import GROUPS, blocks, write_csv
from round16.ppr import label
from round16.protocol import OUT, PUBLISHED, load
from round16.rank import KEYS, MODES

PAIRS = (
    ("flow", "calibration"),
    ("flow_counts", "counts"),
    ("flow_counts", "ppr"),
    ("flow_counts", "sum8"),
    ("flow", "ppr"),
    ("flow", "counts"),
    ("sum8", "ppr"),
    ("fixed", "ppr"),
    ("calibration", "fixed"),
)


def totals(
    rank2: np.ndarray, mult: np.ndarray, dates: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray]:
    if (
        rank2.shape != (len(mult), 5, len(KEYS))
        or not len(mult)
        or rank2.dtype != np.uint8
        or dates.shape != mult.shape
        or np.any(mult < 1)
        or np.any(np.diff(dates) < 0)
    ):
        raise ValueError("Invalid rank panel")
    starts = np.r_[0, np.flatnonzero(np.diff(dates)) + 1]
    counts = np.add.reduceat(mult.astype(np.float64), starts)
    mass = np.zeros((len(starts), 5, len(KEYS)))
    # Avoid expanding large event multiplicities or loading all seeds in float64.
    for lo in range(0, len(mult), 32768):
        sl = slice(lo, lo + 32768)
        values = rank2[sl]
        if (
            values.min() < 2
            or values.max() > width * 2
            or not np.all(values[:, :, 0] == values[:, :1, 0])
        ):
            raise ValueError("Invalid midranks or varying PPR across training seeds")
        first = int(np.searchsorted(starts, lo, side="right") - 1)
        local = np.r_[0, np.flatnonzero(np.diff(dates[sl])) + 1]
        subtotal = np.add.reduceat((2.0 * mult[sl, None, None]) / values, local, axis=0)
        mass[first : first + len(local)] += subtotal
    return mass.transpose(2, 1, 0), counts


def contrast_draws(mass: np.ndarray, counts: np.ndarray, name: str) -> np.ndarray:
    g = (*GRAPHS, *NAMES).index(name)
    differences = np.stack([mass[KEYS.index(a)] - mass[KEYS.index(b)] for a, b in PAIRS])
    seeds = np.random.default_rng(1717 + g).integers(5, size=(DRAWS, 5))
    return crossed(differences, counts, seeds, np.random.default_rng(717 + g))


def result(name: str, mode: str) -> None:
    directory = OUT / name
    dest = directory / f"{mode}_stats.npz"
    events, rows, ids, mult = load(name)
    ranks = np.load(directory / f"{mode}_rank2.npy", mmap_mode="r")
    dates = blocks(name, events[rows, 2])
    mass, counts = totals(ranks, mult, dates, ids.shape[1] if mode == "original" else 101)
    means = mass.sum(2) / counts.sum()
    samples = contrast_draws(mass, counts, name)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        means=means,
        draws=samples,
        events=int(counts.sum()),
        blocks=len(counts),
        max_block=int(counts.max()),
        methods=np.array(KEYS),
        pairs=np.array(PAIRS),
    )
    tmp.replace(dest)
    print(
        name, mode, int(counts.sum()), dict(zip(KEYS, means.mean(1).round(7).tolist())), flush=True
    )


def export() -> None:
    table, details, candidates, intervals = [], [], [], []
    for name in PUBLISHED:
        c = json.loads((OUT / name / "candidates_check.json").read_text())
        for k in MODES:
            part = c[k]
            row = dict(
                graph=label(name),
                panel=k,
                events=c["events"],
                lists=c["queries"],
                source=c["original_source"] if k == "original" else "history_uniform",
                negatives=part["negatives_per_list"],
                positions=part["negative_positions"],
            )
            for key, values in part.items():
                if isinstance(values, dict):
                    row.update({f"{key}_{field}": v for field, v in values.items()})
            candidates.append(row)
    for mode in MODES:
        data = {}
        for name in PUBLISHED:
            with np.load(OUT / name / f"{mode}_stats.npz") as stored:
                data[name] = {k: stored[k] for k in stored.files}
            s = data[name]
            check = json.loads((OUT / name / "ppr.json").read_text())
            if (
                s["events"] != check["events"]
                or s["means"].shape != (len(KEYS), 5)
                or s["draws"].shape != (len(PAIRS), DRAWS)
                or not np.array_equal(s["methods"], KEYS)
                or not np.array_equal(s["pairs"], PAIRS)
            ):
                raise ValueError("Incomplete panel")
            np.testing.assert_allclose(s["means"][0], check[f"{mode}_strict"], atol=1e-10, rtol=0.0)
            for method, values in zip(KEYS, s["means"], strict=True):
                details.append(
                    dict(
                        graph=label(name),
                        panel=mode,
                        method=method,
                        mean=values.mean(),
                        sd=values.std(ddof=1),
                        **{f"seed_{i}": value for i, value in enumerate(values)},
                    )
                )
        groups = {**{label(g): (g,) for g in PUBLISHED}, **GROUPS}
        for key, names in groups.items():
            events = sum(int(data[g]["events"]) for g in names)
            means = np.stack([data[g]["means"] for g in names])
            samples = np.mean([data[g]["draws"] for g in names], axis=0)
            base = dict(graph=key, panel=mode, graphs=len(names), events=events)
            table.append(dict(**base, **dict(zip(KEYS, means.mean((0, 2)), strict=True))))
            for (a, b), sample in zip(PAIRS, samples, strict=True):
                diff = means[:, KEYS.index(a)] - means[:, KEYS.index(b)]
                lo, hi = np.quantile(sample, [0.025, 0.975])
                intervals.append(
                    dict(
                        **base,
                        comparison=f"{a}-{b}",
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        graphs_up=int((diff.mean(1) > 0).sum()),
                        seed_pairs_up=int((diff > 0).sum()),
                        blocks=int(data[names[0]]["blocks"]) if len(names) == 1 else "",
                        largest_block=int(data[names[0]]["max_block"]) if len(names) == 1 else "",
                    )
                )
    write_csv(OUT / "full.csv", table)
    write_csv(OUT / "seeds.csv", details)
    write_csv(OUT / "contrasts.csv", intervals)
    write_csv(OUT / "candidates.csv", candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    todo = [(g, k) for g in (args.graphs or PUBLISHED) for k in MODES]
    if not set(args.graphs).issubset(PUBLISHED):
        parser.error("Unknown graph")
    while todo:
        for graph, mode in list(todo):
            if args.wait and not (OUT / graph / f"{mode}_rank2.npy").exists():
                continue
            if not args.wait or not (OUT / graph / f"{mode}_stats.npz").exists():
                result(graph, mode)
            todo.remove((graph, mode))
        if todo:
            time.sleep(15)
    if args.export:
        if args.wait:
            while not all((OUT / g / "ppr.json").exists() for g in PUBLISHED):
                time.sleep(15)
        export()
