"""Four paired rankers on first and repeat interactions, with event multiplicities."""

import argparse
from dataclasses import dataclass

import numpy as np

from round10.stability import DRAWS
from round15.extension import NAMES
from round15.flow import GRAPHS
from round16.effects import blocks, write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED, load
from round16.rank import MODES, SEEDS
from round17 import METHODS, OUT, PREVIOUS

PAIRS = tuple((i, j) for i in range(1, len(METHODS)) for j in range(i))
METRICS = ("mrr", "hits1", "hits10")
GROUPS = ("all", "first", "repeat")


@dataclass
class Totals:
    # Entries along the first dimension are first and repeat, respectively.
    counts: np.ndarray  # group, block
    mass: np.ndarray  # group, block, metric, method, seed
    changes: np.ndarray  # group, non-PPR method, seed, change

    def select(self, group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keep the original time grid, dropping blocks with zero events in this group."""
        def pick(x: np.ndarray) -> np.ndarray:
            return x.sum(axis=0) if group == "all" else x[GROUPS.index(group) - 1]

        counts = pick(self.counts)
        present = counts > 0
        return counts[present], pick(self.mass)[present], pick(self.changes)


def totals(
    rank2: np.ndarray, mult: np.ndarray, dates: np.ndarray, repeat: np.ndarray, width: int
) -> Totals:
    """Aggregate strict top-1 transitions and changes in midrank in one bounded pass."""
    if (
        rank2.shape != (len(mult), len(SEEDS), len(METHODS))
        or rank2.dtype != np.uint8
        or not 2 <= width <= 101
        or mult.ndim != 1
        or mult.dtype.kind not in "iu"
        or not len(mult)
        or np.any(mult < 1)
        or dates.shape != mult.shape
        or np.any(dates[1:] < dates[:-1])
        or repeat.shape != mult.shape
        or repeat.dtype != bool
    ):
        raise ValueError("Invalid rank or grouping panel")
    bins = dates[np.r_[True, dates[1:] != dates[:-1]]]
    counts = np.zeros((2, len(bins)), np.int64)
    mass = np.zeros((*counts.shape, len(METRICS), len(METHODS), len(SEEDS)))
    changes = np.zeros((2, len(METHODS) - 1, len(SEEDS), 4), np.int64)
    for start in range(0, len(mult), 32768):
        sl = slice(start, start + 32768)
        panel = rank2[sl]
        if (
            panel.min() < 2
            or panel.max() > 2 * width
            or not np.all(panel[:, :, 0] == panel[:, :1, 0])
        ):
            raise ValueError("Invalid midranks or varying PPR across seeds")
        for g, take in enumerate((~repeat[sl], repeat[sl])):
            if not take.any():
                continue
            t = dates[sl][take]
            offsets = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
            idx = np.searchsorted(bins, t[offsets])
            w = mult[sl][take].astype(np.int64)
            counts[g, idx] += np.add.reduceat(w, offsets)
            r = panel[take].transpose(0, 2, 1)
            weights = w[:, None, None]
            for m, value in enumerate((2.0 / r, r == 2, r <= 20)):
                mass[g, idx, m] += np.add.reduceat(value * weights, offsets, axis=0)
            ppr, other = r[:, :1], r[:, 1:]
            flags = (
                (ppr > 2) & (other == 2),
                (ppr == 2) & (other > 2),
                other < ppr,
                other > ppr,
            )
            for i, flag in enumerate(flags):
                changes[g, :, :, i] += (flag * weights).sum(axis=0)
    if counts.sum() != mult.sum():
        raise ValueError("Lost events while partitioning the test panel")
    return Totals(counts, mass, changes)


def paired_draws(name: str, mass: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Same seed/block draws as round 16, using block frequencies to limit memory."""
    graph = (*GRAPHS, *NAMES).index(name)
    n = len(SEEDS)
    seeds = np.random.default_rng(1717 + graph).integers(n, size=(DRAWS, n))
    rng = np.random.default_rng(717 + graph)
    delta = np.stack([mass[:, :, i] - mass[:, :, j] for i, j in PAIRS], axis=2)
    # [metric, comparison, seed, block]
    delta = np.ascontiguousarray(delta.transpose(1, 2, 3, 0))
    result = np.empty((*delta.shape[:2], DRAWS))
    b = len(counts)
    for start in range(0, DRAWS, 256):
        sl = slice(start, start + 256)
        fit = seeds[sl]
        idx = np.arange(len(fit))[:, None]
        sampled = rng.integers(b, size=(len(fit), b)) + idx * b
        freq = np.bincount(sampled.ravel(), minlength=len(fit) * b).reshape(-1, b).astype(float)
        scores = delta @ freq.T
        result[..., sl] = scores[..., fit, idx].mean(-1) / (freq @ counts)
    return result


def result(name: str) -> None:
    """Check every PPR midrank against the frozen round 16 panel and cache totals."""
    events, rows, ids, mult = load(name)
    dates = blocks(name, events[rows, 2])
    folder = OUT / name
    repeat = np.load(folder / "repeat.npy", mmap_mode="r")
    for mode in MODES:
        ranks = np.load(folder / f"{mode}_rank2.npy", mmap_mode="r")
        ref = np.load(PREVIOUS / name / f"{mode}_rank2.npy", mmap_mode="r")
        np.testing.assert_array_equal(ranks[:, 0, 0], ref[:, 0, 0])
        stats = totals(ranks, mult, dates, repeat, ids.shape[1] if mode == "original" else 101)
        path = folder / f"{mode}_stats.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, graph=name, panel=mode, methods=METHODS, metrics=METRICS,
                 counts=stats.counts, mass=stats.mass, changes=stats.changes)
        tmp.replace(path)
        print(name, mode, "first/repeat events", stats.counts.sum(1).tolist(), flush=True)


def read(name: str, mode: str) -> Totals:
    folder = OUT / name
    path = folder / f"{mode}_stats.npz"
    for source in (folder / "repeat.npy", folder / f"{mode}_rank2.npy"):
        if source.stat().st_mtime_ns > path.stat().st_mtime_ns:
            raise ValueError(f"Stale statistics for {source}")
    with np.load(path) as d:
        if (d["graph"] != name or d["panel"] != mode
                or not np.array_equal(d["methods"], METHODS)
                or not np.array_equal(d["metrics"], METRICS)):
            raise ValueError(f"Unexpected statistics for {name} {mode}")
        return Totals(d["counts"], d["mass"], d["changes"])


def seed_fields(values: np.ndarray | None) -> dict:
    fields = {f"seed_{s}": values[s] if values is not None else "" for s in SEEDS}
    if values is None:
        return dict(sd="", **fields)
    return dict(sd=values.std(ddof=1) if np.ptp(values) else 0.0, **fields)


def transition_rows(base: dict, correct: int, changes: np.ndarray) -> list[dict]:
    """Pool events across graphs and report one average test pass, never five copies."""
    events = base["events"]
    wrong = events - correct
    rows = []
    for method, values in zip(METHODS[1:], changes, strict=True):
        corrected, broken, improved, worsened = values.T
        same = events - improved - worsened
        if (np.any(values < 0) or np.any(same < 0)
                or np.any(corrected > np.minimum(improved, wrong))
                or np.any(broken > np.minimum(worsened, correct))):
            raise ValueError("Inconsistent PPR transitions")
        # Form net and same as integers before averaging across the five test runs.
        stats = np.column_stack((values, corrected - broken, same))
        for seed in (*SEEDS, "mean"):
            fixed, lost, up, down, net, unchanged = (
                stats.mean(axis=0) if seed == "mean" else stats[seed]
            )
            rows.append(dict(
                **base, method=method, seed=seed, ppr_wrong=wrong, ppr_correct=correct,
                corrected=fixed, broken=lost, net=net,
                corrected_rate=fixed / wrong if wrong else "",
                broken_rate=lost / correct if correct else "",
                improved=up, same=unchanged, worsened=down,
            ))
    return rows


def tables(mode: str, data: dict[str, Totals]) -> tuple[list[dict], list[dict], list[dict]]:
    details, contrasts, transitions = [], [], []
    groups = {label(g): (g,) for g in data}
    groups["all14"] = tuple(data)
    groups["without_taobao"] = tuple(g for g in data if g != "Taobao")
    for group in GROUPS:
        by_graph = {name: t.select(group) for name, t in data.items()}
        draws = {}
        means = {}
        for name, (counts, mass, changes) in by_graph.items():
            if not len(counts):
                continue
            hits = mass[:, METRICS.index("hits1")].sum(axis=0)
            np.testing.assert_array_equal(hits[1:] - hits[:1], changes[..., 0] - changes[..., 1])
            means[name] = mass.sum(axis=0) / counts.sum()
            draws[name] = paired_draws(name, mass, counts)
        for title, members in groups.items():
            names = [g for g in members if g in means]
            events = sum(int(by_graph[g][0].sum()) for g in names)
            base = dict(graph=title, panel=mode, group=group, graphs=len(names), events=events)
            if len(members) == 1:
                sizes = by_graph[members[0]][0]
                base.update(blocks=len(sizes), largest_block=int(sizes.max(initial=0)))
            else:
                base.update(blocks="", largest_block="")
            # Empty cells have zero events and undefined scores. They carry no macro weight.
            if names:
                per_graph = np.stack([means[g] for g in names])
                scores = per_graph.mean(axis=0)
                samples = np.mean([draws[g] for g in names], axis=0)
                low, high = np.quantile(samples, [0.025, 0.975], axis=-1)
            for m, metric in enumerate(METRICS):
                for k, method in enumerate(METHODS):
                    values = scores[m, k] if names else None
                    details.append(dict(**base, metric=metric, method=method,
                                        mean=values.mean() if names else "", **seed_fields(values)))
                for p, (i, j) in enumerate(PAIRS):
                    delta = per_graph[:, m, i] - per_graph[:, m, j] if names else None
                    contrasts.append(dict(
                        **base, metric=metric, comparison=f"{METHODS[i]}-{METHODS[j]}",
                        delta=delta.mean() if names else "",
                        low=low[m, p] if names else "", high=high[m, p] if names else "",
                        graphs_up=int((delta.mean(axis=1) > 0).sum()) if names else 0,
                        seed_pairs_up=int((delta > 0).sum()) if names else 0,
                        **seed_fields(delta.mean(axis=0) if names else None),
                    ))
            correct = sum(int(by_graph[g][1][:, METRICS.index("hits1"), 0, 0].sum()) for g in names)
            changes = sum((by_graph[g][2] for g in names),
                          start=np.zeros((len(METHODS) - 1, len(SEEDS), 4), np.int64))
            transitions.extend(transition_rows(base, correct, changes))
    return details, contrasts, transitions


def export() -> None:
    results = [[], [], []]
    for mode in MODES:
        data = {g: read(g, mode) for g in PUBLISHED}
        for rows, extra in zip(results, tables(mode, data), strict=True):
            rows.extend(extra)
    for stem, rows in zip(("seeds", "contrasts", "corrections"), results, strict=True):
        write_csv(OUT / f"{stem}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--export", action="store_true", help="Export all 14 complete graphs")
    parser.add_argument("--cached", action="store_true", help="Export from existing block totals")
    args = parser.parse_args()
    if not set(args.graphs).issubset(PUBLISHED):
        parser.error("Unknown graph")
    if args.cached and args.graphs:
        parser.error("--cached uses all graphs")
    if not args.cached:
        for graph in args.graphs or PUBLISHED:
            result(graph)
    if args.export or args.cached:
        export()
