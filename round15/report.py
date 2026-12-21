"""Paired test estimates for the full panels and the separate extension."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from round8.run import SEEDS
from round10.stability import DRAWS
from round11.report import estimates
from round15 import counts
from round15.correction import ARMS
from round15.experiment import save_json
from round15.extension import EXTRA, NAMES, load_panel
from round15.flow import GRAPHS, OUT

ALL = (*GRAPHS, *NAMES)
KEYS = (*ARMS, *counts.ARMS)
PAIRS = (("flow", "calibration"), ("flow", "fixed"), ("flow", "equal"),
         ("flow", "ppr"), ("flow", "sum8"), ("flow", "tuned_age"),
         ("flow", "counts"), ("flow", "margin"), ("margin", "calibration"),
         ("protected_switch", "equal"), ("calibration", "fixed"),
         ("flow_counts", "counts"), ("flow_counts", "flow"),
         ("flow_counts", "ppr"), ("flow_counts", "sum8"), ("flow_counts", "fixed"),
         ("flow_counts", "equal"), ("flow_counts", "tuned_age"), ("equal", "ppr"),
         ("counts", "fixed"), ("flow_counts", "calibration"))
CONTRASTS = tuple(a + "-" + b for a, b in PAIRS)
INDICES = tuple((KEYS.index(a), KEYS.index(b)) for a, b in PAIRS)


def destination(name: str) -> Path:
    return (OUT if name in GRAPHS else EXTRA) / name


def blocks(name: str) -> np.ndarray:
    if name in GRAPHS:
        from round10.report import calendar
        dates, weights = calendar(name, "test")
        if not np.all(weights == 1):
            raise ValueError("Unexpected main-panel multiplicities")
        return dates
    events, rows, _ = load_panel(name, "test")
    tick = 1000 if name == "Reddit" else 1
    time = events[rows, 2].astype(np.int64)
    delta = time - time[0]
    return delta // 21600 if name == "coin" else (delta + 43200*tick) // (86400*tick)


def aggregate(name: str, ranks: np.ndarray, dates: np.ndarray) -> tuple[dict, np.ndarray]:
    if (ranks.shape != (len(KEYS), len(SEEDS), len(dates)) or not len(dates)
            or not np.all((ranks > 0) & (ranks <= 1))):
        raise ValueError("Bad rank matrix")
    means, draws = estimates(ranks, np.ones(len(dates)), dates, ALL.index(name), INDICES)
    sizes = np.unique(dates, return_counts=True)[1]
    out = dict(events=len(dates), blocks=len(sizes), max_block=int(sizes.max()),
               values={}, contrasts={})
    for k, y in zip(KEYS, means, strict=True):
        out["values"][k] = dict(mean=float(y.mean()), sd=float(y.std(ddof=1)), seeds=y.tolist())
    for k, (i, j), samples in zip(CONTRASTS, INDICES, draws, strict=True):
        d = means[i] - means[j]
        out["contrasts"][k] = dict(mean=float(d.mean()), wins=int((d > 0).sum()),
                                    interval=np.quantile(samples, [.025, .975]).tolist())
    return out, draws


def read(name: str) -> tuple[dict, np.ndarray]:
    root = destination(name)
    data = np.concatenate([np.stack([np.load(root / f"{stem}_{s}.npy") for s in SEEDS], axis=1)
                           for stem in ("test_rr", "counts_rr")], axis=0)
    dates = blocks(name)
    result, draws = aggregate(name, data, dates)
    fits = [json.loads((root / f"fit_{s}.json").read_text()) for s in SEEDS]
    for key in ("fixed", "age"):
        result[key + "_grid"] = [d[key] for d in fits]
    mask = np.load(root / "certified.npy")
    if mask.shape != (len(dates),) or mask.dtype != bool:
        raise ValueError("Bad certificate vector")
    ppr = data[KEYS.index("ppr")]
    if not np.all(ppr == ppr[:1]):
        raise ValueError("The PPR branch must be identical across seeds")
    np.testing.assert_array_equal(data[KEYS.index("protected_switch")],
                                  np.where(mask, ppr, data[KEYS.index("equal")]))
    for key, take in (("certified", mask), ("uncertified", ~mask)):
        if take.any():
            result[key] = dict(events=int(take.sum()), ppr_first=float((ppr[:, take] == 1).mean()),
                               values=dict(zip(KEYS, data[:, :, take].mean((1, 2)).tolist(), strict=True)))
    save_json(root / "report.json", result)
    return result, draws


def summary(graphs: tuple[str, ...], items: dict, draws: dict) -> dict:
    samples = np.mean([draws[n] for n in graphs], axis=0)
    if samples.shape != (len(PAIRS), DRAWS):
        raise ValueError("Incomplete bootstrap")
    result = dict(graphs=graphs, n=sum(items[n]["events"] for n in graphs), values={}, contrasts={})
    for k in KEYS:
        result["values"][k] = float(np.mean([items[n]["values"][k]["mean"] for n in graphs]))
    for k, vals in zip(CONTRASTS, samples, strict=True):
        effects = [items[n]["contrasts"][k]["mean"] for n in graphs]
        result["contrasts"][k] = dict(mean=float(np.mean(effects)),
                                      positive_graphs=int(np.count_nonzero(np.asarray(effects) > 0)),
                                      interval=np.quantile(vals, [.025, .975]).tolist())
    return result


def export(graphs: tuple[str, ...], stem: str) -> None:
    items, draws = {}, {}
    for name in graphs:
        items[name], draws[name] = read(name)
    result = summary(graphs, items, draws)
    report = dict(graphs=items, macro=result)
    # Descriptive sensitivity after seeing the concentrated Taobao time blocks.
    if "Taobao" in graphs:
        report["without_taobao"] = summary(tuple(g for g in graphs if g != "Taobao"), items, draws)
    save_json(OUT / f"{stem}.json", report)
    fields = ["graph", "events", "blocks", "estimate", "mean", "sd", "wins", "lo", "hi",
              *(f"seed_{i}" for i in SEEDS)]
    with (OUT / f"{stem}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, data in items.items():
            base = dict(graph=name, events=data["events"], blocks=data["blocks"])
            for k, v in data["values"].items():
                writer.writerow(dict(**base, estimate=k, mean=v["mean"], sd=v["sd"],
                                     **dict(zip(fields[-len(SEEDS):], v["seeds"], strict=True))))
            for k, v in data["contrasts"].items():
                writer.writerow(dict(**base, estimate=k, mean=v["mean"], wins=v["wins"],
                                     lo=v["interval"][0], hi=v["interval"][1]))
        for label in ("macro", "without_taobao"):
            if label not in report:
                continue
            stats = report[label]
            for k, value in stats["values"].items():
                writer.writerow(dict(graph=label, events=stats["n"], estimate=k, mean=value))
            for k, contrast in stats["contrasts"].items():
                writer.writerow(dict(graph=label, events=stats["n"], estimate=k, mean=contrast["mean"],
                                     lo=contrast["interval"][0], hi=contrast["interval"][1]))
    print(stem, result["n"], result["values"])
    for k in ("flow-calibration", "flow-fixed", "flow_counts-counts"):
        print(k, result["contrasts"][k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    export(GRAPHS, "main")
    if args.extension:
        export(NAMES, "extension")
