"""Produce auditable per-graph estimates from paired reciprocal ranks."""
import argparse
import json
from pathlib import Path

import numpy as np

from round7.data import SIZES
from round8.run import SEEDS
from round9.report import subsets
from round10.prepare import folder as records
from round10.report import calendar, support
from round11.report import estimates, read
from round13.evaluate import SWAP, protocol, ranks_file
from round13.train import COMPRESSED, GRAPHS, OLD, OUT, SEQ

ARMS = OLD + COMPRESSED + (SWAP,)
CONTRASTS = (("mean8", "fixed"), ("sum8", "fixed"), ("swap", "fixed"),
             ("mean8", "swap"), ("fixed", "paths"), ("rerank", "fixed"),
             ("sum8", "base"), ("paths", "base"), ("pooled", "paths"))
EXTERNAL = (("sum8", "ppr"), ("sum8", "count"), ("mix_sum8", "ppr"),
            ("mix_sum8", "sum8"), ("mix_sum8", "mix_base"), ("mix_sum8", "rerank"))


def coverage(name: str, n: int, width: int) -> dict[str, np.ndarray]:
    raw = np.load(records(name) / "test_paths.npy", mmap_mode="r")
    pos, high = support(raw, n, width+1)
    return {"max01": high <= 1, "max24": (high >= 2) & (high <= 4), "max58": high >= 5,
            "supported": pos > 0, "unsupported": pos == 0}


def describe(data: dict[str, np.ndarray], w: np.ndarray, blocks: np.ndarray,
             name: str, pairs: tuple[tuple[str, str], ...]) -> dict:
    keys = tuple(data)
    pairs = tuple((a, b) for a, b in pairs if a in data and b in data)
    indices = tuple((keys.index(a), keys.index(b)) for a, b in pairs)
    means, samples = estimates(np.stack(list(data.values())), w, blocks, GRAPHS.index(name), indices)
    results = dict(events=int(w.sum()), queries=len(w), blocks=len(np.unique(blocks)),
                   mrr={}, contrasts={})
    for key, y in zip(keys, means, strict=True):
        results["mrr"][key] = dict(mean=float(y.mean()), sd=float(y.std(ddof=1)), seeds=y.tolist())
    for (i, j), sample in zip(indices, samples, strict=True):
        delta = means[i]-means[j]
        results["contrasts"][keys[i]+"-"+keys[j]] = dict(
            mean=float(delta.mean()), wins=int((delta > 0).sum()),
            interval=np.quantile(sample, [.025, .975]).tolist())
    return results


def stack(files: list[Path], n: int, width: int, loc: np.ndarray | slice = slice(None)) -> np.ndarray:
    return np.stack([read(p, n, width)[loc] for p in files])


def external(name: str, sample: bool) -> dict:
    if name not in SEQ:
        raise ValueError("Expected a sequence graph")
    blocks, weights = calendar(name, "test")
    n = len(blocks)
    root = OUT / "ppr" / name
    tag = "sample_" if sample else ""
    loc = np.load(root / "sample_test_positions.npy") if sample else np.arange(n)
    if sample:
        np.testing.assert_array_equal(loc, np.sort(np.random.default_rng(1307).choice(n, 4096, replace=False)))
    data = {k: stack([ranks_file(name, k, s) for s in SEEDS], n, 100, loc)
            for k in ("base", "fixed", "rerank", "sum8")}
    data["count"] = stack([OUT / "count" / name / f"single_count_{s}_test.npy"
                           for s in SEEDS], n, 100, loc)
    ppr = read(root / f"{tag}test_rr.npy", len(loc), 100)
    data["ppr"] = np.broadcast_to(ppr, (len(SEEDS), len(loc)))
    for key in ("mix_base", "mix_sum8"):
        data[key] = stack([OUT / name / f"{tag}{key}_{s}_test.npy" for s in SEEDS], len(loc), 100)
    results = {"all": describe(data, weights[loc], blocks[loc], name, EXTERNAL)}
    # Records are contiguous, with the first marker indicating any support.
    # Group labels use the true destination and never enter the mixture.
    raw = np.load(records(name) / "test_paths.npy", mmap_mode="r")
    hit = raw[loc, 0, 0, 0] == 255
    for label, mask in (("supported", hit), ("unsupported", ~hit)):
        if mask.any():
            results[label] = describe({k: v[:, mask] for k, v in data.items()},
                                      weights[loc[mask]], blocks[loc[mask]], name, EXTERNAL)
    return results


def online(name: str) -> dict:
    if name not in SIZES:
        raise ValueError("Online scaling requires a transfer target")
    blocks, weights = calendar(name, "test")
    data = {}
    labels = ("fixed", *COMPRESSED)
    for key in labels:
        data[key] = stack([OUT / name / f"online_{key}_{s}_test.npy" for s in SEEDS],
                          len(blocks), SIZES[name])
        data["source_" + key] = stack([ranks_file(name, key, s) for s in SEEDS],
                                      len(blocks), SIZES[name])
    pairs = CONTRASTS[:2] + tuple((k, "source_" + k) for k in labels)
    masks = {"all": np.ones(len(blocks), bool), **subsets(name, "test")}
    return {k: describe({label: v[:, mask] for label, v in data.items()},
                        weights[mask], blocks[mask], name, pairs)
            for k, mask in masks.items() if mask.any()}


def internal(name: str, local: bool) -> dict:
    if local and name not in SIZES:
        raise ValueError("Local controls require a transfer target")
    blocks, weights = calendar(name, "test")
    width = SIZES.get(name, 100)
    n = len(weights)
    data = {k: stack([ranks_file(name, k, s, local) for s in SEEDS], n, width)
            for k in ARMS if not (local and k == "rerank")}
    masks = coverage(name, n, width)
    if name in SIZES:
        masks.update(subsets(name, "test"))
    results = {"all": describe(data, weights, blocks, name, CONTRASTS)}
    for key, mask in masks.items():
        if not mask.any():
            continue
        selected = {k: data[k][:, mask] for k in ("fixed", "mean8", "sum8", "swap", "base")}
        result = describe(selected, weights[mask], blocks[mask], name, CONTRASTS)
        result["changed_ranks"] = int(np.count_nonzero(selected["fixed"] != selected["swap"]))
        results[key] = result
    for group in (("max01", "max24", "max58"), ("supported", "unsupported")):
        if sum(results[k]["events"] for k in group if k in results) != results["all"]["events"]:
            raise ValueError("Inconsistent coverage masks")
    return results


def report(name: str, mode: str) -> None:
    if mode == "online":
        values = online(name)
    elif mode in ("external", "sample"):
        values = external(name, mode == "sample")
    else:
        values = internal(name, mode == "local")
        mode = protocol(name, mode == "local")
    path = OUT / name / f"{mode}.json"
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
    print(name, mode, values["all"]["events"], {k: round(v["mean"], 7)
                                                for k, v in values["all"]["mrr"].items()})
    for key, value in values["all"]["contrasts"].items():
        print(key, value["mean"], value["interval"], value["wins"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("main", "local", "online", "external", "sample"))
    parser.add_argument("graphs", nargs="+", choices=GRAPHS)
    args = parser.parse_args()
    for graph in args.graphs:
        report(graph, args.mode)
