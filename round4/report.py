"""Macro averages and paired source bootstrap for the four planned contrasts."""
import json

import numpy as np
import pandas as pd

from round4.config import DTGB, NAMES, EXTERNAL, ROOT, SEEDS, TEST
from round4.run import ranking


def resample(diff: np.ndarray, src: np.ndarray, seed: int, n: int = 2000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ids, idx, count = np.unique(src, return_inverse=True, return_counts=True)
    total = np.zeros((len(ids), diff.shape[1]))
    np.add.at(total, idx, diff)
    draws = []
    for a in range(0, n, 100):
        b = min(100, n - a)
        sample = rng.integers(len(ids), size=(b, len(ids)))
        codes = sample + np.arange(b)[:, None] * len(ids)
        wt = np.bincount(codes.ravel(), minlength=b * len(ids)).reshape(b, -1)
        draws.append((wt @ total) / (wt @ count)[:, None])
    return np.concatenate(draws)


def analyze(name: str, seed: int) -> tuple:
    folder = ROOT / name
    cohort = "JODIE" if name in EXTERNAL else "DTGB"
    panels = TEST + (("catalog",) if name in EXTERNAL else ())
    rows, details, groups = [], [], []
    records, arrays = [], []
    for s in SEEDS:
        record = json.loads((folder / "scores" / f"{s}.json").read_text())
        assert record["seed"] == s
        records.append(record["results"])
        with np.load(folder / "scores" / f"{s}.npz") as data:
            arrays.append(dict(data))
    for i, p in enumerate(panels):
        tag = dict(dataset=name, cohort=cohort, panel=p)
        with np.load(folder / (p + ".npz")) as data:
            src = data["u"]
            pad = data["v"] == 0
        x = np.load(folder / (p + ".npy"), mmap_mode="r")
        repeat = x[:, 0, 0] > 0
        scores = {}
        for k in records[0][p]:
            stack = np.stack([rr[p + "_" + k] for rr in arrays]).astype(float)
            for s in SEEDS:
                stats = records[s][p][k]
                assert abs(stack[s].mean() - stats["mrr"]) < 1.e-7
                rows.append(dict(**tag, seed=s, model=k, **stats))
            scores[k] = stack
        for k, col in (("markov", 47), ("pair_count", 0)):
            values = x[..., col].copy()
            values[pad] = -1.e20
            result = ranking(values)
            scores[k] = np.broadcast_to(result["mrr"], (len(SEEDS), len(src)))
            for s in SEEDS:
                rows.append(dict(**tag, seed=s, model=k, **{a: b.mean() for a, b in result.items()}))
        for group, mask in (("first", ~repeat), ("repeat", repeat)):
            if not mask.any():
                continue
            for k, val in scores.items():
                groups.append(dict(**tag, group=group, n=int(mask.sum()), model=k, mrr=val[:, mask].mean()))
        if p == "catalog":
            main = "ordered"
            refs = ["pooled", "adaptive", "history", "memory", "markov", "pair_count"]
        else:
            main = "ordered_gate"
            refs = ["pooled", "adaptive", "ordered", "adaptive_gate", "pooled_gate",
                    "memory_gate", "history", "history_gate", "markov", "pair_count"]
        pairs = [(main, r) for r in refs]
        if "text_gate" in scores:
            pairs.extend([("id_gate", main), ("text_gate", main), ("text_gate", "id_gate")])
        delta = np.stack([scores[a] - scores[b] for a, b in pairs], axis=-1)
        diff = delta.mean(0)
        boot = resample(diff, src, seed + i)
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        for j, (a, b) in enumerate(pairs):
            details.append(dict(**tag, method=a, reference=b, delta=diff[:, j].mean(),
                                lo=lo[j], hi=hi[j], wins=int((delta[:, :, j].mean(1) > 1.e-9).sum()),
                                positive_periods=int((diff[:, j].reshape(3, 1000).mean(1) > 1.e-9).sum()),
                                sources=len(np.unique(src))))
        if p == "hidden":
            primary = resample(diff[:, :2], src, seed + 10, n=10000)
    return rows, details, groups, primary


def main() -> None:
    all_data = [analyze(name, 4170 + i * 20) for i, name in enumerate(NAMES)]
    seeds, paired, groups = [pd.DataFrame([r for part in parts for r in part])
                              for parts in list(zip(*all_data))[:3]]
    group = seeds.drop(columns="seed").groupby(["cohort", "dataset", "panel", "model"])
    summary = group.mean().join(group.std().add_suffix("_sd")).reset_index()
    macro = summary.groupby(["cohort", "panel", "model"])[["mrr", "hits1", "hits3", "hits10"]].mean().reset_index()
    primary = []
    for cohort, names in (("DTGB", DTGB), ("JODIE", EXTERNAL)):
        draws = np.mean([all_data[NAMES.index(n)][3] for n in names], axis=0)
        lo, hi = np.quantile(draws, [.025 / 4, 1 - .025 / 4], axis=0)
        for j, ref in enumerate(["pooled", "adaptive"]):
            selected = paired.query("cohort==@cohort and panel=='hidden' and method=='ordered_gate' and reference==@ref")
            primary.append(dict(cohort=cohort, reference=ref, delta=selected.delta.mean(),
                                lower=lo[j], upper=hi[j], wins=int((selected.delta > 0).sum()),
                                positive_ci=int((selected.lo > 0).sum()), graphs=len(names)))
    tables = dict(primary=pd.DataFrame(primary), macro=macro, summary=summary,
                  seeds=seeds, groups=groups, paired=paired)
    for label, frame in tables.items():
        frame.to_csv(ROOT / f"{label}.csv", index=False)
    print(tables["primary"].to_string(index=False))
    print(macro.pivot(index=["cohort", "panel"], columns="model", values="mrr").round(5).to_string())


if __name__ == "__main__":
    main()
