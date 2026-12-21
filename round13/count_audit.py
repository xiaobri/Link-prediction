"""Audit Smoothed-Count outputs using independent dense recounters for chosen rows."""
import argparse
import json

import numpy as np

from round13.count import BACKOFFS, FEATURES, ROOT, SEEDS, check_test, load_events, ranks


def recount(events: np.ndarray, order: np.ndarray, index: int, ids: np.ndarray,
            config: dict) -> np.ndarray:
    """Sum over an explicit prefix. No native state, lazy decay, or cached features."""
    u, _, t = events[index]
    order = order[events[order, 2] < t]  # stable source sort within the prefix
    src, dst, at = events[order].T
    size = int(max(dst.max(), ids.max()))+1
    mass = np.exp((at-t)/config["tau"])
    pop = np.bincount(dst, weights=mass, minlength=size)
    lo, hi = config.get("smoothing_vocab", config["training_vocab"])
    vocab = hi-lo+1
    marginal = (pop[ids]+1)/(pop.sum()+vocab)
    base = marginal
    if config["selected"] == "continuation":
        linked = src[:-1] == src[1:]
        keys = (dst[1:][linked].astype(np.int64) << 32) + dst[:-1][linked]
        unique = np.unique(keys)
        indegree = np.bincount(unique >> 32, minlength=size)
        base = (indegree[ids]+1)/(len(unique)+vocab)
    x = np.zeros((len(ids), 12), np.float32)
    x[:, 0] = np.log(marginal)

    def conditional(c: np.ndarray) -> np.ndarray:
        return np.log((c[ids]+base)/(c.sum()+1))

    source = np.flatnonzero(src == u)
    x[:, 1] = conditional(np.bincount(dst[source], weights=mass[source], minlength=size))
    window = dst[source[-5:][::-1]]
    co = np.zeros(size)
    for k, v in enumerate(window):
        occurrences = np.flatnonzero(dst == v)
        for lag in range(1, 6):
            rows = occurrences[occurrences + lag < len(src)] + lag
            rows = rows[src[rows] == src[rows-lag]]
            np.add.at(co, dst[rows], mass[rows])
            if lag == 1:
                x[:, 2+k] = conditional(np.bincount(dst[rows], weights=mass[rows], minlength=size))
    x[:, 7] = conditional(co)
    last = np.full(size, -1, np.int32)
    np.maximum.at(last, dst[source], at[source])
    valid = last[ids] >= 0
    age = (last[ids[valid]] - t) / config["recency"]
    x[valid, 8] = np.exp(age)
    if config["extended"]:
        x[valid, 10] = np.exp(10*age)
        x[valid, 11] = np.exp(.1*age)
        np.maximum.at(last, dst, at)
        valid = last[ids] >= 0
        x[valid, 9] = np.exp((last[ids[valid]] - t)/config["recency"])
    return x


def audit(name: str) -> None:
    out = ROOT / "runs/round13/count" / name
    selection = json.loads((out / "selection.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert selection == {k: summary[k] for k in selection}
    assert selection["graph"] == name and selection["strict"]
    events, a, b = load_events(name)
    ids = check_test(name, events, b)
    assert summary["training_rows"] == a and summary["test_rows"] == len(ids)
    assert summary["tau"] == events[b-1, 2]-events[a, 2]
    assert summary["recency"] == .01*(events[a-1, 2]-events[0, 2])
    assert summary["extended"] == FEATURES[name]
    vocab = summary.get("smoothing_vocab", summary["training_vocab"])
    assert vocab == [events[:b, 1].min(), events[:b, 1].max()]
    known = np.zeros(int(events[:a, :2].max())+1, bool)
    known[events[:a, :2]] = True
    assert vocab[1] < len(known) and known[vocab[0]:vocab[1]+1].all()
    means = []
    for mode, model in enumerate(summary["models"]):
        assert model["backoff"] == BACKOFFS[mode]
        for seed, fit in enumerate(model["fits"]):
            assert fit["seed"] == seed
            curve = fit["validation_mrr"]
            assert fit["best_epoch"] == np.argmax(curve)+1
            assert len(curve) == min(100, fit["best_epoch"]+10)
        means.append(np.mean([max(fit["validation_mrr"]) for fit in model["fits"]]))
        assert means[-1] == model["mean_validation"]
    assert BACKOFFS[np.argmax(means)] == summary["selected"]
    fits = summary["models"][np.argmax(means)]["fits"]
    w = np.array([fit["weights"] for fit in fits])
    rr = np.stack([np.load(out / f"single_count_{seed}_test.npy") for seed in SEEDS])
    assert rr.shape == (len(SEEDS), len(ids)) and np.all((rr > 0) & (rr <= 1))
    np.testing.assert_array_equal(rr.mean(1), summary["test_mrr"])
    assert rr.mean(1).mean() == summary["mean_mrr"]
    assert rr.mean(1).std(ddof=1) == summary["sd_mrr"]
    order = np.argsort(events[:, 0], kind="stable")
    for i in [0, len(ids)//2, len(ids)-1]:
        x = recount(events, order, b+i, ids[i], selection)
        np.testing.assert_array_equal(ranks(w @ x.T), rr[:, i])
    print(name, "selection, MRR and 3 x 5 strict prefix checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=FEATURES)
    for graph in parser.parse_args().graphs:
        audit(graph)
