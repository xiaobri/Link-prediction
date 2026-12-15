"""Audit model provenance, normalization and availability of repeated contacts."""
import argparse

import numpy as np
import pandas as pd
import torch

from round7.data import SIZES, folder as queries
from round8.prepare import folder as features
from round8.run import SEEDS
from round9.first_contact import pair_keys, verify_history
from round10.verify import reconstruct
from round11.train import ARMS, NEW, WIDTHS, design, load, metadata, methods_for


def independent(name: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.load(features(name) / "train_x.npy", mmap_mode="r")
    sample = np.concatenate([x[::4, i] for i in (0, 1, -1)]).astype(np.float64)
    return sample.mean(0), 1 / sample.std(0, ddof=1).clip(min=.04)


def check_models(protocol: str, name: str, extra: bool = False) -> None:
    design(protocol, name)
    reference = independent(name) if protocol == "single" else reconstruct(name)
    errors = np.zeros(2)
    for method in methods_for(protocol, name, extra):
        for seed in SEEDS:
            meta = metadata(protocol, name, method, seed, False)
            net, mean, scale = load(meta)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError("Non-finite weights")
            for k, observed in enumerate((mean.numpy(), scale.numpy())):
                np.testing.assert_allclose(observed, reference[k], rtol=2e-6, atol=1e-7)
                errors[k] = max(errors[k], np.abs(observed - reference[k]).max())
    print(name, protocol, "checked", len(methods_for(protocol, name, extra))*len(SEEDS), "models, max errors", errors)


def drift(x: np.ndarray, weights: np.ndarray, stats: list[tuple[np.ndarray, np.ndarray]]
          ) -> tuple[np.ndarray, np.ndarray]:
    """Event-weighted clipping rates on the same repeat positives under two scalers."""
    totals = np.zeros((len(stats), x.shape[1]+1))
    for i in range(0, len(x), 32768):
        sl = slice(i, i+32768)
        batch = x[sl].astype(np.float64)
        for j, (mean, scale) in enumerate(stats):
            clipped = np.abs((batch-mean)*scale) > 8
            totals[j, :-1] += (weights[sl, None] * clipped).sum(0)
            totals[j, -1] += np.sum(weights[sl] * clipped.any(1))
    return totals[:, :-1] / weights.sum(), totals[:, -1] / weights.sum()


def check_history(name: str) -> None:
    root = queries(name)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / "test_rows.npy")
    mult = np.load(root / "test_mult.npy")
    x = np.load(features(name) / "test_x.npy", mmap_mode="r")[:, 0].copy()
    flags = x[:, 21:23]
    if name in NEW:
        from round11.prepare import checked, official_candidates, split_bounds

        official = pd.read_csv(checked(name+".csv"))
        np.testing.assert_array_equal(events, official[["src", "dst", "time"]].to_numpy())
        np.testing.assert_array_equal(rows, np.flatnonzero(official["split"].to_numpy() == 2))
        np.testing.assert_array_equal(mult, np.ones(len(rows)))
        ids = np.load(root / "test_ids.npy", mmap_mode="r")
        _, start = split_bounds(events, official["split"].to_numpy())
        neg = np.load(checked(name+"_test_ns.npy"), mmap_mode="r")
        np.testing.assert_array_equal(ids, official_candidates(events, start, neg))
        keys, idx = np.unique(pair_keys(*events[:, :2].T), return_index=True)
        u, v, t = events[rows].T
        for k, pairs in enumerate((pair_keys(u, v), pair_keys(v, u))):
            j = np.searchsorted(keys, pairs).clip(max=len(keys)-1)
            np.testing.assert_array_equal(flags[:, k], (keys[j] == pairs) & (events[idx[j], 2] < t))
    else:
        verify_history(events, rows, mult, flags)
    seen = flags[:, 0].astype(bool)
    print(name, "history verified", len(rows), "rows", int(mult.sum()), "events",
          "first", mult[~seen].sum(), "repeat", mult[seen].sum())
    if name in SIZES:
        rate, any_clip = drift(x[seen], mult[seen], [reconstruct(None), reconstruct(name)])
        print(name, "repeats [joint, source-only] clipped field rate", rate.mean(1),
              "any clipping per positive", any_clip)
        for field in np.argsort(rate[1]-rate[0])[::-1][:5]:
            print(name, "field", field, "clipped fraction [joint, source-only]", rate[:, field])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("history", *ARMS))
    parser.add_argument("targets", nargs="+", choices=WIDTHS)
    parser.add_argument("--extra", action="store_true", help="Check only round 12 additions")
    args = parser.parse_args()
    for target in args.targets:
        if args.action == "history":
            check_history(target)
        else:
            check_models(args.action, target, args.extra)
