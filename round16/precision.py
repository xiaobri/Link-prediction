"""Check the effect of different CUDA batch shapes on the two 20-negative graphs."""

import json

import numpy as np

from round16.neural import shards
from round16.protocol import EXTRA, OUT
from round16.rank import SEEDS, parameters, rank


def verify_width(name: str, ids: np.ndarray) -> dict:
    if name not in ("coin", "flight") or ids.shape[1] != 21:
        raise ValueError("Expected a change of width from 21 to 101")
    root = OUT / name
    new = np.load(root / "uniform_ids.npy", "r")
    # Look for every matching pair, including repeated official negatives.
    parts = []
    for j in range(0, len(ids), 8192):
        sl = slice(j, j + 8192)
        i, a, b = np.nonzero(ids[sl, :, None] == new[sl, None, :])
        parts.append(np.column_stack((i + j, a, b)))
    i, a, b = np.concatenate(parts).T
    if np.count_nonzero((a == 0) & (b == 0)) != len(ids):
        raise ValueError("Missing common positives")
    prefix = OUT.parent
    base = np.load(prefix / f"round8/{name}/test_x.npy", "r")
    paths = np.load(prefix / f"round10/{name}/test_paths.npy", "r")
    inputs = [(lo, hi, np.load(f, "r")) for lo, hi, f in shards(root, len(ids))]
    common = {
        k: np.load(root / f"{k}.npy", "r")
        for k in ("test_flow", "age", "uniform_counts", "uniform_rank2")
    }
    positions = changed = 0
    maximum = 0.0
    first = len(ids)
    for seed in SEEDS:
        left, right = [
            np.load(root / f"{mode}_logits_{seed}.npy", "r") for mode in ("original", "uniform")
        ]
        delta = np.abs(left[i, a] - right[i, b])
        err = float(delta.max())
        if not np.isfinite(err) or err > 1e-5:
            raise ValueError("Unexpected discrepancy between shared FP32 logits")
        maximum = max(maximum, err)
        mismatch = delta != 0
        positions += int(mismatch.sum())
        if not mismatch.any():
            continue
        rows, col, alt = (x[mismatch] for x in (i, a, b))
        first = min(first, int(rows.min()))
        for lo, hi, features in inputs:
            in_shard = (lo <= rows) & (rows < hi)
            r = rows[in_shard]
            new_input = features[r - lo, alt[in_shard]]
            np.testing.assert_array_equal(new_input[:, :128], base[r, col[in_shard]])
            np.testing.assert_array_equal(new_input[:, 128:], paths[r, col[in_shard]].sum(-2))
        # Change only the discrepant entries, then repeat every downstream ranking.
        unique, inverse = np.unique(rows, return_inverse=True)
        revised = right[unique]
        revised[inverse, alt] = left[rows, col]
        fit, controls = [
            json.loads((EXTRA / name / f"{k}_{seed}.json").read_text())
            for k in ("fit", "counts_fit")
        ]

        def select(field: str) -> np.ndarray:
            values = common[field][unique]
            return np.concatenate((values[:, :1], values[:, 21:]), axis=1)

        corrected = rank(
            select("test_flow"),
            select("age"),
            common["uniform_counts"][unique],
            revised,
            *parameters(fit, controls),
            2,
        )
        changed += int(np.count_nonzero(corrected != common["uniform_rank2"][unique, seed]))
    return dict(
        shared_all=len(i),
        different_logits=positions,
        first_difference=first if positions else None,
        max_abs_difference=maximum,
        changed_ranks=changed,
    )
