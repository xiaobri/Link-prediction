"""Compare shared candidates and independently check new-list rankings with Round 15."""

import argparse
import json
import time

import numpy as np
import torch

from round15 import correction, counts
from round15.flow import GRAPHS
from round16.precision import verify_width
from round16.protocol import EXTRA, OLD, OUT, PUBLISHED, load
from round16.rank import KEYS, SEEDS


@torch.inference_mode()
def verify(name: str) -> dict:
    dest = OUT / name
    fitted = (OLD if name in GRAPHS else EXTRA) / name
    original = fitted if name in GRAPHS else dest
    prefix = "test" if name in GRAPHS else "original"
    _, rows, ids, _ = load(name)
    # Deterministic anchors include the first and last list of every graph.
    ix = np.linspace(0, len(rows) - 1, 256, dtype=int)
    new = np.load(dest / "uniform_ids.npy", "r")[ix]
    i, a, b = np.nonzero(ids[ix, :, None] == new[:, None, :])
    if np.count_nonzero((a == 0) & (b == 0)) != len(ix):
        raise ValueError("Mismatched positive destination")

    def shared(field: str) -> np.ndarray:
        before = np.load(original / f"{prefix}_{field}.npy", "r")[ix]
        after = np.load(dest / f"uniform_{field}.npy", "r")[ix]
        if ids.shape[1] == 21 and field.startswith("logits_"):
            # The separate full-width check below validates all inputs and
            # re-ranks every row affected by FP32 batch-shape rounding.
            np.testing.assert_allclose(before[i, a], after[i, b], atol=1e-5, rtol=0)
        else:
            np.testing.assert_array_equal(before[i, a], after[i, b])
        return after

    def uniform(field: str) -> torch.Tensor:
        array = np.load(dest / f"{field}.npy", "r")[ix]
        return torch.from_numpy(np.concatenate((array[:, :1], array[:, ids.shape[1] :]), axis=1))

    flow = uniform("test_flow")
    age = uniform("age")
    fields = torch.from_numpy(shared("counts"))
    expected = np.load(dest / "uniform_rank2.npy", "r")[ix]
    for seed in SEEDS:
        logits = torch.from_numpy(shared(f"logits_{seed}"))
        fit = json.loads((fitted / f"fit_{seed}.json").read_text())
        controls = json.loads((fitted / f"counts_fit_{seed}.json").read_text())
        data = correction.panel(flow, logits, age)
        scores = correction.score(data, fit)
        offset = (scores["fixed"] + correction.EPS).log()
        for k, x in zip(counts.ARMS, counts.augment(data, fields), strict=True):
            coef = x.new_tensor([controls[k]["coef"][item] for item in counts.ARMS[k]])
            scores[k] = offset + x @ coef
        observed = torch.stack([correction.rr(scores[k]) for k in KEYS], dim=1)
        np.testing.assert_array_equal(observed.numpy(), 2.0 / expected[:, seed])
    report = dict(graph=name, lists=len(ix), shared_positions=len(i), ranks=expected.size)
    if ids.shape[1] == 21:
        report.update(verify_width(name, ids))
    (dest / "crosscheck.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    todo = list(args.graphs or PUBLISHED)
    if not set(todo).issubset(PUBLISHED):
        parser.error("Unknown graph")
    while todo:
        for g in list(todo):
            if args.wait and not all(
                (OUT / g / f"{m}_rank2.npy").exists() for m in ("uniform", "original")
            ):
                continue
            verify(g)
            todo.remove(g)
        if todo:
            time.sleep(15)
