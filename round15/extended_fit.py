"""Use the same frozen correction design on additional sampled panels."""
import argparse
import time

import numpy as np
import torch

from round7.run import metrics
from round8.run import SEEDS
from round11.evaluate import save, sequence_reciprocal
from round15 import counts
from round15.correction import ARMS, EPS, fit_validation, fixed_mixture, rr, score, solve
from round15.experiment import arrays, batch, save_json
from round15.extension import EXTRA, NAMES, TGB, load_panel


@torch.inference_mode()
def evaluate(name: str, seed: int, device: str) -> None:
    root = EXTRA / name
    start = time.monotonic()
    data = batch(arrays(root, "val", seed), slice(None), device)
    fit = fit_validation(data)
    fit.update(name=name, seed=seed)
    fit["validation_mrr"] = {k: rr(z).mean().item() for k, z in score(data, fit).items()}
    offset = (fixed_mixture(data, fit["fixed"]) + EPS).log()
    vals = torch.from_numpy(np.load(root / "val_counts.npy")).to(device)
    controls = {k: solve(x, offset, counts.ARMS[k]) for k, x in
                zip(counts.ARMS, counts.augment(data, vals), strict=True)}
    save_json(root / f"fit_{seed}.json", fit)
    save_json(root / f"counts_fit_{seed}.json", controls)

    data = batch(arrays(root, "test", seed), slice(None), device)
    if seed == 0:
        save(root / "certified.npy", (data.protected.amax(1) > 0).cpu().numpy())
    result = score(data, fit)
    offset = (fixed_mixture(data, fit["fixed"]) + EPS).log()
    test = torch.from_numpy(np.load(root / "test_counts.npy")).to(device)
    for k, x in zip(counts.ARMS, counts.augment(data, test), strict=True):
        w = offset.new_tensor([controls[k]["coef"][field] for field in counts.ARMS[k]])
        result[k] = offset + x @ w
    if tuple(result) != (*ARMS, *counts.ARMS):
        raise ValueError("Wrong ordering")
    ranks = []
    for z in result.values():
        pred = z.cpu().numpy()
        w = np.ones(len(pred), dtype=np.int32)
        official = metrics(name, pred, w) if name in TGB else sequence_reciprocal(pred, w)
        np.testing.assert_array_equal(rr(z).cpu().numpy(), official)
        ranks.append(official)
    save(root / f"test_rr_{seed}.npy", np.stack(ranks[:len(ARMS)]))
    save(root / f"counts_rr_{seed}.npy", np.stack(ranks[len(ARMS):]))
    print(name, seed, "seconds", round(time.monotonic()-start, 3),
          dict(zip(result, np.mean(ranks, axis=1).tolist(), strict=True)), flush=True)


def check_split(name: str) -> None:
    train = load_panel(name, "val")
    test = load_panel(name, "test")
    if train[0][train[1][-1], 2] >= test[0][test[1][0], 2]:
        raise ValueError("Validation timestamp overlaps test")
    for split, (_, _, ids) in zip(("val", "test"), (train, test), strict=True):
        if len(ids) != len(np.load(EXTRA / name / f"{split}_flow.npy", mmap_mode="r")):
            raise ValueError("Mismatched diffusion panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=NAMES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    for graph in args.graphs:
        check_split(graph)
        for s in SEEDS:
            evaluate(graph, s, args.device)
