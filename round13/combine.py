"""Fixed equal mixture of diffusion mass and one learned list distribution."""
import argparse
import hashlib
import json

import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round7.data import folder as queries
from round8.run import SEEDS
from round10.run import init_device
from round11.evaluate import save, sequence_reciprocal
from round13.evaluate import fitted, ranks_file, score
from round13.model import pack
from round13.train import OUT, SEQ, panel

MODELS = ("base", "sum8")


def combine(logits: Tensor, ppr: Tensor) -> Tensor:
    """The factor 1/2 is immaterial for ranking. Keep exact logit ties on empty rows."""
    if logits.ndim != 2 or logits.shape != ppr.shape:
        raise ValueError("Incompatible candidate lists")
    mass = ppr.sum(1, keepdim=True)
    normalized = ppr / torch.where(mass > 0, mass, 1.)
    return torch.where(mass > 0, (logits.double().softmax(1) + normalized) * .5, logits.double())


def diffusion(name: str, n: int, sample: bool) -> tuple[np.ndarray, np.ndarray]:
    root = OUT / "ppr" / name
    key = "sample_test" if sample else "test"
    info = json.loads((root / f"{key}.json").read_text())
    pos = np.load(root / "sample_test_positions.npy") if sample else np.arange(n)
    if sample:
        expected = np.sort(np.random.default_rng(1307).choice(n, 4096, replace=False))
        np.testing.assert_array_equal(pos, expected)
    scores = np.load(root / f"{key}_scores.npy", mmap_mode="c")
    if info["name"] != name or scores.shape != (len(pos), 101):
        raise ValueError("Invalid diffusion panel")
    ids = np.load(queries(name) / "test_ids.npy", mmap_mode="r")
    checks = {"ids": ids[pos] if sample else ids, "scores": scores}
    for k, matrix in checks.items():
        if info["hashes"][k] != hashlib.sha256(memoryview(matrix)).hexdigest():
            raise ValueError(f"Mismatched {k}")
    return pos, scores


@torch.inference_mode()
def run(name: str, sample: bool) -> None:
    x, p = panel(name, "test", False)
    positions, scores = diffusion(name, len(x), sample)
    models = {(m, s): fitted(name, m, s) for m in MODELS for s in SEEDS}
    original = {k: np.load(ranks_file(name, *k), mmap_mode="r") for k in models}
    rr = {k: np.empty(len(positions)) for k in models}
    for i in range(0, len(positions), 2048):
        sl = slice(i, i+2048)
        # Keep the full-panel batch layout for full comparisons.
        idx = positions[sl] if sample else sl
        raw = p[idx].cuda()
        values, packed = x[idx].cuda(), pack(raw)
        prior = torch.from_numpy(scores[sl]).cuda()
        w = np.ones(len(prior), np.int32)
        for key, (net, mean, scale) in models.items():
            logits = score(net, key[0], normalize(values, mean, scale), raw, packed)
            single = sequence_reciprocal(logits.cpu().numpy(), w)
            np.testing.assert_array_equal(single, original[key][idx])
            rr[key][sl] = sequence_reciprocal(combine(logits, prior).cpu().numpy(), w)
    for (method, seed), rows in rr.items():
        tag = "sample_" if sample else ""
        save(OUT / name / f"{tag}mix_{method}_{seed}_test.npy", rows)
        print(name, tag + "mix", method, seed, len(rows), rows.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=SEQ)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    init_device()
    run(args.name, args.sample)
