"""Independently reconstruct normalization and check all new neural fits."""
import argparse

import numpy as np
import torch

from round7.data import SIZES
from round8.run import SEEDS
from round10.verify import reconstruct
from round11.verify import independent
from round13.train import GRAPHS, load, metadata, methods


def verify(name: str, local: bool = False) -> int:
    transfer = name in SIZES and not local
    sources = tuple(g for g in SIZES if g != name) if transfer else (name,)
    reference = reconstruct(name) if transfer else independent(name)
    errors = np.zeros(2)
    count = 0
    for method in methods(name, local):
        for seed in SEEDS:
            meta = metadata(name, method, seed, False, local)
            net, mean, scale = load(meta)
            if (meta["sources"] != sources or meta["updates"] != (9216 if transfer else 3072)
                    or meta["decay_after"] * 4 != meta["updates"] * 3):
                raise ValueError("Wrong source graphs or training budget")
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError("Non-finite parameters")
            for i, observed in enumerate((mean.numpy(), scale.numpy())):
                np.testing.assert_allclose(observed, reference[i], rtol=2e-6, atol=1e-7)
                errors[i] = max(errors[i], np.abs(observed - reference[i]).max())
            count += 1
    print(name, "transfer" if transfer else "single", count, "fits, max errors", errors)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    args = parser.parse_args()
    total = 0
    for graph in args.graphs or GRAPHS:
        if graph not in GRAPHS:
            parser.error(f"Unknown graph {graph}")
        total += verify(graph)
        if graph in SIZES:
            total += verify(graph, local=True)
    print("Verified", total, "checkpoints")
