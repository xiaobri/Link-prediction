"""Independently reconstruct normalization from source rows and check saved models."""
import argparse

import numpy as np
import torch

from round7.data import SIZES
from round8.prepare import folder
from round10.run import SEEDS, VARIANTS, load


def reconstruct(excluded: str | None) -> tuple[np.ndarray, np.ndarray]:
    if excluded is not None and excluded not in SIZES:
        raise ValueError(excluded)
    arrays = []
    for graph in SIZES:
        if graph == excluded:
            continue
        train = np.load(folder(graph) / "train_x.npy", mmap_mode="r")
        arrays.extend(train[::4, j].astype(np.float64) for j in [0, 1, -1])
    sample = np.concatenate(arrays, axis=0)
    mean = sample.mean(0)
    scale = np.maximum(sample.std(0, ddof=1), .04) ** -1
    return mean, scale


def verify(protocol: str) -> None:
    joint = protocol == "joint"
    for target in ([None] if joint else list(SIZES)):
        expected = reconstruct(target)
        count = 0
        largest = np.zeros(2)
        for variant in (VARIANTS[1:] if joint else VARIANTS):
            for seed in SEEDS[protocol]:
                net, mean, scale = load(target, variant, seed, False, "cpu")
                if not all(torch.isfinite(p).all() for p in net.parameters()):
                    raise ValueError("Non-finite model")
                if count:
                    torch.testing.assert_close(mean, ref_mean, rtol=0, atol=0)
                    torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)
                else:
                    ref_mean, ref_scale = mean, scale
                for i, observed in enumerate([mean.numpy(), scale.numpy()]):
                    np.testing.assert_allclose(observed, expected[i], rtol=2e-6, atol=1e-7)
                    largest[i] = max(largest[i], np.max(np.abs(observed - expected[i])))
                count += 1
        print(protocol, "held out", target, "models", count, "max absolute error", largest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=SEEDS)
    verify(p.parse_args().protocol)
