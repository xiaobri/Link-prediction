"""Apply the same prefix-only input statistics to all three eight-record methods."""
import argparse

import numpy as np
import torch

from round7.data import SIZES, folder as queries
from round7.run import metrics
from round8.run import SEEDS
from round10.run import init_device
from round11.evaluate import save
from round12.online import standardize
from round12.scaler import load_scaler
from round13.evaluate import fitted, score
from round13.model import pack
from round13.train import COMPRESSED, OUT, panel

METHODS = ("fixed",) + COMPRESSED


@torch.inference_mode()
def run(name: str, seeds: list[int]) -> None:
    x, p = panel(name, "test", False)
    starts, stats = load_scaler(name)
    mult = np.load(queries(name) / "test_mult.npy")
    models = {(method, seed): fitted(name, method, seed)[0]
              for method in METHODS for seed in seeds}
    rr = {k: np.empty(len(x)) for k in models}
    size = 2048 if SIZES[name] == 100 else 8192
    for i in range(0, len(x), size):
        sl = slice(i, min(i+size, len(x)))
        row = np.searchsorted(starts, np.arange(sl.start, sl.stop), side="right") - 1
        batch = standardize(x[sl].cuda(), torch.from_numpy(stats[row]).cuda(), "online")
        raw = p[sl].cuda()
        packed = pack(raw)
        scores = torch.stack([score(net, method, batch, raw, packed)
                              for (method, _), net in models.items()]).cpu().numpy()
        for key, z in zip(models, scores, strict=True):
            rr[key][sl] = metrics(name, z, mult[sl])
        if (i//size) % 100 == 0:
            print(name, sl.stop, "of", len(x))
    for (method, seed), values in rr.items():
        save(OUT / name / f"online_{method}_{seed}_test.npy", values)
        print(name, method, seed, np.average(values, weights=mult))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=SIZES)
    parser.add_argument("seeds", nargs="+", type=int, choices=SEEDS)
    args = parser.parse_args()
    init_device()
    run(args.graph, args.seeds)
