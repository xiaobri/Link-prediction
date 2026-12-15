"""Evaluate frozen transfer Rank with prefix-only target standardization."""
import argparse
import time

import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round7.data import SIZES, folder as queries
from round8.run import SEEDS
from round10.run import init_device
from round11.evaluate import reciprocal, save, seen_first
from round11.train import load, metadata, panel
from round12.scaler import OUT, load_scaler

FIELD = 33


def controls(name: str) -> tuple[str, ...]:
    return ("online", "field33", "unclip33") if name == "coin" else ("online",)


def select_stats(mode: str, source: Tensor, target: Tensor) -> Tensor:
    """Shape [batch, 2, width]. Keep the original scale on untouched fields."""
    if mode == "online":
        return target
    if mode == "unclip33":
        return source.expand_as(target)
    if mode != "field33":
        raise ValueError(mode)
    result = source.expand_as(target).clone()
    result[:, :, FIELD] = target[:, :, FIELD]
    return result


def standardize(raw: Tensor, params: Tensor, mode: str) -> Tensor:
    mean, scale = params[:, 0:1], params[:, 1:2]
    batch = normalize(raw, mean, scale)
    if mode == "unclip33":
        batch[..., FIELD] = (raw[..., FIELD].float() - mean[..., FIELD]) * scale[..., FIELD]
    return batch


def clipping(positive: np.ndarray, stats: np.ndarray, weight: np.ndarray,
             mode: str = "source") -> np.ndarray:
    """Event-weighted counts of clipped fields and rows, for reporting only."""
    clipped = np.abs((positive.astype(np.float32)-stats[..., 0, :])*stats[..., 1, :]) > 8
    if mode == "unclip33":
        clipped[:, FIELD] = False
    return np.r_[weight @ clipped, weight @ clipped.any(1)]


@torch.inference_mode()
def evaluate(name: str, smoke: bool = False) -> None:
    start = time.monotonic()
    models = []
    seeds = range(1) if smoke else SEEDS
    for seed in seeds:
        net, mean, scale = load(metadata("transfer", name, "rerank", seed, False), "cuda")
        current = torch.stack([mean, scale])
        if models:
            torch.testing.assert_close(current, source, rtol=0, atol=0)
        else:
            source = current
        models.append(net)
    starts, stats = load_scaler(name)
    x, p = panel(name, "test", "transfer", smoke)
    n = len(x)
    mult = np.load(queries(name) / "test_mult.npy")[:n]
    if mult.shape != (n,) or np.any(mult < 1):
        raise ValueError("Incorrect event counts")
    source_np = source.cpu().numpy()
    modes = controls(name)
    ranks = np.empty((len(modes), 2, len(seeds), n), np.float64)
    # Reporting uses the positive positions only after computing scores.
    clipped = np.zeros((1+len(modes), 129))
    repeats = 0
    size = 2048 if SIZES[name] == 100 else 8192
    for i in range(0, n, size):
        sl = slice(i, min(n, i+size))
        ids = np.searchsorted(starts, np.arange(sl.start, sl.stop), side="right")-1
        target = torch.from_numpy(stats[ids]).cuda()
        raw, hints = x[sl].cuda(), p[sl].cuda()
        for k, mode in enumerate(modes):
            params = select_stats(mode, source, target)
            batch = standardize(raw, params, mode)
            logits = torch.stack([net(batch, hints) for net in models]).cpu().numpy()
            seen = x[sl, :, 21].numpy().astype(bool)
            for seed, z in enumerate(logits):
                ranks[k, 0, seed, sl] = reciprocal(z, name, mult[sl])
                ranks[k, 1, seed, sl] = seen_first(z, seen)
            positive = x[sl, 0].numpy()
            weight = mult[sl].astype(np.float64)*seen[:, 0]
            if k == 0:
                repeats += int(weight.sum())
                clipped[0] += clipping(positive, source_np, weight)
            clipped[k+1] += clipping(positive, params.cpu().numpy(), weight, mode)
        if (i//size) % 100 == 0:
            print(name, sl.stop, "of", n, "seconds", round(time.monotonic()-start, 1))

    if smoke:
        print(name, "smoke", ranks.mean(axis=-1))
        return
    if repeats <= 0:
        raise ValueError("Missing repeat observations")
    for mode, counts in zip(("source", *modes), clipped, strict=True):
        rates = counts / repeats
        print(name, mode, repeats, "clipped fraction fields/any/32/33",
              rates[:-1].mean(), rates[-1], *rates[32:34])
        save(OUT / name / f"{mode}_clipping.npy", rates)
    for k, mode in enumerate(modes):
        for j, suffix in enumerate(("", "_seen")):
            for seed in seeds:
                rr = ranks[k, j, seed]
                key = f"{mode}{suffix}_{seed}_test"
                save(OUT / name / f"{key}.npy", rr)
                print(name, key, np.average(rr, weights=mult))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=SIZES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    init_device()
    for graph in args.targets:
        evaluate(graph, args.smoke)
        torch.cuda.empty_cache()
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
