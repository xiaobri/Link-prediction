"""Rerank complete official lists, retaining event-level ranks for paired comparisons."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor, nn

from round5.run import normalize
from round7.data import SIZES, folder as queries
from round7.run import metrics
from round8.run import SEEDS
from round10.run import init_device
from round11 import train as previous
from round11.evaluate import save, sequence_reciprocal
from round13.model import CompressedRanker, pack
from round13.train import COMPRESSED, EXTRA, GRAPHS, OLD, OUT, load, metadata, methods, panel

SWAP = "swap"


def protocol(name: str, local: bool = False) -> str:
    return "transfer" if name in SIZES and not local else "single"


def reuse(name: str, method: str, local: bool) -> bool:
    return name not in EXTRA and method in OLD and not (local and method == "fixed")


def ranks_file(name: str, method: str, seed: int, local: bool = False) -> Path:
    root = previous.OUT if reuse(name, method, local) else OUT
    return root / name / f"{protocol(name, local)}_{method}_{seed}_test.npy"


def fitted(name: str, method: str, seed: int, device: str = "cuda",
           local: bool = False) -> tuple[nn.Module, Tensor, Tensor]:
    if method == SWAP:
        wide, mu, sc = fitted(name, "fixed", seed, device, local)
        model = CompressedRanker("mean8")
        model.load_state_dict(wide.state_dict())
        return model.eval().to(device), mu, sc
    if reuse(name, method, local):
        return previous.load(previous.metadata(protocol(name, local), name, method, seed, False), device)
    return load(metadata(name, method, seed, False, local), device)


def score(net: nn.Module, method: str, batch: Tensor, raw: Tensor, packed: Tensor) -> Tensor:
    if method in (*COMPRESSED, SWAP):
        return net(batch, packed)
    return previous.score(net, method, batch, raw)


@torch.inference_mode()
def evaluate(name: str, seeds: list[int], smoke: bool = False, local: bool = False) -> None:
    start = time.monotonic()
    labels = methods(name, local)
    if not smoke:
        if "fixed" not in labels:
            labels += ("fixed",)
        labels += (SWAP,)
    models = []
    for method in labels:
        for seed in seeds:
            if smoke:
                model, mu, sc = load(metadata(name, method, seed, True, local), "cuda")
            else:
                model, mu, sc = fitted(name, method, seed, local=local)
            if models:
                torch.testing.assert_close(mu, mean, atol=0, rtol=0)
                torch.testing.assert_close(sc, scale, atol=0, rtol=0)
            else:
                mean, scale = mu, sc
            models.append((method, seed, model))
    x, p = panel(name, "train" if smoke else "test", smoke)
    mult = np.ones(len(x), np.int32) if smoke else np.load(queries(name) / "test_mult.npy")
    if mult.shape != (len(x),):
        raise ValueError("Wrong number of test rows")
    rr = np.empty((len(models), len(x)), np.float64)
    block = 8192 if x.shape[1] == 101 else 32768
    for i in range(0, len(x), block):
        j = min(i + block, len(x))
        scores = torch.empty((len(models), j-i, x.shape[1]), device="cuda")
        for k in range(i, j, block//4):
            end = min(k + block//4, j)
            batch = normalize(x[k:end].cuda(), mean, scale)
            raw = p[k:end].cuda()
            packed = pack(raw)
            for m, (method, _, net) in enumerate(models):
                scores[m, k-i:end-i] = score(net, method, batch, raw, packed)
        for m, z in enumerate(scores.cpu().numpy()):
            # All six sequence graphs use the same official TGB-Seq evaluator.
            rr[m, i:j] = (metrics(name, z, mult[i:j]) if name in SIZES
                          else sequence_reciprocal(z, mult[i:j]))
        if (i//block) % 32 == 0:
            print(name, j, len(x), round(time.monotonic()-start, 2), flush=True)
    for (method, seed, _), values in zip(models, rr, strict=True):
        print(name, method, seed, "smoke" if smoke else "test", np.average(values, weights=mult))
        if smoke:
            continue
        dst = ranks_file(name, method, seed, local)
        if name not in EXTRA and method == "fixed" and not local:
            np.testing.assert_array_equal(np.load(dst), values)
        else:
            save(dst, values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=GRAPHS)
    parser.add_argument("seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    init_device()
    evaluate(args.name, args.seeds, args.smoke, args.local)
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
