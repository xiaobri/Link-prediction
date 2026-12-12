"""Matched training and official evaluation on the same three TGB v2 panels as R8."""
import argparse
import time

import numpy as np
import torch
from torch import Tensor

from round4.run import init_gpu
from round5.run import normalize
from round7.data import SIZES, folder as prior
from round7.run import metrics
from round8.prepare import folder as base
from round8.run import EPOCHS, SEEDS, statistics
from round9.model import PathRanker
from round9.prepare import folder

VARIANTS = ("pooled", "paths")


def panel(name: str, split: str, smoke: bool) -> tuple[Tensor, Tensor]:
    x = np.load(base(name) / f"{split}_x.npy", mmap_mode="c")
    p = np.load(folder(name) / f"{split}_paths.npy", mmap_mode="c")
    if (x.dtype != np.float16 or p.dtype != np.uint8 or x.shape[2] != 128
            or p.shape != (*x.shape[:2], 4, 16) or p.shape[1] != SIZES[name] + 1):
        raise ValueError("Mismatched path and clock panels")
    size = 1024 if smoke else None
    return torch.from_numpy(x[:size]), torch.from_numpy(p[:size])


def fit(smoke: bool) -> None:
    start = time.monotonic()
    panels = [panel(name, "train", smoke) for name in SIZES]
    graphs = [x.cuda() for x, _ in panels]
    mean, scale = statistics(graphs)
    torch.cuda.empty_cache()
    records = [p.cuda() for _, p in panels]
    for variant in VARIANTS:
        for seed in ([0] if smoke else SEEDS):
            torch.manual_seed(seed)
            model = PathRanker(variant).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
            for epoch in range(1 if smoke else EPOCHS):
                if epoch == EPOCHS - 3:
                    opt.param_groups[0]["lr"] = .0006
                steps = 2 if smoke else 256
                batches = [torch.randperm(len(x), device=x.device).chunk(steps) for x in graphs]
                for triplet in zip(*batches, strict=True):
                    for x, p, idx in zip(graphs, records, triplet, strict=True):
                        z = model(normalize(x.index_select(0, idx), mean, scale),
                                  p.index_select(0, idx))
                        loss = (torch.logsumexp(z, 1) - z[:, 0]).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                if not torch.isfinite(loss):
                    raise ValueError("Invalid objective")
            key = "smoke_" if smoke else ""
            torch.save((model.state_dict(), mean, scale), folder() / f"{key}{variant}_{seed}.pt")
            print(variant, seed, "elapsed", round(time.monotonic() - start, 1))


@torch.inference_mode()
def evaluate(split: str, smoke: bool) -> None:
    models = []
    for variant in VARIANTS:
        for seed in ([0] if smoke else SEEDS):
            key = "smoke_" if smoke else ""
            path = folder() / f"{key}{variant}_{seed}.pt"
            state, mu, sc = torch.load(path, map_location="cuda", weights_only=True)
            if models:
                torch.testing.assert_close(mu, mean, rtol=0, atol=0)
                torch.testing.assert_close(sc, scale, rtol=0, atol=0)
            else:
                mean, scale = mu, sc
            net = PathRanker(variant).cuda()
            net.load_state_dict(state)
            models.append((variant, seed, net.eval()))
    for name in (("review",) if smoke else SIZES):
        start = time.monotonic()
        x, paths = panel(name, split, smoke)
        mult = np.load(prior(name) / f"{split}_mult.npy")[:len(x)]
        rr = np.empty((len(models), len(x)), np.float64)
        block = 8192 if name == "review" else 32768
        for i in range(0, len(x), block):
            j = min(i + block, len(x))
            scores = torch.empty((len(models), j - i, x.shape[1]), device="cuda")
            for k in range(i, j, block // 4):
                end = min(k + block // 4, j)
                batch, hints = normalize(x[k:end].cuda(), mean, scale), paths[k:end].cuda()
                for m, (_, _, net) in enumerate(models):
                    scores[m, k-i:end-i] = net(batch, hints)
            for m, z in enumerate(scores.cpu().numpy()):
                rr[m, i:j] = metrics(name, z, mult[i:j])
            if (i // block) % 32 == 0:
                print(name, split, j, "of", len(x), "seconds", round(time.monotonic() - start, 1))
        for (v, seed, _), r in zip(models, rr):
            print(name, split, v, seed, f"{np.average(r, weights=mult):.8f}")
            if not smoke:
                np.save(folder(name) / f"{v}_{seed}_{split}.npy", r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["smoke", "train", "val", "test"])
    args = parser.parse_args()
    init_gpu()
    if args.action == "smoke":
        fit(True)
        evaluate("val", True)
    elif args.action == "train":
        fit(False)
    else:
        evaluate(args.action, False)
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
