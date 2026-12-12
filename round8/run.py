"""Train one shared checkpoint per seed and variant. Each graph has its own event history."""
import argparse
import time

import numpy as np
import torch
from torch import Tensor

from round4.run import init_gpu
from round5.run import normalize
from round7.data import SIZES, folder as prior
from round7.run import metrics
from round8.model import SharedRanker
from round8.prepare import folder

SEEDS = range(5)
VARIANTS = ("static", "adaptive")
EPOCHS = 12


def statistics(graphs: list[Tensor]) -> tuple[Tensor, Tensor]:
    sample = torch.cat([x[::4, col] for x in graphs for col in (0, 1, -1)])
    std, mean = torch.std_mean(sample.float(), dim=0)
    return mean, std.clamp_min(.04).reciprocal()


def arms(without_paths: bool) -> tuple[str, ...]:
    return ("without_paths",) if without_paths else VARIANTS


def ranker(variant: str) -> SharedRanker:
    return SharedRanker("adaptive" if variant == "without_paths" else variant)


def fit(smoke: bool, without_paths: bool = False) -> None:
    start = time.monotonic()
    graphs = []
    for name in SIZES:
        raw = np.load(folder(name) / "train_x.npy", mmap_mode="c")
        graphs.append(torch.from_numpy(raw[:2048 if smoke else None]).cuda())
    mean, scale = statistics(graphs)
    if without_paths:
        # Validation-only retraining control. Mask co-visits and two-hop paths on all graphs.
        scale[48:62] = 0
    for variant in arms(without_paths):
        for seed in ([0] if smoke else SEEDS):
            torch.manual_seed(seed)
            net = ranker(variant).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
            for epoch in range(1 if smoke else EPOCHS):
                if epoch == EPOCHS - 3:
                    opt.param_groups[0]["lr"] = .0006
                # Equal update counts for each graph. Full coverage, without replacement.
                steps = 2 if smoke else 256
                batches = [torch.randperm(len(x), device=x.device).chunk(steps) for x in graphs]
                for triplet in zip(*batches, strict=True):
                    for x, idx in zip(graphs, triplet):
                        z = net(normalize(x.index_select(0, idx), mean, scale))
                        loss = (torch.logsumexp(z, 1) - z[:, 0]).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                if not torch.isfinite(loss):
                    raise ValueError("Invalid objective")
            key = "smoke_" if smoke else ""
            torch.save((net.state_dict(), mean, scale), folder() / f"{key}{variant}_{seed}.pt")
            print(variant, seed, "elapsed", round(time.monotonic() - start, 1))


@torch.inference_mode()
def evaluate(split: str, smoke: bool, without_paths: bool = False) -> None:
    if without_paths and split != "val":
        raise ValueError("The path ablation is validation-only")
    models = []
    for variant in arms(without_paths):
        for seed in ([0] if smoke else SEEDS):
            key = "smoke_" if smoke else ""
            path = folder() / f"{key}{variant}_{seed}.pt"
            state, mu, sc = torch.load(path, map_location="cuda", weights_only=True)
            if models:
                torch.testing.assert_close(mu, mean, rtol=0, atol=0)
                torch.testing.assert_close(sc, scale, rtol=0, atol=0)
            else:
                mean, scale = mu, sc
            net = ranker(variant).cuda()
            net.load_state_dict(state)
            models.append((variant, seed, net.eval()))
    for name in SIZES:
        start = time.monotonic()
        root = folder(name)
        raw = np.load(root / f"{split}_x.npy", mmap_mode="c")
        x = torch.from_numpy(raw[:1024 if smoke else None])
        mult = np.load(prior(name) / f"{split}_mult.npy")[:len(x)]
        rr = np.empty((len(models), len(x)), np.float64)
        block = 8192 if name == "review" else 32768
        for i in range(0, len(x), block):
            j = min(i + block, len(x))
            scores = torch.empty((len(models), j - i, x.shape[1]), device="cuda")
            for k in range(i, j, block // 4):
                end = min(k + block // 4, j)
                batch = normalize(x[k:end].cuda(), mean, scale)
                for m, (_, _, net) in enumerate(models):
                    scores[m, k-i:end-i] = net(batch)
            for m, z in enumerate(scores.cpu().numpy()):
                rr[m, i:j] = metrics(name, z, mult[i:j])
            if (i // block) % 32 == 0:
                print(name, split, j, "of", len(x), "seconds", round(time.monotonic() - start, 1))
        for (v, seed, _), r in zip(models, rr):
            print(name, split, v, seed, f"{np.average(r, weights=mult):.8f}")
            if not smoke:
                np.save(root / f"{v}_{seed}_{split}.npy", r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["smoke", "train", "val", "test", "ablate"])
    a = p.parse_args()
    init_gpu()
    if a.action == "smoke":
        fit(True)
        evaluate("val", True)
    elif a.action == "ablate":
        fit(False, without_paths=True)
        torch.cuda.empty_cache()
        evaluate("val", False, without_paths=True)
    elif a.action == "train":
        fit(False)
    else:
        evaluate(a.action, False)
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
