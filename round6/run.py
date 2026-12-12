"""Matched target training and frozen transfer with one pass over each evaluation panel."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from round4.run import init_gpu
from round5.data import OUT as WIKI
from round5.run import network, normalize, official_metric
from round6.data import DIGESTS, folder

SEEDS = range(5)
EPOCHS = 20
VARIANTS = ("transfer", "base", "patterns")


def features(root: Path, split: str, kind: str) -> Tensor:
    x = torch.from_numpy(np.load(root / f"{split}_{kind}.npy", mmap_mode="c"))
    expected = 88 if kind == "base" else 40
    if x.shape[2] != expected:
        raise ValueError("Wrong feature panel")
    return x


def train(root: Path, variant: str, smoke: bool) -> None:
    tick = time.monotonic()
    n = 2048 if smoke else None
    x = features(root, "train", "base")[:n].cuda()
    if variant == "patterns":
        x = torch.cat((x, features(root, "train", "patterns")[:n].cuda()), 2)
    log_w = torch.from_numpy(np.load(root / "train_log_w.npy")[:n]).cuda()
    sample = torch.cat((x[:, 0], x[:, -1])).float()
    std, mean = torch.std_mean(sample, dim=0)
    scale = std.clamp_min(.04).reciprocal()
    for seed in ([0] if smoke else SEEDS):
        torch.manual_seed(seed)
        model = network(x.shape[2]).cuda()
        optim = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
        for _ in range(1 if smoke else EPOCHS):
            for idx in torch.randperm(len(x), device="cuda").split(512):
                logits = model(normalize(x.index_select(0, idx), mean, scale)).squeeze(-1)
                loss = (torch.logsumexp(logits + log_w[idx], 1) - logits[:, 0]).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
        if not torch.isfinite(loss):
            raise ValueError("Invalid loss")
        print(root.name, variant, seed, "seconds", round(time.monotonic()-tick, 1))
        key = "smoke" if smoke else variant
        torch.save((model.state_dict(), mean, scale), root / f"{key}_{seed}.pt")


def load_models(root: Path, variants: list[str], smoke: bool) -> list:
    models = []
    for variant in variants:
        for seed in ([0] if smoke else SEEDS):
            if variant == "transfer":
                path = WIKI / f"full_{seed}_20.pt"
            else:
                key = "smoke" if smoke else variant
                path = root / f"{key}_{seed}.pt"
            state, mean, scale = torch.load(path, map_location="cuda", weights_only=True)
            net = network(128 if variant == "patterns" else 88).cuda()
            net.load_state_dict(state)
            models.append((variant, seed, net.eval(), mean, scale))
    return models


@torch.inference_mode()
def evaluate(name: str, split: str, variants: list[str], smoke: bool) -> None:
    root = folder(name)
    tick = time.monotonic()
    models = load_models(root, variants, smoke)
    base = features(root, split, "base")
    extra = features(root, split, "patterns") if "patterns" in variants else None
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")[:512 if smoke else None]
    rr = np.empty((len(models), len(ids)), np.float64)
    for start in range(0, len(ids), 4096):
        stop = min(start+4096, len(ids))
        scores = torch.empty((len(models), stop-start, ids.shape[1]), device="cuda")
        for i in range(start, stop, 256):
            j = min(stop, i+256)
            x = base[i:j].cuda()
            both = torch.cat((x, extra[i:j].cuda()), 2) if extra is not None else None
            for k, (v, _, net, mean, scale) in enumerate(models):
                z = normalize(both if v == "patterns" else x, mean, scale)
                scores[k, i-start:j-start] = net(z).squeeze(-1)
        cpu = scores.cpu().numpy()
        del scores
        for k in range(len(models)):
            rr[k, start:stop] = official_metric(cpu[k], ids[start:stop], f"tgbl-{name}")
        if start % 32768 == 0:
            print(name, split, stop, "of", len(ids), "seconds", round(time.monotonic()-tick, 1))
    for (v, seed, *_), metric in zip(models, rr):
        print(name, split, v, seed, f"{metric.mean():.8f}", "H@1", (metric == 1).mean())
        if not smoke:
            np.save(root / f"{v}_{seed}_{split}.npy", metric)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=DIGESTS)
    p.add_argument("action", choices=["smoke", "train", "val", "test"])
    p.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    args = p.parse_args()
    init_gpu()
    root = folder(args.name)
    if args.action == "smoke":
        train(root, "patterns", True)
        evaluate(args.name, "val", ["transfer", "patterns"], True)
    elif args.action == "train":
        for variant in args.variants:
            if variant != "transfer":
                train(root, variant, False)
    else:
        evaluate(args.name, args.action, args.variants, False)
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))


if __name__ == "__main__":
    main()
