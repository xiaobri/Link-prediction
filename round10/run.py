"""Fit shared or leave-one-graph-out rankers. No target statistics in transfer."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor

from round5.data import ROOT
from round5.run import normalize
from round7.data import SIZES, folder as queries
from round7.run import metrics
from round8.prepare import folder as history
from round8.run import EPOCHS, statistics
from round10.model import EvidenceRanker

VARIANTS = ("paths", "fixed", "rerank")
SEEDS = {"joint": range(5), "transfer": range(3)}
OUT = ROOT / "runs" / "round10"


def sources(held_out: str | None) -> tuple[str, ...]:
    if held_out is not None and held_out not in SIZES:
        raise ValueError(held_out)
    return tuple(name for name in SIZES if name != held_out)


def panel(name: str, split: str, smoke: bool) -> tuple[Tensor, Tensor]:
    x = np.load(history(name) / f"{split}_x.npy", mmap_mode="c")
    records = np.load(OUT / name / f"{split}_paths.npy", mmap_mode="c")
    if (x.dtype != np.float16 or records.dtype != np.uint8 or x.ndim != 3
            or x.shape[1:] != (SIZES[name]+1, 128)
            or records.shape != (*x.shape[:2], 8, 16)):
        raise ValueError(f"Invalid panel {name} {split}")
    size = 1024 if smoke else None
    return torch.from_numpy(x[:size]), torch.from_numpy(records[:size])


def checkpoint(held_out: str | None, variant: str, seed: int, smoke: bool) -> Path:
    prefix = "joint" if held_out is None else f"without_{held_out}"
    return OUT / f"{'smoke_' if smoke else ''}{prefix}_{variant}_{seed}.pt"


def metadata(held_out: str | None, variant: str, seed: int, smoke: bool) -> dict:
    return dict(sources=sources(held_out), excluded=held_out, variant=variant, seed=seed,
                epochs=1 if smoke else EPOCHS, slots=4 if variant == "paths" else 8)


def fit(held_out: str | None, variants: tuple[str, ...], seeds: range, smoke: bool) -> None:
    start = time.monotonic()
    train = [panel(name, "train", smoke) for name in sources(held_out)]
    graphs = [x.cuda() for x, _ in train]
    mean, scale = statistics(graphs)
    torch.cuda.empty_cache()
    records = [p.cuda() for _, p in train]
    print("fit on", sources(held_out), "exclude", held_out, "rows", [len(x) for x in graphs])
    for variant in variants:
        for seed in seeds:
            torch.manual_seed(seed)
            model = EvidenceRanker(variant).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=.003, fused=True)
            meta = metadata(held_out, variant, seed, smoke)
            for epoch in range(meta["epochs"]):
                if epoch == EPOCHS - 3:
                    opt.param_groups[0]["lr"] = .0006
                steps = 2 if smoke else 256
                batches = [torch.randperm(len(x), device=x.device).chunk(steps) for x in graphs]
                for group in zip(*batches, strict=True):
                    for x, p, idx in zip(graphs, records, group, strict=True):
                        z = model(normalize(x.index_select(0, idx), mean, scale),
                                  p.index_select(0, idx))
                        loss = (torch.logsumexp(z, 1) - z[:, 0]).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                if not torch.isfinite(loss):
                    raise ValueError("Invalid objective")
            dst = checkpoint(held_out, variant, seed, smoke)
            tmp = dst.with_suffix(".tmp.pt")
            torch.save(dict(model=model.state_dict(), mean=mean, scale=scale, meta=meta), tmp)
            tmp.replace(dst)
            print(dst.stem, "seconds", round(time.monotonic()-start, 1))


def load(held_out: str | None, variant: str, seed: int, smoke: bool,
         device: str = "cuda") -> tuple[EvidenceRanker, Tensor, Tensor]:
    saved = torch.load(checkpoint(held_out, variant, seed, smoke),
                       map_location=device, weights_only=True)
    if saved["meta"] != metadata(held_out, variant, seed, smoke):
        raise ValueError("Unexpected training metadata")
    net = EvidenceRanker(variant).to(device)
    net.load_state_dict(saved["model"])
    return net.eval(), saved["mean"], saved["scale"]


@torch.inference_mode()
def evaluate(name: str, protocol: str, split: str, variants: tuple[str, ...],
             seeds: range, smoke: bool) -> None:
    if protocol == "transfer" and split != "test" and not smoke:
        raise ValueError("Transfer has no target validation step")
    start = time.monotonic()
    models = []
    held_out = name if protocol == "transfer" else None
    for variant in variants:
        for seed in seeds:
            net, mu, sc = load(held_out, variant, seed, smoke)
            if models:
                torch.testing.assert_close(mu, mean, rtol=0, atol=0)
                torch.testing.assert_close(sc, scale, rtol=0, atol=0)
            else:
                mean, scale = mu, sc
            models.append((variant, seed, net))
    x, paths = panel(name, split, smoke)
    mult = np.load(queries(name) / f"{split}_mult.npy")[:len(x)]
    rr = np.empty((len(models), len(x)), np.float64)
    block = 8192 if name == "review" else 32768
    for i in range(0, len(x), block):
        j = min(i+block, len(x))
        scores = torch.empty((len(models), j-i, x.shape[1]), device="cuda")
        for k in range(i, j, block//4):
            end = min(k+block//4, j)
            batch = normalize(x[k:end].cuda(), mean, scale)
            hints = paths[k:end].cuda()
            for m, (_, _, net) in enumerate(models):
                scores[m, k-i:end-i] = net(batch, hints)
        for m, z in enumerate(scores.cpu().numpy()):
            rr[m, i:j] = metrics(name, z, mult[i:j])
        if (i//block) % 48 == 0:
            print(name, split, j, "of", len(x), "seconds", round(time.monotonic()-start, 1))
    for (variant, seed, _), r in zip(models, rr, strict=True):
        key = f"{protocol}_{variant}_{seed}_{split}"
        print(name, key, f"{np.average(r, weights=mult):.8f}")
        if not smoke:
            dst = OUT / name / f"{key}.npy"
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, r)
            tmp.replace(dst)


def init_device() -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose a single GPU")
    free, total = torch.cuda.mem_get_info()
    cap = min(12 * 1024**3, int(.7 * free))
    if cap < 2 * 1024**3:
        raise RuntimeError("Insufficient free memory")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), "cap GiB", round(cap / 2**30, 2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=SEEDS)
    p.add_argument("action", choices=["smoke", "train", "val", "test"])
    args = p.parse_args()
    joint = args.protocol == "joint"
    smoke = args.action == "smoke"
    if not joint and args.action == "val":
        p.error("Only joint models use validation")
    variants = VARIANTS[1:] if joint else VARIANTS
    seeds = range(1) if smoke else SEEDS[args.protocol]
    init_device()
    if args.action == "train" or smoke:
        for target in ([None] if joint else list(SIZES)):
            fit(target, variants, seeds, smoke)
            torch.cuda.empty_cache()
    if args.action in ("val", "test") or (smoke and joint):
        for name in (("review",) if smoke else SIZES):
            evaluate(name, args.protocol, "val" if smoke else args.action, variants, seeds, smoke)
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))


if __name__ == "__main__":
    main()
