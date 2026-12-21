"""Fit one independent graph or one strictly source-only, update-matched fold."""
import argparse
from collections.abc import Callable
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor, nn

from round5.data import ROOT
from round5.run import normalize
from round7.data import SIZES
from round8.model import SharedRanker
from round8.prepare import folder as features
from round8.run import EPOCHS, SEEDS, statistics
from round9.model import PathRanker
from round9.prepare import folder as records
from round10.model import EvidenceRanker
from round10.run import OUT as WIDE, init_device, sources

NEW = ("Flickr", "YouTube")
WIDTHS = {**SIZES, **dict.fromkeys(NEW, 100)}
ARMS = {"single": ("base", "pooled", "paths"), "transfer": ("paths", "fixed", "rerank")}
EXTRA = {"single": ("fixed", "rerank"), "transfer": ("base", "pooled")}
OUT = ROOT / "runs/round11"
BATCHES = 256


def design(protocol: str, target: str) -> tuple[str, ...]:
    if protocol == "single" and target in WIDTHS:
        return (target,)
    if protocol == "transfer" and target in SIZES:
        return sources(target)
    raise ValueError(f"Unsupported protocol or target: {protocol} {target}")


def methods_for(protocol: str, target: str, extra: bool) -> tuple[str, ...]:
    design(protocol, target)
    if extra and protocol == "single" and target not in NEW:
        raise ValueError("Additional single-graph arms are for TGB-Seq only")
    return (EXTRA if extra else ARMS)[protocol]


def metadata(protocol: str, target: str, method: str, seed: int, smoke: bool) -> dict:
    graphs = design(protocol, target)
    methods = methods_for(protocol, target, method not in ARMS[protocol])
    if method not in methods or seed not in SEEDS:
        raise ValueError("Unsupported method or seed")
    return schedule(protocol, target, method, seed, smoke, graphs)


def schedule(protocol: str, target: str, method: str, seed: int, smoke: bool,
             graphs: tuple[str, ...]) -> dict:
    # Preserve batch size and match the joint schedule even when decay is mid-pass.
    updates = EPOCHS * BATCHES * (len(SIZES) if protocol == "transfer" else 1)
    batches = 2 if smoke else BATCHES
    if smoke:
        updates = 2 * batches * len(graphs)
    passes, leftover = divmod(updates, batches * len(graphs))
    if leftover:
        raise ValueError("Expected full source passes")
    return dict(protocol=protocol, target=target, sources=graphs, method=method,
                seed=seed, smoke=smoke, batches=batches, passes=passes,
                updates=updates, decay_after=updates * (EPOCHS - 3) // EPOCHS)


def checkpoint(meta: dict) -> Path:
    prefix = "smoke_" if meta["smoke"] else ""
    name = "{protocol}_{method}_{seed}.pt".format(**meta)
    return OUT / meta["target"] / (prefix + name)


def model_for(method: str) -> nn.Module:
    if method == "base":
        return SharedRanker("adaptive")
    if method in ("paths", "pooled"):
        return PathRanker(method)
    return EvidenceRanker(method)


def panel(name: str, split: str, protocol: str, smoke: bool,
          extra: bool = False) -> tuple[Tensor, Tensor]:
    if split not in ("train", "test"):
        raise ValueError("No target validation or model selection")
    wide = protocol == "transfer" or extra
    x = np.load(features(name) / f"{split}_x.npy", mmap_mode="c")
    path = WIDE / name if wide else records(name)
    p = np.load(path / f"{split}_paths.npy", mmap_mode="c")
    if (x.dtype != np.float16 or x.shape[1:] != (WIDTHS[name] + 1, 128)
            or not len(x) or p.dtype != np.uint8
            or p.shape != (*x.shape[:2], 8 if wide else 4, 16)):
        raise ValueError(f"Invalid {split} panel for {name}")
    if split == "train" and len(x) != BATCHES * (512 if WIDTHS[name] == 100 else 1024):
        raise ValueError("Training budget mismatch")
    limit = 1024 if smoke else None
    return torch.from_numpy(x[:limit]), torch.from_numpy(p[:limit])


def score(net: nn.Module, method: str, x: Tensor, paths: Tensor) -> Tensor:
    if method == "base":
        return net(x)
    return net(x, paths[..., :4, :] if method in ("paths", "pooled") else paths)


def load(meta: dict, device: str = "cpu") -> tuple[nn.Module, Tensor, Tensor]:
    saved = torch.load(checkpoint(meta), map_location=device, weights_only=True)
    if saved["meta"] != meta or saved["steps"] != (meta["decay_after"], meta["updates"]):
        raise ValueError("Checkpoint source, schedule or completed update count mismatch")
    net = model_for(meta["method"]).to(device)
    net.load_state_dict(saved["model"])
    return net.eval(), saved["mean"], saved["scale"]


def optimize(meta: dict, graphs: list[Tensor], paths: list[Tensor],
             mean: Tensor, scale: Tensor,
             factory: Callable[[str], nn.Module] = model_for) -> tuple[nn.Module, tuple[int, int]]:
    torch.manual_seed(meta["seed"])
    method = meta["method"]
    net = factory(method).to(mean.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=mean.is_cuda)
    steps, decay = 0, None
    for _ in range(meta["passes"]):
        orders = [torch.randperm(len(x), device=x.device).chunk(meta["batches"]) for x in graphs]
        for group in zip(*orders, strict=True):
            for x, p, idx in zip(graphs, paths, group, strict=True):
                if steps == meta["decay_after"]:
                    opt.param_groups[0]["lr"] = .0006
                    decay = steps
                batch = normalize(x.index_select(0, idx), mean, scale)
                z = score(net, method, batch, p.index_select(0, idx))
                loss = (torch.logsumexp(z, 1) - z[:, 0]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps += 1
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
    if (decay, steps) != (meta["decay_after"], meta["updates"]):
        raise RuntimeError("Training schedule mismatch")
    if any(int(s["step"].item()) != steps for s in opt.state.values()):
        raise RuntimeError("AdamW step counter mismatch")
    return net, (decay, steps)


def fit(protocol: str, target: str, smoke: bool, resume: bool, extra: bool = False) -> None:
    start = time.monotonic()
    names = design(protocol, target)
    methods = methods_for(protocol, target, extra)
    print(protocol, target, methods, "fit on", names)
    train = [panel(name, "train", protocol, smoke, extra) for name in names]
    graphs = [x.cuda() for x, _ in train]
    mean, scale = statistics(graphs)
    torch.cuda.empty_cache()
    paths = [p.cuda() for _, p in train]
    for method in methods:
        for seed in (range(1) if smoke else SEEDS):
            meta = metadata(protocol, target, method, seed, smoke)
            dst = checkpoint(meta)
            if resume and dst.exists():
                load(meta)
                print("verified existing", dst.stem)
                continue
            net, steps = optimize(meta, graphs, paths, mean, scale)
            dst.parent.mkdir(exist_ok=True, parents=True)
            tmp = dst.with_suffix(".tmp.pt")
            torch.save(dict(model=net.state_dict(), meta=meta, mean=mean, scale=scale,
                            steps=steps), tmp)
            tmp.replace(dst)
            print(target, dst.stem, "decay, steps", steps, "elapsed", round(time.monotonic()-start, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=ARMS)
    parser.add_argument("targets", nargs="+", choices=WIDTHS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extra", action="store_true", help="Fit only round 12 additions")
    args = parser.parse_args()
    init_device()
    for graph in args.targets:
        fit(args.protocol, graph, args.smoke, args.resume, args.extra)
        torch.cuda.empty_cache()
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
