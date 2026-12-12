"""Fit on training events only. Selection uses validation. Evaluate locked checkpoints separately."""
import argparse
import time

import numpy as np
import torch
from torch import nn, Tensor

from round4.run import init_gpu
from round5.data import OUT
from round5.history import WIDTH

SEEDS = range(5)


def network(width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))


def normalize(x: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
    return ((x.float() - mean) * scale).clamp_(-8, 8)


def official_metric(scores: np.ndarray, ids: np.ndarray, name: str = "tgbl-wiki") -> np.ndarray:
    from tgb.linkproppred.evaluate import Evaluator
    if scores.shape != ids.shape or not np.isfinite(scores).all() or (ids[:, 0] < 0).any():
        raise ValueError("Invalid candidate scores")
    evaluator = Evaluator(name=name)
    rr = np.empty(len(ids))
    total = 0.
    sizes = (ids >= 0).sum(1)
    for k in np.unique(sizes):
        take = sizes == k
        if np.any(ids[take, :k] < 0):
            raise ValueError("Expected right padding")
        s = scores[take, :k]
        stats = evaluator.eval({"y_pred_pos": s[:, 0], "y_pred_neg": s[:, 1:],
                                "eval_metric": ["mrr"]})
        total += float(stats["mrr"]) * len(s)
        rr[take] = 1 / (1 + (s[:, 1:] > s[:, :1]).sum(1)
                        + .5 * (s[:, 1:] == s[:, :1]).sum(1))
    if not np.isclose(total / len(ids), rr.mean(), atol=1e-7, rtol=0):
        raise AssertionError("Official MRR mismatch")
    return rr


@torch.no_grad()
def predict(net: nn.Module, mean: Tensor, scale: Tensor, x: Tensor) -> np.ndarray:
    net.eval()
    scores = []
    for batch in x.split(256):
        features = normalize(batch.cuda(), mean, scale)
        scores.append(net(features).squeeze(-1).cpu())
    return torch.cat(scores).numpy()


def panel(split: str, smoke: bool, width: int) -> tuple[Tensor, np.ndarray]:
    n = 256 if smoke else None
    return (torch.from_numpy(np.load(OUT / f"{split}.npy", mmap_mode="c")[:n, :, :width]),
            np.load(OUT / f"{split}_ids.npy")[:n])


def fit(args: argparse.Namespace) -> None:
    raw = np.load(OUT / "train.npy", mmap_mode="c")
    x = torch.from_numpy(raw[:2048 if args.smoke else None, :, :args.width]).contiguous().cuda()
    w = torch.from_numpy(np.load(OUT / "train_log_w.npy")[:len(x)]).cuda()
    val, ids = panel("val", args.smoke, args.width)
    # Balance positives and random candidates in the normalization statistics.
    sample = torch.cat((x[:, 0], x[:, -1])).float()
    std, mean = torch.std_mean(sample, dim=0)
    scale = std.clamp_min(.04).reciprocal()
    if args.variant == "basic":
        scale[48:] = 0
    for seed in args.seeds:
        torch.manual_seed(seed)
        net = network(args.width).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
        for epoch in range(1, max(args.epochs)+1):
            net.train()
            for idx in torch.randperm(len(x), device=x.device).split(512):
                scores = net(normalize(x.index_select(0, idx), mean, scale)).squeeze(-1)
                loss = (torch.logsumexp(scores + w[idx], 1) - scores[:, 0]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch not in args.epochs:
                continue
            rr = official_metric(predict(net, mean, scale, val), ids)
            print(args.variant, seed, epoch, "val", f"{rr.mean():.8f}", "hit1", (rr == 1).mean(),
                  "elapsed", round(time.monotonic()-args.start, 1))
            if not args.smoke:
                key = OUT / f"{args.variant}_{seed}_{epoch}"
                torch.save((net.state_dict(), mean, scale), key.with_suffix(".pt"))
                np.save(f"{key}_val.npy", rr)


def evaluate(args: argparse.Namespace) -> None:
    x, ids = panel("test", False, args.width)
    for seed in args.seeds:
        for epoch in args.epochs:
            key = OUT / f"{args.variant}_{seed}_{epoch}"
            state, mean, scale = torch.load(key.with_suffix(".pt"), weights_only=True)
            net = network(args.width).cuda()
            net.load_state_dict(state)
            rr = official_metric(predict(net, mean, scale, x), ids)
            print(key.name, "test", rr.mean(), "hit1", (rr == 1).mean())
            np.save(f"{key}_test.npy", rr)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["basic", "full", "reply"], default="full")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--epochs", type=int, nargs="+", default=[20])
    p.add_argument("--test", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.width = WIDTH if args.variant == "reply" else 88
    if args.smoke and args.test:
        p.error("Smoke tests are for validation only")
    if args.smoke:
        args.seeds, args.epochs = [0], [1]
    args.start = time.monotonic()
    init_gpu()
    if args.test:
        evaluate(args)
    else:
        fit(args)
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))


if __name__ == "__main__":
    main()
