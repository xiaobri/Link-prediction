"""Train independent pointwise scorers with a listwise loss, then evaluate fixed weights."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from round4.run import init_gpu
from round5.run import network, normalize
from round7.data import SIZES, folder

SEEDS = range(5)
VARIANTS = ("base", "temporal")
EPOCHS = 12


def metrics(name: str, scores: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """Check compressed triple ranks against the official evaluator on expanded rows."""
    from tgb.linkproppred.evaluate import Evaluator
    if not np.isfinite(scores).all() or len(scores) != len(mult) or np.any(mult < 1):
        raise ValueError("Invalid scores or multiplicity")
    pred = np.repeat(scores, mult, axis=0)
    result = Evaluator(name="tgbl-"+name).eval({"y_pred_pos": pred[:, 0], "y_pred_neg": pred[:, 1:],
                                               "eval_metric": ["mrr"]})
    rr = 1 / (1 + (scores[:, 1:] > scores[:, :1]).sum(1)
              + .5*(scores[:, 1:] == scores[:, :1]).sum(1))
    if abs(result["mrr"] - np.average(rr, weights=mult)) > 1e-6:
        raise AssertionError("TGB evaluator disagreement")
    return rr


def fit(root: Path, variants: list[str], smoke: bool) -> None:
    start = time.monotonic()
    raw = np.load(root / "train_x.npy", mmap_mode="c")
    x = torch.from_numpy(raw[:2048 if smoke else None]).cuda()
    std, mean = torch.std_mean(torch.cat([x[:, 0], x[:, 1], x[:, -1]]).float(), dim=0)
    for variant in variants:
        scale = std.clamp_min(.04).reciprocal()
        if variant == "base":
            scale[32:] = 0
        elif variant == "decay":
            scale[48:] = 0
        for seed in ([0] if smoke else SEEDS):
            torch.manual_seed(seed)
            net = network(64).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=.003, fused=True)
            batch = 512 if root.name == "review" else 1024
            for epoch in range(1 if smoke else EPOCHS):
                if epoch == EPOCHS - 3:
                    opt.param_groups[0]["lr"] = .0006
                for idx in torch.randperm(len(x), device="cuda").split(batch):
                    z = net(normalize(x.index_select(0, idx), mean, scale)).squeeze(-1)
                    loss = (torch.logsumexp(z, 1)-z[:, 0]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            if not torch.isfinite(loss):
                raise ValueError("Invalid training objective")
            print(root.name, variant, seed, "elapsed", round(time.monotonic()-start, 1))
            key = "smoke" if smoke else variant
            torch.save((net.state_dict(), mean, scale), root / f"{key}_{seed}.pt")


@torch.inference_mode()
def evaluate(root: Path, split: str, variants: list[str], smoke: bool) -> None:
    start = time.monotonic()
    raw = np.load(root / f"{split}_x.npy", mmap_mode="c")
    x = torch.from_numpy(raw[:2048 if smoke else None])
    mult = np.load(root / f"{split}_mult.npy")[:len(x)]
    models = []
    for v in variants:
        for seed in ([0] if smoke else SEEDS):
            key = "smoke" if smoke else v
            state, mean, scale = torch.load(root / f"{key}_{seed}.pt", map_location="cuda",
                                            weights_only=True)
            net = network(64).cuda()
            net.load_state_dict(state)
            models.append((v, seed, net.eval(), mean, scale))
    rr = np.empty((len(models),len(x)), np.float64)
    block = 8192 if root.name == "review" else 32768
    for i in range(0, len(x), block):
        j = min(i+block, len(x))
        scores = torch.empty((len(models), j-i, x.shape[1]), device="cuda")
        for k in range(i, j, block//4):
            l = min(k+block//4, j)
            batch = x[k:l].cuda()
            for m, (_, _, net, mean, scale) in enumerate(models):
                scores[m, k-i:l-i] = net(normalize(batch, mean, scale)).squeeze(-1)
        for m, z in enumerate(scores.cpu().numpy()):
            rr[m, i:j] = metrics(root.name, z, mult[i:j])
        if (i//block)%24 == 0:
            print(root.name, split, j, "of",len(x), "seconds",round(time.monotonic()-start, 1))
    for (v, seed, *_), r in zip(models, rr):
        print(root.name, split, v, seed, f"{np.average(r,weights=mult):.8f}")
        if not smoke:
            np.save(root / f"{v}_{seed}_{split}.npy", r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=SIZES)
    p.add_argument("action", choices=["smoke", "train", "val", "test", "diagnose"])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    a = p.parse_args()
    init_gpu()
    path = folder(a.name)
    if a.action == "smoke":
        fit(path, ["temporal"], True)
        evaluate(path, "val", ["temporal"], True)
    elif a.action == "diagnose":
        # Additional validation-only ablation. Never considered for the test panel.
        fit(path, ["decay"], False)
        evaluate(path, "val", ["decay"], False)
        mult = np.load(path / "val_mult.npy")
        scores = np.array([np.average(np.load(path / f"decay_{s}_val.npy"), weights=mult)
                           for s in SEEDS])
        print(a.name, "decay", scores.mean(), scores.std(ddof=1))
    elif a.action == "train":
        fit(path, a.variants, False)
    else:
        evaluate(path, a.action, a.variants, False)
    print("peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
