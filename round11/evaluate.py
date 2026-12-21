"""Score final checkpoints on all official candidates, one model at a time per batch."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from round5.run import normalize
from round7.data import folder as queries
from round7.run import metrics
from round8.run import SEEDS
from round10.run import init_device
from round11.train import ARMS, NEW, OUT, WIDTHS, load, metadata, methods_for, panel, score


def reciprocal(scores: np.ndarray, name: str, mult: np.ndarray) -> np.ndarray:
    if name not in NEW:
        return metrics(name, scores, mult)
    return sequence_reciprocal(scores, mult)


def sequence_reciprocal(scores: np.ndarray, mult: np.ndarray) -> np.ndarray:
    from tgb_seq.LinkPred.evaluator import Evaluator

    if (scores.shape != (len(mult), 101) or not np.isfinite(scores).all()
            or not np.all(mult == 1)):
        raise ValueError("TGB-Seq expects one full list per event")
    pos, neg = scores[:, :1], scores[:, 1:]
    rr = 1 / (1 + (neg > pos).sum(1) + .5 * (neg == pos).sum(1))
    official = Evaluator().eval(pos[:, 0], neg)
    np.testing.assert_array_equal(rr.astype(np.float32), official)
    return rr


def seen_first(scores: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Diagnostic only. Stable partition by past contact, keeping within-group midranks."""
    pos, neg = scores[:, :1], scores[:, 1:]
    same = seen[:, 1:] == seen[:, :1]
    higher = (seen[:, 1:] & ~seen[:, :1]) | (same & (neg > pos))
    return 1 / (1 + higher.sum(1) + .5 * (same & (neg == pos)).sum(1))


def save(path: Path, rr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, rr)
    tmp.replace(path)


@torch.inference_mode()
def evaluate(protocol: str, name: str, smoke: bool, extra: bool = False) -> None:
    start = time.monotonic()
    models = []
    seeds = range(1) if smoke else SEEDS
    for method in methods_for(protocol, name, extra):
        for seed in seeds:
            net, mu, sc = load(metadata(protocol, name, method, seed, smoke), "cuda")
            if models:
                torch.testing.assert_close(mu, mean, rtol=0, atol=0)
                torch.testing.assert_close(sc, scale, rtol=0, atol=0)
            else:
                mean, scale = mu, sc
            models.append((method, seed, net))
    split = "train" if smoke else "test"
    x, p = panel(name, split, protocol, smoke, extra)
    mult = np.ones(len(x), np.int32) if smoke else np.load(queries(name) / "test_mult.npy")
    if mult.shape != (len(x),):
        raise ValueError("Test panel length mismatch")
    rr = np.empty((len(models), len(x)), np.float64)
    partition = protocol == "transfer" and not extra
    diagnostic = np.empty((len(seeds), len(x)), np.float64) if partition else None
    block = 8192 if WIDTHS[name] == 100 else 32768
    for i in range(0, len(x), block):
        j = min(i+block, len(x))
        z = torch.empty((len(models), j-i, x.shape[1]), device="cuda")
        for k in range(i, j, block//4):
            end = min(k+block//4, j)
            batch, hints = normalize(x[k:end].cuda(), mean, scale), p[k:end].cuda()
            for m, (method, _, net) in enumerate(models):
                z[m, k-i:end-i] = score(net, method, batch, hints)
        if diagnostic is not None:
            seen = x[i:j, :, 21].numpy().astype(bool)
        for m, scores in enumerate(z.cpu().numpy()):
            rr[m, i:j] = reciprocal(scores, name, mult[i:j])
            method, seed, _ = models[m]
            if diagnostic is not None and method == "rerank":
                diagnostic[seed, i:j] = seen_first(scores, seen)
        if (i//block) % 32 == 0:
            print(protocol, name, j, "of", len(x), "seconds", round(time.monotonic()-start, 1))

    for (method, seed, _), ranks in zip(models, rr, strict=True):
        key = f"{protocol}_{method}_{seed}_test"
        print(name, "smoke train" if smoke else key, method, f"{np.average(ranks, weights=mult):.9f}")
        if not smoke:
            save(OUT / name / f"{key}.npy", ranks)
    if diagnostic is not None and not smoke:
        for seed, ranks in enumerate(diagnostic):
            save(OUT / name / f"seen_first_{seed}_test.npy", ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=ARMS)
    parser.add_argument("targets", nargs="+", choices=WIDTHS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extra", action="store_true", help="Check only round 12 additions")
    args = parser.parse_args()
    init_device()
    for graph in args.targets:
        evaluate(args.protocol, graph, args.smoke, args.extra)
        torch.cuda.empty_cache()
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
