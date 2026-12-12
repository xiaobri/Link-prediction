"""Fit all predeclared neural rankers on the same training events."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor

from round4.calibrate import adjust, fit_gate
from round4.config import ROOT, NAMES, EXTERNAL, BASE, ORDERED, TEST, SEEDS
from round4.model import backbone, densities, infer_mixture, predict, proposal_offset, train

# The key maps to indices and whether to correct the training sampler.
VARIANTS = {
    "pooled": (BASE, False),
    "adaptive": (BASE, True),
    "history": (ORDERED, False),
    "memory": (BASE + list(range(36, 47)), True),
    "ordered": (ORDERED, True),
    "id": (ORDERED + list(range(24, 29)), True),
    "text": (ORDERED + list(range(24, 29)) + [30, 33], True),
}


def init_gpu() -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU using gpu.sh")
    free, total = torch.cuda.mem_get_info()
    cap = min(9 * 1024**3, int(.7 * free))
    if cap < 2 * 1024**3:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), "cap GiB", round(cap / 2**30, 2))


def load(folder: Path, panel: str) -> tuple:
    x = torch.from_numpy(np.load(folder / f"{panel}.npy")).cuda()
    if panel == "catalog":
        return x, None
    support = torch.from_numpy(np.load(folder / f"{panel}_support.npy")).float().cuda()
    return x, support


def ranking(scores: np.ndarray) -> dict:
    """Expected rank metrics under uniform tie breaking."""
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    greater = (scores > scores[:, :1]).sum(1)
    equal = (scores == scores[:, :1]).sum(1)
    harmonic = np.r_[0., np.cumsum(1 / np.arange(1, scores.shape[1] + 1))]
    rr = (harmonic[greater + equal] - harmonic[greater]) / equal
    return {"mrr": rr, **{f"hits{k}": np.clip((k - greater) / equal, 0., 1.) for k in (1, 3, 10)}}


@torch.no_grad()
def logits(net: tuple, key: str, x: Tensor, m: Tensor | None) -> Tensor:
    cols, corrected = VARIANTS[key]
    z = predict(net, x[..., cols])
    if m is not None and corrected:
        _, offset = infer_mixture(densities(x), z, m)
        z = z - offset
    return z


def fit(folder: Path, seed: int, train_data: tuple, calibration: tuple) -> dict:
    x, m = train_data
    val, vm = calibration
    with np.load(folder / "train.npz") as info:
        weights = torch.from_numpy(info["weights"]).to(x.device)
    offset = proposal_offset(densities(x), weights, m)
    models = {}
    for key, (cols, corrected) in VARIANTS.items():
        if folder.name in EXTERNAL and key in ("id", "text"):
            continue
        net = train(x[..., cols], seed, offset if corrected else None)
        gate = fit_gate(logits(net, key, val, vm), val, vm)
        models[key] = net, gate
    return models


def save(file: Path, models: dict) -> None:
    state = {k: (net.state_dict(), mean, std, gate)
             for k, ((net, mean, std), gate) in models.items()}
    torch.save(state, file)


def restore(file: Path) -> dict:
    state = torch.load(file, map_location="cuda", weights_only=True)
    models = {}
    for key, (weights, mean, std, gate) in state.items():
        net = backbone(len(mean)).cuda()
        net.load_state_dict(weights)
        models[key] = (net.eval(), mean, std), gate
    return models


@torch.no_grad()
def predict_all(models: dict, x: Tensor, m: Tensor | None) -> dict:
    out = {}
    for key, (net, gate) in models.items():
        z = logits(net, key, x, m)
        out[key] = z
        if m is not None:
            out[key + "_gate"] = adjust(z, x, m, gate)
    return out


@torch.no_grad()
def evaluate(models: dict, data: tuple, folder: Path, panel: str) -> tuple:
    x, m = data
    # Randomize the columns, then restore the original order only for metrics.
    gen = torch.Generator(device=x.device).manual_seed(725)
    chunks = {}
    step = max(1, 65536 // x.size(1))
    for i in range(0, len(x), step):
        batch = x[i:i+step]
        order = torch.rand(batch.shape[:2], device=x.device, generator=gen).argsort(1)
        inverse = order.argsort(1)
        batch = batch.gather(1, order[..., None].expand_as(batch))
        scores = predict_all(models, batch, None if m is None else m[i:i+step])
        for key, z in scores.items():
            chunks.setdefault(key, []).append(z.gather(1, inverse).cpu().numpy())
    if m is None:
        with np.load(folder / f"{panel}.npz") as info:
            pad = info["v"] == 0
    results, rr = {}, {}
    for key, sections in chunks.items():
        values = np.concatenate(sections)
        if m is None:
            values[pad] = -1.e20
        stats = ranking(values)
        results[key] = {k: float(v.mean()) for k, v in stats.items()}
        rr[panel + "_" + key] = stats["mrr"].astype(np.float32)
    return results, rr


def run(name: str, smoke: bool, verify: bool) -> None:
    folder = ROOT / name
    if not (folder / "replay.json").exists():
        raise RuntimeError(f"Prepare {name} first")
    dest = folder / ("smoke" if smoke else "scores")
    dest.mkdir(exist_ok=True)
    panels = TEST + (("catalog",) if name in EXTERNAL else ())
    data = {p: load(folder, p) for p in panels}
    if not verify:
        train_data = load(folder, "train")
        folds = [load(folder, p) for p in ("cal_hidden", "cal_neighbors")]
        calibration = tuple(torch.cat(v) for v in zip(*folds))
        del folds
    for seed in ([0] if smoke else SEEDS):
        start = time.monotonic()
        path = dest / f"{seed}.json"
        file = dest / f"{seed}.pt"
        rank_file = dest / f"{seed}.npz"
        if verify:
            models = restore(file)
        else:
            if path.exists():
                continue
            models = fit(folder, seed, train_data, calibration)
            save(file, models)
        results, rr = {}, {}
        for panel in panels:
            results[panel], values = evaluate(models, data[panel], folder, panel)
            rr.update(values)
        if verify:
            assert results == json.loads(path.read_text())["results"]
            with np.load(rank_file) as saved:
                assert set(saved) == set(rr)
                for key, v in rr.items():
                    np.testing.assert_array_equal(v, saved[key])
            print(name, seed, "verified")
        else:
            np.savez_compressed(rank_file, **rr)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(seed=seed, results=results), indent=2))
            temp.replace(path)
            print(name, seed, "complete", round(time.monotonic() - start, 1), "s",
                  round(torch.cuda.max_memory_allocated()/2**30, 2), "GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=NAMES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    init_gpu()
    for dataset in args.names:
        run(dataset, args.smoke, args.verify)
        torch.cuda.empty_cache()
