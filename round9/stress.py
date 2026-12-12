"""Validation-only check: keep column sums and break within-candidate associations."""
import time

import numpy as np
import torch
from torch import Tensor

from round4.run import init_gpu
from round5.run import normalize
from round7.data import SIZES, folder as prior
from round7.report import interval
from round7.run import metrics
from round9.model import PathRanker
from round9.prepare import folder
from round9.run import SEEDS, panel


def rotate(records: Tensor) -> Tensor:
    """Move columns 6..15 together by one place among the occupied slots only."""
    valid = records[..., 0] != 0
    size = valid.sum(-1, keepdim=True)
    ix = torch.arange(records.shape[-2], device=records.device)
    order = torch.where(valid, torch.where(ix + 1 < size, ix + 1, 0), ix)
    changed = records.clone()
    changed[..., 6:] = records[..., 6:].gather(-2, order.unsqueeze(-1).expand_as(records[..., 6:]))
    return changed


@torch.inference_mode()
def measure(name: str) -> None:
    start = time.monotonic()
    models = []
    for seed in SEEDS:
        state, mean, scale = torch.load(folder() / f"paths_{seed}.pt", map_location="cuda",
                                        weights_only=True)
        net = PathRanker("paths").cuda()
        net.load_state_dict(state)
        models.append(net.eval())
    x, paths = panel(name, "val", False)
    root = prior(name)
    mult = np.load(root / "val_mult.npy")
    rr = np.empty((len(models), len(x)), np.float64)
    affected = np.empty(len(x), dtype=bool)
    block = 8192 if name == "review" else 32768
    for i in range(0, len(x), block):
        j = min(i + block, len(x))
        scores = torch.empty((len(models), j - i, x.shape[1]), device="cuda")
        affected[i:j] = (paths[i:j, :, 1, 0].numpy() > 0).any(1)
        for k in range(i, j, block // 4):
            end = min(k + block // 4, j)
            batch = normalize(x[k:end].cuda(), mean, scale)
            changed = rotate(paths[k:end].cuda())
            for m, model in enumerate(models):
                scores[m, k-i:end-i] = model(batch, changed)
        for m, z in enumerate(scores.cpu().numpy()):
            rr[m, i:j] = metrics(name, z, mult[i:j])
    original = np.stack([np.load(folder(name) / f"paths_{s}_val.npy") for s in SEEDS])
    rows = np.load(root / "val_rows.npy")
    times = np.load(root / "events.npy", mmap_mode="r")[rows, 2].astype(np.int64)
    blocks = ((times - times[0]) // 21600 if name == "coin"
              else (times - times[0] + 43200) // 86400)
    gain = (original - rr).mean(0)
    scores = np.average(rr, weights=mult, axis=1)
    print(name, "eligible events", int(mult[affected].sum()), "of", int(mult.sum()))
    print(name, "original", np.average(original.mean(0), weights=mult),
          "rotated", scores.mean(), "sd", scores.std(ddof=1),
          "difference", np.average(gain, weights=mult),
          "interval", interval(gain, blocks, mult), "seconds", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    init_gpu()
    for graph in SIZES:
        measure(graph)
