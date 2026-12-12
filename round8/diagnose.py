"""Validation-only intervention on a trained adaptive gate. Does within-graph variation help?"""
import time

import numpy as np
import torch
from torch import Tensor

from round4.run import init_gpu
from round5.run import normalize
from round7.data import SIZES, folder as prior
from round7.report import interval
from round7.run import metrics
from round8.model import SharedRanker
from round8.prepare import folder
from round8.run import SEEDS


class FrozenKernel(SharedRanker):
    """Preserve the source features and all trained parameters of the final scorer."""

    def __init__(self) -> None:
        super().__init__("adaptive")
        self.fixed = None

    def kernels(self, context: Tensor) -> Tensor:
        if self.fixed is None:
            return super().kernels(context)
        return self.fixed.expand(len(context), -1, -1, -1)

    def freeze(self, context: Tensor) -> None:
        if self.fixed is not None:
            raise RuntimeError("Already frozen")
        total = context.new_zeros((2, 8, 8), dtype=torch.float64)
        for block in context.split(8192):
            total += self.kernels(block).sum(0, dtype=torch.float64)
        self.fixed = (total / len(context)).to(context.dtype).unsqueeze(0)


@torch.inference_mode()
def diagnose(name: str) -> None:
    start = time.monotonic()
    path = folder(name)
    tr = np.load(path / "train_x.npy", mmap_mode="c")
    ctx = torch.from_numpy(tr[:, 0, 112:].copy()).cuda()
    x = torch.from_numpy(np.load(path / "val_x.npy", mmap_mode="c"))
    mult = np.load(prior(name) / "val_mult.npy")
    models = []
    for seed in SEEDS:
        state, mean, scale = torch.load(folder() / f"adaptive_{seed}.pt", map_location="cuda",
                                        weights_only=True)
        model = FrozenKernel().cuda()
        model.load_state_dict(state)
        model.eval()
        model.freeze(normalize(ctx, mean[112:], scale[112:]))
        models.append(model)

    changed = np.empty((len(models), len(x)), np.float64)
    block = 8192 if name == "review" else 32768
    for i in range(0, len(x), block):
        j = min(i + block, len(x))
        scores = torch.empty((len(models), j - i, x.shape[1]), device="cuda")
        for k in range(i, j, block // 4):
            end = min(k + block // 4, j)
            batch = normalize(x[k:end].cuda(), mean, scale)
            for m, model in enumerate(models):
                scores[m, k-i:end-i] = model(batch)
        for m, z in enumerate(scores.cpu().numpy()):
            changed[m, i:j] = metrics(name, z, mult[i:j])
    old = np.stack([np.load(path / f"adaptive_{s}_val.npy") for s in SEEDS])
    rows = np.load(prior(name) / "val_rows.npy")
    t = np.load(prior(name) / "events.npy", mmap_mode="r")[rows, 2].astype(np.int64)
    blocks = (t - t[0]) // 21600 if name == "coin" else (t - t[0] + 43200) // 86400
    delta = (old - changed).mean(0)
    values = np.average(changed, weights=mult, axis=1)
    print(name, "val frozen", values, "mean", values.mean(), "sd", values.std(ddof=1))
    print(name, "adaptive-frozen", np.average(delta, weights=mult),
          "interval", interval(delta, blocks, mult), "seconds", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    init_gpu()
    for graph in SIZES:
        diagnose(graph)
