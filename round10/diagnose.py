"""Turn off the learned priorities without refitting, on validation only."""
import numpy as np
import torch
from torch import Tensor

from round5.run import normalize
from round7.data import SIZES
from round7.report import interval
from round7.run import metrics
from round10.model import EvidenceRanker, priorities
from round10.report import calendar
from round10.run import SEEDS, init_device, load, panel


def compare(net: EvidenceRanker, batch: Tensor, records: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    z = records.float() * net.units
    encoded = net.encoder(z)
    weights = priorities(encoded, records[..., 0] != 0)
    mixed, total = net.mix(batch), z.sum(dim=-2)
    learned = total + (weights.unsqueeze(-1) * encoded).sum(dim=-2)
    uniform = total + encoded.sum(dim=-2)
    a = net.scorer(torch.cat((mixed, learned), dim=-1)).squeeze(-1)
    b = net.scorer(torch.cat((mixed, uniform), dim=-1)).squeeze(-1)
    # Slot zero is the most recent supported record. Ties go to earlier slots.
    return a, b, weights[:, 0].argmax(dim=-1)


@torch.inference_mode()
def measure(name: str) -> None:
    x, records = panel(name, "val", False)
    blocks, mult = calendar(name, "val")
    sample = slice(None, None, 8)
    x, records, blocks, mult = x[sample], records[sample], blocks[sample], mult[sample]
    models = [load(None, "rerank", s, False) for s in SEEDS["joint"]]
    rr = np.empty((len(models), 2, len(mult)))
    winners = np.empty((len(models), len(mult)), dtype=np.uint8)
    positive = np.empty(len(mult), dtype=np.uint8)
    maximum = np.empty_like(positive)
    step = 1024 if name == "review" else 4096
    for i in range(0, len(x), step):
        sl = slice(i, i+step)
        data, paths = x[sl].contiguous().cuda(), records[sl].contiguous().cuda()
        counts = (paths[..., 0] != 0).sum(-1)
        positive[sl] = counts[:, 0].cpu().numpy()
        maximum[sl] = counts.amax(-1).cpu().numpy()
        for j, (net, mean, scale) in enumerate(models):
            a, b, top = compare(net, normalize(data, mean, scale), paths)
            winners[j, sl] = top.cpu().numpy()
            rr[j, 0, sl] = metrics(name, a.cpu().numpy(), mult[sl].astype(np.int64))
            rr[j, 1, sl] = metrics(name, b.cpu().numpy(), mult[sl].astype(np.int64))
    delta = (rr[:, 0] - rr[:, 1]).mean(0)
    np.testing.assert_array_equal(rr[:, 0, maximum < 2], rr[:, 1, maximum < 2])
    for label, mask in (("all", maximum >= 0), ("max0-1", maximum <= 1),
                        ("max2-4", (maximum >= 2) & (maximum <= 4)), ("max5-8", maximum > 4)):
        if not mask.any():
            continue
        weights = mult[mask]
        values = np.average(rr.mean(0)[:, mask], axis=1, weights=weights)
        print(name, label, "events", int(weights.sum()), "learned/uniform", values,
              "difference", values[0]-values[1], "interval",
              interval(delta[mask], blocks[mask], weights))
    for minimum, cutoff in ((2, 1), (5, 4)):
        eligible = positive >= minimum
        if eligible.any():
            fraction = np.average((winners[:, eligible] >= cutoff).mean(0), weights=mult[eligible])
            print(name, "positive support >=", minimum, "events", int(mult[eligible].sum()),
                  "top slot >", cutoff, f"{fraction:.6%}")


if __name__ == "__main__":
    init_device()
    for dataset in SIZES:
        measure(dataset)
