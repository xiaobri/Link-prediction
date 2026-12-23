"""Select the fixed weight and fit all 25 coefficients inside the training stream."""

import argparse
import json
import time

import numpy as np
import torch
from torch import Tensor

from round8.run import SEEDS
from round10.run import init_device
from round15 import correction, counts
from round15.experiment import arrays, batch, save_json
from round16.protocol import PUBLISHED
from round17 import OUT
from round17.train import checked_split

FIELDS = counts.ARMS["flow_counts"]


def fit(data: correction.Panel, history: Tensor) -> dict:
    if (history.shape != (*data.raw.shape, 3) or not torch.isfinite(history).all()
            or history.min() < 0):
        raise ValueError("Invalid historical counts")
    weight = correction.select_weight(data, False)
    offset = (correction.fixed_mixture(data, weight) + correction.EPS).log()
    _, features = counts.augment(data, history)
    model = correction.solve(features, offset, FIELDS)
    return dict(fixed=weight, flow_counts=model, ridge=correction.RIDGE, grid=correction.GRID)


def verify_inputs(split: dict, manifest: dict) -> None:
    for field in ("name", "version", "train_end", "fit_end", "cal_rows", "cal_negatives",
                  "cal_negative_seed", "stream_sha256", "cal_rows_sha256", "cal_ids_sha256"):
        if field not in split or split[field] != manifest.get(field):
            raise ValueError(f"Calibration panel mismatch: {field}")
    if not split["fit_last_time"] < split["cal_first_time"] <= split["train_last_time"]:
        raise ValueError("Calibration timestamps overlap training or escape the train split")


@torch.inference_mode()
def run(name: str, device: str = "cuda") -> None:
    root = OUT / name
    start = time.monotonic()
    split = checked_split(root)
    verify_inputs(split, json.loads((root / "cal_flow.json").read_text()))
    history = torch.from_numpy(np.load(root / "cal_counts.npy")).to(device)
    for seed in SEEDS:
        data = batch(arrays(root, "cal", seed), slice(None), device)
        if data.raw.shape != (split["cal_rows"], 101):
            raise ValueError("Wrong calibration list shape")
        result = fit(data, history)
        result.update(name=name, seed=seed, split=split)
        save_json(root / f"fit_{seed}.json", result)
        print(name, seed, result["fixed"], result["flow_counts"]["max_gradient"],
              round(time.monotonic()-start, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(PUBLISHED))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda":
        init_device()
    for graph in args.graphs:
        run(graph, args.device)
