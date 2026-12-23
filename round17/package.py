"""Verify splits, checkpoints, PPR baselines and paired summaries before export."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from round8.run import SEEDS
from round15 import correction, counts
from round15.experiment import arrays, batch
from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED
from round16.rank import MODES
from round17 import METHODS, OUT, PREVIOUS
from round17.calibrate import FIELDS, verify_inputs
from round17.rank import parameters
from round17.report import GROUPS, METRICS, PAIRS
from round17.train import checked_split, checkpoint, metadata, restore

FILES = ("seeds.csv", "contrasts.csv", "corrections.csv", "splits.csv", "fits.csv", "audit.csv")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def check_calibration(root: Path, seed: int, fit: dict) -> None:
    """Recompute the optimum grid choice, objective and analytic gradient on CPU."""
    data = batch(arrays(root, "cal", seed), slice(None), "cpu")
    if data.raw.shape != (fit["split"]["cal_rows"], 101):
        raise ValueError("Wrong calibration sample size")
    weight = correction.select_weight(data, False)
    if fit["fixed"] != weight:
        raise ValueError("Fixed weight is not the calibration MRR optimum")
    model = fit["flow_counts"]
    history = torch.from_numpy(np.load(root / "cal_counts.npy"))
    _, x = counts.augment(data, history)
    w = x.new_tensor([model["coef"][field] for field in FIELDS])
    offset = (correction.fixed_mixture(data, weight) + correction.EPS).log()
    z = offset + x @ w
    loss = -z.log_softmax(1)[:, 0].mean() + .5 * correction.RIDGE * w.dot(w)
    probs = z.softmax(1)
    probs[:, 0] -= 1
    grad = x.flatten(0, 1).T @ probs.flatten() / len(x) + correction.RIDGE * w
    np.testing.assert_allclose([loss.item(), grad.abs().max().item()],
                               [model["loss"], model["max_gradient"]], rtol=0, atol=1e-9)


def check_order(root: Path, name: str, seed: int, panel: str) -> None:
    """Reject mixing a new model or fit with predictions from an earlier run."""
    weight = checkpoint(name, seed).stat().st_mtime_ns
    fit = (root / f"fit_{seed}.json").stat().st_mtime_ns
    scores = (root / f"{panel}_logits_{seed}.npy").stat().st_mtime_ns
    ranks = (root / f"{panel}_rank2.npy").stat().st_mtime_ns
    if not (weight <= min(scores, fit) and max(scores, fit) <= ranks):
        raise ValueError(f"Stale predictions for {name}, seed {seed}, panel {panel}")


def check_models() -> None:
    splits, fits, audits = [], [], []
    for g in PUBLISHED:
        root = OUT / g
        split = checked_split(root)
        verify_inputs(split, json.loads((root / "cal_flow.json").read_text()))
        splits.append(dict(graph=label(g), **split))
        for s in SEEDS:
            meta = metadata(g, s, split)
            restore(meta, device="cpu")
            fit = json.loads((root / f"fit_{s}.json").read_text())
            if (fit["name"], fit["seed"], fit["split"]) != (g, s, split):
                raise ValueError("Fit/checkpoint mismatch")
            parameters(fit)
            check_calibration(root, s, fit)
            for mode in MODES:
                check_order(root, g, s, mode)
            model = fit["flow_counts"]
            fits.append(dict(graph=label(g), seed=s, updates=meta["updates"], fixed=fit["fixed"],
                             loss=model["loss"], iterations=model["iterations"],
                             max_gradient=model["max_gradient"], ridge=fit["ridge"],
                             checkpoint_sha256=sha256(checkpoint(g, s).read_bytes()).hexdigest(),
                             **model["coef"]))
        panel = json.loads((PREVIOUS / g / "uniform.json").read_text())
        for mode in MODES:
            audit = json.loads((root / f"{mode}_audit.json").read_text())
            if (audit["graph"] != g or audit["panel"] != mode or tuple(audit["methods"]) != METHODS
                    or audit["ppr_lists"] != panel["queries"] or audit["pytorch_lists"] != 256
                    or audit["ranks_checked"] != 256 * len(METHODS) * len(SEEDS)):
                raise ValueError("Incomplete independent rank checks")
            audits.append(dict(graph=label(g), panel=mode, events=panel["events"],
                               ppr_lists=audit["ppr_lists"], pytorch_ranks=audit["ranks_checked"],
                               history_sha256=panel["history"], rows_sha256=panel["rows"],
                               candidates_sha256=panel["original" if mode == "original" else "ids"],
                               rank2_sha256=sha256((root / f"{mode}_rank2.npy").read_bytes()).hexdigest()))
    for key, table in (("splits", splits), ("fits", fits), ("audit", audits)):
        write_csv(OUT / f"{key}.csv", table)


def validate() -> None:
    scores, pairs, flips = [read_csv(OUT / path) for path in FILES[:3]]
    groups = (len(PUBLISHED) + 2) * len(MODES) * len(GROUPS)
    if (len(scores) != groups * len(METRICS) * len(METHODS)
            or len(pairs) != groups * len(METRICS) * len(PAIRS)
            or len(flips) != groups * (len(METHODS)-1) * (len(SEEDS)+1)):
        raise ValueError("Incomplete exports")
    keys = ("graph", "panel", "group", "metric", "method")
    index = {tuple(row[k] for k in keys): row for row in scores}
    if len(index) != len(scores):
        raise ValueError("Duplicate result rows")
    for row in scores:
        if not int(row["events"]):
            if row["mean"] or row["sd"]:
                raise ValueError("Defined result for an empty cell")
            continue
        values = np.array([float(row[f"seed_{s}"]) for s in SEEDS])
        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError("Invalid mean metric")
        np.testing.assert_allclose([float(row["mean"]), float(row["sd"])],
                                   [values.mean(), values.std(ddof=1)], atol=1e-12, rtol=0)
    for row in read_csv(PREVIOUS / "full.csv"):
        if row["graph"] in ("all14", *map(label, PUBLISHED)):
            score = index[row["graph"], row["panel"], "all", "mrr", "ppr"]
            if int(score["events"]) != int(row["events"]):
                raise ValueError("Changed test denominator")
            np.testing.assert_allclose(float(score["mean"]), float(row["ppr"]), atol=1e-10, rtol=0)
    for row in pairs:
        if not int(row["events"]):
            continue
        key = tuple(row[k] for k in keys[:-1])
        a, b = row["comparison"].split("-")
        diff = float(index[key + (a,)]["mean"]) - float(index[key + (b,)]["mean"])
        if not (abs(float(row["delta"]) - diff) < 1e-12
                and -1 <= float(row["low"]) <= float(row["high"]) <= 1):
            raise ValueError("Invalid contrast or confidence interval")
    for row in flips:
        n = int(row["events"])
        fields = ("improved", "same", "worsened")
        if (int(row["ppr_wrong"]) + int(row["ppr_correct"]) != n
                or abs(sum(float(row[k]) for k in fields) - n) > 1e-6):
            raise ValueError("Inconsistent transition denominator")
        if n and int(row["graphs"]) == 1:
            key = row["graph"], row["panel"], row["group"], "hits1", row["method"]
            field = "mean" if row["seed"] == "mean" else "seed_" + row["seed"]
            hits = n * float(index[key][field])
            if abs(hits - int(row["ppr_correct"]) - float(row["net"])) > 1e-6:
                raise ValueError("Hit change does not equal corrections minus breakages")


def package() -> None:
    validate()
    check_models()
    files = {name: (OUT / name).read_bytes() for name in FILES}
    files["README.md"] = Path(__file__).with_name("README.md").read_bytes()
    hashes = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in files.items())
    archive = OUT / "round17-results.zip"
    tmp = archive.with_suffix(".tmp.zip")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr("SHA256SUMS", hashes)
    with ZipFile(tmp) as z:
        if z.testzip() is not None or any(z.read(k) != value for k, value in files.items()):
            raise ValueError("Corrupt result bundle")
    tmp.replace(archive)
    print("Verified", archive, sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
