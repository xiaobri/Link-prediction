"""Export point estimates, seed values and paired intervals with explicit panels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from round13.train import GRAPHS, OUT, SEQ

FIELDS = ("graph", "panel", "subset", "events", "queries", "blocks", "measure",
          "method", "mean", "sd", "seed0", "seed1", "seed2", "seed3", "seed4",
          "wins", "low", "high")


def rows(name: str, panel: str, data: dict) -> list[dict]:
    results = []
    for subset, numbers in data.items():
        common = dict(graph=name, panel=panel, subset=subset, events=numbers["events"],
                      queries=numbers["queries"], blocks=numbers["blocks"])
        for method, record in numbers["mrr"].items():
            values = np.array(record["seeds"])
            if values.shape != (5,) or not ((values > 0) & (values <= 1)).all():
                raise ValueError("Invalid MRR values")
            np.testing.assert_allclose((values.mean(), values.std(ddof=1)),
                                       (record["mean"], record["sd"]), rtol=0, atol=1e-12)
            seeds = {f"seed{i}": v for i, v in enumerate(values)} if method != "ppr" else {}
            results.append(dict(**common, measure="mrr", method=method, mean=record["mean"],
                                sd=record["sd"] if seeds else "", **seeds))
        for contrast, record in numbers["contrasts"].items():
            left, right = contrast.split("-")
            diff = numbers["mrr"][left]["mean"] - numbers["mrr"][right]["mean"]
            np.testing.assert_allclose(diff, record["mean"], rtol=0, atol=1e-12)
            low, high = record["interval"]
            results.append(dict(**common, measure="delta", method=contrast, mean=record["mean"],
                                wins=record["wins"], low=low, high=high))
    return results


def collect(root: Path, name: str) -> list[dict]:
    def read(panel: str) -> dict:
        return json.loads((root / name / f"{panel}.json").read_text())

    single = read("single")
    if name not in SEQ:
        return sum((rows(name, panel, read(panel)) for panel in ("single", "transfer", "online")), [])
    counts = json.loads((root / "count" / name / "summary.json").read_text())
    n = single["all"]["events"]
    if counts["graph"] != name or counts["test_rows"] != n:
        raise ValueError("Mismatched count panel")
    single["all"]["mrr"]["count"] = dict(mean=counts["mean_mrr"], sd=counts["sd_mrr"],
                                         seeds=counts["test_mrr"])
    output = rows(name, "single", single)
    panels = ["external"] if name in SEQ[:3] else ["sample"]
    if "external" not in panels and (root / name / "external.json").exists():
        panels.append("external")
    for panel in panels:
        data = read(panel)
        if data["all"]["events"] != (4096 if panel == "sample" else n):
            raise ValueError("Mismatched diffusion panel")
        if panel == "external":
            for key in ("base", "fixed", "rerank", "sum8", "count"):
                np.testing.assert_allclose(data["all"]["mrr"][key]["seeds"],
                                           single["all"]["mrr"][key]["seeds"], rtol=0, atol=1e-12)
        output.extend(rows(name, panel, data))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "summary.csv")
    args = parser.parse_args()
    entries = [item for graph in GRAPHS for item in collect(OUT, graph)]
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(entries)
    print(args.output, len(entries), "rows")
