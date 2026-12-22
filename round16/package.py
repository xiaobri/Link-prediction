"""Cross-check the exports and package only aggregate results and input hashes."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from round16.effects import GROUPS, STEPS, write_csv
from round16.ppr import label
from round16.protocol import OUT, PUBLISHED, SEED
from round16.rank import KEYS, MODES
from round16.report import PAIRS
from round16.visualize import read, render

TABLES = {
    "ppr-comparison": len(PUBLISHED),
    "ppr-effects": (len(PUBLISHED) + len(GROUPS)) * len(STEPS),
    "full": (len(PUBLISHED) + len(GROUPS)) * len(MODES),
    "candidates": len(PUBLISHED) * len(MODES),
    "seeds": len(PUBLISHED) * len(MODES) * len(KEYS),
    "contrasts": (len(PUBLISHED) + len(GROUPS)) * len(MODES) * len(PAIRS),
}


def validate(root: Path) -> None:
    data = {key: read(root / f"{key}.csv") for key in TABLES}
    if any(len(data[k]) != n for k, n in TABLES.items()):
        raise ValueError("A result table has missing or extra rows")
    ppr = {d["graph"]: d for d in data["ppr-comparison"]}
    scores = {(d["graph"], d["panel"]): d for d in data["full"]}
    audit = {(d["graph"], d["panel"]): d for d in data["candidates"]}
    seeds = {(d["graph"], d["panel"], d["method"]): d for d in data["seeds"]}
    for panel in MODES:
        for g in PUBLISHED:
            graph = label(g)
            stats, checks = scores[graph, panel], audit[graph, panel]
            if not (stats["events"] == ppr[graph]["events"] == checks["events"]):
                raise ValueError(f"Different event sets on {graph}")
            if panel == "uniform" and (
                int(checks["negatives"]) != 100
                or int(checks["positions"]) != int(checks["events"]) * 100
                or any(
                    int(checks[k])
                    for k in (
                        "repeated_positions",
                        "simultaneous_positions",
                        "no_prior_destination_positions",
                    )
                )
            ):
                raise ValueError(f"Invalid uniform list audit on {graph}")
            np.testing.assert_allclose(
                float(stats["ppr"]), float(ppr[graph][panel + "_strict"]), rtol=0, atol=1e-10
            )
            for method in KEYS:
                row = seeds[graph, panel, method]
                values = np.array([float(row[f"seed_{i}"]) for i in range(5)])
                if not np.all((values > 0) & (values <= 1)):
                    raise ValueError("Invalid MRR")
                np.testing.assert_allclose(values.mean(), float(stats[method]), rtol=0, atol=1e-12)
        for group, names in GROUPS.items():
            subset = [scores[label(g), panel] for g in names]
            macro = scores[group, panel]
            if sum(int(d["events"]) for d in subset) != int(macro["events"]):
                raise ValueError("Wrong pooled event count")
            by_graph = np.array([[float(d[k]) for k in KEYS] for d in subset])
            np.testing.assert_allclose(
                by_graph.mean(0), [float(macro[k]) for k in KEYS], rtol=0, atol=1e-12
            )
    for d in data["contrasts"]:
        a, b = d["comparison"].split("-")
        result = scores[d["graph"], d["panel"]]
        np.testing.assert_allclose(
            float(d["delta"]), float(result[a]) - float(result[b]), rtol=0, atol=1e-12
        )


def package(root: Path) -> None:
    validate(root)
    hashes = []
    for graph in PUBLISHED:
        raw = json.loads((root / graph / "uniform.json").read_text())
        if raw["seed"] != SEED or raw["name"] != graph:
            raise ValueError("Inconsistent uniform candidate metadata")
        hashes.append(
            dict(
                graph=label(graph),
                seed=SEED,
                events=raw["events"],
                lists=raw["queries"],
                history_sha256=raw["history"],
                rows_sha256=raw["rows"],
                original_sha256=raw["original"],
                uniform_sha256=raw["ids"],
            )
        )
    write_csv(root / "fingerprints.csv", hashes)
    (root / "comparison.html").write_text(render(root))
    files = [f"{k}.csv" for k in TABLES] + ["fingerprints.csv", "comparison.html"]
    manifest = "".join(
        f"{hashlib.sha256((root / f).read_bytes()).hexdigest()}  {f}\n" for f in files
    )
    tmp = root / "round16-results.tmp.zip"
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(root / f, f)
        archive.writestr("SHA256SUMS", manifest)
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Failed ZIP verification")
    tmp.replace(root / "round16-results.zip")
    print("Verified", len(PUBLISHED), "graphs,", len(KEYS), "methods,", len(MODES), "panels")


if __name__ == "__main__":
    package(OUT)
