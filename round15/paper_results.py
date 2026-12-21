"""Export the Time-decay PPR comparison separately from learned extensions."""
import csv
import json
from pathlib import Path

from round15.flow import GRAPHS, OUT
from round15.extension import NAMES, SMALL, TGB

# Fei et al., arXiv:2610.38385, page 6, Tables 1 and 2, MRR x 100.
PUBLISHED = {
    "GoogleLocal": 65.89, "Yelp": 72.28, "Taobao": 71.81, "YouTube": 70.56,
    "Flickr": 71.93, "WikiLink": 86.16, "review": 37.03, "Wikipedia": 89.17,
    "Reddit": 89.61, "LastFM": 46.66, "UCI": 78.80, "Flights": 86.15,
    "coin": 81.29, "flight": 89.45,
}
BATCH = {"GoogleLocal": 256, "Taobao": 2048, "Yelp": 2048, "coin": 2048}


def comparison(root: Path) -> list[dict]:
    rows = []
    for key, names in (("main", GRAPHS), ("extension", NAMES)):
        graphs = json.loads((root / f"{key}.json").read_text())["graphs"]
        if set(graphs) != set(names):
            raise ValueError(f"Unexpected graph set in {key}")
        for graph in names:
            info = graphs[graph]
            strict = info["values"]["ppr"]["mean"]
            if not 0 <= strict <= 1:
                raise ValueError("Invalid MRR")
            batch = ""
            if graph == "GoogleLocal":
                source = root.parent / "round13/ppr/GoogleLocal/batch256_test.json"
                meta = json.loads(source.read_text())
                if (meta["name"] != graph or meta["panel"] != "batch256_test"
                        or meta["queries"] != info["events"] or not 0 <= meta["mrr"] <= 1):
                    raise ValueError("Mismatched GoogleLocal diagnostic")
                batch = f'{meta["mrr"]:.9f}'
            rows.append(dict(
                graph="tgbl-" + graph if graph in TGB else graph,
                test_queries=info["events"],
                scope="full" if key == "main" else "sample",
                candidates="local_CRAFT" if graph in SMALL else "released",
                paper_mrr=f"{PUBLISHED[graph] / 100:.4f}",
                paper_refresh_events=BATCH.get(graph, "timestamp"),
                local_strict_mrr=f"{strict:.9f}",
                local_batch256_mrr=batch,
            ))
    return rows


if __name__ == "__main__":
    results = comparison(OUT)
    with (OUT / "ppr-comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(results[0]))
        writer.writeheader()
        writer.writerows(results)
