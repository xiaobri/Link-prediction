"""Audit and export the three test conditions, preserving every event weight."""

import argparse
import json
import time

import numpy as np

from round7.run import metrics
from round11.evaluate import sequence_reciprocal
from round13.ppr import reciprocal
from round15.flow import GRAPHS
from round15.paper_results import BATCH
from round16.age import original_positions
from round16.effects import export_effects, summarize, write_csv
from round16.protocol import EXTRA, OLD, OUT, PUBLISHED, TGB, load


def label(name: str) -> str:
    return "tgbl-" + name if name in TGB else name


def panels(flow: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    scores = flow[..., 0]
    if scores.shape[1] != width + 100:
        raise ValueError("Unexpected score layout")
    return scores[:, :width], np.column_stack((scores[:, 0], scores[:, width:]))


def evaluate(name: str) -> dict:
    dest = OUT / name
    audit = json.loads((dest / "candidates_check.json").read_text())
    events, rows, ids, mult = load(name)
    total, width = int(mult.sum()), ids.shape[1]
    if (
        not audit["uniform_strict_history"]
        or audit["events"] != total
        or audit["queries"] != len(rows)
        or not audit["complete_suffix"]
    ):
        raise ValueError("Unaudited or incomplete panels")
    flow = np.load(dest / "test_flow.npy", "r")
    if flow.shape != (len(rows), width + 100, 3) or flow.dtype != np.float64:
        raise ValueError("Incomplete PPR scores")
    alt = None
    if name == "GoogleLocal":
        alt = np.load(OUT.parent / "round13/ppr/GoogleLocal/batch256_test_scores.npy", "r")
    elif name in BATCH:
        alt = np.load(dest / "paper_flow.npy", "r")[..., 0]
    if alt is not None and alt.shape != ids.shape:
        raise ValueError("Incomplete paper batch scores")
    roles = np.load(dest / "role_flow.npy", "r") if name == "review" else None
    if roles is not None and roles.shape != flow.shape:
        raise ValueError("Incomplete separate-role scores")
    check = (OLD if name in GRAPHS else EXTRA) / name
    previous = np.load(check / "test_flow.npy", "r")
    positions = original_positions(name, rows)
    if name not in GRAPHS:
        np.testing.assert_array_equal(ids[positions], np.load(check / "test_ids.npy"))
        np.testing.assert_array_equal(
            events[rows[positions]], events[np.load(check / "test_rows.npy")]
        )
    delta = 0.0
    for i in range(0, len(positions), 8192):
        sl = slice(i, i + 8192)
        current = flow[positions[sl], :width]
        ref = previous[sl]
        np.testing.assert_allclose(current, ref, rtol=1e-9, atol=1e-30)
        np.testing.assert_array_equal(reciprocal(current[..., 0]), reciprocal(ref[..., 0]))
        delta = max(delta, float(np.max(np.abs(current - ref))))
    totals = np.zeros(6)
    conditions = np.empty((4, len(rows)))
    changed = 0
    for i in range(0, len(rows), 8192):
        sl = slice(i, i + 8192)
        weights = mult[sl]
        original, unified = panels(flow[sl], width)

        def check_rank(scores: np.ndarray) -> np.ndarray:
            if name in TGB:
                return metrics(name, scores, weights)
            return sequence_reciprocal(scores, weights)

        strict, uniform = check_rank(original), check_rank(unified)
        batched = check_rank(alt[sl]) if alt is not None else strict
        # First 20 draws are a nested width control for the two 20-negative graphs.
        same_width = check_rank(unified[:, :width]) if width == 21 else uniform
        conditions[:, sl] = batched, strict, same_width, uniform
        changed += int(weights[batched != strict].sum())
        totals[:4] += (np.stack((batched, strict, uniform, same_width)) * weights).sum(1)
        if roles is not None:
            values = [check_rank(x) for x in panels(roles[sl], width)]
            totals[4:] += (np.stack(values) * weights).sum(1)
    base, strict, unified, matched, role_old, role_new = totals / total
    result = dict(
        graph=label(name),
        events=total,
        lists=len(rows),
        candidates=audit["original_source"],
        original_negatives=width - 1,
        paper_mrr=PUBLISHED[name] / 100,
        refresh_events=BATCH.get(name, "timestamp"),
        replay_mrr=float(base),
        original_strict=float(strict),
        uniform_strict=float(unified),
        strict_minus_replay=float(strict - base),
        changed_by_refresh=changed,
        uniform_at_original_width=float(matched),
        role_original=float(role_old) if roles is not None else None,
        role_uniform=float(role_new) if roles is not None else None,
        old_checked=len(positions),
        max_old_abs_error=delta,
    )
    effects = summarize(name, conditions, events[rows, 2], mult)
    tmp = dest / "effects.tmp.npz"
    np.savez(tmp, **effects)
    tmp.replace(dest / "effects.npz")
    tmp = dest / "ppr.tmp.json"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest / "ppr.json")
    print(result, flush=True)
    return result


def export() -> None:
    data = [json.loads((OUT / g / "ppr.json").read_text()) for g in PUBLISHED]
    export_effects(data)
    for row in data:
        row["paper_mrr"] = f"{row['paper_mrr']:.4f}"
        row["paper_comparison_mrr"] = (
            row["role_original"] if row["role_original"] is not None else row["replay_mrr"]
        )
        row["matches_at_4dp"] = f"{row['paper_comparison_mrr']:.4f}" == row["paper_mrr"]
    write_csv(OUT / "ppr-comparison.csv", data)
    print("complete", len(data), "graphs", sum(r["events"] for r in data), "events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--export", action="store_true")
    parser.add_argument(
        "--wait", action="store_true", help="Run each audit when its data are present"
    )
    args = parser.parse_args()
    todo = list(args.graphs or PUBLISHED)
    if not set(todo).issubset(PUBLISHED):
        parser.error("Unknown graph")
    while todo:
        for graph in list(todo):
            directory = OUT / graph
            files = ["test_flow.npy", "candidates_check.json"]
            if graph in BATCH and graph != "GoogleLocal":
                files.append("paper_flow.npy")
            if graph == "review":
                files.append("role_flow.npy")
            if args.wait and not all((directory / f).exists() for f in files):
                continue
            if not args.wait or not all(
                (directory / f).exists() for f in ("ppr.json", "effects.npz")
            ):
                evaluate(graph)
            todo.remove(graph)
        if todo:
            time.sleep(15)
    if args.export:
        export()
