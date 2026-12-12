"""Post-hoc transfer minus joint on the same seeds, events and history masks."""
import argparse

import numpy as np

from round7.data import SIZES, folder
from round9.first_contact import verify_history
from round10.report import METHODS, SEEDS, calendar, rank_file
from round10.stability import crossed, seed_draws


def compare(joint: np.ndarray, transfer: np.ndarray, blocks: np.ndarray, mult: np.ndarray,
            index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (joint.shape != transfer.shape or joint.shape != (len(SEEDS["transfer"]), len(mult))
            or not len(mult) or np.any(mult <= 0) or mult.shape != blocks.shape):
        raise ValueError("Invalid paired panels")
    paired = np.stack([joint, transfer])
    if not np.all((paired > 0) & (paired <= 1)):
        raise ValueError("Invalid reciprocal ranks")
    scores = np.average(paired, axis=-1, weights=mult)
    _, ids = np.unique(blocks, return_inverse=True)
    mass = np.stack([np.bincount(ids, weights=row * mult) for row in transfer - joint])
    weights = np.bincount(ids, weights=mult)
    draws = crossed(mass[None], weights, seed_draws("transfer", index),
                    np.random.default_rng(717 + index))
    return scores[0], scores[1], np.quantile(draws[0], [.025, .975])


def report(name: str, replay: bool) -> None:
    root = folder(name)
    blocks, mult = calendar(name, "test")
    flags = np.load(root / "test_x.npy", mmap_mode="r")[:, 0, 21:23].copy()
    if flags.shape != (len(mult), 2) or not np.all((flags == 0) | (flags == 1)):
        raise ValueError("Invalid history flags")
    if replay:
        events = np.load(root / "events.npy", mmap_mode="r")
        rows = np.load(root / "test_rows.npy")
        verify_history(events, rows, mult, flags)
        print(name, "verified directed histories and multiplicities", len(rows), int(mult.sum()))
    seen, reverse = flags.astype(bool).T
    masks = {"all": np.ones(len(mult), bool), "first": ~seen, "repeat": seen}
    if name == "flight":
        masks.update({"neither": ~seen & ~reverse, "reverse-only": ~seen & reverse})
    for method in METHODS:
        panels = [np.stack([np.load(rank_file(name, protocol, method, s, "test"))
                            for s in SEEDS["transfer"]]) for protocol in ("joint", "transfer")]
        terms = {}
        for group, mask in masks.items():
            a, b, ci = compare(panels[0][:, mask], panels[1][:, mask],
                               blocks[mask], mult[mask], tuple(SIZES).index(name))
            terms[group] = (b-a) * (mult[mask].sum() / mult.sum())
            print(name, method, group, f"joint={a.mean():.8f} transfer={b.mean():.8f}",
                  f"delta={(b-a).mean():+.8f} CI=[{ci[0]:+.8f},{ci[1]:+.8f}]",
                  "seed deltas", b-a)
        np.testing.assert_allclose(terms["all"], terms["first"] + terms["repeat"], atol=1e-12)
        if name == "flight":
            np.testing.assert_allclose(terms["first"], terms["neither"] + terms["reverse-only"],
                                       atol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-history", action="store_true")
    args = parser.parse_args()
    for dataset in SIZES:
        report(dataset, args.verify_history)
