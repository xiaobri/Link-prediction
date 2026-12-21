"""Validate extension panels and independently recompute a snapshot per split."""
import argparse

import numpy as np

from round15.audit import check_moments, reference
from round15.extension import EXTRA, NAMES, SETTINGS, for_diffusion, load_panel


def flight_one_hop(events: np.ndarray, row: int, ids: np.ndarray) -> np.ndarray:
    """Use just the source row for tgbl-flight's single-step sum aggregation."""
    src, _, t = events[row]
    u, v, stamps = events[:row].T
    take = ((u == src) ^ (v == src)) & (stamps < t)
    other = np.where(u[take] == src, v[take], u[take])
    cfg = SETTINGS["flight"]
    weights = np.exp2((stamps[take].astype(float) - t) / (86400 * cfg.half_life_days))
    mass = np.zeros(len(ids))
    if weights.size:
        normalized = weights * ((1 - cfg.restart) / weights.sum())
        mass = np.bincount(other, weights=normalized, minlength=int(ids.max())+1)[ids]
    return np.stack((mass + cfg.restart * (ids == src), mass, mass**2), axis=-1)


def audit(name: str, split: str) -> None:
    dest = EXTRA / name
    events, rows, ids = load_panel(name, split)
    values = np.load(dest / f"{split}_flow.npy", mmap_mode="r")
    if values.shape != (*ids.shape, 3) or values.dtype != np.float64:
        raise ValueError("Unexpected array shape or dtype")
    cfg = SETTINGS[name]
    check_moments(values, cfg.restart * (ids == events[rows, :1]))
    if np.any((values[..., 0] > 0) & (values[..., 0]**2 == 0)):
        raise ArithmeticError("Diversity denominator underflow")
    pos = len(rows) // 2
    idx = int(rows[pos])
    if name == "flight":
        expected = flight_one_hop(events, idx, ids[pos])
    else:
        if name == "Reddit":
            _, cfg = for_diffusion(name, events)
        expected = reference(events, idx, ids[pos], cfg)
    np.testing.assert_allclose(values[pos], expected, rtol=1e-10, atol=1e-24)
    print(name, split, len(rows), "snapshot", pos, "max errors",
          np.abs(values[pos] - expected).max(0).tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=NAMES)
    for graph in parser.parse_args().graphs:
        for section in ("val", "test"):
            audit(graph, section)
