"""Read the checksum-pinned TGB archive. Keep the official zero-based IDs."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import pickle
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LP_ROOT", "."))
OUT = ROOT / "runs/round5"
ARCHIVE = ROOT / "data/tgb/tgbl-wiki-v2.zip"
SHA256 = "1b6c756b4dc0bac9d1f97218467949472daf5b1eebe497f38721493682fdd130"


class NegativeReader(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in {("numpy.core.multiarray", "scalar"), ("numpy", "dtype"),
                                  ("numpy.core.numeric", "_frombuffer")}:
            raise pickle.UnpicklingError(f"Unexpected object {module}.{name}")
        return super().find_class(module.replace("numpy.core.", "numpy._core."), name)


def boundaries(t: np.ndarray) -> tuple[int, int]:
    if np.any(t[1:] < t[:-1]):
        raise ValueError("Unsorted stream")
    times = np.quantile(t, [1 - .15 - .15, 1 - .15])
    return tuple(map(int, np.searchsorted(t, times, side="right")))


def stream(z: zipfile.ZipFile) -> np.ndarray:
    with z.open("tgbl-wiki_edgelist_v2.csv") as f:
        frame = pd.read_csv(f, skiprows=1, header=None, usecols=[0, 1, 2])
    x = frame.to_numpy()
    if not np.array_equal(x, x.astype(np.int32)):
        raise ValueError("Expected integral features")
    e = np.ascontiguousarray(x, dtype=np.int32)
    e[:, 1] += e[:, 0].max() + 1
    return e


def official(z: zipfile.ZipFile, split: str, events: np.ndarray) -> np.ndarray:
    """Index the provided negatives in CSV order, even for repeated triples."""
    with z.open(f"tgbl-wiki_{split}_ns_v2.pkl") as f:
        neg = NegativeReader(f).load()
    counts = Counter(map(len, neg.values()))
    print(split, "queries", len(events), "unique keys", len(neg), "negative counts", counts)
    if set(map(tuple, events)) != neg.keys():
        raise ValueError("Official negative keys disagree with chronological split")
    ids = np.full((len(events), 1 + max(counts)), -1, dtype=np.int32)
    for i, row in enumerate(events):
        n = neg[tuple(row)]
        ids[i, 0] = row[1]
        ids[i, 1:1 + len(n)] = n
    if np.any(ids[:, 1:] == ids[:, :1]):
        raise ValueError("Positive in negative list")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Wrong TGB archive")
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        e = stream(z)
        a, b = boundaries(e[:, 2])
        print("boundaries", a, b, len(e), "range", e.min(0), e.max(0))
        np.save(OUT / "events.npy", e)
        split, rows = ("test", e[b:]) if args.test else ("val", e[a:b])
        ids = official(z, split, rows)
        np.save(OUT / f"{split}_ids.npy", ids)


if __name__ == "__main__":
    main()
