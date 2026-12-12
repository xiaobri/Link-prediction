"""Per-message hashing is local to a single document, even when cached offline."""
import argparse
import time

import numpy as np
import pandas as pd

from round4 import lexical
from round4.config import DATA, DTGB, ROOT


def cache(name: str) -> None:
    path = DATA / name
    dest = ROOT / name
    dest.mkdir(exist_ok=True, parents=True)
    if (dest/"lex.npy").exists():
        return
    start = time.monotonic()
    max_id = int(pd.read_csv(path/"edge_list.csv", usecols=["r"], dtype=np.int32).r.max())
    target = np.lib.format.open_memmap(dest/"lex.tmp.npy", "w+", dtype=np.int8, shape=(max_id+1, 384))
    target[0] = 0
    seen = np.zeros(max_id+1, dtype=bool)
    for part in pd.read_csv(path/"relation_text.csv", chunksize=40000, usecols=["i","text"],
                            keep_default_na=False, dtype={"text": str, "i": np.int64}):
        part = part.loc[part.i <= max_id]
        if part.empty:
            continue
        ids = np.ascontiguousarray(part.i)
        assert part.i.is_unique and not seen[ids].any() and ids.min() >= 0
        lexical.encode(part.text.tolist(), ids, target)
        seen[ids] = True
    if not seen[1:].all():
        missing = np.flatnonzero(~seen)
        rid = pd.read_csv(path/"edge_list.csv", usecols=["r"], dtype=np.int32).r
        assert not np.isin(rid, missing).any()
    target.flush()
    (dest/"lex.tmp.npy").replace(dest/"lex.npy")
    print(name, "cached", int(seen.sum()), "rows", round(time.monotonic()-start,1), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", choices=DTGB)
    for dataset in parser.parse_args().names:
        cache(dataset)
