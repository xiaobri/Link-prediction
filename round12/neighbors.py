"""Cache recent incident event ages for the attribute-free YouTube GraphMixer."""
import numpy as np

from round7.data import folder
from round12.scaler import OUT

GRAPH = "YouTube"
CACHE = OUT / GRAPH
TOKENS = 20


def age_index(events: np.ndarray, nodes: np.ndarray, times: np.ndarray,
              tokens: int = TOKENS) -> tuple[np.ndarray, np.ndarray]:
    """Compress identical temporal inputs. No edge or node attributes are used."""
    if (events.ndim != 2 or events.shape[1] != 3 or nodes.ndim != 2 or
            times.shape != (len(nodes),) or tokens < 1 or min(events.min(), nodes.min(),
                                                               times.min()) < 0):
        raise ValueError("Invalid incident history")
    # (node, integer second), both directions. Left insertion excludes the
    # entire current timestamp, including repeated edges and reverse links.
    stride = 1 << 32
    history = np.sort((events[:, :2].astype(np.int64)*stride + events[:, 2:3]).ravel())
    keys, index = np.unique(nodes.astype(np.int64)*stride + times[:, None],
                            return_inverse=True)
    ages = np.zeros((len(keys), tokens), np.int32)
    for i in range(0, len(keys), 65536):
        batch = keys[i:i+65536]
        offsets = np.searchsorted(history, batch)[:, None] - np.arange(tokens, 0, -1)
        past = history[offsets.clip(min=0)]
        valid = (offsets >= 0) & (past//stride == batch[:, None]//stride)
        ages[i:i+len(batch)] = np.where(valid, batch[:, None]-past, 0)
    if np.any(ages < 0):
        raise ValueError("Invalid incident ages")
    # Many nodes have the same sequence. Deduplicate inputs, not dropout draws.
    _, first, table = np.unique(ages.view(f"V{ages.strides[0]}").ravel(),
                                return_index=True, return_inverse=True)
    return ages[first], table.astype(np.int32)[index.reshape(nodes.shape)]


def prepare(split: str) -> None:
    root = folder(GRAPH)
    events = np.load(root / "events.npy", mmap_mode="r")
    rows = np.load(root / f"{split}_rows.npy")
    ids = np.load(root / f"{split}_ids.npy", mmap_mode="r")
    np.testing.assert_array_equal(ids[:, 0], events[rows, 1])
    nodes = np.column_stack([events[rows, 0], ids])
    ages, index = age_index(events, nodes, events[rows, 2])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / f"{split}_ages.npy", ages)
    np.save(CACHE / f"{split}_index.npy", index)
    print(GRAPH, split, "age sequences", ages.shape, "endpoints", index.shape)


if __name__ == "__main__":
    for partition in ("train", "test"):
        prepare(partition)
