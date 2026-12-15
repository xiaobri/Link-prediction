"""Matched YouTube comparison using the TGB-Seq GraphMixer modules."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import Tensor, nn

from round5.data import ROOT
from round8.run import SEEDS
from round9.model import PathRanker, aggregate_records
from round9.prepare import folder as records
from round10.run import init_device
from round11.evaluate import reciprocal, save
from round12.neighbors import CACHE, GRAPH, TOKENS

DIM = 172
PASSES = 4
BATCH = 512
ARMS = ("plain", "pooled", "paths")
HASHES = {
    "GraphMixer.py": "0a36beaf2d3ee331977c3b3f488af6b94256cb0434e1175adb24cdca8a8a09fb",
    "modules.py": "647da1e52595a33279a9f8018d0651112b94cbbe7e4da853996304997fa41b82",
}


def upstream() -> tuple[type, type]:
    examples = (ROOT / "vendor/TGB-Seq/examples").resolve()
    for name, digest in HASHES.items():
        if hashlib.sha256((examples / "models" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected TGB-Seq module {name}")
    sys.path.insert(0, str(examples))
    try:
        from models.GraphMixer import GraphMixer
        from models.modules import MergeLayer
    finally:
        sys.path.pop(0)
    for cls in (GraphMixer, MergeLayer):
        if Path(sys.modules[cls.__module__].__file__).resolve().parent != examples / "models":
            raise ImportError("GraphMixer imported from the wrong package")
    return GraphMixer, MergeLayer


class MixerRanker(nn.Module):
    def __init__(self, method: str) -> None:
        super().__init__()
        if method not in ARMS:
            raise ValueError(method)
        graph_mixer, merge = upstream()
        # All raw edge and node vectors are zero in this benchmark setting.
        blank = np.zeros((2, DIM), np.float32)
        self.backbone = graph_mixer(blank, blank, None, time_feat_dim=100, num_tokens=TOKENS)
        self.head = merge(DIM, DIM + (0 if method == "plain" else 16), DIM, 1)
        self.method = method
        if method != "plain":
            path = PathRanker(method)
            self.encoder = path.encoder
            self.register_buffer("units", path.units)
            self.per_path = path.per_path

    def encode(self, ages: Tensor) -> Tensor:
        """Run the upstream trainable layers, eliding the zero-valued node lookup."""
        net = self.backbone
        dt = net.time_encoder(ages.float()).masked_fill((ages == 0).unsqueeze(-1), 0.)
        edge = dt.new_zeros((*ages.shape, DIM))
        h = net.projection_layer(torch.cat([edge, dt], -1))
        for layer in net.mlp_mixers:
            h = layer(h)
        z = h.mean(1)
        return net.output_layer(torch.cat([z, torch.zeros_like(z)], 1))

    def forward(self, endpoints: Tensor, paths: Tensor) -> Tensor:
        batch, size, _ = endpoints.shape
        src = endpoints[:, :1].expand(-1, size-1, -1).reshape(-1, DIM)
        dst = endpoints[:, 1:].reshape(-1, DIM)
        if self.method != "plain":
            evidence = aggregate_records(paths.reshape(-1, 4, 16), self.units,
                                         self.encoder, self.per_path)
            dst = torch.cat([dst, evidence], 1)
        return self.head(src, dst).view(batch, size-1)


def inputs(split: str, smoke: bool) -> tuple[Tensor, Tensor, Tensor]:
    ages = np.load(CACHE / f"{split}_ages.npy", mmap_mode="c")
    index = np.load(CACHE / f"{split}_index.npy", mmap_mode="c")
    paths = np.load(records(GRAPH) / f"{split}_paths.npy", mmap_mode="c")
    if (len(index) != (131072 if split == "train" else 232865)
            or paths.shape != (len(index), 101, 4, 16) or index.shape[1:] != (102,)
            or ages.shape[1:] != (TOKENS,) or index.min() < 0 or index.max() >= len(ages)):
        raise ValueError("Incorrect YouTube panel")
    if smoke:
        index, paths = index[:2*BATCH], paths[:2*BATCH]
        selected, idx = np.unique(index, return_inverse=True)
        ages, index = ages[selected], idx.reshape(index.shape)
    return tuple(torch.from_numpy(a).cuda() for a in (ages, index, paths))


def fit(net: MixerRanker, data: tuple[Tensor, Tensor, Tensor], seed: int, smoke: bool) -> int:
    ages, index, paths = data
    opt = torch.optim.Adam(net.parameters(), lr=.0001, fused=True)
    samples = torch.Generator(device="cuda").manual_seed(seed)
    truth = torch.tensor([[1., 0.]], device="cuda").expand(BATCH, -1)
    steps = 0
    net.train()
    for _ in range(1 if smoke else PASSES):
        order = torch.randperm(len(index), device="cuda", generator=samples)
        negatives = torch.randint(1, 101, (len(index),), generator=samples, device="cuda")
        for rows in order.split(BATCH):
            neg = negatives[rows]
            ids = torch.cat([index[rows, :2], index[rows, neg+1, None]], dim=1)
            records = torch.stack([paths[rows, 0], paths[rows, neg]], dim=1)
            h = net.encode(ages[ids.long()].view(-1, TOKENS)).view(BATCH, 3, DIM)
            loss = nn.functional.binary_cross_entropy_with_logits(net(h, records), truth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
    if any(int(v["step"].item()) != steps for v in opt.state.values()):
        raise RuntimeError("Incomplete optimizer state")
    return steps


@torch.inference_mode()
def evaluate(net: MixerRanker, data: tuple[Tensor, Tensor, Tensor]) -> np.ndarray:
    ages, index, paths = data
    net.eval()
    # Dropout is disabled here. Identical histories can share embeddings.
    encoded = torch.empty((len(ages), DIM), device="cuda")
    for i in range(0, len(ages), 4096):
        encoded[i:i+4096] = net.encode(ages[i:i+4096])
    scores = torch.empty((len(index), 101), device="cuda")
    for i in range(0, len(index), 1024):
        part = slice(i, i+1024)
        scores[part] = net(encoded[index[part].long()], paths[part])
    return reciprocal(scores.cpu().numpy(), GRAPH, np.ones(len(scores), np.int32))


def run(action: str, seeds: list[int]) -> None:
    start = time.monotonic()
    smoke = action == "smoke"
    data = inputs("test" if action == "evaluate" else "train", smoke)
    for seed in seeds:
        for method in ARMS:
            torch.manual_seed(seed)
            net = MixerRanker(method).cuda()
            meta = dict(graph=GRAPH, method=method, seed=seed, steps=2 if smoke else 1024,
                        hashes=HASHES, tokens=TOKENS, dim=DIM, smoke=smoke)
            key = f"{'smoke_' if smoke else ''}mixer_{method}_{seed}"
            path = CACHE / (key+".pt")
            if action != "evaluate" and (smoke or not path.exists()):
                steps = fit(net, data, seed, smoke)
                if meta["steps"] != steps:
                    raise ValueError("Incorrect update count")
                tmp = path.with_suffix(".tmp.pt")
                torch.save(dict(meta=meta, model=net.state_dict()), tmp)
                tmp.replace(path)
            saved = torch.load(path, map_location="cuda", weights_only=True)
            if saved["meta"] != meta:
                raise ValueError("Mismatched GraphMixer checkpoint")
            net.load_state_dict(saved["model"])
            if action != "train":
                rr = evaluate(net, data)
                print(key, "MRR", rr.mean())
                if not smoke:
                    save(CACHE / (key+"_test.npy"), rr)
            print(key, "parameters", sum(p.numel() for p in net.parameters() if p.requires_grad),
                  "elapsed", round(time.monotonic()-start, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "evaluate"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    init_device()
    run(args.action, [0] if args.action == "smoke" else args.seeds)
    print("peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
